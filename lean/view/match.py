"""A match to watch: one lean game at batch size 1, stepped tick by tick into snapshots.

Each team is a side: the default scripted agent (ScriptedConfig(), the yardstick) or a
network from an agent spec `net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]`
(lean.eval.store.network_agents, ema by default). A network side is loaded and stepped as the
evaluation runner plays its seats: the policy from lean.eval.evaluator.load_policy (the
checkpoint's model config, `nearest` applied), run on the team's view (lean.game.observe),
its recurrent carry zeroed at the deal and carried from tick to tick, a position offset
drawn once per game (scaled by the network's offset_span), the joint action sampled from its
logits. The step is the policy's full pass (lean.view.predictions.network_decision), which
gives lean.model.agent.network_step's joint action, logits and carry and the other heads
with them. The scripted agent decides for every ship in one call; each team's ships take
their own side's moves. The game half of the tick is lean.game.tick.

Every frame carries what each side knows and predicts (lean.view.snapshot.Predictions): a
network side's outputs of the tick that led to it, and each team's memory of the enemies it
does not see. They are outputs, not state: nothing of them is in a `Moment`, and the match
plays the same whether or not anyone reads them.

One ship may be flown (`Match.pilot`): its side still decides for the whole team (a network
side's carry moves on as ever) and the pilot's action then replaces that ship's row. A match
can be kept at a tick and played on from there exactly as it went (`Match.moment`,
`Match.restore`), and its agents and its pilot can change between ticks (`Match.change`): the
live window's branching (lean.view.play.game_process).
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Iterator

import torch

from lean import game, scripted
from lean.contract import State, split_joint
from lean.eval.evaluator import load_policy
from lean.eval.store import network_agents
from lean.game import card, core
from lean.model import draw_position_offset

from . import predictions
from .index_map import IndexGrid, build
from .snapshot import Fields, Heads, Predictions, Snapshot, fields_of, snapshot

SCRIPTED = "scripted"
WEIGHTS = ("live", "ema", "uniform")  # a network side's weights kinds (lean.learn's checkpoint)


# The GameConfig fields a map sets: the place (the arena and its boundary, the fields), the
# spawn rule, the lineup and the fog. Every other field is the game's own (flight, damage, the
# observation) and no match changes it.
SPAWN_RULES = ("mixed", "sides")  # GameConfig.spawn (lean.game.core `_spawn_places`)
MAP_SETTINGS = (
    "arena_radius",
    "zone_shrink_speed",
    "boundary_ramp_width",
    "spawn",
    "lineup",
    "field_count",
    "field_count_minimum",
    "field_disc_fraction",
    "field_radius_median",
    "field_radius_log_sigma",
    "field_radius_min",
    "field_radius_max",
    "field_band_width",
    "field_high_share",
    "field_strong_share",
    "fog",
    "fog_tracking",
)


def map_game(game: dict) -> dict:
    """A map's game settings as GameConfig takes them: the fields of MAP_SETTINGS only, each
    of its GameConfig default's type (a lineup read from JSON is a list; a whole number stands
    for a float). Fails naming a field no map sets or a value of another type."""
    defaults = core.GameConfig()
    checked = {}
    for name, value in game.items():
        if name not in MAP_SETTINGS:
            raise ValueError(f"{name!r} is not a map setting; one of {MAP_SETTINGS}")
        kind = type(getattr(defaults, name))
        if kind is tuple and isinstance(value, list | tuple):
            value = tuple(value)
        elif kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if type(value) is not kind:
            raise ValueError(f"{name}: {value!r} is not a {kind.__name__}")
        checked[name] = value
    unknown = [name for name in checked.get("lineup", ()) if name not in card.TYPE_NAMES]
    if unknown or checked.get("lineup") == ():
        raise ValueError(f"lineup {checked['lineup']}: ship types of {card.TYPE_NAMES}")
    if checked.get("spawn", SPAWN_RULES[0]) not in SPAWN_RULES:
        raise ValueError(f"spawn rule {checked['spawn']!r}: one of {SPAWN_RULES}")
    return checked


def checked_agent(spec: str) -> str:
    """An agent spec as a match takes it: "scripted", or a `net:` spec that names a checkpoint
    and one weights kind (lean.eval.store.network_agents). Fails saying what is wrong with its
    form; whether the checkpoint loads shows when the match starts."""
    if spec == SCRIPTED:
        return spec
    form = f"{SCRIPTED!r} or net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]"
    if not isinstance(spec, str) or not spec.startswith("net:"):
        raise ValueError(f"agent {spec!r}: {form}")
    agents = network_agents(spec)
    if len(agents) != 1 or agents[0].weights not in WEIGHTS:
        raise ValueError(f"agent {spec!r}: one weights kind of {WEIGHTS}")
    if not agents[0].checkpoint:
        raise ValueError(f"agent {spec!r} names no checkpoint: {form}")
    return spec


def side_name(spec: str) -> str:
    """A short name for an agent spec: "scripted", or the checkpoint's run folder (or file)
    with its options."""
    if spec == SCRIPTED:
        return SCRIPTED
    path, *options = spec.removeprefix("net:").split(":")
    parts = pathlib.Path(path).parts
    if len(parts) < 2:
        return "-".join([pathlib.Path(path).stem, *options])
    run = parts[-3] if len(parts) >= 3 and parts[-2] == "checkpoints" else parts[-2]
    return "-".join([run.split("_")[0], *options])


@dataclasses.dataclass(frozen=True)
class MatchSettings:
    """One match, the one description every way of starting one fills (the videos, the live
    window, a saved map): ships per team, the map's game settings (`game`: the GameConfig
    fields of MAP_SETTINGS that differ from the game's own), the seed, and each team's agent
    (`agents`: "scripted" or a `net:` spec, team 0 first; `checked_agent`)."""

    ships_per_team: tuple[int, int] = (4, 4)
    seed: int = 0
    agents: tuple[str, str] = (SCRIPTED, SCRIPTED)
    game: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "game", map_game(self.game))
        object.__setattr__(self, "ships_per_team", tuple(self.ships_per_team))
        sizes = self.ships_per_team
        whole = all(type(size) is int for size in sizes)
        if len(sizes) != 2 or not whole or min(sizes) < 1:
            raise ValueError(f"ships per team {sizes}: two teams of at least 1")
        object.__setattr__(self, "agents", tuple(self.agents))
        if len(self.agents) != 2:
            raise ValueError(f"agents {self.agents}: one per team")
        for spec in self.agents:
            checked_agent(spec)

    def game_config(self) -> core.GameConfig:
        """The core game (GameConfig()) with this match's map settings."""
        return dataclasses.replace(core.GameConfig(), **self.game)


SETTINGS_ENTRIES = ("ships_per_team", "seed", "agents", "game")


def settings_to_json(settings: MatchSettings) -> dict:
    """A match's settings as JSON holds them (a replay's file): the entries of
    SETTINGS_ENTRIES, the tuples as lists (the team sizes, the agents, a lineup)."""
    game = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in settings.game.items()
    }
    return {
        "ships_per_team": list(settings.ships_per_team),
        "seed": settings.seed,
        "agents": list(settings.agents),
        "game": game,
    }


def settings_from_json(data: dict) -> MatchSettings:
    """The settings `settings_to_json` wrote; fails saying what is wrong with them (an
    entry it does not know or lacks, a seed that is no whole number, and all that
    MatchSettings refuses)."""
    if not isinstance(data, dict):
        raise ValueError(f"match settings {data!r}: the entries {SETTINGS_ENTRIES}")
    unknown = sorted(set(data) - set(SETTINGS_ENTRIES))
    missing = [name for name in SETTINGS_ENTRIES if name not in data]
    if unknown or missing:
        raise ValueError(
            f"match settings with unknown entries {unknown} and without {missing}: "
            f"they hold {SETTINGS_ENTRIES}"
        )
    sizes, seed, agents, game = (data[name] for name in SETTINGS_ENTRIES)
    if type(seed) is not int:
        raise ValueError(f"seed {seed!r}: a whole number")
    if not isinstance(sizes, list) or not isinstance(agents, list) or not isinstance(game, dict):
        raise ValueError(f"match settings {data!r}: two lists and the game's settings")
    return MatchSettings(tuple(sizes), seed, tuple(agents), game)


@dataclasses.dataclass
class NetworkSide:
    """A team played by a network: its policy (the weights, in eval mode) and precision, its
    policy config, its recurrent carry and its position offset for this game, and the
    critic's support its values are decoded with (None: not known, no values shown)."""

    policy: object
    bf16: bool
    config: object
    carry: torch.Tensor
    offset: torch.Tensor
    support: object = None


def load_side(spec: str) -> tuple:
    """The policy of one `net:` spec (a single weights kind) on the CPU and its bf16 setting,
    as lean.eval.evaluator.load_policy gives them, and the critic's support from the
    checkpoint's learn config (lean.view.predictions.checkpoint_value_support; None when it
    is not known). Fails when the spec does not load."""
    agents = network_agents(spec)
    if len(agents) != 1:
        raise ValueError(f"{spec!r}: one weights kind per side, not {len(agents)}")
    policy, bf16 = load_policy(agents[0], "cpu")
    return policy, bf16, predictions.checkpoint_value_support(agents[0].checkpoint, policy.config)


def seated(loaded: tuple, slots: int, generator: torch.Generator) -> NetworkSide:
    """A loaded policy (`load_side`) as a side: a zero carry for `slots` ships and a position
    offset drawn from `generator`."""
    policy, bf16, support = loaded
    offset = draw_position_offset(policy.config, 1, generator, "cpu")
    return NetworkSide(
        policy, bf16, policy.config, policy.initial_carry(1, slots, "cpu"), offset, support
    )


def network_side(spec: str, slots: int, generator: torch.Generator) -> NetworkSide:
    """The network side of one `net:` spec on the CPU, with a zero carry for `slots` ships and
    a position offset drawn from `generator`."""
    return seated(load_side(spec), slots, generator)


NEUTRAL = (0, 0, 0)  # an action row [stick, power, fire] that flies straight, coasting, no shot


@dataclasses.dataclass(frozen=True)
class Moment:
    """A match at one tick, with all it takes to play on from there exactly as it went: the
    game state, the generator's state, each team's agent spec and its network side (the
    weights, the carry and the offset as of this tick; None for a scripted side), the flown
    ship and whether the game is over. The tensors are the match's own, never changed in
    place (every tick makes new ones), so keeping a moment copies only the generator's state."""

    state: object
    generator: torch.Tensor
    agents: tuple[str, str]
    sides: tuple[NetworkSide | None, ...]
    pilot: int | None
    done: bool

    def size(self) -> int:
        """The bytes this moment holds: the state's tensors, the generator's state and each
        network side's carry (the weights and the game's constants are shared)."""
        tensors = [
            value
            for value in (getattr(self.state, field.name) for field in dataclasses.fields(State))
            if isinstance(value, torch.Tensor)
        ]
        tensors += [self.generator, *(side.carry for side in self.sides if side is not None)]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class Match:
    """One game on the CPU. `snapshots()` yields the deal's snapshot, then one per tick to
    the end (the last carries the result); `index` is the deal's index texture for the
    fields. `pilot` is the flown ship (its index among the ships, team 0 first; None: every
    ship is its side's); `done` says the game is over; `tick` counts the ticks played.
    `decided` holds each network side's outputs of the last tick decided (None for a
    scripted side and before the first), which the tick's frame carries."""

    def __init__(self, settings: MatchSettings, pilot: int | None = None) -> None:
        self.settings = settings
        self.config = settings.game_config()
        self.generator = torch.Generator().manual_seed(settings.seed)
        sizes = settings.ships_per_team
        self.slots = sum(sizes)
        self.state = game.deal(
            self.config, 1, self.slots, torch.tensor([list(sizes)]), self.generator, "cpu"
        )
        self.agent = scripted.ScriptedConfig()
        self.sides: list[NetworkSide | None] = [
            None if spec == SCRIPTED else network_side(spec, self.slots, self.generator)
            for spec in settings.agents
        ]
        self.fields: Fields = fields_of(self.state)
        self.index: IndexGrid = build(self.fields, self.config.arena_radius)
        self.ship_slots = torch.nonzero(self.state.exists[0])[:, 0]  # a ship's slot, by index
        self.pilot = self.checked_pilot(pilot)
        self.done = False
        self.decided: list[Heads | None] = [None, None]

    @property
    def tick(self) -> int:
        """The ticks played so far."""
        return int(self.state.tick[0])

    def checked_pilot(self, pilot: int | None) -> int | None:
        """A flown ship as the match takes it: None, or the index of one of its ships."""
        if pilot is not None and not 0 <= pilot < len(self.ship_slots):
            raise ValueError(f"ship {pilot}: the match has ships 0 to {len(self.ship_slots) - 1}")
        return pilot

    def decide(self, state, flown: tuple[int, int, int] | None = None) -> torch.Tensor:
        """(1, N, 3) the tick's moves: each team's ships from its own side, and the flown
        ship's row replaced by `flown` ([stick, power, fire]; NEUTRAL when not given). Each
        network side's outputs of the tick are left in `decided`."""
        action = torch.zeros((1, self.slots, 3), dtype=torch.long)
        self.decided = [None, None]
        if any(side is None for side in self.sides):
            uniforms = scripted.draw_uniforms(1, self.slots, self.generator, "cpu")
            action, _ = scripted.decide(self.agent, state, None, None, uniforms)
        for team, side in enumerate(self.sides):
            if side is None:
                continue
            view = game.observe(self.config, state, team)
            step, self.decided[team] = predictions.network_decision(
                side, view, state, team, self.generator
            )
            side.carry = step.carry
            mine = (state.team == team)[..., None]
            action = torch.where(mine, split_joint(step.joint), action)
        if self.pilot is not None:
            action = action.clone()
            row = NEUTRAL if flown is None else flown
            action[0, self.ship_slots[self.pilot]] = torch.tensor(row, dtype=torch.long)
        return action

    @torch.no_grad()
    def advance(self, flown: tuple[int, int, int] | None = None) -> tuple:
        """Play one tick (`flown`: the pilot's action, when a ship is flown). Returns the
        state before it and the tick's StepOut, for a snapshot."""
        previous = self.state
        action = self.decide(previous, flown)
        self.state, out = game.tick(self.config, previous, action, self.generator)
        self.done = bool(out.done[0])
        return previous, out

    @torch.no_grad()
    def known(self, decided: list[Heads | None]) -> Predictions | None:
        """What each side knows and predicts, for the frame of the state as it is: each
        team's memory of this state and `decided`, the network sides' outputs of the tick
        that led here."""
        scripted_sides = tuple(side is None for side in self.sides)
        return predictions.predictions(self.state, scripted_sides, decided)

    @torch.no_grad()
    def frame(self) -> Snapshot:
        """The snapshot of the state as it is, without a tick's events or a network side's
        outputs (the deal's)."""
        return snapshot(
            self.config,
            self.state,
            fields=self.fields,
            predictions=self.known([None, None]),
        )

    def step(self, flown: tuple[int, int, int] | None = None) -> Snapshot:
        """Play one tick and return its snapshot."""
        previous, out = self.advance(flown)
        return snapshot(
            self.config,
            self.state,
            step_out=out,
            previous=previous,
            fields=self.fields,
            predictions=self.known(self.decided),
        )

    def snapshots(self) -> Iterator[Snapshot]:
        """The deal, then every tick until the game ends."""
        yield self.frame()
        while not self.done:
            yield self.step()

    # Going back, and changing who plays ---------------------------------------------------

    def moment(self) -> Moment:
        """The match as it is now, to `restore` later."""
        sides = tuple(None if side is None else dataclasses.replace(side) for side in self.sides)
        return Moment(
            self.state,
            self.generator.get_state(),
            self.settings.agents,
            sides,
            self.pilot,
            self.done,
        )

    def restore(self, moment: Moment) -> None:
        """Go back to a moment of this match: from here it plays exactly as it did then."""
        self.state, self.done, self.pilot = moment.state, moment.done, moment.pilot
        self.generator.set_state(moment.generator)
        self.sides = [None if side is None else dataclasses.replace(side) for side in moment.sides]
        self.settings = dataclasses.replace(self.settings, agents=moment.agents)

    def load(self, agents: tuple[str, str], current: tuple[str, str] | None = None) -> dict:
        """The policies `change(agents, ...)` needs, by team: one per network side whose spec
        differs from `current` (the match's agents now, when not given). Fails, with nothing
        changed, when a spec is malformed or does not load."""
        current = self.settings.agents if current is None else current
        if len(agents) != len(current):
            raise ValueError(f"agents {agents}: one per team")
        return {
            team: load_side(checked_agent(spec))
            for team, spec in enumerate(agents)
            if spec != SCRIPTED and spec != current[team]
        }

    def change(self, agents: tuple[str, str], loaded: dict, pilot: int | None) -> None:
        """From this tick on, these agents play and this ship is flown (None: none). A side
        whose spec stays keeps its carry; a network side that joins (`loaded`: its policy,
        from `load`) starts from a zero carry, its position offset drawn from the match's
        generator, team 0 first."""
        pilot = self.checked_pilot(pilot)
        for team, spec in enumerate(agents):
            if spec == self.settings.agents[team]:
                continue
            self.sides[team] = (
                None if spec == SCRIPTED else seated(loaded[team], self.slots, self.generator)
            )
        self.settings = dataclasses.replace(self.settings, agents=tuple(agents))
        self.pilot = pilot


def record(settings: MatchSettings) -> tuple[list[Snapshot], IndexGrid]:
    """A whole match's snapshots and its index texture."""
    match = Match(settings)
    return list(match.snapshots()), match.index
