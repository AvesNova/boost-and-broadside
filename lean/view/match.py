"""A match to watch: one lean game at batch size 1, stepped tick by tick into snapshots.

Each team is a side: the default scripted agent (ScriptedConfig(), the yardstick) or a
network from an agent spec `net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]`
(lean.eval.store.network_agents, ema by default). A network side is loaded and stepped as the
evaluation runner plays its seats: the policy from lean.eval.evaluator.load_policy (the
checkpoint's model config, `nearest` applied), run on the team's view (lean.game.observe),
its recurrent carry zeroed at the deal and carried from tick to tick, a position offset
drawn once per game (scaled by the network's offset_span), the joint action sampled from its
logits, at the side's sampling temperature (`MatchSettings.temperatures`; 1, the policy's own
distribution, by default). The step is the policy's full pass
(lean.view.predictions.network_decision), which gives lean.model.agent.network_step's joint
action, logits and carry and the other heads with them. The scripted agent decides for
every ship in one call; each team's ships take their own side's moves. The game half of the
tick is lean.game.tick.

Every frame carries what each side knows and predicts (lean.view.snapshot.Predictions): a
network side's outputs of the tick that led to it, and each team's memory of the enemies it
does not see. They are outputs, not state: nothing of them is in a `Moment`, and the match
plays the same whether or not anyone reads them.

One ship may be flown (`Match.pilot`): its side still decides for the whole team (a network
side's carry moves on as ever) and the pilot's action then replaces that ship's row. A match
can be kept at a tick and played on from there exactly as it went (`Match.moment`,
`Match.restore`), and its agents, their temperatures, its ship card and its pilot can change
between ticks (`Match.change`): the live window's branching (lean.view.play.game_process).

A match may tune the ships (`MatchSettings.card`: the card fields that differ from the game's
own, by ship type). The ship card is the process's (lean.game.card.CARD), so a tuned match
puts its card in place for as long as it plays (lean.game.tuning.flying) and `Match.close`
puts the game's own back: one tuned match at a time in a process, and no other match beside
it (`place`).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Iterator

import torch

from lean import game, scripted
from lean.contract import State, split_joint
from lean.eval.evaluator import load_policy
from lean.eval.store import network_agents
from lean.game import card, core, tuning
from lean.learn import load_checkpoint
from lean.model import draw_position_offset

from . import predictions, trained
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


# The card fields no match changes: a bullet lives contract.BULLET_SLOTS ticks, the ring's slot
# count, and the game refuses a card with another life (lean.game.core `_per_type`).
FIXED_CARD_FIELDS = ("bullet_life",)
SAME = 1e-9  # a card value this close to the game's own (relative) is the game's own


def map_card(tuned: dict) -> dict:
    """A match's ship card as the description holds it: {type name: {card field: value}}, the
    types of card.TYPE_NAMES, the fields of card.CARD_FIELDS a match may change (not
    FIXED_CARD_FIELDS), each value a finite float (a whole number stands for one). A type
    that changes no field is left out. Fails naming the type, the field or the value."""
    if not isinstance(tuned, dict):
        raise ValueError(f"card {tuned!r}: card fields by ship type")
    checked = {}
    for name, fields in tuned.items():
        if name not in card.TYPE_NAMES:
            raise ValueError(f"card: {name!r} is not a ship type; one of {card.TYPE_NAMES}")
        if not isinstance(fields, dict):
            raise ValueError(f"card of {name}: {fields!r} is not card fields by name")
        row = {}
        for field, value in fields.items():
            if field not in card.CARD_FIELDS:
                raise ValueError(f"card of {name}: {field!r} is not a card field")
            if field in FIXED_CARD_FIELDS:
                raise ValueError(f"card of {name}: {field} is the game's own in every match")
            if isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is not float or not math.isfinite(value):
                raise ValueError(f"card of {name}: {field} {value!r} is not a finite number")
            row[field] = value
        if row:
            checked[name] = row
    return checked


@dataclasses.dataclass
class Placed:
    """The tuned card in place in this process: the match it is of, the card (as a
    description holds it), the lean.game.tuning.flying block that holds it and the game's own
    rows by type, as they were before it. None of the four while the process's card is the
    game's own."""

    match: object = None
    tuned: dict = dataclasses.field(default_factory=dict)
    flying: object = None
    own: dict | None = None


PLACED = Placed()


def own_row(name: str) -> dict:
    """The game's own card row of ship type `name`, also while a match's tuned card is in
    place in this process (lean.game.tuning.row_of reads the card in place)."""
    if PLACED.own is not None:
        return dict(PLACED.own[name])
    return tuning.row_of(name)


def card_differences(name: str, row: dict, own: dict | None = None) -> dict:
    """The fields of a card row that differ from the game's own row of type `name` (`own`,
    when the caller has it: `own_row` reads this process's card), as a description's card
    holds them (`MatchSettings.card[name]`). A value within SAME of the game's is the game's:
    a solved row comes back a rounding error away."""
    own = own_row(name) if own is None else own
    return {
        field: float(row[field])
        for field in card.CARD_FIELDS
        if abs(row[field] - own[field]) > SAME * abs(own[field])
    }


def tuned_values(tuned: dict) -> int:
    """How many card values a description's card changes, over every type."""
    return sum(len(fields) for fields in tuned.values())


def flown_row(tuned: dict) -> dict:
    """The one card row a tuned card flies. lean.game.tuning.flying holds one ship type, so
    this fails when the game has more than one."""
    if len(card.TYPE_NAMES) != 1:
        raise ValueError(
            f"a tuned ship card plays one ship type and the game has {card.TYPE_NAMES} "
            "(lean.game.tuning.flying holds one row): play the game's own card"
        )
    name = card.TYPE_NAMES[0]
    return {**own_row(name), **tuned.get(name, {})}


def place(match: object, tuned: dict) -> None:
    """Make the process's ship card the game's own with `tuned`'s differences, for `match`
    ({}: the game's own again). The card is the process's, so one match's at a time: fails
    while another match's tuned card is in place, whatever `tuned` is, since that match
    would play this one's card or this one that match's. Fails as `flown_row` does, with
    the card in place as it was."""
    if PLACED.match is not None and PLACED.match is not match:
        raise RuntimeError(
            "another match's tuned ship card is in place in this process (the card is "
            "process-global): close that match first (Match.close)"
        )
    if tuned == PLACED.tuned:
        return
    row = flown_row(tuned) if tuned else None
    if PLACED.flying is not None:
        PLACED.flying.__exit__(None, None, None)
        PLACED.match, PLACED.tuned, PLACED.flying, PLACED.own = None, {}, None, None
    if row is not None:
        own = {name: tuning.row_of(name) for name in card.TYPE_NAMES}
        flying = tuning.flying(row)
        flying.__enter__()
        PLACED.match, PLACED.tuned, PLACED.flying, PLACED.own = match, tuned, flying, own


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


# A network side's sampling temperature: 1 samples the policy's own distribution, 0 takes its
# most likely action. The range is the old fleets card's slider's.
OWN_TEMPERATURE = predictions.OWN_TEMPERATURE
TEMPERATURE_RANGE = (predictions.GREEDY_TEMPERATURE, 2.0)


def checked_temperatures(temperatures, agents: tuple[str, str]) -> tuple[float, float]:
    """Each team's sampling temperature as a description holds it: a number within
    TEMPERATURE_RANGE per team (a whole number stands for a float), and OWN_TEMPERATURE for
    a scripted side, which has none. Fails naming the value."""
    if not isinstance(temperatures, list | tuple) or len(temperatures) != len(agents):
        raise ValueError(f"temperatures {temperatures!r}: one per team")
    low, high = TEMPERATURE_RANGE
    checked = []
    for spec, value in zip(agents, temperatures, strict=True):
        if isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if type(value) is not float or not low <= value <= high:
            raise ValueError(f"temperature {value!r}: a number from {low:g} to {high:g}")
        checked.append(OWN_TEMPERATURE if spec == SCRIPTED else value)
    return tuple(checked)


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
    fields of MAP_SETTINGS that differ from the game's own), the seed, each team's agent
    (`agents`: "scripted" or a `net:` spec, team 0 first; `checked_agent`), the ships'
    tuning (`card`: by ship type, the card fields that differ from the game's own row;
    `map_card`) and each team's sampling temperature (`temperatures`: a network side samples
    its actions at it, OWN_TEMPERATURE being the policy's own distribution; a scripted side
    has none and holds OWN_TEMPERATURE; `checked_temperatures`)."""

    ships_per_team: tuple[int, int] = (4, 4)
    seed: int = 0
    agents: tuple[str, str] = (SCRIPTED, SCRIPTED)
    game: dict = dataclasses.field(default_factory=dict)
    card: dict = dataclasses.field(default_factory=dict)
    temperatures: tuple[float, float] = (OWN_TEMPERATURE, OWN_TEMPERATURE)

    def __post_init__(self) -> None:
        object.__setattr__(self, "game", map_game(self.game))
        object.__setattr__(self, "card", map_card(self.card))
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
        temperatures = checked_temperatures(self.temperatures, self.agents)
        object.__setattr__(self, "temperatures", temperatures)

    def game_config(self) -> core.GameConfig:
        """The core game (GameConfig()) with this match's map settings."""
        return dataclasses.replace(core.GameConfig(), **self.game)

    def card_row(self, name: str) -> dict:
        """The card row ship type `name` flies in this match: the game's own with this
        match's differences."""
        return {**own_row(name), **self.card.get(name, {})}


# What a match can change between ticks (`Match.change`); the rest of a description is the
# deal's.
BRANCHED = ("agents", "card", "temperatures")
SETTINGS_ENTRIES = ("ships_per_team", "seed", "agents", "game")
# The entries added since, with what a file written before them means.
LATER_ENTRIES = {"card": {}, "temperatures": [OWN_TEMPERATURE, OWN_TEMPERATURE]}


def settings_to_json(settings: MatchSettings) -> dict:
    """A match's settings as JSON holds them (a replay's file): the entries of
    SETTINGS_ENTRIES and LATER_ENTRIES, the tuples as lists (the team sizes, the agents, a
    lineup)."""
    game = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in settings.game.items()
    }
    return {
        "ships_per_team": list(settings.ships_per_team),
        "seed": settings.seed,
        "agents": list(settings.agents),
        "game": game,
        "card": {name: dict(fields) for name, fields in settings.card.items()},
        "temperatures": list(settings.temperatures),
    }


def settings_from_json(data: dict) -> MatchSettings:
    """The settings `settings_to_json` wrote; fails saying what is wrong with them (an
    entry it does not know or lacks, a seed that is no whole number, and all that
    MatchSettings refuses). An entry of LATER_ENTRIES the data lacks takes its value there."""
    if not isinstance(data, dict):
        raise ValueError(f"match settings {data!r}: the entries {SETTINGS_ENTRIES}")
    unknown = sorted(set(data) - set(SETTINGS_ENTRIES) - set(LATER_ENTRIES))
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
    later = {name: data.get(name, value) for name, value in LATER_ENTRIES.items()}
    return MatchSettings(tuple(sizes), seed, tuple(agents), game, **later)


@dataclasses.dataclass
class NetworkSide:
    """A team played by a network: its policy (the weights, in eval mode) and precision, its
    policy config, its recurrent carry and its position offset for this game, the critic's
    support its values are decoded with (None: not known, no values shown) and the game its
    checkpoint records it was trained on (`lean.view.trained.Recorded`; None: none
    recorded)."""

    policy: object
    bf16: bool
    config: object
    carry: torch.Tensor
    offset: torch.Tensor
    support: object = None
    trained: trained.Recorded | None = None


def load_side(spec: str) -> tuple:
    """The policy of one `net:` spec (a single weights kind) on the CPU and its bf16 setting,
    as lean.eval.evaluator.load_policy gives them, the critic's support from the
    checkpoint's learn config (lean.view.predictions.learned_value_support; None when it is
    not known) and the game the checkpoint records it was trained on
    (lean.view.trained.recorded_game; None when it records none). Fails when the spec does
    not load."""
    agents = network_agents(spec)
    if len(agents) != 1:
        raise ValueError(f"{spec!r}: one weights kind per side, not {len(agents)}")
    policy, bf16 = load_policy(agents[0], "cpu")
    checkpoint = load_checkpoint(agents[0].checkpoint, "cpu")
    support = predictions.learned_value_support(checkpoint["learn_config"], policy.config)
    return policy, bf16, support, trained.recorded_game(checkpoint)


def seated(loaded: tuple, slots: int, generator: torch.Generator) -> NetworkSide:
    """A loaded policy (`load_side`) as a side: a zero carry for `slots` ships and a position
    offset drawn from `generator`."""
    policy, bf16, support, recorded = loaded
    offset = draw_position_offset(policy.config, 1, generator, "cpu")
    carry = policy.initial_carry(1, slots, "cpu")
    return NetworkSide(policy, bf16, policy.config, carry, offset, support, recorded)


NEUTRAL = (0, 0, 0)  # an action row [stick, power, fire] that flies straight, coasting, no shot


@dataclasses.dataclass(frozen=True)
class Moment:
    """A match at one tick, with all it takes to play on from there exactly as it went: the
    game state (its ship constants with it), the generator's state, the description as of
    this tick (its agents, their temperatures and its card: `BRANCHED`), each team's network
    side (the weights, the carry and the offset as of this tick; None for a scripted side),
    the flown ship and whether the game is over. The tensors are the match's own, never
    changed in place (every tick makes new ones), so keeping a moment copies only the
    generator's state."""

    state: object
    generator: torch.Tensor
    settings: MatchSettings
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
    scripted side and before the first), which the tick's frame carries.

    A match whose description tunes the ships holds the process's ship card from its deal
    until `close` (`place`); `settings` is the description as the match plays it now."""

    def __init__(self, settings: MatchSettings, pilot: int | None = None) -> None:
        self.settings = settings
        self.config = settings.game_config()
        self.generator = torch.Generator().manual_seed(settings.seed)
        sizes = settings.ships_per_team
        self.slots = sum(sizes)
        # The policies first: one is built under the game's own card (`load`). Loading draws
        # nothing from the generator; the sides are seated after the deal, team 0 first.
        loaded = [None if spec == SCRIPTED else load_side(spec) for spec in settings.agents]
        place(self, settings.card)
        try:
            self.state = game.deal(
                self.config, 1, self.slots, torch.tensor([list(sizes)]), self.generator, "cpu"
            )
            self.agent = scripted.ScriptedConfig()
            self.sides: list[NetworkSide | None] = [
                None if side is None else seated(side, self.slots, self.generator)
                for side in loaded
            ]
            self.fields: Fields = fields_of(self.state)
            self.index: IndexGrid = build(self.fields, self.config.arena_radius)
            self.ship_slots = torch.nonzero(self.state.exists[0])[:, 0]  # a ship's slot, by index
            self.pilot = self.checked_pilot(pilot)
        except BaseException:
            self.close()
            raise
        self.done = False
        self.decided: list[Heads | None] = [None, None]

    def close(self) -> None:
        """Put the game's own ship card back, when this match's tuned one is in place. The
        match plays no more after it."""
        if PLACED.match is self:
            place(self, {})

    @property
    def tick(self) -> int:
        """The ticks played so far."""
        return int(self.state.tick[0])

    def warnings(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Per team, what differs between the game its network's checkpoint records it was
        trained on and the match as it plays now (`lean.view.trained.differences`). None
        for a scripted side, a checkpoint that records no game, and a network flown on its
        training game: a warning to show, never a reason to refuse the side."""
        return tuple(
            () if side is None else trained.differences(side.trained, self.settings)
            for side in self.sides
        )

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
                side, view, state, team, self.generator, self.settings.temperatures[team]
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
            self.settings,
            sides,
            self.pilot,
            self.done,
        )

    def restore(self, moment: Moment) -> None:
        """Go back to a moment of this match: from here it plays exactly as it did then,
        under the ship card it had then."""
        place(self, moment.settings.card)
        self.state, self.done, self.pilot = moment.state, moment.done, moment.pilot
        self.generator.set_state(moment.generator)
        self.sides = [None if side is None else dataclasses.replace(side) for side in moment.sides]
        self.settings = moment.settings

    def checked_change(self, settings: MatchSettings) -> MatchSettings:
        """A description this match can play on as: its own but for the entries of BRANCHED
        (its agents, their temperatures and its card), with a card the game can fly
        (`flown_row`). Fails naming what else differs."""
        fixed = [
            field.name
            for field in dataclasses.fields(MatchSettings)
            if field.name not in BRANCHED
            and getattr(settings, field.name) != getattr(self.settings, field.name)
        ]
        if fixed:
            raise ValueError(f"{fixed} are the deal's: a match changes only {BRANCHED}")
        if settings.card:
            flown_row(settings.card)
        return settings

    def load(self, agents: tuple[str, str], current: tuple[str, str] | None = None) -> dict:
        """The policies `change` needs for these agents, by team: one per network side whose
        spec differs from `current` (the match's agents now, when not given). Fails, with
        nothing changed, when a spec is malformed or does not load.

        A policy is built under the game's own card, which this lifts the match's tuned one
        for: a state critic's scales read the process's card when the first one is built
        and are kept (lean.model.state_critic.lineup_scales)."""
        current = self.settings.agents if current is None else current
        if len(agents) != len(current):
            raise ValueError(f"agents {agents}: one per team")
        joining = {
            team: checked_agent(spec)
            for team, spec in enumerate(agents)
            if spec != SCRIPTED and spec != current[team]
        }
        if not joining:
            return {}
        tuned = PLACED.tuned if PLACED.match is self else {}
        place(self, {})
        try:
            return {team: load_side(spec) for team, spec in joining.items()}
        finally:
            place(self, tuned)

    def retune(self, tuned: dict) -> None:
        """From this tick on the ships fly this card: it goes in place and the state's ship
        constants are built again from it, as the sandbox swaps a ship's card in flight
        (lean.sandbox.world.World.set_player_type). Positions, speeds and all else are kept;
        a store or a shield above its new maximum comes down to it. Fails with nothing
        changed when the game cannot build the card."""
        before = self.settings.card
        place(self, tuned)
        try:
            constants = core.ship_constants(self.config, self.state.type)
        except BaseException:
            place(self, before)
            raise
        state = self.state.replace(constants=constants)
        self.state = state.replace(
            energy=torch.minimum(state.energy, torch.as_tensor(constants["max_energy"])),
            shield=torch.minimum(state.shield, torch.as_tensor(constants["max_shield"])),
        )
        self.settings = dataclasses.replace(self.settings, card=tuned)

    def change(self, settings: MatchSettings, loaded: dict, pilot: int | None) -> None:
        """From this tick on the match plays as `settings` (`checked_change`: its agents,
        their temperatures and its card may differ) and this ship is flown (None: none). A
        card that differs goes in place first (`retune`). A side whose spec stays keeps its
        carry and samples at the description's temperature from here; a network side
        that joins (`loaded`: its policy, from `load`) starts from a zero carry, its position
        offset drawn from the match's generator, team 0 first. A description that differs in
        nothing changes nothing: the match plays on as it would have."""
        pilot = self.checked_pilot(pilot)
        settings = self.checked_change(settings)
        if settings.card != self.settings.card:
            self.retune(settings.card)
        for team, spec in enumerate(settings.agents):
            if spec == self.settings.agents[team]:
                continue
            self.sides[team] = (
                None if spec == SCRIPTED else seated(loaded[team], self.slots, self.generator)
            )
        self.settings = settings
        self.pilot = pilot


def record(settings: MatchSettings) -> tuple[list[Snapshot], IndexGrid]:
    """A whole match's snapshots and its index texture. The process's ship card is the
    game's own again afterwards, also when the match fails."""
    match = Match(settings)
    try:
        return list(match.snapshots()), match.index
    finally:
        match.close()
