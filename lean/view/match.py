"""A match to watch: one lean game at batch size 1, stepped tick by tick into snapshots.

Each team is a side: the default scripted agent (ScriptedConfig(), the yardstick) or a
network from an agent spec `net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]`
(lean.eval.store.network_agents, ema by default). A network side is loaded and stepped as the
evaluation runner plays its seats: the policy from lean.eval.evaluator.load_policy (the
checkpoint's model config, `nearest` applied), run through lean.model.agent.network_step on
the team's view (lean.game.observe), its recurrent carry zeroed at the deal and carried from
tick to tick, a position offset drawn once per game (scaled by the network's offset_span),
the joint action sampled from its logits. The scripted agent decides for every ship in one
call; each team's ships take their own side's moves. The game half of the tick is
lean.game.tick.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Iterator

import torch

from lean import game, scripted
from lean.contract import split_joint
from lean.eval.evaluator import load_policy
from lean.eval.store import network_agents
from lean.game import card, core
from lean.model import draw_position_offset
from lean.model.agent import network, network_step

from .index_map import IndexGrid, build
from .snapshot import Fields, Snapshot, fields_of, snapshot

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


@dataclasses.dataclass
class NetworkSide:
    """A team played by a network: the Network (weights and precision), its policy config,
    its recurrent carry and its position offset for this game."""

    network: object
    config: object
    carry: torch.Tensor
    offset: torch.Tensor


def network_side(spec: str, slots: int, generator: torch.Generator) -> NetworkSide:
    """The network side of one `net:` spec (a single weights kind) on the CPU, with a zero
    carry for `slots` ships and a position offset drawn from `generator`."""
    agents = network_agents(spec)
    if len(agents) != 1:
        raise ValueError(f"{spec!r}: one weights kind per side, not {len(agents)}")
    policy, bf16 = load_policy(agents[0], "cpu")
    offset = draw_position_offset(policy.config, 1, generator, "cpu")
    return NetworkSide(
        network(policy, bf16), policy.config, policy.initial_carry(1, slots, "cpu"), offset
    )


class Match:
    """One game on the CPU. `snapshots()` yields the deal's snapshot, then one per tick to
    the end (the last carries the result); `index` is the deal's index texture for the
    fields."""

    def __init__(self, settings: MatchSettings) -> None:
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

    def decide(self, state) -> torch.Tensor:
        """(1, N, 3) the tick's moves: each team's ships from its own side."""
        action = torch.zeros((1, self.slots, 3), dtype=torch.long)
        if any(side is None for side in self.sides):
            uniforms = scripted.draw_uniforms(1, self.slots, self.generator, "cpu")
            action, _ = scripted.decide(self.agent, state, None, None, uniforms)
        for team, side in enumerate(self.sides):
            if side is None:
                continue
            view = game.observe(self.config, state, team)
            step = network_step(side.network, view, side.carry, side.offset, self.generator)
            side.carry = step.carry
            mine = (state.team == team)[..., None]
            action = torch.where(mine, split_joint(step.joint), action)
        return action

    @torch.no_grad()
    def snapshots(self) -> Iterator[Snapshot]:
        """The deal, then every tick until the game ends."""
        config, state = self.config, self.state
        yield snapshot(config, state, fields=self.fields)
        while True:
            action = self.decide(state)
            previous = state
            state, out = game.tick(config, state, action, self.generator)
            self.state = state
            yield snapshot(config, state, step_out=out, previous=previous, fields=self.fields)
            if bool(out.done[0]):
                return


def record(settings: MatchSettings) -> tuple[list[Snapshot], IndexGrid]:
    """A whole match's snapshots and its index texture."""
    match = Match(settings)
    return list(match.snapshots()), match.index
