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
from collections.abc import Iterator

import torch

from lean import game, scripted
from lean.contract import split_joint
from lean.eval.evaluator import load_policy
from lean.eval.store import network_agents
from lean.game import core
from lean.model import draw_position_offset
from lean.model.agent import network, network_step

from .index_map import IndexGrid, build
from .snapshot import Fields, Snapshot, fields_of, snapshot

SCRIPTED = "scripted"


@dataclasses.dataclass(frozen=True)
class MatchSettings:
    """One match: ships per team, seed, fields on or off, the tracking circle on or off, and
    each team's agent (`agents`: "scripted" or a `net:` spec, team 0 first)."""

    ships_per_team: tuple[int, int] = (4, 4)
    seed: int = 0
    fields: bool = True
    tracking: bool = True
    agents: tuple[str, str] = (SCRIPTED, SCRIPTED)

    def game_config(self) -> core.GameConfig:
        """The core game (GameConfig()) with this match's switches."""
        config = core.GameConfig()
        if not self.fields:
            config = dataclasses.replace(config, field_count=0)
        if not self.tracking:
            config = dataclasses.replace(config, fog_tracking=False)
        return config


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
