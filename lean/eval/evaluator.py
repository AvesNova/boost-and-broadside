"""Evaluation jobs on the store: play what is missing, allocate adaptively, report, rate.

A pairing is (agent A, agent B, (A's ships, B's ships)) under the evaluator's game config.
A job reads what the store holds for its pairings and plays only the missing games, sides
alternated so that each agent plays both teams equally. Every game with a network is one
shuffled queue and one runner call (the runner routes each seat to its agent, as the
training league routes its environments to its members), whatever the pairings: networks
against scripted agents and against each other. Scripted-only games are a call of their own
(the runner's fused scripted tick: in a network call they would pay the network tick's
per-environment costs). Networks of different architectures share a call (the runner gives
each its own part of the carry and its own position-offset span, and stacks only networks of
one config). A call's games are padded to its largest ship count, so calls are also split by
ship bucket
(`ship_bucket`: a game's total ships up to the next power of two, so no game is padded to
more than twice its ships; one compiled graph covers every bucket).
"""

import dataclasses
import math
import random

import torch

from lean import model
from lean.eval import runner, style
from lean.eval.rating import allocate, bradley_terry, standard_error
from lean.eval.store import NetworkAgent, RandomAgent, ScriptedAgent, SobolStream, Store
from lean.learn import load_checkpoint, policy_weights
from lean.scripted import ScriptedConfig
from lean.scripted.parameters import SAMPLED, box_point

# The fewest environments a runner call takes when its queue has the games (laptop 4070: a
# 7-agent ladder of 128 games per pairing ran in about half the time at 2,048 as at 256;
# lean/eval/NOTES.md, "Numbers").
MINIMUM_ENVS = 2048


def ship_bucket(ships: int) -> int:
    """The smallest power of two at least `ships`: a game of N ships shares a runner call
    with games of up to that many (padded to the call's largest)."""
    return 1 << max(0, ships - 1).bit_length()


class Evaluator:
    """Jobs on one store under one game config (a new config is new conditions and a new
    compiled graph). `envs` environments per runner call at most, `minimum_envs` at least
    (fewer only for a shorter queue; the runner's minimum_envs: below the GPU's saturation
    more environments cost little, so a short job takes this many rather than 16 games per
    slot), `compiled` torch.compile's tick (default on a GPU), `seed` the base of every
    call's seed (offset by the games stored, so no two calls replay the same draws)."""

    def __init__(
        self,
        store: Store,
        game_config,
        *,
        device=None,
        envs: int = 4096,
        minimum_envs: int = MINIMUM_ENVS,
        compiled: bool | None = None,
        segment: int = 32,
        seed: int = 0,
        seconds: float | None = None,
        progress=None,
    ):
        self.store, self.game_config = store, game_config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.envs, self.segment, self.seed, self.seconds, self.progress = (
            envs,
            segment,
            seed,
            seconds,
            progress,
        )
        self.compiled = self.device.type == "cuda" if compiled is None else compiled
        self.minimum_envs = minimum_envs
        self.policies = {}

    def policy(self, agent: NetworkAgent) -> tuple:
        """(the agent's lean.model.Policy, its precision: the bf16 setting it was trained with);
        the checkpoint's model config, with the agent's ship_attention_nearest when set, playing
        at the agent's aggression dial or level weights (ValueError for a dial other than 1 on
        a network trained without the dial's input, or level weights not matching the
        network's aggression_level_inputs)."""
        if agent.id not in self.policies:
            checkpoint = load_checkpoint(agent.checkpoint, self.device)
            config = checkpoint["model_config"]
            if agent.ship_attention_nearest is not None:
                config = dataclasses.replace(
                    config, ship_attention_nearest=agent.ship_attention_nearest
                )
            policy = model.Policy(config).to(self.device)
            policy.load_state_dict(policy_weights(checkpoint, agent.weights))
            if agent.aggression != 1.0:
                if not config.aggression_input:
                    raise ValueError(
                        f"{agent.checkpoint} was trained without the aggression dial: it plays "
                        f"only at aggression 1, not {agent.aggression}"
                    )
                policy.log_aggression.fill_(math.log(agent.aggression))
            if agent.levels is not None:
                if len(agent.levels) != config.aggression_level_inputs:
                    raise ValueError(
                        f"{agent.checkpoint} has {config.aggression_level_inputs} level "
                        f"weights (aggression_level_inputs), not the {len(agent.levels)} of "
                        f"levels={'/'.join(f'{weight:g}' for weight in agent.levels)}"
                    )
                policy.log_aggression.copy_(torch.tensor(agent.levels, device=self.device).log())
            self.policies[agent.id] = (policy.eval(), checkpoint["learn_config"]["bf16"])
        return self.policies[agent.id]

    @staticmethod
    def seat(agent, index: dict, nets: dict) -> tuple[int, int]:
        """(the scripted table row, the network index or runner.SCRIPTED / runner.RANDOM) of a
        seat the agent plays."""
        if isinstance(agent, RandomAgent):
            return 0, runner.RANDOM
        return index.get(agent, 0), nets.get(agent, runner.SCRIPTED)

    def scripted_table(self, index: dict) -> torch.Tensor:
        """The scripted agents' vectors in the order of `index` (the yardstick's alone when
        empty)."""
        return torch.tensor(
            [agent.values for agent in index] or [ScriptedAgent.of().values],
            dtype=torch.float32,
            device=self.device,
        )

    def conditions(self, sizes) -> tuple[str, str]:
        """(the conditions of `sizes`, the mirrored ones: the seats' team sizes swapped)."""
        return (
            self.store.add_conditions(self.game_config, sizes),
            self.store.add_conditions(self.game_config, (sizes[1], sizes[0])),
        )

    def counts(self, agent_a, agent_b, sizes) -> dict[str, int]:
        """A's games against B with A on `sizes[0]` ships, from both orientations (B's games
        against A are stored under the mirrored sizes)."""
        return self.store.counts(agent_a.id, agent_b.id, *self.conditions(sizes))

    def ensure(self, requests: list[tuple]) -> list[dict[str, int]]:
        """Play until each request (agent A, agent B, sizes, games) has at least `games` games
        in the store; returns each pairing's counts (as `counts`)."""
        groups = {}  # by whether a network plays (else scripted only) and ship bucket
        for agent_a, agent_b, sizes, games in requests:
            have = self.counts(agent_a, agent_b, sizes)
            missing = games - have["games"]
            if missing <= 0:
                continue
            # Sides: A's games as team 0 brought as near half of the total as the new games allow.
            team_zero = min(
                missing, max(0, math.ceil((have["games"] + missing) / 2) - have["as_team_zero"])
            )
            sides = [0] * team_zero + [1] * (missing - team_zero)
            networks = any(isinstance(agent, NetworkAgent) for agent in (agent_a, agent_b))
            key = (networks, ship_bucket(sizes[0] + sizes[1]))
            groups.setdefault(key, []).append((agent_a, agent_b, tuple(sizes), sides))
        for entries in groups.values():
            self._play_group(entries)
        return [self.counts(agent_a, agent_b, sizes) for agent_a, agent_b, sizes, _ in requests]

    def _play_group(self, entries) -> None:
        index = {}  # each scripted agent's row of the table, in order of first appearance
        nets = {}  # each network's index in the call, likewise
        for agent_a, agent_b, _, _ in entries:
            for agent in (agent_a, agent_b):
                if isinstance(agent, RandomAgent):
                    continue
                table = nets if isinstance(agent, NetworkAgent) else index
                if agent not in table:
                    table[agent] = len(table)
        table = self.scripted_table(index)
        games = []  # (entry, a, b, side, size_a, size_b, net_a, net_b)
        for number, (agent_a, agent_b, sizes, sides) in enumerate(entries):
            seats = [self.seat(agent, index, nets) for agent in (agent_a, agent_b)]
            for side in sides:
                games.append(
                    (
                        number,
                        seats[0][0],
                        seats[1][0],
                        side,
                        sizes[0],
                        sizes[1],
                        seats[0][1],
                        seats[1][1],
                    )
                )
        seed = self.seed + self.store.total_games()
        random.Random(seed).shuffle(games)
        columns = torch.tensor(games, dtype=torch.long)
        queue = runner.Queue(*columns[:, 1:].unbind(-1))
        loaded = [self.policy(agent) for agent in nets]
        outcome = runner.play(
            self.game_config,
            queue,
            table,
            [policy for policy, _ in loaded],
            bf16=[precision for _, precision in loaded],
            envs=self.envs,
            segment=self.segment,
            seconds=self.seconds,
            compiled=self.compiled,
            seed=seed,
            progress=self.progress,
            minimum_envs=self.minimum_envs,
        )
        # The played games grouped by entry in one sort (not a scan of the queue per entry).
        played = (outcome.result >= 0).nonzero().squeeze(-1)
        played = played[torch.argsort(columns[played, 0], stable=True)]
        counts = torch.bincount(columns[played, 0], minlength=len(entries)).tolist()
        sides, results = columns[played, 3].tolist(), outcome.result[played].tolist()
        lengths = outcome.length[played].tolist()
        margins = outcome.margin[played].tolist()
        styles = style.measures(outcome.style[played], self.game_config.tick_length)
        start = 0
        for (agent_a, agent_b, sizes, _), count in zip(entries, counts, strict=True):
            self.store.add_agent(agent_a)
            self.store.add_agent(agent_b)
            conditions = self.store.add_conditions(self.game_config, sizes)
            end = start + count
            self.store.add_games(
                agent_a.id,
                agent_b.id,
                conditions,
                sides[start:end],
                results[start:end],
                lengths[start:end],
                styles[start:end],
                margins[start:end],
            )
            start = end

    def adaptive(
        self,
        pairings: list[tuple],
        *,
        target_error: float | None = None,
        budget: int | None = None,
        round_games: int | None = None,
    ) -> list[dict]:
        """Play rounds until every pairing's standard error (rating.standard_error) is at most
        `target_error` or `budget` new games are spent (at least one of the two). Each round
        (`round_games`, default 16 x envs) goes where the error is largest (rating.allocate),
        stored games counted first. Returns `report(pairings)`."""
        if target_error is None and budget is None:
            raise ValueError("give a target standard error, a game budget or both")
        round_games = round_games or 16 * self.envs
        spent = 0
        while True:
            rows = self.report(pairings)
            if target_error is not None and all(row["error"] <= target_error for row in rows):
                return rows
            if budget is not None and spent >= budget:
                return rows
            lot = round_games if budget is None else min(round_games, budget - spent)
            # (wins plus half the draws, games): a pairing without games has no score rate.
            stats = [(row["wins"] + 0.5 * row["draws"], row["games"]) for row in rows]
            if target_error is not None:
                # No pairing already within the target takes games.
                open_rows = [index for index, row in enumerate(rows) if row["error"] > target_error]
                added_open = allocate([stats[index] for index in open_rows], lot)
                added = [0] * len(rows)
                for index, extra in zip(open_rows, added_open, strict=True):
                    added[index] = extra
            else:
                added = allocate(stats, lot)
            if sum(added) == 0:
                return rows
            self.ensure(
                [
                    (a, b, sizes, row["games"] + extra)
                    for (a, b, sizes), row, extra in zip(pairings, rows, added, strict=True)
                    if extra > 0
                ]
            )
            spent += sum(added)

    def report(self, pairings: list[tuple]) -> list[dict]:
        """Per pairing (agent A, agent B, sizes): games, wins, draws, losses (A's), A's score
        (wins plus half the draws, a rate) and its standard error."""
        rows = []
        for agent_a, agent_b, sizes in pairings:
            counts = self.counts(agent_a, agent_b, sizes)
            score = counts["wins"] + 0.5 * counts["draws"]
            games = counts["games"]
            rows.append(
                {
                    **counts,
                    "score": score / games if games else math.nan,
                    "error": standard_error(score, games),
                }
            )
        return rows

    def elo(self, sizes, anchor=None, agents=None) -> list[tuple[str, float, float]]:
        """Bradley-Terry Elo of every agent with games under (the game config, `sizes`; games
        stored under the mirrored sizes count turned round), or of `agents` only: (id, Elo,
        standard error), `anchor` (default the yardstick when it played, else the first agent)
        at 1000."""
        totals = self.store.pairing_totals(*self.conditions(sizes))
        wanted = None if agents is None else {agent.id for agent in agents}
        totals = [
            row for row in totals if wanted is None or (row[0] in wanted and row[1] in wanted)
        ]
        ids = sorted({row[0] for row in totals} | {row[1] for row in totals})
        if not ids:
            return []
        anchor_id = (anchor or ScriptedAgent.of()).id
        if anchor_id not in ids:
            anchor_id = ids[0]
        number = {identity: position for position, identity in enumerate(ids)}
        results = [(number[a], number[b], games, score) for a, b, games, score in totals]
        ratings, errors = bradley_terry(results, len(ids), anchor=number[anchor_id])
        return sorted(zip(ids, ratings, errors, strict=True), key=lambda row: -row[1])

    def sobol_candidates(
        self,
        name: str,
        count: int,
        seed: int = 0,
        centre: ScriptedConfig | None = None,
        spread: float = 1.0,
    ) -> list[ScriptedAgent]:
        """The next `count` points of the Sobol stream `name` as scripted agents: each
        sampled row (lean.scripted.parameters.SAMPLED) on its persona box at `spread` around
        `centre` (default the yardstick), the fixed rows at the centre's values."""
        centre = centre or ScriptedConfig()
        points = SobolStream(self.store, name, len(SAMPLED), seed).next(count)
        drawn = box_point(centre, points, spread)
        agents = []
        for index in range(count):
            values = dict(centre.values)
            values.update({row: float(drawn[row][index]) for row in SAMPLED})
            agent = ScriptedAgent.of(ScriptedConfig(values))
            self.store.add_agent(agent)
            agents.append(agent)
        return agents
