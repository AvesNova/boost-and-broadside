"""The rating ladder: one Bradley-Terry ladder per team size, games chosen by information.

Members are any agents (networks at any checkpoint and weights, scripted agents, the random
agent); the anchor (default the yardstick) is fixed at 1000 Elo, 400 Elo per factor 10 in
the odds, and a draw is half a win. Ladders of different sizes are separate: their ratings
are not compared.

`Ladder.run` plays one size in one runner call that grows as results come in (the runner's
refill): after every segment the finished games are written to the store, and while too few
games wait to start the next lot is planned from the fit so far (rating.plan_pairings: each
lot of games to the pairing whose expected information most reduces the members' variances
in excess of the target, the games scheduled but not finished counted as expected
information; when the expected information already reaches the target, the free slots take
games by the largest reduction of the total variance, as idle slots cost the same time).
Near-rated pairings carry the most information per game, so the plan links members through
each other, not only through the anchor. The call stops scheduling once the finished games
put every member's standard error within the target (or the budget is spent), and drains.
Stored games of the members under the same conditions count from the start.
"""

import csv
import dataclasses
import itertools
import math
import random
import time
from pathlib import Path

import torch

from lean.eval import runner, style
from lean.eval.rating import ELO_PER_NAT, bradley_terry_fit, plan_pairings, rank_one
from lean.eval.store import NetworkAgent, RandomAgent, ScriptedAgent


@dataclasses.dataclass
class Row:
    """One member's line of a ladder: `agent`, `rating` and `error` in Elo, `games` its games
    against the other members, `unbounded` (Ladder.unbounded: the rating is only a bound,
    held by the prior)."""

    agent: object
    rating: float
    error: float
    games: int
    unbounded: bool = False


class Ladder:
    """The ladder of `members` at `size` ships a side on the evaluator's store and game
    config. `target_elo`: the standard error every member is played to; `lot`: games per
    planned pairing step (even: the sides alternate); `settle_games`: the games after which a
    member that scored nothing or everything is unbounded (see `unbounded`); `envs`: the
    runner's environments (default the evaluator's); `refill_below`: plan more games when
    fewer than this many scheduled games wait to start (default a quarter of the
    environments)."""

    def __init__(
        self,
        evaluator,
        members: list,
        size: int,
        *,
        anchor=None,
        target_elo: float = 30.0,
        lot: int = 8,
        envs: int | None = None,
        refill_below: int | None = None,
        settle_games: int = 64,
        log=None,
    ):
        self.evaluator, self.size = evaluator, size
        self.anchor = anchor or ScriptedAgent.of()
        # The anchor first: the fit holds member 0 at 1000.
        members = [self.anchor] + [
            agent for agent in dict.fromkeys(members) if agent != self.anchor
        ]
        self.members = members
        self.number = {agent.id: index for index, agent in enumerate(members)}
        self.target_variance = (target_elo / ELO_PER_NAT) ** 2
        self.target_elo, self.lot = target_elo, lot
        self.envs = envs or evaluator.envs
        self.refill_below = refill_below or max(lot, self.envs // 4)
        self.pairs = list(itertools.combinations(range(len(members)), 2))
        self.log, self.settle_games = log, settle_games
        count = len(members)
        # Per ordered pair of members (A, B): games and A's score, stored games first.
        self.games = torch.zeros(count, count, dtype=torch.float64)
        self.score = torch.zeros(count, count, dtype=torch.float64)
        self.conditions = evaluator.store.add_conditions(evaluator.game_config, (size, size))
        for agent in members:
            evaluator.store.add_agent(agent)
        for a, b, games, score in evaluator.store.pairing_totals(self.conditions):
            if a in self.number and b in self.number and a != b:
                self.games[self.number[a], self.number[b]] += games
                self.score[self.number[a], self.number[b]] += score
        self.stored = int(self.games.sum())
        self.played = 0

    def fit(self, extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(ratings, covariance) in nats from the games so far (rating.bradley_terry_fit), the
        anchor at 0; with `extra` (members, members) games scheduled but not finished, their
        expected information added to the covariance."""
        games = self.games + self.games.T
        score = self.score + (self.games.T - self.score.T)
        results = [
            (a, b, float(games[a, b]), float(score[a, b])) for a, b in self.pairs if games[a, b] > 0
        ]
        rating, covariance = bradley_terry_fit(results, len(self.members), anchor=0)
        if extra is not None:
            for a, b in self.pairs:
                count = float(extra[a, b] + extra[b, a])
                if count > 0:
                    p = float(torch.sigmoid(rating[a] - rating[b]))
                    covariance = rank_one(covariance, a, b, count * p * (1.0 - p))
        return rating, covariance

    def table(self) -> list[Row]:
        """The members' rows, highest rating first."""
        rating, covariance = self.fit()
        errors = covariance.diagonal().clamp(min=0.0).sqrt() * ELO_PER_NAT
        games = (self.games + self.games.T).sum(1)
        unbounded = self.unbounded()
        rows = [
            Row(agent, float(rating[index]) * ELO_PER_NAT + 1000.0, float(errors[index]),
                int(games[index]), bool(unbounded[index]))
            for index, agent in enumerate(self.members)
        ]  # fmt: skip
        return sorted(rows, key=lambda row: -row.rating)

    def unbounded(self) -> torch.Tensor:
        """(members,) bool: members with at least `settle_games` games that scored nothing
        or everything (the random agent, typically): their rating is only a bound, so their
        error does not count towards the target and no games are planned for them."""
        games = (self.games + self.games.T).sum(1)
        score = (self.score + (self.games.T - self.score.T)).sum(1)
        return (games >= self.settle_games) & ((score == 0) | (score == games))

    def targets(self, variance: float) -> torch.Tensor:
        """Per member the variance to reach: `variance`, infinite for unbounded members."""
        return torch.where(self.unbounded(), math.inf, variance).double()

    def within_target(self) -> bool:
        _, covariance = self.fit()
        return bool(
            (covariance.diagonal() <= self.targets(self.target_variance) * (1.0 + 1e-9)).all()
        )

    def plan(self, games: int, pending: torch.Tensor) -> list[tuple[int, int, int]]:
        """`games` new games as (member A, member B, side) by expected information
        (rating.plan_pairings), `pending` (members, members) the games scheduled but not
        finished: first to the target, then (the expected information may already reach it
        while the slots would stand idle) the rest by the largest reduction of the total
        variance. Each lot alternates the sides."""
        planned = []
        extra = pending.clone()
        unbounded = self.unbounded()
        pairs = [pair for pair in self.pairs if not (unbounded[pair[0]] or unbounded[pair[1]])]
        for target in (self.target_variance, 0.0):
            wanted = games - len(planned)
            if wanted < self.lot:
                break
            rating, covariance = self.fit(extra)
            added = plan_pairings(rating, covariance, pairs, self.targets(target), wanted, self.lot)
            for (a, b), count in zip(pairs, added, strict=True):
                planned += [(a, b, number % 2) for number in range(count)]
                extra[a, b] += count
        return planned

    def queue_of(self, planned, index: dict, nets: dict) -> runner.Queue:
        rows = []
        for a, b, side in planned:
            seat_a = self.evaluator.seat(self.members[a], index, nets)
            seat_b = self.evaluator.seat(self.members[b], index, nets)
            rows.append((seat_a[0], seat_b[0], side, self.size, self.size, seat_a[1], seat_b[1]))
        columns = torch.tensor(rows, dtype=torch.long).reshape(-1, 7)
        return runner.Queue(*columns.unbind(-1))

    def run(self, budget: int | None = None, seconds: float | None = None) -> list[Row]:
        """Play until every member's standard error is within the target, `budget` new games
        are scheduled or `seconds` pass (no game starts after; started games finish); returns
        table()."""
        evaluator, store = self.evaluator, self.evaluator.store
        if self.within_target():
            return self.table()
        index, nets = {}, {}
        for agent in self.members:
            if isinstance(agent, NetworkAgent):
                nets[agent] = len(nets)
            elif isinstance(agent, ScriptedAgent):
                index[agent] = len(index)
        loaded = [evaluator.policy(agent) for agent in nets]
        if len({repr(policy.config) for policy, _ in loaded}) > 1:
            raise ValueError("a ladder's networks must share one architecture")
        count = len(self.members)
        pending = torch.zeros(count, count, dtype=torch.float64)
        schedule = []  # per queue index: (member A, member B, side)
        written = set()
        started = time.perf_counter()
        spent = 0

        def take(planned) -> runner.Queue:
            nonlocal spent
            random.Random(evaluator.seed + len(schedule)).shuffle(planned)
            for a, b, _ in planned:
                pending[a, b] += 1
            schedule.extend(planned)
            spent += len(planned)
            return self.queue_of(planned, index, nets)

        def write(indices, results, lengths, styles, margins) -> None:
            groups = {}
            measures = style.measures(styles, evaluator.game_config.tick_length)
            for position, queue_index in enumerate(indices):
                if queue_index in written:
                    continue
                written.add(queue_index)
                a, b, side = schedule[queue_index]
                result = results[position]
                groups.setdefault((a, b), []).append(
                    (side, result, lengths[position], measures[position], margins[position])
                )
                pending[a, b] -= 1
                self.games[a, b] += 1
                self.score[a, b] += (
                    1.0 if result == runner.A_WON else (0.5 if result == runner.DRAW else 0.0)
                )
                self.played += 1
            for (a, b), rows in groups.items():
                sides, results_, lengths_, styles_, margins_ = zip(*rows, strict=True)
                store.add_games(
                    self.members[a].id, self.members[b].id, self.conditions,
                    sides, results_, lengths_, styles_, margins_,
                )  # fmt: skip

        def remaining() -> int:
            return math.inf if budget is None else budget - spent

        def refill(records: runner.Records):
            write(
                records.index.tolist(), records.result.tolist(), records.length.tolist(),
                records.style, records.margin.tolist(),
            )  # fmt: skip
            waiting = int(pending.sum())
            if self.within_target() or remaining() <= 0:
                return None  # no game starts from here; the started ones finish
            if waiting - self.envs >= self.refill_below:
                return runner.Queue(*[torch.zeros(0, dtype=torch.long)] * 5)
            wanted = int(min(self.envs + 2 * self.refill_below - waiting, remaining()))
            planned = self.plan(wanted, pending)
            if self.log is not None:
                rows = self.table()
                worst = max([row.error for row in rows if not row.unbounded] or [0.0])
                self.log(
                    f"{self.size}v{self.size}: {self.played} played, {waiting} waiting, "
                    f"+{len(planned)} planned, largest error {worst:.1f} Elo, "
                    f"{time.perf_counter() - started:.0f} s"
                )
            if not planned:
                return (
                    None if waiting == 0 else runner.Queue(*[torch.zeros(0, dtype=torch.long)] * 5)
                )
            return take(planned)

        first = self.plan(int(min(self.envs + self.refill_below, remaining())), pending)
        if not first:
            return self.table()
        queue = take(first)
        outcome = runner.play(
            evaluator.game_config,
            queue,
            evaluator.scripted_table(index),
            [policy for policy, _ in loaded],
            bf16=[precision for _, precision in loaded],
            envs=self.envs,
            segment=evaluator.segment,
            seconds=seconds,
            compiled=evaluator.compiled,
            seed=evaluator.seed + store.total_games(),
            progress=evaluator.progress,
            minimum_envs=self.envs,
            refill=refill,
            scripted_seats=any(not isinstance(agent, NetworkAgent) for agent in self.members),
        )
        played = (outcome.result >= 0).nonzero().squeeze(-1)
        write(
            played.tolist(), outcome.result[played].tolist(), outcome.length[played].tolist(),
            outcome.style[played], outcome.margin[played].tolist(),
        )  # fmt: skip
        return self.table()


def name_of(agent) -> str:
    if isinstance(agent, NetworkAgent):
        return f"net {agent.checkpoint} ({agent.weights})"
    if isinstance(agent, RandomAgent):
        return "random"
    return "scripted (yardstick)" if agent == ScriptedAgent.of() else "scripted"


def write_table(path, size: int, rows: list[Row]) -> None:
    """The ladder's rows as CSV: size, agent id, name, rating, error (Elo), games."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["size", "agent", "name", "rating", "error", "games", "unbounded"])
        for row in rows:
            writer.writerow(
                [f"{size}v{size}", row.agent.id, name_of(row.agent), f"{row.rating:.1f}",
                 f"{row.error:.1f}", row.games, int(row.unbounded)]
            )  # fmt: skip


def format_table(size: int, rows: list[Row]) -> str:
    lines = [f"{size}v{size}  rating     error  games  agent"]
    for row in rows:
        lines.append(
            f"      {row.rating:8.1f} +- {row.error:5.1f}  {row.games:5d}  {row.agent.id} "
            f"{name_of(row.agent)}{' (unbounded: scored all or nothing)' if row.unbounded else ''}"
        )
    return "\n".join(lines)
