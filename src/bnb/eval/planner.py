"""The shared planner: which games a rating job plays next, chosen from the whole pool's fit.

One size's job runs in runner calls. Per call: the bucket (here one team size, n-vs-n games),
the roster (the networks to load, at most `roster_limit`; scripted and random agents need no
load and the anchor is always in) and the games: lots of LOT (sides alternating), each to the
pairing whose expected Fisher information most reduces the objective, the covariance updated
after each lot (rank one, rating.plan_contrasts) and the games scheduled but not finished
counted as expected information. After every segment the finished games go to the size's
store and into the in-memory pool; when the waiting games run low the size is refitted from
the whole pool (leaderboard.fit_size), the stop rule is checked and the next lots planned.
The call stops scheduling when the objective is met, the size's cap of new games is spent or
the roster no longer holds the most informative opponents (then the next call takes a new
roster), and drains.

Opponents come from the pool: for each agent being rated, every other agent the size's fit
rates is a candidate, ranked by the objective's gain from one lot against it under the
current fit (near-rated agents carry the most information per game). An agent the fit has
not placed (no games, or unratable) is seeded until it is placed: against its partners in the
objective (the arm test: the other side's agent), then by its record against placed agents
(games against other unplaced agents, e.g. its partners, say nothing about where it sits in
the pool): upward from the strongest agent it has beaten when it won every game, downward
when it lost every game, else against the anchor and agents at a spread of rating levels
(SizePlanner.seeding). A size whose objective needs an agent placed stops when the agent is
beyond the pool (it won or lost every game against placed agents, PAIR_GAMES of them against
the pool's strongest or weakest playable agent: no game here can place it) or after
UNPLACED_GAMES new games of it without placing it. Every call writes
its agents' rows to the store, as the pool reads only games whose agents have a row.

The objective is the only per-use piece: `ArmTest` (the variance of the decision gap
ema(arm) - ema(control)) and `Leaderboard` (every member's standard error).
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from bnb.eval import runner, style
from bnb.eval.leaderboard import SizeFit, fit_size
from bnb.eval.rating import ELO_PER_NAT, lot_gains, plan_contrasts, rank_one
from bnb.eval.sd_elo import ANCHOR, ANCHOR_ELO, Pool, canonical
from bnb.eval.store import PARAMETERS, NetworkAgent, RandomAgent, ScriptedAgent

LOT = 8
# Games of an agent the fit has not placed use only sizes with larger side : smaller side at most
# this (even sizes always qualify), so they stay informative (size_allowed).
SEEDING_RATIO = 1.15
# The leaderboard's target: every member's standard error in Elo.
TARGET_ELO = 50.0
# The arm test's target per size: the standard error in Elo of the decision gap, about the
# 25th percentile of the measured |gap| at the size divided by Z99 (a quarter of the gaps
# seen would be decided at it).
ARM_TARGET_ELO = {1: 7.0, 4: 12.0, 16: 30.0, 64: 50.0}
# Two-sided 99% normal quantile: the arm test's interval, checked after every refill.
Z99 = 2.5758293035489004
# New games per size at most (stored games count towards the objective but not the cap).
BUDGET = {1: 6000, 4: 6000, 16: 3000, 64: 2500}
# Networks loaded per runner call.
ROSTER_LIMIT = 8
# An unplaced agent is seeded against the anchor and agents at this many rating levels.
SEEDING_LEVELS = 4
# Lots waiting at once per seeding pairing while the agent is unplaced.
SEEDING_LOTS = 2
# New games scheduled for an agent at a size while it is unplaced, at most: then its seeding
# stops, and a size whose objective needs the agent placed stops ("unplaced").
UNPLACED_GAMES = 512
# Direct games per size at least between the objective's pairs (the arm test: arm[i] against
# control[i], and the decision pair), stored games counted.
PAIR_GAMES = 32
# A call ends for a new roster when the best pairing inside its roster gains less than this
# share of the best pairing in the whole pool (after at least a call's width of games).
REFRESH_SHARE = 0.5
# Variance given to an unplaced agent's rating (it enters no objective term until placed).
PRIOR_ELO = 1000.0


def budget_for(size: int) -> int:
    return BUDGET.get(size, 6000 if size < 16 else 3000 if size < 64 else 2500)


def arm_target_for(size: int) -> float:
    """The arm test's target at `size`: ARM_TARGET_ELO's, else the target of the largest
    listed size below it (the smallest listed size's below all of them)."""
    below = [listed for listed in ARM_TARGET_ELO if listed <= size]
    return ARM_TARGET_ELO[max(below) if below else min(ARM_TARGET_ELO)]


def envs_for(size: int) -> int:
    """Environments per call: 2,048 below 16v16, 1,024 below 32v32, 512 from there."""
    return 2048 if size < 16 else 1024 if size < 32 else 512


def store_name(n: int, m: int) -> str:
    """The store a game is written to: equal sizes to their size's store, others to the
    SD-Elo store (all are read together as the pool)."""
    return f"store-{n}v{m}.sqlite" if n == m else "store-sd-elo.sqlite"


def size_allowed(n: int, m: int, placed: bool) -> bool:
    """Whether a game of n against m ships may be planned: games of an agent the fit has not
    placed keep the larger side at most SEEDING_RATIO times the smaller (equal sizes always
    qualify)."""
    return placed or max(n, m) <= SEEDING_RATIO * min(n, m)


class Agents:
    """The playable agents of a pool directory, resolved lazily: a network by a stored
    checkpoint path that exists and still hashes to its id, a scripted agent by its stored
    parameters (read-only), the random agent as is. `extra` agents (the ones being rated) are
    known from the start."""

    def __init__(self, directory: Path, pool: Pool, extra=()):
        self.directory, self.pool = directory, pool
        self.known = {agent.id: agent for agent in extra}
        self.missing: set[str] = set()

    def kind(self, identity: str) -> str | None:
        if identity in self.known:
            agent = self.known[identity]
            return {ScriptedAgent: "scripted", RandomAgent: "random"}.get(type(agent), "network")
        return self.pool.kinds.get(identity)

    def available(self, identity: str) -> bool:
        """Cheap check (no hashing): a network with a stored checkpoint path that exists."""
        if identity in self.known:
            return True
        if identity in self.missing:
            return False
        if self.kind(identity) == "network":
            return any(
                Path(spec["checkpoint"]).is_file() for spec in self.pool.agents.get(identity, [])
            )
        return self.kind(identity) in ("scripted", "random")

    def agent(self, identity: str):
        """The agent object, or None when it cannot be played (checked once)."""
        if identity in self.known:
            return self.known[identity]
        if identity in self.missing:
            return None
        agent = None
        kind = self.kind(identity)
        if kind == "random":
            agent = RandomAgent()
        elif kind == "scripted":
            agent = self.scripted(identity)
        elif kind == "network":
            for spec in self.pool.agents.get(identity, []):
                if Path(spec["checkpoint"]).is_file():
                    candidate = NetworkAgent.of(spec)
                    if candidate.id == identity:
                        agent = candidate
                        break
        if agent is None:
            self.missing.add(identity)
        else:
            self.known[identity] = agent
        return agent

    def scripted(self, identity: str) -> ScriptedAgent | None:
        for path in sorted(self.directory.glob("store-*.sqlite")):
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute(
                    "SELECT description FROM agents WHERE id = ? AND kind = 'scripted'",
                    (identity,),
                ).fetchone()
            if row is not None:
                description = json.loads(row[0])
                agent = ScriptedAgent(tuple(description[name] for name in PARAMETERS))
                if agent.id == identity:
                    return agent
        return None

    def network(self, identity: str) -> bool:
        return self.kind(identity) == "network"


@dataclass
class State:
    """One size's fit as the planner reads it: `members` (the fit's rated members, the anchor
    first, then the unplaced agents being rated), `rating` (members,) and `covariance`
    (members, members) in nats (the anchor at 0 with variance 0; an unplaced agent at 0 with
    variance PRIOR_ELO squared, uncorrelated), `placed` the rated members."""

    result: SizeFit
    members: list[str]
    rating: torch.Tensor
    covariance: torch.Tensor
    placed: set[str]
    anchor: str

    @classmethod
    def of(cls, result: SizeFit, extra, anchor: str = ANCHOR) -> State:
        rated = [member for member in result.members if member != anchor]
        members = [anchor] + rated + [a for a in dict.fromkeys(extra) if a not in rated + [anchor]]
        count = len(members)
        rating = torch.zeros(count, dtype=torch.float64)
        covariance = torch.zeros(count, count, dtype=torch.float64)
        if result.usable:
            fit = result.fit
            columns = [fit.design.bases[member] for member in rated]
            rating[1 : 1 + len(rated)] = torch.from_numpy(fit.beta[columns])
            covariance[1 : 1 + len(rated), 1 : 1 + len(rated)] = torch.from_numpy(
                fit.covariance[np.ix_(columns, columns)]
            )
        for index in range(1 + len(rated), count):
            covariance[index, index] = (PRIOR_ELO / ELO_PER_NAT) ** 2
        placed = set(rated) | ({anchor} if result.usable else set())
        return cls(result, members, rating, covariance, placed, anchor)

    @property
    def index(self) -> dict[str, int]:
        return {member: number for number, member in enumerate(self.members)}

    def elo(self, member: str) -> float | None:
        if member not in self.placed:
            return None
        return ANCHOR_ELO + ELO_PER_NAT * float(self.rating[self.index[member]])

    def error(self, member: str) -> float | None:
        if member not in self.placed:
            return None
        number = self.index[member]
        return ELO_PER_NAT * math.sqrt(max(0.0, float(self.covariance[number, number])))

    def expected(self, a: str, b: str) -> float:
        index = self.index
        return float(torch.sigmoid(self.rating[index[a]] - self.rating[index[b]]))

    def with_pending(self, pending: Counter) -> torch.Tensor:
        """The covariance after the expected information of the games scheduled but not
        finished."""
        covariance, index = self.covariance, self.index
        for (a, b), count in pending.items():
            if count > 0 and a in self.placed and b in self.placed:
                p = self.expected(a, b)
                covariance = rank_one(covariance, index[a], index[b], count * p * (1.0 - p))
        return covariance


class ArmTest:
    """The arm test at one size. The decision gap is `decision` = (arm agent, control agent)
    (the averaged weights of each, as the averaged agent is the product; default the first
    of each list): its rating difference with the standard error from the fit's covariance.
    The other agents (`arm`, `control`: e.g. the live weights too) are played, seeded and
    reported (arm[i] - control[i], and the means) but do not decide. Planning reduces the
    decision gap's variance above `target_elo` squared, nothing else. A size stops when the
    gap's 99% interval excludes 0 (decisive) or its standard error is within `target_elo`
    (precision). `target_elo` None: the size's target (arm_target_for) times `target_scale`
    (2 for a coarse round), set by `at(size)` (SizePlanner does it); the target of the
    largest listed size before that."""

    def __init__(
        self,
        arm,
        control,
        target_elo: float | None = None,
        decision=None,
        size=None,
        target_scale: float = 1.0,
    ):
        self.arm, self.control = tuple(arm), tuple(control)
        if not self.arm or not self.control or set(self.arm) & set(self.control):
            raise ValueError("the arm and the control need one agent each at least, none shared")
        self.decision = tuple(decision) if decision else (self.arm[0], self.control[0])
        if self.decision[0] not in self.arm or self.decision[1] not in self.control:
            raise ValueError("the decision pair is one arm agent and one control agent")
        self.given_target_elo = target_elo
        self.target_scale = target_scale
        self.size = size
        if target_elo is not None:
            self.target_elo = target_elo
        else:
            listed = size if size is not None else max(ARM_TARGET_ELO)
            self.target_elo = arm_target_for(listed) * target_scale

    def at(self, size: int) -> ArmTest:
        """The same test at `size` (its target by size unless one was given)."""
        return ArmTest(
            self.arm, self.control, self.given_target_elo, self.decision, size, self.target_scale
        )

    @property
    def named(self) -> tuple[str, ...]:
        """The agents being rated, placed or not."""
        return self.arm + self.control

    @property
    def ranked(self) -> tuple[str, ...]:
        """The agents whose opponents fill the roster: the decision pair."""
        return self.decision

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """The pairs that play each other directly at every size: arm[i] against control[i]
        by position (e.g. ema - ema, live - live) and the decision pair."""
        positional = zip(self.arm, self.control, strict=False)
        return tuple(dict.fromkeys([*positional, self.decision]))

    def partners(self, member: str) -> tuple[str, ...]:
        """The agents `member` plays directly in `pairs` (its counterparts on the other side)."""
        return tuple(
            dict.fromkeys(b if a == member else a for a, b in self.pairs if member in (a, b))
        )

    def required(self, state: State) -> tuple[str, ...]:
        """The agents that must be placed for the objective to be measured: the decision pair."""
        return self.decision

    def targets(self, state: State) -> tuple[str, ...]:
        return self.named

    def gap(self, state: State) -> tuple[float, float] | None:
        """The decision gap and its standard error in Elo, or None while a side is unplaced."""
        if not state.result.usable or not set(self.decision) <= state.placed:
            return None
        return state.result.gap(*self.decision)

    def pair_gaps(self, state: State) -> list[dict]:
        """Arm[i] - control[i] for each position both lists have (e.g. ema - ema, live -
        live) and, with several agents a side, the mean of the arm's minus the control's; for
        the report."""
        gaps = []
        if not state.result.usable:
            return gaps
        for a, b in zip(self.arm, self.control, strict=False):
            if {a, b} <= state.placed:
                value, error = state.result.gap(a, b)
                gaps.append(dict(arm=a, control=b, gap=value, error=error))
        if (len(self.arm) > 1 or len(self.control) > 1) and set(self.named) <= state.placed:
            design = state.result.fit.design
            row = np.zeros(design.width)
            for group, sign in ((self.arm, 1.0), (self.control, -1.0)):
                for member in group:
                    row += sign * design.ratings(member, [0.0])[0] / len(group)
            value, error = state.result.fit.contrast(row)
            gaps.append(
                dict(arm="mean", control="mean", gap=ELO_PER_NAT * value, error=ELO_PER_NAT * error)
            )
        return gaps

    def terms(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        index, count = state.index, len(state.members)
        target = (self.target_elo / ELO_PER_NAT) ** 2
        if not set(self.decision) <= state.placed:
            return torch.zeros(0, count, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)
        row = torch.zeros(1, count, dtype=torch.float64)
        row[0, index[self.decision[0]]] = 1.0
        row[0, index[self.decision[1]]] = -1.0
        return row, torch.full((1,), target, dtype=torch.float64)

    def stop(self, state: State) -> str | None:
        gap = self.gap(state)
        if gap is None:
            return None
        value, error = gap
        if abs(value) > Z99 * error:
            return "decisive"
        if error <= self.target_elo:
            return "precision"
        return None

    @staticmethod
    def verdict(value: float, error: float) -> str:
        """win, loss or level (the 99% interval covers 0)."""
        if value - Z99 * error > 0:
            return "win"
        if value + Z99 * error < 0:
            return "loss"
        return "level"


class Leaderboard:
    """Every member's standard error within `target_elo`: `members` (default every member the
    size's fit holds, the anchor aside)."""

    def __init__(self, members=None, target_elo: float = TARGET_ELO):
        self.members = None if members is None else tuple(members)
        self.target_elo = target_elo

    def at(self, size: int) -> Leaderboard:
        """The same objective at `size` (one target for every size)."""
        return self

    @property
    def named(self) -> tuple[str, ...]:
        """The agents being rated, placed or not (none named: every member)."""
        return self.members or ()

    @property
    def ranked(self) -> tuple[str, ...]:
        """The agents whose opponents fill the roster."""
        return self.named

    pairs: tuple[tuple[str, str], ...] = ()

    def partners(self, member: str) -> tuple[str, ...]:
        return ()

    def required(self, state: State) -> tuple[str, ...]:
        """The agents that must be placed for the objective to be measured: every target."""
        return self.targets(state)

    def targets(self, state: State) -> tuple[str, ...]:
        if self.members is not None:
            return self.members
        return tuple(member for member in state.members if member != state.anchor)

    def terms(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        index, count = state.index, len(state.members)
        rows = []
        for member in self.targets(state):
            if member in state.placed and member != state.anchor:
                row = torch.zeros(count, dtype=torch.float64)
                row[index[member]] = 1.0
                rows.append(row)
        contrasts = torch.stack(rows) if rows else torch.zeros(0, count, dtype=torch.float64)
        target = (self.target_elo / ELO_PER_NAT) ** 2
        return contrasts, torch.full((len(rows),), target, dtype=torch.float64)

    def stop(self, state: State) -> str | None:
        targets = [member for member in self.targets(state) if member != state.anchor]
        if not state.result.usable or not set(targets) <= state.placed:
            return None
        if all(state.error(member) <= self.target_elo for member in targets):
            return "precision"
        return None


@dataclass
class Opponent:
    """A ranked candidate opponent of an agent being rated: `gain` the objective's reduction
    from one lot against it (seeding: None), `difference` its rating minus the agent's (Elo)."""

    agent: str
    gain: float | None
    difference: float | None
    reason: str


@dataclass
class Plan:
    """Games planned in one step: `games` (agent A, agent B, side) and per pairing the games,
    expected score of A and the expected information (games x p (1 - p))."""

    games: list[tuple[str, str, int]] = field(default_factory=list)
    pairings: dict[tuple[str, str], dict] = field(default_factory=dict)

    def add(self, a: str, b: str, count: int, expected: float | None, purpose: str) -> None:
        self.games += [(a, b, number % 2) for number in range(count)]
        entry = self.pairings.setdefault(
            (a, b), dict(games=0, expected=expected, information=0.0, purpose=purpose)
        )
        entry["games"] += count
        if expected is not None:
            entry["information"] += count * expected * (1.0 - expected)


class SizePlanner:
    """The planner of one team size over a pool (read once; finished games are added in
    memory): `objective` (ArmTest or Leaderboard), `agents` (Agents) the playable agents."""

    def __init__(
        self,
        pool: Pool,
        size: int,
        objective,
        agents: Agents,
        *,
        anchor: str = ANCHOR,
        lot: int = LOT,
        roster_limit: int = ROSTER_LIMIT,
        budget: int | None = None,
    ):
        self.pool, self.size, self.agents = pool, size, agents
        self.objective = objective.at(size)
        self.anchor, self.lot, self.roster_limit = anchor, lot, roster_limit
        self.budget = budget_for(size) if budget is None else budget
        self.pending: Counter = Counter()
        self.spent = self.played = 0
        # New games scheduled and finished per agent (both sides counted).
        self.scheduled_by: Counter = Counter()
        self.played_by: Counter = Counter()
        self.state: State | None = None
        self.refit()

    # The fit.

    def refit(self) -> State:
        result = fit_size(self.pool, self.size, self.anchor)
        self.state = State.of(result, self.objective.named, self.anchor)
        self.stale = False
        return self.state

    def current(self) -> State:
        return self.refit() if self.stale else self.state

    def record(self, a: str, b: str, result: int) -> None:
        """A finished game of A (seat A) against B (runner result) into the in-memory pool."""
        key, flipped = canonical(a, b, self.size, self.size)
        wins, losses, draws = self.pool.counts.get(key, (0, 0, 0))
        a_won = result == runner.A_WON
        b_won = result == runner.B_WON
        if flipped:
            a_won, b_won = b_won, a_won
        self.pool.counts[key] = (wins + a_won, losses + b_won, draws + (result == runner.DRAW))
        self.pending[a, b] -= 1
        self.played += 1
        self.played_by[a] += 1
        self.played_by[b] += 1
        self.stale = True

    def stop_reason(self) -> str | None:
        """The objective's stop reason; else "unplaced (...)" when an agent the objective needs
        placed is still unplaced after UNPLACED_GAMES new games at this size; else "cap" when
        the size's cap is spent."""
        state = self.current()
        reason = self.objective.stop(state)
        if reason is not None:
            return reason
        for member in self.objective.required(state):
            if member in state.placed:
                continue
            beyond = self.beyond_pool(member)
            if beyond is not None:
                return f"unplaced ({member} after {self.played_by[member]} new games: {beyond})"
            if self.played_by[member] >= UNPLACED_GAMES:
                score, games = self.placed_record(member)
                outcome = (
                    "won every game" if games and score == games
                    else "lost every game" if games and score == 0
                    else "not separable from its opponents"
                )  # fmt: skip
                return (
                    f"unplaced ({member} after {self.played_by[member]} new games, "
                    f"{games} against placed agents at this size: {outcome})"
                )
        if self.spent >= self.budget:
            return "cap"
        return None

    # Results at this size.

    def results_of(self, member: str) -> dict[str, tuple[float, int]]:
        """`member`'s (score, games) against each opponent in the pool's games at this size (a
        draw half a win)."""
        results: dict[str, tuple[float, int]] = {}
        for (a, b, n, m), (wins, losses, draws) in self.pool.counts.items():
            if n != self.size or m != self.size or a == b or member not in (a, b):
                continue
            own, opponent = (wins, b) if a == member else (losses, a)
            games = wins + losses + draws
            score, played = results.get(opponent, (0.0, 0))
            results[opponent] = (score + own + 0.5 * draws, played + games)
        return results

    def placed_results(self, member: str) -> dict[str, tuple[float, int]]:
        """`member`'s (score, games) against each placed opponent at this size."""
        placed = self.current().placed
        return {
            opponent: result
            for opponent, result in self.results_of(member).items()
            if opponent in placed
        }

    def placed_record(self, member: str) -> tuple[float, int]:
        """`member`'s total (score, games) against placed agents at this size."""
        results = self.placed_results(member).values()
        return sum(score for score, _ in results), sum(games for _, games in results)

    def beyond_pool(self, target: str) -> str | None:
        """Why no game at this size can place `target`: it lost every game against placed
        agents, PAIR_GAMES of them against the weakest playable one ("below the pool"), or won
        every game, PAIR_GAMES of them against the strongest ("above the pool"); else None."""
        state = self.current()
        rated = sorted(
            (state.elo(member), member)
            for member in state.placed
            if member != target and self.agents.available(member)
        )
        score, games = self.placed_record(target)
        if not rated or not games or 0 < score < games:
            return None
        side, outcome, which, (elo, member) = (
            ("below", "lost", "weakest", rated[0]) if score == 0
            else ("above", "won", "strongest", rated[-1])
        )  # fmt: skip
        against = self.placed_results(target).get(member, (0.0, 0))[1]
        if against < PAIR_GAMES:
            return None
        return (
            f"{side} the pool: {outcome} all {games} games against placed agents, "
            f"{against} against the {which}, {member} at {elo:.0f}"
        )

    def games_between(self, a: str, b: str) -> int:
        """The pool's games of A against B at this size, plus those waiting."""
        key, _ = canonical(a, b, self.size, self.size)
        return sum(self.pool.counts.get(key, (0, 0, 0))) + self.waiting(a, b)

    def waiting(self, a: str, b: str) -> int:
        return max(self.pending[a, b], 0) + max(self.pending[b, a], 0)

    # Opponents.

    def targets(self) -> tuple[str, ...]:
        return self.objective.targets(self.current())

    def gains(self, pairs: list[tuple[str, str]]) -> torch.Tensor:
        """The objective's reduction from one lot of each pairing (both sides placed), the
        waiting games counted; when nothing exceeds the objective's targets, the reduction of
        its total variance (as idle slots cost the same)."""
        state = self.current()
        if not pairs:
            return torch.zeros(0, dtype=torch.float64)
        index = state.index
        numbered = [(index[a], index[b]) for a, b in pairs]
        contrasts, target = self.objective.terms(state)
        if len(contrasts) == 0:
            return torch.zeros(len(pairs), dtype=torch.float64)
        covariance = state.with_pending(self.pending)
        gain = lot_gains(state.rating, covariance, numbered, contrasts, target, self.lot)
        if float(gain.max()) <= 1e-12:
            gain = lot_gains(
                state.rating, covariance, numbered, contrasts, torch.zeros_like(target), self.lot
            )
        return gain

    def seeding(self, target: str) -> list[tuple[str, str]]:
        """The opponents of an unplaced agent, (agent, reason) in order of priority: first its
        partners in the objective (the arm test: its counterparts on the other side), then by
        its record against placed agents at this size so far (games against unplaced agents,
        e.g. its partners, do not count): having won every game, the SEEDING_LEVELS strongest
        placed agents above the strongest it has beaten (none above: the strongest itself until
        PAIR_GAMES games against it, then only the partners); having lost every game, the
        weakest below the weakest it has lost to (likewise); otherwise (no games, or mixed) the
        anchor and the agents nearest SEEDING_LEVELS rating levels spread evenly over the fit's
        rated range."""
        state = self.current()
        chosen = [
            member
            for member in self.objective.partners(target)
            if member != target and self.agents.agent(member) is not None
        ]
        reasons = dict.fromkeys(chosen, "partner")
        rated = sorted(
            (state.elo(member), member)
            for member in state.placed
            if member != target and member not in chosen and self.agents.available(member)
        )
        results = self.placed_results(target)
        score = sum(value for value, _ in results.values())
        games = sum(played for _, played in results.values())
        played_elos = [state.elo(member) for member in results]
        limit = len(chosen) + SEEDING_LEVELS

        def take(members, reason: str) -> None:
            for member in members:
                if len(chosen) >= limit:
                    return
                if member not in chosen and self.agents.agent(member) is not None:
                    chosen.append(member)
                    reasons[member] = reason

        def short(member: str) -> bool:
            return results.get(member, (0.0, 0))[1] < PAIR_GAMES

        if games and score == games:
            beaten = max(played_elos)
            above = [member for elo, member in reversed(rated) if elo > beaten]
            edge = [member for elo, member in rated[-1:] if elo == beaten and short(member)]
            take(above or edge, "upward")
        elif games and score == 0:
            lost_to = min(played_elos)
            below = [member for elo, member in rated if elo < lost_to]
            edge = [member for elo, member in rated[:1] if elo == lost_to and short(member)]
            take(below or edge, "downward")
        else:
            if self.anchor != target:
                take([self.anchor], "anchor")
                limit += 1
            if rated:
                low, high = rated[0][0], rated[-1][0]
                for level in np.linspace(low, high, SEEDING_LEVELS):
                    nearest = sorted(rated, key=lambda item: abs(item[0] - level))
                    before = len(chosen)
                    for _, member in nearest:
                        take([member], "level")
                        if len(chosen) > before:
                            break
        return [(member, reasons[member]) for member in chosen]

    def opponents(self, target: str) -> list[Opponent]:
        """The candidates for one agent being rated, most informative first."""
        state = self.current()
        if target not in state.placed:
            return [
                Opponent(member, None, None, f"seeding: {reason}")
                for member, reason in self.seeding(target)
            ]
        candidates = [
            member for member in state.placed if member != target and self.agents.available(member)
        ]
        gain = self.gains([(target, member) for member in candidates])
        own = state.elo(target)
        ranked = sorted(zip(candidates, gain.tolist(), strict=True), key=lambda item: -item[1])
        return [
            Opponent(member, value, state.elo(member) - own, "information")
            for member, value in ranked
        ]

    def seeding_targets(self) -> list[str]:
        """The named agents still being seeded: unplaced, with fewer than UNPLACED_GAMES new
        games scheduled; the ones the objective needs placed first."""
        state = self.current()
        required = [m for m in self.objective.required(state) if m in self.objective.named]
        return [
            member
            for member in dict.fromkeys([*required, *self.objective.named])
            if member not in state.placed and self.scheduled_by[member] < UNPLACED_GAMES
        ]

    def roster(self) -> tuple[list[str], dict[str, list[Opponent]]]:
        """The agents of the next call and the ranked opponents of the objective's `ranked`
        agents and of the named agents being seeded. The anchor first, then the agents the
        objective needs placed that are still being seeded (each only with room for one of its
        seeding opponents) and their seeding opponents in turn (in their order of priority),
        then the other named agents (those the objective rates by name),
        then each ranked agent's best opponents in turn (round robin; opponents that reduce
        nothing take no place) until `roster_limit` networks; scripted and random opponents
        take no place. Seeding comes before the other named agents so an unplaced agent's
        opponents (e.g. the pool's strongest, upward) always get a place: named agents left
        out wait for a later call. With no agent named (every member is rated), pairings are
        taken by their gain, both sides joining, until the limit."""
        named = self.objective.named
        for member in dict.fromkeys([*named, self.anchor]):
            if self.agents.agent(member) is None:
                raise ValueError(f"{member} cannot be played (no readable checkpoint)")
        chosen = [self.anchor]
        networks = self.agents.network(self.anchor)

        def join(member: str) -> bool:
            nonlocal networks
            if member in chosen:
                return True
            cost = self.agents.network(member)
            if networks + cost > self.roster_limit or self.agents.agent(member) is None:
                return False
            chosen.append(member)
            networks += cost
            return True

        seeding = self.seeding_targets()
        ranking = {
            target: self.opponents(target)
            for target in dict.fromkeys([*self.objective.ranked, *seeding])
        }
        required = set(self.objective.required(self.current()))
        seeded = {
            target: [opponent.agent for opponent in ranking[target]]
            for target in seeding
            if target in required
        }
        joined = []
        for target, opponents in seeded.items():
            # A target joins only with room for an opponent it does not have yet.
            missing = [member for member in opponents if member not in chosen]
            cost = self.agents.network(target) + (self.agents.network(missing[0]) if missing else 0)
            if target in chosen or networks + cost <= self.roster_limit:
                join(target)
                joined.append(target)
        rounds = max((len(opponents) for opponents in seeded.values()), default=0)
        for position in range(rounds):  # the joined targets' opponents in turn
            for target in joined:
                if position < len(seeded[target]):
                    join(seeded[target][position])
        for member in named:
            join(member)
        if named:
            queues = {
                target: [o for o in ranked if o.gain is None or o.gain > 1e-12]
                for target, ranked in ranking.items()
                if target in chosen
            }
            while networks < self.roster_limit and any(queues.values()):
                for target in queues:
                    while queues[target]:
                        member = queues[target].pop(0).agent
                        if member not in chosen and join(member):
                            break
                    if networks >= self.roster_limit:
                        break
        else:
            state = self.current()
            members = [m for m in state.placed if self.agents.available(m)]
            pairs = [(a, b) for number, a in enumerate(members) for b in members[number + 1 :]]
            gain = self.gains(pairs)
            for position in gain.argsort(descending=True).tolist():
                a, b = pairs[position]
                if networks >= self.roster_limit:
                    break
                if a in chosen or b in chosen or networks + 2 <= self.roster_limit:
                    if join(a):
                        join(b)
        return chosen, ranking

    def seeding_outside(self, roster: list[str]) -> bool:
        """Whether a fresh roster would bring in an agent the objective needs placed, or a
        seeding opponent of one, that this roster lacks (its record moved the seeding, e.g.
        upward, or a target waited for room)."""
        required = set(self.objective.required(self.current()))
        targets = [target for target in self.seeding_targets() if target in required]
        if not targets:
            return False
        fresh = set(self.roster()[0])
        inside = set(roster)
        return any(
            member in fresh and member not in inside
            for target in targets
            for member in [target, *(member for member, _ in self.seeding(target))]
        )

    def roster_share(self, roster: list[str]) -> float:
        """The best gain of a pairing inside the roster over the best in the pool (1 when the
        pool has nothing better or no gain at all)."""
        state = self.current()
        targets = [target for target in self.targets() if target in state.placed]
        inside = set(roster)
        pairs = [
            (target, member)
            for target in targets
            for member in state.placed
            if member != target and self.agents.available(member)
        ]
        if not pairs:
            return 1.0
        gain = self.gains(pairs)
        best = float(gain.max())
        if best <= 1e-12:
            return 1.0
        mask = torch.tensor([a in inside and b in inside for a, b in pairs])
        return float(gain[mask].max()) / best if bool(mask.any()) else 0.0

    # Games.

    def plan(self, games: int, roster: list[str]) -> Plan:
        """Up to `games` new games within the roster: first the objective's pairs up to
        PAIR_GAMES direct games at this size, then the seeding of unplaced agents (seeding;
        SEEDING_LOTS lots waiting per seeding pairing at most, UNPLACED_GAMES new games per
        agent at most), then lots by the objective (rating.plan_contrasts) over the pairings
        with an agent being rated, to its targets and then (slots would stand idle) by the
        reduction of its total variance."""
        state = self.current()
        plan = Plan()
        games = min(games, self.budget - self.spent)
        inside = set(roster)

        def planned(a: str, b: str) -> int:
            return sum(plan.pairings.get(key, {}).get("games", 0) for key in ((a, b), (b, a)))

        def expected(a: str, b: str) -> float | None:
            return state.expected(a, b) if {a, b} <= state.placed else None

        for a, b in self.objective.pairs:
            if not {a, b} <= inside:
                continue
            count = min(
                PAIR_GAMES - self.games_between(a, b) - planned(a, b), games - len(plan.games)
            )
            count -= count % self.lot
            if count > 0:
                plan.add(a, b, count, expected(a, b), "pair")
        for target in self.seeding_targets():
            if target not in inside or not size_allowed(self.size, self.size, False):
                continue
            for member, _ in self.seeding(target):
                if member not in inside:
                    continue
                waiting = self.waiting(target, member) + planned(target, member)
                count = min(
                    SEEDING_LOTS * self.lot - waiting,
                    games - len(plan.games),
                    UNPLACED_GAMES - self.scheduled_by[target] - planned(target, member),
                )
                count -= count % self.lot
                if count > 0:
                    plan.add(target, member, count, expected(target, member), "seeding")
        targets = self.targets()
        pairs = sorted(
            {
                tuple(sorted((a, b)))
                for a in targets
                if a in inside
                for b in roster
                if a != b and {a, b} <= state.placed
            }
        )
        wanted = games - len(plan.games)
        if pairs and wanted >= self.lot:
            index = state.index
            numbered = [(index[a], index[b]) for a, b in pairs]
            contrasts, target = self.objective.terms(state)
            covariance = state.with_pending(self.pending)
            for goal in (target, torch.zeros_like(target)):
                wanted = games - len(plan.games)
                if wanted < self.lot:
                    break
                added, covariance = plan_contrasts(
                    state.rating, covariance, numbered, contrasts, goal, wanted, self.lot
                )
                for (a, b), count in zip(pairs, added, strict=True):
                    if count:
                        plan.add(a, b, count, state.expected(a, b), "information")
        return plan

    def take(self, plan: Plan) -> None:
        for a, b, _ in plan.games:
            self.pending[a, b] += 1
            self.scheduled_by[a] += 1
            self.scheduled_by[b] += 1
        self.spent += len(plan.games)


@dataclass
class SizeRun:
    """What one size's job did: `reason` its stop reason, `played` new games, `calls`
    runner calls, `seconds`."""

    reason: str
    played: int = 0
    calls: int = 0
    seconds: float = 0.0


def run_size(
    planner: SizePlanner,
    evaluator,
    *,
    envs: int,
    seconds: float | None = None,
    log=print,
) -> SizeRun:
    """Plays the size until the planner stops (objective met, cap spent, nothing to plan):
    runner calls one after another, each with its roster, refilled from the planner and
    writing its finished games to the evaluator's store (the size's store)."""
    store = evaluator.store
    conditions = store.add_conditions(evaluator.game_config, (planner.size, planner.size))
    refill_below = max(planner.lot, envs // 4)
    started = time.perf_counter()
    run = SizeRun(reason="")
    while True:
        reason = planner.stop_reason()
        if reason is not None:
            run.reason = reason
            break
        roster, _ = planner.roster()
        first = planner.plan(envs + refill_below, roster)
        if not first.games:
            run.reason = "nothing_to_plan"
            break
        run.calls += 1
        call_reason = play_call(
            planner, evaluator, roster, first, conditions, envs, refill_below, seconds, log
        )
        if call_reason != "refresh":
            run.reason = call_reason or planner.stop_reason() or "drained"
            break
    planner.refit()
    run.reason = planner.stop_reason() or run.reason
    run.played = planner.played
    run.seconds = time.perf_counter() - started
    return run


def play_call(
    planner: SizePlanner,
    evaluator,
    roster: list[str],
    first: Plan,
    conditions: str,
    envs: int,
    refill_below: int,
    seconds: float | None,
    log,
) -> str | None:
    """One runner call over `roster`, opened with `first`. Returns why it stopped scheduling:
    the stop reason, "refresh" (a better roster exists) or None (the queue ran dry)."""
    store = evaluator.store
    agents = [planner.agents.agent(member) for member in roster]
    for agent in agents:  # the store's agent rows make its games readable as part of the pool
        store.add_agent(agent)
    nets = {
        agent: index for index, agent in enumerate(a for a in agents if isinstance(a, NetworkAgent))
    }
    index = {
        agent: number
        for number, agent in enumerate(a for a in agents if isinstance(a, ScriptedAgent))
    }
    evaluator.policies = {
        identity: loaded
        for identity, loaded in evaluator.policies.items()
        if identity in {agent.id for agent in nets}
    }
    loaded = [evaluator.policy(agent) for agent in nets]
    of = dict(zip(roster, agents, strict=True))
    schedule: list[tuple[str, str, int]] = []
    written: set[int] = set()
    played_at_start = planner.played
    stopped: list[str | None] = [None]
    call_started = time.perf_counter()

    def queue_of(plan: Plan) -> runner.Queue:
        games = list(plan.games)
        random.Random(evaluator.seed + planner.spent).shuffle(games)
        planner.take(plan)
        schedule.extend(games)
        rows = []
        for a, b, side in games:
            seat_a = evaluator.seat(of[a], index, nets)
            seat_b = evaluator.seat(of[b], index, nets)
            rows.append(
                (seat_a[0], seat_b[0], side, planner.size, planner.size, seat_a[1], seat_b[1])
            )
        columns = torch.tensor(rows, dtype=torch.long).reshape(-1, 7)
        return runner.Queue(*columns.unbind(-1))

    def empty() -> runner.Queue:
        return runner.Queue(*[torch.zeros(0, dtype=torch.long)] * 5)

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
            planner.record(a, b, result)
        for (a, b), rows in groups.items():
            sides, results_, lengths_, styles_, margins_ = zip(*rows, strict=True)
            store.add_games(a, b, conditions, sides, results_, lengths_, styles_, margins_)

    def refill(records: runner.Records):
        write(
            records.index.tolist(), records.result.tolist(), records.length.tolist(),
            records.style, records.margin.tolist(),
        )  # fmt: skip
        waiting = sum(count for count in planner.pending.values() if count > 0)
        if stopped[0] is not None:
            return None
        if waiting - envs >= refill_below:
            return empty()
        reason = planner.stop_reason()
        if reason is None and planner.seeding_outside(roster):
            reason = "refresh"
        if reason is None and planner.played - played_at_start >= envs:
            if planner.roster_share(roster) < REFRESH_SHARE:
                reason = "refresh"
        if reason is not None:
            stopped[0] = reason
            log(f"{planner.size}v{planner.size}: stop scheduling ({reason}), {waiting} to finish")
            return None  # no game starts from here; the started ones finish
        plan = planner.plan(envs + 2 * refill_below - waiting, roster)
        log(progress_line(planner, waiting, len(plan.games), time.perf_counter() - call_started))
        if not plan.games:
            if waiting == 0:
                stopped[0] = "nothing_to_plan"
                return None
            return empty()
        return queue_of(plan)

    opening = queue_of(first)
    log(
        f"{planner.size}v{planner.size}: call with {len(nets)} networks "
        f"({', '.join(roster)}), {len(first.games)} games opening"
    )
    outcome = runner.play(
        evaluator.game_config,
        opening,
        evaluator.scripted_table(index),
        [policy for policy, _ in loaded],
        bf16=[precision for _, precision in loaded],
        envs=envs,
        segment=evaluator.segment,
        seconds=seconds,
        compiled=evaluator.compiled,
        seed=evaluator.seed + store.total_games(),
        progress=evaluator.progress,
        minimum_envs=envs,
        refill=refill,
        scripted_seats=any(not isinstance(agent, NetworkAgent) for agent in agents),
    )
    finished = (outcome.result >= 0).nonzero().squeeze(-1)
    write(
        finished.tolist(), outcome.result[finished].tolist(), outcome.length[finished].tolist(),
        outcome.style[finished], outcome.margin[finished].tolist(),
    )  # fmt: skip
    # Games of the queue that never started (the cutoff) are no longer waiting or spent.
    for queue_index in set(range(len(schedule))) - written:
        a, b, _ = schedule[queue_index]
        planner.pending[a, b] -= 1
        planner.scheduled_by[a] -= 1
        planner.scheduled_by[b] -= 1
        planner.spent -= 1
    for key in [key for key, count in planner.pending.items() if count <= 0]:
        del planner.pending[key]
    return stopped[0]


def progress_line(planner: SizePlanner, waiting: int, planned: int, seconds: float) -> str:
    state = planner.current()
    parts = []
    gap = getattr(planner.objective, "gap", None)
    if gap is not None:
        value = gap(state)
        if value is not None:
            parts.append(f"gap {value[0]:+.1f} +- {value[1]:.1f}")
    else:
        errors = [state.error(member) for member in planner.targets() if member in state.placed]
        if errors:
            parts.append(f"largest error {max(errors):.1f}")
    return (
        f"{planner.size}v{planner.size}: {planner.played} played, {waiting} waiting, "
        f"+{planned} planned, {planner.spent}/{planner.budget} scheduled"
        f"{', ' + ', '.join(parts) if parts else ''}, {seconds:.0f} s"
    )
