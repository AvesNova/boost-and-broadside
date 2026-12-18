"""Bradley–Terry ratings for the compatible games in the master pool.

The pool reader (`Pool.read`) is shared by every rating. The fitter has two model settings:
scale-dependent (SD-Elo), where a policy's strength at n ships is quadratic in
log2(n / REFERENCE_SIZE) over 1..MAX_SHIPS, parameterised by its slopes per doubling at both
ends, which are bounded below so strength rises with size; and plain (`slopes=False`), one
rating per member, for the games of one team size (lean.eval.leaderboard)."""

from __future__ import annotations

import dataclasses
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import brentq, linprog
from scipy.sparse import csr_array, diags_array, hstack, identity
from scipy.special import expit

from lean.eval.rating import ELO_PER_NAT
from lean.eval.store import ScriptedAgent
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION

REFERENCE_SIZE = 8
# The scripted yardstick (the scripted agent's defaults) anchors every rating at ANCHOR_ELO.
ANCHOR = ScriptedAgent.of().id
ANCHOR_ELO = 1000.0
# Agent kinds that carry no inference version: they qualify by the conditions' game version.
GAME_DEFINED_KINDS = ("scripted", "random")
MAX_SHIPS = 64
Z95 = 1.959963984540054
MIN_SLOPE = 1e-6
LOW_LOG_SIZE = math.log2(1 / REFERENCE_SIZE)
HIGH_LOG_SIZE = math.log2(MAX_SHIPS / REFERENCE_SIZE)
LOG_SIZE_SPAN = HIGH_LOG_SIZE - LOW_LOG_SIZE
SLOPE_SIZES = (1, REFERENCE_SIZE, MAX_SHIPS)
# The crossover band is searched this many doublings beyond the supported range.
BAND_REACH = 60.0
BAND_STEP = 1 / 32
# The fit stops once a Newton step would lower the loss by less than about half this, in nats.
NEWTON_DECREMENT = 1e-12
NEWTON_ITERATIONS = 100
# A parameter belongs to a null space when a null eigenvector loads on it above this.
NULL_LOADING = 1e-6
Pairing = tuple[str, str, int, int]
Counts = tuple[int, int, int]  # A wins, B wins, draws


def canonical(a: str, b: str, n: int, m: int) -> tuple[Pairing, bool]:
    if (a, n) > (b, m):
        return (b, a, m, n), True
    return (a, b, n, m), False


def log_size(n: float) -> float:
    if not math.isfinite(n) or n <= 0:
        raise ValueError("team sizes must be positive and finite")
    return math.log2(n / REFERENCE_SIZE)


@dataclass
class Pool:
    """Every eligible game of every `store-*.sqlite` in a directory, read as one pool.

    A game is eligible when its conditions carry GAME_VERSION and the given game config, and
    each side is a network whose id carries INFERENCE_VERSION or a scripted or random agent
    (GAME_DEFINED_KINDS). `agents`: each compatible network's descriptions (one per checkpoint
    path it was stored under); `kinds`: every compatible agent's kind; `counts`: (A wins,
    B wins, draws) per canonical pairing (A, B, A's ships, B's ships); `stores`: per file the
    games in all, the eligible ones and the equal-size self-play left out."""

    agents: dict[str, list[dict]]
    counts: dict[Pairing, Counts]
    stores: dict[str, dict[str, int]]
    kinds: dict[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def read(cls, directory: Path, game) -> Pool:
        paths = sorted(directory.glob("store-*.sqlite"))
        if not paths:
            raise ValueError(f"no store-*.sqlite files in {directory}")
        game_description = json.loads(json.dumps(dataclasses.asdict(game)))
        agents, counts, stores = defaultdict(list), defaultdict(lambda: [0, 0, 0]), {}
        kinds = {}
        for path in paths:
            with (
                closing(
                    sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
                ) as db,
                db,
            ):
                db.execute("BEGIN")
                compatible = {}
                for identity, kind, description in db.execute(
                    "SELECT id, kind, description FROM agents"
                ):
                    if kind in GAME_DEFINED_KINDS:
                        compatible[identity] = kinds[identity] = kind
                        continue
                    spec = json.loads(description)
                    if kind == "network" and spec.get("inference_version") == INFERENCE_VERSION:
                        compatible[identity] = kinds[identity] = kind
                        if spec not in agents[identity]:
                            agents[identity].append(spec)
                sizes = {}
                for identity, description in db.execute(
                    "SELECT id, description FROM conditions WHERE version = ?", (GAME_VERSION,)
                ):
                    spec = json.loads(description)
                    if spec["game"] == game_description and all(n >= 1 for n in spec["sizes"]):
                        sizes[identity] = spec["sizes"]
                total = eligible = equal_self_play = 0
                for c, a, b, games, wins, draws, losses in db.execute(
                    "SELECT conditions, agent_a, agent_b, games, wins, draws, losses FROM counts"
                ):
                    total += games
                    if c not in sizes or a not in compatible or b not in compatible:
                        continue
                    n, m = sizes[c]
                    if a == b and n == m:
                        equal_self_play += games
                        continue
                    if wins + draws + losses != games:
                        raise ValueError(f"{path.name} has invalid game results in {c}, {a}, {b}")
                    key, flipped = canonical(a, b, n, m)
                    a_wins, b_wins = (losses, wins) if flipped else (wins, losses)
                    values = counts[key]
                    values[0] += a_wins
                    values[1] += b_wins
                    values[2] += draws
                    eligible += games
                stores[path.name] = dict(
                    total=total, eligible=eligible, equal_self_play=equal_self_play
                )
        return cls(dict(agents), {k: tuple(v) for k, v in counts.items()}, stores, kinds)


def size_basis(log_sizes) -> np.ndarray:
    """Strength coefficients of the low-end and high-end slopes, zero at the reference size.

    Inside the supported range the slope per doubling moves linearly from the low-end slope
    at one ship to the high-end slope at MAX_SHIPS, so strength is quadratic in log size.
    Outside it the slope stays at the nearer end's value."""
    t = np.asarray(log_sizes, dtype=float)
    clipped = np.clip(t, LOW_LOG_SIZE, HIGH_LOG_SIZE)
    low = (HIGH_LOG_SIZE * clipped - clipped**2 / 2) / LOG_SIZE_SPAN
    high = (clipped**2 / 2 - LOW_LOG_SIZE * clipped) / LOG_SIZE_SPAN
    weights = slope_basis(clipped)
    return np.stack((low, high), axis=-1) + (t - clipped)[..., None] * weights


def slope_basis(log_sizes) -> np.ndarray:
    """Weights of the low-end and high-end slopes in the slope per doubling at a log size."""
    clipped = np.clip(np.asarray(log_sizes, dtype=float), LOW_LOG_SIZE, HIGH_LOG_SIZE)
    return np.stack(
        ((HIGH_LOG_SIZE - clipped) / LOG_SIZE_SPAN, (clipped - LOW_LOG_SIZE) / LOG_SIZE_SPAN),
        axis=-1,
    )


def size_features(n, m) -> np.ndarray:
    """Matchup features [1, A's basis at n, B's basis at m]; multiply by `Design.pair`."""
    n, m = np.broadcast_arrays(np.asarray(n, dtype=float), np.asarray(m, dtype=float))
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(m)) and n.min() > 0 and m.min() > 0):
        raise ValueError("team sizes must be positive and finite")
    return np.concatenate(
        (
            np.ones(n.shape + (1,)),
            size_basis(np.log2(n / REFERENCE_SIZE)),
            size_basis(np.log2(m / REFERENCE_SIZE)),
        ),
        axis=-1,
    )


class AnchorWithoutGames(ValueError):
    """The anchor has no games to fit: none at all, or only games left out of the fit (against
    members whose results are separated, see `Fit.solve`)."""


class Design:
    """Work in log-odds units. Each policy has an intercept at the reference size (zero for the
    anchor) and, with `slopes`, its slopes per doubling at one ship and at MAX_SHIPS, both
    bounded below. Without `slopes` the intercept is the whole rating (plain Bradley-Terry,
    for games of one team size)."""

    def __init__(self, members, anchor: str, slopes: bool = True):
        self.members = tuple(sorted(set(members)))
        self.anchor = anchor
        if anchor not in self.members:
            raise AnchorWithoutGames(f"anchor {anchor} has no eligible games")
        self.bases = {a: i for i, a in enumerate(a for a in self.members if a != anchor)}
        offset = len(self.bases)
        sloped = self.members if slopes else ()
        self.low_slopes = {a: offset + i for i, a in enumerate(sloped)}
        offset += len(sloped)
        self.high_slopes = {a: offset + i for i, a in enumerate(sloped)}
        self.width = offset + len(sloped)

    @property
    def slopes(self) -> bool:
        return bool(self.low_slopes)

    @property
    def slope_count(self) -> int:
        return len(self.low_slopes) + len(self.high_slopes)

    def pair(self, a: str, b: str) -> np.ndarray:
        """Five rows matching `size_features`: the intercept difference, A's two slope
        coefficients, then B's with the opposite sign."""
        rows = np.zeros((5, self.width))
        if a in self.bases:
            rows[0, self.bases[a]] += 1
        if b in self.bases:
            rows[0, self.bases[b]] -= 1
        rows[1, self.low_slopes[a]] = 1
        rows[2, self.high_slopes[a]] = 1
        rows[3, self.low_slopes[b]] = -1
        rows[4, self.high_slopes[b]] = -1
        return rows

    def row(self, a: str, b: str, n: float, m: float) -> np.ndarray:
        return size_features(n, m) @ self.pair(a, b)

    def rows(self, pairings) -> csr_array:
        """`row` for many (a, b, n, m) pairings at once, as a sparse matrix."""
        pairings = list(pairings)
        if not pairings:
            return csr_array((0, self.width))
        a, b, n, m = zip(*pairings, strict=True)
        features = size_features(np.array(n, dtype=float), np.array(m, dtype=float))
        index = {name: i for i, name in enumerate(self.members)}
        bases = np.array([self.bases.get(name, -1) for name in self.members])
        low = np.array([self.low_slopes.get(name, -1) for name in self.members])
        high = np.array([self.high_slopes.get(name, -1) for name in self.members])
        side_a = np.array([index[name] for name in a])
        side_b = np.array([index[name] for name in b])
        cells = np.arange(len(pairings))
        entries = []
        if self.slopes:
            entries += [
                (cells, low[side_a], features[:, 1]),
                (cells, high[side_a], features[:, 2]),
                (cells, low[side_b], -features[:, 3]),
                (cells, high[side_b], -features[:, 4]),
            ]
        for side, sign in ((side_a, 1.0), (side_b, -1.0)):
            has_base = bases[side] >= 0
            entries.append((cells[has_base], bases[side][has_base], np.full(has_base.sum(), sign)))
        row_index, column_index, values = (np.concatenate(part) for part in zip(*entries))
        # Duplicate entries (a policy on both sides) are summed.
        return csr_array((values, (row_index, column_index)), shape=(len(pairings), self.width))

    def ratings(self, member: str, log_sizes) -> np.ndarray:
        """One rating row per log size."""
        basis = size_basis(np.atleast_1d(np.asarray(log_sizes, dtype=float)))
        rows = np.zeros((len(basis), self.width))
        if member in self.bases:
            rows[:, self.bases[member]] = 1
        if self.slopes:
            rows[:, self.low_slopes[member]] = basis[:, 0]
            rows[:, self.high_slopes[member]] = basis[:, 1]
        return rows

    def rating(self, member: str, size: float) -> np.ndarray:
        return self.ratings(member, log_size(size))[0]

    def slope(self, member: str, size: float) -> np.ndarray:
        """Row for the slope per doubling at a size."""
        row = np.zeros(self.width)
        row[self.low_slopes[member]], row[self.high_slopes[member]] = slope_basis(log_size(size))
        return row

    def curvature(self, member: str) -> np.ndarray:
        """Row for the change in slope per doubling, per doubling (the second derivative)."""
        row = np.zeros(self.width)
        row[self.low_slopes[member]] = -1 / LOG_SIZE_SPAN
        row[self.high_slopes[member]] = 1 / LOG_SIZE_SPAN
        return row


def weighted_gram(x: csr_array, width: int):
    """A function of cell weights that returns X^T diag(weights) X as a dense matrix."""
    # Each cell's few nonzero columns, padded with zero entries, so that the weighted Gram
    # matrix is one bincount over the cells' outer products.
    lengths = np.diff(x.indptr)
    cell = np.repeat(np.arange(x.shape[0]), lengths)
    slot = np.arange(x.nnz) - x.indptr[cell]
    columns = np.zeros((x.shape[0], max(lengths.max(initial=0), 1)), dtype=np.int64)
    values = np.zeros(columns.shape)
    columns[cell, slot] = x.indices
    values[cell, slot] = x.data
    flat = (columns[:, :, None] * width + columns[:, None, :]).ravel()
    products = values[:, :, None] * values[:, None, :]

    def gram(weights):
        entries = (weights[:, None, None] * products).ravel()
        return np.bincount(flat, entries, width**2).reshape(width, -1)

    return gram


def separated_cells(design: Design, x: csr_array, games, score) -> np.ndarray:
    """Mask of the cells that the likelihood pushes to a score of exactly 0 or 1.

    Such a cell is one-sided (one side won every game) and some direction d of the parameters
    moves its logit toward its observed side while every cell with both outcomes keeps its
    logit (x d = 0) and no slope decreases (the lower bound). The loss then falls without end
    along d, so no finite estimate exists. One linear program finds every such cell at once:
    it maximises the sum of t over one-sided cells with 0 <= t <= sign * x d."""
    one_sided = (score == games) | (score == 0)
    if not one_sided.any():
        return one_sided
    count = int(one_sided.sum())
    sign = np.where(score[one_sided] == games[one_sided], 1.0, -1.0)
    upper = hstack(
        (-(diags_array(sign) @ x[one_sided]), identity(count, format="csr")), format="csr"
    )
    mixed = x[~one_sided]
    equal = hstack((mixed, csr_array((mixed.shape[0], count))), format="csr")
    bounds = (
        [(None, None)] * len(design.bases) + [(0, None)] * design.slope_count + [(0, 1)] * count
    )
    result = linprog(
        np.r_[np.zeros(design.width), -np.ones(count)],
        A_ub=upper,
        b_ub=np.zeros(count),
        A_eq=equal,
        b_eq=np.zeros(mixed.shape[0]),
        bounds=bounds,
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(f"separation check failed: {result.message}")
    separated = np.zeros(len(games), dtype=bool)
    separated[np.flatnonzero(one_sided)[result.x[design.width :] > 0.5]] = True
    return separated


def unidentified_members(design: Design, information: np.ndarray) -> set[str]:
    """Members with a parameter in the null space of an information matrix."""
    eigenvalues, vectors = np.linalg.eigh(information)
    null = vectors[:, eigenvalues <= eigenvalues[-1] * design.width * np.finfo(float).eps]
    loose = np.abs(null).max(axis=1, initial=0.0) > NULL_LOADING
    return {
        member
        for table in (design.bases, design.low_slopes, design.high_slopes)
        for member, column in table.items()
        if loose[column]
    }


@dataclass
class Fit:
    design: Design
    counts: dict[Pairing, Counts]
    rank: int
    status: str
    beta: np.ndarray | None = None
    covariance: np.ndarray | None = None
    unratable: dict[str, int] = dataclasses.field(default_factory=dict)
    # Members with a parameter that a rank-deficient fit cannot pin down.
    unidentified: frozenset[str] = frozenset()

    @classmethod
    def solve(
        cls,
        counts: dict[Pairing, Counts],
        anchor: str = ANCHOR,
        start: Fit | None = None,
        slopes: bool = True,
    ) -> Fit:
        """Maximum-likelihood fit. `start`, an earlier usable fit, seeds the optimiser with its
        parameters for the members both fits share; it changes the speed, not the optimum.
        `slopes`: the model setting (Design); without slopes, the plain Bradley-Terry fit.
        The rank counts the eigenvalues of the games-weighted Gram matrix above rounding.

        Members without a finite estimate (their games are separated, see `separated_cells`)
        are left out with their games and listed in `unratable` with their game counts, and the
        rest are refitted until no cell is separated."""
        unratable: dict[str, int] = {}
        while True:
            design = Design({member for a, b, _, _ in counts for member in (a, b)}, anchor, slopes)
            x = design.rows(counts)
            outcomes = np.array(list(counts.values()))
            games = outcomes.sum(axis=1)
            score = outcomes[:, 0] + 0.5 * outcomes[:, 2]
            gram = weighted_gram(x, design.width)
            eigenvalues = np.linalg.eigvalsh(gram(games.astype(float)))
            rank = int(np.sum(eigenvalues > eigenvalues[-1] * design.width * np.finfo(float).eps))
            fit = cls(design, counts, rank, "rank_deficient", unratable=unratable)
            if rank != design.width:
                fit.unidentified = frozenset(
                    unidentified_members(design, gram(games.astype(float)))
                )
                return fit
            separated = separated_cells(design, x, games, score)
            if not separated.any():
                break
            loose = unidentified_members(design, gram(games * ~separated)) - {anchor}
            if not loose:
                fit.status = "insufficient_curvature"
                return fit
            for (a, b, _, _), played in zip(counts, games, strict=True):
                for member in loose & {a, b}:
                    unratable[member] = unratable.get(member, 0) + int(played)
            counts = {key: value for key, value in counts.items() if not loose & set(key[:2])}

        def loss(beta):
            logits = x @ beta
            value = score @ np.logaddexp(0, -logits) + (games - score) @ np.logaddexp(0, logits)
            return value, x.T @ (games * expit(logits) - score)

        def information(beta):
            logits = x @ beta
            return gram(games * expit(logits) * expit(-logits))

        initial = np.r_[np.zeros(len(design.bases)), np.full(design.slope_count, 2.0)]
        if (
            start is not None
            and start.usable
            and start.design.anchor == anchor
            and start.design.slopes == design.slopes
        ):
            previous = start.design
            for table, earlier in (
                (design.bases, previous.bases),
                (design.low_slopes, previous.low_slopes),
                (design.high_slopes, previous.high_slopes),
            ):
                for member, column in table.items():
                    if member in earlier:
                        initial[column] = start.beta[earlier[member]]
        lower = np.r_[np.full(len(design.bases), -np.inf), np.full(design.slope_count, MIN_SLOPE)]
        beta = np.maximum(initial, lower)
        value, gradient = loss(beta)
        # Projected Newton: slopes at their bound whose gradient pushes them further out are
        # held, the rest take a Newton step, and the step is halved until the loss drops enough.
        for _ in range(NEWTON_ITERATIONS):
            fisher = information(beta)
            free = (beta > lower) | (gradient <= 0)
            step = np.zeros(design.width)
            try:
                step[free] = -cho_solve(cho_factor(fisher[np.ix_(free, free)]), gradient[free])
            except LinAlgError:
                fit.status = "insufficient_curvature"
                return fit
            if -gradient @ step <= NEWTON_DECREMENT:
                beta = np.maximum(beta + step, lower)
                break
            length = 1.0
            while True:
                trial = np.maximum(beta + length * step, lower)
                trial_value, trial_gradient = loss(trial)
                if trial_value <= value + 1e-4 * gradient @ (trial - beta):
                    break
                length /= 2
                if length < 1e-10:
                    fit.status = "optimizer_failed"
                    return fit
            beta, value, gradient = trial, trial_value, trial_gradient
        else:
            fit.status = "optimizer_failed"
            return fit

        # Perfect or near separation leaves negligible curvature in at least one direction.
        fisher = information(beta)
        curvature = np.linalg.eigvalsh(fisher)
        if curvature[0] <= max(1e-7, 1e-12 * curvature[-1]):
            fit.status = "insufficient_curvature"
            return fit
        try:
            fit.covariance = cho_solve(cho_factor(fisher), np.eye(design.width))
        except LinAlgError:
            fit.status = "insufficient_curvature"
            return fit
        fit.beta = beta
        fit.status = (
            "slope_at_boundary"
            if np.any(beta[len(design.bases) :] <= MIN_SLOPE * 2)
            else "identified"
        )
        return fit

    @property
    def usable(self) -> bool:
        return self.status == "identified"

    def fitted(self, member: str) -> bool:
        """Whether the fit has the member's parameters pinned down: false for a member with no
        eligible games, an unratable one, or one a rank-deficient fit cannot identify."""
        return member in self.design.members and member not in self.unidentified

    def contrast(self, row: np.ndarray) -> tuple[float, float]:
        if not self.usable:
            raise ValueError(f"fit is {self.status}; estimates and intervals are unavailable")
        return float(row @ self.beta), math.sqrt(max(0.0, float(row @ self.covariance @ row)))

    def policies(self, sizes) -> dict:
        if not self.usable:
            return {}
        result = {}
        for member in self.design.members:
            base, base_error = self.contrast(self.design.rating(member, REFERENCE_SIZE))
            slopes = {}
            for size in SLOPE_SIZES:
                slope, slope_error = self.contrast(self.design.slope(member, size))
                slopes[str(size)] = dict(
                    estimate=slope * ELO_PER_NAT, ci95=elo_interval(slope, slope_error, 0)
                )
            bend, bend_error = self.contrast(self.design.curvature(member))
            effective = {}
            for size in sizes:
                estimate, error = self.contrast(self.design.rating(member, size))
                effective[str(size)] = dict(
                    estimate=ANCHOR_ELO + estimate * ELO_PER_NAT,
                    ci95=elo_interval(estimate, error, ANCHOR_ELO),
                    outside_observed_range=not (
                        self.size_ranges[member][0] <= size <= self.size_ranges[member][1]
                    ),
                )
            result[member] = dict(
                base_elo=ANCHOR_ELO + base * ELO_PER_NAT,
                base_ci95=elo_interval(base, base_error, ANCHOR_ELO),
                elo_per_doubling=slopes,
                curvature=dict(estimate=bend * ELO_PER_NAT, ci95=elo_interval(bend, bend_error, 0)),
                effective_elo=effective,
            )
        return result

    def prediction(self, a: str, b: str, n: float, m: float) -> dict:
        if n < 1 or m < 1:
            raise ValueError("each matchup side needs at least one ship")
        row = self.design.row(a, b, n, m)
        value, error = self.contrast(row)
        key, flipped = canonical(a, b, n, m)
        wins, losses, draws = self.counts.get(key, (0, 0, 0))
        if flipped:
            wins, losses = losses, wins
        games = wins + losses + draws
        return dict(
            expected_score=float(expit(value)),
            ci95=expit([value - Z95 * error, value + Z95 * error]).tolist(),
            elo_difference=value * ELO_PER_NAT,
            difference_ci95=elo_interval(value, error, 0),
            games=games,
            observed_score=(wins + 0.5 * draws) / games if games else None,
            support=self.support(a, b, n, m),
        )

    @cached_property
    def size_ranges(self) -> dict[str, tuple[int, int]]:
        sizes = defaultdict(list)
        for i, j, s, t in self.counts:
            sizes[i].append(s)
            sizes[j].append(t)
        return {a: (min(values), max(values)) for a, values in sizes.items()}

    @cached_property
    def ratio_ranges(self) -> dict[tuple[str, str], tuple[float, float]]:
        ratios = defaultdict(list)
        for a, b, n, m in self.counts:
            ratios[a, b].append(n / m)
        return {pair: (min(values), max(values)) for pair, values in ratios.items()}

    def support(self, a: str, b: str, n: float, m: float) -> list[str]:
        first, second, x, y = canonical(a, b, n, m)[0]
        ratios = self.ratio_ranges.get((first, second))
        flags = []
        if not self.size_ranges[a][0] <= n <= self.size_ranges[a][1]:
            flags.append("size_a_outside_observed_range")
        if not self.size_ranges[b][0] <= m <= self.size_ranges[b][1]:
            flags.append("size_b_outside_observed_range")
        if not ratios:
            flags.append("pair_unobserved")
        elif not ratios[0] <= x / y <= ratios[1]:
            flags.append("ratio_outside_pair_range")
        return flags

    def surface(self, a: str, b: str, max_size: int = MAX_SHIPS) -> dict:
        """One entry per integer matchup. Matrices are indexed by A's size, then B's size."""
        if not self.usable:
            raise ValueError(f"fit is {self.status}; estimates and intervals are unavailable")
        if not 1 <= max_size <= MAX_SHIPS:
            raise ValueError(f"surface size must be between 1 and {MAX_SHIPS}")
        sizes = np.arange(1, max_size + 1)
        logs = np.log2(sizes / REFERENCE_SIZE)
        rows_a = self.design.ratings(a, logs)
        rows_b = self.design.ratings(b, logs)
        logits = (rows_a @ self.beta)[:, None] - (rows_b @ self.beta)[None, :]
        spread_a = np.einsum("ij,jk,ik->i", rows_a, self.covariance, rows_a)
        spread_b = np.einsum("ij,jk,ik->i", rows_b, self.covariance, rows_b)
        spread = spread_a[:, None] + spread_b[None, :] - 2 * rows_a @ self.covariance @ rows_b.T
        error = Z95 * np.sqrt(np.maximum(0.0, spread))
        return dict(
            a=a,
            b=b,
            a_sizes=sizes.tolist(),
            b_sizes=sizes.tolist(),
            expected_score=expit(logits).tolist(),
            lower_ci95=expit(logits - error).tolist(),
            upper_ci95=expit(logits + error).tolist(),
            within_observed_ranges=[[not self.support(a, b, s, t) for t in sizes] for s in sizes],
        )

    def equivalent_log_size(self, stronger: str, weaker: str, n: float) -> float:
        """Log size at which the stronger policy's strength equals the weaker's at n ships.

        Strengths rise with size, so the root is unique; outside the supported range the
        strength continues at the end slope."""
        target = float(self.design.rating(weaker, n) @ self.beta)

        def gap(t):
            return float(self.design.ratings(stronger, t)[0] @ self.beta) - target

        low_gap, high_gap = gap(LOW_LOG_SIZE), gap(HIGH_LOG_SIZE)
        if low_gap >= 0:
            return LOW_LOG_SIZE - low_gap / float(self.beta[self.design.low_slopes[stronger]])
        if high_gap <= 0:
            return HIGH_LOG_SIZE - high_gap / float(self.beta[self.design.high_slopes[stronger]])
        return float(brentq(gap, LOW_LOG_SIZE, HIGH_LOG_SIZE, xtol=1e-12))

    def crossover(self, a: str, b: str, n: float) -> dict:
        """Pick the fitted stronger policy at N and find its size with equal strength.

        The interval is the set of sizes M where the strength contrast at (M, N) is within
        1.96 standard errors of zero, which can be unbounded or split into pieces."""
        if a == b or n < 1:
            raise ValueError("crossover requires two distinct policies and a reference size >= 1")
        gap, error = self.contrast(self.design.row(a, b, n, n))
        stronger, weaker = (a, b) if gap >= 0 else (b, a)
        root = self.equivalent_log_size(stronger, weaker, n)
        low, high, disjoint = self.band(stronger, weaker, n, root)
        reference = log_size(n)
        ships = scale(REFERENCE_SIZE, root)

        def ships_at(t):
            return None if t is None else scale(REFERENCE_SIZE, t)

        def ratio_at(t):
            return None if t is None else scale(1.0, reference - t)

        return dict(
            stronger=stronger,
            weaker=weaker,
            weaker_ships=n,
            equivalent_ships=ships,
            ratio=scale(1.0, reference - root),
            ships_ci95=[ships_at(low), ships_at(high)],
            ratio_ci95=[ratio_at(high), ratio_at(low)],
            ranking_uncertain=abs(gap) <= Z95 * error,
            interval_unbounded=low is None or high is None,
            interval_disjoint=disjoint,
            feasible=ships is not None and ships >= 1,
            support=self.support(stronger, weaker, ships, n)
            if ships
            else ["size_a_outside_observed_range"],
        )

    def band(
        self, stronger: str, weaker: str, n: float, root: float
    ) -> tuple[float | None, float | None, bool]:
        """Edges of the Wald band's piece around the root, in log size (None: unbounded), and
        whether the band has other pieces."""
        target = self.design.rating(weaker, n)

        def excess(t):
            rows = self.design.ratings(stronger, t) - target
            value = rows @ self.beta
            spread = np.einsum("ij,jk,ik->i", rows, self.covariance, rows)
            return value**2 - Z95**2 * spread

        grid = np.union1d(
            np.arange(LOW_LOG_SIZE - BAND_REACH, HIGH_LOG_SIZE + BAND_REACH, BAND_STEP), [root]
        )
        inside = excess(grid) <= 0
        start = int(np.searchsorted(grid, root))
        inside[start] = True
        left = start
        while left > 0 and inside[left - 1]:
            left -= 1
        right = start
        while right < len(grid) - 1 and inside[right + 1]:
            right += 1

        def edge(outer, inner):
            return float(brentq(lambda t: excess(t)[0], grid[outer], grid[inner], xtol=1e-10))

        low = None if left == 0 else edge(left - 1, left)
        high = None if right == len(grid) - 1 else edge(right + 1, right)
        disjoint = bool(inside[:left].any() or inside[right + 1 :].any())
        return low, high, disjoint


def scale(value: float, power: float) -> float | None:
    limit = math.log2(np.finfo(float).max) - math.log2(value)
    return value * 2**power if power < limit and power < 1024 else None


def elo_interval(value: float, error: float, offset: float) -> list[float]:
    return [
        offset + ELO_PER_NAT * (value - Z95 * error),
        offset + ELO_PER_NAT * (value + Z95 * error),
    ]
