"""Select a ship bucket and roster, then sample individual games within them."""

from __future__ import annotations

import math
from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, product

import numpy as np
from scipy.special import expit

from lean.eval.sd_batch import DEFAULT_BUCKETS, Game
from lean.eval.sd_elo import MAX_SHIPS, Fit, Pairing, size_features

TARGET_SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
# Starting seconds per game. Sizes 8 and 128 come from the laptop refill benchmark.
STARTING_COST = dict(zip(DEFAULT_BUCKETS, (0.035, 0.04, 0.05, 0.10, 0.20, 0.38, 0.75), strict=True))
COVERAGE_SHARE = 0.25
# Games involving a policy the fit has not pinned down use only sizes with larger side : smaller
# side at most this (even sizes always qualify), so they stay informative.
SEEDING_RATIO = 1.15
DRAW_LOT = 32


@cache
def sizes_in(
    bucket: int, self_play: bool, max_ratio: float = math.inf
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.array(
        [
            (n, m)
            for n in range(1, MAX_SHIPS + 1)
            for m in range(n + 1 if self_play else 1, MAX_SHIPS + 1)
            if bucket // 2 < n + m <= bucket and max(n, m) <= max_ratio * min(n, m)
        ],
        dtype=int,
    ).reshape(-1, 2)
    n, m = sizes.T
    x = size_features(n, m) if len(n) else np.zeros((0, 5))
    # Approximate equal mass per interval on the two logarithmic axes.
    weights = 1.0 / (n * m)
    if len(weights):
        weights /= weights.sum()
    return sizes, x, weights


def whole_space(fit: Fit) -> np.ndarray:
    """Quadratic form for mean predictive-score variance across pairs and log sizes."""
    n, m = np.array(list(product(TARGET_SIZES, repeat=2))).T
    x = size_features(n, m)
    target = np.zeros((fit.design.width, fit.design.width))
    pairs = list(combinations(fit.design.members, 2))
    for a, b in pairs:
        rows = fit.design.pair(a, b)
        z = x @ (rows @ fit.beta)
        derivative = expit(z) * expit(-z)
        target += rows.T @ ((x.T * derivative**2) @ x) @ rows
    return target / (len(x) * max(1, len(pairs)))


def fisher_gain(rows, features, fisher_weight, covariance, target):
    """Score a pair's candidate sizes using 5x5 projections of the global matrices."""
    columns = rows @ covariance
    variance = np.einsum("ij,ij->i", features @ (columns @ rows.T), features)
    reduction = np.einsum("ij,ij->i", features @ (columns @ target @ columns.T), features)
    return np.maximum(0.0, fisher_weight * reduction / (1.0 + fisher_weight * variance))


def update(covariance, rows, fisher_weight):
    """Apply the scheduled rows together; duplicate rows add their information."""
    factors = rows * np.sqrt(fisher_weight)[:, None]
    projected = covariance @ factors.T
    updated = covariance - projected @ np.linalg.solve(
        np.eye(len(factors)) + factors @ projected, projected.T
    )
    return (updated + updated.T) / 2


class Candidates:
    def __init__(self, fit: Fit, counts: Counter, a: str, b: str, bucket: int):
        self.a, self.b = a, b
        seeding = not (fit.fitted(a) and fit.fitted(b))
        self.sizes, self.features, density = sizes_in(
            bucket, a == b, SEEDING_RATIO if seeding else math.inf
        )
        self.cells = [(a, b, int(n), int(m)) for n, m in self.sizes]
        self.seen = np.array([counts[cell] for cell in self.cells], dtype=float)
        self.density = density
        self.rows = self.fisher = None
        if fit.usable and a in fit.design.low_slopes and b in fit.design.low_slopes:
            self.rows = fit.design.pair(a, b)
            z = self.features @ (self.rows @ fit.beta)
            self.fisher = expit(z) * expit(-z)

    def coverage(self):
        return self.density / np.sqrt(1.0 + self.seen.sum()) / np.sqrt(1.0 + self.seen)

    def information(self, covariance, target):
        if self.rows is None:
            return np.zeros(len(self.sizes))
        return fisher_gain(self.rows, self.features, self.fisher, covariance, target)


class Sampler:
    def __init__(self, fit: Fit, members, counts, history, coverage_share=COVERAGE_SHARE):
        self.fit = fit
        self.members = sorted(members)
        if len(self.members) < 2:
            raise ValueError("at least two compatible, readable checkpoints are required")
        self.counts = Counter({key: sum(value) for key, value in counts.items()})
        self.history = history
        self.coverage_share = coverage_share
        self.target = whole_space(fit) if fit.usable else None

    def roster(self, bucket: int, limit: int) -> tuple[list[str], float]:
        # Use all pairs and integer sizes for information. The coverage term also values
        # games for a checkpoint with no fitted coefficients yet.
        seen = Counter()
        for (a, b, n, m), count in self.counts.items():
            if bucket // 2 < n + m <= bucket:
                seen[a] += count
                if a != b:
                    seen[b] += count
        recent = {}
        appearances = Counter()
        for order, batch in enumerate(self.history):
            participants = batch.get("policy_games", batch["roster"])
            appearances.update(iter(participants))
            if batch["bucket"] == bucket:
                recent.update(dict.fromkeys(participants, order))
        most_due = sorted(
            self.members,
            key=lambda a: (
                recent.get(a, -1),
                self.fit.fitted(a),
                appearances[a],
                seen[a],
                a,
            ),
        )
        # Keep a place for an informative opponent even with a deliberately small roster cap.
        chosen = most_due[: min(max(1, limit - 1), 2)]
        information, coverage = {}, {}
        for a, b in combinations(self.members, 2):
            options = Candidates(self.fit, self.counts, a, b, bucket)
            gain = options.information(self.fit.covariance, self.target)
            # Weight by the actual information-weighted sampling rule at the current fit.
            weighted = gain * options.density
            broad = options.coverage()
            broad_gain = float(broad @ gain / broad.sum())
            focused_gain = float(weighted @ gain / weighted.sum()) if weighted.sum() else broad_gain
            information[a, b] = (
                1 - self.coverage_share
            ) * focused_gain + self.coverage_share * broad_gain
            coverage[a, b] = float(broad.sum())
        max_info = max(information.values())
        max_coverage = max(coverage.values())

        def edge(a, b):
            pair = tuple(sorted((a, b)))
            info = information[pair] / max_info if max_info else 0.0
            broad = coverage[pair] / max_coverage
            return (1 - self.coverage_share) * info + self.coverage_share * broad

        while len(chosen) < min(limit, len(self.members)):
            remaining = [member for member in self.members if member not in chosen]
            chosen.append(max(remaining, key=lambda a: (sum(edge(a, b) for b in chosen), -seen[a])))
        values = [information[pair] for pair in combinations(sorted(chosen), 2)]
        return sorted(chosen), float(np.mean(values))

    def choose(self, buckets, limit: int, costs) -> tuple[int, list[str], str, dict]:
        phase = len(self.history) % (len(buckets) + 1)
        if phase < len(buckets):
            bucket = buckets[phase]
            roster, _ = self.roster(bucket, limit)
            return bucket, roster, "floor", {}
        choices, rates = {}, {}
        for bucket in buckets:
            roster, gain = self.roster(bucket, limit)
            choices[bucket] = roster
            rates[bucket] = gain / costs.get(bucket, STARTING_COST[bucket])
        if max(rates.values()) <= 0:
            # The floors already span all bands. Rotate the extra coverage batch too.
            winner = buckets[(len(self.history) // (len(buckets) + 1)) % len(buckets)]
            return winner, choices[winner], "coverage", rates
        winner = max(rates, key=rates.get)
        return winner, choices[winner], "information_per_second", rates

    def games(self, bucket: int, roster: list[str], seed: int) -> BatchSampler:
        return BatchSampler(self, bucket, roster, seed)


class BatchSampler:
    def __init__(self, sampler: Sampler, bucket: int, roster: list[str], seed: int):
        self.target = sampler.target
        self.coverage_share = sampler.coverage_share
        self.covariance = sampler.fit.covariance if sampler.fit.usable else None
        self.rng = np.random.default_rng(seed)
        groups = (
            Candidates(sampler.fit, sampler.counts, a, b, bucket)
            for a, b in combinations_with_replacement(sorted(roster), 2)
        )
        self.groups = [group for group in groups if len(group.cells)]
        self.cells = [cell for group in self.groups for cell in group.cells]
        self.ends = np.cumsum([len(group.cells) for group in self.groups])
        self.density = np.concatenate([group.density for group in self.groups])
        self.next_side: dict[Pairing, int] = {}

    def draw(self, count: int) -> list[Game]:
        result = []
        for start in range(0, count, DRAW_LOT):
            count_now = min(DRAW_LOT, count - start)
            coverage = np.concatenate([group.coverage() for group in self.groups])
            coverage /= coverage.sum()
            probability = coverage
            if self.covariance is not None and self.coverage_share < 1:
                gain = (
                    np.concatenate(
                        [group.information(self.covariance, self.target) for group in self.groups]
                    )
                    * self.density
                )
                if gain.sum() > 0:
                    probability = (
                        self.coverage_share * coverage
                        + (1.0 - self.coverage_share) * gain / gain.sum()
                    )
            indices = self.rng.choice(len(self.cells), size=count_now, p=probability)
            row_indices = np.searchsorted(self.ends, indices, side="right")
            offsets = np.r_[0, self.ends[:-1]]
            rows, weights = [], []
            for i, group_index in zip(indices, row_indices, strict=True):
                cell = self.cells[i]
                side = self.next_side.get(cell)
                if side is None:
                    side = int(self.rng.integers(2))
                self.next_side[cell] = 1 - side
                result.append(Game(cell, side))
                group = self.groups[group_index]
                local = i - offsets[group_index]
                group.seen[local] += 1
                if group.rows is not None:
                    rows.append(group.features[local] @ group.rows)
                    weights.append(group.fisher[local])
            if rows:
                self.covariance = update(self.covariance, np.array(rows), np.array(weights))
        return result
