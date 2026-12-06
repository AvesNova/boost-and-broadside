"""Schedule repeat games along pairwise crossovers on log ship-count axes."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product

import numpy as np
from scipy.special import expit

from lean.eval.sd_batch import Game
from lean.eval.sd_elo import MAX_SHIPS, REFERENCE_SIZE, Fit, Pairing

# One station per doubling of the geometric mean of the two fleet sizes.
SCALE_BANDS = MAX_SHIPS.bit_length() - 1
ZONES = {"center": (0.50, 16), "low": (0.25, 8), "high": (0.75, 8)}
PROBABILITY_TOLERANCE = 0.10
FLANK_SCALE_TOLERANCE = 0.25


@dataclass(frozen=True)
class Target:
    cell: Pairing
    scale: int
    zone: str
    goal: int
    played: int
    purpose: str = "crossover_coverage"

    @property
    def bucket(self) -> int:
        return 1 << (sum(self.cell[2:]) - 1).bit_length()

    @property
    def missing(self) -> int:
        return max(0, self.goal - self.played)


@cache
def grid(buckets: tuple[int, ...]):
    sizes = np.array(
        [
            (n, m)
            for n, m in product(range(1, MAX_SHIPS + 1), repeat=2)
            if 1 << (n + m - 1).bit_length() in buckets
        ],
        dtype=int,
    )
    logs = np.log2(sizes)
    scale = logs.mean(axis=1)
    octave = np.minimum(scale.astype(int), SCALE_BANDS - 1)
    features = np.column_stack((np.ones(len(sizes)), logs - np.log2(REFERENCE_SIZE)))
    return sizes, scale, octave, features


def crossover_targets(fit: Fit, members, counts, buckets) -> list[Target]:
    """Choose a discrete center and its attainable flanks for each pair and octave."""
    sizes, scale, octave, features = grid(tuple(sorted(buckets)))
    targets = []

    for a, b in combinations(sorted(members), 2):
        scores = expit(features @ (fit.design.pair(a, b) @ fit.beta))

        def pick(indices, aim, zone, band):
            prediction, goal = ZONES[zone]
            error = abs(scores[indices] - prediction)
            positions = indices[error <= PROBABILITY_TOLERANCE]
            if not len(positions):
                return None
            distance = abs(scale[positions] - aim) / 0.5 + abs(scores[positions] - prediction) / 0.1
            # Reuse repeat evidence near the desired point. A large historical game count
            # cannot move the anchor to the other end of the octave.
            nearby = np.flatnonzero(distance <= distance.min() + 0.5)
            candidates = []
            for index in nearby:
                n, m = map(int, sizes[positions[index]])
                cell = (a, b, n, m)
                played = sum(counts.get(cell, (0, 0, 0)))
                candidates.append(
                    (-min(played, goal), float(distance[index]), cell, played, positions[index])
                )
            _, _, cell, played, position = min(candidates)
            return Target(cell, band, zone, goal, played), position

        for band in range(SCALE_BANDS):
            candidates = np.flatnonzero(octave == band)
            center = pick(candidates, band + 0.5, "center", band)
            if center:
                anchor = scale[center[1]]
                targets.append(center[0])
            else:
                anchor = band + 0.5
            flanks = candidates[abs(scale[candidates] - anchor) <= FLANK_SCALE_TOLERANCE]
            low, high = [pick(flanks, anchor, zone, band) for zone in ("low", "high")]
            if center or (low and high):
                targets.extend(flank[0] for flank in (low, high) if flank)
    return targets


def progress(targets: list[Target]) -> dict[int, dict[str, int]]:
    remaining = defaultdict(Counter)
    for target in targets:
        band = remaining[target.scale]
        band["target_games"] += target.goal
        band["missing_games"] += target.missing
        band["targets"] += 1
        band["complete_targets"] += target.missing == 0
    return {scale: dict(stats) for scale, stats in sorted(remaining.items())}


def pack(targets: list[Target], limit: int, *, include=()) -> tuple[list[str], int]:
    """Load policies that together cover a large number of games due in this bucket."""
    edges = Counter()
    for target in targets:
        if target.missing:
            edges[target.cell[:2]] += target.missing
    if not edges:
        return [], 0
    roster = list(include or max(edges, key=lambda pair: (edges[pair], pair)))
    candidates = sorted({member for pair in edges for member in pair} - set(roster))
    while candidates and len(roster) < limit:
        value, member = max(
            (sum(edges[tuple(sorted((a, b)))] for b in roster), a) for a in candidates
        )
        if not value:
            break
        roster.append(member)
        candidates.remove(member)
    roster.sort()
    return roster, sum(edges[pair] for pair in combinations(roster, 2))


@dataclass
class CrossoverPlan:
    bucket: int
    roster: list[str]
    scale: int
    targets: list[Target]
    coverage: dict[int, dict[str, int]]


def plan_crossover(targets: list[Target], limit: int, costs) -> CrossoverPlan | None:
    coverage = progress(targets)
    available = {scale: info for scale, info in coverage.items() if info["missing_games"]}
    if not available:
        return None
    scale = max(
        available, key=lambda s: (available[s]["missing_games"] / available[s]["target_games"], s)
    )
    grouped = defaultdict(list)
    for target in targets:
        if target.scale == scale:
            grouped[target.bucket].append(target)
    choices = []
    for bucket, group in grouped.items():
        roster, missing = pack(group, limit)
        if missing:
            choices.append((missing, -costs.get(bucket, float(bucket)), bucket, roster))
    _, _, bucket, roster = max(choices)
    eligible = [target for target in grouped[bucket] if set(target.cell[:2]) <= set(roster)]
    return CrossoverPlan(bucket, roster, scale, eligible, coverage)


class CrossoverDraw:
    """Draw repeats from the planned cells, crediting pending games against their floors."""

    def __init__(self, plan: CrossoverPlan, seed: int):
        self.targets = plan.targets
        self.rng = np.random.default_rng(seed)
        self.pending = Counter()
        self.sides = {}

    def draw(self, count: int) -> list[Game]:
        games = []
        for _ in range(count):
            deficits = [max(0, t.missing - self.pending[t.cell]) for t in self.targets]
            probes = [
                deficit if target.purpose == "crossover_follow_up" else 0
                for target, deficit in zip(self.targets, deficits, strict=True)
            ]
            if sum(probes):
                weights = probes
            elif sum(deficits):
                weights = deficits
            else:
                # Keep pending overfill spread across the same crossover when this roster's
                # floors have been scheduled and the simulator has more slots to fill.
                weights = [t.goal / (1 + t.played + self.pending[t.cell]) for t in self.targets]
            weights = np.asarray(weights, dtype=float)
            target = self.targets[self.rng.choice(len(weights), p=weights / weights.sum())]
            side = self.sides.get(target.cell)
            if side is None:
                side = int(self.rng.integers(2))
            self.sides[target.cell] = 1 - side
            self.pending[target.cell] += 1
            games.append(Game(target.cell, side, target.purpose))
        return games
