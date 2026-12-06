"""Steer crossover probes using repeated errors from forecasts recorded before play."""

from __future__ import annotations

import dataclasses
import json
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from lean.eval.sd_batch import DEFAULT_BUCKETS
from lean.eval.sd_crossover import (
    FLANK_SCALE_TOLERANCE,
    CrossoverPlan,
    Target,
    grid,
    pack,
    progress,
)
from lean.eval.sd_elo import Z95, Fit, Pairing, canonical
from lean.eval.versions import GAME_VERSION

RECENT_BATCHES = 512
FOLLOW_UP_EVERY = 4
FOLLOW_UP_GAMES = 8
MAX_FOLLOW_UP_GAMES = 32
FLANK_LOG_ODDS = math.log(3)


@dataclass(frozen=True)
class Forecast:
    batch: int
    cell: Pairing
    games: int
    expected: float
    observed: float
    variance: float


def recent_forecasts(db, game) -> list[Forecast]:
    """Read comparable, completed collection games and their frozen SD-Elo scores."""
    query = """
        WITH recent AS (
            SELECT id FROM sd_batches
            WHERE kind='collect' AND status='completed' ORDER BY id DESC LIMIT ?
        )
        SELECT g.batch_id,g.agent_a,g.agent_b,c.description,COUNT(*),SUM(g.expected_score),
               SUM(CASE g.result WHEN 0 THEN 1.0 WHEN 2 THEN .5 ELSE 0 END),
               SUM(g.expected_score * (1 - g.expected_score))
        FROM recent JOIN sd_games g ON g.batch_id=recent.id
        JOIN conditions c ON c.id=g.conditions
        WHERE c.version=? AND g.agent_a <> g.agent_b AND g.expected_score BETWEEN .30 AND .70
        GROUP BY g.batch_id,g.agent_a,g.agent_b,g.conditions
    """
    game_description = json.loads(json.dumps(dataclasses.asdict(game)))
    specs = {}
    forecasts = []
    for batch, a, b, description, n, expected, observed, variance in db.execute(
        query, (RECENT_BATCHES, GAME_VERSION)
    ):
        if description not in specs:
            spec = json.loads(description)
            specs[description] = spec["sizes"] if spec["game"] == game_description else None
        if specs[description] is None:
            continue
        cell, flipped = canonical(a, b, *specs[description])
        if flipped:
            observed, expected = n - observed, n - expected
        forecasts.append(Forecast(batch, cell, n, expected, observed, variance))
    return forecasts


def _scale(cell: Pairing) -> float:
    return math.log2(math.prod(cell[2:])) / 2


@dataclass(frozen=True)
class Signal:
    center: Target
    residual: float
    excess: float
    games: int


def confirmed_errors(fit: Fit, targets: list[Target], forecasts: list[Forecast]) -> list[Signal]:
    """Screen for directional errors reproduced in multiple batches near one station."""
    forecasts_by_pair = defaultdict(list)
    for row in forecasts:
        forecasts_by_pair[row.cell[:2]].append(row)
    signals = []
    for center in targets:
        if center.zone != "center":
            continue
        anchor = _scale(center.cell)
        rows = []
        for row in forecasts_by_pair[center.cell[:2]]:
            if abs(_scale(row.cell) - anchor) > FLANK_SCALE_TOLERANCE:
                continue
            current = expit(fit.design.row(*row.cell) @ fit.beta)
            if abs(current - row.expected / row.games) <= 0.10:
                rows.append(row)
        n = sum(row.games for row in rows)
        if n < 16:
            continue
        errors = defaultdict(float)
        for row in rows:
            errors[row.batch] += row.observed - row.expected
        residual = sum(errors.values()) / n
        noise = math.sqrt(sum(row.variance for row in rows)) / n
        excess = abs(residual) - max(0.10, Z95 * noise)
        if excess > 0 and sum(error * residual > 0 for error in errors.values()) >= 2:
            signals.append(Signal(center, residual, excess, n))
    return signals


def _measured_bracket(logits, games, observed):
    """Closest ordered points whose recorded scores clearly straddle one half."""
    clear = (games >= 8) & (abs(observed - 0.5 * games) > 0.5 * Z95 * np.sqrt(games))
    low = np.unique(logits[clear & (observed < 0.5 * games)])
    high = np.unique(logits[clear & (observed > 0.5 * games)])
    if not len(low) or not len(high):
        return low, high, None
    above = np.searchsorted(high, low, side="right")
    choices = [
        (float(high[j] - p), float(p), float(high[j]))
        for p, j in zip(low, above, strict=True)
        if j < len(high)
    ]
    bracket = min(choices) if choices else None
    return low, high, bracket


@dataclass(frozen=True)
class FollowUp:
    target: Target
    residual: float
    excess: float
    evidence_games: int


def follow_up_targets(fit: Fit, counts, signals: list[Signal], buckets) -> list[FollowUp]:
    sizes, scale, _, features = grid(tuple(DEFAULT_BUCKETS))
    capacities = np.array([1 << (int(n + m) - 1).bit_length() for n, m in sizes])
    allowed = np.isin(capacities, tuple(buckets))
    result = []
    for signal in signals:
        a, b, _, _ = signal.center.cell
        anchor = _scale(signal.center.cell)
        neighbors = np.flatnonzero(abs(scale - anchor) <= FLANK_SCALE_TOLERANCE)
        logits = features[neighbors] @ (fit.design.pair(a, b) @ fit.beta)
        cells = [(a, b, int(n), int(m)) for n, m in sizes[neighbors]]
        wins, losses, draws = np.array([counts.get(cell, (0, 0, 0)) for cell in cells]).T
        games = wins + losses + draws
        observed = wins + 0.5 * draws
        low, high, bracket = _measured_bracket(logits, games, observed)
        legal = allowed[neighbors] & (games < MAX_FOLLOW_UP_GAMES)
        has_low, has_high = bool(len(low)), bool(len(high))
        search_lower = has_high if has_low != has_high else signal.residual > 0
        if bracket is not None:
            width, below, above = bracket
            # The ordinary 25–75% bracket is the initial resolution target.
            if width <= 2 * FLANK_LOG_ODDS:
                continue
            desired = (below + above) / 2
            legal &= (logits > below) & (logits < above)
        elif search_lower:
            desired = (
                min(-FLANK_LOG_ODDS, float(high.min()) - FLANK_LOG_ODDS)
                if len(high)
                else (-FLANK_LOG_ODDS)
            )
            legal &= logits < (high.min() if len(high) else 0)
        else:
            desired = (
                max(FLANK_LOG_ODDS, float(low.max()) + FLANK_LOG_ODDS)
                if len(low)
                else (FLANK_LOG_ODDS)
            )
            legal &= logits > (low.max() if len(low) else 0)
        options = np.flatnonzero(legal)
        if not len(options):
            continue
        distance = abs(logits[options] - desired) + 2 * abs(scale[neighbors[options]] - anchor)
        choice = options[np.argmin(distance)]
        played = int(games[choice])
        target = Target(
            cells[choice],
            signal.center.scale,
            "probe",
            min(played + FOLLOW_UP_GAMES, MAX_FOLLOW_UP_GAMES),
            played,
            "crossover_follow_up",
        )
        result.append(FollowUp(target, signal.residual, signal.excess, signal.games))
    return sorted(result, key=lambda item: (item.excess, item.evidence_games), reverse=True)


def plan_follow_up(targets: list[Target], follow_ups: list[FollowUp], limit: int) -> CrossoverPlan:
    """Run the strongest probe with other probes and coverage work in the same bucket."""
    primary = follow_ups[0].target
    bucket, scale = primary.bucket, primary.scale
    probes = [
        item.target
        for item in follow_ups
        if item.target.bucket == bucket and item.target.scale == scale
    ]
    coverage = [target for target in targets if target.bucket == bucket and target.scale == scale]
    roster, _ = pack(probes + coverage, limit, include=primary.cell[:2])
    # A probe can revisit a coverage cell. Give each physical matchup a single queue entry.
    unique = {target.cell: target for target in coverage + probes}
    eligible = [target for target in unique.values() if set(target.cell[:2]) <= set(roster)]
    return CrossoverPlan(bucket, roster, scale, eligible, progress(targets))
