"""Prospective validation of equal-size ladders and unequal-size SD-Elo forecasts."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binom, binomtest

from lean.eval.evaluator import ship_bucket
from lean.eval.rating import bradley_terry_fit
from lean.eval.sd_batch import Game
from lean.eval.sd_elo import Fit, canonical

REPEATS = 32
EQUAL_LOSS_MARGIN = 0.02


def equal_ladders(fit: Fit, sizes=(1, 4, 16, 64)) -> dict:
    """Use the existing ladder fitter on the same pool before any validation games."""
    indices = {a: i for i, a in enumerate(fit.design.members)}
    anchor = indices[fit.design.anchor]
    ladders = {}
    for n in sizes:
        rows = [
            (indices[a], indices[b], sum(values), values[0] + 0.5 * values[2])
            for (a, b, s, t), values in fit.counts.items()
            if s == t == n
        ]
        ratings, _ = bradley_terry_fit(rows, len(indices), anchor)
        ladders[n] = dict(zip(indices, ratings.tolist(), strict=True))
    return ladders


def predictive_range(logit: float, error: float, games: int) -> list[float]:
    """Binomial reference interval for future score, mixed over fitted logit uncertainty."""
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    probability = expit(logit + math.sqrt(2) * error * nodes)
    cdf = (
        binom.cdf(np.arange(games + 1)[:, None], games, probability) @ weights / math.sqrt(math.pi)
    )
    return [float(np.searchsorted(cdf, tail)) / games for tail in (0.025, 0.975)]


def plan(fit: Fit, members, repeats=REPEATS) -> list[dict]:
    if not fit.usable:
        raise ValueError(f"validation requires an identified fit, got {fit.status}")
    pairs = list(combinations(sorted(set(members) & set(fit.design.members)), 2))
    if len(pairs) < 3:
        raise ValueError("validation requires at least three playable fitted policies")
    ladders = equal_ladders(fit)
    result, used = [], set()
    appearances = defaultdict(int)

    def candidate(a, b, n, m):
        logit, error = fit.contrast(fit.design.row(a, b, n, m))
        return logit, error

    def add(kind, a, b, n, m, **metadata):
        (a, b, n, m), _ = canonical(a, b, n, m)
        logit, error = candidate(a, b, n, m)
        others = ladders.get(n, {}) if n == m else {}
        row = dict(
            kind=kind,
            a=a,
            b=b,
            n=n,
            m=m,
            games=repeats,
            bucket=ship_bucket(n + m),
            expected_score=float(expit(logit)),
            predictive95=predictive_range(logit, error, repeats),
            per_size_score=float(expit(others[a] - others[b])) if others else None,
            support=fit.support(a, b, n, m),
            **metadata,
        )
        result.append(row)
        used.add((a, b, n, m))
        appearances[a] += 1
        appearances[b] += 1

    def priority(value, desired, a, b):
        return abs(value - desired) + 0.03 * (appearances[a] + appearances[b])

    for n in ladders:
        for desired in (0.5, 0.78):
            a, b = min(
                ((a, b) for a, b in pairs if (a, b, n, n) not in used),
                key=lambda pair: priority(expit(abs(candidate(*pair, n, n)[0])), desired, *pair),
            )
            add("equal", a, b, n, n)
    for n, m in ((1, 2), (2, 4), (8, 16), (32, 64)):
        a = min({a for pair in pairs for a in pair}, key=lambda a: (appearances[a], a))
        add("unequal_self_play", a, a, n, m)
    for n, m in ((1, 3), (4, 7), (12, 30), (20, 64)):
        _, a, b = min(
            (priority(expit(candidate(a, b, n, m)[0]), 0.65, a, b), a, b)
            for pair in pairs
            for a, b in (pair, pair[::-1])
        )
        add("unequal_ratio", a, b, n, m)
    for n in (4, 8, 16, 64):
        crosses = []
        for a, b in pairs:
            gap, _ = candidate(a, b, n, n)
            strong, weak = (a, b) if gap >= 0 else (b, a)
            slope = fit.beta[fit.design.slopes[strong]]
            size = n * 2 ** (-abs(gap) / slope)
            lo, hi = math.ceil(size) - 1, math.floor(size) + 1
            if not 1 <= lo < hi <= n:
                continue
            if any(canonical(strong, weak, m, n)[0] in used for m in (lo, hi)):
                continue
            crosses.append((priority(size / n, 0.6, strong, weak), strong, weak, lo, hi, size))
        if not crosses:
            raise ValueError(f"no feasible bracket around a crossover at {n} ships")
        _, strong, weak, lo, hi, size = min(crosses)
        meta = dict(stronger=strong, weaker=weak, weaker_ships=n, predicted_equivalent_ships=size)
        add("crossover_below", strong, weak, lo, n, **meta)
        add("crossover_above", strong, weak, hi, n, **meta)
    return result


def queues(rows, seed):
    grouped = defaultdict(list)
    for row in rows:
        for index in range(row["games"]):
            game = Game((row["a"], row["b"], row["n"], row["m"]), index % 2)
            grouped[row["bucket"]].append(game)
    rng = np.random.default_rng(seed)
    for bucket, games in sorted(grouped.items()):
        rng.shuffle(games)
        yield bucket, games


def summarize(rows: list[dict], outcomes: dict) -> dict:
    """Paired loss comparison and forecast coverage over the frozen cells."""
    rng = np.random.default_rng(711)
    equal_delta = []
    results = []

    def log_loss(p, y):
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        return -y * np.log(p) - (1.0 - y) * np.log1p(-p)

    for row in rows:
        key = tuple(row[k] for k in ("a", "b", "n", "m"))
        y = np.array([0.5 if result == 2 else float(result == 0) for result in outcomes[key]])
        if len(y) != row["games"]:
            raise ValueError(f"validation outcome count does not match its frozen plan: {key}")
        pd = row["expected_score"]
        observed = float(y.mean())
        low, high = row["predictive95"]
        losses = log_loss(pd, y)
        baseline = row["per_size_score"]
        if row["kind"] == "equal" and baseline is not None:
            equal_delta.append(float((losses - log_loss(baseline, y)).mean()))
        results.append(
            dict(
                **row,
                observed_score=observed,
                residual=observed - pd,
                covered=low <= observed <= high,
                score_loss=float(losses.mean()),
                draws=int((y == 0.5).sum()),
            )
        )

    equal_delta = np.array(equal_delta)
    boot = rng.choice(equal_delta, (5000, len(equal_delta)), replace=True).mean(axis=1)
    interval = np.quantile(boot, [0.025, 0.975]).tolist()
    unequal = [row for row in results if row["n"] != row["m"]]
    covered = sum(row["covered"] for row in unequal)
    # This reference test is descriptive: fitted parameter error can be shared across cells.
    coverage_p = binomtest(covered, len(unequal), 0.95, alternative="less").pvalue
    larger_side_residuals = [
        row["residual"] if row["n"] > row["m"] else -row["residual"]
        for row in unequal
        if row["n"] != row["m"]
    ]
    return dict(
        cells=results,
        crossover_brackets=crossover_residuals(results),
        equal_cells=len(equal_delta),
        equal_loss_delta=float(equal_delta.mean()),
        equal_delta_ci95=interval,
        equal_loss_margin=EQUAL_LOSS_MARGIN,
        unequal_cells=len(unequal),
        unequal_covered=covered,
        coverage_reference_p=coverage_p,
        unequal_mae=float(np.mean([abs(row["residual"]) for row in unequal])),
        larger_side_score_residual=float(np.mean(larger_side_residuals)),
        status="provisional"
        if interval[1] > EQUAL_LOSS_MARGIN or coverage_p < 0.05
        else "passed_pilot",
    )


def crossover_residuals(rows: list[dict]) -> list[dict]:
    """Interpolate the observed crossover only where the fielded counts bracket 50%."""
    groups = defaultdict(list)
    for row in rows:
        if "predicted_equivalent_ships" in row:
            groups[row["stronger"], row["weaker"], row["weaker_ships"]].append(row)
    comparisons = []
    for (stronger, weaker, n), (before, after) in groups.items():
        ships, observed, logits = [], [], []
        for row in (before, after):
            as_a = row["a"] == stronger
            ships.append(row["n"] if as_a else row["m"])
            score = row["observed_score"] if as_a else 1.0 - row["observed_score"]
            observed.append(score)
            logits.append(logit((score * row["games"] + 0.5) / (row["games"] + 1.0)))
        estimate = None
        if observed[0] <= 0.5 <= observed[1] and logits[1] > logits[0]:
            proportion = -logits[0] / (logits[1] - logits[0])
            estimate = float(ships[0] * 2 ** (proportion * math.log2(ships[1] / ships[0])))
        prediction = before["predicted_equivalent_ships"]
        comparisons.append(
            dict(
                stronger=stronger,
                weaker=weaker,
                weaker_ships=n,
                comparison_ships=ships,
                stronger_observed_score=observed,
                predicted_equivalent_ships=prediction,
                observed_equivalent_ships=estimate,
                residual_ships=estimate - prediction if estimate is not None else None,
            )
        )
    return comparisons
