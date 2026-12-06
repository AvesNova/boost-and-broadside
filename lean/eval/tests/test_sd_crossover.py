import math
from collections import Counter
from itertools import combinations, product

import numpy as np
from scipy.special import expit

from lean.eval.sd_batch import DEFAULT_BUCKETS
from lean.eval.sd_crossover import (
    ZONES,
    CrossoverDraw,
    Target,
    crossover_targets,
    plan_crossover,
)
from lean.eval.sd_elo import Design, Fit


def test_coverage_stations_use_repeat_evidence_near_the_center_and_attainable_flanks():
    design = Design("abc", "a")
    beta = np.array([-0.8, 0.5, 3.0, 2.7, 3.2])
    counts = {}
    for a, b in combinations("abc", 2):
        for n, m in product((2, 4, 8, 16, 32, 64), repeat=2):
            wins = round(512 * expit(design.row(a, b, n, m) @ beta))
            counts[a, b, n, m] = (wins, 512 - wins, 0)
    fit = Fit.solve(counts, "a")
    assert fit.usable
    targets = crossover_targets(fit, "abc", counts, DEFAULT_BUCKETS)
    assert {target.scale for target in targets} == set(range(6))
    assert {target.zone for target in targets} == set(ZONES)
    centers = {(t.cell[:2], t.scale): t for t in targets if t.zone == "center"}
    assert len({t.cell for t in targets}) == len(targets)
    for t in targets:
        _, _, n, m = t.cell
        assert min(int(math.log2(math.sqrt(n * m))), 5) == t.scale
        score = expit(fit.design.row(*t.cell) @ fit.beta)
        assert abs(score - ZONES[t.zone][0]) <= 0.10
        assert t.goal == ZONES[t.zone][1]
        assert t.played == sum(counts.get(t.cell, (0, 0, 0)))
        anchor = centers.get((t.cell[:2], t.scale))
        if anchor and t is not anchor:
            assert abs(math.log2(n * m / math.prod(anchor.cell[2:]))) / 2 <= 0.25
    assert any(t.missing == 0 for t in targets)


def test_pair_scale_floor_takes_precedence_over_cost_and_counts_pending_games():
    small = Target(("a", "b", 2, 2), 1, "center", 16, 15)
    large = Target(("a", "b", 36, 46), 5, "center", 16, 14)
    flank = Target(("b", "c", 35, 52), 5, "low", 8, 4)
    plan = plan_crossover([small, large, flank], 3, {4: 1e-6, 128: 1.0})
    assert plan is not None
    assert (plan.bucket, plan.roster, plan.scale) == (128, ["a", "b", "c"], 5)
    first = CrossoverDraw(plan, 17)
    games = first.draw(2) + first.draw(4)
    assert games == CrossoverDraw(plan, 17).draw(6)
    assert Counter(game.cell for game in games) == {large.cell: 2, flank.cell: 4}
    assert sum(game.side for game in games) == 3
    assert all(game.purpose == "crossover_coverage" for game in games)
    # The simulator may refill further in a batch. Its extra games still use the local band.
    assert {game.cell for game in first.draw(20)} <= {large.cell, flank.cell}
    assert plan_crossover([Target(small.cell, 1, "center", 16, 16)], 2, {}) is None
