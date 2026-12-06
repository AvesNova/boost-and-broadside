import math
from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest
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


def test_frozen_error_probes_search_the_missing_side_and_stop_after_a_bracket():
    from lean.eval.sd_followup import Forecast, confirmed_errors, follow_up_targets, plan_follow_up

    design = Design("abc", "a")
    fit = Fit(design, {}, design.width, "identified", np.array([0.0, 0.0, 3.0, 3.0, 3.0]))
    center = Target(("a", "b", 16, 16), 4, "center", 16, 0)
    other = Target(("b", "c", 16, 16), 4, "center", 16, 0)
    forecasts = [
        Forecast(1, center.cell, 16, 8.0, 14.0, 4.0),
        Forecast(2, center.cell, 16, 8.0, 14.0, 4.0),
    ]
    assert confirmed_errors(fit, [center], forecasts[:1]) == []
    assert confirmed_errors(fit, [center], [Forecast(1, center.cell, 64, 32.0, 61.0, 16.0)]) == []
    signals = confirmed_errors(fit, [center, other], forecasts)
    assert len(signals) == 1 and signals[0].residual == 0.375
    direct = {center.cell: (28, 4, 0)}
    due = follow_up_targets(fit, direct, signals, DEFAULT_BUCKETS)
    assert len(due) == 1
    probe = due[0].target
    assert probe.missing == 8
    assert expit(fit.design.row(*probe.cell) @ fit.beta) < 0.5
    plan = plan_follow_up([center, other], due, 3)
    assert plan.roster[:2] == ["a", "b"]
    assert {game.purpose for game in CrossoverDraw(plan, 9).draw(8)} == {"crossover_follow_up"}
    direct[probe.cell] = (1, 15, 0)
    assert follow_up_targets(fit, direct, signals, DEFAULT_BUCKETS) == []


def test_forecast_loader_uses_only_completed_compatible_collection_games(tmp_path):
    from lean.eval.sd_batch import Archive
    from lean.eval.sd_followup import recent_forecasts
    from lean.eval.store import Store
    from lean.game import GameConfig

    game = GameConfig()
    archive = Archive(Store(tmp_path / "store.sqlite"))
    condition = archive.store.add_conditions(game, (20, 15))
    other_condition = archive.store.add_conditions(GameConfig(clock_ticks=1), (20, 15))
    for kind, completed, conditions in [
        ("collect", True, condition),
        ("collect", True, other_condition),
        ("validation", True, condition),
        ("collect", False, condition),
    ]:
        batch, _ = archive.start(kind, 64, ["a", "b"], 2, None, 300)
        with archive.db:
            archive.db.executemany(
                """INSERT INTO sd_games
                   (batch_id,game_index,expected_score,result,agent_a,agent_b,conditions,side)
                   VALUES (?,?,?,?,?,?,?,?)""",
                [
                    (batch, 0, 0.4, 0, "b", "a", conditions, 0),
                    (batch, 1, 0.4, 2, "b", "a", conditions, 1),
                ],
            )
        if completed:
            archive.finish(batch, {})
    rows = recent_forecasts(archive.db, game)
    assert len(rows) == 1
    assert rows[0].cell == ("a", "b", 15, 20)
    assert rows[0].games == 2
    assert rows[0].expected == pytest.approx(1.2)
    assert rows[0].observed == pytest.approx(0.5)
    archive.db.close()
