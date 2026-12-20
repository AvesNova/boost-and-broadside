import json
import math
from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import expit

from lean.eval.sd_batch import DEFAULT_BUCKETS
from lean.eval.sd_crossover import (
    FLANK_SCALE_TOLERANCE,
    PROBABILITY_TOLERANCE,
    SCALE_BANDS,
    ZONES,
    CrossoverDraw,
    Target,
    crossover_targets,
    plan_crossover,
)
from lean.eval.sd_elo import REFERENCE_SIZE, Z95, Design, Fit


def test_coverage_stations_use_repeat_evidence_near_the_center_and_attainable_flanks():
    design = Design("abc", "a")
    beta = np.array([-0.8, 0.5, 2.4, 2.9, 3.4, 3.6, 2.5, 3.0])
    counts = {}
    for a, b in combinations("abc", 2):
        for n, m in product((2, 4, 8, 16, 32, 64), repeat=2):
            wins = round(512 * expit(design.row(a, b, n, m) @ beta))
            counts[a, b, n, m] = (wins, 512 - wins, 0)
    fit = Fit.solve(counts, "a")
    assert fit.usable
    targets = crossover_targets(fit, "abc", counts, DEFAULT_BUCKETS)
    assert {target.scale for target in targets} == set(range(SCALE_BANDS))
    assert {target.zone for target in targets} == set(ZONES)
    centers = {(t.cell[:2], t.scale): t for t in targets if t.zone == "center"}
    assert len({t.cell for t in targets}) == len(targets)
    for t in targets:
        _, _, n, m = t.cell
        assert min(int(math.log2(math.sqrt(n * m))), SCALE_BANDS - 1) == t.scale
        score = expit(fit.design.row(*t.cell) @ fit.beta)
        assert abs(score - ZONES[t.zone][0]) <= PROBABILITY_TOLERANCE
        assert t.goal == ZONES[t.zone][1]
        assert t.played == sum(counts.get(t.cell, (0, 0, 0)))
        anchor = centers.get((t.cell[:2], t.scale))
        if anchor and t is not anchor:
            scale_gap = abs(math.log2(n * m / math.prod(anchor.cell[2:]))) / 2
            assert scale_gap <= FLANK_SCALE_TOLERANCE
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
    fit = Fit(
        design, {}, design.width, "identified", np.array([0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    )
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


def known_fit(beta, covariance):
    design = Design("ab", "a")
    counts = {("a", "b", n, n): (1, 1, 0) for n in (1, 64)}
    return Fit(design, counts, design.width, "identified", np.array(beta), covariance)


def test_crossover_root_solves_the_quadratic_and_continues_past_the_range():
    # b's intercept, the slopes at one ship (a, b), then the slopes at 64 ships (a, b).
    fit = known_fit([-1.0, 2.0, 1.0, 2.0, 2.0], np.eye(5) * 1e-4)
    cross = fit.crossover("a", "b", 32)
    t = math.log2(cross["equivalent_ships"] / REFERENCE_SIZE)
    # a is linear with slope 2; b's slope is 1 at one ship and 2 at 64 ships.
    b_at_32 = -1.0 + 1.5 * 2 + (1 / 12) * 4
    assert cross["stronger"] == "a"
    assert 2 * t == pytest.approx(b_at_32)
    assert fit.prediction("a", "b", cross["equivalent_ships"], 32)["expected_score"] == (
        pytest.approx(0.5)
    )
    # Matching a at 2 ships needs b below one ship, on the continued end slope.
    beyond = known_fit([6.0, 2.0, 1.0, 2.0, 2.0], np.eye(5) * 1e-4).crossover("a", "b", 2)
    assert beyond["stronger"] == "b" and beyond["weaker"] == "a"
    t = math.log2(beyond["equivalent_ships"] / REFERENCE_SIZE)
    a_at_2 = 2 * -2.0
    b_at_one_ship = 6.0 + 1.5 * -3 + (1 / 12) * 9
    assert t < -3
    assert b_at_one_ship + 1.0 * (t + 3) == pytest.approx(a_at_2)
    assert not beyond["feasible"]
    json.dumps(beyond, allow_nan=False)


def test_crossover_band_matches_a_dense_scan_and_flags_an_unbounded_side():
    rng = np.random.default_rng(3)
    root = rng.normal(size=(5, 5)) * 0.1
    fit = known_fit([-0.6, 1.2, 0.8, 1.6, 2.4], root @ root.T + np.eye(5) * 0.01)
    cross = fit.crossover("a", "b", 8)
    stronger, weaker = cross["stronger"], cross["weaker"]
    grid = np.linspace(-8, 8, 160001)
    rows = fit.design.ratings(stronger, grid) - fit.design.rating(weaker, 8)
    spread = np.einsum("ij,jk,ik->i", rows, fit.covariance, rows)
    inside = np.abs(rows @ fit.beta) <= Z95 * np.sqrt(spread)
    low, high = np.log2(np.array(cross["ships_ci95"]) / REFERENCE_SIZE)
    assert grid[inside].min() == pytest.approx(low, abs=1e-3)
    assert grid[inside].max() == pytest.approx(high, abs=1e-3)
    assert not cross["interval_unbounded"] and not cross["interval_disjoint"]

    # An imprecise slope at 64 ships leaves the upper side unbounded.
    covariance = np.eye(5) * 1e-4
    covariance[4, 4] = covariance[3, 3] = 4.0
    wide = known_fit([-0.6, 1.2, 0.8, 1.6, 0.2], covariance).crossover("a", "b", 32)
    assert wide["interval_unbounded"]
    assert wide["ships_ci95"][1] is None
