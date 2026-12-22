import dataclasses
import json
import math
from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import expit

from bnb.eval import sd_report
from bnb.eval.rating import ELO_PER_NAT
from bnb.eval.sd_elo import (
    MIN_SLOPE,
    REFERENCE_SIZE,
    Z95,
    Design,
    Fit,
    Pool,
    size_basis,
    slope_basis,
)
from bnb.eval.store import Store
from bnb.eval.versions import GAME_VERSION, INFERENCE_VERSION
from bnb.game import GameConfig


def test_full_store_filters_and_reorients(tmp_path):
    game = GameConfig()
    for name in ("store-old.sqlite", "store-sd-elo.sqlite"):
        store = Store(tmp_path / name)
        with store.connection:
            store.connection.executemany(
                "INSERT INTO agents VALUES (?,?,?)",
                [
                    (a, k, f'{{"inference_version":{v}}}')
                    for a, k, v in (
                        ("a", "network", INFERENCE_VERSION),
                        ("b", "network", INFERENCE_VERSION),
                        ("old", "network", INFERENCE_VERSION - 1),
                        ("script", "scripted", INFERENCE_VERSION),
                        ("random", "random", INFERENCE_VERSION),
                    )
                ],
            )
        direct = store.add_conditions(game, (10, 4))
        reverse = store.add_conditions(game, (4, 10))
        equal = store.add_conditions(game, (4, 4))
        wrong = store.add_conditions(dataclasses.replace(game, training_spawn=True), (10, 4))
        store.add_games("a", "b", direct, [0, 1], [0, 2], [1, 2])
        store.add_games("b", "a", reverse, [1], [0], [1])
        store.add_games("a", "a", reverse, [1], [1], [1])
        store.add_games("a", "a", equal, [1], [1], [1])
        for a, c in (("a", wrong), ("old", direct), ("script", direct), ("random", direct)):
            store.add_games(a, "b", c, [0], [0], [1])
        # Keep another condition with identical settings at the wrong game version.
        store.connection.execute(
            "INSERT INTO conditions "
            "SELECT 'old_version', ?, description FROM conditions WHERE id=?",
            (GAME_VERSION - 1, direct),
        )
        store.add_games("a", "b", "old_version", [1], [0], [1])
        store.connection.close()

    pool = Pool.read(tmp_path, game)
    # Scripted and random agents qualify by the conditions' game version alone.
    assert pool.counts == {
        ("a", "b", 10, 4): (2, 2, 2),
        ("a", "a", 4, 10): (0, 2, 0),
        ("b", "script", 4, 10): (0, 2, 0),
        ("b", "random", 4, 10): (0, 2, 0),
    }
    assert set(pool.agents) == {"a", "b"}
    assert pool.kinds == dict(a="network", b="network", script="scripted", random="random")
    assert pool.stores["store-old.sqlite"] == dict(total=10, eligible=6, equal_self_play=1)


SYNTHETIC_SIZES = (1, 2, 4, 8, 16, 32)


def simulated_counts(beta, games=2000, sizes=SYNTHETIC_SIZES):
    design = Design("abc", "a")
    counts = {}
    for a, b in combinations("abc", 2):
        for n, m in product(sizes, repeat=2):
            wins = round(games * expit(design.row(a, b, n, m) @ beta))
            counts[a, b, n, m] = (wins, games - wins, 0)
    return counts


def simulated_self_play(beta, n, m, games=1000):
    wins = round(games * expit(Design("abc", "a").row("a", "a", n, m) @ beta))
    return wins, games - wins, 0


def synthetic_counts():
    # Intercepts of b and c; slopes at one ship for a, b, c; slopes at 64 ships for a, b, c.
    beta = np.array([-0.7, 0.8, 2.6, 1.0, 1.8, 1.4, 1.8, 3.0])
    return simulated_counts(beta), beta


def test_size_basis_is_quadratic_inside_and_linear_outside():
    t = np.linspace(-3, 3, 13)
    low, high = 1.5, 0.3
    strength = size_basis(t) @ [low, high]
    slope = (low + high) / 2
    curvature = (high - low) / 12
    np.testing.assert_allclose(strength, slope * t + curvature * t**2)
    np.testing.assert_allclose(slope_basis(t) @ [low, high], slope + 2 * curvature * t)
    beyond = size_basis(np.array([3.0, 5.0, -3.0, -4.0])) @ [low, high]
    assert beyond[1] - beyond[0] == pytest.approx(2 * high)
    assert beyond[3] - beyond[2] == pytest.approx(-low)


def test_fit_recovers_quadratic_scaling_and_joint_crossover():
    counts, beta = synthetic_counts()
    fit = Fit.solve(counts, "a")
    assert fit.usable
    np.testing.assert_allclose(fit.beta, beta, atol=0.01)
    x = fit.design.row
    np.testing.assert_allclose(x("a", "b", 4, 10) + x("b", "c", 10, 18), x("a", "c", 4, 18))
    assert (
        fit.prediction("a", "b", 16, 16)["elo_difference"]
        > fit.prediction("a", "b", 4, 4)["elo_difference"]
    )
    policies = fit.policies((1, 8, 64))
    slopes = policies["c"]["elo_per_doubling"]
    assert slopes["1"]["estimate"] == pytest.approx(1.8 * ELO_PER_NAT, rel=0.01)
    assert slopes["64"]["estimate"] == pytest.approx(3.0 * ELO_PER_NAT, rel=0.01)
    assert slopes["8"]["estimate"] == pytest.approx(
        (1.8 + (3.0 - 1.8) * 3 / 6) * ELO_PER_NAT, rel=0.01
    )
    curvature = policies["c"]["curvature"]
    assert curvature["ci95"][0] < (3.0 - 1.8) / 6 * ELO_PER_NAT < curvature["ci95"][1]

    truth = Fit(fit.design, counts, fit.design.width, "identified", beta, fit.covariance)
    cross = fit.crossover("b", "a", 16)
    expected = REFERENCE_SIZE * 2 ** truth.equivalent_log_size(
        cross["stronger"], cross["weaker"], 16
    )
    assert (cross["stronger"], cross["weaker"]) == ("a", "b")
    assert cross["ships_ci95"][0] < expected < cross["ships_ci95"][1]
    assert not cross["interval_unbounded"] and not cross["interval_disjoint"]
    assert cross["ratio"] == pytest.approx(16 / cross["equivalent_ships"])
    assert fit.prediction("a", "b", cross["equivalent_ships"], 16)[
        "expected_score"
    ] == pytest.approx(0.5)
    assert fit.prediction("b", "a", 4, 16)["observed_score"] == pytest.approx(
        1 - fit.prediction("a", "b", 16, 4)["observed_score"]
    )
    assert fit.prediction("b", "a", 64, 1)["support"] == [
        "size_a_outside_observed_range",
        "ratio_outside_pair_range",
    ]

    # Equal sizes leave a common shift of every low-end slope and of every high-end slope.
    equal = {k: v for k, v in counts.items() if k[2] == k[3]}
    fit = Fit.solve(equal, "a")
    assert fit.status == "rank_deficient"
    assert fit.rank == fit.design.width - 2
    assert fit.unidentified == set("abc") and not fit.fitted("a")
    assert fit.covariance is None
    for n, m in ((1, 2), (16, 32)):
        assert not Fit.solve(equal, "a").usable
        equal["a", "a", n, m] = simulated_self_play(beta, n, m)
    assert Fit.solve(equal, "a").usable


def test_vectorised_rows_match_single_rows():
    design = Design("abc", "a")
    pairings = [("a", "b", 1, 64), ("b", "c", 3, 7), ("c", "a", 100, 2), ("b", "b", 5, 9)]
    np.testing.assert_array_equal(
        design.rows(pairings).toarray(), np.array([design.row(*pairing) for pairing in pairings])
    )
    assert design.rows([]).shape == (0, design.width)


def test_warm_start_reaches_the_cold_optimum():
    counts, _ = synthetic_counts()
    cold = Fit.solve(counts, "a")
    earlier = Fit.solve({k: v for k, v in counts.items() if k[1] != "c"}, "a")
    warm = Fit.solve(counts, "a", start=earlier)
    assert warm.usable
    np.testing.assert_allclose(warm.beta, cold.beta, atol=1e-4)


def test_a_policy_that_lost_every_game_is_left_out_as_unratable():
    counts, _ = synthetic_counts()
    for n in (2, 8, 32):
        counts["a", "d", n, n] = (50, 0, 0)
        counts["a", "e", n, n] = (30, 20, 0)
    counts["b", "d", 8, 8] = (50, 0, 0)
    counts["b", "e", 8, 8] = (20, 25, 5)
    # e also swept d, a separated cell that leaves e's own estimate finite.
    counts["d", "e", 4, 4] = (0, 40, 0)
    fit = Fit.solve(counts, "a")
    assert fit.status == "identified"
    assert fit.unratable == {"d": 240}
    assert fit.design.members == ("a", "b", "c", "e")
    without = Fit.solve({key: value for key, value in counts.items() if "d" not in key}, "a")
    np.testing.assert_allclose(fit.beta, without.beta, atol=1e-8)
    assert without.unratable == {}


def test_linear_scaling_fits_as_zero_curvature():
    beta = np.array([-0.7, 0.8, 2.0, 1.4, 2.4, 2.0, 1.4, 2.4])
    fit = Fit.solve(simulated_counts(beta), "a")
    assert fit.usable
    np.testing.assert_allclose(fit.beta, beta, atol=0.01)
    for policy in fit.policies((8,)).values():
        low, high = policy["curvature"]["ci95"]
        assert low < 0 < high


def test_slopes_stay_at_the_lower_bound_when_strength_would_fall():
    # Policy c gets weaker with size at the high end.
    beta = np.array([-0.7, 0.8, 2.0, 1.4, 2.4, 2.0, 1.4, -1.0])
    fit = Fit.solve(simulated_counts(beta), "a")
    assert fit.status == "slope_at_boundary"
    assert not fit.usable
    assert fit.beta[fit.design.high_slopes["c"]] == pytest.approx(MIN_SLOPE)
    assert np.all(fit.beta[len(fit.design.bases) :] >= MIN_SLOPE)


def test_runner_cutoff_streams_completions_during_drain():
    import torch

    from bnb.eval import runner
    from bnb.scripted import ScriptedConfig
    from bnb.scripted.parameters import vector

    table = torch.tensor([vector(ScriptedConfig())])
    game = GameConfig(clock_ticks=4)

    def queue(n, m, count):
        zero = torch.zeros(count, dtype=torch.long)
        return runner.Queue(zero, zero, torch.arange(count) % 2, zero + n, zero + m)

    streamed, progress = [], []
    outcome = runner.play(
        game,
        queue(1, 1, 4),
        table,
        envs=4,
        segment=2,
        deal_share=1,
        ship_capacity=8,
        tick_cutoff=8,
        refill=lambda _records: queue(2, 5, 4),
        on_records=lambda records: streamed.extend(records.index.tolist()),
        progress=lambda first, busy, _: progress.append((first, busy)),
    )
    cutoff_started, cutoff_busy = progress[3]
    assert cutoff_started > 4 and cutoff_busy > 0
    assert progress[-1] == (cutoff_started, 0)
    assert sorted(streamed) == list(range(cutoff_started))
    assert (outcome.result[:cutoff_started] >= 0).all()
    assert (outcome.result[cutoff_started:] < 0).all()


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


def test_the_report_holds_the_fit_and_a_pairs_matchup(tmp_path):
    """The `sd-elo` command on a pool: the fit's Elo and, with a pair, its crossover and
    surface, all valid JSON."""
    counts, _ = synthetic_counts()
    names = {member for pairing in counts for member in pairing[:2]}
    store = Store(tmp_path / "store-sd-elo.sqlite")
    with store.connection:
        for name in names:
            store.connection.execute(
                "INSERT INTO agents VALUES (?, 'network', ?)",
                (name, json.dumps(dict(inference_version=INFERENCE_VERSION, checkpoint=name,
                                       weights="ema"))),
            )  # fmt: skip
        for (a, b, n, m), (wins, losses, draws) in counts.items():
            results = [0] * (wins // 40) + [1] * (losses // 40) + [2] * (draws // 40)
            sides = [index % 2 for index in range(len(results))]
            where = store.add_conditions(GameConfig(), (n, m))
            store.add_games(a, b, where, sides, results, [1] * len(results))
    store.connection.close()
    output = tmp_path / "fit.json"
    command = [str(tmp_path), "--anchor", "a", "--output", str(output)]
    sd_report.main([*command, "--pair", "a", "b", "--crossover-size", "8", "--surface", "4"])
    result = json.loads(output.read_text())
    assert result["status"] == "identified" and set(result["policies"]) == set(names)
    assert result["policies"]["a"]["base_elo"] == 1000.0
    assert {result["crossover"]["stronger"], result["crossover"]["weaker"]} == {"a", "b"}
    assert np.shape(result["surface"]["expected_score"]) == (4, 4)
    with pytest.raises(SystemExit):
        sd_report.main([*command, "--surface"])
