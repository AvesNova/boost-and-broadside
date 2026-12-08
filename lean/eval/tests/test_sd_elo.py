import dataclasses
from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import expit

from lean.eval.rating import ELO_PER_NAT
from lean.eval.sd_elo import (
    MIN_SLOPE,
    REFERENCE_SIZE,
    Design,
    Fit,
    Pool,
    size_basis,
    size_features,
    slope_basis,
)
from lean.eval.store import Store
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION
from lean.game import GameConfig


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

    from lean.eval import runner
    from lean.scripted import ScriptedConfig
    from lean.scripted.parameters import vector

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


def test_archive_flush_is_atomic_repeatable_and_resumable(tmp_path):
    import sqlite3

    import torch

    from lean.eval import runner, style
    from lean.eval.sd_batch import Archive, Game

    archive = Archive(Store(tmp_path / "store-sd-elo.sqlite"))
    condition = archive.store.add_conditions(GameConfig(), (2, 3))
    batch, seed = archive.start("collect", 8, ["a", "b"], 2, 32, 1234)
    games = [Game(("a", "b", 2, 3), 0, "crossover_coverage"), Game(("a", "b", 2, 3), 1)]
    records = runner.Records(
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
        torch.tensor([12, 17]),
        torch.zeros(2, 2, len(style.SUMS)),
        torch.tensor([0.5, -0.5]),
    )
    args = (batch, games, records, {(2, 3): condition}, {games[0].cell: 0.4}, 1 / 60)
    archive.db.execute(
        """CREATE TRIGGER injected_error BEFORE INSERT ON games WHEN new.side = 1
           BEGIN SELECT RAISE(ABORT, 'simulated interrupted flush'); END"""
    )
    with pytest.raises(sqlite3.IntegrityError):
        archive.save(*args)
    assert archive.store.total_games() == 0
    assert archive.db.execute("SELECT count(*) FROM sd_games").fetchone() == (0,)
    archive.db.execute("DROP TRIGGER injected_error")
    assert archive.save(*args) == 2
    assert archive.save(*args) == 0
    assert archive.store.total_games() == 2
    assert archive.db.execute("SELECT purpose FROM sd_games ORDER BY game_index").fetchall() == [
        ("crossover_coverage",),
        (None,),
    ]
    archive.db.close()

    resumed = Archive(Store(tmp_path / "store-sd-elo.sqlite"))
    assert resumed.interrupt_incomplete() == 1
    assert resumed.interrupt_incomplete() == 0
    next_batch, next_seed = resumed.start("collect", 8, ["a", "b"], 2, 32, 1234)
    assert next_batch > batch and next_seed != seed
    assert resumed.store.total_games() == 2
    assert not resumed.history()
    resumed.db.close()


def test_sampler_floor_rotation_full_band_and_pending_covariance():
    from lean.eval.sd_batch import DEFAULT_BUCKETS
    from lean.eval.sd_sample import SEEDING_RATIO, Sampler, fisher_gain, update

    counts, _ = synthetic_counts()
    fit = Fit.solve(counts, "a")
    history = []
    sampler = Sampler(fit, "abcd", counts, history)
    buckets = list(DEFAULT_BUCKETS)
    for expected in buckets:
        bucket, roster, reason, _ = sampler.choose(buckets, 3, {})
        assert (bucket, reason) == (expected, "floor")
        assert len(roster) == 3 and "d" in roster
        history.append(dict(bucket=bucket, roster=roster))
    bucket, roster, reason, _ = sampler.choose(buckets, 3, {128: 1e-9})
    assert (bucket, reason) == (128, "information_per_second")
    history.append(dict(bucket=bucket, roster=roster))
    _, new_roster, reason, _ = sampler.choose(buckets, 3, {})
    assert reason == "floor"
    assert set(new_roster) - set(history[0]["roster"])

    draw = sampler.games(32, ["a", "b", "d"], 1234)
    games = draw.draw(160)
    assert games == sampler.games(32, ["a", "b", "d"], 1234).draw(160)
    broader = Sampler(fit, "abcd", counts, history, coverage_share=0.5)
    assert games != broader.games(32, ["a", "b", "d"], 1234).draw(160)
    assert all(16 < n + m <= 32 for _, _, n, m in (game.cell for game in games))
    assert len({game.cell for game in games}) > 60
    assert any("d" in game.cell[:2] for game in games)
    assert any(game.cell[0] == game.cell[1] for game in games)
    # d has no fitted parameters, so its games stay near even; fitted pairs use every ratio.
    ratios = {True: [], False: []}
    for a, b, n, m in (game.cell for game in games):
        ratios["d" in (a, b)].append(max(n, m) / min(n, m))
    assert max(ratios[True]) <= SEEDING_RATIO < 2 < max(ratios[False])
    assert np.trace(sampler.target @ draw.covariance) < np.trace(sampler.target @ fit.covariance)

    pair = fit.design.pair("a", "b")
    feature = size_features(4, 8)[None]
    weight = np.array([0.2])
    gain = fisher_gain(pair, feature, weight, fit.covariance, sampler.target)
    after = update(fit.covariance, feature @ pair, weight)
    assert gain[0] == pytest.approx(np.trace(sampler.target @ (fit.covariance - after)))


def test_frozen_validation_pairs_scores_and_detects_bad_unequal_calibration():
    from lean.eval.sd_validate import predictive_range, queues, summarize

    cells = [
        dict(
            a="a",
            b="b",
            n=1,
            m=1,
            kind="equal",
            games=32,
            bucket=2,
            expected_score=0.5,
            per_size_score=0.5,
            predictive95=predictive_range(0, 0.05, 32),
        ),
        dict(
            a="a",
            b="a",
            n=1,
            m=2,
            kind="unequal_self_play",
            games=32,
            bucket=4,
            expected_score=0.1,
            per_size_score=None,
            predictive95=predictive_range(-2.2, 0.1, 32),
        ),
        dict(
            a="a",
            b="b",
            n=4,
            m=3,
            kind="unequal_ratio",
            games=32,
            bucket=8,
            expected_score=0.9,
            per_size_score=None,
            predictive95=predictive_range(2.2, 0.1, 32),
        ),
    ]
    for bucket, games in queues(cells, 123):
        assert all(bucket // 2 < n + m <= bucket for *_, n, m in (g.cell for g in games))
        assert sum(g.side for g in games) == 16
    scored = summarize(
        cells,
        {
            ("a", "b", 1, 1): [0, 1] * 16,
            ("a", "a", 1, 2): [0, 1] * 16,
            ("a", "b", 4, 3): [0, 1] * 16,
        },
    )
    assert scored["equal_loss_delta"] == 0
    assert scored["unequal_covered"] == 0
    assert scored["larger_side_score_residual"] == pytest.approx(-0.4)
    assert scored["status"] == "provisional"


def test_a_checkpoint_argument_names_its_weights(tmp_path):
    """Catches `--checkpoint PATH` no longer meaning the EMA weights, or PATH:live not adding
    the live weights as their own agent."""
    from types import SimpleNamespace

    from lean.eval.sd_batch import checkpoints
    from lean.eval.sd_cli import checkpoint_argument, make_parser
    from lean.eval.store import NetworkAgent

    path = tmp_path / "run:1.pt"
    path.write_bytes(b"weights")
    assert checkpoint_argument(str(path)) == (path, "ema")
    assert checkpoint_argument(f"{path}:live") == (path, "live")
    assert checkpoint_argument(f"{path}:uniform") == (path, "uniform")
    arguments = make_parser().parse_args(
        ["collect", str(tmp_path), "--checkpoint", str(path), "--checkpoint", f"{path}:live"]
    )
    agents = checkpoints(SimpleNamespace(agents={}), arguments.checkpoint)
    expected = {NetworkAgent(str(path), weights) for weights in ("ema", "live")}
    assert set(agents.values()) == expected and len(agents) == 2
    arguments = make_parser().parse_args(
        [
            "collect",
            str(tmp_path),
            "--checkpoint",
            str(path),
            "--checkpoint",
            f"{path}:live",
            "--exclude",
            str(path),
        ]
    )
    agents = checkpoints(SimpleNamespace(agents={}), arguments.checkpoint, arguments.exclude)
    assert set(agents.values()) == {NetworkAgent(str(path), "live")}
