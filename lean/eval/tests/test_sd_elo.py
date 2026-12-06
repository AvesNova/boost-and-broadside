import dataclasses
from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import expit

from lean.eval.sd_elo import Design, Fit, Pool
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
    assert pool.counts == {("a", "b", 10, 4): (2, 2, 2), ("a", "a", 4, 10): (0, 2, 0)}
    assert set(pool.agents) == {"a", "b"}
    assert pool.stores["store-old.sqlite"] == dict(total=10, eligible=4, equal_self_play=1)


def synthetic_counts():
    design = Design("abc", "a")
    beta = np.array([-0.7, 0.8, 2.0, 1.4, 2.4])
    counts = {}
    for a, b in combinations("abc", 2):
        for n, m in product((2, 4, 8, 16), repeat=2):
            wins = round(2000 * expit(design.row(a, b, n, m) @ beta))
            counts[a, b, n, m] = (wins, 2000 - wins, 0)
    return counts, beta


def test_fit_recovers_scaling_and_joint_crossover():
    counts, beta = synthetic_counts()
    fit = Fit.solve(counts, "a")
    assert fit.usable
    np.testing.assert_allclose(fit.beta, beta, atol=0.003)
    x = fit.design.row
    np.testing.assert_allclose(x("a", "b", 4, 10) + x("b", "c", 10, 18), x("a", "c", 4, 18))
    assert (
        fit.prediction("a", "b", 16, 16)["elo_difference"]
        > fit.prediction("a", "b", 4, 4)["elo_difference"]
    )
    cross = fit.crossover("b", "a", 16)
    truth = 16 * 2 ** (-1.3 / 2)
    assert cross["ships_ci95"][0] < truth < cross["ships_ci95"][1]
    assert cross["ratio"] == pytest.approx(16 / cross["equivalent_ships"])
    assert fit.prediction("a", "b", cross["equivalent_ships"], 16)[
        "expected_score"
    ] == pytest.approx(0.5)
    assert fit.prediction("b", "a", 4, 16)["observed_score"] == pytest.approx(
        1 - fit.prediction("a", "b", 16, 4)["observed_score"]
    )
    assert fit.prediction("b", "a", 40, 4)["support"] == [
        "size_a_outside_observed_range",
        "ratio_outside_pair_range",
    ]

    equal = {k: v for k, v in counts.items() if k[2] == k[3]}
    fit = Fit.solve(equal, "a")
    assert fit.status == "rank_deficient"
    assert fit.rank == fit.design.width - 1
    assert fit.covariance is None
    equal["a", "a", 4, 8] = (200, 800, 0)
    assert Fit.solve(equal, "a").usable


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
    from lean.eval.sd_sample import Sampler, fisher_gain, update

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
    assert np.trace(sampler.target @ draw.covariance) < np.trace(sampler.target @ fit.covariance)

    pair = fit.design.pair("a", "b")
    feature = np.array([[1.0, -1.0, 0.0]])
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
