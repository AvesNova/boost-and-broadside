"""The memory probe's layout (lean.learn.autosize): the same update on fewer environments at
once, the micro-batch that fits."""

import dataclasses
import sys

import pytest
import torch

from lean import game, model, train
from lean.learn import autosize

DEVICE = torch.device("cpu")
SMOKE = train.smoke_config()
GAME = game.GameConfig(training_spawn=True)
MODEL = model.ModelConfig.for_arena(GAME.arena_radius, value_level_names=SMOKE.level_names)
ENVS = 16 * autosize.MINIMUM_ENVIRONMENTS
# The fake probes' costs, bytes: per environment in a collect, held per environment after it,
# per view of a micro-batch in an update, and the store's per environment tick.
PER_ENVIRONMENT, HELD, PER_VIEW, STORE = 1000, 100, 50_000, 2


@pytest.fixture
def fake_probes(monkeypatch):
    """Probes that cost exact lines in the sizes, and the sizes they were asked for."""
    asked = {"collect": [], "learn": []}

    def collect(config, game_config, model_config, envs, ticks, memory):
        asked["collect"].append(envs)
        return autosize.CollectProbe(envs, PER_ENVIRONMENT * envs, HELD * envs, STORE, 0, 0.0)

    def learn(config, game_config, model_config, sizes, budget, memory):
        rows = []
        for size in sizes:
            asked["learn"].append(size)
            rows.append(autosize.LearnProbe(size, PER_VIEW * size, 0.0))
            if rows[-1].extra <= budget:
                break
        return rows

    monkeypatch.setattr(autosize, "probe_collect", collect)
    monkeypatch.setattr(autosize, "probe_learn", learn)
    return asked


def layout(budget: int, **changes):
    config = dataclasses.replace(SMOKE, micro_batch_views=4, **changes)
    return config, autosize.choose(config, GAME, MODEL, ENVS, DEVICE, budget=budget)


def store_bytes(config) -> int:
    return STORE * ENVS * config.segments_per_update * config.segment_ticks


def test_a_layout_that_fits_is_kept(fake_probes):
    config, chosen = layout(10**9)
    assert chosen.environments == ENVS
    assert chosen.segments_per_update == config.segments_per_update
    assert chosen.micro_batch_views == config.micro_batch_views
    assert chosen.apply(config) == config


@pytest.mark.parametrize("halvings", [1, 2, 3])
def test_less_memory_runs_fewer_environments_for_the_same_update(
    fake_probes, halvings, monkeypatch
):
    """A budget with room for ENVS / 2^k environments' collect: that many, 2^k times the
    segments (the update's environment ticks and its views unchanged), every other setting
    as given; no size the line puts beyond the budget is tried."""
    monkeypatch.setattr(sys.modules[__name__], "PER_VIEW", HELD)  # the collect binds
    config = dataclasses.replace(SMOKE, micro_batch_views=4)
    envs = ENVS >> halvings
    budget = store_bytes(config) + PER_ENVIRONMENT * envs + PER_ENVIRONMENT // 2
    config, chosen = layout(budget)
    assert chosen.environments == envs
    assert chosen.environments * chosen.segments_per_update == ENVS * config.segments_per_update
    assert max(fake_probes["collect"]) <= max(envs, *autosize.BASE_ENVIRONMENTS)
    applied = chosen.apply(config)
    assert applied == dataclasses.replace(
        config,
        segments_per_update=applied.segments_per_update,
        micro_batch_views=applied.micro_batch_views,
    )
    assert chosen.predicted_peak <= budget


def test_the_micro_batch_is_the_largest_that_fits_beside_the_environments(fake_probes):
    """Room for the collect at ENVS and, beside what it leaves held, for 2 views' update but
    not 4: micro-batches of 2, tried largest first."""
    config = dataclasses.replace(SMOKE, micro_batch_views=4)
    budget = store_bytes(config) + HELD * ENVS + 2 * PER_VIEW + PER_VIEW // 2
    assert budget >= store_bytes(config) + PER_ENVIRONMENT * ENVS
    _, chosen = layout(budget)
    assert chosen.environments == ENVS
    assert chosen.micro_batch_views == 2
    assert fake_probes["learn"] == [4, 2]


def test_no_layout_within_the_budget_is_an_error(fake_probes):
    config = dataclasses.replace(SMOKE, micro_batch_views=4)
    with pytest.raises(MemoryError, match="no layout"):
        layout(store_bytes(config) + PER_ENVIRONMENT)


@pytest.mark.slow
def test_the_real_probes_measure_a_smoke_layout():
    """The real collect and update probes at smoke size: a layout that keeps the update, with
    a measured store and peaks."""
    chosen = autosize.choose(SMOKE, GAME, MODEL, autosize.MINIMUM_ENVIRONMENTS, DEVICE)
    assert chosen.environments == autosize.MINIMUM_ENVIRONMENTS
    assert chosen.segments_per_update == SMOKE.segments_per_update
    assert chosen.micro_batch_views in autosize.halvings(SMOKE.micro_batch_views, 1)
    assert chosen.store_device > 0 and chosen.predicted_peak <= chosen.budget
    assert any("chosen" in line for line in chosen.lines())


@pytest.mark.slow
def test_train_takes_the_probes_layout(monkeypatch, capsys):
    """`--auto-size --team-size` end to end: the probe's lines, then updates at that team
    size with the peak memory on each line."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["lean.train", "--smoke", "--device", "cpu", "--stage", "bc", "--auto-size"]
        + ["--team-size", "3", "--bc-updates", "1"],
    )
    train.main()
    printed = capsys.readouterr().out
    assert "auto-size: 3v3" in printed and "auto-size: chosen 4 environments" in printed
    assert "bc update 0 steps" in printed and "peak_resident_gib" in printed
