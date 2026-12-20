"""The next-state head at several horizons (ModelConfig.next_state_horizons): the rollout's
targets and rows against the recorded game, the store's counts, and the loss split evenly
over the horizons."""

import dataclasses
import math

import pytest
import torch

from lean import game, model
from lean.learn import RolloutStore, collect, make_optimiser, update
from lean.learn.config import LearnConfig
from lean.learn.returns import value_support
from lean.learn.rollout import next_state_targets
from lean.learn.tests.setting import small
from lean.learn.training import (
    LOSS_NAMES,
    loss_inputs,
    minibatch_loss,
    next_state_loss_weights,
    target_pass,
)
from lean.model.policy import (
    MOTION_AFTER,
    MOTION_BEFORE,
    motion_after,
    motion_before,
    next_state_change,
)

HORIZONS = (1, 2, 5)
TICKS = 12
# An episode ends inside the rollout (the clock), so some horizons cross an episode's end.
CLOCK = 7


class MotionRecorder:
    """Wraps lean.game.core.step and keeps each call's motion before and after the step and
    the ships alive after it."""

    def __init__(self, monkeypatch):
        self.before, self.after, self.alive_after = [], [], []
        self.step = game.core.step
        monkeypatch.setattr(game.core, "step", self)

    def __call__(self, game_config, state, action, noise):
        next_state, step_out = self.step(game_config, state, action, noise)
        self.before.append(motion_before(state))
        self.after.append(motion_after(next_state))
        self.alive_after.append(next_state.alive.clone())
        return next_state, step_out


def collected(monkeypatch=None, fog: bool = True, horizons=HORIZONS, ticks=TICKS, **overrides):
    config, game_config, policy, opponent, state, carry, generator = small(
        game_config=game.GameConfig(training_spawn=True, clock_ticks=CLOCK, fog=fog),
        model_config=model.ModelConfig(next_state_horizons=horizons),
        **overrides,
    )
    recorder = None if monkeypatch is None else MotionRecorder(monkeypatch)
    rollout = collect(config, game_config, policy, opponent, state, carry, ticks, generator)
    return config, game_config, policy, rollout, generator, recorder


def test_one_tick_is_the_default_and_records_no_longer_horizon():
    config, game_config, policy, opponent, state, carry, generator = small()
    assert policy.config.next_state_horizons == (1,) and not policy.config.longer_horizons
    rollout = collect(config, game_config, policy, opponent, state, carry, 4, generator)
    assert rollout.horizon_valid is None
    assert rollout.next_state.shape[-1] == policy.config.next_state_step_record_size
    store = RolloutStore.of(rollout)
    assert "horizon_valid" not in store.resident and store.counts().shape[1] == 4
    target, rows = next_state_targets(policy.config, rollout.next_state, rollout.next_valid, None)
    assert torch.equal(target, rollout.next_state[..., : policy.config.next_state_size])
    assert torch.equal(rows[..., 0], rollout.next_valid) and rows.shape[-1] == 1


@pytest.mark.parametrize("fog", [False, True])
def test_the_targets_are_the_change_to_the_state_a_horizon_later(monkeypatch, fog):
    """Each horizon's target of tick t is next_state_change from the game's state at t to
    its state after tick t + h - 1, on the rows the seat observed at t whose ship is alive
    (and visible to the seat) then, with no episode end on ticks t to t + h - 1; a horizon
    passing the rollout's end has no row. Under fog the later sighting is the next tick's
    `observed` record, which exists for every tick but the last."""
    _, game_config, policy, rollout, _, recorder = collected(monkeypatch, fog)
    config = policy.config
    size = config.next_state_size
    assert rollout.next_state.shape[-1] == config.next_state_record_size
    assert rollout.horizon_valid.shape == rollout.next_valid.shape + (len(HORIZONS) - 1,)
    target, rows = next_state_targets(
        config, rollout.next_state, rollout.next_valid, rollout.horizon_valid
    )
    assert target.shape == rollout.next_valid.shape + (len(HORIZONS) * size,)
    assert rows.shape == rollout.next_valid.shape + (len(HORIZONS),)
    assert rollout.done.any() and not rollout.done[-1].all()
    seats = rollout.seat_environment
    for index, horizon in enumerate(HORIZONS):
        checked = 0
        for tick in range(TICKS):
            last = tick + horizon - 1
            if last >= TICKS:
                assert not rows[tick, ..., index].any()
                continue
            quiet = ~rollout.done[tick : last + 1].any(0)
            expected = rollout.observed[tick] & quiet[:, None]
            expected &= recorder.alive_after[last].index_select(0, seats)
            if fog and last + 1 < TICKS:
                expected &= rollout.observed[last + 1]
            if fog and last + 1 == TICKS:  # the last sighting is not in the records
                assert not (rows[tick, ..., index] & ~expected).any()
                expected = rows[tick, ..., index]
            else:
                assert torch.equal(rows[tick, ..., index], expected)
            change = next_state_change(
                config,
                recorder.before[tick].index_select(0, seats),
                recorder.after[last].index_select(0, seats),
                horizon * game_config.tick_length,
            )
            mine = target[tick, ..., index * size : (index + 1) * size]
            assert torch.allclose(mine[expected], change[expected], rtol=1e-5, atol=1e-6)
            checked += int(expected.sum())
        assert checked > 20, horizon
    # A longer horizon's change is larger: the targets are not the one-tick ones again.
    both = rows[..., 0] & rows[..., -1]
    assert target[..., size - 2][both].abs().mean() < target[..., -2][both].abs().mean()


def test_the_store_counts_each_horizons_rows_per_view():
    _, _, policy, rollout, _, _ = collected()
    store = RolloutStore.of(rollout)
    counts = store.counts()
    longer = len(policy.config.longer_horizons)
    assert counts.shape == (store.views + 1, 4 + longer)
    assert torch.equal(counts[:-1, 1], rollout.next_valid.sum((0, 2)).float())
    assert torch.equal(counts[:-1, 4:], rollout.horizon_valid.sum((0, 2)).float())
    assert (counts[-1] == 0).all()  # the spare view
    assert store.resident["horizon_valid"].device == store.device
    assert store.data["next_state"].shape[-1] == policy.config.next_state_record_size
    # Fewer rows the longer the horizon.
    assert counts[:, 1].sum() > counts[:, 4].sum() > counts[:, 5].sum() > 0


def test_the_one_tick_horizon_keeps_the_full_coefficient():
    """minibatch_loss's weighted next-state parts: the one-tick horizon's sum to
    next_state_coefficient x its mean nats per column, each longer horizon's to
    next_state_horizon_coefficient / (longer horizons) x its own; the measure is the
    one-tick horizon's nats."""
    config, _, policy, rollout, _, _ = collected()
    store = RolloutStore.of(rollout)
    index, _ = store.batch_index(torch.arange(store.views), store.views)
    target_pass(config, policy, store, index, None)
    (batch,) = list(store.batches(store.observation_names + LOSS_NAMES, index))
    support = value_support(config, policy.config.value_bins, store.device)
    weights = torch.tensor([1.0, config.entropy_coefficient, 0.5])
    _, measures, terms = minibatch_loss(
        config,
        policy,
        *loss_inputs(store, batch, None),
        weights,
        store.counts().sum(0),
        support,
        parts=True,
    )
    names = [column.name for column in policy.config.next_state_head_columns]
    size = policy.config.next_state_size
    per_column = measures["heads/next_state"]
    assert per_column.shape == (len(names),) and (per_column > 0).all()
    for index in range(len(HORIZONS)):
        mine = names[index * size : (index + 1) * size]
        weighted = sum(terms[f"next_state_{name}"] for name in mine)
        nats = per_column[index * size : (index + 1) * size].mean()
        weight = (
            config.next_state_coefficient
            if HORIZONS[index] == 1
            else config.next_state_horizon_coefficient / (len(HORIZONS) - 1)
        )
        assert weighted.item() == pytest.approx(weight * nats.item(), rel=1e-5)
    one_tick = per_column[:size].mean().item()
    assert measures["next_state"].item() == pytest.approx(one_tick, rel=1e-5)


@pytest.mark.slow
def test_an_update_trains_and_measures_every_horizon():
    """The update with the gradient decomposition and the diagnostics pass on: every head
    column's nats and error are reported, the loss moves the next-state head, and repeated
    updates lower each horizon's loss."""
    config, _, policy, rollout, generator, _ = collected(learning_rate=1e-3)
    optimiser = make_optimiser(config, policy)
    names = [column.name for column in policy.config.next_state_head_columns]
    assert names[:5] == [column.name for column in policy.config.motion_columns]
    assert names[5] == f"{names[0]}_{HORIZONS[1]}" and names[-5] == f"{names[0]}_{HORIZONS[2]}"
    history = [
        update(
            config,
            policy,
            optimiser,
            rollout,
            generator=generator,
            gradients=step == 0,
            diagnose_heads=step == 0,
        )
        for step in range(5)
    ]
    first = history[0]
    # The decomposition's measures of a term with no gradient (the teacher at weight 0) are
    # not numbers, with any horizons.
    for metrics in history:
        measured = [value for name, value in metrics.items() if not name.startswith("gradient/")]
        assert torch.isfinite(torch.tensor(measured)).all()
    for name in names:
        assert first[f"heads/next_state/{name}"] > 0
        assert f"gradient/share/model/next_state_{name}" in first
    assert first["heads/next_state/error/along_m"] >= 0
    assert first[f"heads/next_state/error/along_{HORIZONS[-1]}_m"] > 0
    assert first[f"heads/next_state/baseline/speed_{HORIZONS[1]}_mps"] > 0
    size = policy.config.next_state_size
    for index in range(len(HORIZONS)):
        mine = [f"heads/next_state/{name}" for name in names[index * size : (index + 1) * size]]
        assert sum(history[-1][name] for name in mine) < sum(first[name] for name in mine)


def test_a_horizon_longer_than_the_segment_has_no_rows_and_adds_nothing():
    """A horizon past the segment's length never has a target: its loss is 0, the update
    stays finite, and the one-tick horizon's measure is unchanged."""
    config, _, policy, rollout, generator, _ = collected(horizons=(1, 64), ticks=6)
    assert not rollout.horizon_valid.any()
    metrics = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    names = [column.name for column in policy.config.next_state_head_columns]
    size = policy.config.next_state_size
    assert all(metrics[f"heads/next_state/{name}"] == 0 for name in names[size:])
    one_tick = sum(metrics[f"heads/next_state/{name}"] for name in names[:size]) / size
    assert metrics["next_state"] == pytest.approx(one_tick, rel=1e-5)
    assert torch.isfinite(torch.tensor(list(metrics.values()))).all()


def test_horizons_without_the_one_tick_horizon():
    config, _, policy, rollout, generator, _ = collected(horizons=(2, 3))
    assert policy.config.longer_horizons == (2, 3)
    target, rows = next_state_targets(
        policy.config, rollout.next_state, rollout.next_valid, rollout.horizon_valid
    )
    assert rows.shape[-1] == 2 and rows[..., 0].sum() > rows[..., 1].sum() > 0
    metrics = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    assert metrics["next_state"] > 0


def test_a_streamed_store_gives_the_same_update_as_the_rollout():
    """Collected into a RolloutStore (lean.train's way) or as a Rollout: the same loss."""
    results = []
    for streamed in (False, True):
        config, game_config, policy, opponent, state, carry, generator = small(
            game_config=game.GameConfig(training_spawn=True, clock_ticks=CLOCK),
            model_config=model.ModelConfig(next_state_horizons=HORIZONS),
        )
        store = RolloutStore(1) if streamed else None
        rollout = collect(
            config, game_config, policy, opponent, state, carry, TICKS, generator, store=store
        )
        data = store if streamed else rollout
        optimiser = make_optimiser(config, policy)
        results.append(update(config, policy, optimiser, data, generator=generator))
    for name in ("next_state", "loss", f"heads/next_state/along_{HORIZONS[-1]}"):
        assert results[0][name] == pytest.approx(results[1][name], rel=1e-4), name


def test_the_config_fields_stay_plain_data():
    config = model.ModelConfig(next_state_horizons=HORIZONS)
    assert dataclasses.asdict(config)["next_state_horizons"] == HORIZONS


def test_one_horizon_is_the_single_horizon_term():
    """With horizons (1,) the next-state loss is next_state_coefficient x the one-tick nats,
    whatever next_state_horizon_coefficient is."""
    config = LearnConfig()
    assert next_state_loss_weights(config, (1,)) == [config.next_state_coefficient]
    other = dataclasses.replace(config, next_state_horizon_coefficient=7.0)
    assert next_state_loss_weights(other, (1,)) == [config.next_state_coefficient]
    assert next_state_loss_weights(other, (1, 4, 16)) == [config.next_state_coefficient, 3.5, 3.5]


def test_the_heading_change_wraps_at_long_horizons():
    """A ship turning at a constant rate the turn against constant turn is 0 even when the
    turn passes pi; a turn of pi + 0.1 against none reads as -(pi - 0.1)."""
    config = model.ModelConfig()
    names = [column.name for column in config.motion_columns]
    heading = names.index("heading")
    seconds, rate = 2.0, 2.0  # 4 rad turned: past pi

    def motion(names, **values):
        return torch.tensor([[values.get(name, 0.0) for name in names]])

    still = {"speed": 100.0, "energy": 1.0}
    before = motion(MOTION_BEFORE, heading_cos=1.0, velocity_x=100.0, nose_rate=rate, **still)
    after = motion(
        MOTION_AFTER,
        x=200.0,
        heading_cos=math.cos(rate * seconds),
        heading_sin=math.sin(rate * seconds),
        **still,
    )
    change = next_state_change(config, before, after, seconds)
    assert abs(float(change[0, heading])) < 1e-5
    before[0, MOTION_BEFORE.index("nose_rate")] = 0.0
    turned = math.pi + 0.1
    after[0, MOTION_AFTER.index("heading_cos")] = math.cos(turned)
    after[0, MOTION_AFTER.index("heading_sin")] = math.sin(turned)
    change = next_state_change(config, before, after, seconds)
    assert float(change[0, heading]) == pytest.approx(turned - 2 * math.pi, abs=1e-5)
