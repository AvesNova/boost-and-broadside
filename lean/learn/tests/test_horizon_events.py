"""The optional heads' targets and losses (ModelConfig.optional_heads): the horizons' events
(a ship's fate, the hits in a window and their damage), the shield's change at the longer
horizons and the enemy-action label, on a hand-built run and against the recorded game; the
store's counts; the loss with every option on, and with every option off."""

import dataclasses
import math

import pytest
import torch

from lean import contract, game, model
from lean.learn import RolloutStore, collect, make_optimiser, update
from lean.learn.config import LearnConfig
from lean.learn.diagnostics import (
    horizon_class_labels,
    horizon_class_measures,
    horizon_column_errors,
    horizon_means,
)
from lean.learn.packing import SLOT_RECORDS
from lean.learn.returns import value_support
from lean.learn.rollout import HorizonTargets, horizon_extra_targets, next_state_targets
from lean.learn.tests.setting import small
from lean.learn.tests.test_packing import mix_config
from lean.learn.training import (
    HORIZON_COLUMNS,
    LOSS_NAMES,
    OPTIONAL_MEASURES,
    loss_inputs,
    loss_keywords,
    minibatch_loss,
    next_state_loss_weights,
    target_pass,
)
from lean.model.policy import (
    FATE_CLASSES,
    FATE_KINDS,
    INCOMING_CLASSES,
    INCOMING_COLUMNS,
    MOTION_AFTER,
    MOTION_BEFORE,
    enemy_action_targets,
    incoming_targets,
    seen_targets,
)

HORIZONS = (1, 2, 5)
TICKS = 12
# An episode ends inside the rollout (the clock), so some windows cross an episode's end.
CLOCK = 7
OPTIONS = (
    "angle_column",
    "enemy_action_head",
    "horizon_fate",
    "horizon_incoming",
    "horizon_shield",
)
IN_SIGHT, OUT_OF_SIGHT, DEAD = (FATE_CLASSES.index(name) for name in FATE_CLASSES)
NONE, BULLET, COLLISION = (INCOMING_CLASSES.index(name) for name in ("none", "bullet", "collision"))


def options_on(horizons=HORIZONS, **changes):
    return model.ModelConfig(
        next_state_horizons=horizons, **{**dict.fromkeys(OPTIONS, True), **changes}
    )


# ---- a hand-built run


def hand_built():
    """Six ticks of two seats watching the same three ships (rows 0 and 1 the seat's own, row
    2 an enemy), seat 0's episode ending on tick 4 and seat 1's never, at horizons 2 and 3:

    row 0 takes a bullet of 10 on tick 1 and one of 15 on tick 2, which kills it; an enemy
    sees it after ticks 0 and 1.
    row 1 lives, loses a shield point a tick, is in an enemy's sight after tick 0 only and
    takes a collision of 5 on tick 3.
    row 2 lives and leaves the seat's view on tick 2.

    Returns (config, targets, event rows' record, next-state rows): horizon_extra_targets'
    dict and next_state_targets' rows, each indexed [tick, seat, row, horizon]."""
    config = options_on(horizons=(1, 2, 3), angle_column=False, enemy_action_head=False)
    ticks, seats, rows = 6, 2, 3
    size = config.next_state_size
    bullet_column, collision_column = (size + index for index in range(len(INCOMING_COLUMNS)))
    seen_column = size + len(INCOMING_COLUMNS)
    bullets = {(1, 0): 10.0, (2, 0): 15.0}
    collisions = {(3, 1): 5.0}
    sighted = {(0, 0), (1, 0), (0, 1)}
    alive_after = lambda tick: torch.tensor([tick < 2, True, True])  # noqa: E731
    visible_after = lambda tick: torch.tensor([True, True, tick < 2])  # noqa: E731
    horizon_targets = HorizonTargets(config, 0.1, seats, "cpu")
    records = []
    observed = torch.ones(rows, dtype=torch.bool)
    for tick in range(ticks):
        step = torch.zeros(rows, config.next_state_step_record_size)
        for column, hits in ((bullet_column, bullets), (collision_column, collisions)):
            for (when, row), damage in hits.items():
                step[row, column] += damage if when == tick else 0.0
        for when, row in sighted:
            step[row, seen_column] += float(when == tick)
        before = torch.zeros(rows, len(MOTION_BEFORE))
        after = torch.zeros(rows, len(MOTION_AFTER))
        before[:, MOTION_BEFORE.index("heading_cos")] = 1.0
        after[:, MOTION_AFTER.index("heading_cos")] = 1.0
        before[1, MOTION_BEFORE.index("shield")] = 50.0 - tick
        after[1, MOTION_AFTER.index("shield")] = 49.0 - tick
        present = alive_after(tick) & visible_after(tick)
        record = {
            "motion": torch.cat([before, after], -1).expand(seats, -1, -1).clone(),
            "present_after": present.expand(seats, -1).clone(),
            "alive_after": alive_after(tick).expand(seats, -1).clone(),
            "own_rows": torch.tensor([True, True, False]).expand(seats, -1).clone(),
            "observed": observed.expand(seats, -1).clone(),
            "done": torch.tensor([tick == 4, False]),
            "next_state": step.expand(seats, -1, -1).clone(),
        }
        horizon_targets.extend(record)
        assert not {"motion", "present_after", "alive_after", "own_rows"} & set(record)
        records.append(record)
        observed = present
    stacked = {name: torch.stack([record[name] for record in records]) for name in records[0]}
    assert stacked["next_state"].shape[-1] == config.next_state_record_size
    targets = horizon_extra_targets(config, stacked["next_state"], stacked["event_valid"])
    _, motion_rows = next_state_targets(
        config, stacked["next_state"], stacked["observed"], stacked["horizon_valid"]
    )
    return config, targets, stacked["event_valid"], motion_rows[..., 1:]


def test_a_ship_that_dies_in_the_window_has_an_event_row_and_no_motion_row():
    """Catches the events masked like the motion columns (a death could then never be a
    target), and a death read as out of sight."""
    _, targets, _, motion_rows = hand_built()
    two, three = 0, 1  # the horizons' positions
    # From tick 0: alive and seen after tick 1, dead after tick 2.
    assert targets["rows"][0, :, 0].all() and targets["own"][0, :, 0].all()
    assert targets["fate"][0, :, 0, two].tolist() == [IN_SIGHT] * 2
    assert targets["fate"][0, :, 0, three].tolist() == [DEAD] * 2
    assert motion_rows[0, :, 0, two].all() and not motion_rows[0, :, 0, three].any()
    # From ticks 1 and 2 (the tick of the death: the ship is still observed on it).
    assert targets["rows"][1:3, :, 0].all()
    assert (targets["fate"][1:3, :, 0] == DEAD).all()
    assert not motion_rows[1:3, :, 0].any()
    # Dead: no rows of either kind after.
    assert not targets["rows"][3:, :, 0].any() and not motion_rows[3:, :, 0].any()


def test_a_ship_going_out_of_view_is_out_of_sight_for_its_kind():
    """Catches the two kinds' sight swapped: an enemy row reads the seat's view of it, an own
    row an enemy's sight of it; neither needs the ship to stay in view."""
    _, targets, _, motion_rows = hand_built()
    two, three = 0, 1
    enemy = targets["fate"][:, 1, 2]  # seat 1: no episode end
    # In view after ticks 0 and 1, out of it from tick 2; observed on ticks 0 to 2.
    assert enemy[0].tolist() == [IN_SIGHT, OUT_OF_SIGHT]
    assert enemy[1].tolist() == [OUT_OF_SIGHT, OUT_OF_SIGHT]
    assert enemy[2].tolist() == [OUT_OF_SIGHT, OUT_OF_SIGHT]
    assert targets["rows"][:3, 1, 2].all() and not targets["own"][:, :, 2].any()
    assert not targets["rows"][3:, 1, 2].any()  # not observed: no row
    assert motion_rows[0, 1, 2, two] and not motion_rows[0, 1, 2, three]
    assert not motion_rows[1:, 1, 2].any()
    # The own ship that lives: seen by an enemy after tick 0 only.
    own = targets["fate"][:, 1, 1]
    assert own[0].tolist() == [OUT_OF_SIGHT, OUT_OF_SIGHT]
    assert targets["own"][:4, 1, 1].all()


def test_the_window_holds_every_hit_and_the_sum_of_the_damage():
    """Catches a window that misses its first or last tick, a bullet outranking a collision,
    and the damage of one tick alone."""
    _, targets, _, _ = hand_built()
    incoming, damage = targets["incoming"][:, 1], targets["damage"][:, 1]  # seat 1
    # Row 0: bullets of 10 on tick 1 and 15 on tick 2.
    assert incoming[0, 0].tolist() == [BULLET, BULLET]
    assert damage[0, 0].tolist() == [10.0, 25.0]
    assert incoming[1, 0].tolist() == [BULLET, BULLET] and damage[1, 0].tolist() == [25.0, 25.0]
    assert incoming[2, 0].tolist() == [BULLET, BULLET] and damage[2, 0].tolist() == [15.0, 15.0]
    # Row 1: a collision of 5 on tick 3.
    assert incoming[:, 1, 0].tolist() == [NONE, NONE, COLLISION, COLLISION, NONE, NONE]
    assert incoming[:, 1, 1].tolist() == [NONE, COLLISION, COLLISION, COLLISION, NONE, NONE]
    assert damage[:, 1, 1].tolist() == [0.0, 5.0, 5.0, 5.0, 0.0, 0.0]
    assert (incoming[:, 2] == NONE).all() and (damage[:, 2] == 0).all()


def test_a_window_may_end_on_an_episodes_last_tick_and_never_passes_it_or_the_segment():
    """Catches a window crossing into the next episode or past the segment, and the last
    step of an episode lost to the events (the motion columns do not train on it)."""
    _, targets, event_valid, motion_rows = hand_built()
    rows = targets["rows"][:, :, 1]  # the own ship that lives; [tick, seat, horizon]
    ended, endless = 0, 1  # seat 0's episode ends on tick 4
    two, three = 0, 1
    # The segment's end: a window of h ticks fits from ticks 0 to 6 - h.
    assert rows[:, endless, two].tolist() == [True] * 5 + [False]
    assert rows[:, endless, three].tolist() == [True] * 4 + [False] * 2
    # The episode's end on tick 4: windows 3-4 and 2-4 end on it; 4-5, 3-5 and 4-6 pass it.
    assert rows[:, ended, two].tolist() == [True] * 4 + [False] * 2
    assert rows[:, ended, three].tolist() == [True] * 3 + [False] * 3
    # The motion rows end a tick sooner there: no change is read across the last step.
    motion = motion_rows[:, :, 1]
    assert motion[:, ended, two].tolist() == [True] * 3 + [False] * 3
    assert motion[:, ended, three].tolist() == [True] * 2 + [False] * 4
    assert torch.equal(motion[:, endless], rows[:, endless])
    # The shield's change is the motion rows': a point a tick, 0 where there is no row.
    shield = targets["shield"][:, :, 1]
    assert torch.equal(shield[..., two], torch.where(motion[..., two], -2.0, 0.0))
    assert torch.equal(shield[..., three], torch.where(motion[..., three], -3.0, 0.0))
    # Without a row every event target is 0, and the record holds as many rows as targets.
    for name in ("fate", "incoming", "damage"):
        assert (targets[name][~targets["rows"]] == 0).all()
    assert int(event_valid[..., :2].sum()) == int(targets["rows"].sum())
    assert int(event_valid[..., 2:].sum()) == int(targets["own"].sum())


# ---- against the recorded game


class StepRecorder:
    """Wraps lean.game.core.step and keeps each call's action and the ships alive after it."""

    def __init__(self, monkeypatch):
        self.action, self.alive_after = [], []
        self.step = game.core.step
        monkeypatch.setattr(game.core, "step", self)

    def __call__(self, game_config, state, action, noise):
        next_state, step_out = self.step(game_config, state, action, noise)
        self.action.append(action.clone())
        self.alive_after.append(next_state.alive.clone())
        return next_state, step_out


def strike(config, rollout, damage: float = 12.0) -> None:
    """Writes a bullet hit of `damage` into every own event row's window, in place: the
    scripted agents do not reach each other in a rollout this short, and the damage head
    trains on struck rows alone."""
    names = config.horizon_extra_columns
    longer = len(config.longer_horizons)
    block = rollout.next_state[..., config.horizon_extra_start :].unflatten(
        -1, (longer, len(names))
    )
    own_rows = rollout.event_valid[..., longer:]
    block[..., names.index("incoming")] = torch.where(own_rows, float(BULLET), 0.0)
    block[..., names.index("damage")] = torch.where(own_rows, damage, 0.0)


def collected(monkeypatch=None, ticks=TICKS, model_config=None, envs=4, struck=False, **overrides):
    config, game_config, policy, opponent, state, carry, generator = small(
        envs,
        game_config=game.GameConfig(training_spawn=True, clock_ticks=CLOCK, fog=True),
        model_config=options_on() if model_config is None else model_config,
        **overrides,
    )
    recorder = None if monkeypatch is None else StepRecorder(monkeypatch)
    rollout = collect(config, game_config, policy, opponent, state, carry, ticks, generator)
    if struck:
        strike(policy.config, rollout)
    return config, policy, rollout, generator, recorder


def test_the_event_targets_are_the_recorded_games(monkeypatch):
    """Each horizon's events of tick t against the game: the fate from the ships alive after
    tick t + h - 1, the one-tick seen label of that tick (own rows) and the next tick's
    sighting (enemy rows); the hits from the one-tick records of ticks t to t + h - 1; on
    the rows observed at t with no episode end on ticks t to t + h - 2."""
    _, policy, rollout, _, recorder = collected(monkeypatch, envs=8)
    config = policy.config
    longer = config.longer_horizons
    assert rollout.event_valid.shape == rollout.next_valid.shape + (2 * len(longer),)
    assert rollout.next_state.shape[-1] == config.next_state_record_size
    targets = horizon_extra_targets(config, rollout.next_state, rollout.event_valid)
    seats = rollout.seat_environment
    own = rollout.observation.own
    step_class, step_damage = incoming_targets(config, rollout.next_state)
    step_seen = seen_targets(config, rollout.next_state) > 0
    assert rollout.done.any() and not rollout.done[-1].all()
    for position, horizon in enumerate(longer):
        checked = {name: 0 for name in ("rows", "own_fate", "enemy_fate", "struck")}
        for tick in range(TICKS):
            last = tick + horizon - 1
            rows = targets["rows"][tick, ..., position]
            if last >= TICKS:
                assert not rows.any()
                continue
            quiet = ~rollout.done[tick:last].any(0)
            expected = rollout.observed[tick] & quiet[:, None]
            assert torch.equal(rows, expected)
            assert torch.equal(targets["own"][tick, ..., position], expected & own[tick])
            alive = recorder.alive_after[last].index_select(0, seats)
            fate = targets["fate"][tick, ..., position]
            assert torch.equal(fate[expected] == DEAD, ~alive[expected])
            mine = expected & own[tick] & alive
            assert torch.equal(fate[mine] == IN_SIGHT, step_seen[last][mine])
            checked["own_fate"] += int(mine.sum())
            if last + 1 < TICKS:  # the later sighting, where the next tick is the same episode
                theirs = expected & ~own[tick] & alive & ~rollout.done[last][:, None]
                assert torch.equal(fate[theirs] == IN_SIGHT, rollout.observed[last + 1][theirs])
                checked["enemy_fate"] += int(theirs.sum())
            window_class = step_class[tick : last + 1]
            label = torch.where(
                (window_class == COLLISION).any(0),
                COLLISION,
                torch.where((window_class == BULLET).any(0), BULLET, NONE),
            )
            assert torch.equal(targets["incoming"][tick, ..., position][expected], label[expected])
            damage = step_damage[tick : last + 1].sum(0)
            mine = targets["damage"][tick, ..., position]
            assert torch.allclose(mine[expected], damage[expected], rtol=1e-3, atol=1e-2)
            checked["rows"] += int(expected.sum())
            checked["struck"] += int((expected & (label > 0)).sum())
        assert checked["rows"] > 20 and checked["own_fate"] > 10, (horizon, checked)
        assert checked["enemy_fate"] > 0, (horizon, checked)
    # A window may end on an episode's last tick: such rows exist, and have no motion row.
    _, motion_rows = next_state_targets(
        config, rollout.next_state, rollout.next_valid, rollout.horizon_valid
    )
    only_events = targets["rows"] & ~motion_rows[..., 1:]
    assert only_events.any() and not (motion_rows[..., 1:] & ~targets["rows"]).any()


def test_the_enemy_action_label_is_the_action_chosen_on_the_tick(monkeypatch):
    """Catches the label a tick off under the one-tick action delay: the label of tick t is
    the action the game was given on tick t (applied on t + 1: the next observation's
    pending one), which for a self-play enemy is the other seat's sampled action."""
    _, policy, rollout, _, recorder = collected(monkeypatch)
    config = policy.config
    label = enemy_action_targets(config, rollout.next_state)
    seats = rollout.seat_environment
    assert label.min() >= 0 and label.max() < contract.JOINT
    for tick in range(TICKS):
        given = contract.join_action(recorder.action[tick]).index_select(0, seats)
        assert torch.equal(label[tick], given)
    # Self-play: the seat's enemies are the other seat's own ships.
    envs = int(seats.max()) + 1
    self_play = seats.shape[0] - envs
    assert self_play > 0
    own = rollout.observation.own
    for seat in range(self_play):
        other = envs + seat
        assert seats[other] == seat
        theirs = own[:, other] & rollout.observed[:, other]
        assert theirs.any() and not (theirs & own[:, seat]).any()
        assert torch.equal(label[:, seat][theirs], rollout.action[:, other][theirs])
    # The next tick's own pending action is this tick's label (within an episode).
    pending = rollout.observation.pending
    same = (own[1:] & own[:-1] & ~rollout.done[:-1, :, None]).clone()
    assert same.any()
    assert torch.equal(pending[1:][same], label[:-1][same])
    # The actions differ: a constant label would pass none of this by luck.
    assert label[rollout.observed].unique().numel() > 3


def test_the_store_counts_the_event_rows_per_view():
    _, policy, rollout, _, _ = collected()
    store = RolloutStore.of(rollout)
    counts = store.counts()
    longer = len(policy.config.longer_horizons)
    assert counts.shape == (store.views + 1, 4 + 3 * longer)
    assert torch.equal(counts[:-1, 4 : 4 + longer], rollout.horizon_valid.sum((0, 2)).float())
    assert torch.equal(counts[:-1, 4 + longer :], rollout.event_valid.sum((0, 2)).float())
    assert (counts[-1] == 0).all()  # the spare view
    assert store.resident["event_valid"].device == store.device
    assert store.data["next_state"].shape[-1] == policy.config.next_state_record_size
    events, own_events = counts[:, 4 + longer : 4 + 2 * longer], counts[:, 4 + 2 * longer :]
    # More event rows than motion rows (deaths, ships out of view, last ticks); own rows a part.
    assert (events.sum(0) > counts[:, 4 : 4 + longer].sum(0)).all()
    assert (own_events <= events).all() and (0 < own_events.sum(0)).all()
    assert (own_events.sum(0) < events.sum(0)).all()


# ---- the loss


def loss_of(config, policy, rollout, parts=False):
    store = RolloutStore.of(rollout)
    index, _ = store.batch_index(torch.arange(store.views), store.views)
    target_pass(config, policy, store, index, None)
    (batch,) = list(store.batches(store.observation_names + LOSS_NAMES, index))
    support = value_support(config, policy.config.value_bins, store.device)
    weights = torch.tensor([1.0, config.entropy_coefficient, 0.5])
    result = minibatch_loss(
        config,
        policy,
        *loss_inputs(store, batch, None),
        weights,
        store.counts().sum(0),
        support,
        parts=parts,
        **loss_keywords(batch),
    )
    return result if parts else (*result, None)


def test_a_horizons_heads_are_columns_of_its_next_state_term():
    """Catches a horizon head weighted outside the next-state budget, left out of the loss
    or its parts, or cut from its head: at each longer horizon the weighted term is the
    horizon's weight (next_state_loss_weights) x the mean nats over its motion columns and
    the heads' columns (HORIZON_COLUMNS), each part is its column's share of that, the parts
    sum to the loss, the enemy action is a term of its own at its coefficient, and the
    loss's gradient reaches every head's last layer."""
    config, policy, rollout, _, _ = collected(
        struck=True, enemy_action_coefficient=0.03, next_state_horizon_coefficient=0.07
    )
    model_config = policy.config
    loss, measures, terms = loss_of(config, policy, rollout, parts=True)
    assert [name for name, _ in model_config.optional_heads] == list(OPTIONAL_MEASURES)
    assert sum(terms.values()).item() == pytest.approx(loss.item(), rel=1e-5)
    expected = config.enemy_action_coefficient * measures["enemy_action"].item()
    assert terms["enemy_action"].item() == pytest.approx(expected, rel=1e-5)
    # No other optional head is a top-level term.
    assert not set(OPTIONAL_MEASURES) - {"enemy_action"} & set(terms)
    names = [column.name for column in model_config.next_state_head_columns]
    size = model_config.next_state_size
    per_column = measures["heads/next_state"]
    weights = next_state_loss_weights(config, model_config.next_state_horizons)
    longer = model_config.longer_horizons
    columns = size + len(HORIZON_COLUMNS)
    heads = {name: [] for name in HORIZON_COLUMNS}  # each head's nats by longer horizon
    for index, horizon in enumerate(model_config.next_state_horizons):
        motion = per_column[index * size : (index + 1) * size]
        motion_parts = [terms[f"next_state_{name}"] for name in names[index * size :][:size]]
        if horizon == 1:  # the one-tick horizon: the motion columns alone, as ever
            assert weights[index] == config.next_state_coefficient
            for part, nats in zip(motion_parts, motion, strict=True):
                assert part.item() == pytest.approx(weights[index] * nats.item() / size, rel=1e-5)
            assert not any(f"next_state_{name}_1" in terms for name in HORIZON_COLUMNS)
            continue
        assert weights[index] == pytest.approx(config.next_state_horizon_coefficient / len(longer))
        share = weights[index] / columns  # each column's weight: the horizon's, split evenly
        for part, nats in zip(motion_parts, motion, strict=True):
            assert part.item() == pytest.approx(share * nats.item(), rel=1e-5)
        for name in HORIZON_COLUMNS:
            part = terms[f"next_state_{name}_{horizon}"]
            assert part > 0, (name, horizon)
            heads[name].append(part.item() / share)
        # The horizon's whole term: its weight x the mean over its columns.
        whole = sum(motion_parts) + sum(
            terms[f"next_state_{name}_{horizon}"] for name in HORIZON_COLUMNS
        )
        mean = (motion.sum().item() + sum(heads[name][-1] for name in HORIZON_COLUMNS)) / columns
        assert whole.item() == pytest.approx(weights[index] * mean, rel=1e-5)
    # Each head's measure is its columns' mean over the longer horizons, and the per-horizon
    # measures are the same numbers.
    for name, measure in HORIZON_COLUMNS.items():
        assert measures[measure].item() == pytest.approx(sum(heads[name]) / len(longer), rel=1e-5)
    for name in ("shield", "damage"):
        nats = measures[f"heads/{HORIZON_COLUMNS[name]}"].unflatten(0, (len(longer), 2))[:, 0]
        assert nats.tolist() == pytest.approx(heads[name], rel=1e-5)
    policy.zero_grad()
    loss.backward()
    group = policy.optional_heads
    assert len(group.lasts) == len(OPTIONAL_MEASURES)
    for (name, _), last in zip(model_config.optional_heads, group.lasts, strict=True):
        assert last.weight.grad.abs().sum() > 0, name
    assert group.first.weight.grad.abs().sum() > 0


def test_a_head_turned_on_shares_the_horizons_weight_and_adds_none():
    """Catches a head that adds weight to the loss: with the shield head on, a horizon's
    motion columns weigh size / (size + 1) of what they do without it (the one-tick
    horizon's as before), the shield's column taking the rest of the same weight."""
    results = {}
    for shield in (False, True):
        config, policy, rollout, _, _ = collected(
            model_config=model.ModelConfig(next_state_horizons=HORIZONS, horizon_shield=shield)
        )
        _, measures, terms = loss_of(config, policy, rollout, parts=True)
        results[shield] = (config, policy.config, measures, terms)
    config, plain, measures, terms = results[False]
    _, with_shield, shield_measures, shield_terms = results[True]
    size = plain.next_state_size
    assert with_shield.next_state_size == size
    names = [column.name for column in plain.next_state_head_columns]
    # The two policies share every weight but the shield head's (it is built last), and the
    # rollouts are the same games: the motion columns' nats are equal.
    assert torch.allclose(
        measures["heads/next_state"], shield_measures["heads/next_state"], rtol=1e-4
    )
    for index, horizon in enumerate(HORIZONS):
        scale = 1.0 if horizon == 1 else size / (size + 1)
        for name in names[index * size :][:size]:
            before, after = terms[f"next_state_{name}"], shield_terms[f"next_state_{name}"]
            assert after.item() == pytest.approx(scale * before.item(), rel=1e-4), name
        if horizon != 1:
            assert shield_terms[f"next_state_shield_{horizon}"] > 0
    assert "horizon_shield" not in terms and "horizon_shield" not in shield_terms


def test_a_fresh_head_measures_its_base_rate():
    """With the last weights at zero every optional head predicts its prior: the class heads'
    nats equal the base rate's, the enemy-action head's the uniform ln(actions), the support
    heads' their prior's."""
    config, policy, rollout, _, _ = collected(struck=True)
    with torch.no_grad():
        for last in policy.optional_heads.lasts:
            last.weight.zero_()
    _, measures, _ = loss_of(config, policy, rollout)
    longer = len(policy.config.longer_horizons)
    accuracy, uniform = measures["heads/enemy_action"].tolist()
    assert uniform == pytest.approx(math.log(contract.JOINT), rel=1e-5)
    assert measures["enemy_action"].item() == pytest.approx(uniform, rel=1e-5)
    assert 0.0 <= accuracy <= 1.0
    fate = measures["heads/fate"].unflatten(0, (longer, len(FATE_KINDS), -1))
    incoming = measures["heads/horizon_incoming"].unflatten(0, (longer, -1))
    labels = horizon_class_labels(FATE_CLASSES)
    nats, base = labels.index("nats"), labels.index("base_rate_nats")
    assert fate.shape[-1] == len(labels)
    assert torch.allclose(fate[..., nats], fate[..., base], rtol=1e-5)
    assert torch.allclose(incoming[..., nats], incoming[..., base], rtol=1e-5)
    assert (fate[..., nats] > 0).all() and (incoming[..., nats] > 0).all()
    # The fate term weighs a horizon's rows of both kinds together; the measures are per kind.
    assert fate[..., nats].min() <= measures["fate"] <= fate[..., nats].max()
    assert measures["horizon_incoming"].item() == pytest.approx(incoming[:, nats].mean().item())
    # Predicted shares are the priors'; the realised ones are shares too.
    predicted = labels.index(f"predicted_{FATE_CLASSES[-1]}")
    realised = labels.index(f"realised_{FATE_CLASSES[-1]}")
    assert torch.allclose(
        fate[..., predicted], policy.fate_log_prior[..., -1].exp(), rtol=1e-4, atol=1e-6
    )
    assert ((fate[..., realised] >= 0) & (fate[..., realised] <= 1)).all()
    for name in ("heads/horizon_damage", "heads/horizon_shield"):
        pair = measures[name].unflatten(0, (longer, 2))
        assert torch.allclose(pair[:, 0], pair[:, 1], rtol=1e-4, atol=1e-7), name
        assert (pair > 0).all(), name


@pytest.mark.slow
def test_an_update_with_every_option_trains_and_measures_each_head():
    """The update with the gradient decomposition and the diagnostics pass on: every term and
    its baseline are reported and finite, each term has its share of the gradient, and
    repeated updates lower each loss with rows."""
    config, policy, rollout, generator, _ = collected(struck=True, learning_rate=1e-3)
    optimiser = make_optimiser(config, policy)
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
    for metrics in history:
        measured = [value for name, value in metrics.items() if not name.startswith("gradient/")]
        assert torch.isfinite(torch.tensor(measured)).all()
    for name in OPTIONAL_MEASURES:
        assert name in first, name
    assert "gradient/share/model/enemy_action" in first
    for horizon in policy.config.longer_horizons:
        for name in HORIZON_COLUMNS:  # parts of the next-state term
            assert f"gradient/share/model/next_state_{name}_{horizon}" in first, name
    assert first["heads/enemy_action/uniform_nats"] == pytest.approx(math.log(contract.JOINT))
    assert "heads/next_state/angle" in first and f"heads/next_state/angle_{HORIZONS[-1]}" in first
    for horizon in policy.config.longer_horizons:
        for kind in FATE_KINDS:
            assert first[f"heads/fate/{kind}_{horizon}/base_rate_nats"] > 0
            assert f"heads/fate/{kind}_{horizon}/realised_{FATE_CLASSES[-1]}" in first
        assert first[f"heads/horizon_incoming/{horizon}/base_rate_nats"] > 0
        assert first[f"heads/horizon_damage/{horizon}/prior_nats"] > 0
        assert first[f"heads/horizon_damage/error/damage_{horizon}_points"] > 0
        assert first[f"heads/horizon_shield/{horizon}/prior_nats"] > 0
        assert first[f"heads/horizon_shield/baseline/shield_{horizon}_points"] >= 0
        assert f"heads/horizon_shield/error/shield_{horizon}_points" in first
    for name in OPTIONAL_MEASURES:
        assert history[-1][name] < first[name], name


def test_with_every_option_off_nothing_of_them_is_recorded_or_measured():
    config, _, policy, opponent, state, carry, generator = small(
        game_config=game.GameConfig(training_spawn=True, clock_ticks=CLOCK),
        model_config=model.ModelConfig(next_state_horizons=HORIZONS),
    )
    rollout = collect(config, _, policy, opponent, state, carry, TICKS, generator)
    assert rollout.event_valid is None
    store = RolloutStore.of(rollout)
    longer = len(policy.config.longer_horizons)
    assert "event_valid" not in store.resident and store.counts().shape[1] == 4 + longer
    metrics = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    for name in OPTIONAL_MEASURES:
        assert name not in metrics
        assert not any(key.startswith(f"heads/{name}") for key in metrics), name
    assert not any("angle" in key for key in metrics)


def test_the_shield_alone_records_no_event_rows_and_another_models_rollout_is_refused():
    """The shield's change is a motion column: it needs no event rows. A policy with an event
    head given that rollout is refused by the record's size, not trained on wrong columns."""
    plain = model.ModelConfig(next_state_horizons=HORIZONS, horizon_shield=True)
    config, policy, rollout, _, _ = collected(model_config=plain)
    assert rollout.event_valid is None
    _, measures, _ = loss_of(config, policy, rollout)
    assert measures["horizon_shield"] > 0 and "fate" not in measures
    events = model.Policy(dataclasses.replace(plain, horizon_fate=True))
    with pytest.raises(ValueError, match="record"):
        loss_of(config, events, rollout)


def test_only_the_enemy_action_has_a_coefficient_of_its_own():
    """The heads that predict future state are inside the next-state budget: LearnConfig has
    no weight for them."""
    fields = {field.name for field in dataclasses.fields(LearnConfig)}
    assert LearnConfig().enemy_action_coefficient > 0
    for measure in HORIZON_COLUMNS.values():
        assert f"{measure}_coefficient" not in fields, measure
    assert set(HORIZON_COLUMNS.values()) | {"enemy_action"} == set(OPTIONAL_MEASURES)


# ---- the measures' helpers


def test_horizon_class_measures_by_hand():
    """Two horizons, two classes: the nats, the base rate's nats and the predicted and
    realised shares of the second class, over each horizon's rows and count."""
    logits = torch.tensor([[[0.0, 0.0], [0.0, math.log(3.0)]], [[0.0, 0.0], [5.0, 5.0]]])
    label = torch.tensor([[1, 1], [0, 0]])
    rows = torch.tensor([[True, True], [True, False]])
    counts = torch.tensor([2.0, 1.0])
    prior = torch.tensor([[0.9, 0.1], [0.5, 0.5]]).log()
    measures = horizon_class_measures(logits, label, rows, counts, prior)
    assert horizon_class_labels(("a", "b")) == (
        "nats",
        "base_rate_nats",
        "predicted_b",
        "realised_b",
    )
    first = [math.log(2.0), -(math.log(0.1) + math.log(0.9)) / 2, 0.5, 0.5]
    second = [-math.log(0.75), math.log(2.0), 0.75, 1.0]
    assert torch.allclose(measures, torch.tensor([first, second]), atol=1e-6)
    means = horizon_means(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), rows, counts)
    assert means.tolist() == [2.0, 2.0]


def test_horizon_column_errors_by_hand():
    from lean.learn.diagnostics import RATIO

    decoded = torch.tensor([[1.0], [5.0], [9.0]])
    target = torch.tensor([[2.0], [4.0], [100.0]])
    rows = torch.tensor([[True], [True], [False]])
    for baseline, expected in (("mean", 1.0), ("zero", 3.0)):
        out = {}
        horizon_column_errors(out, "heads/x", ("x_4",), decoded, target, rows, baseline)
        error = out[f"{RATIO}heads/x/error/x_4_points"]
        base = out[f"{RATIO}heads/x/baseline/x_4_points"]
        assert float(error[0] / error[1]) == pytest.approx(1.0)
        assert float(base[0] / base[1]) == pytest.approx(expected)


# ---- packing


@pytest.mark.parametrize("layout", ["fixed_row", "row_per_size"])
def test_a_packed_run_records_and_trains_the_optional_heads(layout):
    """Packing keeps the options: the event rows are a slot record (moved with the ships'
    slots), and a packed update reports every term."""
    from lean import scripted
    from lean.learn import Opponent, start

    assert "event_valid" in SLOT_RECORDS
    config = mix_config(layout)
    game_config = game.GameConfig(training_spawn=True, clock_ticks=CLOCK)
    torch.manual_seed(0)
    policy = model.Policy(options_on(horizons=(1, 2, 4)))
    generator = torch.Generator().manual_seed(1)
    opponent = Opponent(scripted.ScriptedConfig())
    games, carry = start(config, game_config, policy, opponent, 4, generator)
    store = RolloutStore(1, stream=False)
    collect(config, game_config, policy, opponent, games, carry, 8, generator, store=store)
    longer = len(policy.config.longer_horizons)
    event_valid = store.resident["event_valid"]
    assert event_valid.shape[-1] == 2 * longer and event_valid.any()
    counts = store.counts()
    assert counts.shape[1] == 4 + 3 * longer
    assert counts[:, 4 + longer :].sum() == event_valid.sum()
    metrics = update(config, policy, make_optimiser(config, policy), store, generator=generator)
    for name in OPTIONAL_MEASURES:
        assert math.isfinite(metrics[name]), name
    assert metrics["fate"] > 0 and metrics["enemy_action"] > 0


# ---- from --start


def test_a_start_checkpoint_without_the_heads_gets_fresh_ones():
    """lean.train's --start: the optional heads' fields may change from the checkpoint's; the
    group is then the new policy's fresh one and every other weight the checkpoint's."""
    from lean.train import OPTIONAL_MODULES, START_MODEL_FIELDS, fresh_optional_modules

    fields = OPTIONAL_MODULES["optional_heads."]
    assert set(fields) == set(OPTIONS) - {"angle_column"} and set(fields) <= set(START_MODEL_FIELDS)
    assert "angle_column" not in START_MODEL_FIELDS  # it widens the next-state head
    torch.manual_seed(0)
    plain = model.Policy(model.ModelConfig(next_state_horizons=HORIZONS))
    torch.manual_seed(1)
    policy = model.Policy(options_on(angle_column=False))
    weights = fresh_optional_modules(plain.state_dict(), plain.config, policy)
    policy_state = policy.state_dict()
    assert set(weights) == set(policy_state)
    for name, value in weights.items():
        source = policy_state if name.startswith("optional_heads.") else plain.state_dict()
        assert torch.equal(value, source[name]), name
    # Another set of heads is another group: the checkpoint's is dropped for the fresh one.
    fewer = model.Policy(dataclasses.replace(policy.config, horizon_shield=False))
    weights = fresh_optional_modules(policy_state, policy.config, fewer)
    fewer.load_state_dict(weights)
