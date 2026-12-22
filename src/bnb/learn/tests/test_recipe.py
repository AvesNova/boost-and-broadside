"""The training recipe (docs/rewrite/core-decisions.md, 7.1 to 7.7): the BC stage on the
teacher's full distribution, the shrinking teacher term and its gate, weight averages, the
optimiser and its warm-up, the KL monitor and the advantage scaling."""

import copy
import dataclasses
import math

import pytest
import torch

from bnb import model, scripted
from bnb.contract import JOINT, LEVEL_NAMES, OBJECTIVE_LEVEL_NAMES
from bnb.learn import (
    LearnConfig,
    TeacherTerm,
    WeightAverages,
    collect,
    learning_rate,
    load_checkpoint,
    make_optimiser,
    policy_weights,
    save_checkpoint,
    update,
    weights,
)
from bnb.learn.returns import advantage_shares, advantage_sums
from bnb.learn.rollout import (
    TEACHER_WIDTH,
    act,
    own_slots,
    scripted_moves,
    scripted_rows,
    seats,
    teacher_joint,
)
from bnb.learn.tests.setting import small
from bnb.learn.training import masked_sum, teacher_cross_entropy


def rollout_of(ticks: int = 8, **overrides):
    config, game_config, policy, opponent, state, carry, generator = small(**overrides)
    rollout = collect(config, game_config, policy, opponent, state, carry, ticks, generator)
    return config, policy, rollout, generator


# ------------------------------------------------------------------ the teacher's distribution


def test_the_rollout_records_the_teachers_full_distribution():
    """Rollout.teacher holds the scripted agent's distribution as flight (21) and fire (1)
    factors on the seat's own rows (own_slots' order, team_size_maximum rows): on each own
    row its joint over the 42 actions is a proper distribution, past them zero."""
    config, _, rollout, _ = rollout_of()
    ticks, seat_count, slots = rollout.observation.own.shape
    assert rollout.teacher.shape == (ticks, seat_count, config.team_size_maximum, TEACHER_WIDTH)
    assert rollout.teacher.dtype == torch.float16
    own = rollout.observation.own.gather(-1, own_slots(rollout.observation.own, 2))
    joint = teacher_joint(rollout.teacher)
    assert joint.shape[-1] == JOINT and own.any()
    assert torch.allclose(joint[own].sum(-1), torch.ones(int(own.sum())), atol=2e-3)
    assert (joint[own].max(-1).values < 0.99).all()  # soft targets: no action certain
    assert not joint[~own].any()


def test_the_compact_teacher_gives_the_bc_loss_of_the_whole_joint_record():
    """Guards that the teacher record is the scripted agent's distribution: on a fresh tick of
    a rollout the joint the compact record gives on the own rows (float16 factors) equals the
    joint of one scripted call over every ship (scripted.decide on the same rows and next
    uniforms: the record's former layout, a float16 joint on every slot), and so does the BC
    cross-entropy against it, within float16 rounding."""
    config, game_config, policy, opponent, state, carry, generator = small(envs=8)
    rollout = collect(config, game_config, policy, opponent, state, carry, 8, generator)
    state, carry = rollout.state, rollout.carry
    decision = act(config, game_config, policy, opponent, state, carry, generator)
    _, record = scripted_moves(config, opponent, state, carry, decision, True, generator)
    self_play = state.exists.shape[0] - carry.member.shape[0]
    seat_environment, _ = seats(carry.learner_team, self_play)
    uniforms = scripted.draw_uniforms(*state.exists.shape, generator, "cpu")
    _, choice = scripted.decide(
        opponent.scripted_config, state, None, scripted_rows(opponent, state, carry), uniforms
    )
    whole = choice.joint.half().index_select(0, seat_environment).float()  # the old record
    own = decision.observation.own
    log_policy = torch.log_softmax(torch.randn(own.shape + (JOINT,), generator=generator), -1)
    old, _ = teacher_cross_entropy(log_policy, whole)
    slots = own_slots(own, record.shape[-2])
    new, _ = teacher_cross_entropy(
        log_policy.gather(-2, slots[..., None].expand(*slots.shape, JOINT)), teacher_joint(record)
    )
    old_loss = masked_sum(old, own) / own.sum()
    new_loss = masked_sum(new, own.gather(-1, slots)) / own.sum()
    assert own.sum() > 8
    assert torch.allclose(new_loss, old_loss, rtol=1e-3), (new_loss, old_loss)
    assert torch.allclose(teacher_joint(record)[own.gather(-1, slots)], whole[own], atol=1e-3)


def test_without_the_teacher_the_scripted_agent_runs_on_the_league_environments_only():
    """collect without `teacher` records no teacher, and an RL update at teacher weight 0
    copies none (a zero record in its place): its loss and step equal the update of the same
    rollout recorded with the teacher, also at weight 0."""
    calls = []
    original = scripted.decide

    def counted(config, state, *arguments):
        calls.append(state.exists.shape[0])
        return original(config, state, *arguments)

    scripted.decide = counted
    try:
        config, game_config, policy, opponent, state, carry, generator = small(envs=4)
        collect(config, game_config, policy, opponent, state, carry, 2, generator)
        assert calls == [2, 2, 2, 2]  # self-play and league halves, every tick
        calls.clear()
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 2, generator, teacher=False
        )
        assert calls == [2, 2] and rollout.teacher is None  # the league half only
    finally:
        scripted.decide = original
    with_teacher = collect(config, game_config, policy, opponent, state, carry, 8, generator)
    without = dataclasses.replace(with_teacher, teacher=None)
    twins = [copy.deepcopy(policy) for _ in range(2)]
    results = [
        update(
            config,
            twin,
            make_optimiser(config, twin),
            data,
            teacher_weight=0.0,
            generator=torch.Generator().manual_seed(4),
        )
        for twin, data in zip(twins, (with_teacher, without), strict=True)
    ]
    assert results[0]["loss"] == results[1]["loss"] and results[0]["bc"] == 0.0
    for first, second in zip(twins[0].parameters(), twins[1].parameters(), strict=True):
        assert torch.equal(first, second)


def test_the_bc_loss_is_the_cross_entropy_on_the_soft_targets():
    """teacher_cross_entropy is -sum p_teacher log q over the 42 joint actions; its minimum
    over the policy is the teacher's entropy (KL zero), reached at the teacher itself."""
    generator = torch.Generator().manual_seed(1)
    target = torch.softmax(torch.randn(6, JOINT, generator=generator), -1)
    log_policy = torch.log_softmax(torch.randn(6, JOINT, generator=generator), -1)
    cross, entropy = teacher_cross_entropy(log_policy, target)
    assert torch.allclose(cross, -(target * log_policy).sum(-1))
    assert torch.allclose(entropy, -(target * target.log()).sum(-1))
    at_teacher, _ = teacher_cross_entropy(target.log(), target)
    assert torch.allclose(at_teacher, entropy, atol=1e-5) and (cross > entropy).all()


# ------------------------------------------------------------------ the BC stage


def heads(policy) -> dict[str, list[torch.Tensor]]:
    """Each head's own last layer: policy and value (the head group), next state and hit."""
    return {
        "policy": list(policy.heads.lasts[0].parameters()),
        "value": list(policy.heads.lasts[1].parameters()),
        "next_state": list(policy.auxiliary_heads.lasts[0].parameters()),
        "hit": list(policy.auxiliary_heads.lasts[1].parameters()),
    }


@pytest.mark.parametrize("cloning", [True, False])
def test_the_bc_stage_trains_every_head_and_ignores_the_advantages(cloning, monkeypatch):
    """A cloning update moves the policy, value, next-state and hit heads; with no surrogate
    its step does not depend on the advantages (the same step with them scaled by 100 after
    their normalisation), where an RL step does."""
    from bnb.learn import training

    config, policy, rollout, _ = rollout_of(16)
    normalise = training.normalise_advantages
    steps = []
    for scale in (1.0, 100.0):
        monkeypatch.setattr(
            training,
            "normalise_advantages",
            lambda total, mask, *summing, scale=scale: scale * normalise(total, mask, *summing),
        )
        twin = copy.deepcopy(policy)
        before = {
            name: [p.detach().clone() for p in params] for name, params in heads(twin).items()
        }
        metrics = update(
            config,
            twin,
            make_optimiser(config, twin),
            rollout,
            cloning=cloning,
            generator=torch.Generator().manual_seed(3),
        )
        moved = {
            name: any(not torch.equal(a, b) for a, b in zip(before[name], params, strict=True))
            for name, params in heads(twin).items()
        }
        assert all(moved.values()), moved
        steps.append([p.detach() for p in twin.parameters()])
    same = all(torch.equal(first, second) for first, second in zip(*steps, strict=True))
    assert same == cloning
    if cloning:
        assert metrics["teacher_weight"] == config.bc_coefficient and metrics["bc"] > 0


@pytest.mark.slow
def test_cloning_updates_reduce_the_kl_to_the_teacher_and_the_value_loss():
    config, game_config, policy, opponent, state, carry, generator = small(
        epochs=2, learning_rate=1e-3
    )
    optimiser = make_optimiser(config, policy)
    history, steps = [], 0
    for _ in range(6):
        rollout = collect(config, game_config, policy, opponent, state, carry, 16, generator)
        state, carry = rollout.state, rollout.carry
        history.append(
            update(
                config,
                policy,
                optimiser,
                rollout,
                cloning=True,
                step_index=steps,
                generator=generator,
            )
        )
        steps += history[-1]["adam_steps"]
    assert history[-1]["bc_kl"] < history[0]["bc_kl"]
    assert history[-1]["value"] < history[0]["value"]
    assert all(metrics["surrogate"] == metrics["surrogate"] for metrics in history)


# ------------------------------------------------------------------ the teacher term in RL


def test_the_teacher_term_shrinks_every_update_and_switches_off_at_the_gate_for_good():
    config = LearnConfig(
        teacher_coefficient=0.5, teacher_decay=0.9, teacher_gate=0.45, teacher_cutoff=0.001
    )
    term = TeacherTerm()
    games = config.teacher_gate_games
    weights = [term.weight(config, 0.0, games) for _ in range(3)]
    assert weights == pytest.approx([0.5, 0.45, 0.405])
    assert term.weight(config, 0.44, games) == pytest.approx(0.5 * 0.9**3)  # below: still on
    assert term.weight(config, 0.45, games) == 0.0  # the gate reached
    assert (
        term.off and term.weight(config, 0.0, games) == 0.0
    )  # and off for good, whatever the win rate after


def test_a_handful_of_early_wins_does_not_trip_the_gate():
    """Catches the gate tripping on no evidence (arm 3's RL, 2026-11-29: a win rate of 1.000
    from the few short games that ended inside the first 512-tick segment switched the teacher
    off at update 0): with fewer than teacher_gate_games games against the scripted agent
    ended, a win rate of 1 keeps the term on; once enough have ended, it trips. The league's
    count of ended games is not decayed."""
    config = LearnConfig(teacher_gate=0.45, teacher_gate_games=100)
    _, _, _, opponent, _, _, _ = small(league=True)
    league = opponent.league
    for _ in range(5):
        league.record(
            torch.tensor([0]), torch.tensor([True]), torch.tensor([True]), torch.tensor([False])
        )
    assert league.yardstick_win_rate() == 1.0 and league.yardstick_decided_games() == 5.0
    term = TeacherTerm()
    assert term.weight(config, league.yardstick_win_rate(), league.yardstick_decided_games()) > 0.0
    assert not term.off
    for _ in range(95):
        league.record(
            torch.tensor([0]), torch.tensor([True]), torch.tensor([True]), torch.tensor([False])
        )
    assert league.yardstick_decided_games() == 100.0  # not decayed (the win tallies are)
    assert term.weight(config, league.yardstick_win_rate(), league.yardstick_decided_games()) == 0.0
    assert term.off


def test_the_teacher_term_ends_by_its_decay_alone():
    config = LearnConfig(teacher_coefficient=0.5, teacher_decay=0.5, teacher_cutoff=0.1)
    term = TeacherTerm()
    assert [term.weight(config, 0.0, 0.0) for _ in range(4)] == pytest.approx(
        [0.5, 0.25, 0.125, 0.0]
    )
    assert term.off


def test_the_gate_leaves_draws_out():
    """Catches draws counted in the gate: many draws with few wins would read about 0.47 as
    halves and trip it, but the decided games read about 0.2 and keep the term on; draws do not
    count towards its minimum of decided games; a run of wins then trips it."""
    config = LearnConfig(teacher_gate=0.45, teacher_gate_games=100)
    _, _, _, opponent, _, _, _ = small(league=True)
    league = opponent.league

    def play(won: bool, drawn: bool) -> None:
        league.record(
            torch.tensor([0]), torch.tensor([True]), torch.tensor([won]), torch.tensor([drawn])
        )

    for _ in range(22):
        for won, drawn in [(True, False)] + [(False, True)] * 40 + [(False, False)] * 4:
            play(won, drawn)
    assert league.yardstick_decided_games() == 110.0
    assert float(league.win_rates()[0]) > 0.45  # draws as half
    assert league.yardstick_win_rate() < 0.3
    term = TeacherTerm()
    assert term.weight(config, league.yardstick_win_rate(), league.yardstick_decided_games()) > 0
    for _ in range(200):
        play(True, False)
    assert term.weight(config, league.yardstick_win_rate(), league.yardstick_decided_games()) == 0
    assert term.off


def test_the_gate_reads_zero_until_a_scripted_game_is_played():
    """The policy is assumed to lose every game at the start: the league's win rate against
    the scripted agent reads 0, not the sampler's 0.5 prior, until a game has ended."""
    _, _, _, opponent, _, _, _ = small(league=True)
    league = opponent.league
    assert league.yardstick_win_rate() == 0.0 and float(league.win_rates()[0]) == 0.5
    league.record(
        torch.tensor([0]), torch.tensor([True]), torch.tensor([True]), torch.tensor([False])
    )
    assert league.yardstick_win_rate() == 1.0


def test_an_rl_update_weighs_the_teacher_term_as_given():
    config, policy, rollout, _ = rollout_of(
        minibatches=1
    )  # one step: its loss is measured before it
    results = []
    for weight in (0.0, 1.0):
        twin = copy.deepcopy(policy)
        metrics = update(
            config,
            twin,
            make_optimiser(config, twin),
            rollout,
            teacher_weight=weight,
            generator=torch.Generator().manual_seed(4),
        )
        results.append(metrics)
    assert results[0]["teacher_weight"] == 0.0 and results[1]["teacher_weight"] == 1.0
    assert results[1]["loss"] == pytest.approx(results[0]["loss"] + results[1]["bc"], rel=1e-4)


# ------------------------------------------------------------------ weight averages


def test_the_ema_and_the_uniform_average_follow_their_formulas():
    config = LearnConfig(ema_decay=0.8, warmup_steps=10)
    policy = torch.nn.Linear(3, 2)
    averages = WeightAverages(policy, config)
    history = []
    for update_index in range(5):
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.add_(1.0 + update_index)
        history.append([p.detach().clone() for p in policy.parameters()])
        averages.update(policy, adam_steps=5 * (update_index + 1))  # warm-up ends after update 1
    for index, name in enumerate(dict(policy.named_parameters())):
        ema = history[1][index]  # the live weights at the warm-up's end
        for live in history[2:]:
            ema = 0.8 * ema + 0.2 * live[index]
        assert torch.allclose(averages.ema[name], ema, atol=1e-6)
        uniform = torch.stack([weights[index] for weights in history[1:]]).mean(0)  # updates 1..4
        assert torch.allclose(averages.uniform[name], uniform, atol=1e-6)
    assert averages.count == 4


def test_the_averages_start_from_the_live_weights_at_the_warm_up_end():
    """During the warm-up the EMA is the live weights and the uniform average is empty; at
    the warm-up's end both are the live weights, and no warm-up weights remain in either."""
    config = LearnConfig(ema_decay=0.5, warmup_steps=10, bc_warmup_steps=20)
    for cloning, warmup in ((False, 10), (True, 20)):
        policy = torch.nn.Linear(3, 2)
        averages = WeightAverages(policy, config, cloning=cloning)
        steps = 0
        while True:
            with torch.no_grad():
                for parameter in policy.parameters():
                    parameter.add_(100.0)  # a large move per update: any trace shows
            steps += 5
            averages.update(policy, adam_steps=steps)
            live = dict(policy.named_parameters())
            for name, value in averages.ema.items():
                assert torch.equal(value, live[name].detach())
            if steps >= warmup:
                break
            assert averages.count == 0
        assert averages.count == 1
        for name, value in averages.uniform.items():
            assert torch.equal(value, live[name].detach())
        at_end = {name: value.detach().clone() for name, value in live.items()}
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.add_(1.0)
        averages.update(policy, adam_steps=steps + 5)
        for name in at_end:
            assert torch.allclose(averages.ema[name], at_end[name] + 0.5)
            assert torch.allclose(averages.uniform[name], at_end[name] + 0.5)


def test_averages_are_never_fed_back_into_training():
    """Two runs of the same updates, one keeping averages after each: the live weights are
    identical; the averages hold their own tensors (changing the live weights leaves them)."""
    config, policy, rollout, _ = rollout_of(epochs=2)
    lives = []
    for keep in (False, True):
        twin = copy.deepcopy(policy)
        optimiser = make_optimiser(config, twin)
        averages = WeightAverages(twin, config) if keep else None
        generator = torch.Generator().manual_seed(5)
        steps = 0
        for _ in range(2):
            steps += update(
                config, twin, optimiser, rollout, step_index=steps, generator=generator
            )["adam_steps"]
            if keep:
                averages.update(twin, steps)
        lives.append([p.detach().clone() for p in twin.parameters()])
    for first, second in zip(*lives, strict=True):
        assert torch.equal(first, second)
    snapshot = {name: value.clone() for name, value in averages.ema.items()}
    with torch.no_grad():
        for parameter in twin.parameters():
            parameter.add_(1.0)
    assert all(torch.equal(snapshot[name], averages.ema[name]) for name in snapshot)


def test_a_checkpoint_gives_back_every_kind_of_object_and_refuses_others(tmp_path):
    """Catches a class, a nesting or a container type that a file does not give back (a packed
    run's games and carry hold the most), and a value that would only fail as it loads."""
    game = weights.Constants({"lift": 1.5}, {"drag": (0, 1)}, torch.ones(1, 3))
    ledger = weights.Ledger(torch.ones(2, 4, 4), torch.zeros(2, 4))
    tensors = [torch.full((2,), float(index)) for index in range(7)]
    part = weights.CollectCarry(*tensors[:5], None, *tensors[5:], ledger, torch.arange(2))
    layout = weights.PackLayout((weights.Part(1, 2, 4, 1), weights.Part(4, 2, 1, 1)), 8, 4, "rows")
    content = {
        "config": model.ModelConfig(next_state_horizons=(1, 5)),
        "game_state": weights.PackedGames([game, game]),
        "carry": weights.PackedCarry(torch.zeros(1), [part, part], layout),
        "plain": {"a": [1, (2.5, None)], 3: "text", "yes": True},
    }
    weights.write_checkpoint(tmp_path / "x.pt", content)
    loaded = load_checkpoint(tmp_path / "x.pt")
    assert loaded["config"] == content["config"] and loaded["plain"] == content["plain"]
    assert loaded["carry"].layout == layout and len(loaded["carry"].parts) == 2
    assert torch.equal(loaded["carry"].parts[1].ledger.ships, ledger.ships)
    constants = loaded["game_state"].states[1]
    assert constants.uniform == game.uniform and constants.columns == game.columns
    assert torch.equal(constants.table, game.table) and constants.ship_type is None
    with pytest.raises(TypeError, match="Path"):
        weights.write_checkpoint(tmp_path / "y.pt", {"out": tmp_path})


def test_a_checkpoint_holds_the_live_weights_and_both_averages(tmp_path):
    config, policy, _, _ = rollout_of()
    averages = WeightAverages(policy, dataclasses.replace(config, warmup_steps=0))
    for _ in range(2):  # the first update starts the averages, the second moves the EMA off
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.add_(0.5)
        averages.update(policy, adam_steps=1)
    save_checkpoint(tmp_path / "bc.pt", policy, averages, config, stage="bc")
    checkpoint = load_checkpoint(tmp_path / "bc.pt")
    assert (
        checkpoint["stage"] == "bc" and checkpoint["learn_config"]["ema_decay"] == config.ema_decay
    )
    for which in ("live", "ema", "uniform"):
        restored = model.Policy(checkpoint["model_config"])
        restored.load_state_dict(policy_weights(checkpoint, which))
        expected = averages.weights(which, policy)
        assert all(
            torch.equal(value, expected[name]) for name, value in restored.state_dict().items()
        ), which
    name = next(iter(averages.ema))
    assert not torch.equal(
        policy_weights(checkpoint, "ema")[name], policy_weights(checkpoint, "live")[name]
    )


# ------------------------------------------------------------------ the optimiser


def test_the_optimiser_is_fused_adam_without_weight_decay():
    policy = model.Policy(model.ModelConfig())
    config = LearnConfig()
    optimiser = make_optimiser(config, policy)
    assert isinstance(optimiser, torch.optim.Adam) and not isinstance(optimiser, torch.optim.AdamW)
    group = optimiser.param_groups[0]
    assert group["fused"] and group["weight_decay"] == 0
    assert group["eps"] == config.adam_epsilon


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_optimiser_is_fused_on_cuda():
    policy = model.Policy(model.ModelConfig()).cuda()
    optimiser = make_optimiser(LearnConfig(), policy)
    assert optimiser.param_groups[0]["fused"]
    sum(parameter.sum() for parameter in policy.parameters()).backward()
    optimiser.step()


def test_a_step_with_a_non_finite_gradient_is_skipped_and_counted():
    """A NaN in the loss (here through its value coefficient) makes every gradient norm
    non-finite: every step is skipped (weights and Adam's state unchanged) and counted."""
    config, policy, rollout, generator = rollout_of()
    broken = dataclasses.replace(config, value_coefficient=float("nan"))
    optimiser = make_optimiser(broken, policy)
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    metrics = update(broken, policy, optimiser, rollout, generator=generator)
    assert metrics["skipped_steps"] == metrics["adam_steps"] == config.minibatches * config.epochs
    assert all(torch.equal(old, new) for old, new in zip(before, policy.parameters(), strict=True))
    assert all(float(state["step"]) == 0 for state in optimiser.state.values())
    healthy = update(config, policy, optimiser, rollout, generator=generator)
    assert healthy["skipped_steps"] == 0 and math.isfinite(healthy["gradient_norm"])
    assert all(float(state["step"]) == healthy["adam_steps"] for state in optimiser.state.values())


def test_update_refuses_an_optimiser_that_cannot_skip_without_a_host_read():
    config, policy, rollout, generator = rollout_of(4)
    with pytest.raises(ValueError):
        update(config, policy, torch.optim.Adam(policy.parameters()), rollout, generator=generator)


@pytest.mark.parametrize("cloning", [False, True])
def test_the_learning_rate_warms_up_over_its_adam_steps_then_stays_constant(cloning):
    """Catches a stage warmed up over the other stage's steps: RL over warmup_steps, the BC
    stage over bc_warmup_steps."""
    config = LearnConfig()
    warmup = config.bc_warmup_steps if cloning else config.warmup_steps
    peak = config.learning_rate
    assert warmup % 2 == 0  # the half-way step below
    assert learning_rate(config, 0, cloning=cloning) == pytest.approx(peak / warmup)
    assert learning_rate(config, warmup // 2 - 1, cloning=cloning) == pytest.approx(peak / 2)
    assert (
        learning_rate(config, warmup - 1, cloning=cloning)
        == learning_rate(config, warmup, cloning=cloning)
        == learning_rate(config, 10**7, cloning=cloning)
        == peak
    )


@pytest.mark.parametrize("decay", ["cosine", "linear"])
def test_a_learning_rate_decay_falls_from_the_peak_to_the_floor_over_the_stage(decay):
    """After the warm-up the rate falls from the peak to learning_rate_floor x the peak at
    the stage's last step, never rising, half-way down at the middle of the decay."""
    config = dataclasses.replace(LearnConfig(), learning_rate_decay=decay, learning_rate_floor=0.1)
    warmup, peak = config.warmup_steps, config.learning_rate
    total = 5 * warmup + 1
    constant = LearnConfig()
    for step in (0, warmup // 2, warmup - 1):
        assert learning_rate(config, step, total) == learning_rate(constant, step)
    assert learning_rate(config, warmup, total) == pytest.approx(peak)
    rates = [learning_rate(config, step, total) for step in range(warmup, total)]
    assert all(later <= earlier for earlier, later in zip(rates, rates[1:], strict=False))
    floor = config.learning_rate_floor * peak
    assert rates[len(rates) // 2] == pytest.approx((peak + floor) / 2)
    assert rates[-1] == learning_rate(config, 2 * total, total) == pytest.approx(floor)
    if decay == "linear":
        quarter = rates[len(rates) // 4]
        assert quarter == pytest.approx(peak - (peak - floor) / 4)


@pytest.mark.parametrize("cooldown", ["linear", "cosine"])
def test_a_cooldown_scales_the_rate_down_over_its_window_only(cooldown):
    """The cool-down's factor is 1 before its window, falls to learning_rate_cooldown_floor at
    the window's last step (half-way at its middle) and stays there; "off", or no window,
    leaves the schedule as it is."""
    config = dataclasses.replace(
        LearnConfig(), learning_rate_cooldown=cooldown, learning_rate_cooldown_floor=0.1
    )
    peak = config.learning_rate
    begin, end = 3 * config.warmup_steps, 3 * config.warmup_steps + 101
    window = (begin, end)
    assert learning_rate(config, begin - 1, cooldown=window) == pytest.approx(peak)
    assert learning_rate(config, begin, cooldown=window) == pytest.approx(peak)
    assert learning_rate(config, begin + 50, cooldown=window) == pytest.approx(0.55 * peak)
    assert learning_rate(config, end - 1, cooldown=window) == pytest.approx(0.1 * peak)
    assert learning_rate(config, 10 * end, cooldown=window) == pytest.approx(0.1 * peak)
    rates = [learning_rate(config, step, cooldown=window) for step in range(begin, end)]
    assert all(later <= earlier for earlier, later in zip(rates, rates[1:], strict=False))
    if cooldown == "linear":
        assert rates[25] == pytest.approx(peak * (0.1 + 0.9 * 0.75))
    assert learning_rate(config, end - 1) == pytest.approx(peak)
    off = dataclasses.replace(config, learning_rate_cooldown="off")
    assert learning_rate(off, end - 1, cooldown=window) == pytest.approx(peak)
    with pytest.raises(ValueError):
        learning_rate(dataclasses.replace(config, learning_rate_cooldown="step"), 0)


def test_a_learning_rate_decay_needs_the_stage_length_and_a_known_name():
    with pytest.raises(ValueError):
        learning_rate(dataclasses.replace(LearnConfig(), learning_rate_decay="cosine"), 0)
    with pytest.raises(ValueError):
        learning_rate(dataclasses.replace(LearnConfig(), learning_rate_decay="step"), 0, 10)


def test_an_update_follows_the_decay_through_the_stage():
    config, policy, rollout, generator = rollout_of(epochs=2, learning_rate_decay="cosine")
    optimiser = make_optimiser(config, policy)
    steps = config.epochs * config.minibatches
    metrics = update(
        config,
        policy,
        optimiser,
        rollout,
        step_index=steps,
        total_steps=3 * steps,
        generator=generator,
    )
    assert metrics["learning_rate"] == pytest.approx(
        learning_rate(config, 2 * steps - 1, 3 * steps)
    )
    assert metrics["learning_rate"] < learning_rate(config, steps, 3 * steps)


def test_an_update_sets_the_rate_of_each_adam_step():
    config, policy, rollout, generator = rollout_of(epochs=2, warmup_steps=100)
    optimiser = make_optimiser(config, policy)
    metrics = update(config, policy, optimiser, rollout, step_index=10, generator=generator)
    assert metrics["adam_steps"] == 4  # 2 epochs x 2 minibatches
    assert (
        optimiser.param_groups[0]["lr"]
        == metrics["learning_rate"]
        == pytest.approx(learning_rate(config, 13))
    )


# ------------------------------------------------------------------ the KL monitor and the advantag


def test_the_kl_monitor_logs_each_epoch_and_warns_without_stopping():
    """Old log-probabilities shifted by 1 nat put every epoch's approximate KL near e - 2: the
    warning is raised and every epoch still runs all its steps (no early stop)."""
    config, policy, rollout, generator = rollout_of(epochs=3)
    calm = update(
        config, copy.deepcopy(policy), make_optimiser(config, policy), rollout, generator=generator
    )
    assert [name for name in calm if name.startswith("approximate_kl_epoch_")] == [
        f"approximate_kl_epoch_{k}" for k in range(3)
    ]
    assert calm["approximate_kl_epoch_0"] < 1e-6 and calm["kl_warning"] == 0.0
    rollout.log_probability = rollout.log_probability - 1.0
    shifted = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    assert shifted["approximate_kl_epoch_0"] == pytest.approx(math.e - 2.0, rel=0.05)
    assert (
        shifted["kl_warning"] == 1.0 and shifted["adam_steps"] == config.epochs * config.minibatches
    )


def test_each_levels_share_of_the_advantage_variance_adds_up_to_one():
    generator = torch.Generator().manual_seed(6)
    advantage = torch.randn(40, 6, 4, 3, generator=generator) * torch.tensor([1.0, 2.0, 0.5])
    advantage[..., 2] += 0.3 * advantage[..., 0]  # correlated levels
    mask = torch.rand(40, 6, 4, generator=generator) < 0.8
    halves = advantage_sums(advantage[:20], mask[:20]) + advantage_sums(advantage[20:], mask[20:])
    shares, deviation = advantage_shares(halves)
    chosen, total = advantage[mask], advantage.sum(-1)[mask]
    centred = total - total.mean()
    expected = ((chosen - chosen.mean(0)) * centred[:, None]).mean(0) / centred.pow(2).mean()
    assert torch.allclose(shares, expected, atol=1e-4) and shares.sum() == pytest.approx(
        1.0, abs=1e-5
    )
    assert deviation == pytest.approx(float(total.std()), rel=1e-4)


def test_an_update_logs_the_advantage_shares_and_the_entropy_fraction():
    config, policy, rollout, generator = rollout_of(16)
    metrics = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    shares = [metrics[f"advantage_share_{name}"] for name in config.level_names]
    # the objective levels are off by default
    assert len(shares) == len(LEVEL_NAMES) - len(OBJECTIVE_LEVEL_NAMES)
    assert sum(shares) == pytest.approx(1.0, abs=1e-4) and metrics["advantage_std"] > 0
    assert metrics["entropy_fraction"] == pytest.approx(metrics["entropy"] / math.log(JOINT))
    assert 0.95 < metrics["entropy_fraction"] <= 1.0  # a fresh policy is near uniform
