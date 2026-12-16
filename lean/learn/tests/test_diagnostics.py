"""The logging-22 diagnostics (lean.learn.diagnostics): the critic's explained variance and
calibration on constructed data, the heads' decoding against known targets, the factor and
teacher measures, representation health, the game statistics against the rollout, the league's
per-member numbers, and that none of them changes the training."""

import copy
import math

import pytest
import torch

from lean.contract import FIRES, JOINT
from lean.learn import League, collect, make_optimiser, update
from lean.learn import diagnostics as d
from lean.learn.tests.setting import SMALL, small
from lean.model.geometry import GeometryColumn, column_centres
from lean.model.value import symlog

torch.set_num_threads(2)


def sums_for(value, target, centres, knees):
    own = torch.ones(value.shape[:-1], dtype=torch.bool)
    return d.critic_sums(value, target, own, centres, knees).tolist()


def linear_support(levels=1, bins=63, low=-10.0, high=10.0):
    centres = torch.linspace(low, high, bins).expand(levels, bins)
    return centres, torch.zeros(levels)


def test_explained_variance_on_constructed_data():
    """Catches a wrong moment formula: a perfect critic explains 1, a constant one 0, and
    V = G + noise of a known variance explains 1 - var(noise) / var(G)."""
    generator = torch.Generator().manual_seed(0)
    target = 3.0 * torch.randn(20_000, 1, generator=generator) + 1.0
    noise = torch.randn(20_000, 1, generator=generator)
    centres, knees = linear_support()
    names = ("outcome",)
    perfect = d.critic_metrics(sums_for(target, target, centres, knees), names)
    assert perfect["critic/explained_variance/outcome"] == pytest.approx(1.0, abs=1e-9)
    assert perfect["critic/value_bias/outcome"] == pytest.approx(0.0, abs=1e-9)
    constant = d.critic_metrics(sums_for(torch.zeros_like(target), target, centres, knees), names)
    assert constant["critic/explained_variance/outcome"] == pytest.approx(0.0, abs=1e-9)
    noisy = d.critic_metrics(sums_for(target + noise, target, centres, knees), names)
    expected = 1.0 - noise.var(unbiased=False).item() / target.var(unbiased=False).item()
    assert noisy["critic/explained_variance/outcome"] == pytest.approx(expected, abs=1e-6)
    assert noisy["critic/return_mean/outcome"] == pytest.approx(target.mean().item(), rel=1e-6)
    assert noisy["critic/return_std/outcome"] == pytest.approx(
        target.std(unbiased=False).item(), rel=1e-6
    )
    # Rows outside `own` count for nothing.
    own = torch.zeros(20_000, dtype=torch.bool)
    own[:10_000] = True
    masked = d.critic_sums(target + noise, target, own, centres, knees)
    assert masked[0, 0].item() == 10_000


def test_calibration_bins_on_constructed_data():
    """Catches a bin placed wrongly: equal bins in the support's bin space between its
    outermost centres; per bin the predicted and realised means and the share; the error is
    the count-weighted mean |gap|, and a symlog level bins in its own bin space."""
    centres, knees = linear_support(low=-8.0, high=8.0)
    value = torch.tensor([[-7.5], [-7.0], [0.5], [7.9]])  # bins 0, 0, 4, 7 (width 2)
    target = torch.tensor([[-6.5], [-7.0], [1.5], [7.9]])
    metrics = d.critic_metrics(sums_for(value, target, centres, knees), ("outcome",))
    assert metrics["critic/calibration/outcome/share_0"] == pytest.approx(0.5)
    assert metrics["critic/calibration/outcome/predicted_0"] == pytest.approx(-7.25)
    assert metrics["critic/calibration/outcome/realised_0"] == pytest.approx(-6.75)
    assert metrics["critic/calibration/outcome/predicted_4"] == pytest.approx(0.5)
    assert metrics["critic/calibration/outcome/share_7"] == pytest.approx(0.25)
    assert "critic/calibration/outcome/share_3" not in metrics
    # Error: (2 x 0.5 + 1 x 1.0 + 1 x 0) / 4.
    assert metrics["critic/calibration_error/outcome"] == pytest.approx(0.5)
    # A symlog level: bin by symlog(V).
    knee = torch.tensor([0.1])
    log_centres = torch.linspace(-float(symlog(torch.tensor(8.0), 0.1)), 0.0, 63)[None]
    log_centres = torch.cat([log_centres, -log_centres.flip(-1)[:, 1:]], -1)
    sums = sums_for(torch.tensor([[0.05], [5.0]]), torch.zeros(2, 1), log_centres, knee)
    row = sums[0]
    counts = row[d.MOMENTS : d.MOMENTS + d.CALIBRATION_BINS]
    position = symlog(torch.tensor([0.05, 5.0]), 0.1)
    low, high = log_centres[0, 0], log_centres[0, -1]
    expected = ((position - low) / (high - low) * d.CALIBRATION_BINS).floor().long()
    for index in expected.tolist():
        assert counts[index] >= 1


def peaked(bins: int, index: int) -> torch.Tensor:
    logits = torch.full((bins,), -1e4)
    logits[index] = 0.0
    return logits


def test_decoded_errors_against_known_targets():
    """Catches a decoding in the wrong space or an angle not wrapped: logits peaked on a bin
    decode to that bin's centre in target units (symexp for a symlog column), so the error
    against a known target is their distance; on a circle of bins the error wraps through pi."""
    column = GeometryColumn("range", 32, 100.0, 0.0, 6700.0)
    centres = column_centres(column)
    from lean.model.value import symexp

    real = symexp(centres, column.knee)
    for index in (0, 10, 31):
        error = d.column_error(column, peaked(32, index), real[index] + 25.0, centres)
        assert error.item() == pytest.approx(25.0, rel=1e-4)
    angle = GeometryColumn("train_angle", 32, 0.0, circular=True)
    centres = column_centres(angle)
    last = centres[-1].item()  # just below pi
    error = d.column_error(angle, peaked(32, 31), torch.tensor(-math.pi + 0.01), centres)
    assert error.item() == pytest.approx(abs(math.pi - last) + 0.01, abs=1e-4)


def test_next_state_errors_decode_against_known_targets():
    """Catches a next-state error in the wrong units or the wrong rows: with logits peaked on
    each column's bin nearest its target the error is that bin's distance, in the column's
    game units (heading in mrad), and the baseline is the mean |target|."""
    config, _, policy, *_ = small()
    centres, knees = policy.next_state_centres, policy.next_state_knees
    from lean.model.value import symexp

    real = symexp(centres, knees[:, None])  # (NEXT_STATE, BINS) target units
    columns = len(policy.config.motion_columns)
    index = torch.full((columns,), centres.shape[-1] // 2 + 3)
    decoded = real.gather(1, index[:, None]).squeeze(1)
    target = decoded + 0.001 * torch.arange(1, columns + 1)
    logits = torch.stack([peaked(centres.shape[-1], int(i)) for i in index])
    valid = torch.tensor([True, False])
    logits = torch.stack([logits, logits])
    targets = torch.stack([target, 1000.0 * target])  # the invalid row is ignored
    out = d.next_state_errors(policy, logits, targets, valid, torch.tensor(1.0))
    for position, column in enumerate(policy.config.motion_columns):
        unit, scale = d.NEXT_STATE_UNITS[column.name]
        name = f"{column.name}_{unit}"
        assert out[f"heads/next_state/error/{name}"].item() == pytest.approx(
            scale * 0.001 * (position + 1), rel=2e-3
        )
        assert out[f"heads/next_state/baseline/{name}"].item() == pytest.approx(
            scale * target[position].abs().item(), rel=1e-5
        )


def joint_of(flight: torch.Tensor, fire: torch.Tensor) -> torch.Tensor:
    """The 42-way log joint of independent flight (..., 21) and fire (...) probabilities."""
    fires = torch.stack([1.0 - fire, fire], -1)
    return (flight[..., :, None] * fires[..., None, :]).flatten(-2).log()


def test_factor_and_teacher_measures():
    """Catches the factors read from the wrong axes: a joint of independent factors gives back
    their entropies and fire probability; a student equal to its teacher has KL 0 and full
    agreement."""
    flight = torch.softmax(torch.randn(3, 21, generator=torch.Generator().manual_seed(1)), -1)
    fire = torch.tensor([0.1, 0.7, 0.4])
    log_policy = joint_of(flight, fire)
    assert log_policy.shape[-1] == JOINT
    own = torch.ones(3, dtype=torch.bool)
    action = torch.tensor([1, 2, 3])  # fire, no fire, fire
    teacher = torch.cat([flight, fire[:, None]], -1)
    slots = torch.arange(3)

    def measured(record):
        out = d.factor_measures(
            log_policy, action, own, torch.tensor(3.0), torch.zeros(3), 0.2, record, slots, own
        )
        named = dict(zip(d.POLICY_NAMES, out["policy/factors"].tolist(), strict=True))
        named.update(zip(d.TEACHER_NAMES, out["bc/factors"].tolist(), strict=True))
        return out, named

    out, named = measured(teacher)
    flight_entropy = -(flight * flight.log()).sum(-1).mean()
    fire_entropy = -(fire * fire.log() + (1 - fire) * (1 - fire).log()).mean()
    assert named["policy/entropy/flight"] == pytest.approx(flight_entropy.item(), rel=1e-5)
    assert named["policy/entropy/fire"] == pytest.approx(fire_entropy.item(), rel=1e-5)
    assert named["policy/fire_probability"] == pytest.approx(fire.mean().item(), rel=1e-5)
    assert named["policy/fire_rate"] == pytest.approx(2 / 3)
    assert out["policy/usage/stick"].sum().item() == pytest.approx(1.0, rel=1e-5)
    assert out["policy/usage/power"].sum().item() == pytest.approx(1.0, rel=1e-5)
    assert (action % FIRES).tolist() == [1, 0, 1]
    # A student equal to its teacher.
    assert named["bc/kl/flight"] == pytest.approx(0.0, abs=1e-5)
    assert named["bc/kl/fire"] == pytest.approx(0.0, abs=1e-5)
    assert named["bc/agreement/fire"] == 1.0
    assert named["bc/agreement/flight"] == 1.0
    assert named["bc/fire_probability/teacher"] == pytest.approx(fire.mean().item(), rel=1e-5)
    _, other = measured(teacher.flip(0))
    assert other["bc/kl/fire"] > 0.0


def test_representation_measures():
    """Catches a wrong rank or dormant rule: tokens spread equally over k orthogonal directions
    have effective rank k; units that never fire are dormant."""
    generator = torch.Generator().manual_seed(2)
    basis = torch.linalg.qr(torch.randn(64, 64, generator=generator))[0][:, :5]
    coefficients = torch.randn(4000, 5, generator=generator)
    coefficients = coefficients / coefficients.std(0, keepdim=True)
    tokens = coefficients @ basis.T
    assert d.effective_rank(tokens) == pytest.approx(5.0, rel=0.05)
    hidden = torch.randn(1000, 8, generator=generator)
    hidden[:, :3] = 0.0
    assert d.dormant_share(hidden) == pytest.approx(3 / 8)


def test_the_tail_angle_is_the_evaluations():
    from lean.eval.style import TAIL_CHASE_ANGLE

    assert d.TAIL_CHASE_ANGLE == TAIL_CHASE_ANGLE


def test_game_sums_agree_with_the_rollout():
    """Catches the game statistics counting the wrong ships or ticks: the live side's ship
    ticks are the rollout's own rows (every seat's living ships); shots are at most the ship
    ticks; the metrics are per ship-minute."""
    config, game_config, policy, opponent, state, carry, generator = small(8, league=True)
    rollout = collect(config, game_config, policy, opponent, state, carry, 24, generator)
    sums = rollout.game_sums.tolist()
    assert len(sums) == d.GAME_WIDTH
    live = dict(zip(d.SIDE_SUMS, sums[: len(d.SIDE_SUMS)], strict=True))
    assert live["ship_ticks"] == rollout.observation.own.sum().item()
    assert 0 < live["shots"] <= live["ship_ticks"]
    opponent_ticks = sums[len(d.SIDE_SUMS)]
    assert opponent_ticks > 0  # league games' scripted side
    metrics = d.game_metrics(sums, game_config.tick_length)
    minutes = live["ship_ticks"] * game_config.tick_length / 60.0
    assert metrics["game/shots_per_ship_minute"] == pytest.approx(live["shots"] / minutes)


def test_game_metrics_on_constructed_sums():
    side = dict.fromkeys(d.SIDE_SUMS, 0.0)
    side.update(ship_ticks=3600.0, shots=100.0, bullet_hits=20.0, tail_hits=5.0, deaths=4.0)
    side.update(deaths_bullet=1.0, deaths_collision=1.0, deaths_zone=2.0)
    sums = list(side.values()) + [0.0] * len(d.SIDE_SUMS) + [2.0, 900.0, 1.0, 0.0, 0.0, 0.0]
    metrics = d.game_metrics(sums, 1.0 / 30.0)  # 3,600 ticks = 2 ship-minutes
    assert metrics["game/shots_per_ship_minute"] == pytest.approx(50.0)
    assert metrics["game/hits_per_shot"] == pytest.approx(0.2)
    assert metrics["game/tail_share"] == pytest.approx(0.25)
    assert metrics["game/death_cause/zone"] == pytest.approx(0.5)
    assert metrics["game/length_seconds/self_play"] == pytest.approx(15.0)
    assert metrics["game/draw_share/self_play"] == pytest.approx(0.5)
    assert "game/opponent/ship_minutes" not in metrics


def test_league_metrics_by_member():
    """Catches per-member numbers on the wrong labels: present members only, target shares
    summing to 1, dealt shares from the given previous tallies."""
    config = dataclasses_replace()
    league = League(config)
    league.present[1] = True  # the EMA
    league.games[0], league.wins[0] = 10.0, 7.0
    league.dealt[0], league.dealt[1] = 30.0, 10.0
    out = league.metrics([20.0, 0.0] + [0.0] * (league.members - 2))
    assert out["league/win_rate/yardstick"] == pytest.approx(0.7)
    assert out["league/win_rate/ema"] == pytest.approx(0.5)
    assert out["league/target_share/yardstick"] + out["league/target_share/ema"] == pytest.approx(
        1.0
    )
    assert out["league/dealt_share/yardstick"] == pytest.approx(0.5)
    assert "league/win_rate/uniform" not in out
    assert 0.0 <= out["league/sampling_entropy"] <= 1.0


def dataclasses_replace(**overrides):
    import dataclasses

    from lean.learn import LearnConfig

    return dataclasses.replace(LearnConfig(), **{**SMALL, **overrides})


@pytest.mark.parametrize("cloning", [True, False])
def test_the_diagnostics_leave_the_training_unchanged(cloning):
    """Catches a diagnostic that changes the update (draws from the update's generator, leaves
    gradients or hooks behind): with the diagnostics pass on, the weights and the update's own
    measures equal those with it off; its own measures are present."""
    config, game_config, policy, opponent, state, carry, generator = small()
    rollout = collect(config, game_config, policy, opponent, state, carry, 16, generator)
    results = []
    for diagnose_heads in (False, True):
        twin = copy.deepcopy(policy)
        metrics = update(
            config,
            twin,
            make_optimiser(config, twin),
            rollout,
            cloning=cloning,
            teacher_weight=0.0 if cloning else 0.5,
            generator=torch.Generator().manual_seed(5),
            diagnose_heads=diagnose_heads,
        )
        results.append((twin, metrics))
    (off, plain), (on, measured) = results
    for first, second in zip(off.parameters(), on.parameters(), strict=True):
        assert torch.equal(first, second)
    assert {name: measured[name] for name in plain} == plain
    assert any(name.startswith("representation/effective_rank/") for name in measured)
    assert "heads/next_state/error/along_m" in measured
    removed = ("heads/field/", "heads/edge/", "heads/pair/", "probe/")
    assert not any(name.startswith(removed) for name in measured)
    assert "heads/incoming/base_rate_nats" in plain and "incoming" in plain and "damage" in plain
    assert "heads/seen/base_rate_nats" in plain and "seen" in plain
    errors = {name: value for name, value in measured.items() if "/error/" in name}
    errors |= {name: value for name, value in measured.items() if "/baseline/" in name}
    assert all(math.isfinite(value) for value in errors.values()), errors
    assert "critic/explained_variance/outcome" in plain
    assert "policy/entropy/fire" in plain
    for module in on.modules():
        assert not module._forward_hooks and not module._forward_pre_hooks


def test_baselines_and_splits_on_constructed_rows():
    """Catches a baseline that is not the constant predictor of the rows (a linear column's
    weighted mean, an angle's median, wrapped) or a split that mixes its groups: the RATIO
    measures on hand-made rows, and `diagnose`'s ratio of the summed parts."""
    linear = GeometryColumn("range", 31, 100.0, 0.0, 6700.0)
    values = torch.tensor([100.0, 300.0, 1000.0, 2000.0])
    weight = torch.tensor([1.0, 1.0, 2.0, 0.0])  # the last row does not count
    deviation = d.baseline_deviation(linear, values, weight)
    mean = (100.0 + 300.0 + 2000.0) / 4.0
    assert torch.allclose(deviation, (values - mean).abs())
    angle = GeometryColumn("gun_error", 31, 0.02, circular=True)
    angles = torch.tensor([3.1, -3.1, 3.0, 0.5])
    deviation = d.baseline_deviation(angle, angles, torch.ones(4))
    assert torch.allclose(deviation, d.wrapped(angles - 0.5).abs())  # the median of the four
    out = {}
    error = torch.tensor([1.0, 2.0, 3.0, 4.0])
    near = torch.tensor([True, True, False, False])
    groups = {"": torch.ones(4, dtype=torch.bool), "near": near, "far": ~near}
    d.split_errors(out, "heads/pair", "range_m", linear, error, values, weight, groups)
    ratio = out[f"{d.RATIO}heads/pair/error/near/range_m"]
    assert ratio.tolist() == [3.0, 2.0]  # (1 + 2) over two rows
    assert out[f"{d.RATIO}heads/pair/error/far/range_m"].tolist() == [6.0, 2.0]  # row 3 only
    assert out[f"{d.RATIO}heads/pair/error/range_m"].tolist() == [9.0, 4.0]


def test_the_incoming_measures_against_the_base_rate():
    """Catches the incoming-hit measures off their rows or the base rate's log-loss off the
    measured shares: predicted and realised bullet and collision shares and -log p(label)."""
    log_prior = torch.log(torch.tensor([0.9, 0.08, 0.02]))
    logits = log_prior.expand(4, 3)
    label = torch.tensor([0, 1, 2, 1])
    rows = torch.tensor([True, True, True, False])
    out = d.incoming_measures(logits, label, rows, torch.tensor(3.0), log_prior)["heads/incoming"]
    names = d.incoming_labels(("none", "bullet", "collision"))
    assert names == (
        "predicted_bullet",
        "predicted_collision",
        "realised_bullet",
        "realised_collision",
        "base_rate_nats",
    )
    expected = [0.08, 0.02, 1.0 / 3.0, 1.0 / 3.0, -(math.log(0.9 * 0.08 * 0.02)) / 3.0]
    assert torch.allclose(out, torch.tensor(expected), atol=1e-6)


def test_the_seen_measures_against_the_base_rate():
    """Catches the seen head's measures off their rows (the own rows only) or the base rate's
    log-loss off the measured rate: predicted and realised shares and -log p(label)."""
    log_prior = torch.log(torch.tensor([0.4, 0.6]))
    logits = log_prior.expand(4, 2)
    label = torch.tensor([1, 0, 1, 1])
    rows = torch.tensor([True, True, True, False])
    out = d.seen_measures(logits, label, rows, torch.tensor(3.0), log_prior)["heads/seen"]
    assert d.SEEN_NAMES == (
        "heads/seen/predicted",
        "heads/seen/realised",
        "heads/seen/base_rate_nats",
    )
    expected = [0.6, 2.0 / 3.0, -(2.0 * math.log(0.6) + math.log(0.4)) / 3.0]
    assert torch.allclose(out, torch.tensor(expected), atol=1e-6)


def test_a_single_critic_update_reports_its_one_level():
    """LearnConfig.single_critic: an RL update on a collected rollout logs the critic's,
    the advantage shares' and the range monitoring's measures under the one level "total"
    (finite), and no per-level ones."""
    from lean.model import ModelConfig

    config, game_config, policy, opponent, state, carry, generator = small(
        single_critic=True, model_config=ModelConfig(value_level_names=("total",))
    )
    rollout = collect(config, game_config, policy, opponent, state, carry, 16, generator)
    assert rollout.reward.shape[-1] == 1 and rollout.value.shape[-1] == 1
    metrics = update(
        config,
        policy,
        make_optimiser(config, policy),
        rollout,
        teacher_weight=0.5,
        generator=torch.Generator().manual_seed(5),
    )
    for name in (
        "critic/explained_variance/total",
        "critic/value_loss/total",
        "advantage_share_total",
        "range_clamped_total",
    ):
        assert name in metrics and math.isfinite(metrics[name]), name
    assert metrics["advantage_share_total"] == pytest.approx(1.0)
    assert not any(name.endswith(("/outcome", "_outcome")) for name in metrics)
