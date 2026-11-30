"""Schedule-free AdamW (lean.learn.schedule_free): its three sequences against the paper's
recurrences written out, the weights the policy holds inside and outside an update, the
skipped step, the state a resume needs, and an update that learns."""

import copy
import dataclasses
import math

import pytest
import torch

from lean.learn import LearnConfig, collect, make_optimiser, update
from lean.learn.schedule_free import ScheduleFreeAdamW
from lean.learn.tests.setting import small


def settings(**overrides) -> dict:
    """Constructor arguments, the momentum and weight decay non-trivial."""
    return dict(learning_rate=0.05, momentum=0.8, epsilon=1e-6, weight_decay=0.1) | overrides


def reference(start, gradient_of, rates, momentum, decay, epsilon, weight_decay):
    """The paper's recurrences in float64, one line per sequence: returns the (y, x) lists
    after each step. `gradient_of(y)` is the gradient at the interpolation."""
    base = average = point = start.double()
    second_moment = torch.zeros_like(base)
    largest, weight_sum, history = 0.0, 0.0, []
    for step, rate in enumerate(rates, start=1):
        gradient = gradient_of(point)
        second_moment = decay * second_moment + (1.0 - decay) * gradient**2
        rate = rate * math.sqrt(1.0 - decay**step)
        largest = max(largest, rate)
        weight_sum += largest**2
        share = largest**2 / weight_sum
        base = base - rate * (gradient / (second_moment.sqrt() + epsilon) + weight_decay * point)
        average = (1.0 - share) * average + share * base
        point = (1.0 - momentum) * base + momentum * average
        history.append((point, average))
    return history


def test_the_sequences_follow_the_papers_recurrences():
    """On a quadratic with a changing learning rate (a warm-up, then a fall): the gradient
    point y and the average x after every step equal the recurrences written out."""
    torch.manual_seed(0)
    start, target = torch.randn(7), torch.randn(7)
    rates = [0.01, 0.03, 0.05, 0.05, 0.02, 0.04]
    parameter = torch.nn.Parameter(start.clone())
    optimiser = ScheduleFreeAdamW([parameter], **settings())
    group = optimiser.param_groups[0]
    expected = reference(
        start,
        lambda point: 2.0 * (point - target.double()),
        rates,
        group["momentum"],
        group["second_moment_decay"],
        group["eps"],
        group["weight_decay"],
    )
    for rate, (point, average) in zip(rates, expected, strict=True):
        optimiser.train()
        group["lr"] = rate
        parameter.grad = 2.0 * (parameter.detach() - target)
        optimiser.step()
        assert torch.allclose(parameter.detach().double(), point, atol=1e-5)
        optimiser.eval()
        assert torch.allclose(parameter.detach().double(), average, atol=1e-5)
    assert group["steps"] == len(rates)


def test_train_and_eval_swap_the_gradient_point_and_the_average():
    """Before any step both are the starting weights; after steps eval holds the average
    exactly, train the interpolation, and each is idempotent."""
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    optimiser = ScheduleFreeAdamW([parameter], **settings())
    start = parameter.detach().clone()
    optimiser.train()
    assert torch.equal(parameter.detach(), start)
    for _ in range(3):
        parameter.grad = parameter.detach().sign()
        optimiser.step()
    state = optimiser.state[parameter]
    momentum = optimiser.param_groups[0]["momentum"]
    point = (1.0 - momentum) * state["base"] + momentum * state["average"]
    assert not torch.equal(state["base"], state["average"])
    for _ in range(2):
        optimiser.eval()
        assert torch.equal(parameter.detach(), state["average"])
    for _ in range(2):
        optimiser.train()
        assert torch.allclose(parameter.detach(), point, atol=1e-6)


def test_a_step_outside_train_and_a_bad_momentum_are_refused():
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimiser = ScheduleFreeAdamW([parameter], **settings())
    parameter.grad = torch.ones(2)
    with pytest.raises(RuntimeError):
        optimiser.step()
    with pytest.raises(ValueError):
        ScheduleFreeAdamW([parameter], **settings(momentum=1.0))


def test_found_inf_skips_the_step_whole():
    parameter = torch.nn.Parameter(torch.ones(3))
    optimiser = ScheduleFreeAdamW([parameter], **settings())
    optimiser.train()
    parameter.grad = torch.full((3,), float("nan"))
    optimiser.found_inf = torch.ones(())
    optimiser.step()
    group = optimiser.param_groups[0]
    assert group["steps"] == 0 and group["weight_sum"] == 0.0
    assert torch.equal(parameter.detach(), torch.ones(3))
    assert not optimiser.state[parameter]["second_moment"].any()
    optimiser.found_inf = torch.zeros(())
    parameter.grad = torch.ones(3)
    optimiser.step()
    assert group["steps"] == 1 and torch.isfinite(parameter).all()


def test_the_state_dict_continues_the_same_steps():
    """A second optimiser loaded with the first's state (and the same weights) takes the
    same next steps: the state holds the sequences and the group's tallies."""
    torch.manual_seed(1)
    gradients = torch.randn(6, 5)
    first = torch.nn.Parameter(torch.randn(5))
    optimiser = ScheduleFreeAdamW([first], **settings())
    optimiser.train()
    for gradient in gradients[:3]:
        first.grad = gradient.clone()
        optimiser.step()
    optimiser.eval()
    second = torch.nn.Parameter(first.detach().clone())
    resumed = ScheduleFreeAdamW([second], **settings())
    resumed.load_state_dict(copy.deepcopy(optimiser.state_dict()))
    for one, parameter in ((optimiser, first), (resumed, second)):
        one.train()
        for gradient in gradients[3:]:
            parameter.grad = gradient.clone()
            one.step()
        one.eval()
    assert torch.equal(first.detach(), second.detach())


# ------------------------------------------------------------------ in the learner


def rollout_of(ticks: int = 8, **overrides):
    overrides = dict(optimiser="schedule_free_adamw", weight_decay=0.01) | overrides
    config, game_config, policy, opponent, state, carry, generator = small(**overrides)
    rollout = collect(config, game_config, policy, opponent, state, carry, ticks, generator)
    return config, policy, rollout, generator


def test_make_optimiser_builds_it_from_the_config():
    config, policy, _, _ = rollout_of(1)
    optimiser = make_optimiser(config, policy)
    assert isinstance(optimiser, ScheduleFreeAdamW)
    group = optimiser.param_groups[0]
    assert group["momentum"] == config.schedule_free_momentum
    assert group["weight_decay"] == config.weight_decay and group["eps"] == config.adam_epsilon
    assert group["second_moment_decay"] == torch.optim.Adam([torch.zeros(1)]).defaults["betas"][1]
    assert isinstance(make_optimiser(LearnConfig(), policy), torch.optim.Adam)
    with pytest.raises(ValueError):
        make_optimiser(dataclasses.replace(config, optimiser="sgd"), policy)


def test_an_update_leaves_the_policy_on_the_average_and_steps_every_minibatch():
    config, policy, rollout, generator = rollout_of(epochs=2)
    optimiser = make_optimiser(config, policy)
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    metrics = update(config, policy, optimiser, rollout, cloning=True, generator=generator)
    group = optimiser.param_groups[0]
    assert metrics["adam_steps"] == group["steps"] == config.epochs * config.minibatches
    assert metrics["skipped_steps"] == 0 and not group["training"]
    moved = False
    for parameter, old in zip(policy.parameters(), before, strict=True):
        state = optimiser.state[parameter]
        assert torch.equal(parameter.detach(), state["average"])
        moved |= not torch.equal(parameter.detach(), old)
    assert moved and metrics["optimiser/update_ratio/blocks"] > 0


def test_non_finite_steps_are_skipped_and_counted():
    config, policy, rollout, generator = rollout_of()
    broken = dataclasses.replace(config, value_coefficient=float("nan"))
    optimiser = make_optimiser(broken, policy)
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    metrics = update(broken, policy, optimiser, rollout, generator=generator)
    assert metrics["skipped_steps"] == metrics["adam_steps"] == config.minibatches * config.epochs
    assert all(torch.equal(old, new) for old, new in zip(before, policy.parameters(), strict=True))
    assert optimiser.param_groups[0]["steps"] == 0


def test_cloning_updates_lower_the_teacher_loss():
    """Repeated BC updates on one rollout: the teacher's cross-entropy, measured on the
    averaged weights' gradient point, falls."""
    config, policy, rollout, generator = rollout_of(learning_rate=1e-3)
    optimiser = make_optimiser(config, policy)
    losses = [
        update(config, policy, optimiser, rollout, cloning=True, generator=generator)["bc"]
        for _ in range(6)
    ]
    assert losses[-1] < losses[0]


def test_a_rollout_acting_at_the_gradient_point_starts_the_ratio_at_one():
    """lean.train's convention: the rollout acts with y (optimiser.train()), the point the
    update's first gradient is taken at, so the first minibatch's ratio is 1 within rounding
    (kl_first 0); a rollout acting with the average x after a step starts off it."""
    overrides = dict(optimiser="schedule_free_adamw", learning_rate=1e-3)
    config, game_config, policy, opponent, state, carry, generator = small(**overrides)
    optimiser = make_optimiser(config, policy)
    rollout = collect(config, game_config, policy, opponent, state, carry, 8, generator)
    update(config, policy, optimiser, rollout, generator=generator)
    first_kl = {}
    for acting in ("gradient point", "average"):
        if acting == "gradient point":
            optimiser.train()
        again = collect(
            config,
            game_config,
            policy,
            opponent,
            rollout.state,
            rollout.carry,
            8,
            torch.Generator().manual_seed(3),
        )
        optimiser.eval()
        twin = copy.deepcopy(policy)
        twin_optimiser = make_optimiser(config, twin)
        twin_optimiser.load_state_dict(optimiser.state_dict())
        metrics = update(config, twin, twin_optimiser, again, generator=torch.Generator())
        first_kl[acting] = metrics["policy/kl_first"]
    assert abs(first_kl["gradient point"]) < 1e-6
    assert first_kl["average"] > 1e-6
