"""Invariants of the GRU recurrence (ModelConfig.recurrence "gru"). Each test names the
assumption it guards."""

import pytest
import torch
from torch.func import functional_call, vmap

from bnb.contract import Obs
from bnb.model import ModelConfig, Policy, parameter_counts
from bnb.model.agent import split_weights, stepper_weights, template
from bnb.model.gru import gru
from bnb.model.tests.test_model import make_obs, make_policy, step_all, to_device


def reference_gru(projection, weight, bias, initial, fresh, keep):
    """torch's GRU cell per tick (input weights the identity, so its input rows are the
    projection) with the carry zeroed by the masks."""
    identity = torch.eye(projection.shape[-1], dtype=projection.dtype)
    states, state = [], initial
    for tick in range(projection.shape[0]):
        new = torch._VF.gru_cell(
            projection[tick], fresh[tick] * state, identity, weight, None, bias
        )
        state = keep[tick] * new
        states.append(state)
    return torch.stack(states)


@pytest.mark.parametrize("ticks", [1, 2, 5, 33])
def test_gru_equals_the_cell_loop_with_its_gradients(ticks):
    """Catches an error in the sequence operator's forward or hand-written backward: values
    and every gradient against autograd through the plain per-tick formula in float64, with
    resets inside the sequence and at tick 0 and rows masked mid-sequence."""
    generator = torch.Generator().manual_seed(0)
    rows, width = 6, 8
    projection = torch.randn(ticks, rows, 3 * width, generator=generator)
    weight = torch.randn(3 * width, width, generator=generator) * 0.5
    bias = torch.randn(3 * width, generator=generator) * 0.5
    initial = torch.randn(rows, width, generator=generator)
    fresh = torch.ones(ticks, rows, 1)
    fresh[0, 1] = 0.0
    fresh[ticks // 2, 2] = 0.0
    keep = (torch.rand(ticks, rows, 1, generator=generator) > 0.2).float()
    leaves = (projection, weight, bias, initial)
    inputs = [tensor.clone().requires_grad_() for tensor in leaves]
    references = [tensor.double().requires_grad_() for tensor in leaves]
    states, last = gru(*inputs, fresh, keep)
    expected = reference_gru(*references, fresh.double(), keep.double())
    assert states.dtype == torch.float32 and torch.equal(last, states[-1])
    assert torch.allclose(states.double(), expected, atol=1e-5)
    output_weight = torch.randn(states.shape, generator=generator)
    grads = torch.autograd.grad((states * output_weight).sum() + 2.0 * last.sum(), inputs)
    wanted = torch.autograd.grad(
        (expected * output_weight.double()).sum() + 2.0 * expected[-1].sum(), references
    )
    for name, grad, reference in zip(("input", "weight", "bias", "initial"), grads, wanted):
        assert torch.allclose(grad.double(), reference, rtol=1e-4, atol=1e-4), name


@pytest.mark.gpu
@pytest.mark.slow
def test_gru_compiles_as_one_node_forward_and_backward(device):
    """The sequence operator in a fullgraph compile (static and dynamic) equals eager, forward
    and gradients."""
    generator = torch.Generator().manual_seed(1)
    ticks, rows, width = 7, 4, 8
    weight = torch.randn(3 * width, width, generator=generator).to(device)
    weight = (weight * 0.5).requires_grad_()
    bias = torch.zeros(3 * width, requires_grad=True, device=device)
    projection = torch.randn(ticks, rows, 3 * width, generator=generator).to(device)
    initial = torch.randn(rows, width, generator=generator).to(device)
    fresh, keep = torch.ones(2, ticks, rows, 1, device=device)
    fresh[3, 0] = 0.0

    def run(function):
        states = function(projection * 2.0, weight, bias, initial, fresh, keep)
        (states.square().sum()).backward()
        result = states.detach(), weight.grad.clone()
        weight.grad = bias.grad = None
        return result

    eager = run(lambda *a: gru(*a)[0])
    for dynamic in (False, True):
        torch._dynamo.reset()
        compiled = run(torch.compile(lambda *a: gru(*a)[0], dynamic=dynamic, fullgraph=True))
        for got, wanted in zip(compiled, eager, strict=True):
            assert torch.allclose(got, wanted, atol=1e-5)


def test_sequence_equals_repeated_steps_with_a_narrower_state():
    """Catches a carry or projection sized by width instead of state_width: the GRU at
    recurrent_width 40 (width 128) runs its sequence equal to its steps."""
    ticks, envs, slots = 6, 2, 3
    policy = make_policy(recurrence="gru", recurrent_width=40)
    obs = make_obs((ticks, envs), slots)
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[2, 1] = True
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    assert carry.shape[-1] == 40
    with torch.no_grad():
        logits, _, _, _, final = policy.sequence(obs, carry, reset)[:5]
        outputs, stepped = step_all(policy, obs, carry, reset)
    for tick, (step_logits, _) in enumerate(outputs):
        live = obs.key_mask[tick]
        assert torch.allclose(step_logits[live], logits[tick][live], atol=1e-4)
    assert torch.allclose(stepped, final, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.slow
def test_vmap_over_stacked_weights_equals_each_network(device):
    """The league runs S networks' steps in one torch.func.vmap over their stacked weights
    (bnb.learn.rollout.league_networks): with the GRU each slot's output and carry equal
    that network's own step, eager and compiled."""
    torch.manual_seed(0)
    config = ModelConfig(recurrence="gru")
    policies = [Policy(config).eval().to(device) for _ in range(3)]
    envs, slots = 2, 4
    shell = template(policies[0])
    weights = [split_weights(shell, stepper_weights(policy)) for policy in policies]
    parameters = {name: torch.stack([w[0][name] for w in weights]) for name in weights[0][0]}
    buffers = {name: torch.stack([w[1][name] for w in weights]) for name in weights[0][1]}
    observations = [to_device(make_obs((envs,), slots, seed=seed), device) for seed in range(3)]
    stacked_view = {
        name: torch.stack([getattr(obs, name) for obs in observations])
        for name in vars(observations[0])
    }
    carries = torch.randn(3, *policies[0].initial_carry(envs, slots, "cpu").shape).to(device)
    offsets = torch.randn(3, envs, 2).to(device) * 100.0
    resets = torch.tensor([[True, False], [False, False], [False, True]], device=device)

    def one_slot(slot_parameters, slot_buffers, view, carry, offset, reset):
        return functional_call(
            shell, (slot_parameters, slot_buffers), (Obs(**view), carry, offset, reset)
        )

    batched = vmap(one_slot)
    with torch.no_grad():
        logits, _, new_carry = batched(parameters, buffers, stacked_view, carries, offsets, resets)
        compiled_logits, _, compiled_carry = torch.compile(batched, fullgraph=True)(
            parameters, buffers, stacked_view, carries, offsets, resets
        )
        for slot, policy in enumerate(policies):
            own_logits, _, own_carry = policy.step(
                observations[slot], carries[slot], offsets[slot], resets[slot]
            )
            live = observations[slot].key_mask
            # float32 rounding of the batched matmuls: 2.6e-5 on the carry's newest buffer row
            # (the RG-LRU's 8.8e-6), the state's 3.5e-7.
            assert torch.allclose(logits[slot][live], own_logits[live], atol=1e-5)
            assert torch.allclose(new_carry[slot], own_carry, rtol=1e-4, atol=1e-4)
            assert torch.allclose(compiled_logits[slot][live], own_logits[live], atol=1e-4)
            assert torch.allclose(compiled_carry[slot], own_carry, atol=1e-4)


def test_parameter_counts_follow_the_recurrence():
    """The recurrent cells' counts: the RG-LRU's gates and decay 2 s^2 + 3 s per block, the
    GRU's two projections 6 s^2 + 6 s (s = state_width); everything else equal at equal
    widths."""
    rg_lru, gru_counts = (
        parameter_counts(ModelConfig()),
        parameter_counts(ModelConfig(recurrence="gru")),
    )
    state, blocks = ModelConfig().width, ModelConfig().blocks
    assert rg_lru["recurrent_cells"] == blocks * (2 * state * state + 3 * state)
    assert gru_counts["recurrent_cells"] == blocks * (6 * state * state + 6 * state)
    assert (
        rg_lru["total"] - rg_lru["recurrent_cells"]
        == gru_counts["total"] - gru_counts["recurrent_cells"]
    )
    with pytest.raises(ValueError):
        Policy(ModelConfig(recurrence="lstm"))


def test_a_masked_tick_cuts_the_gradient_to_the_carry():
    """The GRU's carry of a row masked at tick 0 gets no gradient (keep zeroes it), a live
    row's does."""
    policy = make_policy(recurrence="gru").train()
    ticks, envs, slots = 4, 2, 5
    obs = make_obs((ticks, envs), slots)
    obs.key_mask[0, 0, 1] = False  # a row masked at tick 0
    obs.key_mask[0, 1, 2] = True
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape).requires_grad_()
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    outputs = policy.sequence(obs, carry, reset)
    live = obs.key_mask
    (outputs.logits[live].square().sum() + outputs.carry.square().sum()).backward()
    ships = carry.grad[:, :, 1:]
    assert ships[:, ~live[0]].abs().max() == 0
    assert ships[:, live[0]].abs().sum() > 0


def test_bf16_autocast_sequence_equals_steps_and_keeps_a_float32_carry():
    """Under bf16 autocast the GRU's sequence (the operator) and its steps (plain operations)
    run the recurrence in float32 alike: their outputs agree to bf16 rounding of the
    projections and the carry stays float32."""
    ticks, envs, slots = 6, 2, 4
    policy = make_policy(recurrence="gru")
    obs = make_obs((ticks, envs), slots)
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[3, 0] = True
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits, _, _, _, final = policy.sequence(obs, carry, reset)[:5]
        outputs, stepped = step_all(policy, obs, carry, reset)
    assert final.dtype == torch.float32 and stepped.dtype == torch.float32
    for tick, (step_logits, _) in enumerate(outputs):
        live = obs.key_mask[tick]
        assert (step_logits[live].float() - logits[tick][live].float()).abs().max() < 0.08
    assert (stepped - final).abs().max() < 0.05
