"""Data-parallel checks, run by torchrun on the CPU (gloo; test_parallel.py launches it):

    torchrun --standalone --nproc_per_node 2 -m lean.learn.tests.parallel_check

Every process collects the same small rollout (the same seeds) and takes its share of the
seats. `summed gradients`: the gradients summed over the processes are the same on every
process and equal to the sum of each process's. `whole batch`: updates on the shares
(lean.learn.training.update with `parallel`) give the weights and the measures of the same
updates on the whole rollout in one process (one minibatch per epoch, so both see the same
views per step; to rounding). `same weights`: with several minibatches, every process holds
the same weights and optimiser state after several updates. Exits non-zero on a failure."""

import copy
import dataclasses

import torch
import torch.distributed as distributed

from lean.contract import SEAT_AXIS, Obs
from lean.learn import Rollout, RolloutStore, collect, make_optimiser, update
from lean.learn.parallel import start
from lean.learn.tests.setting import small

TICKS = 8
ENVIRONMENTS = 4


def share(rollout: Rollout, rank: int, processes: int) -> Rollout:
    """Rank `rank`'s seats of `rollout` (contiguous, equal parts), the deal table whole."""
    seats = rollout.done.shape[1]
    part = slice(rank * seats // processes, (rank + 1) * seats // processes)
    ticked = {
        name: None if getattr(rollout, name) is None else getattr(rollout, name)[:, part]
        for name in Rollout.TICK_FIELDS
    }
    observation = Obs(
        **{
            field.name: getattr(rollout.observation, field.name)[:, part]
            for field in dataclasses.fields(Obs)
        }
    )
    carry = rollout.initial_carry.movedim(SEAT_AXIS, 0)[part].movedim(0, SEAT_AXIS)
    return dataclasses.replace(
        rollout,
        observation=observation,
        **ticked,
        hit_label=rollout.hit_label[:, part],
        bootstrap_value=rollout.bootstrap_value[part],
        seat_environment=rollout.seat_environment[part],
        seat_team=rollout.seat_team[part],
        self_play=rollout.self_play[part],
        initial_carry=carry.contiguous(),
    )


def gathered(tensor: torch.Tensor, processes: int) -> list[torch.Tensor]:
    parts = [torch.empty_like(tensor) for _ in range(processes)]
    distributed.all_gather(parts, tensor.contiguous())
    return parts


def flat_parameters(policy) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in policy.parameters()])


def flat_optimiser(optimiser) -> torch.Tensor:
    return torch.cat(
        [
            value.detach().reshape(-1).float()
            for state in optimiser.state.values()
            for value in state.values()
        ]
    )


def report(parallel, name: str) -> None:
    if parallel.main:
        print(f"parallel_check {name}: ok", flush=True)


def check_summed_gradients(parallel) -> None:
    torch.manual_seed(100 + parallel.rank)
    parameters = [torch.zeros(3, 4), torch.zeros(5), torch.zeros(2, dtype=torch.float64)]
    gradients = [torch.randn(3, 4), None, torch.randn(2, dtype=torch.float64)]
    own = [None if gradient is None else gradient.clone() for gradient in gradients]
    summed = parallel.sum_gradients(gradients, parameters)
    for index, gradient in enumerate(summed):
        assert (
            gradient.shape == parameters[index].shape and gradient.dtype == parameters[index].dtype
        )
        everyone = gathered(gradient, parallel.processes)
        assert all(torch.equal(everyone[0], other) for other in everyone[1:]), index
        mine = torch.zeros_like(parameters[index]) if own[index] is None else own[index]
        expected = torch.stack(gathered(mine, parallel.processes)).sum(0)
        assert torch.allclose(gradient, expected, rtol=1e-6, atol=1e-7), index
    report(parallel, "summed gradients")


def rollouts(**overrides):
    """(config, policy, the whole rollout): the same on every process."""
    config, game_config, policy, opponent, state, carry, generator = small(
        ENVIRONMENTS, seed=3, **overrides
    )
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    return config, policy, rollout


def check_whole_batch(parallel) -> None:
    config, policy, rollout = rollouts(minibatches=1, epochs=2)
    reference_policy, parallel_policy = copy.deepcopy(policy), copy.deepcopy(policy)
    reference_optimiser = make_optimiser(config, reference_policy)
    parallel_optimiser = make_optimiser(config, parallel_policy)
    whole = RolloutStore.of(rollout)
    part = RolloutStore.of(share(rollout, parallel.rank, parallel.processes))
    for step in range(2):
        options = dict(teacher_weight=0.5, step_index=step * config.epochs)
        reference = update(
            config,
            reference_policy,
            reference_optimiser,
            whole,
            generator=torch.Generator().manual_seed(step),
            **options,
        )
        shared = update(
            config,
            parallel_policy,
            parallel_optimiser,
            part,
            generator=torch.Generator().manual_seed(1000 * parallel.rank + step),
            parallel=parallel,
            **options,
        )
        for name in ("loss", "surrogate", "value", "bc", "entropy", "next_state", "hit"):
            assert abs(reference[name] - shared[name]) <= 1e-4 * (1 + abs(reference[name])), (
                name,
                reference[name],
                shared[name],
            )
        for name in ("gradient_norm", "advantage_std", "adam_steps"):
            assert abs(reference[name] - shared[name]) <= 1e-4 * (1 + abs(reference[name])), (
                name,
                reference[name],
                shared[name],
            )
    mine = flat_parameters(parallel_policy)
    everyone = gathered(mine, parallel.processes)
    assert all(torch.equal(everyone[0], other) for other in everyone[1:])
    expected = flat_parameters(reference_policy)
    initial = flat_parameters(policy)
    moved = (expected - initial).abs().max()
    error = (mine - expected).abs().max()
    assert moved > 0 and error <= 1e-3 * moved, (float(error), float(moved))
    if parallel.main:
        print(
            f"parallel_check whole batch: largest weight difference {float(error):.3g} "
            f"(largest move {float(moved):.3g})",
            flush=True,
        )
    report(parallel, "whole batch")


def check_same_weights(parallel) -> None:
    config, policy, rollout = rollouts(minibatches=2, epochs=2)
    optimiser = make_optimiser(config, policy)
    part = RolloutStore.of(share(rollout, parallel.rank, parallel.processes))
    generator = torch.Generator().manual_seed(77 + parallel.rank)
    steps = 0
    for _ in range(3):
        metrics = update(
            config,
            policy,
            optimiser,
            part,
            generator=generator,
            step_index=steps,
            parallel=parallel,
        )
        steps += metrics["adam_steps"]
    assert steps == 3 * config.epochs * config.minibatches
    for flat in (flat_parameters(policy), flat_optimiser(optimiser)):
        everyone = gathered(flat, parallel.processes)
        assert all(torch.equal(everyone[0], other) for other in everyone[1:])
    report(parallel, "same weights")


def main() -> None:
    parallel, _ = start("cpu")
    assert parallel is not None, "run under torchrun with 2 or more processes"
    try:
        check_summed_gradients(parallel)
        check_whole_batch(parallel)
        check_same_weights(parallel)
    finally:
        parallel.finish()


if __name__ == "__main__":
    main()
