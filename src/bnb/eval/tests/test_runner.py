import dataclasses
import math

import pytest
import torch

from bnb import game, model, scripted
from bnb.contract import FIRES, POWERS, STICKS
from bnb.eval import Evaluator, Queue, ScriptedAgent, Store, play, runner
from bnb.eval.rating import (
    ELO_PER_NAT,
    bradley_terry,
    bradley_terry_fit,
)
from bnb.eval.runner import RANDOM, SCRIPTED
from bnb.eval.store import RandomAgent
from bnb.scripted.parameters import vector

GAME = game.GameConfig(clock_ticks=20)  # short games


def test_batched_moves_match_one_call_per_network():
    """The batched call (stacked weights, vmap) gives every seat the carry its own network's
    step gives, as one call per network does; scripted, random and idle seats are untouched."""
    from bnb.model.agent import network as as_network

    torch.manual_seed(0)
    policies = [model.Policy(model.ModelConfig()).eval() for _ in range(3)]
    envs = 4
    state = game.reset(GAME, envs, torch.tensor([[2, 1]] * envs), None, "cpu")
    ships = state.exists.shape[1]
    queue = Queue(
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([0, 1, 1, 0]),
        torch.tensor([2, 1, 2, 1]),
        torch.tensor([1, 2, 1, 2]),
        torch.tensor([0, 2, SCRIPTED, 1]),
        torch.tensor([1, RANDOM, 0, 2]),
    )
    state = dataclasses.replace(state, tick=torch.tensor([5, 0, 5, 5]))
    carry = torch.randn_like(policies[0].initial_carry(2 * envs + 1, ships, "cpu"))
    offset = torch.randn(2 * envs, 2)
    slots = runner.Slots(
        torch.tensor([0, 1, 2, -1]), carry, torch.full((2 * envs + 1, ships, 3), 7), offset,
        torch.zeros(envs, 2, len(runner.style_counters.SUMS)),
    )  # fmt: skip
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    decision = runner.decide(GAME, state, slots, queue, table, True)
    networks = [as_network(policy, False) for policy in policies]
    one_carry, one_action = carry.clone(), slots.seat_action.clone()
    for index, network_ in enumerate(networks):
        runner.seat_moves(
            network_, torch.tensor(index), torch.arange(3), decision, one_carry, offset,
            one_action,
        )  # fmt: skip
    stack = runner.stack_networks(networks, [0, 1, 2], 3)
    batch_carry, batch_action = carry.clone(), slots.seat_action.clone()
    runner.batched_moves(stack, torch.arange(3), decision, batch_carry, offset, batch_action)
    seats = 2 * envs
    torch.testing.assert_close(batch_carry[:, :seats], one_carry[:, :seats], atol=1e-4, rtol=1e-4)
    untouched = decision.seat_net < 0
    assert torch.equal(batch_carry[:, :seats][:, untouched], carry[:, :seats][:, untouched])
    assert (batch_action[:seats][untouched] == 7).all()
    assert ((batch_action[:seats][~untouched] >= 0) & (batch_action[:seats][~untouched] < 7)).all()


def test_random_seats_play_and_margins_are_recorded(tmp_path):
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    evaluator.ensure([(RandomAgent(), ScriptedAgent.of(), (2, 2), 6)])
    rows = store.connection.execute("SELECT agent_a, margin FROM games").fetchall()
    assert len(rows) == 6 and {row[0] for row in rows} == {RandomAgent().id}
    assert all(row[1] is not None and -1.0 <= row[1] <= 1.0 for row in rows)
    assert isinstance(store.agent(RandomAgent().id), RandomAgent)


def test_random_actions_cover_the_joint_action():
    state = game.reset(GAME, 64, torch.tensor([[2, 2]] * 64), None, "cpu")
    queue = Queue(*[torch.zeros(64, dtype=torch.long)] * 5, torch.full((64,), RANDOM))
    slots = runner.Slots(torch.arange(64), None, None, torch.zeros(128, 2), None)
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    decision = runner.decide(GAME, state, slots, queue, table, True)
    seat_a = decision.seat_a & state.exists
    for column, choices in enumerate((STICKS, POWERS, FIRES)):
        assert set(decision.action[..., column][seat_a].tolist()) == set(range(choices))


@pytest.mark.slow
def test_refill_appends_games_and_reports_each_once():
    table = torch.tensor([vector(scripted.ScriptedConfig())] * 2)
    zeros = torch.zeros(6, dtype=torch.long)

    def games(count):
        zeros = torch.zeros(count, dtype=torch.long)
        return Queue(zeros, zeros + 1, torch.arange(count) % 2, zeros + 2, zeros + 2)

    reported, calls = [], []

    def refill(records):
        reported.extend(records.index.tolist())
        calls.append(len(records.index))
        if len(calls) <= 3:
            return games(5)
        return None

    outcome = play(
        GAME, Queue(zeros, zeros + 1, torch.arange(6) % 2, zeros + 2, zeros + 2), table, envs=4,
        segment=8, refill=refill, minimum_envs=4,
    )  # fmt: skip
    assert len(outcome.result) == 6 + 15 and (outcome.result >= 0).all()
    assert len(reported) == len(set(reported))
    assert ((outcome.margin >= -1) & (outcome.margin <= 1)).all()


def test_bradley_terry_fit_and_the_elo_errors_agree():
    results = [(0, 1, 40, 25.0), (1, 2, 40, 22.0), (0, 2, 20, 14.0)]
    rating, covariance = bradley_terry_fit(results, 3)
    ratings, errors = bradley_terry(results, 3)
    assert rating[0] == 0 and covariance[0].abs().sum() == 0
    assert math.isclose(ratings[1], 1000 + float(rating[1]) * ELO_PER_NAT)
    assert math.isclose(errors[2], math.sqrt(float(covariance[2, 2])) * ELO_PER_NAT)


def test_batched_calls_take_power_of_two_widths():
    """The batched call runs the whole stack on W rows, W a power of two (a few static
    graphs), however unequally the networks are played; every game is played whole."""
    torch.manual_seed(0)
    policies = [model.Policy(model.ModelConfig()).eval() for _ in range(3)]
    games = 16
    net_a = torch.zeros(games, dtype=torch.long)  # network 0 in every game
    net_b = torch.tensor([1] * 14 + [2] * 2)
    zeros = torch.zeros(games, dtype=torch.long)
    queue = Queue(zeros, zeros, torch.arange(games) % 2, zeros + 1, zeros + 1, net_a, net_b)
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    calls = []
    real = runner.batched_moves

    def counting(stack, positions, *rest):
        calls.append((next(iter(stack.parameters.values())).shape[0], positions.shape[0]))
        return real(stack, positions, *rest)

    runner_eager = runner.eager

    def eager():
        functions = runner_eager()
        functions["batched_moves"] = counting
        return functions

    import pytest

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "eager", eager)
        outcome = play(
            GAME, queue, table, policies, bf16=[False] * 3, envs=8, segment=8, minimum_envs=8,
            batched=True,
        )  # fmt: skip
    assert (outcome.result >= 0).all()
    assert calls and all(count == 3 and width & (width - 1) == 0 for count, width in calls)
