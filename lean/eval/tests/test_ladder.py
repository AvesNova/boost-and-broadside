import dataclasses
import math

import pytest
import torch

from lean import game, model, scripted
from lean.contract import FIRES, POWERS, STICKS
from lean.eval import Evaluator, Queue, ScriptedAgent, Store, crossover, play, runner
from lean.eval.ladder import Ladder, write_table
from lean.eval.rating import (
    ELO_PER_NAT,
    bradley_terry,
    bradley_terry_fit,
    break_even,
    plan_pairings,
)
from lean.eval.runner import RANDOM, SCRIPTED
from lean.eval.store import RandomAgent
from lean.scripted.parameters import vector

GAME = game.GameConfig(clock_ticks=20)  # short games


def test_batched_moves_match_one_call_per_network():
    """The batched call (stacked weights, vmap) gives every seat the carry its own network's
    step gives, as one call per network does; scripted, random and idle seats are untouched."""
    from lean.model.agent import network as as_network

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


def test_plan_prefers_near_rated_pairings_and_stops_at_the_target():
    # Agent 0 the anchor; agents 1 and 2 near each other, agent 3 far below; agent 2's
    # error large. A game between 1 and 2 (p near one half) informs more than one with 3.
    rating = torch.tensor([0.0, 0.2, 0.3, -4.0], dtype=torch.float64)
    covariance = torch.diag(torch.tensor([0.0, 0.01, 0.5, 0.01], dtype=torch.float64))
    pairs = [(1, 2), (2, 3)]
    added = plan_pairings(rating, covariance, pairs, 0.02, 64, lot=8)
    assert added[0] > added[1]
    assert plan_pairings(rating, covariance * 0.0, pairs, 0.02, 64) == [0, 0]


def test_break_even_recovers_a_known_ratio():
    # A beats B evenly at 1.5 B ships per A ship: score = sigmoid(-3 (x - ln 1.5)).
    rows = []
    for size_a, size_b in [(4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8)]:
        x = math.log(size_b / size_a)
        rows.append((size_a, size_b, 4000, 4000 / (1 + math.exp(3 * (x - math.log(1.5))))))
    fit = break_even(rows)
    assert math.isclose(fit["ratio"], 1.5, rel_tol=1e-4)
    assert fit["low"] < 1.5 < fit["high"]


def test_crossover_counts_a_draw_as_half_a_win():
    # Every game drawn at parity and below: a score of one half beats the scripted size.
    report = crossover(lambda wanted: [(g / 2 if s <= n else 0, g) for n, s, g in wanted], [4], 8)
    assert report["sizes"][4]["beats_up_to"] == 4


def test_ladder_plays_to_the_target_and_writes_its_table(tmp_path):
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    other = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    ladder = Ladder(
        evaluator, [RandomAgent(), other, ScriptedAgent.of()], 2, target_elo=400.0, lot=4
    )
    assert ladder.members[0] == ScriptedAgent.of()  # the anchor first, wherever it was given
    rows = ladder.run(budget=400)
    assert {row.agent for row in rows} == {ScriptedAgent.of(), other, RandomAgent()}
    assert ladder.played > 0
    assert store.total_games() == ladder.played
    anchor = next(row for row in rows if row.agent == ScriptedAgent.of())
    assert anchor.rating == 1000.0 and anchor.error == 0.0
    # The stored games count from the start: a second ladder on the store plays none.
    again = Ladder(evaluator, [other, RandomAgent()], 2, target_elo=400.0, lot=4)
    assert again.stored == ladder.played
    if all(row.error <= 400.0 for row in rows):
        again.run(budget=400)
        assert again.played == 0
    write_table(tmp_path / "ladder.csv", 2, rows)
    assert (tmp_path / "ladder.csv").read_text().count("\n") == 4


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


def test_a_member_that_never_scores_is_unbounded_and_takes_no_more_games(tmp_path):
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    other = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    ladder = Ladder(evaluator, [other, RandomAgent()], 2, settle_games=8)
    anchor, second, lowest = 0, 1, 2
    ladder.games[anchor, lowest] = 16  # the random agent lost all 16 games
    ladder.games[anchor, second], ladder.score[anchor, second] = 40, 20
    assert ladder.unbounded().tolist() == [False, False, True]
    planned = ladder.plan(64, torch.zeros(3, 3, dtype=torch.float64))
    assert planned and all(lowest not in (a, b) for a, b, _ in planned)
    assert any(row.unbounded for row in ladder.table())


def test_ladder_rates_networks_of_different_architectures(tmp_path):
    """Review C7: a default network and a GRU network in one ladder: both play and are rated."""
    from lean.eval import NetworkAgent
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    nets = []
    for index, config in enumerate([model.ModelConfig(), model.ModelConfig(recurrence="gru")]):
        policy = model.Policy(config)
        path = tmp_path / f"net{index}.pt"
        save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
        nets.append(NetworkAgent(str(path), "live"))
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    ladder = Ladder(evaluator, [ScriptedAgent.of(), *nets], 1, target_elo=400.0, lot=4)
    rows = ladder.run(budget=48)
    assert {row.agent for row in rows} == {ScriptedAgent.of(), *nets}
    assert ladder.played > 0 and store.total_games() == ladder.played


def test_evaluator_round_scores_a_draw_as_half_a_win():
    """Review C11: the crossover's evaluator round scores wins plus half the draws, so an
    all-drawn match at parity reaches one half and the walk counts it as beaten."""
    from lean.eval.matches import evaluator_round

    class Drawing:
        def ensure(self, requests):
            return [{"wins": 0, "draws": games, "losses": 0, "games": games}
                    for _, _, _, games in requests]  # fmt: skip

    play_round = evaluator_round(Drawing(), object(), ScriptedAgent.of())
    assert play_round([(4, 4, 8), (4, 5, 6)]) == [(4.0, 8), (3.0, 6)]
    report = crossover(play_round, [4], 8, spread=1)
    assert report["sizes"][4]["beats_up_to"] >= 4
    assert all(match["score_rate"] == 0.5 for match in report["sizes"][4]["matches"].values())
