"""The compiled training path (bnb.learn.compiled): it traces, and the compiled loss equals the
eager one. Every graph compiles, so the file runs on a GPU machine (conftest's `gpu`)."""

import copy
import dataclasses

import pytest
import torch

from bnb import game, model, scripted
from bnb.learn import (
    League,
    LearnConfig,
    Opponent,
    WeightAverages,
    collect,
    make_optimiser,
    start,
    update,
)
from bnb.learn.compiled import graphs
from bnb.learn.pool import DRAINING, EMA, FIRST_SNAPSHOT, SCRIPTED
from bnb.learn.rollout import (
    act,
    advance,
    draw_next_episodes,
    league_actions,
    league_networks,
    scripted_actions,
    scripted_moves,
    self_play_count,
)
from bnb.learn.tests.setting import add_snapshots, place

pytestmark = [pytest.mark.slow, pytest.mark.gpu]

# The model kinds the compiled path is checked with: the attention trunk (the default) and
# the feed-forward baselines (bnb.model.feedforward).
MODEL_SETTINGS = pytest.mark.parametrize(
    "model_settings",
    [{}, {"kind": "ffn", "width": 256}, {"kind": "simba", "width": 296}],
    ids=["attention", "ffn", "simba"],
)


@MODEL_SETTINGS
def test_compiled_collect_and_update_run_with_the_real_packages(model_settings, device):
    # Each model kind is its own run: fresh static graphs (a run compiles once for its sizes).
    graphs.cache_clear()
    torch._dynamo.reset()
    torch.manual_seed(0)
    generator = torch.Generator(device).manual_seed(0)
    config = LearnConfig(
        team_size_minimum=2,
        team_size_maximum=2,
        minibatches=2,
        epochs=1,
        league_capacity_factor=18.0,  # C = L (S = 18 slots): members placed by hand below
    )
    game_config = game.GameConfig()
    policy = model.Policy(model.ModelConfig(**model_settings)).to(device)
    league = League(config, device)
    opponent = Opponent(scripted.ScriptedConfig(), league)
    state, carry = start(config, game_config, policy, opponent, 8, generator)
    snapshot = model.Policy(model.ModelConfig(**model_settings)).to(device)
    add_snapshots(league, [policy, snapshot], carry.member, carry.slot)
    # A persona and networks (the EMA, snapshots): the routing and the per-row scripted call.
    carry = place(league, carry, [EMA, FIRST_SNAPSHOT, league.first_persona, FIRST_SNAPSHOT])
    for _ in range(2):  # the second rollout reuses the graphs
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, compiled=True
        )
        seats = 8 + self_play_count(config, 8)  # 8 environments and their self-play seats
        assert rollout.action.shape[:2] == (6, seats)
        state, carry = rollout.state, rollout.carry
        metrics = update(
            config,
            policy,
            make_optimiser(config, policy),
            rollout,
            generator=generator,
            compiled=True,
        )
        assert all(value == value for value in metrics.values())


def test_a_static_graph_refuses_to_compile_again():
    """compile_shapes "static" (training): the first call compiles, a call at a new size
    raises instead of recompiling."""
    from bnb.contract import compile_graph

    graph = compile_graph(lambda x: x * 2.0 + 1.0, "static")
    assert torch.equal(graph(torch.ones(3)), torch.full((3,), 3.0))
    assert torch.equal(graph(torch.zeros(3)), torch.ones(3))  # same size: no compile
    with pytest.raises(RuntimeError, match="recompile"):
        graph(torch.ones(4))


def test_compiled_loss_matches_eager(device):
    from bnb.learn import RolloutStore
    from bnb.learn.compiled import graphs
    from bnb.learn.training import LOSS_NAMES, minibatch_loss, target_pass

    torch.manual_seed(0)
    generator = torch.Generator(device).manual_seed(0)
    # float32 on a GPU too: the two losses are then equal to float32's rounding, not bf16's.
    config = LearnConfig(team_size_minimum=2, team_size_maximum=2, bf16=False)
    game_config = game.GameConfig()
    policy = model.Policy(model.ModelConfig()).to(device)
    opponent = Opponent(scripted.ScriptedConfig())
    state, carry = start(config, game_config, policy, opponent, 4, generator)
    rollout = collect(config, game_config, policy, opponent, state, carry, 6, generator)
    store = RolloutStore.of(rollout)
    index, _ = store.batch_index(torch.arange(store.views), store.views)
    target_pass(config, policy, store, index, None)
    (batch,) = list(store.batches(store.observation_names + LOSS_NAMES, index))
    views = batch["views"]
    observation, offset = store.observation(batch)
    arguments = (
        observation,
        batch["carry"],
        batch["reset"],
        offset,
        batch["action"],
        batch["log_probability"],
        store.advantage.index_select(1, views),
        store.target.index_select(1, views),
        batch["teacher"],
        batch["next_state"],
        batch["next_valid"],
        batch["hit_label"],
        None,
        torch.tensor([1.0, 0.003, 0.5], device=device),
        store.counts().index_select(0, views).sum(0),
    )
    twin = copy.deepcopy(policy)
    eager_loss, eager_measures = minibatch_loss(config, policy, *arguments)
    # Dynamic: the other tests here compile the same functions at other sizes.
    compiled_loss, compiled_measures = graphs("dynamic").minibatch_loss(config, twin, *arguments)
    assert torch.allclose(eager_loss, compiled_loss, rtol=1e-4, atol=1e-5)
    for name in eager_measures:
        assert torch.allclose(
            eager_measures[name], compiled_measures[name], rtol=1e-4, atol=1e-5
        ), name
    eager_loss.backward()
    compiled_loss.backward()
    for (name, eager), compiled_parameter in zip(
        policy.named_parameters(), twin.parameters(), strict=True
    ):
        if eager.grad is None:
            assert compiled_parameter.grad is None or not compiled_parameter.grad.any(), name
            continue
        assert torch.allclose(eager.grad, compiled_parameter.grad, rtol=1e-3, atol=1e-5), name


@MODEL_SETTINGS
def test_the_league_tick_compiles_fullgraph_so_it_never_reads_the_host(model_settings, device):
    """The routing (league_networks, every network slot in one batched call) and the tick's
    halves (act with the per-row scripted parameters; advance with the tallies and level 2's
    slot draws at re-deal) trace as single graphs: no graph break, so no host read in the
    tick path."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    config = LearnConfig(
        team_size_minimum=2,
        team_size_maximum=2,
        league_capacity_factor=11.25,
        compile_shapes="dynamic",  # compiled with dynamic=True below
    )
    game_config = game.GameConfig(training_spawn=True, clock_ticks=3)
    policy = model.Policy(model.ModelConfig(**model_settings)).to(device)
    league = League(config, device)
    opponent = Opponent(scripted.ScriptedConfig(), league)
    state, carry = start(config, game_config, policy, opponent, 8, torch.Generator(device))
    snapshot = model.Policy(model.ModelConfig(**model_settings)).to(device)
    add_snapshots(league, [policy, snapshot], carry.member, carry.slot)
    carry = place(league, carry, [league.first_persona, EMA, FIRST_SNAPSHOT, FIRST_SNAPSHOT + 1])
    league.prepare(4, carry.slot)
    assert league.width == 3  # ceil(11.25 * 4 / 18)
    slots = state.exists.shape[1]
    deals = draw_next_episodes(config, game_config, policy, opponent, 8, slots, None, device)
    carry = dataclasses.replace(carry, next_episodes=deals)
    graphs("dynamic")  # duck sizing off, as in a dynamic compile
    first_half = torch.compile(act, fullgraph=True, dynamic=True)
    routing = torch.compile(league_networks, fullgraph=True, dynamic=True)
    second_half = torch.compile(advance, fullgraph=True, dynamic=True)
    compiled_scripted = torch.compile(scripted_actions, fullgraph=True, dynamic=True)
    for _ in range(4):  # a game ends on the third tick: re-deals draw slots within capacity
        decision = first_half(config, game_config, policy, opponent, state, carry, None)
        scripted_action, _ = scripted_moves(
            config, opponent, state, carry, decision, True, None, compiled_scripted
        )
        league_move = league_actions(
            config, opponent, decision.views, carry, scripted_action, None, routing
        )
        state, carry, _ = second_half(
            config, game_config, policy, opponent, state, carry, decision, league_move, None
        )
    rows = torch.bincount(carry.slot, minlength=league.entries)
    assert (rows[: league.slot_count] <= league.capacity).all()


def test_the_league_tick_is_static_through_loads_unloads_and_duplicates(device):
    """Under the static compile (training's: a recompile raises), the tick's graphs (act,
    advance, the routing) compile once at RL's start, where the league opens with
    the EMA and the personas, and serve every later table unchanged: snapshots joining (loads
    into free slots), targets moving so that the EMA holds several slots and then closes them
    slots (duplicates), a snapshot dropped by retention (its slots drain), the network slots
    run growing and shrinking; the scripted agent's call (one graph for the league and the
    self-play environments) through the teacher switching off (only the league call left)."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    config = LearnConfig(
        team_size_minimum=2,
        team_size_maximum=2,
        league_capacity_factor=2.0,  # C = 2 of L = 8: a large share needs several slots
        snapshot_members=2,
        recent_snapshots=2,
    )
    game_config = game.GameConfig(training_spawn=True, clock_ticks=6)
    policy = model.Policy(model.ModelConfig()).to(device)
    averages = WeightAverages(policy, config)
    league = League(config, device)
    league.open(policy, averages)
    opponent = Opponent(scripted.ScriptedConfig(), league)
    state, carry = start(config, game_config, policy, opponent, 16, torch.Generator(device))
    from bnb.contract import compile_graph

    # Its own graphs: graphs() is per process.
    first_half, second_half = compile_graph(act, "static"), compile_graph(advance, "static")
    routing = compile_graph(league_networks, "static")
    scripted_call = compile_graph(scripted_actions, "static")
    slots = state.exists.shape[1]
    calls, duplicated, drained = [], False, False

    @torch.no_grad()  # as collect: the tick's carries never require grad
    def ticks(state, carry, count, teacher=True):
        league.prepare(8, carry.slot)
        calls.append(0 if league.table is None else len(league.table.slots))
        deals = draw_next_episodes(config, game_config, policy, opponent, 16, slots, None, device)
        carry = dataclasses.replace(carry, next_episodes=deals)
        for _ in range(count):
            decision = first_half(config, game_config, policy, opponent, state, carry, None)
            scripted_action, record = scripted_moves(
                config, opponent, state, carry, decision, teacher, None, scripted_call
            )
            assert (record is None) != teacher
            league_move = league_actions(
                config,
                opponent,
                decision.views,
                carry,
                scripted_action,
                None,
                routing,
            )
            state, carry, _ = second_half(
                config, game_config, policy, opponent, state, carry, decision, league_move, None
            )
        return state, carry

    state, carry = ticks(state, carry, 3)  # RL's first tick: the EMA plays, nothing more joins
    steps = list(league.schedule.points(league.schedule.steps[-1] * 4))[:5]
    for index, step in enumerate(steps):
        win = {SCRIPTED: 0.95, EMA: 0.95} if index % 2 else {EMA: 0.0}
        for member, rate in win.items():
            league.games[member], league.wins[member] = 50.0, 50.0 * rate
        member = league.after_update(policy, averages, step - 1, step, carry.member, carry.slot)
        carry = dataclasses.replace(carry, member=member)
        duplicated |= max(league.held()) >= 2 and any(
            league.held()[m] >= 2 for m in range(1, league.first_persona)
        )
        drained |= DRAINING in league.slot_state
        # A recompile here would raise; the teacher off from the third table on.
        state, carry = ticks(state, carry, 3, teacher=index < 2)
    assert duplicated and drained and league.taken == 5 and league.snapshots == 2
    assert len(set(calls)) > 1  # the network slots run changed from table to table
