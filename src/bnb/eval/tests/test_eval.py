import dataclasses
import math

import pytest
import torch

import bnb.eval.store as store_module
import bnb.eval.versions as versions_module
from bnb import game, model, scripted
from bnb.eval import (
    Evaluator,
    NetworkAgent,
    Queue,
    ScriptedAgent,
    SobolStream,
    Store,
    allocate,
    bradley_terry,
    crossover,
    play,
    runner,
    standard_error,
)
from bnb.eval.runner import A_WON, DRAW, NOT_PLAYED, SCRIPTED
from bnb.eval.store import conditions_of
from bnb.scripted.parameters import PARAMETERS, rows_of, vector

GAME = game.GameConfig(clock_ticks=20)  # short games


def stand_in(match):
    """A crossover round from a per-match rule (network size, scripted size, games) -> wins."""
    return lambda wanted: [(match(n, s, g), g) for n, s, g in wanted]


def test_crossover_returns_the_known_break_even_of_a_stand_in():
    # The network beats a scripted team of up to 1.5 times its own size, and no larger.
    report = crossover(stand_in(lambda n, s, g: g if s <= 1.5 * n else 0), [8, 2, 4], 10)["sizes"]
    assert [report[size]["beats_up_to"] for size in (2, 4, 8)] == [3, 6, 12]
    assert [report[size]["crossover"] for size in (2, 4, 8)] == [4, 7, 13]
    assert report[4]["ratio"] == 1.5
    assert report[4]["matches"][7] == {"score": 0, "games": 10, "score_rate": 0.0}


def test_crossover_walks_down_and_counts_exact_half_as_beaten():
    report = crossover(stand_in(lambda n, s, g: g // 2 if s < n else g // 2 - 1), [4], 10)["sizes"]
    assert report[4]["beats_up_to"] == 3 and report[4]["crossover"] == 4


def test_crossover_plays_every_size_in_rounds_of_batched_matches():
    # Every round is one call: a walk ending near parity needs one round, a far one more.
    far = stand_in(lambda n, s, g: g if s <= 1.5 * n else 0)
    report = crossover(far, [2, 4, 8], 10)
    assert report["rounds"] == 2
    near = crossover(stand_in(lambda n, s, g: g if s <= n else 0), [2, 4, 8], 10)
    assert near["rounds"] == 1 and [near["sizes"][n]["beats_up_to"] for n in (2, 4, 8)] == [2, 4, 8]
    # The start's neighbours are played and kept: `spread` (2) sizes either side of parity.
    assert sorted(near["sizes"][4]["matches"]) == [2, 3, 4, 5, 6]
    # Started from the previous evaluation's ratios: the same answer in one round.
    ratios = {n: entry["ratio"] for n, entry in report["sizes"].items()}
    again = crossover(far, [2, 4, 8], 10, start_ratio=ratios)
    assert again["rounds"] == 1
    assert [again["sizes"][n]["beats_up_to"] for n in (2, 4, 8)] == [
        report["sizes"][n]["beats_up_to"] for n in (2, 4, 8)
    ]
    losing = crossover(stand_in(lambda n, s, g: 0), [4], 10, start_ratio={4: 0.0})
    assert losing["rounds"] == 1 and losing["sizes"][4]["beats_up_to"] == 0


def test_full_rows_at_the_defaults_decide_as_the_yardstick():
    # Every row a per-ship tensor (the runner's form) decides as the yardstick's numbers do.
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(1)
    state = game.reset(game.GameConfig(), 4, torch.tensor([[3, 2]] * 4), generator, "cpu")
    uniforms = scripted.draw_uniforms(4, state.exists.shape[1], generator, "cpu")
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    agent = torch.zeros(state.exists.shape, dtype=torch.long)
    rows = rows_of(table, agent)
    assert set(rows) == set(PARAMETERS)
    _, yardstick = scripted.decide(scripted.ScriptedConfig(), state, None, None, uniforms)
    _, full = scripted.decide(scripted.ScriptedConfig(), state, None, rows, uniforms)
    for name in ("joint", "flight", "fire"):
        torch.testing.assert_close(
            getattr(full, name), getattr(yardstick, name), atol=1e-5, rtol=1e-5
        )


def queue_of(games: int, size: int = 2) -> Queue:
    zeros = torch.zeros(games, dtype=torch.long)
    return Queue(zeros, zeros + 1, torch.arange(games) % 2, zeros + size, zeros + size)


@pytest.mark.slow
def test_runner_rolls_through_the_queue_and_plays_every_game_whole():
    table = torch.tensor(
        [
            vector(scripted.ScriptedConfig()),
            vector(scripted.ScriptedConfig().replace(preferred_speed=1.1)),
        ]
    )
    outcome = play(GAME, queue_of(24), table, envs=8, segment=8)
    assert (outcome.result >= 0).all()  # 24 games on 8 slots: every slot took several
    assert ((outcome.length > 0) & (outcome.length <= 20)).all()


def test_the_drain_counts_every_started_game_and_none_after_the_cutoff():
    # A cutoff at the first segment's end: the played games are a prefix of the queue, each
    # finished (a length), and the rest are not played.
    outcome = play(
        GAME,
        queue_of(40),
        torch.tensor([vector(scripted.ScriptedConfig())] * 2),
        envs=8,
        segment=8,
        seconds=0.0,
    )
    played = outcome.result != NOT_PLAYED
    count = int(played.sum())
    assert 8 <= count < 40
    assert played[:count].all() and not played[count:].any()
    assert (outcome.length[:count] > 0).all() and (outcome.length[count:] == 0).all()


def test_runner_seats_many_networks_and_scripted_agents_in_one_queue():
    """One call holds games of several pairings (network against scripted, network against
    network, scripted against scripted) and unequal team sizes: every game played whole."""
    torch.manual_seed(0)
    policies = [model.Policy(model.ModelConfig()).eval() for _ in range(2)]
    games = 12
    pairing = torch.arange(games) % 3  # 0: net 0 v scripted, 1: net 1 v net 0, 2: scripted
    net_a = torch.tensor([0, 1, SCRIPTED])[pairing]
    net_b = torch.tensor([SCRIPTED, 0, SCRIPTED])[pairing]
    zeros = torch.zeros(games, dtype=torch.long)
    queue = Queue(zeros, zeros + 1, torch.arange(games) % 2, zeros + 1, zeros + 2, net_a, net_b)
    outcome = play(
        GAME, queue, torch.tensor([vector(scripted.ScriptedConfig())] * 2), policies, envs=4,
        segment=8, minimum_envs=4,
    )  # fmt: skip
    assert set(outcome.result.tolist()) <= {A_WON, 1, DRAW}
    assert ((outcome.length > 0) & (outcome.length <= GAME.clock_ticks)).all()


def test_each_seat_gets_its_own_networks_step():
    """The runner's routing (bnb.model.agent.routed_step, the league's): each seat a network
    plays gets the carry that network's own step gives on the seat's view; scripted and idle
    seats keep theirs."""
    from bnb.model.agent import network as as_network

    torch.manual_seed(0)
    policies = [model.Policy(model.ModelConfig()).eval() for _ in range(2)]
    envs = 4
    state = game.reset(GAME, envs, torch.tensor([[2, 1]] * envs), None, "cpu")
    ships = state.exists.shape[1]
    queue = Queue(
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([0, 1, 1, 0]),
        torch.tensor([2, 1, 2, 1]),
        torch.tensor([1, 2, 1, 2]),
        torch.tensor([0, 1, SCRIPTED, 1]),
        torch.tensor([1, SCRIPTED, 0, 1]),
    )
    # Environment 1's game starts at this tick (its seats' carry is zeroed), the others run.
    state = dataclasses.replace(state, tick=torch.tensor([5, 0, 5, 5]))
    carry = torch.randn_like(policies[0].initial_carry(2 * envs + 1, ships, "cpu"))
    before = carry.clone()
    seat_action = torch.full((2 * envs + 1, ships, 3), 7)
    slots = runner.Slots(
        torch.tensor([0, 1, 2, -1]),  # the last slot idle
        carry,
        seat_action,
        torch.randn(2 * envs, 2),
        torch.zeros(envs, 2, len(runner.style_counters.SUMS)),
    )
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    decision = runner.decide(GAME, state, slots, queue, table, True)
    for index, policy in enumerate(policies):
        runner.seat_moves(
            as_network(policy, False), torch.tensor(index), torch.arange(3), decision, carry,
            slots.offset, seat_action,
        )  # fmt: skip
    expected_net = [0, 1, SCRIPTED, SCRIPTED, 1, SCRIPTED, 0, SCRIPTED]
    assert decision.seat_net.tolist() == expected_net
    from bnb.model.agent import seat_view

    for seat, net in enumerate(expected_net):
        if net == SCRIPTED:  # never read nor written
            assert torch.equal(carry[:, seat], before[:, seat])
            assert (seat_action[seat] == 7).all()
            continue
        view = seat_view(
            decision.views, decision.seat_environment[seat : seat + 1],
            decision.seat_team[seat : seat + 1],
        )  # fmt: skip
        old = before[:, seat : seat + 1] * (0.0 if seat % envs == 1 else 1.0)
        _, _, own = policies[net].step(view, old, slots.offset[seat : seat + 1])
        assert torch.allclose(carry[:, seat], own[:, 0], atol=1e-4)
        assert ((seat_action[seat] >= 0) & (seat_action[seat] < 7)).all()


@pytest.mark.slow
def test_one_job_is_one_runner_call_and_keeps_the_stored_orientation(tmp_path, monkeypatch):
    """A job's pairings with networks share one queue per ship bucket (the scripted-only ones
    are a call of their own); a scripted agent in seat A against a network stays in seat A."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    nets = []
    for index in range(2):
        policy = model.Policy(model.ModelConfig())
        path = tmp_path / f"net{index}.pt"
        save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
        nets.append(NetworkAgent(str(path), "live"))
    calls = []
    real = runner.play

    def counting(*arguments, **keywords):
        calls.append(len(arguments[1]))
        return real(*arguments, **keywords)

    monkeypatch.setattr(runner, "play", counting)
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    yardstick = ScriptedAgent.of()
    other = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    requests = [
        (yardstick, nets[0], (1, 2), 4),
        (nets[0], nets[1], (2, 1), 4),
        (yardstick, other, (1, 1), 4),
        (nets[1], yardstick, (3, 2), 2),  # 5 ships: the next ship bucket
    ]
    counts = evaluator.ensure(requests)
    assert sorted(calls) == [2, 4, 8] and [entry["games"] for entry in counts] == [4, 4, 4, 2]
    rows = store.connection.execute(
        "SELECT agent_a, agent_b, COUNT(*) FROM games GROUP BY agent_a, agent_b"
    ).fetchall()
    assert (yardstick.id, nets[0].id, 4) in rows


def test_store_reuses_games_and_keeps_conditions_apart(tmp_path, monkeypatch):
    store = Store(tmp_path / "games.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    yardstick, other = (
        ScriptedAgent.of(),
        ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1)),
    )
    first = evaluator.ensure([(yardstick, other, (2, 2), 10)])[0]
    assert first["games"] == 10 and first["wins"] + first["draws"] + first["losses"] == 10
    assert first["as_team_zero"] == 5  # sides alternated
    total = store.total_games()
    # Asked again, in either orientation: nothing is played.
    assert evaluator.ensure([(other, yardstick, (2, 2), 10)])[0]["games"] == 10
    assert store.total_games() == total
    flipped = evaluator.counts(other, yardstick, (2, 2))
    assert (flipped["wins"], flipped["losses"]) == (first["losses"], first["wins"])
    # More games: only the missing ones.
    assert (
        evaluator.ensure([(yardstick, other, (2, 2), 14)])[0]["games"] == 14
        and store.total_games() == total + 4
    )
    # Other sizes, another game config or another game version: other conditions.
    assert evaluator.counts(yardstick, other, (2, 3))["games"] == 0
    assert (
        Evaluator(store, game.GameConfig(clock_ticks=21), device="cpu").counts(
            yardstick, other, (2, 2)
        )["games"]
        == 0
    )
    identity, _ = conditions_of(GAME, (2, 2))
    monkeypatch.setattr(store_module, "GAME_VERSION", 2)
    assert conditions_of(GAME, (2, 2))[0] != identity
    monkeypatch.undo()
    # The counts are a view of the games.
    row = store.connection.execute("SELECT SUM(games) FROM counts").fetchone()
    assert row[0] == store.total_games()


def test_agent_ids(tmp_path):
    assert ScriptedAgent.of().id == ScriptedAgent.of(scripted.ScriptedConfig()).id
    assert (
        ScriptedAgent.of().id
        != ScriptedAgent.of(scripted.ScriptedConfig().replace(stickiness=0.06)).id
    )
    path = tmp_path / "a.pt"
    path.write_bytes(b"one")
    assert NetworkAgent(str(path), "ema").id != NetworkAgent(str(path), "live").id
    store = Store(tmp_path / "s.sqlite")
    store.add_agent(ScriptedAgent.of())
    assert store.agent(ScriptedAgent.of().id) == ScriptedAgent.of()


def test_sobol_resumes_and_keeps_its_first_points(tmp_path):
    store = Store(tmp_path / "s.sqlite")
    first = SobolStream(store, "screen", 5, seed=3).next(8)
    more = SobolStream(store, "screen", 5).next(8)  # the stored seed, continued
    whole = torch.quasirandom.SobolEngine(5, scramble=True, seed=3).draw(16, dtype=torch.float64)
    assert torch.equal(torch.cat([first, more]), whole)
    assert SobolStream(store, "screen", 5).used == 16


def test_allocation_goes_where_the_error_is_largest():
    # A new pairing first, then the one with fewer games; lots of two.
    added = allocate([(50.0, 100), (5.0, 10), (0.0, 0)], 10)
    assert sum(added) == 10 and all(extra % 2 == 0 for extra in added)
    assert added[2] >= added[1] >= added[0]
    assert standard_error(0.0, 0) == math.inf and standard_error(10.0, 10) > 0


def test_bradley_terry_recovers_a_known_gap():
    # 76% for A over B is 200 Elo; C loses every game to A (finite through the prior).
    ratings, errors = bradley_terry([(0, 1, 1000, 760.0), (0, 2, 20, 20.0)], 3)
    assert ratings[0] == 1000.0 and errors[0] == 0.0
    assert abs((ratings[0] - ratings[1]) - 200.0) < 5.0
    assert ratings[2] < ratings[1] and math.isfinite(ratings[2])


def test_adaptive_allocation_spreads_over_pairings_without_games(tmp_path, monkeypatch):
    """Review B2: a pairing with no games has no score rate (NaN); its allocation must come
    from its wins and draws, not the rate times the games. Five new pairings share a round
    evenly."""
    evaluator = Evaluator(Store(tmp_path / "s.sqlite"), GAME, device="cpu", envs=8)
    agents = [
        ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=0.8 + 0.05 * index))
        for index in range(6)
    ]
    pairings = [(agents[0], agent, (2, 2)) for agent in agents[1:]]
    asked = []
    monkeypatch.setattr(evaluator, "ensure", lambda requests: asked.extend(requests))
    evaluator.adaptive(pairings, budget=100, round_games=100)
    assert sorted(games for _, _, _, games in asked) == [20] * 5


def test_the_runner_keeps_the_callers_random_state():
    """runner.play seeds torch's default generators for its own draws (a compiled tick cannot
    take a generator) inside a fork: the caller's random state is as it was, and a seed
    replays the same games."""
    table = torch.tensor([vector(scripted.ScriptedConfig())] * 2)
    torch.manual_seed(3)
    before = torch.get_rng_state()
    first = play(GAME, queue_of(8), table, envs=4, segment=8, seed=5)
    assert torch.equal(torch.get_rng_state(), before)
    again = play(GAME, queue_of(8), table, envs=4, segment=8, seed=5)
    assert torch.equal(first.result, again.result) and torch.equal(first.length, again.length)


def test_a_network_plays_at_the_precision_it_was_trained_with(tmp_path, monkeypatch):
    """Review B5: evaluation runs a network under the same precision helper as training
    (bnb.model.agent.precision) with the checkpoint's own bf16 setting, not a fixed bf16."""
    import bnb.model.agent as agent_module
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    config = LearnConfig(bf16=False)
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, config), config)
    seen = []
    precision = agent_module.precision

    def recording(device, bf16):
        seen.append(bf16)
        return precision(device, bf16)

    monkeypatch.setattr(agent_module, "precision", recording)
    evaluator = Evaluator(Store(tmp_path / "s.sqlite"), GAME, device="cpu", envs=4, segment=8)
    evaluator.ensure([(NetworkAgent(str(path), "live"), ScriptedAgent.of(), (1, 1), 4)])
    assert seen and set(seen) == {False}


def test_versions_cover_what_decides_a_game_and_how_a_network_acts(tmp_path, monkeypatch):
    """The game version's source includes tuning.py, which derives the card; a network agent's
    id covers its inference version, so a new number starts a new agent."""
    names = {
        str(path.relative_to(versions_module.PACKAGE)) for path in versions_module.game_files()
    }
    assert {"game/core.py", "game/card.py", "scripted/opponent.py", "contract.py"} <= names
    assert "game/tuning.py" in names and not any("tests" in name for name in names)
    inference = {
        str(path.relative_to(versions_module.PACKAGE)) for path in versions_module.inference_files()
    }
    assert {"model/policy.py", "model/agent.py", "eval/runner.py"} <= inference
    path = tmp_path / "a.pt"
    path.write_bytes(b"one")
    before = NetworkAgent(str(path), "ema").id
    monkeypatch.setattr(store_module, "INFERENCE_VERSION", 2)
    assert NetworkAgent(str(path), "ema").id != before


def test_bradley_terry_with_only_self_play_returns_the_anchor():
    """An agent against itself has no rating information; the fit must not crash."""
    from bnb.eval.rating import bradley_terry

    ratings, errors = bradley_terry([(0, 0, 10, 5.0)], agents=1)
    assert ratings == [1000.0] and errors == [0.0]
    ratings, errors = bradley_terry([(0, 0, 10, 5.0), (1, 1, 4, 2.0)], agents=2)
    assert ratings == [1000.0, 1000.0]


def test_unequal_sizes_are_shared_in_both_orientations(tmp_path):
    """A against B with A on 1 ship and B on 2 is B against A with B on 2: counts, Elo and
    styles read the games stored either way round (the mirrored conditions)."""
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu")
    yardstick = ScriptedAgent.of()
    other = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    for agent in (yardstick, other):
        store.add_agent(agent)
    forward, mirrored = evaluator.conditions((1, 2))
    assert forward != mirrored and evaluator.conditions((2, 1)) == (mirrored, forward)
    # Yardstick (1 ship) against other (2 ships): 3 wins, 1 loss; then stored the other way.
    store.add_games(yardstick.id, other.id, forward, [0, 1, 0, 1], [0, 0, 0, 1], [5] * 4)
    store.add_games(other.id, yardstick.id, mirrored, [0, 1], [1, 1], [5] * 2)
    counts = evaluator.counts(yardstick, other, (1, 2))
    assert (counts["games"], counts["wins"], counts["losses"]) == (6, 5, 1)
    assert counts["as_team_zero"] == 2 + 1
    turned = evaluator.counts(other, yardstick, (2, 1))
    assert (turned["games"], turned["wins"], turned["losses"]) == (6, 1, 5)
    # Equal sizes elsewhere see none of them.
    assert evaluator.counts(yardstick, other, (1, 1))["games"] == 0
    ratings = dict((identity, rating) for identity, rating, _ in evaluator.elo((1, 2)))
    assert ratings[yardstick.id] == 1000.0 and ratings[other.id] < 1000.0
    assert [row[:2] for row in store.pairing_totals(forward, mirrored)] == [
        (yardstick.id, other.id),
        (yardstick.id, other.id),
    ]


def test_styles_with_unequal_sizes_keep_each_agent_on_its_own_ships(tmp_path):
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu")
    yardstick = ScriptedAgent.of()
    other = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    forward, mirrored = evaluator.conditions((1, 2))
    width = len(store_module.MEASURES)

    def style(a_minutes, b_minutes):
        return (a_minutes,) + (0.5,) * (width - 1) + (b_minutes,) + (0.5,) * (width - 1)

    store.add_games(yardstick.id, other.id, forward, [0], [0], [5], [style(1.0, 2.0)])
    store.add_games(other.id, yardstick.id, mirrored, [0], [0], [5], [style(4.0, 8.0)])
    rows = {row["agent"]: row for row in store.styles(forward, None, mirrored)}
    # On 1 ship: the yardstick's seat A game (1 minute) and its seat B game (8 minutes).
    assert rows[yardstick.id]["games"] == 2 and rows[yardstick.id]["minutes"] == 9.0
    assert other.id not in rows


def test_calls_split_by_ship_bucket():
    """A call pads every game to its largest ship count: totals up to the same power of two
    share a call, larger ones go to the next."""
    from bnb.eval.evaluator import ship_bucket

    assert [ship_bucket(ships) for ships in (2, 3, 4, 5, 8, 9, 12, 64, 66)] == [
        2, 4, 4, 8, 8, 16, 16, 64, 128,
    ]  # fmt: skip


def test_networks_of_different_architectures_play_each_other_in_one_call(tmp_path, monkeypatch):
    """Review C7: a default network, a GRU network with one block and a narrower state, a
    body-frame network, a privileged-critic, multi-horizon network, a network with no
    temporal sublayer (an empty carry) and the two feed-forward baselines share one runner
    call; every pairing among them plays and is stored."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    configs = [
        model.ModelConfig(),
        model.ModelConfig(recurrence="gru", blocks=1, recurrent_width=64),
        model.ModelConfig(body_frame=True),
        model.ModelConfig(privileged_critic=True, next_state_horizons=(1, 4)),
        model.ModelConfig(temporal=False, blocks=1, spatial_per_block=6),
        model.ModelConfig(kind="ffn", width=256),
        model.ModelConfig(kind="simba", width=296),
    ]
    nets = []
    for index, config in enumerate(configs):
        policy = model.Policy(config)
        path = tmp_path / f"net{index}.pt"
        save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
        nets.append(NetworkAgent(str(path), "live"))
    calls = []
    real = runner.play

    def counting(*arguments, **keywords):
        calls.append(len(arguments[3]))
        return real(*arguments, **keywords)

    monkeypatch.setattr(runner, "play", counting)
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    requests = [(nets[0], other, (1, 1), 2) for other in nets[1:]]
    requests.append((nets[1], nets[2], (1, 1), 2))
    requests.append((nets[4], nets[1], (1, 1), 2))
    counts = evaluator.ensure(requests)
    assert calls == [7] and [entry["games"] for entry in counts] == [2] * 8
    assert store.total_games() == 16


def test_the_batched_call_stacks_only_networks_of_one_config():
    """Two default networks and two GRU networks: the batched path makes one stack per
    config, and every game is played whole."""
    torch.manual_seed(0)
    configs = [model.ModelConfig()] * 2 + [model.ModelConfig(recurrence="gru")] * 2
    policies = [model.Policy(config).eval() for config in configs]
    games = 8
    zeros = torch.zeros(games, dtype=torch.long)
    net_a = torch.tensor([0, 1, 0, 1, 2, 3, 0, 2])
    net_b = torch.tensor([2, 3, 3, 2, 3, 2, 1, 1])
    queue = Queue(zeros, zeros, torch.arange(games) % 2, zeros + 1, zeros + 1, net_a, net_b)
    table = torch.tensor([vector(scripted.ScriptedConfig())])
    members = []
    real = runner.stack_networks

    def recording(networks_, chosen, count):
        members.append(list(chosen))
        return real(networks_, chosen, count)

    import pytest

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "stack_networks", recording)
        outcome = play(
            GAME, queue, table, policies, bf16=[False] * 4, envs=8, segment=8, minimum_envs=8,
            batched=True,
        )  # fmt: skip
    assert sorted(members) == [[0, 1], [2, 3]]
    assert (outcome.result >= 0).all()


@pytest.mark.slow
def test_a_one_row_scripted_table_plays_as_its_row_twice():
    """The runner pads a one-row scripted table to MINIMUM_SCRIPTED_ROWS rows (Dynamo
    specialises a size of 1); the padding row is never read, so the games are the same."""
    row = vector(scripted.ScriptedConfig())
    one = play(GAME, queue_of(16), torch.tensor([row]), envs=8, segment=8)
    two = play(GAME, queue_of(16), torch.tensor([row, row]), envs=8, segment=8)
    assert torch.equal(one.result, two.result) and torch.equal(one.length, two.length)


@pytest.mark.slow
def test_compile_dynamic_folds_floats_and_keeps_sizes_dynamic():
    """One graph for two sizes; a new float value is a new graph (folded as a constant)."""
    import torch._dynamo.utils as dynamo_utils

    from bnb.contract import compile_dynamic

    torch._dynamo.reset()
    before = dynamo_utils.counters["stats"]["unique_graphs"]
    scaled = compile_dynamic(lambda values, scale: values * scale)
    scaled(torch.ones(3), 2.0)
    scaled(torch.ones(5), 2.0)
    assert dynamo_utils.counters["stats"]["unique_graphs"] - before == 1
    assert torch.equal(scaled(torch.ones(5), 3.0), torch.full((5,), 3.0))
    assert dynamo_utils.counters["stats"]["unique_graphs"] - before == 2


def test_a_nearest_attention_spec_is_its_own_agent_and_the_plain_one_keeps_its_id(tmp_path):
    """Catches a nearest-ship option that changes the plain network's id (its stored games
    would be lost) or gives the masked network the plain one's id (their games mixed)."""
    from bnb.eval.leaderboard import agent_id
    from bnb.eval.rate import agents_of
    from bnb.eval.store import file_hash, network_agents, short_hash
    from bnb.eval.versions import INFERENCE_VERSION

    path = tmp_path / "a.pt"
    path.write_bytes(b"one")
    plain = network_agents(f"net:{path}:ema")
    assert plain == [NetworkAgent(str(path), "ema")]
    assert plain[0].id == short_hash("network", file_hash(str(path)), "ema", INFERENCE_VERSION)
    assert network_agents(f"net:{path}") == plain
    masked = network_agents(f"net:{path}:ema:nearest=3,4")
    assert masked == [NetworkAgent(str(path), "ema", (3, 4))]
    assert masked[0].id != plain[0].id
    assert NetworkAgent(str(path), "ema", (2, 4)).id != masked[0].id
    both = network_agents(f"net:{path}:live,ema:nearest=3,4")
    assert [agent.weights for agent in both] == ["live", "ema"]
    assert all(agent.ship_attention_nearest == (3, 4) for agent in both)
    assert network_agents(f"net:{path}::nearest=3,4") == masked  # no weights: ema
    assert agent_id(f"net:{path}:ema:nearest=3,4") == masked[0].id
    assert [agent.id for agent in agents_of(f"net:{path}:ema:nearest=3,4")] == [masked[0].id]
    for bad in ("nearest=3", "nearest=3,4,5", "sideways"):
        with pytest.raises(ValueError):
            network_agents(f"net:{path}:ema:{bad}")
    store = Store(tmp_path / "s.sqlite")
    for agent in (plain[0], masked[0]):
        store.add_agent(agent)
        assert store.agent(agent.id) == agent
    assert "ship_attention_nearest" not in plain[0].description()
    assert NetworkAgent.of(masked[0].description()) == masked[0]


def test_a_nearest_attention_agent_runs_the_checkpoint_with_the_mask(tmp_path):
    """The masked agent's policy has the checkpoint's weights and ship_attention_nearest set;
    the plain agent's has the checkpoint's own config; both play each other."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    plain, masked = NetworkAgent(str(path), "live"), NetworkAgent(str(path), "live", (3, 4))
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    plain_policy, masked_policy = evaluator.policy(plain)[0], evaluator.policy(masked)[0]
    assert plain_policy.config.ship_attention_nearest is None
    assert masked_policy.config.ship_attention_nearest == (3, 4)
    assert all(
        torch.equal(value, masked_policy.state_dict()[name])
        for name, value in plain_policy.state_dict().items()
    )
    counts = evaluator.ensure([(masked, plain, (2, 2), 2)])
    assert counts[0]["games"] == 2


def test_an_aggression_spec_is_its_own_agent_and_one_keeps_the_plain_id(tmp_path):
    """Catches an aggression option that changes the plain network's id (A = 1 must keep it:
    its stored games stay valid) or gives another dial the plain id (their games mixed)."""
    from bnb.eval.leaderboard import agent_id
    from bnb.eval.store import network_agents

    path = tmp_path / "a.pt"
    path.write_bytes(b"one")
    plain = network_agents(f"net:{path}:ema")[0]
    assert network_agents(f"net:{path}:ema:aggression=1")[0] == plain
    assert network_agents(f"net:{path}:ema:aggression=1.0")[0].id == plain.id
    bold = network_agents(f"net:{path}:ema:aggression=2")[0]
    assert bold == NetworkAgent(str(path), "ema", None, 2.0)
    assert bold.id != plain.id
    assert network_agents(f"net:{path}:ema:aggression=0.5")[0].id not in (plain.id, bold.id)
    both = network_agents(f"net:{path}:live,ema:nearest=3,4:aggression=2")
    assert [(agent.weights, agent.ship_attention_nearest, agent.aggression) for agent in both] == [
        ("live", (3, 4), 2.0),
        ("ema", (3, 4), 2.0),
    ]
    assert agent_id(f"net:{path}:ema:aggression=2") == bold.id
    assert bold.label == "ema aggression=2"
    for bad in ("aggression=0", "aggression=-1", "aggression=nan", "aggression=x"):
        with pytest.raises(ValueError):
            network_agents(f"net:{path}:ema:{bad}")
    assert "aggression" not in plain.description()
    assert NetworkAgent.of(bold.description()) == bold
    store = Store(tmp_path / "s.sqlite")
    store.add_agent(bold)
    assert store.agent(bold.id) == bold


def test_an_aggression_agent_plays_at_its_dial_and_a_network_without_the_dial_refuses(tmp_path):
    """A network trained with the dial plays at the spec's A (its log_aggression buffer holds
    ln A, the weights are the checkpoint's); one trained without it plays at 1 only."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    learn = LearnConfig(aggression_dial=True)
    policy = model.Policy(model.ModelConfig(aggression_input=True))
    path = tmp_path / "dial.pt"
    save_checkpoint(path, policy, WeightAverages(policy, learn), learn)
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    plain, bold = NetworkAgent(str(path), "live"), NetworkAgent(str(path), "live", None, 2.0)
    assert float(evaluator.policy(plain)[0].log_aggression) == 0.0
    assert float(evaluator.policy(bold)[0].log_aggression) == pytest.approx(math.log(2.0))
    counts = evaluator.ensure([(bold, plain, (2, 2), 2)])
    assert counts[0]["games"] == 2
    other = model.Policy(model.ModelConfig())
    without = tmp_path / "plain.pt"
    save_checkpoint(without, other, WeightAverages(other, LearnConfig()), LearnConfig())
    with pytest.raises(ValueError, match="without the aggression dial"):
        evaluator.policy(NetworkAgent(str(without), "live", None, 2.0))


def test_a_levels_spec_is_its_own_agent_and_all_ones_keep_the_plain_id(tmp_path):
    """levels=W1/... parses to NetworkAgent.levels; all 1 is the plain agent (its stored games
    stay valid), any other weights a different id; it excludes aggression= and refuses W <= 0."""
    from bnb.eval.store import network_agents

    path = tmp_path / "a.pt"
    path.write_bytes(b"one")
    plain = network_agents(f"net:{path}:ema")[0]
    assert network_agents(f"net:{path}:ema:levels=1/1/1/1/1")[0] == plain
    tilted = network_agents(f"net:{path}:ema:levels=2/1/1/1/0.5")[0]
    assert tilted == NetworkAgent(str(path), "ema", None, 1.0, (2.0, 1.0, 1.0, 1.0, 0.5))
    assert tilted.id != plain.id and tilted.label == "ema levels=2/1/1/1/0.5"
    assert NetworkAgent.of(tilted.description()) == tilted
    assert "levels" not in plain.description()
    for bad in ("levels=0/1/1/1/1", "levels=x/1", "aggression=2:levels=2/1/1/1/0.5"):
        with pytest.raises(ValueError):
            network_agents(f"net:{path}:ema:{bad}")


def test_a_levels_agent_plays_at_its_weights_and_a_wrong_count_refuses(tmp_path):
    """A network trained with weights per level plays at the spec's weights (its
    log_aggression buffer holds their logs); a count other than its inputs raises."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    learn = LearnConfig(aggression_dial=True, aggression_mode="levels")
    policy = model.Policy(model.ModelConfig(**learn.aggression_model_fields))
    path = tmp_path / "levels.pt"
    save_checkpoint(path, policy, WeightAverages(policy, learn), learn)
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    weights = (2.0, 1.0, 1.0, 1.0, 0.5)
    plain = NetworkAgent(str(path), "live")
    tilted = NetworkAgent(str(path), "live", None, 1.0, weights)
    assert torch.equal(evaluator.policy(plain)[0].log_aggression, torch.zeros(5))
    assert torch.allclose(evaluator.policy(tilted)[0].log_aggression, torch.tensor(weights).log())
    counts = evaluator.ensure([(tilted, plain, (2, 2), 2)])
    assert counts[0]["games"] == 2
    with pytest.raises(ValueError, match="level"):
        evaluator.policy(NetworkAgent(str(path), "live", None, 1.0, (2.0, 0.5)))


def test_a_checkpoint_with_the_three_level_critic_still_plays(tmp_path):
    """Checkpoints from before the five reward levels (a critic of damage, kill_death and
    outcome; the learner's per-level settings with five entries) load and play for evaluation:
    the evaluator builds the policy from the checkpoint's own model config."""
    from bnb.learn import LearnConfig, WeightAverages, load_checkpoint, save_checkpoint
    from bnb.learn.weights import write_checkpoint

    torch.manual_seed(0)
    old_config = model.ModelConfig(value_level_names=("damage", "kill_death", "outcome"))
    policy = model.Policy(old_config)
    path = tmp_path / "old.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    checkpoint = load_checkpoint(path)
    checkpoint["learn_config"].update(
        reward_weights=(2.74, 2.67, 20.0, 20.0, 10.0),
        value_low=(-5.1, -10.0, -1.0, -1.0, -10.0),
        value_high=(5.1, 10.0, 1.0, 1.0, 10.0),
        value_knee=(0.067, 0.82, 0.0, 0.0, 0.0),
    )
    write_checkpoint(path, checkpoint)
    store = Store(tmp_path / "s.sqlite")
    evaluator = Evaluator(store, GAME, device="cpu", envs=4, segment=8)
    old = NetworkAgent(str(path), "live")
    loaded = evaluator.policy(old)[0]
    assert loaded.config.value_levels == 3
    counts = evaluator.ensure([(old, ScriptedAgent.of(), (2, 2), 2)])
    assert counts[0]["games"] == 2
