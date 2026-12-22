"""The league design (author, 2026-11-22, 2026-11-23 and 2026-11-27): half self-play with both
sides training, half league games with only the live side training; the league in two levels
(bnb.learn.pool): a pool of members (the yardstick scripted agent, its personas, the two
weight averages, snapshots) with AlphaStar's decaying tallies and PFSP (1 - p)^2 targets with
a uniform floor; every member resident (option 3, 2026-11-29): level 2 draws each new
game's member by its share among the members with a free row and routes each member's games
over its slots, level 1 gives the spare network slots to the members most short of their
share (surplus slots closing, a retired snapshot's slots draining); redraws only at reset;
routing (each network slot once, on its own rows) and the scripted members' per-row
parameters in the one scripted call; v2's snapshot schedule and retention."""

import dataclasses
import math

import pytest
import torch
from torch import nn

from bnb import game, model, scripted
from bnb.contract import SEAT_AXIS, split_joint
from bnb.learn import League, LearnConfig, WeightAverages, collect, make_optimiser, update
from bnb.learn.pool import (
    CLOSING,
    DRAINING,
    EMA,
    FIRST_SNAPSHOT,
    FREE,
    LOADED,
    RETIRED,
    SCRIPTED,
    UNIFORM,
    SnapshotSchedule,
    member_draws,
    member_routes,
    retained,
)
from bnb.learn.rollout import network_actions, scripted_rows
from bnb.learn.tests.setting import StepRecorder, add_snapshots, loaded_slots, place, small
from bnb.model.agent import seat_view
from bnb.scripted.opponent import explain

ENVS = 8  # 4 self-play, 4 league
MILLION = 1_000_000
TWO_PERSONAS = (
    ("cautious", (("caution", -1.5), ("temperature", 0.03))),
    ("bold", (("aggression", 0.8), ("caution", 1.5))),
)


def test_self_play_trains_both_teams_and_league_games_only_the_live_side():
    config, game_config, policy, opponent, state, carry, generator = small(ENVS, league=True)
    rollout = collect(config, game_config, policy, opponent, state, carry, 6, generator)
    own, exists = rollout.observation.own, state.exists
    self_play = ENVS // 2
    assert rollout.seat_environment.tolist() == list(range(ENVS)) + list(range(self_play))
    # Tick 0: every ship is alive. Self-play: the two seats of an environment own disjoint
    # rows that cover every ship of both teams.
    for environment in range(self_play):
        first, second = own[0, environment], own[0, ENVS + environment]
        assert not (first & second).any()
        assert ((first | second) == exists[environment]).all()
        assert first.any() and second.any()
    # League games: one seat, owning the live team only; the opponent's rows train nowhere.
    for environment in range(self_play, ENVS):
        seats = (rollout.seat_environment == environment).nonzero().flatten()
        assert seats.tolist() == [environment]
        owned = own[0, environment]
        assert owned.any() and not (owned == exists[environment]).all()
    # The second seats' rows reach the gradient: a loss on them alone moves the weights.
    rollout.observation.own = own & (torch.arange(own.shape[1]) >= ENVS)[None, :, None]
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    assert any(
        not torch.equal(old, new) for old, new in zip(before, policy.parameters(), strict=True)
    )


def test_both_sides_of_a_self_play_game_are_the_live_policy(monkeypatch):
    """The game applies the live policy's samples to both teams of a self-play game, and to
    the live team of a league game, whose other team plays the scripted agent's action
    (the yardstick, the only member before the league opens)."""
    recorder = StepRecorder().install(monkeypatch)
    decided = []

    def decide(*arguments):
        action, choice = decide_now(*arguments)
        decided.append(action)
        return action, choice

    decide_now = scripted.decide
    monkeypatch.setattr(scripted, "decide", decide)
    config, game_config, policy, opponent, state, carry, generator = small(ENVS, league=True)
    rollout = collect(config, game_config, policy, opponent, state, carry, 6, generator)
    team = state.team
    for tick, applied in enumerate(recorder.actions):
        for environment in range(ENVS):
            live = team[environment] == rollout.carry.learner_team[environment]  # no game ended
            assert torch.equal(
                applied[environment][live], split_joint(rollout.action[tick, environment])[live]
            )
            if environment < ENVS // 2:
                other = split_joint(rollout.action[tick, ENVS + environment])
            else:
                # The scripted agent's decision on that tick: its second call (the self-play
                # half's teacher first, then the league half, rollout.scripted_moves).
                other = decided[2 * tick + 1][environment - ENVS // 2]
            assert torch.equal(applied[environment][~live], other[~live])


# ---- level 2: each game's member at its start, then its slot


def test_member_draws_follow_the_target_shares():
    generator = torch.Generator().manual_seed(0)
    target = torch.tensor([0.4, 0.3, 0.2, 0.1, 0.0])
    scripted = torch.tensor([True, False, False, False, True])
    league_envs, rounds = 256, 200
    capacity = torch.full((5,), league_envs)  # never binding
    member = torch.zeros(league_envs, dtype=torch.long)
    done = torch.ones(league_envs, dtype=torch.bool)
    counts = torch.zeros(5)
    for _ in range(rounds):
        drawn = member_draws(target, capacity, scripted, member, done, generator)
        counts += torch.bincount(drawn, minlength=5)
    frequency = counts / (league_envs * rounds)
    sigma = (0.25 / (league_envs * rounds)) ** 0.5
    assert ((frequency - target).abs() < 5 * sigma).all()  # member 4 (share 0) never drawn


def test_a_full_member_is_skipped_and_its_share_goes_to_the_others_by_their_shares():
    """Member 1 at its capacity: its games go to members 0 and 2 in their shares' ratio."""
    generator = torch.Generator().manual_seed(3)
    target = torch.tensor([0.2, 0.6, 0.2])
    scripted = torch.tensor([True, False, False])
    member = torch.tensor([1] * 400 + [0] * 800)
    done = torch.zeros(member.shape[0], dtype=torch.bool)
    done[400:] = True
    drawn = member_draws(target, torch.tensor([1200, 400, 1200]), scripted, member, done, generator)
    drawn = drawn[400:]
    assert set(drawn.tolist()) <= {0, 2}
    assert abs((drawn == 0).float().mean() - 0.5) < 5 * (0.25 / 800) ** 0.5


def test_draws_never_pass_a_members_capacity_and_the_rest_go_to_the_scripted_members():
    """Many ticks of games ending at random: no network member ever holds more rows than its
    capacity (the capacity binding often), a member without capacity (unhoused) takes no game,
    and the games past every free row go to the scripted members, which never fill."""
    generator = torch.Generator().manual_seed(1)
    target = torch.tensor([0.1, 0.3, 0.3, 0.2, 0.1])
    scripted = torch.tensor([True, False, False, False, True])
    league_envs = 64
    capacity = torch.tensor([league_envs, 12, 12, 0, league_envs])
    member = torch.full((league_envs,), RETIRED)  # no game yet
    done = torch.ones(league_envs, dtype=torch.bool)
    binding = 0
    for _ in range(400):
        drawn = member_draws(target, capacity, scripted, member, done, generator)
        member = torch.where(done, drawn, member)
        rows = torch.bincount(member, minlength=5)
        assert (rows[1:4] <= capacity[1:4]).all() and rows[3] == 0
        binding += int((rows[1:3] == 12).any())
        done = torch.rand(league_envs, generator=generator) < 0.3
    assert binding > 50


def test_routes_pack_each_members_rows_into_its_slots_in_order():
    """A member's k-th row plays in its slot k // C (loaded first, then closing); a scripted
    member's rows in its entry; a RETIRED game keeps its slot."""
    member_slots = torch.tensor([[9, 9, 9], [4, 1, 6], [2, 2, 2]])  # member 2 one slot
    capacity = torch.tensor(2)
    member = torch.tensor([1, 0, 1, 1, RETIRED, 1, 2, 1, 0])
    slot = torch.tensor([0, 0, 0, 0, 7, 0, 0, 0, 0])
    routed = member_routes(member, slot, member_slots, capacity)
    assert routed.tolist() == [4, 9, 4, 1, 7, 1, 2, 6, 9]


@pytest.mark.slow
def test_the_member_draws_and_routes_compile_fullgraph_so_they_never_read_the_host():
    torch._dynamo.reset()
    generator = torch.Generator().manual_seed(0)
    target = torch.tensor([0.2, 0.3, 0.3, 0.2])
    scripted = torch.tensor([True, False, False, True])
    capacity = torch.tensor([32, 7, 7, 32])
    member = torch.tensor([2] * 7 + [1] * 5 + [0, 3] * 10)
    done = torch.rand(32, generator=generator) < 0.5
    draws = torch.compile(member_draws, fullgraph=True, dynamic=True)
    drawn = draws(target, capacity, scripted, member, done, None)
    held = torch.bincount(torch.where(done, drawn, member), minlength=4)
    assert (held[1:3] <= 7).all()
    routes = torch.compile(member_routes, fullgraph=True, dynamic=True)
    member_slots = torch.tensor([[5, 5], [0, 1], [2, 3], [6, 6]])
    routed = routes(member, torch.zeros_like(member), member_slots, torch.tensor(4))
    assert torch.equal(
        routed, member_routes(member, torch.zeros_like(member), member_slots, torch.tensor(4))
    )


# ---- PFSP weights and tallies


def test_sampling_weights_are_squared_loss_rate_with_a_uniform_floor():
    league = League(LearnConfig())
    floor = LearnConfig().league_floor
    league.present[:4] = True
    # Fixed tallies: win rates 0.2, 0.5 (draws count half), 0.9, and member 3 unplayed (0.5).
    league.games[:4] = torch.tensor([10.0, 4.0, 10.0, 0.0])
    league.wins[:4] = torch.tensor([2.0, 1.0, 9.0, 0.0])
    league.draws[:4] = torch.tensor([0.0, 2.0, 0.0, 0.0])
    assert torch.allclose(league.win_rates()[:4], torch.tensor([0.2, 0.5, 0.9, 0.5]))
    weight = torch.tensor([0.64, 0.25, 0.01, 0.25])
    expected = (1.0 - floor) * weight / weight.sum() + floor * 0.25
    assert torch.allclose(league.probabilities()[:4], expected)
    assert (league.probabilities()[4:] == 0).all()  # absent members are never drawn
    # The floor keeps a member beaten every time in play.
    league.wins[2] = 10.0
    assert league.probabilities()[2] >= floor / 4 - 1e-6


def test_tallies_decay_per_game_and_unplayed_reads_one_half():
    league = League(LearnConfig())
    decay = LearnConfig().league_decay
    assert torch.allclose(league.win_rates(), torch.full((league.members,), 0.5))
    member = torch.tensor([FIRST_SNAPSHOT])
    league.record(member, torch.tensor([True]), torch.tensor([True]), torch.tensor([False]))
    assert torch.isclose(league.games[FIRST_SNAPSHOT], torch.tensor(1.0))
    assert torch.isclose(league.win_rates()[FIRST_SNAPSHOT], torch.tensor(1.0))
    league.record(member, torch.tensor([True]), torch.tensor([False]), torch.tensor([False]))
    assert torch.isclose(league.games[FIRST_SNAPSHOT], torch.tensor(1.0 + decay))
    assert torch.isclose(league.wins[FIRST_SNAPSHOT], torch.tensor(decay))
    assert torch.isclose(league.win_rates()[SCRIPTED], torch.tensor(0.5))  # unplayed
    # Two games ending on one tick equal the two orders averaged; a RETIRED game counts nowhere.
    together = League(LearnConfig())
    together.record(
        torch.tensor([1, 1, 0, RETIRED]),
        torch.tensor([True, True, False, True]),
        torch.tensor([True, False, True, True]),
        torch.tensor([False, False, False, False]),
    )
    assert torch.isclose(together.games[1], torch.tensor(1.0 + decay))
    assert torch.isclose(together.wins[1], torch.tensor((1.0 + decay) / 2))
    assert together.games[0] == 0 and together.games.sum() == together.games[1]


# ---- level 1: the slots between updates and segments


class Tiny(nn.Module):
    """A stand-in network for the league's bookkeeping (its weights are copied, never run)."""

    def __init__(self, value=0.0):
        super().__init__()
        self.config = "tiny-league-test"
        self.weight = nn.Parameter(torch.full((3,), value))


def bookkeeping_config(**overrides) -> LearnConfig:
    return dataclasses.replace(LearnConfig(), league_personas=(), **overrides)


def bookkeeping_league(snapshots=3, **overrides):
    """An open league of the default slots (14 + 4) with `snapshots` snapshots of Tiny
    networks, no games running."""
    config = bookkeeping_config(**overrides)
    league = League(config)
    policies = [Tiny(float(index)) for index in range(max(1, snapshots))]
    averages = WeightAverages(policies[0], config)
    league.open(policies[0], averages)
    if snapshots:
        add_snapshots(league, policies, averages=averages)
    return league, policies[0], averages


def set_win_rates(league, rates: dict[int, float], games=100.0):
    for member, rate in rates.items():
        league.games[member] = games
        league.wins[member] = rate * games
        league.draws[member] = 0.0


def next_snapshot(league) -> int:
    return league.schedule.points(
        league.schedule.steps[-1] + league.taken * league.schedule.period
    )[league.taken]


class Simulation:
    """Level 1 and level 2 together on the real League (Tiny networks), without a game:
    `league_envs` league games of random lengths (`shortest` to `longest` ticks), ticks
    `step` at a time, `ticks` an update in `segments` segments (League.prepare at each),
    fixed synthetic win rates. Every tick checks the invariants: no network slot holds more
    rows than C, every present member's game is in a slot holding that member, every RETIRED
    game in a draining slot, a game's member changes only at its end."""

    def __init__(
        self,
        league,
        policy,
        averages,
        league_envs=512,
        shortest=300,
        longest=1929,
        ticks=512,
        segments=4,
        step=8,
        seed=0,
    ):
        self.league, self.policy, self.averages = league, policy, averages
        self.league_envs, self.shortest, self.longest = league_envs, shortest, longest
        self.ticks, self.segments, self.step = ticks, segments, step
        self.generator = torch.Generator().manual_seed(seed)
        self.rates = torch.full((league.members,), 0.5)
        self.member = torch.zeros(league_envs, dtype=torch.long)
        self.slot = torch.full((league_envs,), -1)
        league.prepare(league_envs, self.slot)
        self.member, self.slot = league.draw(
            self.member, self.slot, torch.ones(league_envs, dtype=torch.bool), self.generator
        )
        self.remaining = self.lengths()
        self.updates = 0

    def lengths(self) -> torch.Tensor:
        return torch.randint(
            self.shortest, self.longest + 1, (self.league_envs,), generator=self.generator
        )

    def check(self) -> None:
        league = self.league
        rows = torch.bincount(self.slot, minlength=league.entries)
        assert (rows[: league.slot_count] <= league.width).all()
        for environment, (member, slot) in enumerate(zip(self.member.tolist(), self.slot.tolist())):
            if member == RETIRED:
                assert league.slot_state[slot] == DRAINING, environment
            elif bool(league.scripted[member]):
                assert slot == league.scripted_entry(member)
            else:
                assert league.slot_holder[slot] == member, (environment, member, slot)
                assert league.slot_state[slot] in (LOADED, CLOSING)

    def update(self, snapshot=False) -> torch.Tensor:
        """One update's ticks, then League.after_update (a snapshot due when `snapshot`).
        Returns the games dealt to each member over the update; `aimed` holds the target
        shares the draws used, weighted by the games dealt on each tick."""
        league = self.league
        dealt = league.dealt.clone()
        self.aimed = torch.zeros(league.members)
        per_segment = self.ticks // self.segments
        for tick in range(0, self.ticks, self.step):
            if tick % per_segment == 0:
                league.prepare(self.league_envs, self.slot)
                self.check()
            self.remaining = self.remaining - self.step
            done = self.remaining <= 0
            won = (
                torch.rand(self.league_envs, generator=self.generator)
                < self.rates[self.member.clamp(min=0)]
            )
            league.record(self.member, done, won, torch.zeros_like(done))
            self.aimed += done.sum() * league.probabilities()
            member, self.slot = league.draw(self.member, self.slot, done, self.generator)
            assert torch.equal(member[~done], self.member[~done])
            self.member = member
            self.remaining = torch.where(done, self.lengths(), self.remaining)
            self.check()
        self.updates += 1
        if snapshot:
            steps = next_snapshot(league)
            before = steps - 1
        else:  # no snapshot falls in (steps, steps + 1]
            before = steps = 10 * MILLION * self.updates
            steps += 1
        self.member = league.after_update(
            self.policy, self.averages, before, steps, self.member, self.slot
        )
        self.check()
        return league.dealt - dealt


def test_every_network_member_holds_a_slot_and_a_large_share_holds_several():
    """With no games, level 1 gives each present network member one loaded slot, then the
    spares (but the reserve) to the members most short of q L rows: a member holds about
    ceil(q L / C) slots, each with the member's weights."""
    league, policy, averages = bookkeeping_league(snapshots=3)
    set_win_rates(league, {SCRIPTED: 0.95, EMA: 0.1, FIRST_SNAPSHOT: 0.95})
    envs = 1024
    league.prepare(envs, torch.full((envs,), -1))
    # C = ceil(the capacity factor x L / the slots), below L here (a slot holds a part of it).
    width = math.ceil(league.capacity_factor * envs / league.slot_count)
    assert league.width == width < envs
    held = league.held()
    share = league.probabilities().tolist()
    network = [EMA, FIRST_SNAPSHOT, FIRST_SNAPSHOT + 1, FIRST_SNAPSHOT + 2]
    assert all(held[member] >= 1 for member in network)
    assert held[EMA] == math.ceil(share[EMA] * envs / width) >= 3  # (1 - 0.1)^2 dominates
    assert held[SCRIPTED] == 0  # a scripted member needs no network slot
    assert league.slot_state.count(FREE) >= league.reserve
    for member in network:
        assert held[member] <= max(1, math.ceil(share[member] * envs / width))
    snapshot = FIRST_SNAPSHOT + 1
    for slot in loaded_slots(league, snapshot):
        assert torch.equal(
            league.slot_weights[slot]["policy.weight"],
            league.stored[league.snapshot_step[snapshot]]["policy.weight"],
        )
    assert league.slot_network[loaded_slots(league, EMA)].all()
    assert not league.slot_network[league.slot_count :].any()
    assert league.member_capacity[EMA] == held[EMA] * width
    assert league.member_capacity[SCRIPTED] == envs


def test_a_new_snapshot_takes_games_from_its_first_tick_and_its_share_within_one_game():
    """Every slot busy with games as long as 3,934 ticks (the shrinking zone's longest) at
    128 ticks an update: a snapshot that joins is loaded at once, takes games on the first
    ticks after it joins, and within one game length (longest / 128 updates) its share of the
    games dealt is near its target share."""
    league, policy, averages = bookkeeping_league(
        snapshots=3, snapshot_members=3, recent_snapshots=3, league_spare_slots=8
    )
    simulation = Simulation(
        league,
        policy,
        averages,
        league_envs=1024,
        shortest=300,
        longest=3934,
        ticks=128,
        segments=1,
    )
    for _ in range(40):  # every member's games running; retention full
        simulation.update()
    assert league.snapshots == 3
    simulation.update(snapshot=True)  # a fourth snapshot: the oldest retires
    new = max(league.snapshot_step, key=league.snapshot_step.get)
    assert loaded_slots(league, new) and DRAINING in league.slot_state
    first = simulation.update()
    assert first[new] > 0  # games in the first update after it joined
    aimed, dealt = torch.zeros(league.members), torch.zeros(league.members)
    for _ in range(math.ceil(3934 / 128)):
        dealt += simulation.update()
        aimed += simulation.aimed
    share, target = float(dealt[new] / dealt.sum()), float(aimed[new] / aimed.sum())
    sigma = (target * (1 - target) / float(dealt.sum())) ** 0.5
    assert abs(share - target) < 4 * sigma, (share, target, sigma)


@pytest.mark.slow
def test_dealt_shares_converge_to_the_targets():
    """120 updates with fixed synthetic win rates and random game lengths: past the tallies'
    first 20 updates the games dealt to each member match its PFSP share within 0.01, over
    10-update windows within 0.05 total variation, and the league's own measure
    (league/share_distance) stays small."""
    torch.manual_seed(0)
    league, policy, averages = bookkeeping_league(snapshots=3)
    simulation = Simulation(league, policy, averages)
    simulation.rates = torch.tensor([0.2, 0.5, 0.5, 0.3, 0.6, 0.9] + [0.5] * (league.members - 6))
    targets, deals, distances = [], [], []
    for _ in range(120):
        targets.append(league.probabilities())
        before = league.dealt.tolist()
        deals.append(simulation.update())
        distances.append(league.metrics(before)["league/share_distance"])
    target, dealt = torch.stack(targets)[20:], torch.stack(deals)[20:]
    whole = dealt.sum(0) / dealt.sum()
    mean_target = (target * dealt.sum(1, keepdim=True)).sum(0) / dealt.sum()
    assert (whole - mean_target).abs().max() < 0.01, (whole, mean_target)
    for start in range(0, 100, 10):
        games = dealt[start : start + 10]
        realised = games.sum(0) / games.sum()
        aimed = (target[start : start + 10] * games.sum(1, keepdim=True)).sum(0) / games.sum()
        assert 0.5 * (realised - aimed).abs().sum() < 0.05
    assert sum(distances[20:]) / 100 < 0.1
    assert league.summary()["unhoused"] == 0


def test_a_surplus_slot_closes_takes_no_new_games_and_frees_once_its_member_fits(monkeypatch):
    """A member whose target falls holds more slots than it needs: the surplus closes (its
    capacity drops at once, no game beyond it: a draw leaves the member no more games than
    the larger of its capacity and the games it had still running), its games move to the
    member's other slots as they end, and the slot frees once empty."""
    league, policy, averages = bookkeeping_league(snapshots=2)
    simulation = Simulation(league, policy, averages)
    set_win_rates(
        league, {SCRIPTED: 0.99, FIRST_SNAPSHOT: 0.99, FIRST_SNAPSHOT + 1: 0.99, EMA: 0.0}, 1e6
    )
    for _ in range(4):
        simulation.update()
    many = len(loaded_slots(league, EMA))
    assert many >= 3
    set_win_rates(league, {SCRIPTED: 0.0, EMA: 0.99}, 1e6)  # the EMA's share now the floor's
    league.prepare(simulation.league_envs, simulation.slot)
    closing = [slot for slot, state in enumerate(league.slot_state) if state == CLOSING]
    assert closing and all(league.slot_holder[slot] == EMA for slot in closing)
    assert len(loaded_slots(league, EMA)) < many
    assert int(league.member_capacity[EMA]) == len(loaded_slots(league, EMA)) * league.width
    deal = league.draw

    def checked_deal(member, slot, done, generator):
        running = int((member[~done] == EMA).sum())
        capacity = int(league.member_capacity[EMA])
        new_member, new_slot = deal(member, slot, done, generator)
        rows = int((new_member == EMA).sum())
        assert rows <= max(capacity, running)  # never dealt past it
        return new_member, new_slot

    monkeypatch.setattr(league, "draw", checked_deal)
    freed = False
    for _ in range(8):
        simulation.update()
        freed |= all(
            league.slot_state[slot] != CLOSING or league.slot_holder[slot] != EMA
            for slot in closing
        )
    assert freed


def test_shapes_stay_static_as_members_join_and_leave():
    """Snapshots joining and retiring, shares moving, slots loading, closing and draining:
    every device tensor of the league keeps its shape and dtype, and every network table its
    width and entry count (the compiled tick's shapes; test_compiled.py compiles it)."""
    league, policy, averages = bookkeeping_league(
        snapshots=1, snapshot_members=3, recent_snapshots=3
    )
    simulation = Simulation(league, policy, averages, longest=1500)
    shapes = {
        name: (getattr(league, name).shape, getattr(league, name).dtype) for name in League.TENSORS
    }
    tables, states = set(), set()
    for index in range(30):
        simulation.rates = torch.rand(league.members, generator=simulation.generator)
        simulation.update(snapshot=index % 3 == 0)
        for name, shape in shapes.items():
            assert (getattr(league, name).shape, getattr(league, name).dtype) == shape, name
        league.prepare(simulation.league_envs, simulation.slot)
        tables.add((league.table.positions.shape, league.table.count, len(league.table.slots)))
        states.update(league.slot_state)
    assert {(positions, count) for positions, count, _ in tables} == {
        (torch.Size([league.width]), league.slot_count)
    }
    assert len({calls for _, _, calls in tables}) > 1  # the slots run changed
    assert {LOADED, DRAINING, FREE} <= states and league.taken == 11


@pytest.mark.slow
def test_opponents_are_redrawn_only_at_reset():
    config, game_config, policy, opponent, state, carry, generator = small(
        16, game_config=game.GameConfig(training_spawn=True, clock_ticks=5), league=True
    )
    league = opponent.league
    member = add_snapshots(
        league, [model.Policy(model.ModelConfig()) for _ in range(3)], carry.member, carry.slot
    )
    carry = dataclasses.replace(carry, member=member)
    changed_at_reset = 0
    for _ in range(12):
        before, slot = carry.member.clone(), carry.slot.clone()
        rollout = collect(config, game_config, policy, opponent, state, carry, 1, generator)
        state, carry = rollout.state, rollout.carry
        done = rollout.done[0, 8:16]  # seats 8..15 are the league environments
        changed = carry.member != before
        assert not (changed & ~done).any()
        changed_at_reset += int(changed.sum())
        for member, slot in zip(carry.member.tolist(), carry.slot.tolist(), strict=True):
            if member >= 0 and not bool(league.scripted[member]):
                assert league.slot_holder[slot] == member  # moved, if at all, within its own
    assert changed_at_reset > 0


# ---- routing


def test_routing_gives_each_environment_its_own_members_step():
    """network_actions runs every network slot on its own W rows in one batched call; each league
    environment must get the carry its own member's step gives (as if it ran alone), a member
    held by two slots the same from both, and scripted environments keep their carry and take
    the scripted action."""
    torch.manual_seed(0)
    members = [model.Policy(model.ModelConfig()) for _ in range(3)]
    config, game_config, policy, opponent, state, carry, generator = small(16, league=True)
    league = opponent.league
    averages = WeightAverages(members[-1], config)
    add_snapshots(league, members, averages=averages)  # the EMA's weights the last policy's
    by_member = {FIRST_SNAPSHOT + index: member for index, member in enumerate(members)}
    by_member[EMA] = members[-1]
    chosen = [0, FIRST_SNAPSHOT, FIRST_SNAPSHOT + 1, FIRST_SNAPSHOT + 2, FIRST_SNAPSHOT, EMA, 0]
    league._load(
        FIRST_SNAPSHOT + 2,
        league._free_slots()[0],
        league.slot_weights[loaded_slots(league, FIRST_SNAPSHOT + 2)[0]],
    )  # a second slot of the member, by hand (C = L here: level 1 gives none)
    league._sync()
    carry = place(league, carry, chosen + [FIRST_SNAPSHOT + 2])
    duplicate = loaded_slots(league, FIRST_SNAPSHOT + 2)
    assert len(duplicate) == 2
    slot = carry.slot.clone()
    slot[7] = duplicate[1]  # the same member from its second slot
    carry = dataclasses.replace(
        carry,
        slot=slot,
        opponent=torch.randn_like(carry.opponent),
        reset=torch.zeros_like(carry.reset),  # a tick inside the games: the carries count
    )
    league.prepare(8, carry.slot)
    table = league.table
    assert table.positions.shape[0] == league.width == 8  # C = L in the tests' setting
    networks = [index for index, source in enumerate(league.slot_source) if source is not None]
    assert table.slots == networks
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    scripted_action = torch.full((8, state.exists.shape[1], 3), 1)  # the league environments
    action, new_carry = network_actions(config, league, views, carry, scripted_action, generator)
    first = 8
    view = seat_view(views, torch.arange(first, 16), 1 - carry.learner_team[first:])
    for row, member in enumerate(carry.member.tolist()):
        if member == SCRIPTED:
            assert (action[row] == 1).all()
            assert torch.equal(
                new_carry.select(SEAT_AXIS, row), carry.opponent.select(SEAT_AXIS, row)
            )
            continue
        _, _, expected = by_member[member].step(view, carry.opponent, carry.position_offset[first:])
        assert torch.allclose(
            new_carry.select(SEAT_AXIS, row), expected.select(SEAT_AXIS, row), atol=1e-4
        )


def test_the_free_slots_fillers_change_no_move():
    """The batched call runs all S network slots, a slot holding no weights on a filler (the
    first listed slot's); no league environment reads a free slot's rows. The league side's
    move must not depend on the fillers: with every free slot's stacked weights replaced by
    noise, the same actions and carry, bitwise, from the same random stream."""
    torch.manual_seed(0)
    config, game_config, policy, opponent, state, carry, generator = small(16, league=True)
    league = opponent.league
    add_snapshots(league, [model.Policy(model.ModelConfig()) for _ in range(2)])
    carry = place(
        league, carry, [0, FIRST_SNAPSHOT, EMA, FIRST_SNAPSHOT + 1, 0, FIRST_SNAPSHOT, 0, EMA]
    )
    carry = dataclasses.replace(
        carry, opponent=torch.randn_like(carry.opponent), reset=torch.zeros_like(carry.reset)
    )
    league.prepare(8, carry.slot)
    table = league.table
    assert len(table.slots) < table.count == league.slot_count
    free = torch.tensor([index not in table.slots for index in range(table.count)])
    noisy = dataclasses.replace(
        table,
        parameters={
            name: torch.where(
                free.view(-1, *[1] * (value.dim() - 1)), torch.randn_like(value), value
            )
            for name, value in table.parameters.items()
        },
    )
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    scripted_action = torch.full((8, state.exists.shape[1], 3), 1)  # the league environments
    moves = []
    for each in (table, noisy):
        league.table = each
        generator.manual_seed(5)
        moves.append(network_actions(config, league, views, carry, scripted_action, generator))
    (action, new_carry), (noisy_action, noisy_carry) = moves
    assert torch.equal(action, noisy_action)
    assert torch.equal(new_carry, noisy_carry)
    assert not torch.equal(new_carry[:, 1], carry.opponent[:, 1])  # the networks ran


# ---- scripted personas: per-row parameters in the one scripted call


def test_persona_slots_play_their_parameters_in_the_one_scripted_call():
    """The league side of a league game in a persona's slot reads that persona's numbers,
    every other ship the yardstick's (the live side: its teacher is the yardstick), in one
    scripted call; each ship's distribution equals the one of a call where every ship has
    that ship's numbers (to float rounding)."""
    torch.manual_seed(0)
    config, game_config, policy, opponent, state, carry, generator = small(
        8, league=True, league_personas=TWO_PERSONAS
    )
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    first = league.first_persona
    assert league.labels[first:] == ["cautious", "bold"]
    carry = place(league, carry, [first, SCRIPTED, first + 1, EMA])
    rows = scripted_rows(opponent, state, carry)
    other = state.team != carry.learner_team[:, None]
    league_row = torch.tensor([0, 0, 0, 0, 1, 0, 2, 0])  # each environment's league side's row
    row = torch.where(other, league_row[:, None], 0)
    yardstick = scripted.ScriptedConfig()
    choice = explain(yardstick, state, None, rows)
    for index, (_, named) in enumerate((("yardstick", ()), *TWO_PERSONAS)):
        values = {**yardstick.values, **dict(named)}
        mine = row == index
        for name in rows:
            assert torch.allclose(rows[name][mine], torch.tensor(values[name]))
        everyone = {name: torch.full_like(rows[name], values[name]) for name in rows}
        alone = explain(yardstick, state, None, everyone)
        alive = mine & state.exists & state.alive
        assert alive.any()
        assert torch.allclose(choice.joint[alive], alone.joint[alive], atol=1e-5)


def test_persona_members_run_in_collect():
    config, game_config, policy, opponent, state, carry, generator = small(
        8, league=True, league_personas=TWO_PERSONAS
    )
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    carry = place(league, carry, [league.first_persona] * 2 + [league.first_persona + 1] * 2)
    rollout = collect(config, game_config, policy, opponent, state, carry, 3, generator)
    assert torch.equal(rollout.carry.opponent, carry.opponent)  # no network ran there
    assert rollout.action.shape[0] == 3


def test_snapshot_members_run_in_collect_and_update():
    config, game_config, policy, opponent, state, carry, generator = small(6, league=True)
    add_snapshots(opponent.league, [policy], carry.member, carry.slot)
    carry = place(opponent.league, carry, [0, FIRST_SNAPSHOT, FIRST_SNAPSHOT])
    before = carry.opponent.clone()
    rollout = collect(config, game_config, policy, opponent, state, carry, 4, generator)
    after = rollout.carry.opponent
    assert torch.equal(after[:, 0], before[:, 0])  # the scripted member's environment
    assert not torch.equal(after[:, 1:], before[:, 1:])  # the snapshot ran there
    metrics = update(config, policy, make_optimiser(config, policy), rollout, generator=generator)
    assert all(value == value for value in metrics.values())


# ---- a dropped member's games drain


def test_a_dropped_snapshot_finishes_its_running_games_with_its_old_weights():
    """With room for one snapshot, the second replaces the first: the first's running games
    keep their slot and its weights (draining, RETIRED in the tallies) and are not re-dealt;
    the slot frees once those games end."""
    torch.manual_seed(1)
    old, new = model.Policy(model.ModelConfig()), model.Policy(model.ModelConfig())
    config, game_config, policy, opponent, state, carry, generator = small(
        8,
        game_config=game.GameConfig(training_spawn=True, clock_ticks=12),
        league=True,
        snapshot_members=1,
        recent_snapshots=1,
    )
    league = opponent.league
    add_snapshots(league, [old], carry.member, carry.slot)
    carry = place(league, carry, [FIRST_SNAPSHOT, 0, FIRST_SNAPSHOT, 0])
    rollout = collect(config, game_config, policy, opponent, state, carry, 4, generator)
    state, carry = rollout.state, rollout.carry
    old_slot = loaded_slots(league, FIRST_SNAPSHOT)[0]
    playing = carry.slot == old_slot
    assert playing.tolist() == [True, False, True, False]
    member = add_snapshots(league, [new], carry.member, carry.slot)
    carry = dataclasses.replace(carry, member=member)
    assert league.slot_state[old_slot] == DRAINING and league.snapshots == 1
    assert (carry.member[playing] == RETIRED).all() and (carry.slot[playing] == old_slot).all()
    assert old_slot not in loaded_slots(league, FIRST_SNAPSHOT)
    for name, value in old.named_parameters():
        assert torch.equal(league.slot_weights[old_slot][f"policy.{name}"], value)
    # The draining slot still plays: its games' next moves are the old network's.
    league.prepare(4, carry.slot)
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    scripted_action = torch.zeros(4, state.exists.shape[1], 3, dtype=torch.long)  # league envs
    _, new_carry = network_actions(config, league, views, carry, scripted_action, generator)
    view = seat_view(views, torch.arange(4, 8), 1 - carry.learner_team[4:])
    _, _, expected = old.step(view, carry.opponent, carry.position_offset[4:])
    for row in (0, 2):
        assert torch.allclose(
            new_carry.select(SEAT_AXIS, row), expected.select(SEAT_AXIS, row), atol=1e-4
        )
    # Not re-dealt: the games run on to the clock and end; then the slot is free.
    ticks = state.tick[4:][playing].clone()
    assert (ticks > 0).all()
    rollout = collect(config, game_config, policy, opponent, state, carry, 4, generator)
    assert not rollout.done[:, 4:8][:, playing].any()
    state, carry = rollout.state, rollout.carry
    assert (state.tick[4:][playing] == ticks + 4).all()
    assert (carry.slot[playing] == old_slot).all() and (carry.member[playing] == RETIRED).all()
    games = league.games.clone()
    running = playing.clone()
    for _ in range(6):
        rollout = collect(config, game_config, policy, opponent, state, carry, 1, generator)
        state, carry = rollout.state, rollout.carry
        running = running & ~rollout.done[0, 4:8]
        assert (carry.slot[running] == old_slot).all()
        if running.any():
            assert league.slot_state[old_slot] == DRAINING
    assert not running.any()  # both games ended within the clock
    assert (carry.slot != old_slot).all()
    league.prepare(4, carry.slot)
    assert league.slot_state[old_slot] == FREE
    assert league.games.sum() >= games.sum()  # only the other members' games were tallied


# ---- members: the averages


def test_the_averages_join_at_rl_start_and_follow_their_weights():
    """The EMA joins when the league opens (RL's start, before the first snapshot), the
    uniform average once it holds an update; their slots take their new weights after every
    update."""
    config = bookkeeping_config(warmup_steps=0)
    policy = model.Policy(model.ModelConfig())
    averages = WeightAverages(policy, config)
    league = League(config)
    assert league.present.tolist()[:4] == [True, False, False, False]  # BC: the yardstick
    league.open(policy, averages)
    assert league.present[[SCRIPTED, EMA]].all() and not league.present[UNIFORM]
    assert loaded_slots(league, EMA)  # playing from RL's first tick
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(1.0)
    averages.update(policy, adam_steps=1)  # the uniform average now holds an update
    empty = torch.zeros(0, dtype=torch.long)
    league.after_update(policy, averages, 0, 1, empty, empty)
    assert league.present[[SCRIPTED, EMA, UNIFORM]].all() and league.snapshots == 0
    name, _ = next(iter(policy.named_parameters()))
    for member, which in ((EMA, "ema"), (UNIFORM, "uniform")):
        assert loaded_slots(league, member)
        for slot in loaded_slots(league, member):
            assert torch.equal(
                league.slot_weights[slot][f"policy.{name}"], getattr(averages, which)[name]
            )
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(1.0)
    averages.update(policy, adam_steps=2)
    league.after_update(policy, averages, 1, 2, empty, empty)
    for slot in loaded_slots(league, EMA):
        assert torch.equal(league.slot_weights[slot][f"policy.{name}"], averages.ema[name])


# ---- checkpoints


def test_a_league_state_round_trips():
    """state() then load(): the same slots (loaded, closing, draining), routes, tallies,
    snapshots and slot weights."""
    league, policy, averages = bookkeeping_league(snapshots=3)
    simulation = Simulation(league, policy, averages)
    set_win_rates(league, {SCRIPTED: 0.3, FIRST_SNAPSHOT: 0.7, EMA: 0.0})
    simulation.update()
    set_win_rates(league, {EMA: 0.99}, 1e6)
    league.prepare(simulation.league_envs, simulation.slot)
    assert CLOSING in league.slot_state
    restored = League(bookkeeping_config())
    restored.load(league.state(), policy, averages)
    for name in League.TENSORS:
        assert torch.equal(getattr(league, name), getattr(restored, name)), name
    assert restored.slot_state == league.slot_state and restored.slot_source == league.slot_source
    assert restored.stored.keys() == league.stored.keys()
    assert (restored.width, restored.league_envs) == (league.width, league.league_envs)
    for slot, weights in enumerate(league.slot_weights):
        if league.slot_state[slot] != FREE and bool(league.slot_network[slot]):
            for name, value in weights.items():
                assert torch.equal(restored.slot_weights[slot][name], value)


# ---- the schedule and retention


def test_snapshot_steps_are_v2s_league_schedule():
    """v2's LEAGUE_SNAPSHOTS (v2-final:src/bnb/runtime/snapshots.py): 5, 10, 15, 20, 25, 30, 40, 50,
    60, 75, 90, 110, 130 and 160M, then the last gap (30M)."""
    schedule = SnapshotSchedule(
        LearnConfig().league_snapshot_steps, LearnConfig().league_snapshot_period
    )
    expected = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 110, 130, 160, 190, 220, 250]
    assert schedule.points(250 * MILLION) == [step * MILLION for step in expected]
    # A league run at parity (1,048,576 steps an update) snapshots at the first update past each.
    league = League(LearnConfig())
    policy = Tiny()
    averages = WeightAverages(policy, LearnConfig())
    league.open(policy, averages)
    parity = LearnConfig()
    per_update = parity.environments * parity.segments_per_update * parity.segment_ticks
    taken_at = []
    empty = torch.zeros(0, dtype=torch.long)
    for update_index in range(240):
        before, after = update_index * per_update, (update_index + 1) * per_update
        league.after_update(policy, averages, before, after, empty, empty)
        if league.taken > len(taken_at):
            taken_at.append(after)
    assert taken_at == [math.ceil(step * MILLION / per_update) * per_update for step in expected]
    assert league.snapshots == 10  # retention from the 11th (75M)
    assert len(league.stored) == 10  # the dropped snapshots' host weights are let go


@pytest.mark.parametrize(
    ("taken", "ages"),
    [
        (10, list(range(10))),
        (11, list(range(9)) + [10]),
        (26, list(range(9)) + [10, 25]),
        (40, list(range(10)) + [39]),
    ],
)
def test_retention_is_v2s(taken, ages):
    """`retained` in v2-final:src/bnb/league/pool.py, applied after each snapshot (ages from the
    newest; kept sets recorded from v2's function on 2026-11-23)."""
    kept = set()
    for ordinal in range(taken):
        kept = retained(kept | {ordinal}, 8, 3, 12)
    assert sorted(taken - 1 - ordinal for ordinal in kept) == ages


def test_retention_keeps_at_most_the_cap_and_drops_the_oldest_past_it():
    kept = set()
    for ordinal in range(400):
        kept = retained(kept | {ordinal}, 8, 3, 12)
        assert len(kept) <= 12
    capped = retained(set(range(40)), 8, 3, 4)
    assert capped == set(range(36, 40))


def test_the_bf16_table_keeps_the_gru_hidden_weights_float32():
    """linear_weights (the weights the league table stacks in bf16) holds the GRU's input
    projection but not its hidden projection, which the recurrence reads in float32."""
    from bnb.learn.pool import linear_weights
    from bnb.model.agent import template
    from bnb.model.tests.test_model import make_policy

    names = linear_weights(template(make_policy(recurrence="gru")))
    assert any(name.endswith("gru_input.weight") for name in names)
    assert not any("gru_hidden" in name for name in names)
