"""The lopsided league (LearnConfig.lopsided_splits): the rungs' rules, the uneven deals with
the live policy on the smaller side, the per-member controller's direction, the spread of each
game's handicap, the wide rungs up to 3:1 and the default (off) left as it was."""

import dataclasses
import json
import math
import sys

import pytest
import torch

from lean import train
from lean.learn import League, LearnConfig, WeightAverages, collect, load_checkpoint
from lean.learn.pool import (
    SCRIPTED,
    handicap_from_win_rate,
    lopsided_rungs,
    lower_rung,
    rung_log_ratios,
    rung_weights,
    spread_handicap,
)
from lean.learn.rollout import draw_next_episodes, redeal
from lean.learn.tests.setting import small

SPLITS = ((3, 4), (3, 5), (2, 4))
FOUR = dict(team_size_minimum=4, team_size_maximum=4)


def lopsided_config(**overrides) -> LearnConfig:
    settings = {"league_personas": (), "lopsided_splits": SPLITS, **overrides}
    return dataclasses.replace(LearnConfig(), **settings)


def test_the_rungs_keep_the_live_side_within_four_the_game_within_eight_and_the_ratio_capped():
    config = lopsided_config()
    largest, slots = config.team_size_maximum, 2 * config.team_size_maximum
    rungs = lopsided_rungs(config)
    assert rungs == ((largest, largest), *SPLITS)
    for live, league in rungs:
        assert live <= largest and live + league <= slots
        assert league / live <= config.lopsided_ratio_maximum
    for bad in (
        ((5, 3),),  # the live side above team_size_maximum
        ((3, 6),),  # 9 ships in 8 slots
        ((1, 3),),  # ratio 3 above the cap 2
        ((3, 3),),  # not lopsided
        ((3, 5), (3, 4)),  # ratios falling
    ):
        with pytest.raises(ValueError):
            lopsided_rungs(lopsided_config(lopsided_splits=bad))
    with pytest.raises(ValueError):
        lopsided_rungs(lopsided_config(lopsided_ratio_maximum=1.5))  # 3v5 and 2v4 above it


def test_rung_weights_interpolate_in_log_ratio_so_the_mean_is_the_handicap():
    log_ratios = rung_log_ratios(lopsided_rungs(lopsided_config()))
    handicap = torch.tensor([0.0, 0.2, 0.5, 0.9, 1.0, 1.4])
    weights = rung_weights(handicap, log_ratios)
    assert torch.allclose(weights.sum(-1), torch.ones(6))
    mean = (weights * log_ratios).sum(-1)
    assert torch.allclose(mean[:5], handicap[:5], atol=1e-6)
    assert torch.allclose(weights[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(weights[-1], torch.tensor([0.0, 0.0, 0.0, 1.0]))  # past the top


def test_the_handicap_a_win_rate_implies():
    config = lopsided_config()
    rates = torch.tensor([0.3, 0.5, 0.99, 1.0])
    handicap = handicap_from_win_rate(rates, config, 1.0)
    assert handicap[0] == 0.0 and handicap[1] == 0.0
    expected = 400.0 * math.log10(0.99 / 0.01) / config.lopsided_elo_per_doubling
    assert handicap[2].item() == pytest.approx(expected, rel=1e-5)
    assert 0.8 < handicap[3].item() <= 1.0  # p capped at 0.995


def open_league(config: LearnConfig, policy) -> League:
    league = League(config)
    league.open(policy, WeightAverages(policy, config))
    return league


def test_wins_raise_the_handicap_and_losses_lower_it_within_its_range():
    config = lopsided_config()
    _, _, policy, *_ = small(2)
    league = open_league(config, policy)
    member = torch.tensor([SCRIPTED, SCRIPTED, SCRIPTED])
    finished = torch.ones(3, dtype=torch.bool)
    split = torch.zeros(3, dtype=torch.long)
    yes, no = torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool)

    # A game moves the handicap by the step x (its score - the target): a win scores 1, a
    # draw 1/2, a loss 0.
    step, target = config.lopsided_step, config.lopsided_target
    league.record(member, finished, yes, no, split)
    after_wins = league.handicap[SCRIPTED].item()
    assert after_wins == pytest.approx(3 * step * (1.0 - target))
    assert league.split_games[SCRIPTED].tolist() == [3.0, 0.0, 0.0, 0.0]
    assert league.split_score[SCRIPTED].tolist() == [3.0, 0.0, 0.0, 0.0]

    # A draw: no move at the default target of a half.
    league.record(member[:1], finished[:1], no[:1], yes[:1], split[:1])
    after_draw = league.handicap[SCRIPTED].item()
    assert after_draw == pytest.approx(after_wins + step * (0.5 - target))

    league.record(member[:2], finished[:2], no[:2], no[:2], split[:2])  # two losses
    assert league.handicap[SCRIPTED].item() == pytest.approx(after_draw - 2 * step * target)

    for _ in range(10):  # losses never take it below 0
        league.record(member, finished, no, no, split)
    assert league.handicap[SCRIPTED].item() == 0.0
    league.handicap[SCRIPTED] = league.handicap_top
    league.record(member, finished, yes, no, split)  # nor wins above the top rung
    assert league.handicap[SCRIPTED].item() == pytest.approx(league.handicap_top)


def test_the_controller_is_still_before_the_league_opens():
    config = lopsided_config()
    league = League(config)  # the BC stage's league: never opened
    member = torch.tensor([SCRIPTED])
    league.record(
        member, torch.tensor([True]), torch.tensor([True]), torch.tensor([False]), member * 0
    )
    assert league.handicap[SCRIPTED].item() == 0.0


def team_counts(state, learner_team):
    """(live ships, other ships) per environment."""
    exists = state.exists
    live = (exists & (state.team == learner_team[:, None])).sum(-1)
    return live, exists.sum(-1) - live


def test_the_deal_pool_holds_a_block_per_rung_with_the_live_side_smaller():
    config, game_config, policy, opponent, state, carry, generator = small(
        6, league=True, lopsided_splits=SPLITS, **FOUR
    )
    pool = draw_next_episodes(
        config, game_config, policy, opponent, 6, state.exists.shape[1], generator, "cpu"
    )
    rungs = lopsided_rungs(config)
    assert pool.blocks == len(rungs) and pool.learner_team.shape[0] == 6 * len(rungs)
    live, other = team_counts(pool.state, pool.learner_team)
    for block, (live_ships, league_ships) in enumerate(rungs):
        rows = slice(6 * block, 6 * (block + 1))
        assert (live[rows] == live_ships).all() and (other[rows] == league_ships).all()
    assert (live <= config.team_size_maximum).all()
    assert (live + other <= 2 * config.team_size_maximum).all()


@pytest.mark.parametrize("handicap", [0.0, 1.0])
def test_redeal_gives_league_games_their_members_rung_and_self_play_stays_even(handicap):
    envs = 64
    config, game_config, policy, opponent, state, carry, generator = small(
        envs, league=True, lopsided_splits=SPLITS, lopsided_spread=0.0, **FOUR
    )
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    league.handicap.fill_(handicap)
    carry = dataclasses.replace(
        carry,
        next_episodes=draw_next_episodes(
            config, game_config, policy, opponent, envs, state.exists.shape[1], generator, "cpu"
        ),
    )
    done = torch.ones(envs, dtype=torch.bool)
    state, carry = redeal(opponent, state, carry, done, generator)
    live, other = team_counts(state, carry.learner_team)
    self_play = envs // 2
    assert (live[:self_play] == 4).all() and (other[:self_play] == 4).all()
    expected = (4, 4) if handicap == 0.0 else (2, 4)
    assert (live[self_play:] == expected[0]).all() and (other[self_play:] == expected[1]).all()
    assert (carry.split == (0 if handicap == 0.0 else 3)).all()
    assert league.split_dealt.sum().item() == envs - self_play


def test_a_handicap_between_two_rungs_mixes_them():
    envs = 512
    config, game_config, policy, opponent, state, carry, generator = small(
        envs, league=True, lopsided_splits=SPLITS, lopsided_spread=0.0, **FOUR
    )
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    log_ratios = league.log_ratios
    league.handicap.fill_(float(0.25 * log_ratios[1] + 0.75 * log_ratios[2]))
    split = league.draw_splits(
        carry.member, carry.split, torch.ones_like(carry.split, dtype=torch.bool), generator
    )
    assert set(split.tolist()) == {1, 2}
    assert (split == 2).float().mean().item() == pytest.approx(0.75, abs=0.08)


def test_a_lopsided_collect_runs_and_records_its_games():
    config, game_config, policy, opponent, state, carry, generator = small(
        6, league=True, lopsided_splits=SPLITS, **FOUR
    )
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    assert carry.split is not None and (carry.split == 0).all()
    rollout = collect(config, game_config, policy, opponent, state, carry, 3, generator)
    assert rollout.carry.split.shape == carry.member.shape
    blocks = len(lopsided_rungs(config))
    assert rollout.carry.next_episodes.blocks == blocks
    assert rollout.deal_table["position_offset"].shape[0] == 6 + blocks * 6


def test_the_default_deals_and_league_are_as_before():
    config = LearnConfig()
    assert config.lopsided_splits == () and lopsided_rungs(config) == ()
    _, game_config, policy, opponent, state, carry, generator = small(4, league=True)
    league = opponent.league
    assert not league.lopsided and carry.split is None
    assert not any(name.startswith("handicap") for name in league.state())
    assert league.tally_names() == League.TALLIES and league.lopsided_metrics() == {}
    small_config = dataclasses.replace(config, **dict(team_size_minimum=2, team_size_maximum=2))
    pool = draw_next_episodes(
        small_config, game_config, policy, opponent, 4, state.exists.shape[1], generator, "cpu"
    )
    assert pool.blocks == 1 and pool.learner_team.shape[0] == 4


def test_a_lopsided_league_state_round_trips_and_a_fork_starts_from_the_win_rates():
    config = lopsided_config()
    _, _, policy, *_ = small(2)
    league = open_league(config, policy)
    league.handicap[SCRIPTED] = 0.4
    league.split_dealt[SCRIPTED, 2] = 5.0
    state = league.state()
    again = League(config)
    again.load(state, policy, WeightAverages(policy, config))
    assert torch.equal(again.handicap, league.handicap)
    assert torch.equal(again.split_dealt, league.split_dealt)

    # A checkpoint of a run without the controller: each member from its win rate.
    plain = open_league(dataclasses.replace(config, lopsided_splits=()), policy)
    plain.games[SCRIPTED], plain.wins[SCRIPTED] = 100.0, 99.0
    forked = League(config)
    forked.load(plain.state(), policy, WeightAverages(policy, config))
    expected = 400.0 * math.log10(0.99 / 0.01) / 1100.0
    assert forked.handicap[SCRIPTED].item() == pytest.approx(expected, rel=1e-5)
    assert forked.handicap_step.item() == pytest.approx(config.lopsided_step)


# The wide rungs: handicaps up to 3:1 with the live side never below 2 ships.
WIDE = SPLITS + ((2, 5), (2, 6))


def wide_config(**overrides) -> LearnConfig:
    return lopsided_config(lopsided_splits=WIDE, lopsided_ratio_maximum=3.0, **overrides)


def test_the_wide_rungs_reach_three_to_one_with_at_least_two_live_ships():
    config = wide_config()
    rungs = lopsided_rungs(config)
    assert rungs == ((4, 4), *WIDE)
    assert min(live for live, _ in rungs) == 2  # no 1-ship rung
    assert all(live + league <= 2 * config.team_size_maximum for live, league in rungs)
    ratios = [league / live for live, league in rungs]
    assert ratios == sorted(ratios) and ratios[-1] == config.lopsided_ratio_maximum
    assert League(config).handicap_top == pytest.approx(math.log2(ratios[-1]))
    with pytest.raises(ValueError):  # 2v6 is above the default cap of 2
        lopsided_rungs(lopsided_config(lopsided_splits=WIDE))
    with pytest.raises(ValueError):
        lopsided_rungs(wide_config(lopsided_spread=-0.1))


def test_the_controller_clamps_at_the_wide_top_rung():
    config = wide_config()
    _, _, policy, *_ = small(2)
    league = open_league(config, policy)
    member = torch.tensor([SCRIPTED])
    league.handicap[SCRIPTED] = 1.58
    yes, no = torch.tensor([True]), torch.tensor([False])
    for _ in range(10):
        league.record(member, yes, yes, no, torch.tensor([5]))
    assert league.handicap[SCRIPTED].item() == pytest.approx(math.log2(3.0))


def test_the_spread_draw_centres_on_the_handicap_and_clips_at_both_ends():
    top = math.log2(3.0)
    generator = torch.Generator().manual_seed(1)
    games = 200_000
    middle = spread_handicap(torch.full((games,), 0.8), 0.25, top, generator)
    assert middle.mean().item() == pytest.approx(0.8, abs=0.005)
    assert middle.std().item() == pytest.approx(0.25, abs=0.005)
    low = spread_handicap(torch.zeros(games), 0.25, top, generator)
    assert low.min().item() == 0.0
    assert (low == 0.0).float().mean().item() == pytest.approx(0.5, abs=0.01)
    high = spread_handicap(torch.full((games,), top), 0.25, top, generator)
    assert high.max().item() == pytest.approx(top)
    assert (high == high.max()).float().mean().item() == pytest.approx(0.5, abs=0.01)
    state = generator.get_state()
    same = torch.full((5,), 0.3)
    assert spread_handicap(same, 0.0, top, generator) is same  # no draw at spread 0
    assert torch.equal(generator.get_state(), state)


def test_a_spread_games_mean_log_ratio_is_the_handicap():
    config = wide_config()
    league = League(config)
    games = 100_000
    league.handicap.fill_(0.8)
    split = league.draw_splits(
        torch.full((games,), SCRIPTED),
        torch.zeros(games, dtype=torch.long),
        torch.ones(games, dtype=torch.bool),
        torch.Generator().manual_seed(2),
    )
    log_ratio = league.log_ratios[split]
    assert log_ratio.mean().item() == pytest.approx(0.8, abs=0.01)
    # The rungs' own mixing (about 0.3 doublings apart) adds to sigma's spread.
    spread = config.lopsided_spread
    assert spread < log_ratio.std().item() < spread + 0.1
    assert set(split.tolist()) == set(range(len(league.rungs)))
    assert league.split_dealt[SCRIPTED].sum().item() == games


def test_spread_zero_draws_the_rungs_exactly_as_the_interpolation():
    league = League(wide_config(lopsided_spread=0.0))
    games = 4096
    league.handicap.uniform_(0.0, 1.7)
    member = torch.randint(0, league.members, (games,))
    generator = torch.Generator().manual_seed(3)
    state = generator.get_state()
    split = league.draw_splits(
        member, torch.zeros(games, dtype=torch.long), torch.ones(games, dtype=torch.bool), generator
    )
    generator.set_state(state)
    lower, fraction = lower_rung(league.handicap.index_select(0, member), league.log_ratios)
    expected = lower + (torch.rand(games, generator=generator) < fraction).long()
    assert torch.equal(split, expected)


def test_the_wide_deal_pool_has_fixed_shapes_and_redeals_near_the_top_rung():
    envs = 16
    config, game_config, policy, opponent, state, carry, generator = small(
        envs, league=True, lopsided_splits=WIDE, lopsided_ratio_maximum=3.0, **FOUR
    )
    slots = state.exists.shape[1]
    assert slots == 2 * config.team_size_maximum
    blocks = len(lopsided_rungs(config))
    pools = [
        draw_next_episodes(config, game_config, policy, opponent, envs, slots, generator, "cpu")
        for _ in range(2)
    ]
    for pool in pools:  # the same shapes every segment: one compile
        assert pool.blocks == blocks and pool.learner_team.shape == (blocks * envs,)
        assert pool.state.exists.shape == (blocks * envs, slots)
        live, other = team_counts(pool.state, pool.learner_team)
        for block, (live_ships, league_ships) in enumerate(lopsided_rungs(config)):
            rows = slice(envs * block, envs * (block + 1))
            assert (live[rows] == live_ships).all() and (other[rows] == league_ships).all()
    league = opponent.league
    league.open(policy, WeightAverages(policy, config), slot=carry.slot)
    league.handicap.fill_(league.handicap_top)
    carry = dataclasses.replace(carry, next_episodes=pools[0])
    state, carry = redeal(opponent, state, carry, torch.ones(envs, dtype=torch.bool), generator)
    assert state.exists.shape == (envs, slots)
    live, other = team_counts(state, carry.learner_team)
    # At the top the spread falls below it about half the time, onto 2v5 (and lower, rarely).
    assert carry.split.min().item() >= 3
    league_games = slice(envs // 2, envs)
    assert (live[league_games] == 2).all()
    assert set(other[league_games].tolist()) <= {4, 5, 6}


def test_a_checkpoint_without_the_spread_resumes_without_it():
    """A checkpoint saved before the field resumes at train.CHECKPOINT_LEARN_ABSENT's spread
    (none), not at today's default; one saved with the field keeps its own."""
    absent = train.CHECKPOINT_LEARN_ABSENT["lopsided_spread"]
    config = wide_config()
    assert config.lopsided_spread == LearnConfig().lopsided_spread != absent
    saved = dataclasses.asdict(lopsided_config())
    del saved["lopsided_spread"]
    assert train.checkpoint_learn_config(saved).lopsided_spread == absent
    kept = train.checkpoint_learn_config(dataclasses.asdict(config)).lopsided_spread
    assert kept == config.lopsided_spread


def test_a_fork_may_add_rungs_on_top_of_its_checkpoints():
    _, _, policy, *_ = small(2)
    narrow = open_league(lopsided_config(), policy)
    narrow.handicap[SCRIPTED] = 0.9
    narrow.split_games[SCRIPTED, 3] = 7.0
    wide = League(wide_config())
    wide.load(narrow.state(), policy, WeightAverages(policy, wide_config()))
    assert wide.handicap[SCRIPTED].item() == pytest.approx(0.9)
    assert wide.split_games[SCRIPTED].tolist() == [0.0, 0.0, 0.0, 7.0, 0.0, 0.0]
    other = lopsided_config(lopsided_splits=((3, 5), (2, 4)))
    with pytest.raises(ValueError):  # not an extension: the rung indices would change meaning
        League(other).load(narrow.state(), policy, WeightAverages(policy, other))


@pytest.mark.slow
def test_a_smoke_fork_into_the_wide_spread_league_runs(monkeypatch, tmp_path, capsys):
    source, forked = tmp_path / "source", tmp_path / "forked"

    def run(*arguments):
        monkeypatch.setattr(
            sys, "argv", ["lean.train", "--smoke", "--device", "cpu", "--wandb", "off", *arguments]
        )
        train.main()

    run("--stage", "rl", "--team-size", "4", "--updates", "2", "--out", str(source))
    settings = tmp_path / "wide.json"
    learn = {
        "lopsided_splits": [list(split) for split in WIDE],
        "lopsided_ratio_maximum": 3.0,
        "lopsided_spread": 0.25,
        "collect_cuda_graphs": False,  # a speed-only switch a fork may also change
    }
    settings.write_text(json.dumps({"learn": learn}))
    capsys.readouterr()
    fork = ("--fork", str(train.latest_checkpoint(source)), "--out", str(forked), "--updates", "4")
    run(*fork, "--settings", str(settings))
    lines = capsys.readouterr().out.splitlines()
    lopsided = [line for line in lines if " lopsided [" in line]
    assert lopsided and all("2v6:" in line for line in lopsided)
    final = load_checkpoint(train.latest_checkpoint(forked), "cpu")
    assert final["learn_config"]["lopsided_spread"] == 0.25
    assert final["learn_config"]["collect_cuda_graphs"] is False
    assert tuple(tuple(rung) for rung in final["league"]["rungs"]) == ((4, 4), *WIDE)
