"""The aggression dial (LearnConfig.aggression_dial): the per-ship draws, the input each ship
sees, the rollout's record and the advantages' mix."""

import dataclasses
import math

import pytest
import torch

from lean import contract, game, model
from lean.learn import LearnConfig, collect
from lean.learn.rewards import aggression_scales
from lean.learn.rollout import act, draw_aggression, seats, with_aggression
from lean.learn.store import RolloutStore
from lean.learn.tests.setting import small
from lean.learn.training import mixed_advantages, target_pass
from lean.model.feedforward import SAME_TEAM

DIAL = model.ModelConfig(aggression_input=True)


def dial_run(envs: int = 4, sampling: str = "team", **overrides):
    """small()'s run with the dial on and the dial's input."""
    return small(
        envs,
        model_config=DIAL,
        aggression_dial=True,
        aggression_sampling=sampling,
        **overrides,
    )


@pytest.mark.parametrize("sampling", ["team", "ship"])
def test_the_draws_follow_the_neutral_share_and_the_log_uniform_range(sampling):
    """A quarter of the deals play every ship at 1; the rest draw ln a uniform in [ln 0.5,
    ln 2]: one draw per team ("team", every ship of a team the same) or per ship ("ship")."""
    config = LearnConfig(aggression_dial=True, aggression_sampling=sampling)
    deals, slots = 20_000, 6
    team = torch.tensor([0, 0, 0, 1, 1, 1]).expand(deals, slots)
    aggression = draw_aggression(config, team, torch.Generator().manual_seed(1))
    neutral = (aggression == 1.0).all(-1)
    assert abs(neutral.float().mean().item() - 0.25) < 0.015
    drawn = aggression[~neutral]
    assert (drawn >= 0.5).all() and (drawn <= 2.0).all()
    logs = drawn.log()
    assert abs(logs.mean().item()) < 0.01
    # A uniform's variance: (ln 4)^2 / 12.
    assert abs(logs.var().item() - math.log(4.0) ** 2 / 12) < 0.01
    first, second = drawn[:, :3], drawn[:, 3:]
    if sampling == "team":
        assert (first == first[:, :1]).all() and (second == second[:, :1]).all()
        assert (first[:, 0] != second[:, 0]).float().mean() > 0.99  # the teams draw apart
    else:
        assert (first[:, 0] != first[:, 1]).float().mean() > 0.99


def test_without_draws_every_dial_is_one_and_nothing_is_drawn():
    """The BC stage: every ship at 1, the generator untouched."""
    config = LearnConfig(aggression_dial=True)
    generator = torch.Generator().manual_seed(3)
    before = generator.get_state()
    aggression = draw_aggression(config, torch.zeros(5, 4, dtype=torch.long), generator, False)
    assert torch.equal(aggression, torch.ones(5, 4))
    assert torch.equal(generator.get_state(), before)


def test_each_view_carries_the_own_ships_dials_and_zero_on_the_others():
    """with_aggression: team k's view has ln a of team k's ships in the last Obs.ship column
    and 0 on the other team's rows; a seat's view (seat_view) is its own team's."""
    config, game_config, policy, opponent, state, carry, generator = dial_run(4, "ship")
    aggression = torch.rand(state.exists.shape, generator=generator) + 0.5
    carry = dataclasses.replace(carry, aggression=aggression)
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    marked = with_aggression(views, state.team, aggression)
    for side, view in enumerate(marked):
        assert view.ship.shape[-1] == contract.SHIP_FEATURES + 1
        assert torch.equal(view.ship[..., :-1], views[side].ship)
        expected = torch.where(state.team == side, aggression.log(), 0.0)
        assert torch.allclose(view.ship[..., -1], expected)
    decision = act(config, game_config, policy, opponent, state, carry, generator)
    seat_environment, seat_team = seats(carry.learner_team, 2)
    own_team = state.team.index_select(0, seat_environment) == seat_team[:, None]
    column = decision.observation.ship[..., -1]
    seat_aggression = aggression.index_select(0, seat_environment)
    assert torch.allclose(column, torch.where(own_team, seat_aggression.log(), 0.0))
    assert torch.equal(decision.aggression, seat_aggression)


def test_the_dial_at_one_leaves_the_policy_as_without_the_input():
    """a = 1 everywhere (ln a = 0) adds nothing: a policy with the dial's input gives the
    outputs of the same weights without it, through the column and through the buffer."""
    torch.manual_seed(0)
    plain = model.Policy(model.ModelConfig())
    dialled = model.Policy(DIAL)
    dialled.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        dialled.aggression_encoder.weight.normal_()
    config, game_config, _, _, state, carry, _ = small(2)
    view = game.observe(game_config, state, 0)
    zero = dataclasses.replace(
        view, ship=torch.cat([view.ship, torch.zeros_like(view.ship[..., :1])], -1)
    )
    blank = plain.initial_carry(2, state.exists.shape[1], "cpu")
    wanted = plain.step(view, blank)
    for observation in (zero, view):  # the column at 0, and no column (the buffer's 0)
        got = dialled.step(observation, blank)
        for a, b in zip(got, wanted, strict=True):
            assert torch.allclose(a, b)


def test_own_team_tokens_carry_their_dials_and_enemy_tokens_nothing():
    """ln a is an own-team ship feature at the token's input: a team-mate's dial changes
    another own ship's outputs (through attention); an enemy row's column is ignored."""
    torch.manual_seed(1)
    policy = model.Policy(DIAL)
    with torch.no_grad():
        policy.aggression_encoder.weight.normal_()
    _, game_config, _, _, state, _, _ = small(2)
    view = game.observe(game_config, state, 0)
    own_team = view.ship[..., SAME_TEAM] > 0.5
    own = view.own[0].nonzero().flatten()
    assert len(own) >= 2
    enemy = int((~own_team[0] & view.key_mask[0]).nonzero()[0])
    column = torch.zeros_like(view.ship[..., :1])
    blank = policy.initial_carry(2, state.exists.shape[1], "cpu")

    def outputs(values):
        observation = dataclasses.replace(view, ship=torch.cat([view.ship, values], -1))
        logits, value, _ = policy.step(observation, blank)
        return logits, value

    logits, value = outputs(column)
    mate = column.clone()
    mate[0, int(own[0]), 0] = math.log(2.0)
    mate_logits, mate_value = outputs(mate)
    other = int(own[1])
    assert not torch.equal(mate_logits[0, other], logits[0, other])
    assert not torch.equal(mate_value[0, other], value[0, other])
    hidden = column.clone()
    hidden[0, enemy, 0] = math.log(2.0)
    hidden_logits, hidden_value = outputs(hidden)
    assert torch.equal(hidden_logits, logits) and torch.equal(hidden_value, value)


def test_the_input_needs_the_attention_trunk():
    with pytest.raises(ValueError, match="attention trunk"):
        model.ModelConfig(aggression_input=True, kind="ffn")


def test_the_buffer_plays_every_row_at_the_evaluation_dial():
    """An observation without the column (an evaluation's) takes ln a from log_aggression
    on every own-team row: the same outputs as the column holding it on every row (the enemy
    rows' entries ignored)."""
    torch.manual_seed(2)
    policy = model.Policy(DIAL)
    with torch.no_grad():
        policy.aggression_encoder.weight.normal_()
        policy.log_aggression.fill_(math.log(1.5))
    _, game_config, _, _, state, _, _ = small(2)
    view = game.observe(game_config, state, 1)
    filled = dataclasses.replace(
        view, ship=torch.cat([view.ship, torch.full_like(view.ship[..., :1], math.log(1.5))], -1)
    )
    blank = policy.initial_carry(2, state.exists.shape[1], "cpu")
    for a, b in zip(policy.step(view, blank), policy.step(filled, blank), strict=True):
        assert torch.allclose(a, b)
    assert "log_aggression" not in policy.state_dict()


def test_the_mixed_advantage_scales_gains_up_and_payments_down():
    """mixed_advantages: a = 1 is the plain levels; a = 4 doubles damage_dealt and kill and
    halves damage_taken and death, the outcome as it is; the single critic is never mixed."""
    config = LearnConfig()
    advantages = torch.randn(3, 2, 4, len(config.level_names))
    ones = torch.ones(3, 2, 4)
    assert torch.equal(mixed_advantages(config, advantages, ones), advantages)
    assert torch.equal(mixed_advantages(config, advantages, None), advantages)
    mixed = mixed_advantages(config, advantages, 4.0 * ones)
    for name, factor in (
        ("damage_dealt", 2.0),
        ("kill", 2.0),
        ("damage_taken", 0.5),
        ("death", 0.5),
        ("outcome", 1.0),
    ):
        level = config.level(name)
        assert torch.allclose(mixed[..., level], factor * advantages[..., level])
    single = LearnConfig(single_critic=True)
    total = torch.randn(3, 2, 4, 1)
    assert torch.equal(mixed_advantages(single, total, 4.0 * ones), total)
    scaled_rewards = LearnConfig(aggression_dial=True, aggression_scales_rewards=True)
    assert torch.equal(mixed_advantages(scaled_rewards, advantages, 4.0 * ones), advantages)


@pytest.mark.parametrize("name", ["aggression_scales_rewards", "aggression_in_bc"])
def test_the_dial_switches_need_the_dial(name):
    with pytest.raises(ValueError, match="needs the aggression dial"):
        LearnConfig(**{name: True})
    LearnConfig(aggression_dial=True, **{name: True})


def test_with_scaled_rewards_the_rollout_rewards_and_targets_follow_the_dial():
    """aggression_scales_rewards: the collected rewards are the dial-scaled levels (the same
    rollout without the switch, scaled per row), so the critics' targets depend on the dial."""
    plain_run = dial_run(4, "ship")
    scaled_run = dial_run(4, "ship", aggression_scales_rewards=True)
    rollouts = []
    for config, game_config, policy, opponent, state, carry, generator in (plain_run, scaled_run):
        torch.manual_seed(5)
        rollouts.append(collect(config, game_config, policy, opponent, state, carry, 12, generator))
    plain, scaled = rollouts
    assert torch.equal(plain.aggression, scaled.aggression)
    expected = plain.reward * aggression_scales(scaled_run[0], plain.aggression)
    assert torch.allclose(scaled.reward, expected)


@pytest.mark.parametrize("sampling", ["team", "ship"])
def test_the_rollout_records_each_rows_dial_and_the_target_pass_mixes_with_it(sampling):
    """A collected rollout holds each row's dial (its ship's, constant within an episode) and
    the target pass mixes the levels with it: a record of ones is the plain sum, bit for bit;
    the drawn record changes the advantages; the tallies log the rewards per level and the
    neutral share."""
    config, game_config, policy, opponent, state, carry, generator = dial_run(4, sampling)
    rollout = collect(config, game_config, policy, opponent, state, carry, 12, generator)
    assert rollout.aggression is not None and rollout.aggression.shape == rollout.reward.shape[:-1]
    seat_environment = rollout.seat_environment
    first = carry.aggression.index_select(0, seat_environment)
    unchanged = ~rollout.reset[1:].any(0)  # seats whose games were never re-dealt
    assert torch.equal(
        rollout.aggression[:, unchanged],
        first[None, unchanged].expand_as(rollout.aggression[:, unchanged]),
    )
    store = RolloutStore.of(rollout)
    index = store.chain_index(4)
    _, _, _, drawn_tally = target_pass(config, policy, store, index, None)
    drawn = store.advantage.clone()
    store.data["aggression"] = torch.ones_like(store.data["aggression"])
    _, _, _, neutral_tally = target_pass(config, policy, store, index, None)
    neutral = store.advantage.clone()
    del store.data["aggression"]
    target_pass(config, policy, store, index, None)
    assert torch.equal(store.advantage, neutral)
    if not (rollout.aggression == 1.0).all():
        assert not torch.allclose(drawn, neutral)
    levels = len(config.level_names)
    assert neutral_tally[levels + 1] == neutral_tally[levels]  # every own row neutral
    assert torch.allclose(drawn_tally[:levels], neutral_tally[:levels])  # rewards unscaled


def test_scales_of_one_are_ones():
    """aggression_scales at a = 1: ones on every rewarded level."""
    config = LearnConfig(objective_levels=True)
    assert torch.equal(aggression_scales(config, torch.ones(4)), torch.ones(4, 7))


def test_the_dial_off_draws_nothing_and_records_nothing():
    """The dial off: no dials in the carry, no input column, no record."""
    config, game_config, policy, opponent, state, carry, generator = small(4)
    assert carry.aggression is None
    rollout = collect(config, game_config, policy, opponent, state, carry, 4, generator)
    assert rollout.aggression is None
    assert rollout.observation.ship.shape[-1] == contract.SHIP_FEATURES


def test_the_dial_refuses_packed_games():
    with pytest.raises(ValueError, match="packed"):
        LearnConfig(
            aggression_dial=True,
            size_mix=((2, 1.0), (4, 1.0)),
            packing="fixed_row",
            team_size_maximum=4,
        )
