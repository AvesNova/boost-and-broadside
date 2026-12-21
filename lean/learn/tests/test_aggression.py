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
from lean.learn.training import mixed_advantages, reward_tally, target_pass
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
    """The config's neutral share of the deals (aggression_both_neutral_share) plays every
    ship at 1; the rest draw ln a uniform in [ln aggression_minimum, ln aggression_maximum]:
    one draw per team ("team", every ship of a team the same) or per ship ("ship")."""
    config = LearnConfig(aggression_dial=True, aggression_sampling=sampling)
    low, high = config.aggression_minimum, config.aggression_maximum
    deals, slots = 20_000, 6
    team = torch.tensor([0, 0, 0, 1, 1, 1]).expand(deals, slots)
    aggression = draw_aggression(config, team, torch.Generator().manual_seed(1))
    neutral = (aggression == 1.0).all(-1)
    assert abs(neutral.float().mean().item() - config.aggression_both_neutral_share) < 0.015
    drawn = aggression[~neutral]
    assert (drawn >= low).all() and (drawn <= high).all()
    logs = drawn.log()
    # A uniform's mean and variance: the middle of the range, its width squared over 12.
    assert abs(logs.mean().item() - 0.5 * (math.log(low) + math.log(high))) < 0.01
    assert abs(logs.var().item() - math.log(high / low) ** 2 / 12) < 0.01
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
    levels = len(config.reward_level_names)
    assert torch.equal(aggression_scales(config, torch.ones(4)), torch.ones(4, levels))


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


LEVELS = LearnConfig(aggression_dial=True, aggression_mode="levels")
LEVEL_INPUTS = model.ModelConfig(**LEVELS.aggression_model_fields)


def levels_run(envs: int = 4, sampling: str = "team", **overrides):
    """small()'s run with weights per level and their input."""
    return small(
        envs,
        model_config=model.ModelConfig(
            **dataclasses.replace(LEVELS, **overrides).aggression_model_fields
        ),
        aggression_dial=True,
        aggression_mode="levels",
        aggression_sampling=sampling,
        **overrides,
    )


def test_the_model_fields_follow_the_mode():
    assert LearnConfig().aggression_model_fields == {
        "aggression_input": False,
        "aggression_level_inputs": 0,
    }
    assert LearnConfig(aggression_dial=True).aggression_model_fields == {
        "aggression_input": True,
        "aggression_level_inputs": 0,
    }
    assert LEVELS.aggression_model_fields == {
        "aggression_input": False,
        "aggression_level_inputs": 5,
    }
    four = LearnConfig(
        aggression_dial=True,
        aggression_mode="levels",
        aggression_varied_levels=("damage_dealt", "damage_taken", "kill", "death"),
    )
    assert four.aggression_model_fields["aggression_level_inputs"] == 4


@pytest.mark.parametrize(
    "fields",
    [
        {"aggression_mode": "both"},
        {"aggression_mode": "levels", "aggression_varied_levels": ("kill",)},
        {"aggression_mode": "levels", "aggression_varied_levels": ("kill", "kill")},
        {"aggression_mode": "levels", "aggression_varied_levels": ("kill", "objective")},
    ],
)
def test_the_levels_mode_refuses_bad_settings(fields):
    with pytest.raises(ValueError, match="aggression_"):
        LearnConfig(aggression_dial=True, **fields)


@pytest.mark.parametrize("sampling", ["team", "ship"])
def test_the_level_weights_are_log_uniform_with_geometric_mean_one(sampling):
    """Each ship's five weights: ln w a uniform draw in [ln 0.5, ln 2] less the five draws'
    mean (so their product is 1); a quarter of the deals all 1; per team shared ("team") or
    per ship ("ship")."""
    config = dataclasses.replace(LEVELS, aggression_sampling=sampling)
    deals, slots = 20_000, 6
    team = torch.tensor([0, 0, 0, 1, 1, 1]).expand(deals, slots)
    weights = draw_aggression(config, team, torch.Generator().manual_seed(1))
    assert weights.shape == (deals, slots, 5)
    logs = weights.log()
    assert torch.allclose(logs.sum(-1), torch.zeros(deals, slots), atol=1e-5)
    neutral = (weights == 1.0).all(-1).all(-1)
    assert abs(neutral.float().mean().item() - 0.25) < 0.015
    drawn = logs[~neutral]
    # A uniform's variance (ln 4)^2 / 12, times 4/5 after taking off the mean of five.
    assert abs(drawn.var().item() - 0.8 * math.log(4.0) ** 2 / 12) < 0.01
    assert drawn.abs().max() <= 0.8 * math.log(4.0) + 1e-5
    first, second = weights[~neutral][:, :3], weights[~neutral][:, 3:]
    if sampling == "team":
        assert (first == first[:, :1]).all() and (second == second[:, :1]).all()
        assert (first[:, 0] != second[:, 0]).all(-1).float().mean() > 0.99
    else:
        assert (first[:, 0] != first[:, 1]).all(-1).float().mean() > 0.99
    ones = draw_aggression(config, team[:3], torch.Generator(), False)
    assert torch.equal(ones, torch.ones(3, slots, 5))


def test_the_level_scales_put_each_weight_on_its_level_and_one_elsewhere():
    """aggression_scales in "levels" mode: each varied level takes its column's weight, the
    rest (the outcome when it does not vary) 1; the mix multiplies the advantages so."""
    weights = torch.tensor([[2.0, 0.5, 1.5, 1.0, 0.25]])
    scales = aggression_scales(LEVELS, weights)
    for column, name in enumerate(LEVELS.aggression_varied_levels):
        assert scales[0, LEVELS.level(name)] == weights[0, column]
    four = LearnConfig(
        aggression_dial=True,
        aggression_mode="levels",
        aggression_varied_levels=("damage_dealt", "damage_taken", "kill", "death"),
    )
    scales = aggression_scales(four, weights[:, :4])
    assert scales[0, four.level("outcome")] == 1.0
    assert torch.equal(
        scales[0, [four.level(name) for name in four.aggression_varied_levels]], weights[0, :4]
    )
    advantages = torch.randn(1, len(LEVELS.level_names))
    assert torch.allclose(
        mixed_advantages(LEVELS, advantages, weights),
        advantages * aggression_scales(LEVELS, weights),
    )


def test_the_level_input_at_one_leaves_the_policy_as_without_it_and_the_buffer_fills_rows():
    """ln w = 0 everywhere adds nothing (the outputs of the same weights without the input);
    an observation without the columns takes them from the (K,) buffer on every own-team row."""
    torch.manual_seed(0)
    plain = model.Policy(model.ModelConfig())
    levelled = model.Policy(LEVEL_INPUTS)
    levelled.load_state_dict(plain.state_dict(), strict=False)
    assert levelled.aggression_encoder is None
    assert levelled.aggression_level_encoder.weight.shape[1] == 5
    with torch.no_grad():
        levelled.aggression_level_encoder.weight.normal_()
    _, game_config, _, _, state, _, _ = small(2)
    view = game.observe(game_config, state, 0)
    blank = plain.initial_carry(2, state.exists.shape[1], "cpu")
    zero = dataclasses.replace(
        view,
        ship=torch.cat(
            [view.ship, torch.zeros_like(view.ship[..., :1]).expand(*view.ship.shape[:-1], 5)], -1
        ),
    )
    wanted = plain.step(view, blank)
    for observation in (zero, view):
        for a, b in zip(levelled.step(observation, blank), wanted, strict=True):
            assert torch.allclose(a, b)
    logs = torch.tensor([0.5, -0.2, 0.1, 0.3, -0.7])
    levelled.log_aggression.copy_(logs)
    filled = dataclasses.replace(
        view, ship=torch.cat([view.ship, logs.expand(*view.ship.shape[:-1], 5)], -1)
    )
    tilted = levelled.step(view, blank)
    for a, b in zip(tilted, levelled.step(filled, blank), strict=True):
        assert torch.allclose(a, b)
    assert not torch.allclose(tilted[0], wanted[0])
    with pytest.raises(ValueError, match="exclude"):
        model.ModelConfig(aggression_input=True, aggression_level_inputs=5)


def test_a_levels_rollout_records_the_weights_and_the_target_pass_mixes_them():
    """The levels mode end to end on the CPU: the views carry K columns of ln w on own-team
    rows, the rollout records (T, S, N, K) weights constant within an episode, and the target
    pass mixes them (ones give the plain advantages); the tally logs mean |ln w|."""
    config, game_config, policy, opponent, state, carry, generator = levels_run(4, "ship")
    assert carry.aggression.shape == (*state.exists.shape, 5)
    rollout = collect(config, game_config, policy, opponent, state, carry, 12, generator)
    assert rollout.aggression.shape == (*rollout.reward.shape[:-1], 5)
    assert rollout.observation.ship.shape[-1] == contract.SHIP_FEATURES + 5
    store = RolloutStore.of(rollout)
    index = store.chain_index(4)
    target_pass(config, policy, store, index, None)
    drawn = store.advantage.clone()
    store.data["aggression"] = torch.ones_like(store.data["aggression"])
    target_pass(config, policy, store, index, None)
    neutral = store.advantage.clone()
    del store.data["aggression"]
    target_pass(config, policy, store, index, None)
    assert torch.equal(store.advantage, neutral)
    if not (rollout.aggression == 1.0).all():
        assert not torch.allclose(drawn, neutral)
    own = torch.ones(2, 3, dtype=torch.bool)
    weights = torch.tensor([2.0, 0.5, 1.0, 1.0, 1.0]).expand(2, 3, 5)
    tally = reward_tally(torch.zeros(2, 3, 5), own, weights)
    assert tally[-2] == 0 and torch.isclose(
        tally[-1], torch.tensor(6 * 2 * math.log(2) / 5, dtype=tally.dtype)
    )
