"""The deal generator: runs of one seed that differ in their policy and its draws see the same
starting games and the same pool of deals each segment (lean.train's DEAL_SEED_OFFSET)."""

import dataclasses

import torch

from lean import game, model, scripted
from lean.learn import LearnConfig, Opponent, collect, start
from lean.learn.tests.setting import SMALL


def run(policy_seed: int, sampling_seed: int, deal_seed: int, segments: int = 2):
    """The start state and each segment's deal pool of a small run: the policy's weights from
    `policy_seed`, its draws from `sampling_seed`, its deals from `deal_seed`."""
    config = dataclasses.replace(LearnConfig(), **SMALL)
    game_config = game.GameConfig(training_spawn=True)
    torch.manual_seed(policy_seed)
    policy = model.Policy(model.ModelConfig())
    opponent = Opponent(scripted.ScriptedConfig())
    generator = torch.Generator().manual_seed(sampling_seed)
    deals = torch.Generator().manual_seed(deal_seed)
    state, carry = start(config, game_config, policy, opponent, 4, generator, deals=deals)
    first = (state.ships.clone(), carry.learner_team.clone(), carry.position_offset.clone())
    pools = []
    for _ in range(segments):
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, deals=deals
        )
        state, carry = rollout.state, rollout.carry
        pool = carry.next_episodes
        pools.append((pool.state.ships.clone(), pool.learner_team.clone(), pool.position_offset))
    return first, pools


def test_one_deal_seed_deals_the_same_games_whatever_the_policy_and_its_draws():
    first_a, pools_a = run(policy_seed=1, sampling_seed=11, deal_seed=5)
    first_b, pools_b = run(policy_seed=2, sampling_seed=22, deal_seed=5)
    for a, b in zip(first_a, first_b, strict=True):
        assert torch.equal(a, b)
    for pool_a, pool_b in zip(pools_a, pools_b, strict=True):
        for a, b in zip(pool_a, pool_b, strict=True):
            assert torch.equal(a, b)


def test_another_deal_seed_deals_other_games():
    first_a, _ = run(policy_seed=1, sampling_seed=11, deal_seed=5, segments=0)
    first_b, _ = run(policy_seed=1, sampling_seed=11, deal_seed=6, segments=0)
    assert not torch.equal(first_a[0], first_b[0])
