"""ModelConfig.ship_attention_nearest: each ship's ship keys limited to itself and its nearest
living allies and enemies."""

import dataclasses
import math
import pickle

import pytest
import torch
import torch.nn.functional as F

import lean.model.policy as policy_module
from lean.model import ModelConfig, Policy
from lean.model.feedforward import SAME_TEAM
from lean.model.policy import GAME_TOKEN_MODES, nearest_ship_keys
from lean.model.tests.test_model import make_obs, make_policy, step_all

NEAREST = (3, 4)


def team_obs(lead, team_size, seed=1, live_fraction=1.0):
    """make_obs with two teams of `team_size`: the first team the viewer's (SAME_TEAM 1)."""
    obs = make_obs(lead, 2 * team_size, seed=seed, live_fraction=live_fraction)
    team = torch.cat([torch.ones(team_size), torch.zeros(team_size)])
    obs.ship[..., SAME_TEAM] = team
    return obs


def masked_copy(policy: Policy, nearest=NEAREST) -> Policy:
    """The same weights under ship_attention_nearest = `nearest`."""
    config = dataclasses.replace(policy.config, ship_attention_nearest=nearest)
    masked = Policy(config)
    masked.load_state_dict(policy.state_dict())
    return masked.eval()


def run_both(policy, obs, ticks, envs, slots):
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[0] = True
    offset = torch.randn(envs, 2, generator=torch.Generator().manual_seed(5)) * 1000.0
    carry = policy.initial_carry(envs, slots, "cpu")
    with torch.no_grad():
        out = policy.sequence(obs, carry, reset, offset)
        steps, _ = step_all(policy, obs, carry, reset, offset)
    return out, steps


def test_the_default_is_off_and_an_old_config_reads_it_as_off():
    assert ModelConfig().ship_attention_nearest is None
    config = ModelConfig()
    state = dict(config.__dict__)
    del state["ship_attention_nearest"]
    restored = ModelConfig.__new__(ModelConfig)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    assert restored.ship_attention_nearest is None
    assert ModelConfig(ship_attention_nearest=[3, 4]).ship_attention_nearest == (3, 4)
    with pytest.raises(ValueError):
        ModelConfig(ship_attention_nearest=(-1, 4))


@pytest.mark.parametrize("mode", GAME_TOKEN_MODES)
@pytest.mark.parametrize("live_fraction", [1.0, 0.6])
def test_at_4v4_the_mask_changes_nothing(mode, live_fraction):
    """Catches a mask that drops a key at the training size: 4v4 gives every ship exactly 3
    allies and 4 enemies (fewer with dead ships), so step and sequence equal the unmasked
    network's."""
    ticks, envs, team_size = 4, 3, 4
    slots = 2 * team_size
    policy = make_policy(game_token=mode)
    masked = masked_copy(policy)
    obs = team_obs((ticks, envs), team_size, live_fraction=live_fraction)
    plain_out, plain_steps = run_both(policy, obs, ticks, envs, slots)
    masked_out, masked_steps = run_both(masked, obs, ticks, envs, slots)
    live = obs.key_mask
    assert torch.allclose(plain_out.logits[live], masked_out.logits[live], atol=1e-5)
    assert torch.allclose(plain_out.value_logits[live], masked_out.value_logits[live], atol=1e-5)
    assert torch.allclose(plain_out.carry, masked_out.carry, atol=1e-5)
    for tick in range(ticks):
        (plain_logits, plain_values), (masked_logits, masked_values) = (
            plain_steps[tick],
            masked_steps[tick],
        )
        assert torch.allclose(plain_logits[live[tick]], masked_logits[live[tick]], atol=1e-5)
        assert torch.allclose(plain_values[live[tick]], masked_values[live[tick]], atol=1e-5)


def brute_force_nearest(pos, team, alive, allies, enemies):
    """(N, N) bool for one environment by explicit sorting."""
    slots = pos.shape[0]
    chosen = torch.eye(slots, dtype=torch.bool)
    for query in range(slots):
        for same, count in ((True, allies), (False, enemies)):
            others = [
                key
                for key in range(slots)
                if key != query and bool(alive[key]) and bool(team[key] == team[query]) == same
            ]
            others.sort(key=lambda key: float((pos[key] - pos[query]).norm()))
            for key in others[:count]:
                chosen[query, key] = True
    return chosen


def test_nearest_ship_keys_matches_sorting_and_keeps_games_apart():
    generator = torch.Generator().manual_seed(3)
    envs, slots = 5, 20
    pos = torch.rand(envs, slots, 2, generator=generator) * 5000.0
    team = torch.rand(envs, slots, generator=generator) < 0.5
    alive = torch.rand(envs, slots, generator=generator) < 0.8
    chosen = nearest_ship_keys(pos, team, alive, *NEAREST)
    for env in range(envs):
        assert torch.equal(
            chosen[env], brute_force_nearest(pos[env], team[env], alive[env], *NEAREST)
        )
    # Packed games: a key of another game is never chosen.
    slot_game = (torch.arange(slots) >= slots // 2).long().expand(envs, slots)
    packed = nearest_ship_keys(pos, team, alive, *NEAREST, slot_game)
    other_game = slot_game[..., :, None] != slot_game[..., None, :]
    assert not (packed & other_game).any()
    half = slots // 2
    for env in range(envs):
        for part in (slice(0, half), slice(half, slots)):
            expected = brute_force_nearest(
                pos[env, part], team[env, part], alive[env, part], *NEAREST
            )
            assert torch.equal(packed[env, part, part], expected)


def record_attention(monkeypatch):
    """Patches the policy's attention call to keep each call's query, key and mask."""
    calls = []
    real = F.scaled_dot_product_attention

    def recording(query, key, value, attn_mask=None, **keywords):
        calls.append((query, key, attn_mask))
        return real(query, key, value, attn_mask=attn_mask, **keywords)

    monkeypatch.setattr(policy_module.F, "scaled_dot_product_attention", recording)
    return calls


def test_at_8v8_outputs_differ_and_no_weight_reaches_a_ship_outside_the_nearest(monkeypatch):
    """Catches a mask that is not applied (8v8: 7 allies and 8 enemies, more than kept) or
    lets weight through to a ship outside the nearest set; the game token and the fields
    stay keys."""
    ticks, envs, team_size = 2, 3, 8
    slots = 2 * team_size
    policy = make_policy()  # game_token "cross": the trunk is the ships, the game a memory row
    masked = masked_copy(policy)
    obs = team_obs((ticks, envs), team_size, live_fraction=0.9)
    plain_out, _ = run_both(policy, obs, ticks, envs, slots)
    calls = record_attention(monkeypatch)
    masked_out, _ = run_both(masked, obs, ticks, envs, slots)
    live = obs.key_mask
    assert not torch.allclose(plain_out.logits[live], masked_out.logits[live], atol=1e-3)

    team = obs.ship[..., SAME_TEAM] > 0.5
    expected = torch.stack(
        [
            torch.stack(
                [
                    brute_force_nearest(obs.pos[t, e], team[t, e], live[t, e], *NEAREST)
                    for e in range(envs)
                ]
            )
            for t in range(ticks)
        ]
    ).flatten(0, 1)  # (T E, N, N)
    expected = expected & live.flatten(0, 1)[:, None, :]
    sequence_calls = [call for call in calls if call[0].shape[0] == ticks * envs]
    assert sequence_calls
    for query, key, mask in sequence_calls:
        logits = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1]) + mask
        weights = torch.softmax(logits, -1)  # (T E, heads, N, N + 1 + F)
        ship_weights = weights[..., :slots]
        assert (ship_weights.masked_select(~expected[:, None]) == 0).all()
        assert (ship_weights.masked_select(expected[:, None]) > 0).all()
        assert (weights[..., slots] > 0).all()  # the game token
        assert (weights[..., slots + 1 :] > 0).all()  # the fields (all in use)
