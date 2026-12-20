"""ModelConfig.game_token and globals_in_ships. Each test names the assumption it guards."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from lean import contract
from lean.model import ModelConfig, Policy, parameter_counts
from lean.model.policy import GAME_TOKEN_MODES
from lean.model.tests.test_model import index_obs, make_obs, make_policy, step_all

SETTINGS = [(mode, flag) for mode in GAME_TOKEN_MODES for flag in (False, True)]


def no_keys_batch(ticks=4, envs=3, slots=5, fields=3):
    """Environment 0 has every ship dead and no field in use on every tick."""
    obs = make_obs((ticks, envs), slots, fields=fields)
    obs.key_mask[:, 0] = False
    obs.field_mask[:, 0] = False
    obs.key_mask[:, 1:, 0] = True
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[2, 1] = True
    return obs, reset


def test_the_defaults():
    """Catches a default changed by accident: the cross-only game token, no globals in ships."""
    config = ModelConfig()
    assert config.game_token == "cross" and not config.globals_in_ships
    assert not config.game_token_in_trunk


def test_a_config_pickled_before_the_settings_loads_as_todays_model():
    """Catches a checkpoint whose pickled ModelConfig predates the two fields failing to load
    or loading as another model (the "full" game token it was built with, not the default)."""
    config = ModelConfig()
    old = pickle.loads(pickle.dumps(config))
    del old.__dict__["game_token"], old.__dict__["globals_in_ships"]
    restored = pickle.loads(pickle.dumps(old))
    assert restored.game_token == "full" and restored.globals_in_ships is False
    state = make_policy().state_dict()
    torch.manual_seed(1)
    Policy(restored).load_state_dict(state, strict=True)


def test_parameter_counts():
    """Catches a mode with weights it should not have (or missing ones): the game projection
    (12,288 parameters at the default position code and width) is gone in "none" and replaced
    by a constant as wide as a first projection's output (twice the width) in "register";
    globals_in_ships widens the ship projection's input by the globals' features."""
    config = ModelConfig()
    first_width = 2 * config.width  # a first projection's output (Encoder.shared's input)
    encoder = Policy(ModelConfig(game_token="full")).encoder
    assert encoder.shared.in_features == first_width
    game_projection = sum(parameter.numel() for parameter in encoder.game.parameters())
    assert game_projection > 0
    counts = {
        setting: parameter_counts(ModelConfig(game_token=setting[0], globals_in_ships=setting[1]))[
            "total"
        ]
        for setting in SETTINGS
    }
    assert counts[("full", False)] == 2_248_967
    assert counts[("cross", False)] == 2_248_967
    assert counts[("none", False)] == 2_248_967 - game_projection
    assert counts[("register", False)] == 2_248_967 - game_projection + first_width
    for mode in GAME_TOKEN_MODES:
        widened = contract.GLOBAL_FEATURES * first_width
        assert counts[(mode, True)] == counts[(mode, False)] + widened


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="game_token"):
        Policy(ModelConfig(game_token="half"))


@pytest.mark.parametrize("mode,globals_in_ships", SETTINGS)
def test_forward_and_backward_are_finite_with_no_key_in_an_environment(mode, globals_in_ships):
    """Catches a query with no key (a NaN softmax): an environment with every ship dead and no
    field in use gives finite outputs on every row, finite gradients, and every parameter a
    gradient."""
    policy = make_policy(game_token=mode, globals_in_ships=globals_in_ships).train()
    obs, reset = no_keys_batch()
    ticks, envs, slots = obs.key_mask.shape
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape).requires_grad_(True)
    out = policy.sequence(obs, carry, reset, torch.randn(envs, 2) * 1000.0)
    for name, tensor in out._asdict().items():
        assert tensor is None or torch.isfinite(tensor).all(), name
    live = obs.key_mask
    loss = (
        out.logits[live].logsumexp(-1).mean()
        + out.value_logits[live].square().mean()
        + out.next_state[live].square().mean()
        + out.hit[live].square().mean()
        + out.incoming[live].square().mean()
        + out.damage[live].square().mean()
        + out.seen[live].square().mean()
        + out.carry.square().mean()
    )
    loss.backward()
    assert torch.isfinite(carry.grad).all()
    dead = [name for name, p in policy.named_parameters() if p.grad is None]
    bad = [name for name, p in policy.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not dead and not bad, (dead, bad)


@pytest.mark.parametrize("mode", GAME_TOKEN_MODES)
def test_sequence_equals_repeated_steps(mode):
    """Catches a mode whose learner forward differs from the rollout's; the carry keeps the
    1 + N layout, row 0 zero without a game trunk token."""
    policy = make_policy(game_token=mode, globals_in_ships=True)
    obs, reset = no_keys_batch(ticks=5)
    ticks, envs, slots = obs.key_mask.shape
    offset = torch.randn(envs, 2) * 1000.0
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad():
        out = policy.sequence(obs, carry, reset, offset)
        outputs, stepped = step_all(policy, obs, carry, reset, offset)
    for tick, (logits, values) in enumerate(outputs):
        live = obs.key_mask[tick]
        assert torch.allclose(logits[live], out.logits[tick][live], atol=1e-4)
        assert torch.allclose(values[live], out.value_logits[tick][live], atol=1e-4)
    # float32 rounding: the scan sums in another order (up to 1.5e-5 measured)
    assert torch.allclose(stepped, out.carry, atol=1e-4)
    assert out.carry.shape == carry.shape
    if mode in ("cross", "none"):
        assert (out.carry[:, :, 0] == 0).all() and (stepped[:, :, 0] == 0).all()


@pytest.mark.parametrize("mode", GAME_TOKEN_MODES)
def test_the_globals_reach_the_ships_by_the_mode(mode):
    """Catches the globals read where the mode says they are not (or not read where they
    are): through the game token in "full" and "cross", nowhere in "none" and "register"
    without globals_in_ships, always with it."""
    obs = make_obs((1, 3), 5)
    obs.key_mask[:] = True
    other = SimpleNamespace(**vars(obs))
    other.globals = obs.globals + 1.0
    for flag in (False, True):
        policy = make_policy(game_token=mode, globals_in_ships=flag)
        carry = policy.initial_carry(3, 5, "cpu")
        with torch.no_grad():
            first = policy.step(index_obs(obs, 0), carry)[0]
            second = policy.step(index_obs(other, 0), carry)[0]
        reads = flag or mode in ("full", "cross")
        assert (first - second).abs().max() > 1e-4 if reads else torch.equal(first, second)


def test_the_cross_game_token_is_never_a_query():
    """Catches a "cross" game token updated by the blocks: its map memory row is the encoder's
    output alone, and the ships' outputs do not depend on a carry row 0."""
    policy = make_policy(game_token="cross")
    obs = make_obs((1, 2), 4)
    carry = policy.initial_carry(2, 4, "cpu")
    noisy = carry.clone()
    noisy[:, :, 0] = torch.randn_like(noisy[:, :, 0])
    with torch.no_grad():
        plain = policy.step(index_obs(obs, 0), carry)
        changed = policy.step(index_obs(obs, 0), noisy)
    assert torch.equal(plain[0], changed[0]) and torch.equal(plain[2], changed[2])


@pytest.mark.parametrize("mode", GAME_TOKEN_MODES)
def test_the_body_frame_and_key_scaling_run_in_every_mode(mode):
    """Catches a mode that breaks the body frame's poses or the key count's logarithm (a
    query with no key would give ln 0)."""
    policy = make_policy(game_token=mode, body_frame=True, attention_scales_with_keys=True)
    obs, reset = no_keys_batch()
    ticks, envs, slots = obs.key_mask.shape
    with torch.no_grad():
        out = policy.sequence(obs, policy.initial_carry(envs, slots, "cpu"), reset)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.value_logits).all()
