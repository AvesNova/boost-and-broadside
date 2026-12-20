"""ModelConfig.temporal False: spatial sublayers only, no recurrent state. Each test names the
assumption it guards."""

import pickle

import pytest
import torch

from lean.model import ModelConfig, Policy, parameter_counts
from lean.model.agent import reset_carry
from lean.model.tests.test_game_token import no_keys_batch
from lean.model.tests.test_model import (
    index_obs,
    make_policy,
    step_all,
    training_batch,
    training_loss,
)

SPATIAL_ONLY = {"temporal": False, "blocks": 1, "spatial_per_block": 6}
TEMPORAL_PARAMETERS = 279_808
SPATIAL_PARAMETERS = 295_232


def test_the_default_keeps_its_temporal_sublayers_and_parameters():
    """Catches a default that changes the model every checkpoint was trained as."""
    config = ModelConfig()
    assert config.temporal and config.carry_blocks == config.blocks
    counts = parameter_counts(config)
    assert counts["total"] == 2_248_967
    assert counts["temporal"] == config.blocks * TEMPORAL_PARAMETERS


def test_a_config_pickled_before_the_setting_loads_as_todays_model():
    """Catches a checkpoint whose pickled ModelConfig predates the field loading as another
    model: it reads temporal True and its state dict loads strictly."""
    old = pickle.loads(pickle.dumps(ModelConfig()))
    del old.__dict__["temporal"]
    restored = pickle.loads(pickle.dumps(old))
    assert restored.temporal is True and restored.carry_blocks == ModelConfig().blocks
    Policy(restored).load_state_dict(make_policy().state_dict(), strict=True)


def test_parameter_counts_are_six_spatial_sublayers():
    """Catches a temporal sublayer left in (or a spatial one missing): the trunk is six spatial
    sublayers, the same parameters with blocks 6 x 1 as with 1 x 6."""
    default = parameter_counts(ModelConfig())["total"]
    spatial_only = parameter_counts(ModelConfig(**SPATIAL_ONLY))
    assert spatial_only["temporal"] == 0 and spatial_only["recurrent_cells"] == 0
    assert spatial_only["total"] == default - 2 * TEMPORAL_PARAMETERS + 2 * SPATIAL_PARAMETERS
    assert spatial_only["total"] == 2_279_815
    other = ModelConfig(temporal=False, blocks=6, spatial_per_block=1)
    assert parameter_counts(other)["total"] == spatial_only["total"]


def test_a_trunk_with_no_sublayer_is_refused():
    with pytest.raises(ValueError, match="sublayer"):
        Policy(ModelConfig(temporal=False, spatial_per_block=0))


def test_the_spatial_sublayers_use_six_residual_layers_in_their_initialisation():
    """Catches a depth scale that still counts temporal sublayers: the output projections are
    N(0, (2 / 6) / fan_in)."""
    torch.manual_seed(0)
    policy = Policy(ModelConfig(**SPATIAL_ONLY))
    weights = torch.cat(
        [spatial.mlp_output.weight.flatten() for spatial in policy.blocks[0].spatial]
    )
    hidden = policy.config.mlp_ratio * policy.config.width
    assert weights.std().item() == pytest.approx((2.0 / 6.0 / hidden) ** 0.5, rel=0.02)


def test_the_carry_has_no_blocks_and_the_outputs_their_shapes():
    """Catches a recurrent state kept without temporal sublayers: the carry is empty and step
    and sequence give the default's output shapes."""
    policy = make_policy(**SPATIAL_ONLY)
    default = make_policy()
    obs, reset = no_keys_batch(ticks=4)
    ticks, envs, slots = obs.key_mask.shape
    carry = policy.initial_carry(envs, slots, "cpu")
    assert carry.shape == (0, envs, 1 + slots, 4, policy.config.state_width)
    assert carry.numel() == 0
    with torch.no_grad():
        out = policy.sequence(obs, carry, reset)
        reference = default.sequence(obs, default.initial_carry(envs, slots, "cpu"), reset)
        logits, values, stepped = policy.step(index_obs(obs, 0), carry)
    for name, tensor in out._asdict().items():
        if name == "carry":
            assert tensor.shape == carry.shape
        elif tensor is None:  # an optional head that is off
            assert getattr(reference, name) is None, name
        else:
            assert tensor.shape == getattr(reference, name).shape, name
            assert torch.isfinite(tensor).all(), name
    assert (
        logits.shape == reference.logits[0].shape
        and values.shape == reference.value_logits[0].shape
    )
    assert stepped.shape == carry.shape
    assert reset_carry(carry, torch.ones(envs, dtype=torch.bool)).shape == carry.shape


def test_outputs_do_not_depend_on_the_incoming_carry_or_resets():
    """Catches a recurrent path: a tick's outputs are the same with any incoming carry (the
    default's shape, random) and any resets, and equal the single-tick step on that tick."""
    policy = make_policy(**SPATIAL_ONLY)
    obs, reset = no_keys_batch(ticks=5)
    ticks, envs, slots = obs.key_mask.shape
    offset = torch.randn(envs, 2) * 1000.0
    empty = policy.initial_carry(envs, slots, "cpu")
    noisy = torch.randn(2, envs, 1 + slots, 4, policy.config.state_width)
    with torch.no_grad():
        plain = policy.sequence(obs, empty, reset, offset)
        changed = policy.sequence(obs, noisy, torch.ones_like(reset), offset)
        outputs, stepped = step_all(policy, obs, empty, reset, offset)
    for name, tensor in plain._asdict().items():
        if name != "carry" and tensor is not None:  # None: an optional head that is off
            assert torch.equal(tensor, getattr(changed, name)), name
    assert changed.carry.numel() == 0 and stepped.numel() == 0
    for tick, (logits, values) in enumerate(outputs):
        live = obs.key_mask[tick]
        assert torch.allclose(logits[live], plain.logits[tick][live], atol=1e-4)
        assert torch.allclose(values[live], plain.value_logits[tick][live], atol=1e-4)


def test_a_training_step_runs_on_the_cpu():
    """Catches a mode that does not train: every parameter gets a finite gradient and one
    Adam step lowers the loss on a fixed batch."""
    torch.manual_seed(0)
    policy = Policy(ModelConfig(**SPATIAL_ONLY)).train()
    obs, reset, targets = training_batch()
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        optimiser.zero_grad()
        loss, _, final = training_loss(policy, obs, reset, targets)
        assert final.numel() == 0
        loss.backward()
        dead = [name for name, p in policy.named_parameters() if p.grad is None]
        bad = [name for name, p in policy.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not dead and not bad, (dead, bad)
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], losses
