"""The opponent-win-rate critic's input and encoder (lean.model.opponent) and its place in the
policy: the value head alone reads it."""

import math
from types import SimpleNamespace

import pytest
import torch

from lean.model import ModelConfig, Policy
from lean.model.opponent import WIN_RATE_FLOOR, OpponentWinRateEncoder, win_rate_logit
from lean.model.tests.test_model import make_obs, make_policy
from lean.model.tests.test_privileged import live_encoder as live_privileged
from lean.model.tests.test_privileged import make_record


def live_encoder(policy: Policy) -> Policy:
    """The policy with its opponent-win-rate encoder away from its zero start."""
    with torch.no_grad():
        policy.opponent_win_rate_encoder.output.weight.normal_(std=0.5)
        policy.opponent_win_rate_encoder.output.bias.normal_(std=0.5)
    return policy


def test_the_logit_is_clamped_and_centred():
    rates = torch.tensor([0.0, 0.5, 1.0, 0.75])
    expected = [
        math.log(WIN_RATE_FLOOR / (1 - WIN_RATE_FLOOR)),
        0.0,
        math.log((1 - WIN_RATE_FLOOR) / WIN_RATE_FLOOR),
        math.log(3.0),
    ]
    torch.testing.assert_close(win_rate_logit(rates), torch.tensor(expected))


def test_a_fresh_encoder_adds_nothing():
    encoder = OpponentWinRateEncoder(16)
    term = encoder(torch.tensor([[0.1, 0.9], [0.5, 0.3]]))
    assert term.shape == (2, 2, 1, 16) and (term == 0).all()


def test_the_option_is_off_by_default_and_adds_no_parameters():
    assert ModelConfig().opponent_win_rate_critic is False
    off, on = make_policy(), make_policy(opponent_win_rate_critic=True)
    assert off.opponent_win_rate_encoder is None
    added = set(on.state_dict()) - set(off.state_dict())
    assert added and all(name.startswith("opponent_win_rate_encoder.") for name in added)
    assert set(off.state_dict()) <= set(on.state_dict())


def test_a_fresh_option_gives_the_plain_critics_outputs():
    """The encoder starts at zero: with the same weights elsewhere, the policy with the option
    on and a win rate gives what the policy without it gives (an earlier checkpoint loads into
    it with only the encoder missing)."""
    off, on = make_policy(), make_policy(opponent_win_rate_critic=True)
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("opponent_win_rate_encoder.") for name in missing)
    obs = make_obs((3,), 6)
    carry = torch.randn(off.initial_carry(3, 6, "cpu").shape)
    expected = off.step(obs, carry)
    given = on.step(obs, carry, opponent_win_rate=torch.tensor([0.5, 0.05, 0.97]))
    for one, other in zip(given, expected, strict=True):
        torch.testing.assert_close(one, other, rtol=1e-5, atol=1e-6)


def test_the_win_rate_reaches_the_value_logits_only():
    """Two win rates give identical policy logits, auxiliary outputs and carries (the same
    weights, the same path) and different values; the option off gives the same policy logits
    within rounding."""
    policy = live_encoder(make_policy(opponent_win_rate_critic=True))
    obs = make_obs((4, 3), 6)
    carry = torch.randn(policy.initial_carry(3, 6, "cpu").shape)
    reset = torch.zeros(4, 3, dtype=torch.bool)
    low = policy.sequence(obs, carry, reset, opponent_win_rate=torch.full((4, 3), 0.2))
    high = policy.sequence(obs, carry, reset, opponent_win_rate=torch.full((4, 3), 0.9))
    for name in ("logits", "next_state", "hit", "carry", "incoming", "damage", "seen"):
        assert torch.equal(getattr(low, name), getattr(high, name)), name
    assert (low.value_logits - high.value_logits).abs().max() > 1e-3

    off = make_policy()
    off.load_state_dict(policy.state_dict(), strict=False)
    plain = off.sequence(obs, carry, reset)
    for name in ("logits", "next_state", "hit", "carry", "incoming", "damage", "seen"):
        torch.testing.assert_close(
            getattr(low, name), getattr(plain, name), rtol=1e-5, atol=1e-5, msg=name
        )


def test_each_seat_reads_its_own_rate():
    """A seat's values depend on its own rate only (the term is per environment row)."""
    policy = live_encoder(make_policy(opponent_win_rate_critic=True))
    obs = make_obs((3,), 6)
    carry = torch.randn(policy.initial_carry(3, 6, "cpu").shape)
    _, first, _ = policy.step(obs, carry, opponent_win_rate=torch.tensor([0.5, 0.2, 0.8]))
    _, second, _ = policy.step(obs, carry, opponent_win_rate=torch.tensor([0.5, 0.6, 0.8]))
    assert torch.equal(first[0], second[0]) and torch.equal(first[2], second[2])
    assert (first[1] - second[1]).abs().max() > 1e-3


def test_step_and_sequence_agree_with_a_win_rate():
    policy = live_encoder(make_policy(opponent_win_rate_critic=True))
    obs = make_obs((1, 3), 5)
    rate = torch.tensor([[0.3, 0.5, 0.7]])
    carry = torch.randn(policy.initial_carry(3, 5, "cpu").shape)
    whole = policy.sequence(
        obs, carry, torch.zeros(1, 3, dtype=torch.bool), opponent_win_rate=rate
    )
    tick = type(obs)(**{name: value[0] for name, value in vars(obs).items()})
    _, value_logits, _ = policy.step(tick, carry, opponent_win_rate=rate[0])
    torch.testing.assert_close(value_logits, whole.value_logits[0], rtol=1e-5, atol=1e-6)


def test_the_input_is_required_unless_acting_only_and_refused_without_the_option():
    policy = Policy(ModelConfig(opponent_win_rate_critic=True))
    obs = make_obs((3, 2), 5)
    carry = policy.initial_carry(2, 5, "cpu")
    reset = torch.zeros(3, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="opponent_win_rate"):
        policy.sequence(obs, carry, reset)
    step_obs = SimpleNamespace(**{name: value[0] for name, value in vars(obs).items()})
    with pytest.raises(ValueError, match="opponent_win_rate"):
        policy.step(step_obs, carry)
    logits, _, _ = policy.step(step_obs, carry, acting_only=True)
    assert logits.shape[:2] == (2, 5)
    plain = make_policy()
    with pytest.raises(ValueError, match="opponent-win-rate"):
        plain.step(step_obs, carry, opponent_win_rate=torch.full((2,), 0.5))


def test_both_critic_options_add_their_terms():
    """With the privileged critic too, the value head reads both terms: each moves the value,
    and with both encoders at zero the values are the plain critic's."""
    both = make_policy(privileged_critic=True, opponent_win_rate_critic=True)
    obs = make_obs((3,), 6)
    carry = torch.randn(both.initial_carry(3, 6, "cpu").shape)
    record = make_record((3,), 6)
    rate = torch.tensor([0.5, 0.2, 0.9])
    _, fresh, _ = both.step(obs, carry, privileged=record, opponent_win_rate=rate)
    _, plain, _ = both.step(obs, carry, acting_only=True)
    torch.testing.assert_close(fresh, plain, rtol=1e-5, atol=1e-5)
    live_privileged(live_encoder(both))
    _, given, _ = both.step(obs, carry, privileged=record, opponent_win_rate=rate)
    _, other_rate, _ = both.step(obs, carry, privileged=record, opponent_win_rate=1.0 - rate)
    _, other_record, _ = both.step(
        obs, carry, privileged=make_record((3,), 6, seed=5), opponent_win_rate=rate
    )
    assert (given - other_rate).abs().max() > 1e-3
    assert (given - other_record).abs().max() > 1e-3
