"""The privileged critic's record and encoder (lean.model.privileged) and its place in the
policy: the value head alone reads it."""

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

from lean import game
from lean.model import ModelConfig, Policy
from lean.model.privileged import (
    ENEMY,
    PAIR_FEATURES,
    PRIVILEGED_COLUMNS,
    RANGE_SCALE,
    PrivilegedEncoder,
    privileged_record,
)
from lean.model.tests.test_model import make_obs, make_policy

COLUMNS = len(PRIVILEGED_COLUMNS)


def make_record(lead: tuple[int, ...], slots: int, seed: int = 2) -> torch.Tensor:
    """A record with about half the slots living enemies, the other rows zero."""
    generator = torch.Generator().manual_seed(seed)
    record = torch.randn(*lead, slots, COLUMNS, generator=generator)
    record[..., :2] *= 2000.0
    record[..., 4:6] *= 150.0
    enemy = torch.rand(*lead, slots, generator=generator) < 0.5
    record[..., ENEMY] = 1.0
    return record * enemy[..., None]


def live_encoder(policy: Policy) -> Policy:
    """The policy with its privileged encoder's last layer away from its zero start."""
    with torch.no_grad():
        policy.privileged_encoder.output.weight.normal_(std=0.1)
        policy.privileged_encoder.output.bias.normal_(std=0.1)
    return policy


def test_the_option_is_off_by_default_and_adds_no_parameters():
    assert ModelConfig().privileged_critic is False
    off, on = make_policy(), make_policy(privileged_critic=True)
    assert off.privileged_encoder is None
    added = set(on.state_dict()) - set(off.state_dict())
    assert added and all(name.startswith("privileged_encoder.") for name in added)
    assert set(off.state_dict()) <= set(on.state_dict())


def test_a_fresh_privileged_critic_gives_the_fogged_critics_outputs():
    """The encoder's last layer starts at zero: with the same weights elsewhere, the policy
    with the option on and a record gives what the policy without it gives."""
    off, on = make_policy(), make_policy(privileged_critic=True)
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("privileged_encoder.") for name in missing)
    obs = make_obs((3,), 6)
    carry = torch.randn(off.initial_carry(3, 6, "cpu").shape)
    expected = off.step(obs, carry)
    given = on.step(obs, carry, privileged=make_record((3,), 6))
    for one, other in zip(given, expected, strict=True):
        torch.testing.assert_close(one, other, rtol=1e-5, atol=1e-6)


def test_the_privileged_term_reaches_the_value_logits_only():
    policy = live_encoder(make_policy(privileged_critic=True))
    obs = make_obs((4, 3), 6)
    carry = torch.randn(policy.initial_carry(3, 6, "cpu").shape)
    reset = torch.zeros(4, 3, dtype=torch.bool)
    plain = policy.sequence(obs, carry, reset, acting_only=True)
    given = policy.sequence(obs, carry, reset, privileged=make_record((4, 3), 6))
    # The policy head alone (HeadGroup.head) against both heads in one projection: the same
    # within rounding (the matmul's blocking differs with the thread count).
    for name in ("logits", "next_state", "hit", "carry", "incoming", "damage", "seen"):
        torch.testing.assert_close(
            getattr(given, name), getattr(plain, name), rtol=1e-5, atol=1e-5, msg=name
        )
    assert (given.value_logits - plain.value_logits).abs().max() > 1e-3
    # Another record moves the values again: they read the record itself.
    other = policy.sequence(obs, carry, reset, privileged=make_record((4, 3), 6, seed=3))
    assert (other.value_logits - given.value_logits).abs().max() > 1e-3


def test_step_and_sequence_agree_with_a_record():
    policy = live_encoder(make_policy(privileged_critic=True))
    obs = make_obs((1, 3), 5)
    record = make_record((1, 3), 5)
    carry = torch.randn(policy.initial_carry(3, 5, "cpu").shape)
    whole = policy.sequence(obs, carry, torch.zeros(1, 3, dtype=torch.bool), privileged=record)
    tick = type(obs)(**{name: value[0] for name, value in vars(obs).items()})
    _, value_logits, _ = policy.step(tick, carry, privileged=record[0])
    torch.testing.assert_close(value_logits, whole.value_logits[0], rtol=1e-5, atol=1e-6)


def test_a_record_for_a_policy_without_the_option_raises():
    policy = make_policy()
    obs = make_obs((2,), 4)
    with pytest.raises(ValueError, match="privileged"):
        policy.step(obs, policy.initial_carry(2, 4, "cpu"), privileged=make_record((2,), 4))


@pytest.mark.parametrize("stop", [False, True])
def test_stop_gradient_keeps_the_value_loss_out_of_the_trunk(stop):
    """privileged_stop_gradient: the value logits' gradient reaches the value head and the
    privileged encoder and, only without it, the trunk; the policy logits' gradient reaches the
    trunk either way."""
    policy = live_encoder(make_policy(privileged_critic=True, privileged_stop_gradient=stop))
    obs = make_obs((2, 3), 6)
    carry = policy.initial_carry(3, 6, "cpu")
    outputs = policy.sequence(
        obs, carry, torch.zeros(2, 3, dtype=torch.bool), privileged=make_record((2, 3), 6)
    )
    names = [name for name, _ in policy.named_parameters()]
    parameters = list(policy.parameters())

    def reached(output: torch.Tensor) -> set[str]:
        gradients = torch.autograd.grad(
            output.sum(), parameters, allow_unused=True, retain_graph=True
        )
        return {
            name.split(".")[0]
            for name, gradient in zip(names, gradients, strict=True)
            if gradient is not None and gradient.abs().sum() > 0
        }

    trunk = {"encoder", "blocks"}
    value = reached(outputs.value_logits)
    assert {"heads", "privileged_encoder"} <= value
    assert (trunk & value) == (set() if stop else trunk)
    assert trunk <= reached(outputs.logits)


def test_only_the_living_enemies_enter_the_encoding():
    """Rows without the enemy flag weigh nothing, whatever they hold; the pooling does not
    depend on the enemies' slot order; a ship with no living enemy gets the last layer's bias."""
    torch.manual_seed(0)
    encoder = PrivilegedEncoder(16, 8)
    with torch.no_grad():
        encoder.output.weight.normal_()
        encoder.output.bias.normal_()
    obs = make_obs((3,), 6)
    record = make_record((3,), 6)
    base = encoder(obs.pos, obs.heading, record)
    assert base.shape == (3, 6, 8)

    noisy = record.clone()
    others = record[..., ENEMY] < 0.5
    noisy[..., :ENEMY][others] = torch.randn(int(others.sum()), ENEMY) * 1000.0
    torch.testing.assert_close(encoder(obs.pos, obs.heading, noisy), base)

    order = torch.tensor([3, 0, 5, 1, 4, 2])
    torch.testing.assert_close(
        encoder(obs.pos, obs.heading, record[:, order]), base, rtol=1e-5, atol=1e-5
    )

    empty = encoder(obs.pos, obs.heading, torch.zeros_like(record))
    torch.testing.assert_close(empty, encoder.output.bias.expand_as(empty))


def test_the_pair_features_are_in_each_ships_own_frame():
    """Moving and turning the whole scene leaves the features unchanged; an enemy straight
    ahead at a known range reads as such."""
    encoder = PrivilegedEncoder(16, 8)
    obs = make_obs((2,), 5)
    record = make_record((2,), 5)
    base = encoder.pair_features(obs.pos, obs.heading, record)
    assert base.shape == (2, 5, 5, PAIR_FEATURES)

    angle, shift = 0.7, torch.tensor([310.0, -120.0])
    cos, sin = math.cos(angle), math.sin(angle)

    def turned(x, y):
        return cos * x - sin * y, sin * x + cos * y

    pos = torch.stack(turned(obs.pos[..., 0], obs.pos[..., 1]), -1) + shift
    moved = record.clone()
    moved[..., 0], moved[..., 1] = turned(record[..., 0], record[..., 1])
    moved[..., :2] += shift
    moved[..., 2], moved[..., 3] = turned(record[..., 2], record[..., 3])
    moved[..., 4], moved[..., 5] = turned(record[..., 4], record[..., 5])
    features = encoder.pair_features(pos, obs.heading + angle, moved)
    enemy = (record[..., ENEMY] > 0.5)[:, None, :].expand(2, 5, 5)
    torch.testing.assert_close(features[enemy], base[enemy], rtol=1e-3, atol=1e-3)

    # One ship at the origin heading along +y, one enemy half the range scale up the y axis
    # flying +x.
    share = 0.5
    ahead = torch.zeros(1, 2, COLUMNS)
    ahead[0, 1] = torch.tensor([0.0, share * RANGE_SCALE, 1.0, 0.0, 100.0, 0.0, 0.5, 0.25, 1.0])
    row = encoder.pair_features(torch.zeros(1, 2, 2), torch.tensor([[math.pi / 2, 0.0]]), ahead)[
        0, 0, 1
    ]
    along, across, distance, unit_along, unit_across = row[:5].tolist()
    assert along == pytest.approx(math.log1p(share)) and distance == pytest.approx(along)
    assert across == pytest.approx(0.0, abs=1e-6) and unit_across == pytest.approx(0.0, abs=1e-6)
    assert unit_along == pytest.approx(1.0)
    # The enemy's nose and velocity point to the ship's right (negative across).
    assert row[5].item() == pytest.approx(0.0, abs=1e-6) and row[6].item() == pytest.approx(-1.0)
    assert row[7].item() == pytest.approx(0.0, abs=1e-6) and row[8].item() < 0
    assert row[9:].tolist() == pytest.approx([0.5, 0.25])


def test_the_record_holds_the_true_enemies_whatever_the_fog():
    """privileged_record against the game: each seat's living enemies carry their true
    position and state, every other row is zero, and an enemy hidden from the fogged view
    (some ticks after the deal's reveal) is still in it at its true position."""
    config = game.GameConfig(training_spawn=True)
    assert config.fog
    envs = 5
    state = game.reset(
        config, envs, torch.full((envs, 2), 3), torch.Generator().manual_seed(0), "cpu"
    )
    state = dataclasses.replace(state, flags=state.flags.clone())
    state.alive[0, 0] = False  # one dead ship: a living enemy of neither team
    seat_environment = torch.arange(envs).repeat(2)
    seat_team = torch.arange(2).repeat_interleave(envs)
    record = privileged_record(state, seat_environment, seat_team)
    assert record.shape == (2 * envs, state.exists.shape[1], COLUMNS)
    assert record.dtype == torch.float32

    team = state.team.index_select(0, seat_environment)
    alive = state.alive.index_select(0, seat_environment)
    enemy = (team != seat_team[:, None]) & alive
    assert torch.equal(record[..., ENEMY] > 0.5, enemy)
    assert enemy.any(-1).all() and (record[~enemy] == 0).all()
    for column, name in enumerate(("x", "y", "heading_cos", "heading_sin")):
        true = getattr(state, name).index_select(0, seat_environment)
        assert torch.equal(record[..., column][enemy], true[enemy]), name
    energy = (state.energy * state.constants["inverse_max_energy"]).index_select(
        0, seat_environment
    )
    torch.testing.assert_close(
        record[..., PRIVILEGED_COLUMNS.index("energy")][enemy], energy[enemy]
    )

    # Some ticks after the deal's reveal, flying straight without firing: the enemies out of
    # team 0's sight are hidden from its fogged view, and the record has them where they are.
    for _ in range(30):
        action = torch.zeros(envs, state.exists.shape[1], 3, dtype=torch.long)
        action[..., 1] = 1
        state, _ = game.tick(config, state, action, torch.Generator().manual_seed(1))
    record = privileged_record(state, seat_environment, seat_team)
    view = game.observe(config, state, 0)
    alive = state.alive
    enemy = (state.team != 0) & alive
    hidden = enemy & ~view.visible
    assert hidden.any()
    assert torch.equal(record[:envs, :, 0][hidden], state.x[hidden])
    assert torch.equal(record[:envs, :, 1][hidden], state.y[hidden])


def test_a_privileged_critic_without_its_input_raises_unless_acting_only():
    """A value from a privileged-critic policy needs the privileged record; acting alone
    (the league's and evaluation's Stepper) does not."""
    policy = Policy(ModelConfig(privileged_critic=True))
    obs = make_obs((3, 2), 5)
    carry = policy.initial_carry(2, 5, "cpu")
    reset = torch.zeros(3, 2, dtype=torch.bool)
    with pytest.raises(ValueError):
        policy.sequence(obs, carry, reset)
    step_obs = SimpleNamespace(**{name: value[0] for name, value in vars(obs).items()})
    with pytest.raises(ValueError):
        policy.step(step_obs, carry)
    logits, _, _ = policy.step(step_obs, carry, acting_only=True)
    assert logits.shape[:2] == (2, 5)
