"""Packed games (lean.model.Packing): several games in one row give each game's outputs, carry
and gradients as the same games run one per row, within rounding."""

from types import SimpleNamespace

import pytest
import torch

from lean.model import Packing
from lean.model.tests.test_model import FIELD_NAMES, SHIP_NAMES, make_obs, make_policy

TICKS = 6
SLOTS = 8  # a row's ship slots: 2 x team size 4
OUTPUTS = ("logits", "value_logits", "next_state", "hit", "incoming", "damage", "seen")


def games_case(team: int, rows: int, games: int, seed: int = 1):
    """`rows` rows of `games` games of `team` ships a side, one per row (unpacked): the
    observation (the games of a row on one map), the position offset (one per row), resets at
    different ticks and a random carry."""
    slots = 2 * team
    count = rows * games
    obs = make_obs((TICKS, count), slots, fields=3, seed=seed)
    for name in FIELD_NAMES:
        value = getattr(obs, name)
        grouped = value.view(TICKS, rows, games, *value.shape[2:])
        shared = grouped[:, :, :1].expand_as(grouped).reshape(value.shape)
        setattr(obs, name, shared.clone())
    obs.field_mask[:, :, 2] = False
    generator = torch.Generator().manual_seed(seed + 1)
    offset = (torch.rand(rows, 2, generator=generator) - 0.5) * 1000.0
    reset = torch.zeros(TICKS, count, dtype=torch.bool)
    reset[2, 1] = reset[4, count - 1] = reset[3, 0] = True
    return obs, offset, reset


def packed(obs, offset, reset, carry, rows: int, games: int, row_games: int):
    """The games of games_case in packed rows of `row_games` game tokens (games past a row's
    own `games` take random globals and carry: they must be ignored)."""
    slots = obs.ship.shape[2]

    def pack(value):
        return value.reshape(TICKS, rows, games * slots, *value.shape[3:])

    view = SimpleNamespace(**{name: pack(getattr(obs, name)) for name in SHIP_NAMES})
    for name in FIELD_NAMES:
        value = getattr(obs, name)
        setattr(view, name, value.view(TICKS, rows, games, *value.shape[2:])[:, :, 0])
    spare = row_games - games
    view.globals = torch.cat(
        [
            obs.globals.reshape(TICKS, rows, games, -1),
            torch.randn(TICKS, rows, spare, obs.globals.shape[-1]),
        ],
        2,
    )
    packed_reset = torch.cat(
        [reset.view(TICKS, rows, games), torch.ones(TICKS, rows, spare, dtype=torch.bool)], 2
    )
    blocks = carry.shape[0]
    game_carry = carry[:, :, :1].reshape(blocks, rows, games, *carry.shape[3:])
    spare_carry = torch.randn(blocks, rows, spare, *carry.shape[3:])
    ship_carry = carry[:, :, 1:].reshape(blocks, rows, games * slots, *carry.shape[3:])
    packed_carry = torch.cat([game_carry, spare_carry, ship_carry], 2)
    slot_game = torch.arange(games).repeat_interleave(slots).expand(rows, games * slots)
    return view, packed_carry, packed_reset, Packing(slot_game.contiguous())


def run_both(policy, team: int, rows: int, row_games: int):
    """Unpacked and packed outputs of the same games (grad enabled)."""
    games = SLOTS // (2 * team)
    obs, offset, reset = games_case(team, rows, games)
    carry = torch.randn(policy.initial_carry(rows * games, 2 * team, "cpu").shape)
    unpacked = policy.sequence(obs, carry, reset, offset.repeat_interleave(games, 0))
    view, packed_carry, packed_reset, packing = packed(
        obs, offset, reset, carry, rows, games, row_games
    )
    packed_out = policy.sequence(view, packed_carry, packed_reset, offset, packing=packing)
    return unpacked, packed_out, view, games


def as_rows(value, rows: int, games: int):
    return value.reshape(TICKS, rows, SLOTS, *value.shape[3:])


VARIANTS = [
    {},
    {"globals_in_ships": True},
    {"game_token": "register"},
    {"temporal": False},
    {"recurrence": "gru"},
    {"body_frame": True},
    {"attention_scales_with_keys": True},
]


@pytest.mark.parametrize("team", [1, 2])
@pytest.mark.parametrize("overrides", VARIANTS)
def test_packed_forward_matches_unpacked(team, overrides):
    policy = make_policy(**overrides)
    with torch.no_grad():
        unpacked, packed_out, view, games = run_both(policy, team, rows=2, row_games=4)
    live = view.key_mask
    for name in OUTPUTS:
        expected = as_rows(getattr(unpacked, name), 2, games)
        got = getattr(packed_out, name)
        mask = live.view(*live.shape, *([1] * (got.dim() - 3)))
        assert ((expected - got).abs() * mask).max() < 1e-4, name
    if policy.config.temporal:
        carry, new = unpacked.carry, packed_out.carry
        blocks = carry.shape[0]
        game_carry = carry[:, :, :1].reshape(blocks, 2, games, *carry.shape[3:])
        ship_carry = carry[:, :, 1:].reshape(blocks, 2, SLOTS, *carry.shape[3:])
        assert (new[:, :, :games] - game_carry).abs().max() < 1e-4
        assert (new[:, :, 4:] - ship_carry).abs().max() < 1e-4


@pytest.mark.parametrize("team", [1, 2])
def test_packed_gradients_match_unpacked(team):
    policy = make_policy()
    unpacked, packed_out, view, games = run_both(policy, team, rows=2, row_games=4)
    live = view.key_mask.float()

    def loss(outputs, rows_view: bool):
        total = 0.0
        for name in OUTPUTS:
            value = getattr(outputs, name)
            if not rows_view:
                value = as_rows(value, 2, games)
            mask = live.view(*live.shape, *([1] * (value.dim() - 3)))
            total = total + (value * mask).sin().sum()
        return total

    parameters = [p for p in policy.parameters() if p.requires_grad]
    expected = torch.autograd.grad(loss(unpacked, False), parameters, allow_unused=True)
    got = torch.autograd.grad(loss(packed_out, True), parameters, allow_unused=True)
    for one, two in zip(expected, got, strict=True):
        if one is None:
            assert two is None or two.abs().max() == 0
            continue
        scale = one.abs().max().clamp(min=1.0)
        assert ((one - two).abs().max() / scale) < 1e-3


def test_one_game_per_row_of_fewer_game_tokens():
    """The "row_per_size" call: a 2v2 row with only its own two game tokens."""
    policy = make_policy()
    with torch.no_grad():
        unpacked, packed_out, view, games = run_both(policy, 2, rows=3, row_games=2)
    expected = as_rows(unpacked.logits, 3, games)
    mask = view.key_mask[..., None]
    assert ((expected - packed_out.logits).abs() * mask).max() < 1e-4


def test_games_of_a_row_do_not_see_each_other():
    """Block-diagonal attention: changing one game's ships leaves the row's other games."""
    policy = make_policy()
    games = 4
    obs, offset, reset = games_case(1, 1, games)
    carry = torch.zeros(policy.initial_carry(games, 2, "cpu").shape)
    view, packed_carry, packed_reset, packing = packed(obs, offset, reset, carry, 1, games, games)
    with torch.no_grad():
        before = policy.sequence(view, packed_carry, packed_reset, offset, packing=packing)
        view.ship[:, :, :2] += 3.0
        view.pos[:, :, :2] += 500.0
        after = policy.sequence(view, packed_carry, packed_reset, offset, packing=packing)
    assert (before.logits[:, :, 2:] - after.logits[:, :, 2:]).abs().max() < 1e-5
    assert (before.logits[:, :, :2] - after.logits[:, :, :2]).abs().max() > 1e-3


@pytest.mark.parametrize("overrides", [{"game_token": "cross"}, {"game_token": "none"}])
def test_unsupported_game_token_modes_raise(overrides):
    policy = make_policy(**overrides)
    obs, offset, reset = games_case(1, 1, 4)
    carry = torch.zeros(policy.initial_carry(4, 2, "cpu").shape)
    view, packed_carry, packed_reset, packing = packed(obs, offset, reset, carry, 1, 4, 4)
    with pytest.raises(ValueError, match="game_token"):
        policy.sequence(view, packed_carry, packed_reset, offset, packing=packing)


def test_privileged_critic_raises():
    policy = make_policy(privileged_critic=True)
    obs, offset, reset = games_case(1, 1, 4)
    carry = torch.zeros(policy.initial_carry(4, 2, "cpu").shape)
    view, packed_carry, packed_reset, packing = packed(obs, offset, reset, carry, 1, 4, 4)
    with pytest.raises(ValueError, match="critic"):
        policy.sequence(view, packed_carry, packed_reset, offset, packing=packing)
