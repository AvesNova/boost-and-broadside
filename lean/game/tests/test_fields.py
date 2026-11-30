"""Fields drawn per environment at every reset (author 2026-11-22; v2's random map)."""

import math

import torch

from lean.contract import FIRES, POWERS, STICKS
from lean.game import card, core

torch.set_num_threads(1)
CONFIG = core.GameConfig()
DEVICE = torch.device("cpu")


def fresh(envs=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    sizes = torch.tensor([[2, 2]]).expand(envs, 2)
    return core.reset(CONFIG, envs, sizes, generator, DEVICE), generator, sizes


def test_fields_are_point_symmetric_pairs_within_v2s_bounds():
    """v2's map: pairs mirrored through the centre, radius in the scaled bounds, centres inside
    the disc, levels in -2, -1, +1, +2 half-octaves (the slots in use)."""
    state, _, _ = fresh()
    fields = state.fields
    pairs = CONFIG.field_count // 2
    x, y = fields[:, core.FIELD_X], fields[:, core.FIELD_Y]
    assert x.shape == (64, core.field_slots(CONFIG))
    used = core.field_mask(fields)
    assert torch.equal(used[:, :pairs], used[:, pairs : 2 * pairs])
    pair_used = used[:, :pairs]
    assert torch.equal(x[:, pairs : 2 * pairs][pair_used], -x[:, :pairs][pair_used])
    assert torch.equal(y[:, pairs : 2 * pairs][pair_used], -y[:, :pairs][pair_used])
    radius = fields[:, core.FIELD_RADIUS]
    assert torch.equal(radius[:, :pairs], radius[:, pairs : 2 * pairs])
    scale = CONFIG.arena_radius / core.MAP_SCALE_RADIUS
    assert radius[used].min() >= scale * CONFIG.field_radius_min - 1e-3
    assert radius[used].max() <= scale * CONFIG.field_radius_max + 1e-3
    distance = torch.sqrt(x * x + y * y)[used]
    assert distance.max() <= CONFIG.field_disc_fraction * CONFIG.arena_radius + 1e-3
    levels = torch.round(fields[:, core.FIELD_TARGET][used] / card.LN_SQRT2)
    assert set(levels.unique().tolist()) <= {-2.0, -1.0, 1.0, 2.0}
    centre = used[:, 2 * pairs :]
    assert torch.equal(centre[:, 0], used.sum(-1) % 2 == 1)  # an odd count uses the centre


def test_each_environment_draws_its_field_count_from_the_range():
    """Rule: each environment's count of fields in use is uniform over the configured whole
    numbers, both ends included; a fixed count gives every environment that count and no
    spare slot."""
    config = core.GameConfig(field_count=4, field_count_minimum=1)
    fields = core.draw_fields(config, 4000, torch.Generator().manual_seed(2), DEVICE)
    assert fields.shape[-1] == core.field_slots(config) == 5
    counts = core.field_mask(fields).sum(-1)
    shares = torch.bincount(counts, minlength=6).float() / 4000.0
    assert shares[0] == 0.0 and shares[5] == 0.0
    assert torch.allclose(shares[1:5], torch.full((4,), 0.25), atol=0.03)
    fixed = core.GameConfig(field_count=10, field_count_minimum=10)
    fields = core.draw_fields(fixed, 16, torch.Generator().manual_seed(2), DEVICE)
    assert fields.shape[-1] == 10 and core.field_mask(fields).all()


def test_parked_field_slots_change_nothing_in_the_game():
    """Catches a field slot not in use that still bends a ship or a bullet or blocks a line of
    sight: the medium and the sight blocks with the parked slots equal those with the slots
    removed."""
    config = core.GameConfig(field_count=8, field_count_minimum=0)
    fields = core.draw_fields(config, 32, torch.Generator().manual_seed(3), DEVICE)
    used = core.field_mask(fields)
    assert (~used).any() and used.any()
    points = (torch.rand(32, 50, 2, generator=torch.Generator().manual_seed(4)) - 0.5) * 7000.0
    for environment in range(32):
        own = fields[environment : environment + 1]
        kept = own[..., used[environment]]
        x, y = points[environment : environment + 1].unbind(-1)
        for full, cut in zip(core.medium(own, x, y), core.medium(kept, x, y), strict=True):
            assert torch.allclose(full, cut, atol=1e-6)
        lines = (x[:, :, None], y[:, :, None], x[:, None], y[:, None])
        blocked = core.field_blocks(own, *lines)
        if kept.shape[-1] == 0:
            assert not blocked.any()
        else:
            assert torch.equal(blocked, core.field_blocks(kept, *lines))


def test_each_environment_has_its_own_fields_and_sees_them():
    """Fields differ between environments, and the medium at the same point differs with them."""
    state, _, _ = fresh()
    assert (state.fields != state.fields[:1]).any(-1).any(-1)[1:].all()
    centre_of_first = state.fields[:, core.FIELD_X, :1], state.fields[:, core.FIELD_Y, :1]
    log_index, _, _ = core.medium(state.fields, *centre_of_first)
    first_used = core.field_mask(state.fields)[:, 0]
    # each environment sees its own first field at its centre
    assert log_index[first_used].abs().min() > 0.1


def test_a_re_deal_redraws_fields_only_where_a_game_ended():
    """A finished environment gets a new map; the others keep theirs."""
    state, generator, sizes = fresh()
    done = torch.zeros(64, dtype=torch.bool)
    done[::2] = True
    after = core.take_deal(
        state, done, core.deal(CONFIG, 64, state.x.shape[1], sizes, generator, DEVICE)
    )
    before_x, after_x = state.fields[:, core.FIELD_X], after.fields[:, core.FIELD_X]
    assert torch.equal(after_x[1::2], before_x[1::2])
    assert (after.fields[::2] != state.fields[::2]).any(-1).any(-1).all()


def test_the_observation_carries_the_fields():
    """The observation has one row per field slot: centre, radius over 1,000 m and the level
    as ln n, and the mask of the slots in use; a slot not in use is zero."""
    state, _, _ = fresh(envs=16)
    observation = core.observe(CONFIG, state, 0)
    used = core.field_mask(state.fields)
    assert observation.field.shape == (16, core.field_slots(CONFIG), 2)
    assert torch.equal(observation.field_mask, used)
    assert torch.equal(observation.field[..., 1], state.fields[:, core.FIELD_TARGET])
    assert torch.allclose(observation.field_pos[..., 0][used], state.fields[:, core.FIELD_X][used])
    assert (observation.field_pos[~used] == 0).all() and (observation.field[~used] == 0).all()
    assert torch.allclose(
        observation.field[..., 0] * core.FIELD_RADIUS_SCALE, state.fields[:, core.FIELD_RADIUS]
    )


def test_the_core_game_runs_with_fields():
    """Smoke: the core game steps with per-environment fields and stays finite."""
    state, generator, sizes = fresh(envs=8)
    for _ in range(60):
        action = torch.randint(0, 3, (8, 4, 3), generator=generator) % torch.tensor(
            [STICKS, POWERS, FIRES]
        )
        noise = core.draw_noise(CONFIG, 8, 4, generator, DEVICE)
        state, out = core.step(CONFIG, state, action, noise)
        state = core.take_deal(state, out.done, core.deal(CONFIG, 8, 4, sizes, generator, DEVICE))
    for name in ("x", "y", "speed", "energy", "shield"):
        assert torch.isfinite(getattr(state, name)).all(), name
    assert math.isfinite(float(state.energy.max()))
