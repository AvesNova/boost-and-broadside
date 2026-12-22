"""Invariants of the policy model. Each test names the assumption it guards."""

import math
from types import SimpleNamespace

import pytest
import torch

from bnb import contract
from bnb.contract import FIELD_FEATURES, GLOBAL_FEATURES, JOINT, SHIP_FEATURES
from bnb.game import GameConfig
from bnb.model import ModelConfig, Policy, decode_value, hl_gauss_targets, value_bin_centres
from bnb.model.policy import (
    MOTION_AFTER,
    MOTION_BEFORE,
    OBS_FIELDS,
    Spatial,
    field_heading,
    next_state_centres,
    next_state_change,
    next_state_cross_entropy,
    next_state_distribution,
    next_state_knees,
    next_state_target,
)
from bnb.model.position import (
    FourierCode,
    GridCellCode,
    Rotary,
    make_position_code,
)
from bnb.model.priors import column_log_prior, log_prior
from bnb.model.scan import linear_scan
from bnb.model.temporal import RECURRENCES, Temporal
from bnb.model.value import BUFFER_COLUMNS, symexp, symlog

ARENA_RADIUS = GameConfig().arena_radius


def make_policy(**overrides) -> Policy:
    torch.manual_seed(0)
    policy = Policy(ModelConfig(**overrides))
    # The heads' last layers start near zero; enlarge them so the tests see the trunk's output.
    with torch.no_grad():
        for last in (*policy.heads.lasts, *policy.auxiliary_heads.lasts):
            last.weight.normal_(std=0.1)
    return policy.eval()


def make_obs(
    lead: tuple[int, ...], slots: int, fields: int = 4, seed: int = 1, live_fraction: float = 0.8
):
    generator = torch.Generator().manual_seed(seed)
    key_mask = torch.rand(*lead, slots, generator=generator) < live_fraction
    return SimpleNamespace(
        ship=torch.randn(*lead, slots, SHIP_FEATURES, generator=generator),
        pos=(torch.rand(*lead, slots, 2, generator=generator) - 0.5) * 6000.0,
        heading=(torch.rand(*lead, slots, generator=generator) - 0.5) * 6.28,
        key_mask=key_mask,
        own=key_mask.clone(),
        globals=torch.randn(*lead, GLOBAL_FEATURES, generator=generator),
        field=torch.randn(*lead, fields, FIELD_FEATURES, generator=generator),
        field_pos=(torch.rand(*lead, fields, 2, generator=generator) - 0.5) * 6000.0,
        visible=torch.rand(*lead, slots, generator=generator) < 0.7,
        since_seen=torch.rand(*lead, slots, generator=generator) * 2.0,
        pending=torch.where(
            key_mask, torch.randint(0, JOINT, (*lead, slots), generator=generator), JOINT
        ),
        field_mask=torch.ones(*lead, fields, dtype=torch.bool),
    )


SHIP_NAMES = ("ship", "pos", "heading", "key_mask", "own", "visible", "since_seen", "pending")
FIELD_NAMES = ("field", "field_pos", "field_mask")


def to_device(obs, device):
    return SimpleNamespace(**{name: value.to(device) for name, value in vars(obs).items()})


def index_obs(obs, index):
    return SimpleNamespace(**{name: value[index] for name, value in vars(obs).items()})


def select(obs, names, order):
    """Reorder (or subset) the ship or field slots of a single-tick observation."""
    return SimpleNamespace(
        **{name: value[:, order] if name in names else value for name, value in vars(obs).items()}
    )


def step_all(policy, obs, carry, reset, offset=None):
    outputs = []
    for tick in range(reset.shape[0]):
        logits, values, carry = policy.step(index_obs(obs, tick), carry, offset, reset[tick])
        outputs.append((logits, values))
    return outputs, carry


@pytest.mark.parametrize("recurrence", RECURRENCES)
@pytest.mark.parametrize("rotate_values", [False, True])
def test_sequence_equals_repeated_steps(rotate_values, recurrence):
    """Catches a learner forward that differs from the rollout forward: the carry with its
    convolution buffer, resets inside the segment (also at tick 0), masks, fields."""
    ticks, envs, slots = 9, 3, 5
    policy = make_policy(rotate_values=rotate_values, recurrence=recurrence)
    obs = make_obs((ticks, envs), slots)
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[0, 2] = reset[1, 1] = reset[3, 0] = reset[4, 2] = reset[5, 1] = True
    offset = torch.randn(envs, 2) * 1000.0
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad():
        logits, values, next_state, hit, final = policy.sequence(obs, carry, reset, offset)[:5]
        outputs, stepped = step_all(policy, obs, carry, reset, offset)
    for tick, (step_logits, step_values) in enumerate(outputs):
        live = obs.key_mask[tick]
        # float32 rounding: the scan sums in another order (measured 1.4e-5 on logits of 4.5)
        assert torch.allclose(step_logits[live], logits[tick][live], atol=1e-4)
        assert torch.allclose(step_values[live], values[tick][live], atol=1e-4)
    assert torch.allclose(stepped, final, atol=1e-5)
    assert next_state.shape == (
        ticks,
        envs,
        slots,
        policy.config.next_state_size,
        policy.config.next_state_bins,
    )
    assert hit.shape == (ticks, envs, slots, policy.config.hit_classes)


@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_a_reset_forgets_state_and_convolution_buffer(recurrence):
    """Catches a reset that zeroes the RG-LRU state but lets the convolution reach back over
    the episode start (or the reverse): after a reset at tick k the outputs equal a fresh
    run from a zero carry starting at tick k."""
    ticks, envs, slots, start = 7, 2, 4, 3
    policy = make_policy(recurrence=recurrence)
    obs = make_obs((ticks, envs), slots, live_fraction=2.0)
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[start] = True
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad():
        logits, _, _, _, final = policy.sequence(obs, carry, reset)[:5]
        later = index_obs(obs, slice(start, None))
        fresh_logits, _, _, _, fresh_final, *_ = policy.sequence(
            later,
            policy.initial_carry(envs, slots, "cpu"),
            torch.zeros(ticks - start, envs, dtype=torch.bool),
        )
    assert torch.allclose(logits[start:], fresh_logits, atol=1e-5)
    assert torch.allclose(final, fresh_final, atol=1e-5)
    assert not torch.allclose(logits[start - 1], logits[start], atol=1e-3)


@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_a_step_with_reset_equals_a_step_from_a_zero_carry(recurrence):
    """The rollout passes `reset` to the step instead of zeroing the carry: a reset row's
    outputs and new carry equal those of a step from a zero carry, the other rows keep
    theirs."""
    envs, slots = 4, 4
    policy = make_policy(recurrence=recurrence)
    obs = make_obs((envs,), slots, live_fraction=2.0)
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    reset = torch.tensor([True, False, True, False])
    zeroed = carry * (~reset).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        logits, values, new_carry = policy.step(obs, carry, reset=reset)
        expected_logits, expected_values, expected_carry = policy.step(obs, zeroed)
    assert torch.allclose(logits, expected_logits, atol=1e-6)
    assert torch.allclose(values, expected_values, atol=1e-6)
    assert torch.allclose(new_carry, expected_carry, atol=1e-6)


@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_masked_rows_keep_a_zero_carry(recurrence):
    """Catches state leaking through a dead or absent slot, in the RG-LRU state or the
    convolution buffer."""
    policy = make_policy(recurrence=recurrence)
    obs = make_obs((4,), 6)
    with torch.no_grad():
        _, _, carry = policy.step(obs, torch.randn(policy.initial_carry(4, 6, "cpu").shape))
    ships = carry[:, :, 1:]  # (blocks, E, N, 4, width)
    assert (ships[:, ~obs.key_mask] == 0).all()
    for row in range(4):  # the state and each buffer row
        assert (ships[:, obs.key_mask][:, :, row] != 0).any()


def test_padding_and_permutation_of_ships_leave_real_ships_unchanged():
    """Catches any dependence on slot index, slot count or the content of masked rows."""
    envs, real, padded = 3, 7, 12
    policy = make_policy()
    obs = make_obs((envs,), padded, live_fraction=2.0)
    obs.key_mask[:, real:] = False
    small = select(obs, SHIP_NAMES, torch.arange(real))
    order = torch.randperm(padded, generator=torch.Generator().manual_seed(3))
    shuffled = select(obs, SHIP_NAMES, order)
    with torch.no_grad():
        base_logits, base_values, base_carry = policy.step(
            small, policy.initial_carry(envs, real, "cpu")
        )
        pad_logits, pad_values, pad_carry = policy.step(
            obs, policy.initial_carry(envs, padded, "cpu")
        )
        mix_logits, mix_values, mix_carry = policy.step(
            shuffled, policy.initial_carry(envs, padded, "cpu")
        )
    # float32 rounding of softmaxes over different key counts: 0.4e-5 to 2.3e-5 on outputs
    # of magnitude 4 over eight weight seeds (2026-11-23), so 5e-5.
    assert torch.allclose(pad_logits[:, :real], base_logits, atol=5e-5)
    assert torch.allclose(pad_values[:, :real], base_values, atol=5e-5)
    assert torch.allclose(pad_carry[:, :, : 1 + real], base_carry, atol=1e-5)
    live = shuffled.key_mask
    assert torch.allclose(mix_logits[live], pad_logits[:, order][live], atol=1e-5)
    assert torch.allclose(mix_values[live], pad_values[:, order][live], atol=1e-5)
    assert torch.allclose(
        mix_carry[:, :, 1:][:, live], pad_carry[:, :, 1:][:, :, order][:, live], atol=1e-5
    )
    assert torch.allclose(mix_carry[:, :, 0], pad_carry[:, :, 0], atol=1e-5)


def test_fields_are_an_unordered_memory_with_no_outputs():
    """Catches field slots read by index and fields that get outputs or carry: permuting fields
    changes no ship output; F = 0 runs; the carry has no field rows; the fields are read."""
    envs, slots, count = 3, 6, 5
    policy = make_policy()
    obs = make_obs((envs,), slots, fields=count)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(5))
    shuffled = select(obs, FIELD_NAMES, order)
    none = select(obs, FIELD_NAMES, torch.arange(0))
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad():
        base = policy.step(obs, carry)
        mix = policy.step(shuffled, carry)
        empty = policy.step(none, carry)
    live = obs.key_mask
    assert torch.allclose(base[0][live], mix[0][live], atol=1e-5)
    assert torch.allclose(base[1][live], mix[1][live], atol=1e-5)
    assert torch.allclose(base[2], mix[2], atol=1e-5)
    assert base[2].shape == empty[2].shape == carry.shape
    assert torch.isfinite(empty[0]).all() and torch.isfinite(empty[1]).all()
    assert not torch.allclose(base[0][live], empty[0][live], atol=1e-4)


MASKED_FIELD_OPTIONS = {
    "plain": {},
    "state_critic": {"state_critic": True},
    "gru": {"recurrence": "gru"},
}


@pytest.mark.parametrize("option", MASKED_FIELD_OPTIONS)
def test_masked_fields_are_absent_fields(option):
    """Catches a masked field slot that is still attended or counted: masking slots gives the
    outputs of the observation without them, whatever their contents and positions (a parked
    slot far off the map), and masking every slot gives the outputs with no field slots (the
    game token keeps every query's softmax defined). Also with the state critic reading a
    record."""
    options = MASKED_FIELD_OPTIONS[option]
    envs, slots, count = 3, 6, 5
    policy = make_policy(**options)
    record = None
    if options.get("state_critic"):
        from bnb.model.tests.test_state_critic import live_critic, make_state_record

        policy = live_critic(policy)
        record = make_state_record((envs,), slots)
    obs = make_obs((envs,), slots, fields=count)
    kept = torch.tensor([0, 2, 3])
    masked = SimpleNamespace(**vars(obs))
    masked.field_mask = torch.zeros(envs, count, dtype=torch.bool)
    masked.field_mask[:, kept] = True
    masked.field = obs.field.clone()
    masked.field[:, [1, 4]] = 1e3  # contents of masked slots are never read
    masked.field_pos = obs.field_pos.clone()
    masked.field_pos[:, [1, 4]] = 1.0e7  # a parked slot's position (bnb.game.core.PARKED_FIELD)
    without = select(obs, FIELD_NAMES, kept)
    every_masked = SimpleNamespace(**vars(obs))
    every_masked.field_mask = torch.zeros(envs, count, dtype=torch.bool)
    none = select(obs, FIELD_NAMES, torch.arange(0))
    carry = torch.randn(policy.initial_carry(envs, slots, "cpu").shape)
    with torch.no_grad():
        first = policy.step(masked, carry, critic_record=record)
        second = policy.step(without, carry, critic_record=record)
        third = policy.step(every_masked, carry, critic_record=record)
        fourth = policy.step(none, carry, critic_record=record)
    live = obs.key_mask
    for a, b in ((first, second), (third, fourth)):
        assert torch.isfinite(a[0]).all()
        assert torch.allclose(a[0][live], b[0][live], atol=1e-5)
        assert torch.allclose(a[1][live], b[1][live], atol=1e-5)
        assert torch.allclose(a[2], b[2], atol=1e-5)


def test_attention_reads_only_relative_positions():
    """Catches absolute position entering attention through the rotary terms: translating
    every ship and field together (each keeping its heading) changes no output of a spatial
    sublayer. In the policy the game token sits at the arena centre and a field heads towards
    it, both absolute on purpose (test_fields_head_towards_the_arena_centre)."""
    torch.manual_seed(0)
    config = ModelConfig()
    spatial, rotary = Spatial(config, residual_layers=6).eval(), Rotary(config)
    batch, ships, fields = 3, 6, 4
    generator = torch.Generator().manual_seed(2)
    tokens = torch.randn(batch, ships, config.width, generator=generator)
    memory = torch.randn(batch, fields, config.map_width, generator=generator)
    ship_pos = (torch.rand(batch, ships, 2, generator=generator) - 0.5) * 8000.0
    field_pos = (torch.rand(batch, fields, 2, generator=generator) - 0.5) * 8000.0
    ship_heading = (torch.rand(batch, ships, generator=generator) - 0.5) * 6.28
    heading = field_heading(field_pos)
    mask = torch.zeros(batch, 1, 1, ships + fields)

    def outputs(shift):
        ship_angles = rotary.angles(ship_pos + shift, ship_heading)
        field_angles = rotary.angles(field_pos + shift, heading)
        parts = (ship_angles.cos(), ship_angles.sin(), field_angles.cos(), field_angles.sin())
        with torch.no_grad():
            return spatial(tokens, memory, mask, tuple(part[:, :, None, None, :] for part in parts))

    # float32 phases of positions of thousands of metres over a 64 m band
    assert torch.allclose(
        outputs(torch.zeros(2)), outputs(torch.tensor([1234.5, -876.5])), atol=2e-3
    )


def test_fields_head_towards_the_arena_centre():
    """Catches a field heading of 0 (north) coming back: a field's rotary heading points from
    its centre to the arena centre, so turning the whole map about the centre turns every
    field's heading with it."""
    angle = torch.tensor([0.3, 2.0, -2.5])
    field_pos = 900.0 * torch.stack([angle.cos(), angle.sin()], -1)
    heading = field_heading(field_pos)
    assert torch.allclose(
        torch.stack([heading.cos(), heading.sin()], -1), -field_pos / 900.0, atol=1e-6
    )


def test_rotary_bands():
    """Catches a band ladder off the decision (2026-11-23): a fixed ratio (2) from the finest
    band, the coarsest the first above the reach and the reach at least twice the arena's
    diameter (the game's arena), the finest above the per-tick aliasing limit, each band's axes
    turned by the golden section of 90 degrees and no two bands' axes within 3 degrees of each
    other, heading harmonics 1 and 2, about 70 % of a head rotated; the input position code's
    coarsest period above the diameter."""
    from bnb.game import core

    config = ModelConfig()
    periods = torch.tensor(config.rotary_periods, dtype=torch.float64)
    assert periods[0] == config.rotary_finest and torch.allclose(
        periods[1:] / periods[:-1], torch.tensor(config.rotary_ratio, dtype=torch.float64)
    )
    assert periods[-2] <= config.rotary_reach < periods[-1]
    assert config.rotary_reach >= 4.0 * ARENA_RADIUS  # twice the diameter
    # Two ships closing head-on move 2 v h closer in a tick; a band aliases that motion
    # unless its period exceeds twice it (Nyquist). v: the top level speed and 10 % for
    # dives (335.4 m/s; 336.6 m/s was the fastest in 5.55M rows of scripted play).
    game_config = core.GameConfig()
    top = 1.1 * core.per_type_constants(game_config, torch.tensor([0])).cruise_speed.max().item()
    assert 2.0 * (2.0 * top * game_config.tick_length) < periods[0]
    assert abs(config.rotary_turn / 90.0 - (math.sqrt(5.0) - 1.0) / 2.0) < 1e-12
    turns = torch.arange(len(periods), dtype=torch.float64) * config.rotary_turn % 90.0
    gaps = (turns[:, None] - turns[None, :]).abs()
    gaps = torch.minimum(gaps, 90.0 - gaps) + 1000.0 * torch.eye(len(periods), dtype=torch.float64)
    assert gaps.min() > 3.0
    assert config.heading_harmonics == (1.0, 2.0)
    head = config.width // config.heads
    assert 0.65 < 2 * config.rotary_pairs / head <= 0.75
    assert config.offset_span > 2.0 * ARENA_RADIUS


def test_rotary_reach_follows_the_arena():
    """Catches the rotary reach coming loose from the arena (author 2026-11-25: a constant
    ratio of the arena radius): a config built for an arena has the reach the ratio times its
    radius, so changing the radius changes the reach by the ratio; the bare default is the
    default game's."""
    from bnb.model.policy import ROTARY_REACH_ARENA_RADII

    small, large = ModelConfig.for_arena(ARENA_RADIUS), ModelConfig.for_arena(1.5 * ARENA_RADIUS)
    assert small.rotary_reach == pytest.approx(ROTARY_REACH_ARENA_RADII * ARENA_RADIUS)
    assert large.rotary_reach - small.rotary_reach == pytest.approx(
        ROTARY_REACH_ARENA_RADII * 0.5 * ARENA_RADIUS
    )
    assert ModelConfig().rotary_reach == pytest.approx(small.rotary_reach)


def test_the_coarsest_band_alone_tells_apart_every_separation_on_the_map():
    """Catches a coarsest band that wraps inside the arena: every separation up to the 8.4 km
    diameter (in every direction, a 16.8 km span of offsets) is recovered from the coarsest
    band's two phases alone."""
    config = ModelConfig()
    rotary = Rotary(config)
    generator = torch.Generator().manual_seed(4)
    direction = torch.rand(4000, generator=generator) * 2.0 * math.pi
    distance = torch.rand(4000, generator=generator) * 2.0 * ARENA_RADIUS
    separation = distance[:, None] * torch.stack([direction.cos(), direction.sin()], -1)
    bands = len(config.rotary_periods)
    angles = rotary.angles(separation, torch.zeros(4000))[:, 2 * (bands - 1) : 2 * bands]
    phase = torch.atan2(angles.sin(), angles.cos()).double()  # wrapped to (-pi, pi]
    waves = rotary.waves[2 * (bands - 1) : 2 * bands].double()
    recovered = torch.linalg.solve(waves, phase.T).T
    assert (recovered - separation.double()).abs().max() < 0.1  # metres


def test_a_64v64_game_with_parked_fields_runs_through_the_policy():
    """Catches the large game's pieces not composing: a 64v64 game under the nearest-ships hit
    test (more slots than GameConfig.near_targets) with some field slots parked (a field count
    below the maximum) gives each team an observation whose parked slots are masked, and the
    policy gives finite outputs that equal those with the parked slots
    removed."""
    from bnb.game import core

    config = GameConfig(field_count=6, field_count_minimum=2)
    envs, per_team = 4, 64
    assert core.hit_targets(config, 2 * per_team) < 2 * per_team
    generator = torch.Generator().manual_seed(3)
    sizes = torch.tensor([[per_team, per_team]]).expand(envs, 2)
    state = core.reset(config, envs, sizes, generator, torch.device("cpu"))
    for _ in range(4):
        slots = state.x.shape[1]
        action = torch.stack(
            [
                torch.randint(0, contract.STICKS, (envs, slots), generator=generator),
                torch.randint(0, contract.POWERS, (envs, slots), generator=generator),
                torch.ones(envs, slots, dtype=torch.long),
            ],
            -1,
        )
        state, _ = core.tick(config, state, action, generator)
    policy = make_policy(recurrence="gru")
    for team in (0, 1):
        obs = core.observe(config, state, team)
        assert obs.ship.shape[:2] == (envs, 2 * per_team)
        parked = ~obs.field_mask
        assert parked.any() and obs.field_mask.any()
        assert torch.equal(obs.field_mask, core.field_mask(state.fields))
        assert torch.isfinite(obs.ship).all() and torch.isfinite(obs.globals).all()
        carry = policy.initial_carry(envs, 2 * per_team, "cpu")
        with torch.no_grad():
            logits, value_logits, _ = policy.step(obs, carry, acting_only=True)
        live = obs.key_mask
        assert torch.isfinite(logits[live]).all() and torch.isfinite(value_logits[live]).all()
        # The environments with the same number of fields in use, those slots kept.
        count = obs.field_mask.sum(-1)
        rows = torch.nonzero(count == count[0]).flatten()
        kept = torch.nonzero(obs.field_mask[0]).flatten()
        rows = rows[obs.field_mask[rows][:, kept].all(-1)]
        subset = SimpleNamespace(**{name: getattr(obs, name)[rows] for name in OBS_FIELDS})
        trimmed = select(subset, FIELD_NAMES, kept)
        with torch.no_grad():
            full = policy.step(subset, carry[:, rows], acting_only=True)
            fewer = policy.step(trimmed, carry[:, rows], acting_only=True)
        assert torch.allclose(full[0][live[rows]], fewer[0][live[rows]], atol=1e-5)


def test_same_weights_run_at_any_ship_and_field_count():
    """Catches a parameter or buffer sized by the number of slots or fields."""
    policy = make_policy()
    config = policy.config
    for slots, fields in ((10, 0), (40, 3), (100, 20)):
        obs = make_obs((2,), slots, fields=fields)
        with torch.no_grad():
            logits, values, carry = policy.step(obs, policy.initial_carry(2, slots, "cpu"))
        assert logits.shape == (2, slots, JOINT)
        assert values.shape == (2, slots, config.value_levels, config.value_bins)
        assert carry.shape == (config.blocks, 2, 1 + slots, 4, config.width)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all()


def doubling_scan(decay, update, initial):
    """The scan the model used before the linear scan (recursive doubling, log2 T rounds of
    whole-tensor products), kept here as a second reference."""
    steps = update.shape[0]
    update = torch.cat([decay[:1] * initial + update[:1], update[1:]])
    distance = 1
    while distance < steps:
        update = torch.cat(
            [update[:distance], update[distance:] + decay[distance:] * update[:-distance]]
        )
        if 2 * distance < steps:
            decay = torch.cat([decay[:distance], decay[distance:] * decay[:-distance]])
        distance *= 2
    return update, update[-1]


def scan_cases(device, generator):
    """(decay, update, initial) at T 1, 2, 3, 5, 77 (whole tiles of the GPU kernel and a part),
    128, with resets (decay 0) inside the sequence and at its first tick; decay near 1 as the
    RG-LRU's."""
    for ticks in (1, 2, 3, 5, 77, 128):
        decay = 1.0 - 0.1 * torch.rand(ticks, 3, 5, 7, generator=generator)
        decay[ticks // 2, 1] = 0.0  # a reset inside the sequence
        decay[0, 2] = 0.0  # a reset at the first tick
        update = torch.randn(ticks, 3, 5, 7, generator=generator)
        initial = torch.randn(3, 5, 7, generator=generator)
        yield (tensor.to(device) for tensor in (decay, update, initial))


def check_scan(device):
    generator = torch.Generator().manual_seed(0)
    for decay, update, initial in scan_cases(device, generator):
        inputs = [tensor.clone().requires_grad_() for tensor in (decay, update, initial)]
        references = [tensor.double().cpu().requires_grad_() for tensor in (decay, update, initial)]
        states, last = linear_scan(*inputs)
        state, expected = references[2], []
        for tick in range(update.shape[0]):
            state = references[0][tick] * state + references[1][tick]
            expected.append(state)
        expected = torch.stack(expected)
        doubled, _ = doubling_scan(decay, update, initial)
        assert states.dtype == torch.float32 and torch.equal(last, states[-1])
        assert torch.allclose(states.cpu().double(), expected, rtol=1e-5, atol=1e-5)
        assert torch.allclose(states, doubled, rtol=1e-5, atol=1e-5)
        weight = torch.randn(states.shape, generator=generator).to(device)
        grads = torch.autograd.grad((states * weight).sum() + 2.0 * last.sum(), inputs)
        reference = torch.autograd.grad(
            (expected * weight.cpu().double()).sum() + 2.0 * expected[-1].sum(), references
        )
        for grad, wanted in zip(grads, reference, strict=True):
            assert torch.allclose(grad.cpu().double(), wanted, rtol=1e-4, atol=1e-4)


def test_linear_scan_equals_the_loop_and_the_doubling_scan():
    """Catches an off-by-one in the scan or its backward at any length (T = 1, the step),
    with resets inside the sequence: forward and every input's gradient against the plain
    loop in float64 and the doubling scan it replaced."""
    check_scan("cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a GPU")
def test_the_scan_kernels_equal_the_loop():
    """The same on the GPU: the Triton forward and backward kernels."""
    check_scan("cuda")


@pytest.mark.gpu
@pytest.mark.slow
def test_the_scan_compiles_static_and_dynamic(device):
    """The scan is one opaque operator in a compiled graph (static and dynamic), with the
    same states and gradients as eager."""
    generator = torch.Generator().manual_seed(1)
    decay, update, initial = next(iter(scan_cases(device, generator)))
    decay, update = decay.expand(4, -1, -1, -1).clone(), update.expand(4, -1, -1, -1).clone()
    for dynamic in (False, True):
        torch._dynamo.reset()
        inputs = [tensor.clone().requires_grad_() for tensor in (decay, update, initial)]
        compiled = torch.compile(
            lambda d, u, i: linear_scan(d.sigmoid(), u * 2.0, i)[0], dynamic=dynamic, fullgraph=True
        )
        states = compiled(*inputs)
        eager = linear_scan(inputs[0].sigmoid(), inputs[1] * 2.0, inputs[2])[0]
        assert torch.allclose(states, eager, atol=1e-6)
        grads = torch.autograd.grad(states.sum(), inputs)
        wanted = torch.autograd.grad(eager.sum(), inputs)
        for grad, want in zip(grads, wanted, strict=True):
            assert torch.allclose(grad, want, atol=1e-5)


def test_temporal_initialisation_is_griffins():
    """Catches v2's initialisation coming back: a^c within the config's retention range (the
    paper's [0.9, 0.999]; v2's reached 0.004) and spread over more than half of it; the
    convolution at std 0.05 with a zero bias (v2: uniform +-1/2); the gates' biases zero
    (v2: random)."""
    policy = make_policy()
    low, high = policy.config.retention_low, policy.config.retention_high
    for block in policy.blocks:
        temporal = block.temporal
        retention = temporal.retention_at_open_gate()
        assert retention.min() >= low - 1e-4 and retention.max() <= high + 1e-4
        assert retention.max() - retention.min() > 0.5 * (high - low)
        assert 0.04 < temporal.convolution_weight.std() < 0.06
        assert (temporal.convolution_bias == 0).all() and (temporal.gates.bias == 0).all()


def test_attention_gate_starts_near_one_half():
    """Catches a gate initialised open (v2's sigmoid(2) = 0.88) or closed: released code
    starts it like the query projection, centred on 0.5."""
    policy = make_policy()
    spatial = policy.blocks[0].spatial[0]
    tokens = torch.randn(64, 11, policy.config.width)
    width = policy.config.width
    gate = torch.sigmoid(
        spatial.query_key_value_gate(spatial.attention_norm(tokens))[..., 3 * width :]
    )
    assert abs(gate.mean().item() - 0.5) < 0.03
    assert 0.05 < gate.std().item() < 0.25


@pytest.mark.parametrize("name", ["fourier", "grid_cells"])
def test_each_position_code_runs_in_the_policy(name):
    """Catches a position code whose width the encoder does not match, or that breaks the
    forward (bf16 included)."""
    policy = make_policy(position_code=name)
    obs = make_obs((3,), 5)
    features = policy.position_code(obs.pos)
    assert features.shape == (3, 5, policy.position_code.features)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits, _, _ = policy.step(obs, policy.initial_carry(3, 5, "cpu"), torch.zeros(3, 2))
    assert torch.isfinite(logits.float()).all()
    assert make_position_code(policy.config).span == policy.config.offset_span


def test_position_codes_have_their_defining_symmetries():
    """Catches a mis-built code: a grid cell repeats over its hexagonal lattice (a shift of
    one spacing at 30 degrees) and not over half of it; a Fourier code of one period P along 0, 60
    and 120 degrees repeats after 2 P along x (cos 60 = 1/2) and not after P."""
    points = (torch.rand(50, 2, generator=torch.Generator().manual_seed(0)) - 0.5) * 3000.0
    spacing = 300.0
    grid = GridCellCode((spacing,), phases=3)
    lattice = spacing * torch.tensor([math.cos(math.pi / 6), math.sin(math.pi / 6)])
    assert torch.allclose(grid(points), grid(points + lattice), atol=1e-3)
    assert not torch.allclose(grid(points), grid(points + 0.5 * lattice), atol=1e-2)
    assert grid(points).min() >= -1e-6
    fourier = FourierCode((500.0,))
    assert torch.allclose(fourier(points), fourier(points + torch.tensor([1000.0, 0.0])), atol=1e-3)
    assert not torch.allclose(
        fourier(points), fourier(points + torch.tensor([500.0, 0.0])), atol=1e-2
    )


def test_grid_cells_tell_a_position_from_its_reflection():
    """With 2 phases per axis every grid feature is even (f(x) = f(-x)), so a ship at p and one
    at -p got the same code; the default must separate them."""
    from bnb.model.policy import ModelConfig

    points = (torch.rand(200, 2, generator=torch.Generator().manual_seed(1)) - 0.5) * 6000.0
    config = ModelConfig()
    grid = GridCellCode(config.position_periods, config.grid_phases)
    difference = (grid(points) - grid(-points)).abs().amax(-1)
    assert difference.min() > 0.1


def test_hl_gauss_targets_sum_to_one_and_decode_to_the_value():
    """Catches a mis-normalised or shifted value target."""
    centres = value_bin_centres(torch.tensor([-2.0, -10.0]), torch.tensor([2.0, 30.0]), 64)
    width = centres[:, 1] - centres[:, 0]
    inside = torch.rand(500, 2, generator=torch.Generator().manual_seed(0))
    values = centres[:, 0] + 3.0 * width + inside * (centres[:, -1] - centres[:, 0] - 6.0 * width)
    targets = hl_gauss_targets(values, centres)
    assert targets.shape == (500, 2, 64)
    assert torch.allclose(targets.sum(-1), torch.ones(500, 2), atol=1e-5)
    assert (targets >= 0).all()
    decoded = decode_value(targets.clamp_min(1e-30).log(), centres)
    assert ((decoded - values).abs() < 1e-2 * width).all()
    outside = hl_gauss_targets(torch.tensor([100.0, -100.0]), centres)
    assert torch.allclose(outside.sum(-1), torch.ones(2), atol=1e-5)


def training_batch(ticks=8, envs=4, slots=10, fields=5):
    obs = make_obs((ticks, envs), slots, fields=fields)
    obs.key_mask[:, :, -1] = False  # a slot that is never live
    obs.key_mask[:, :, 0] = True
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    reset[3, 1] = reset[5, envs - 1] = True
    generator = torch.Generator().manual_seed(7)
    config = ModelConfig()
    targets = SimpleNamespace(
        actions=torch.randint(0, JOINT, (ticks, envs, slots), generator=generator),
        bins=torch.randint(
            0, config.value_bins, (ticks, envs, slots, config.value_levels), generator=generator
        ),
        incoming=torch.randint(
            0, len(config.incoming_classes), (ticks, envs, slots), generator=generator
        ),
        damage=torch.randint(
            0, config.damage_column.bins, (ticks, envs, slots), generator=generator
        ),
        next_state=torch.randn(ticks, envs, slots, config.next_state_size, generator=generator)
        * 0.1,
        hit=torch.randint(0, config.hit_classes, (ticks, envs, slots), generator=generator),
        seen=torch.randint(0, 2, (ticks, envs, slots), generator=generator),
    )
    return obs, reset, targets


def training_loss(policy, obs, reset, targets, carry=None):
    ticks, envs, slots = obs.key_mask.shape
    if carry is None:
        carry = policy.initial_carry(envs, slots, "cpu")
    outputs = policy.sequence(obs, carry, reset)
    logits, values, next_state, hit, final = outputs[:5]
    live = obs.key_mask
    policy_loss = torch.nn.functional.cross_entropy(logits[live], targets.actions[live])
    value_loss = torch.nn.functional.cross_entropy(
        values[live].flatten(0, 1), targets.bins[live].flatten()
    )
    next_loss = next_state_cross_entropy(
        policy.config, next_state[live], targets.next_state[live]
    ).mean()
    hit_loss = torch.nn.functional.cross_entropy(hit[live], targets.hit[live])
    incoming_loss = torch.nn.functional.cross_entropy(
        outputs.incoming[live], targets.incoming[live]
    )
    damage_loss = torch.nn.functional.cross_entropy(outputs.damage[live], targets.damage[live])
    seen_loss = torch.nn.functional.cross_entropy(outputs.seen[live], targets.seen[live])
    total = policy_loss + value_loss + next_loss + hit_loss + incoming_loss + damage_loss
    return total + seen_loss, policy_loss, final


@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_backward_reaches_every_parameter_and_no_masked_row(recurrence):
    """Catches dead parameters, non-finite gradients, and masked ship rows leaking into the
    loss."""
    policy = make_policy(recurrence=recurrence).train()
    obs, reset, targets = training_batch()
    for name in ("ship", "pos", "heading", "globals", "field", "field_pos"):
        getattr(obs, name).requires_grad_(True)
    carry = torch.randn(policy.initial_carry(4, 10, "cpu").shape).requires_grad_(True)
    loss, _, final = training_loss(policy, obs, reset, targets, carry)
    (loss + final.square().mean()).backward()
    assert torch.isfinite(loss)
    dead = [
        name
        for name, p in policy.named_parameters()
        if p.grad is None or not p.grad.abs().sum() > 0
    ]
    bad = [
        name
        for name, p in policy.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not dead, f"parameters with no gradient: {dead}"
    assert not bad, f"parameters with a non-finite gradient: {bad}"
    for name in ("ship", "pos", "heading"):
        grad = getattr(obs, name).grad
        assert torch.isfinite(grad).all()
        assert grad[~obs.key_mask].abs().max() == 0, f"a masked row's {name} has a gradient"
        assert grad[obs.key_mask].abs().sum() > 0
    for name in ("field", "field_pos"):
        grad = getattr(obs, name).grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # The carry (state and buffer) of a row masked at tick 0 is cut by keep = 0.
    assert carry.grad[:, :, 1:][:, ~obs.key_mask[0]].abs().max() == 0
    assert carry.grad[:, :, 1:][:, obs.key_mask[0]].abs().sum() > 0

    # Changing masked rows' inputs leaves the loss unchanged.
    with torch.no_grad():
        changed = SimpleNamespace(**{k: v.detach().clone() for k, v in vars(obs).items()})
        masked = ~obs.key_mask
        changed.ship[masked] = torch.randn_like(changed.ship[masked]) * 50.0
        changed.pos[masked] = torch.randn_like(changed.pos[masked]) * 5000.0
        changed.heading[masked] = 2.5
        again, _, again_final = training_loss(policy, changed, reset, targets, carry)
    assert torch.allclose(again, loss, atol=1e-5)
    assert torch.allclose(again_final, final, atol=1e-5)


def test_gradient_without_perturbed_heads_or_loss_on_carry():
    """The same with the real initialisation and the loss alone: lists what a fresh model's
    first step actually trains."""
    torch.manual_seed(0)
    policy = Policy(ModelConfig())
    obs, reset, targets = training_batch()
    loss, _, _ = training_loss(policy, obs, reset, targets)
    loss.backward()
    dead = [
        name
        for name, p in policy.named_parameters()
        if p.grad is None or not p.grad.abs().sum() > 0
    ]
    assert not dead, f"parameters with no gradient: {dead}"
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters())


def test_adam_fits_a_tiny_fixed_batch():
    """Catches a model that cannot fit: policy cross-entropy to fixed random actions."""
    torch.manual_seed(0)
    policy = Policy(ModelConfig())
    obs, reset, targets = training_batch(ticks=8, envs=2, slots=6)
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)
    losses = []
    for _ in range(60):
        optimiser.zero_grad()
        _, policy_loss, _ = training_loss(policy, obs, reset, targets)
        policy_loss.backward()
        optimiser.step()
        losses.append(policy_loss.item())
    print("policy cross-entropy first, last:", losses[0], losses[-1])
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])


@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_bf16_autocast_step_stays_close_to_float32(recurrence):
    """Catches position phases computed in bf16 (measured before they were pinned to
    float32: 0.18 to 0.26 logit drift) and a carry that leaves float32."""
    policy = make_policy(recurrence=recurrence)
    obs = make_obs((4,), 10)
    carry = torch.randn(policy.initial_carry(4, 10, "cpu").shape)
    with torch.no_grad():
        logits, values, new_carry = policy.step(obs, carry)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            half_logits, half_values, half_carry = policy.step(obs, carry)
    live = obs.key_mask
    assert half_carry.dtype == torch.float32
    assert (logits - half_logits.float())[live].abs().max() < 0.08
    # The value logits carry the prior biases (up to about 9 in size: bf16 rounds them by
    # about 0.02): 0.074 to 0.090 over eight weight seeds (2026-11-29; 0.047 to 0.085 with the
    # biases zeroed), so 0.12, still below the phase bug's 0.18.
    assert (values - half_values.float())[live].abs().max() < 0.12
    # bf16 rounding: 0.025 to 0.036 over eight weight seeds (2026-11-23), so 0.05.
    assert (new_carry - half_carry).abs().max() < 0.05


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("recurrence", RECURRENCES)
def test_compiled_step_matches_eager(recurrence, device):
    """Catches a forward that torch.compile cannot trace or traces differently (the scan is
    a custom operator)."""
    policy = make_policy(recurrence=recurrence)
    obs = make_obs((2,), 4, fields=3)
    carry = torch.randn(policy.initial_carry(2, 4, "cpu").shape)
    policy, obs, carry = policy.to(device), to_device(obs, device), carry.to(device)
    compiled = torch.compile(policy.step)
    with torch.no_grad():
        eager_logits, _, eager_carry = policy.step(obs, carry)
        compiled_logits, _, compiled_carry = compiled(obs, carry)
    live = obs.key_mask
    assert torch.allclose(eager_logits[live], compiled_logits[live], atol=1e-4)
    assert torch.allclose(eager_carry, compiled_carry, atol=1e-4)


def test_the_model_reads_fog():
    """C10: under fog a last-seen row must not look current: the outputs of a ship depend on its
    own visible flag and time since seen."""
    policy = make_policy().eval()
    obs = make_obs((1,), 8, live_fraction=1.0)
    carry = policy.initial_carry(1, 8, torch.device("cpu"))
    with torch.no_grad():
        base, _, _ = policy.step(obs, carry)
        stale = SimpleNamespace(
            **{
                **vars(obs),
                "visible": torch.zeros_like(obs.visible),
                "since_seen": obs.since_seen + 3.0,
            }
        )
        changed, _, _ = policy.step(stale, carry)
    assert (base - changed).abs().max() > 1e-4


def test_spatial_initialisation_is_recurrentgemmas_like_the_temporal():
    """Catches the spatial sublayers falling back to PyTorch's default (a third of the input
    variance): every input projection N(0, 1/fan_in), the output and MLP down projections
    N(0, s/fan_in) with s = 2 / residual sublayers (recurrentgemma's depth scale; the
    sublayers are the blocks x the sublayers in one), the same numbers as the temporal
    sublayer's."""
    torch.manual_seed(0)
    policy = Policy(ModelConfig())
    config = policy.config
    width, hidden = config.width, config.width * config.mlp_ratio
    scale = 2.0 / (config.blocks * config.sublayers_per_block)
    for block in policy.blocks:
        assert (
            abs(block.temporal.output.weight.std().item() / math.sqrt(scale / width) - 1.0) < 0.05
        )
        for spatial in block.spatial:
            expected = (
                (spatial.query_key_value_gate.weight, 1.0 / width),
                (spatial.map_key_value.weight, 1.0 / config.map_width),
                (spatial.mlp_input.weight, 1.0 / width),
                (spatial.output.weight, scale / width),
                (spatial.mlp_output.weight, scale / hidden),
            )
            for weight, variance in expected:
                assert abs(weight.std().item() / math.sqrt(variance) - 1.0) < 0.05
                assert abs(weight.mean().item()) < 0.1 * math.sqrt(variance)


def test_heads_start_small_with_the_measured_priors():
    """Catches a head's last layer off orthogonal 0.01 (per column block), the policy head's
    bias off 0, and a categorical head not starting at its measured marginal (bnb.model.priors:
    the next-state columns and the damage) or the hit, incoming-hit and seen heads not at
    their measured class shares (queue items 25 and 27)."""
    torch.manual_seed(0)
    config = ModelConfig()
    policy = Policy(config)

    def blocks(last, size):
        for block in last.weight.split(size):
            singular = torch.linalg.svdvals(block)
            assert torch.allclose(singular, torch.full_like(singular, 0.01), atol=1e-5)

    blocks(policy.heads.lasts[0], JOINT)
    assert (policy.heads.lasts[0].bias == 0).all()
    blocks(policy.heads.lasts[1], config.value_levels * config.value_bins)  # one matrix
    assert (policy.heads.lasts[1].bias == 0).all()  # the critic's levels start uniform
    blocks(policy.auxiliary_heads.lasts[0], config.next_state_size * config.next_state_bins)
    next_bias = policy.auxiliary_heads.lasts[0].bias.view(
        config.next_state_size, config.next_state_bins
    )
    for index, column in enumerate(config.motion_columns):
        prior = log_prior(
            f"next_state/{column.name}",
            config.next_state_bins,
            column.low,
            column.high,
            column.knee,
        )
        assert torch.allclose(next_bias[index], prior)
    blocks(policy.auxiliary_heads.lasts[3], config.damage_column.bins)
    assert torch.allclose(
        policy.auxiliary_heads.lasts[3].bias, column_log_prior(config.damage_column)
    )
    blocks(policy.auxiliary_heads.lasts[4], 2)
    seen = torch.tensor([1.0 - config.seen_rate, config.seen_rate]).log()
    assert torch.allclose(policy.auxiliary_heads.lasts[4].bias, seen)

    shares = torch.tensor(config.hit_class_frequencies)
    shares = shares / shares.sum()
    assert torch.allclose(policy.auxiliary_heads.lasts[1].bias, torch.log(shares))
    incoming = torch.tensor(config.incoming_class_frequencies)
    incoming = incoming / incoming.sum()
    assert torch.allclose(policy.auxiliary_heads.lasts[2].bias, torch.log(incoming))
    obs = make_obs((2, 3), 6, live_fraction=2.0)
    with torch.no_grad():
        outputs = policy.sequence(
            obs, policy.initial_carry(3, 6, "cpu"), torch.zeros(2, 3, dtype=torch.bool)
        )
    assert torch.allclose(torch.softmax(outputs.hit, -1), shares, atol=0.01)
    assert torch.allclose(torch.softmax(outputs.incoming, -1), incoming, atol=0.01)
    assert torch.allclose(torch.softmax(outputs.seen, -1), seen.exp(), atol=0.01)
    log_probability = torch.log_softmax(outputs.logits, -1)
    entropy = -(log_probability.exp() * log_probability).sum(-1)
    assert (entropy > math.log(JOINT) - 0.01).all()
    for logits, bias in (
        (outputs.value_logits, policy.heads.lasts[1].bias.view(config.value_levels, -1)),
        (outputs.next_state, next_bias),
        (outputs.damage, policy.auxiliary_heads.lasts[3].bias),
    ):
        expected = torch.softmax(bias, -1)
        assert (torch.softmax(logits, -1) - expected).abs().max() < 0.02


def test_a_state_starting_from_zero_takes_its_first_input_unscaled():
    """Catches sqrt(1 - a^2) applied at a reset, after a masked tick or from a zero carry
    (the released recurrentgemma code uses 1 there), or 1 applied to a running state."""
    torch.manual_seed(0)
    config = ModelConfig()
    temporal = Temporal(config, residual_layers=6)
    ticks, envs, rows = 3, 2, 3
    tokens = torch.randn(ticks, envs, rows, config.width)
    carry = torch.randn(envs, rows, 4, config.width)
    carry[1, 2] = 0.0  # a row whose carry is zero before tick 0
    fresh = torch.ones(ticks, envs, 1, 1)
    fresh[1, 0] = 0.0  # environment 0 is reset before tick 1
    keep = torch.ones(ticks, envs, rows, 1)
    keep[0, 1, 1] = 0.0  # row 1 of environment 1 is masked on tick 0
    states, running = [], carry
    with torch.no_grad():
        for tick in range(ticks):
            _, running = temporal(
                tokens[tick : tick + 1], running, fresh[tick : tick + 1], keep[tick : tick + 1]
            )
            states.append(running[..., 0, :])
        _, whole = temporal(tokens, carry, fresh, keep)

        def bare_input(tick, environment, row):
            """input_gate * convolved at a tick with no taps before it (its state starts from "
            "zero)."""
            projected = temporal.recurrent_input(
                temporal.input_norm(tokens[tick, environment, row])
            )
            convolved = temporal.convolution_weight[0] * projected + temporal.convolution_bias
            _, input_gate = torch.sigmoid(temporal.gates(convolved)).chunk(2, -1)
            return input_gate * convolved

        assert torch.allclose(states[1][0, 0], bare_input(1, 0, 0), atol=1e-6)  # after the reset
        assert torch.allclose(states[0][1, 2], bare_input(0, 1, 2), atol=1e-6)  # from a zero carry
        assert torch.allclose(
            states[1][1, 1], bare_input(1, 1, 1), atol=1e-6
        )  # after the masked tick
        assert not torch.allclose(
            states[0][0, 0], bare_input(0, 0, 0), atol=1e-3
        )  # a running state
    assert torch.allclose(whole, running, atol=1e-5)  # the 3-tick call reads the same starts


def hand_made_pair():
    """Two ships flying north at 200 m/s over the map (300 m/s proper speed at n = 1.5), each
    ending 0.123 m further north and 0.15 m further west than dead reckoning, turning 0.03 rad
    left against 0.02 rad of nose rate, speeding up 1.5 m/s and spending 100 of store; ship 0
    recharges 0.4 unhurt, ship 1 takes a bullet of 21 from ship 0."""
    tick = 1.0 / 30.0

    def pair(first, second=None):
        return torch.tensor([[first, first if second is None else second]])

    state = SimpleNamespace(
        x=pair(1000.0),
        y=pair(-500.0),
        heading_cos=pair(0.0),
        heading_sin=pair(1.0),
        velocity_x=pair(0.0),
        velocity_y=pair(300.0),
        log_index=pair(math.log(1.5)),
        nose_rate=pair(0.6),
        speed=pair(250.0),
        energy=pair(1000.0),
        angle=pair(0.05),
        shield=pair(50.0),
    )
    turned = math.pi / 2.0 + 0.03
    next_state = SimpleNamespace(
        x=pair(1000.0 - 0.15),
        y=pair(-500.0 + 200.0 * tick + 0.123),
        heading_cos=pair(math.cos(turned)),
        heading_sin=pair(math.sin(turned)),
        speed=pair(251.5),
        energy=pair(900.0),
        angle=pair(0.07),
        shield=pair(50.4, 29.0),
    )
    bullet = torch.zeros(1, 2, 2)
    bullet[0, 0, 1] = 21.0  # [attacker, target]
    step_out = SimpleNamespace(
        shield_restored=pair(0.4, 0.0),
        bullet_damage=bullet,
        collision_damage=torch.zeros(1, 2, 2),
    )
    return state, next_state, step_out, tick


def test_next_state_targets_per_column_on_a_hand_made_pair():
    """Catches a wrong frame, extrapolation or bin space in any column: the targets equal the
    hand-made pair's residuals and land in the bins worked out by hand."""
    config = ModelConfig()
    names = [column.name for column in config.motion_columns]
    assert names == ["along", "across", "heading", "speed", "energy"]
    record = next_state_target(config, *hand_made_pair(), torch.tensor([[True, False]]))[0]
    # The record: the five columns, the bullet and collision damage taken, the seen label.
    expected = torch.tensor(
        [
            [0.123, 0.15, 0.01, 1.5, -100.0, 0.0, 0.0, 1.0],
            [0.123, 0.15, 0.01, 1.5, -100.0, 21.0, 0.0, 0.0],
        ]
    )
    assert torch.allclose(record, expected, atol=1e-3)
    target = record[..., : config.next_state_size]
    # By hand: bins 3 + (s(value) - s(low)) / (s(high) - s(low)) * 56 (3 buffer columns below
    # the measured low), s(x) = sign(x) knee ln(1 + |x| / knee), rounded: along 51.5, across
    # 48.0, heading 52.9, speed 51.8, energy 8.4.
    bins = next_state_distribution(config, target).argmax(-1)
    assert bins.tolist() == [[52, 48, 53, 52, 8], [52, 48, 53, 52, 8]]


def test_incoming_targets_class_and_damage_from_the_record():
    """Catches the incoming-hit head's label or the damage head's target read off the wrong
    columns or kinds: a bullet hit is class 1, a collision class 2 (also with a bullet on the
    same step), no hit class 0; the damage is the step's bullet plus collision damage in
    shield points, the attackers summed, the boundary left out; and the seen label read off
    its own column."""
    from bnb.model.policy import INCOMING_CLASSES, incoming_targets, seen_targets

    assert INCOMING_CLASSES == ("none", "bullet", "collision")
    config = ModelConfig()
    state, next_state, step_out, tick = hand_made_pair()
    bullet = torch.zeros(1, 4, 4)
    bullet[0, 0, 1] = 5.0  # [attacker, target]
    bullet[0, 2, 1] = 3.0  # a second shooter on the same target
    bullet[0, 0, 3] = 2.0
    collision = torch.zeros(1, 4, 4)
    collision[0, 0, 2] = 40.0
    collision[0, 1, 3] = 10.0
    step_out.bullet_damage, step_out.collision_damage = bullet, collision
    for name in vars(state):
        setattr(state, name, getattr(state, name).repeat(1, 2))
    for name in vars(next_state):
        setattr(next_state, name, getattr(next_state, name).repeat(1, 2))
    step_out.shield_restored = step_out.shield_restored.repeat(1, 2)
    sighted = torch.tensor([[False, True, True, False]])
    record = next_state_target(config, state, next_state, step_out, tick, sighted)
    label, damage = incoming_targets(config, record)
    assert label.tolist() == [[0, 1, 2, 2]]
    assert damage.tolist() == [[0.0, 8.0, 40.0, 12.0]]
    assert seen_targets(config, record).tolist() == [[0, 1, 1, 0]]


def test_one_tick_is_the_default_horizon_and_its_columns_are_the_heads():
    config = ModelConfig()
    assert config.next_state_horizons == (1,) and config.longer_horizons == ()
    assert config.next_state_head_columns == config.motion_columns
    assert config.next_state_record_size == config.next_state_step_record_size
    assert all(column.at(1) is column for column in config.motion_columns)


def test_a_column_at_a_longer_horizon_has_its_measured_range_and_the_same_shape():
    """At a measured horizon the range is the measured one and the knee grows by the same
    factor (the bins keep their layout relative to the range); between two measured horizons
    the range is their log-log interpolation; the ranges rise with the horizon; a horizon
    past the last measured one is refused."""
    for column in ModelConfig().motion_columns:
        assert column.spread and column.spread[0][0] > 1
        horizons = [horizon for horizon, _ in column.spread]
        assert horizons == sorted(horizons)
        previous = column
        for horizon, measured in column.spread:
            ahead = column.at(horizon)
            assert ahead.name == f"{column.name}_{horizon}"
            assert ahead.high == pytest.approx(measured) and ahead.low == pytest.approx(-measured)
            assert ahead.knee / column.knee == pytest.approx(measured / column.high)
            assert ahead.high > previous.high
            previous = ahead
        (near, near_range), (far, far_range) = column.spread[-2:]
        middle = column.at(round(math.sqrt(near * far)))
        share = math.log(round(math.sqrt(near * far)) / near) / math.log(far / near)
        assert middle.high == pytest.approx(near_range * (far_range / near_range) ** share)
        assert near_range < middle.high < far_range
        with pytest.raises(ValueError):
            column.at(horizons[-1] + 1)


def test_the_next_state_head_has_every_column_at_every_horizon():
    """The head's size, supports and names follow next_state_horizons; the other heads and
    the trunk keep their sizes; a longer horizon's column without a recorded prior starts at
    its one-tick column's prior."""
    horizons = (1, 4, 16, 32)
    policy, plain = make_policy(next_state_horizons=horizons), make_policy()
    config = policy.config
    size, bins = config.next_state_size, config.next_state_bins
    columns = config.next_state_head_columns
    assert len(columns) == len(horizons) * size
    assert [column.name for column in columns[:size]] == [
        column.name for column in config.motion_columns
    ]
    assert columns[size].name == f"{columns[0].name}_{horizons[1]}"
    assert config.longer_horizons == horizons[1:]
    assert config.next_state_record_size == config.next_state_step_record_size + 3 * size
    assert policy.next_state_centres.shape == (len(columns), bins)
    assert torch.equal(policy.next_state_centres[:size], plain.next_state_centres)
    assert torch.equal(policy.next_state_knees[:size], plain.next_state_knees)
    for index, column in enumerate(columns):
        centres = symexp(policy.next_state_centres[index], policy.next_state_knees[index])
        outermost = centres[BUFFER_COLUMNS], centres[-1 - BUFFER_COLUMNS]
        assert outermost[0].item() == pytest.approx(column.low, rel=1e-4)
        assert outermost[1].item() == pytest.approx(column.high, rel=1e-4)
    sizes = {name: value.shape for name, value in policy.state_dict().items()}
    for name, value in plain.state_dict().items():
        if name.startswith("auxiliary_heads.lasts.0"):
            assert sizes[name][0] == len(horizons) * value.shape[0]
        else:
            assert sizes[name] == value.shape, name
    obs = make_obs((3, 2), 5)
    outputs = policy.sequence(
        obs, policy.initial_carry(2, 5, "cpu"), torch.zeros(3, 2, dtype=torch.bool)
    )
    assert outputs.next_state.shape == (3, 2, 5, len(columns), bins)
    fresh = Policy(config)
    bias = fresh.auxiliary_heads.lasts[0].bias.view(len(columns), bins)
    assert torch.equal(
        bias[:size], Policy(ModelConfig()).auxiliary_heads.lasts[0].bias.view(-1, bins)
    )
    for horizon in range(1, len(horizons)):
        assert torch.equal(bias[horizon * size : (horizon + 1) * size], bias[:size])


@pytest.mark.parametrize("horizons", [(), (0, 1), (4, 1), (1, 1, 4)])
def test_horizons_that_are_not_rising_ticks_are_refused(horizons):
    with pytest.raises(ValueError):
        Policy(ModelConfig(next_state_horizons=horizons))


def test_the_change_over_a_horizon_is_against_dead_reckoning_over_its_seconds():
    """A ship that keeps its velocity and turn rate for `seconds` has no change in any
    column; a displacement beyond that reads in the ship's frame at the start."""
    config = ModelConfig()
    names = [column.name for column in config.motion_columns]
    seconds, heading, rate = 0.8, 0.6, 0.25
    velocity = torch.tensor([120.0, -40.0])
    start = torch.tensor([500.0, -300.0])
    # MOTION_BEFORE and MOTION_AFTER: x, y, the heading, speed, energy, angle and shield,
    # then (before) the world velocity and the nose rate.
    rest = [130.0, 900.0, 0.05, 80.0]
    before = torch.tensor([*start, math.cos(heading), math.sin(heading), *rest, *velocity, rate])
    assert before.shape == (len(MOTION_BEFORE),)
    turned = heading + rate * seconds
    coasted = torch.tensor(
        [*(start + velocity * seconds), math.cos(turned), math.sin(turned), *rest]
    )
    assert coasted.shape == (len(MOTION_AFTER),)
    assert next_state_change(config, before, coasted, seconds).abs().max() < 1e-3
    ahead, left = 7.0, -3.0
    nose = torch.tensor([math.cos(heading), math.sin(heading)])
    side = torch.tensor([-math.sin(heading), math.cos(heading)])
    moved = coasted.clone()
    moved[:2] += ahead * nose + left * side
    moved[2:4] = torch.tensor([math.cos(turned + 0.1), math.sin(turned + 0.1)])
    moved[4:6] += torch.tensor([-12.0, 250.0])
    change = dict(zip(names, next_state_change(config, before, moved, seconds), strict=True))
    for name, expected in (
        ("along", ahead),
        ("across", left),
        ("heading", 0.1),
        ("speed", -12.0),
        ("energy", 250.0),
    ):
        assert change[name].item() == pytest.approx(expected, abs=1e-3), name


def test_next_state_loss_is_in_nats_per_column():
    """Catches a next-state loss not in nats: uniform logits cost ln(bins) per column,
    whatever the column's units; logits at the target's log-distribution cost its entropy
    (the floor), and a shifted prediction costs more."""
    config = ModelConfig()
    target = next_state_target(config, *hand_made_pair(), torch.zeros(1, 2, dtype=torch.bool))[
        ..., : config.next_state_size
    ]
    size, bins = config.next_state_size, config.next_state_bins
    uniform = next_state_cross_entropy(config, torch.zeros(1, 2, size, bins), target)
    assert uniform.shape == (1, 2, size)
    assert torch.allclose(uniform, torch.full_like(uniform, math.log(bins)), atol=1e-5)
    distribution = next_state_distribution(config, target)
    best = next_state_cross_entropy(config, distribution.clamp_min(1e-30).log(), target)
    entropy = -(distribution * distribution.clamp_min(1e-30).log()).sum(-1)
    assert torch.allclose(best, entropy, atol=1e-5)
    shifted = next_state_cross_entropy(
        config, distribution.roll(3, -1).clamp_min(1e-30).log(), target
    )
    assert (shifted > best + 1.0).all()
    assert next_state_centres(config).shape == (size, bins)


def all_supports():
    """Every categorical support: (low, high, knee) in target units, (HEADS,) each, and the
    bin-space centres (HEADS, BINS): the critic's levels, then the next-state columns."""
    from bnb.learn import LearnConfig, value_centres, value_knees

    config, learn = ModelConfig(), LearnConfig()
    columns = config.motion_columns
    low = torch.tensor([*learn.per_level(learn.value_low)] + [c.low for c in columns])
    high = torch.tensor([*learn.per_level(learn.value_high)] + [c.high for c in columns])
    knee = torch.cat([value_knees(learn), next_state_knees(config)])
    centres = torch.cat([value_centres(learn, config.value_bins), next_state_centres(config)])
    return low, high, knee, centres


def test_supports_have_63_bins_and_three_buffer_columns_of_the_measured_width():
    """Catches a support without the layout rule (author 2026-11-25; the counts are
    bnb.model.value's: COLUMNS = 63 bins, MEASURED_COLUMNS = 57, BUFFER_COLUMNS = 3): every
    value level and next-state column has COLUMNS bins, MEASURED_COLUMNS uniform in bin space
    across its measured range (the outermost measured centres at the measured ends) and
    BUFFER_COLUMNS more of that width beyond each end; the measured count is odd, so a
    symmetric range has 0 on a bin centre (the middle one)."""
    from bnb.model.value import BUFFER_COLUMNS, COLUMNS, MEASURED_COLUMNS

    assert COLUMNS == MEASURED_COLUMNS + 2 * BUFFER_COLUMNS and MEASURED_COLUMNS % 2 == 1
    assert (ModelConfig().value_bins, ModelConfig().next_state_bins) == (COLUMNS, COLUMNS)
    low, high, knee, centres = all_supports()
    assert centres.shape == (low.numel(), COLUMNS)
    s_low, s_high = symlog(low, knee), symlog(high, knee)
    width = (s_high - s_low) / (MEASURED_COLUMNS - 1)
    steps = centres.diff(dim=-1)
    assert torch.allclose(steps, width[:, None].expand_as(steps), rtol=1e-4)
    assert torch.allclose(centres[:, BUFFER_COLUMNS], s_low, atol=1e-5)
    assert torch.allclose(centres[:, -1 - BUFFER_COLUMNS], s_high, atol=1e-5)
    assert torch.allclose(centres[:, 0], s_low - BUFFER_COLUMNS * width, atol=1e-5)
    assert torch.allclose(centres[:, -1], s_high + BUFFER_COLUMNS * width, atol=1e-5)
    symmetric = low == -high
    assert symmetric.all()
    assert (centres[symmetric, COLUMNS // 2].abs() < 1e-6 * width[symmetric]).all()


def test_symlog_round_trips_and_is_linear_at_knee_zero():
    """Catches a symlog whose inverse is not symexp, or a linear support transformed."""

    _, _, knee, _ = all_supports()
    scales = torch.tensor([1e-6, 1e-3, 1.0, 1e3])
    x = (torch.linspace(-1.0, 1.0, 201)[:, None] * scales).reshape(-1, 1) * torch.ones_like(knee)
    assert torch.allclose(symexp(symlog(x, knee), knee), x, rtol=1e-4, atol=1e-9)
    assert torch.equal(symlog(x, 0.0), x)
    assert torch.allclose(symlog(torch.tensor(3.0), 1.0), contract.symlog(torch.tensor(3.0)))


def test_hl_gauss_decodes_to_the_target_within_a_bin_on_every_support():
    """Catches a target or decode in the wrong space: on every head's support the HL-Gauss
    target of a value inside the measured range decodes (centres mapped back to target
    units) to that value within the width of the bin it falls in."""

    low, high, knee, centres = all_supports()
    fraction = torch.rand(2000, low.numel(), generator=torch.Generator().manual_seed(0))
    values = low + fraction * (high - low)
    targets = hl_gauss_targets(values, centres, knee)
    assert torch.allclose(targets.sum(-1), torch.ones_like(values), atol=1e-5)
    decoded = decode_value(targets.clamp_min(1e-30).log(), centres, knee)
    s_width = centres[:, 1] - centres[:, 0]
    s = symlog(values, knee)
    bin_width = symexp(s + 0.5 * s_width, knee) - symexp(s - 0.5 * s_width, knee)
    assert ((decoded - values).abs() < bin_width).all()


def test_circular_bins_wrap_with_no_seam():
    """Catches a seam at +-pi in the angle targets: angles just either side of pi get mirror
    distributions with their mass on both ends of the bin list, every distribution sums to 1
    and peaks at the angle's bin, and 2 pi apart is the same target."""
    from bnb.model.geometry import GeometryColumn, circular_centres, support_table, support_targets

    for knee in (0.0, 0.02):
        centres = circular_centres(knee, 32)
        table = support_table((GeometryColumn("angle", 32, knee, circular=True),))

        def circular_hl_gauss_targets(values, centres, knee, table=table):
            return support_targets(values[:, None], table)[:, 0]

        just_below = circular_hl_gauss_targets(torch.tensor([math.pi - 1e-4]), centres, knee)[0]
        just_above = circular_hl_gauss_targets(torch.tensor([-math.pi + 1e-4]), centres, knee)[0]
        assert torch.allclose(just_below, just_above.flip(0), atol=1e-4)
        assert just_below[0] > 0.2 and just_below[-1] > 0.2  # the mass straddles the wrap
        angles = torch.linspace(-3.0, 3.0, 61) + 0.0013  # off the bin edges (0 is one)
        targets = circular_hl_gauss_targets(angles, centres, knee)
        assert torch.allclose(targets.sum(-1), torch.ones(61), atol=1e-5)
        expected = ((symlog(angles, knee) - centres[0]) / (centres[1] - centres[0])).round()
        assert torch.equal(targets.argmax(-1), expected.long().clamp(0, 31))
        shifted = circular_hl_gauss_targets(angles + 2.0 * math.pi, centres, knee)
        assert torch.allclose(targets, shifted, atol=1e-5)


def test_the_damage_support_has_its_size():
    """Catches a damage support with the wrong bin count or one the policy does not hold."""
    from bnb.model.geometry import column_centres

    config = ModelConfig()
    column = config.damage_column
    assert column_centres(column).shape == (column.bins,)
    assert column.bins in (15, 31, 63, 127)  # 2^n - 1
    policy = make_policy()
    assert torch.equal(policy.support("damage").centres[0], column_centres(column))


def test_the_critics_levels_are_the_learners():
    """Catches the value head and the learner disagreeing on the levels: the default critic
    has one level per level the default learner trains (the objective levels off), and a
    learner with them on trains all seven."""
    from bnb.contract import LEVEL_NAMES, OBJECTIVE_LEVEL_NAMES
    from bnb.learn import LearnConfig

    trained = len(LEVEL_NAMES) - len(OBJECTIVE_LEVEL_NAMES)  # the objective levels are off
    assert ModelConfig().value_levels == len(LearnConfig().level_names) == trained
    assert LearnConfig(objective_levels=True).level_names == LEVEL_NAMES
