"""The optional heads and columns (lean/model/NOTES.md "Horizon event heads"): off, the policy
is the default one; on, each adds its own outputs, record columns, supports and priors."""

import dataclasses
import math

import pytest
import torch

from lean import contract, game
from lean.model import ModelConfig, Policy, next_state_target
from lean.model.policy import (
    ANGLE_COLUMN,
    FATE_CLASSES,
    FATE_FREQUENCIES,
    FATE_KINDS,
    HORIZON_DAMAGE_RANGES,
    HORIZON_EVENT_COLUMNS,
    HORIZON_INCOMING_FREQUENCIES,
    INCOMING_COLUMNS,
    MOTION_AFTER,
    MOTION_BEFORE,
    OPTIONAL_HEADS,
    SHIELD_COLUMN,
    SPREAD_HORIZONS,
    Sequence,
    enemy_action_targets,
    fate_shares,
    horizon_damage_columns,
    horizon_extras,
    horizon_incoming_shares,
    horizon_shield_columns,
    incoming_targets,
    motion_changes,
    range_at,
    seen_targets,
    shares_at,
)
from lean.model.priors import column_log_prior, log_prior
from lean.model.tests.test_model import make_obs

HORIZONS = (1, SPREAD_HORIZONS[1], SPREAD_HORIZONS[3])
OPTIONS = (
    "angle_column",
    "enemy_action_head",
    "horizon_fate",
    "horizon_incoming",
    "horizon_shield",
)
HEADS = ("enemy_action_head", "horizon_fate", "horizon_incoming", "horizon_shield")
OUTPUTS = ("logits", "value_logits", "next_state", "hit", "carry", "incoming", "damage", "seen")


def config_with(*options: str, horizons=HORIZONS) -> ModelConfig:
    return ModelConfig(next_state_horizons=horizons, **dict.fromkeys(options, True))


def policy_of(config: ModelConfig, seed: int = 0) -> Policy:
    torch.manual_seed(seed)
    return Policy(config)


def sequence_of(policy: Policy, ticks: int = 3, envs: int = 2, slots: int = 6) -> Sequence:
    obs = make_obs((ticks, envs), slots, 3, live_fraction=2.0)
    carry = policy.initial_carry(envs, slots, "cpu")
    with torch.no_grad():
        return policy.sequence(obs, carry, torch.zeros(ticks, envs, dtype=torch.bool))


def test_every_option_is_off_by_default_and_then_there_is_nothing_of_it():
    """Catches an option that costs the default model a parameter, a buffer, an output or a
    record column."""
    config = ModelConfig()
    assert not any(getattr(config, option) for option in OPTIONS)
    assert config.optional_heads == () and config.horizon_extra_columns == ()
    assert not config.horizon_events
    size = len(config.next_state_columns)
    assert config.next_state_step_record_size == size + len(INCOMING_COLUMNS) + 1
    assert config.next_state_record_size == config.next_state_step_record_size
    assert config.motion_columns == config.next_state_columns
    policy = policy_of(config)
    assert policy.optional_heads is None
    assert not any(name.startswith("optional_heads") for name in policy.state_dict())
    buffers = dict(policy.named_buffers())
    for name in ("fate_log_prior", "horizon_incoming_log_prior", "horizon_shield_centres"):
        assert name not in buffers
    outputs = sequence_of(policy)
    for name in OPTIONAL_HEADS:
        assert getattr(outputs, name) is None
    # Horizons alone add no optional head either.
    longer = ModelConfig(next_state_horizons=HORIZONS)
    assert longer.optional_heads == () and policy_of(longer).optional_heads is None
    assert longer.next_state_record_size == longer.next_state_step_record_size + size * (
        len(HORIZONS) - 1
    )


def test_the_heads_add_one_group_and_leave_every_other_weight_and_output_as_it_was():
    """Catches a head that changes the default modules: with the same seed the policy with
    every optional head (the angle column apart: it widens the next-state head) has the
    plain policy's weights under the same names, its extra weights all in `optional_heads`,
    and the same outputs on the same input; a plain policy's weights load into it but for
    that group."""
    plain = policy_of(config_with())
    full = policy_of(config_with(*HEADS))
    plain_state, full_state = plain.state_dict(), full.state_dict()
    extra = set(full_state) - set(plain_state)
    assert extra and all(name.startswith("optional_heads.") for name in extra)
    assert set(plain_state) <= set(full_state)
    for name, value in plain_state.items():
        assert torch.equal(value, full_state[name]), name
    extra_count = sum(full_state[name].numel() for name in extra)
    count = sum(parameter.numel() for parameter in plain.parameters())
    assert sum(parameter.numel() for parameter in full.parameters()) == count + extra_count
    before, after = sequence_of(plain), sequence_of(full)
    for name in OUTPUTS:
        assert torch.equal(getattr(before, name), getattr(after, name)), name
    missing, unexpected = full.load_state_dict(plain_state, strict=False)
    assert set(missing) == extra and not unexpected


def test_each_option_adds_its_own_heads_and_columns():
    """Catches a head built for the wrong option, with the wrong width or in the wrong order."""
    longer = len(HORIZONS) - 1
    base = config_with()
    size = base.next_state_size
    expected = {
        "enemy_action_head": {"enemy_action": contract.JOINT},
        "horizon_fate": {"fate": longer * len(FATE_KINDS) * len(FATE_CLASSES)},
        "horizon_incoming": {
            "horizon_incoming": longer * len(base.incoming_classes),
            "horizon_damage": longer * base.damage_column.bins,
        },
        "horizon_shield": {"horizon_shield": longer * base.next_state_bins},
    }
    for option, heads in expected.items():
        config = config_with(option)
        assert dict(config.optional_heads) == heads
        policy = policy_of(config)
        widths = [last.out_features for last in policy.optional_heads.lasts]
        assert widths == list(heads.values())
        outputs = sequence_of(policy)
        for name in OPTIONAL_HEADS:
            assert (getattr(outputs, name) is not None) == (name in heads), name
    full = config_with(*OPTIONS)
    assert [name for name, _ in full.optional_heads] == list(OPTIONAL_HEADS)
    assert full.next_state_size == size + 1 and full.motion_columns[-1] is ANGLE_COLUMN
    outputs = sequence_of(policy_of(full), ticks=3, envs=2, slots=6)
    lead = (3, 2, 6)
    assert outputs.next_state.shape == lead + (len(HORIZONS) * (size + 1), full.next_state_bins)
    assert outputs.enemy_action.shape == lead + (contract.JOINT,)
    assert outputs.fate.shape == lead + (longer, len(FATE_KINDS), len(FATE_CLASSES))
    assert outputs.horizon_incoming.shape == lead + (longer, len(full.incoming_classes))
    assert outputs.horizon_damage.shape == lead + (longer, full.damage_column.bins)
    assert outputs.horizon_shield.shape == lead + (longer, full.next_state_bins)
    # A step keeps its three outputs.
    policy = policy_of(full)
    obs = make_obs((2,), 6, 3)
    assert len(policy.step(obs, policy.initial_carry(2, 6, "cpu"))) == 3


@pytest.mark.parametrize("option", ["horizon_fate", "horizon_incoming", "horizon_shield"])
def test_a_horizon_head_needs_a_longer_horizon(option):
    with pytest.raises(ValueError, match=option):
        Policy(ModelConfig(**{option: True}))
    Policy(ModelConfig(enemy_action_head=True, angle_column=True))  # these two need none


def test_the_record_layout_with_every_option():
    """Catches a record size or a slice that does not follow the options: the step record is
    the next-state columns, INCOMING_COLUMNS, the seen label, then the action; the learner's
    appends each longer horizon's next-state columns, then each longer horizon's extras."""
    longer = len(HORIZONS) - 1
    full = config_with(*OPTIONS)
    size = full.next_state_size
    step = size + len(INCOMING_COLUMNS) + 1 + 1
    assert full.next_state_step_record_size == step
    assert full.horizon_extra_columns == ("shield",) + HORIZON_EVENT_COLUMNS
    assert full.horizon_extra_start == step + size * longer
    width = len(full.horizon_extra_columns)
    assert full.next_state_record_size == step + size * longer + width * longer
    assert config_with("horizon_shield").horizon_extra_columns == ("shield",)
    assert config_with("horizon_fate").horizon_extra_columns == HORIZON_EVENT_COLUMNS
    assert config_with("horizon_incoming").horizon_extra_columns == HORIZON_EVENT_COLUMNS
    assert config_with("enemy_action_head").horizon_extra_columns == ()
    # Each column holds its own index: every reader finds its own.
    record = torch.arange(full.next_state_record_size, dtype=torch.float32).expand(2, 3, -1)
    assert (enemy_action_targets(full, record) == step - 1).all()
    assert (seen_targets(full, record) == 1).all()  # column size + 2 holds its index, above 0.5
    _, damage = incoming_targets(full, record)
    assert (damage == size + (size + 1)).all()
    extras = horizon_extras(full, record)
    assert list(extras) == list(full.horizon_extra_columns)
    for position, name in enumerate(full.horizon_extra_columns):
        first = full.horizon_extra_start + position
        expected = torch.tensor([first + index * width for index in range(longer)])
        assert torch.equal(extras[name][0, 0], expected.float()), name


def test_the_step_record_holds_the_action_each_ship_chose_on_the_tick():
    """Catches the one-tick action delay read the wrong way: the label of a step is the
    action passed to it (the state after the step holds it as pending; the step itself
    applied the action before it), in lean.contract.join_action's index, and the columns
    before it are the plain record's."""
    game_config = game.GameConfig(training_spawn=True)
    generator = torch.Generator().manual_seed(0)
    sizes = torch.full((3, 2), 2)
    state = game.reset(game_config, 3, sizes, generator, torch.device("cpu"))
    slots = state.exists.shape[1]
    first = torch.stack(
        [
            torch.randint(0, limit, (3, slots), generator=generator)
            for limit in (contract.STICKS, contract.POWERS, contract.FIRES)
        ],
        -1,
    )
    second = (first + 1) % torch.tensor([contract.STICKS, contract.POWERS, contract.FIRES])
    middle, _ = game.tick(game_config, state, first, generator)
    after, step_out = game.tick(game_config, middle, second, generator)
    assert torch.equal(middle.pending, first) and torch.equal(after.pending, second)
    sighted = torch.zeros(3, slots, dtype=torch.bool)
    plain = ModelConfig()
    config = ModelConfig(enemy_action_head=True)
    record = next_state_target(config, middle, after, step_out, game_config.tick_length, sighted)
    assert record.shape[-1] == config.next_state_step_record_size
    assert torch.equal(enemy_action_targets(config, record), contract.join_action(second))
    assert not torch.equal(contract.join_action(first), contract.join_action(second))
    without = next_state_target(plain, middle, after, step_out, game_config.tick_length, sighted)
    assert torch.equal(record[..., :-1], without)
    # float16 storage keeps the class.
    stored = record.to(torch.float16).float()
    assert torch.equal(enemy_action_targets(config, stored), contract.join_action(second))


def motion(**values: float) -> tuple[torch.Tensor, torch.Tensor]:
    """A one-ship motion pair, every column 0 but `values` (`next_<name>` for the after)."""
    before = torch.tensor([[values.get(name, 0.0) for name in MOTION_BEFORE]])
    after = torch.tensor([[values.get(f"next_{name}", 0.0) for name in MOTION_AFTER]])
    return before, after


def test_the_angle_change_wraps_and_the_shield_change_is_plain():
    """Catches an angle of attack's change left unwrapped (a step across +-pi is a small
    change the other way round) and a shield change with the wrong sign."""
    turn = 0.2
    start = math.pi - turn / 2.0
    before, after = motion(
        heading_cos=1.0, next_heading_cos=1.0, angle=start, next_angle=start + turn - 2.0 * math.pi
    )
    assert float(motion_changes(before, after, 1.0)["angle"]) == pytest.approx(turn, abs=1e-5)
    before, after = motion(heading_cos=1.0, next_heading_cos=1.0, shield=50.0, next_shield=42.5)
    changes = motion_changes(before, after, 1.0)
    assert float(changes["shield"]) == -7.5 and float(changes["angle"]) == 0.0
    # The angle column is the next-state head's last, at every horizon.
    config = config_with("angle_column")
    names = [column.name for column in config.next_state_head_columns]
    size = config.next_state_size
    assert names[size - 1] == ANGLE_COLUMN.name
    assert [names[index * size + size - 1] for index in range(1, len(HORIZONS))] == [
        ANGLE_COLUMN.at(horizon).name for horizon in HORIZONS[1:]
    ]


def test_the_angle_switch_derives_the_column_and_leaves_the_field_alone():
    """Catches the switch written into the next_state_columns field (a config made from an
    angle config with the switch off would keep the column, and a saved config would not
    say what was set): the field is as given whatever the switch, the motion columns follow
    the switch both ways, and a config that went through replace, pickle or the run
    config's JSON is the same model."""
    import json
    import pickle

    from lean.train import with_settings

    plain = ModelConfig(next_state_horizons=HORIZONS)
    base = plain.next_state_columns
    assert plain.motion_columns == base
    on = dataclasses.replace(plain, angle_column=True)
    assert on.next_state_columns == base  # the field is unchanged by the switch
    assert on.motion_columns == base + (ANGLE_COLUMN,)
    assert on.next_state_size == plain.next_state_size + 1
    assert on.next_state_step_record_size == plain.next_state_step_record_size + 1
    longer = len(on.longer_horizons)
    assert on.next_state_record_size == plain.next_state_record_size + 1 + longer
    assert len(on.next_state_head_columns) == len(plain.next_state_head_columns) + len(HORIZONS)
    off = dataclasses.replace(on, angle_column=False)
    assert off == plain and off.motion_columns == base
    assert off.next_state_head_columns == plain.next_state_head_columns
    # Other fields replaced: the column is there once.
    again = dataclasses.replace(on, next_state_horizons=(1,))
    assert again.motion_columns == on.motion_columns
    # Pickle (a checkpoint's model_config) and the run config's JSON (the scalar settings).
    assert pickle.loads(pickle.dumps(on)) == on
    assert pickle.loads(pickle.dumps(on)).motion_columns == on.motion_columns
    saved = json.loads(json.dumps(dataclasses.asdict(on)))
    assert len(saved["next_state_columns"]) == len(base) and saved["angle_column"] is True
    settings = {"next_state_horizons": saved["next_state_horizons"], "angle_column": True}
    assert with_settings(ModelConfig(), settings) == on
    assert with_settings(on, {"angle_column": False}) == plain
    # A config pickled on this branch's first version held the column in the field: listing
    # it there and setting the switch is refused, not doubled.
    with pytest.raises(ValueError, match="angle_column"):
        ModelConfig(next_state_columns=base + (ANGLE_COLUMN,), angle_column=True)
    # The policies follow: the head's width, and the same weights elsewhere.
    for config, other in ((on, off), (off, on)):
        policy = Policy(config)
        head = policy.auxiliary_heads.lasts[0]
        assert head.out_features == len(config.next_state_head_columns) * config.next_state_bins
        assert head.out_features != len(other.next_state_head_columns) * other.next_state_bins


def test_measured_ranges_and_shares_are_read_at_their_horizons_and_interpolated_between():
    """Catches a support or base rate read at the wrong horizon: a measured horizon gives its
    own numbers, one between two lies between its neighbours', one beyond the last is
    refused."""
    measured, later = SPREAD_HORIZONS[1], SPREAD_HORIZONS[2]
    between = (measured + later) // 2
    assert measured < between < later
    config = config_with(horizons=(1, measured, between, later))
    for kind in FATE_KINDS:
        table = dict(FATE_FREQUENCIES[kind])
        assert shares_at(FATE_FREQUENCIES[kind], measured, kind) == table[measured]
        mixed = shares_at(FATE_FREQUENCIES[kind], between, kind)
        assert sum(mixed) == pytest.approx(1.0)
        for low, value, high in zip(table[measured], mixed, table[later], strict=True):
            assert min(low, high) <= value <= max(low, high)
        assert sum(table[measured]) == pytest.approx(1.0, abs=1e-3)
    shares = fate_shares(config)
    assert shares.shape == (3, len(FATE_KINDS), len(FATE_CLASSES))
    for kind, name in enumerate(FATE_KINDS):
        expected = torch.tensor(dict(FATE_FREQUENCIES[name])[later])
        # The table's shares are rounded; the prior is them renormalised.
        assert torch.allclose(shares[2, kind], expected / expected.sum())
    incoming = horizon_incoming_shares(config)
    first = torch.tensor(dict(HORIZON_INCOMING_FREQUENCIES)[measured])
    assert torch.allclose(incoming[0], first / first.sum())
    assert torch.allclose(incoming.sum(-1), torch.ones(3))
    # More happens in a longer window: the "none" class shrinks, deaths grow.
    assert incoming[0, 0] > incoming[1, 0] > incoming[2, 0]
    assert (shares[0, :, -1] < shares[2, :, -1]).all()
    damage = horizon_damage_columns(config)
    base = config.damage_column
    ranges = dict(HORIZON_DAMAGE_RANGES)
    assert [column.name for column in damage] == [
        f"{base.name}_{horizon}" for horizon in config.longer_horizons
    ]
    assert damage[0].high == pytest.approx(ranges[measured])
    assert damage[2].high == pytest.approx(ranges[later])
    assert ranges[measured] <= damage[1].high <= ranges[later]
    shape = (base.bins, base.knee, base.low)
    assert all((column.bins, column.knee, column.low) == shape for column in damage)
    assert ranges[SPREAD_HORIZONS[0]] >= base.high  # a window's damage is at least a step's
    shield = horizon_shield_columns(config)
    assert shield[0].high == pytest.approx(dict(SHIELD_COLUMN.spread)[measured])
    assert shield[0].low == -shield[0].high and shield[0].name == f"shield_{measured}"
    beyond = SPREAD_HORIZONS[-1] + 1
    for table in (FATE_FREQUENCIES["own"], HORIZON_INCOMING_FREQUENCIES):
        with pytest.raises(ValueError, match="no measured"):
            shares_at(table, beyond, "x")
    with pytest.raises(ValueError, match="no measured"):
        range_at(HORIZON_DAMAGE_RANGES, beyond, "x")
    with pytest.raises(ValueError, match="no measured"):
        Policy(config_with("horizon_fate", horizons=(1, beyond)))


def test_the_optional_heads_start_at_their_priors():
    """Catches a prior on the wrong head, horizon or kind: a fresh policy predicts each
    measured share (to the small last weights), the enemy's action uniformly."""
    config = config_with(*OPTIONS)
    policy = policy_of(config)
    longer = len(config.longer_horizons)
    biases = {
        name: last.bias.detach()
        for (name, _), last in zip(config.optional_heads, policy.optional_heads.lasts, strict=True)
    }
    assert (biases["enemy_action"] == 0).all()
    fate = biases["fate"].view(longer, len(FATE_KINDS), len(FATE_CLASSES))
    assert torch.allclose(fate.exp(), fate_shares(config), atol=1e-6)
    incoming = biases["horizon_incoming"].view(longer, -1)
    assert torch.allclose(incoming.exp(), horizon_incoming_shares(config), atol=1e-6)
    for name in ("horizon_damage", "horizon_shield"):
        rows = biases[name].view(longer, -1)
        assert torch.allclose(rows.exp().sum(-1), torch.ones(longer), atol=1e-4), name
        assert torch.equal(rows, getattr(policy, f"{name}_log_prior")), name
    for last in policy.optional_heads.lasts:  # small last weights, as every head's
        singular = torch.linalg.svdvals(last.weight)
        assert torch.allclose(singular, torch.full_like(singular, 0.01), atol=1e-5)
    outputs = sequence_of(policy)
    # The same closeness test_model asks of the hit, incoming-hit and seen heads.
    assert torch.allclose(torch.softmax(outputs.fate, -1), fate_shares(config), atol=0.01)
    assert torch.allclose(
        torch.softmax(outputs.horizon_incoming, -1), horizon_incoming_shares(config), atol=0.01
    )
    log_probability = torch.log_softmax(outputs.enemy_action, -1)
    entropy = -(log_probability.exp() * log_probability).sum(-1)
    assert (entropy > math.log(contract.JOINT) - 0.01).all()
    table = policy.support("horizon_damage")
    assert table.centres.shape == (longer, config.damage_column.bins)
    assert policy.horizon_shield_centres.shape == (longer, config.next_state_bins)
    # Wider supports at the longer horizon.
    assert table.centres[1, -1] > table.centres[0, -1]
    assert policy.horizon_shield_centres[1, -1] > policy.horizon_shield_centres[0, -1]


def test_a_config_pickled_before_the_options_reads_them_as_off():
    """Catches a checkpoint's ModelConfig (pickled without the new fields) that fails to load
    or turns an option on."""
    config = ModelConfig()
    state = {name: value for name, value in config.__dict__.items() if name not in OPTIONS}
    old = ModelConfig.__new__(ModelConfig)
    old.__setstate__(state)
    assert not any(getattr(old, option) for option in OPTIONS)
    assert old.optional_heads == () and old.motion_columns == config.next_state_columns
    assert old.next_state_record_size == config.next_state_record_size


def test_every_optional_support_at_a_measured_horizon_has_a_recorded_prior():
    """Catches a range or knee of an optional support changed without running
    docs/rewrite/sections/horizon-events/make_priors.py again (the head would start uniform):
    the angle column and, at every measured horizon, the shield and damage columns have a
    record on their support, and the policy's buffers hold it; a horizon between two
    measured ones has none and starts uniform."""
    config = config_with(*OPTIONS, horizons=(1, *SPREAD_HORIZONS))
    bins = config.next_state_bins
    angle = config.motion_columns[-1]
    assert angle.name == "angle"
    assert log_prior("next_state/angle", bins, angle.low, angle.high, angle.knee) is not None
    policy = Policy(config)
    for index, column in enumerate(horizon_shield_columns(config)):
        prior = log_prior(f"next_state/{column.name}", bins, column.low, column.high, column.knee)
        assert prior is not None, column.name
        assert torch.equal(policy.horizon_shield_log_prior[index], prior)
        # Most rows' shield does not change: the prior's mode is the bin at 0.
        assert int(prior.argmax()) == bins // 2
    for index, column in enumerate(horizon_damage_columns(config)):
        prior = column_log_prior(column)
        assert prior is not None, column.name
        assert torch.equal(policy.horizon_damage_log_prior[index], prior)
    between = (SPREAD_HORIZONS[1] + SPREAD_HORIZONS[2]) // 2
    odd = Policy(config_with("horizon_shield", "horizon_incoming", horizons=(1, between)))
    for prior in (odd.horizon_shield_log_prior, odd.horizon_damage_log_prior):
        assert torch.allclose(prior, torch.full_like(prior, -math.log(prior.shape[-1])))
