"""The state critic (bnb.model.state_critic) and its place in the policy: it alone gives the
value logits, the trunk gets none of its gradient, and the policy logits never read it."""

import dataclasses
import math

import pytest
import torch

from bnb import game
from bnb.game import card
from bnb.game.core import ZONE_SCALE, field_slots
from bnb.game.tests.values import game_value
from bnb.model import ModelConfig, Policy
from bnb.model.state_critic import (
    ALIVE,
    CLOCK,
    ENEMY,
    FIELD_INPUTS,
    GLOBAL_INPUTS,
    OWN_INPUTS,
    SHIP_INPUTS,
    STATE_COLUMNS,
    StateCritic,
    ego_layout,
    lineup_scales,
    state_critic_record,
)
from bnb.model.tests.test_model import make_obs, make_policy, to_device

COLUMNS = len(STATE_COLUMNS)


def make_state_record(lead: tuple[int, ...], slots: int, seed: int = 2) -> torch.Tensor:
    """A record with the first half of the slots the seat's team and the rest enemies, unit
    headings, about three quarters alive (the dead rows zero but for their flags), and one clock."""
    generator = torch.Generator().manual_seed(seed)
    record = torch.randn(*lead, slots, COLUMNS, generator=generator)
    record[..., :2] *= 2000.0
    record[..., 2:4] = torch.nn.functional.normalize(record[..., 2:4], dim=-1)
    record[..., 4:6] *= 150.0
    record[..., 6:8] = record[..., 6:8].abs().clamp(max=1.0)
    alive = torch.rand(*lead, slots, generator=generator) < 0.75
    record = record * alive[..., None]
    record[..., ALIVE] = alive.float()
    record[..., ENEMY] = (torch.arange(slots) >= slots // 2).float()
    record[..., CLOCK] = torch.rand(*lead, 1, generator=generator) * 100.0
    return record


def live_critic(policy: Policy) -> Policy:
    """The policy with its state critic's last layer away from its near-zero start."""
    with torch.no_grad():
        policy.state_critic.output.weight.normal_(std=0.1)
        policy.state_critic.output.bias.normal_(std=0.1)
    return policy


def test_the_option_is_off_by_default_and_adds_only_its_network():
    assert ModelConfig().state_critic is False
    off, on = make_policy(), make_policy(state_critic=True)
    assert off.state_critic is None
    added = set(on.state_dict()) - set(off.state_dict())
    assert added and all(name.startswith("state_critic.") for name in added)
    assert set(off.state_dict()) <= set(on.state_dict())
    # The options' checks.
    with pytest.raises(ValueError, match="alternatives"):
        Policy(ModelConfig(state_critic=True, privileged_critic=True))
    with pytest.raises(ValueError, match="needs state_critic"):
        Policy(ModelConfig(state_critic_trunk_features=True))


@pytest.mark.parametrize("trunk_features", [False, True])
def test_the_value_logits_give_the_trunk_no_gradient(trunk_features):
    """The value logits' gradient reaches the state critic only (with the trunk's features as
    an input too: they are detached); the policy logits' gradient reaches the trunk and not
    the critic."""
    policy = live_critic(make_policy(state_critic=True, state_critic_trunk_features=trunk_features))
    obs = make_obs((2, 3), 6)
    carry = policy.initial_carry(3, 6, "cpu")
    reset = torch.zeros(2, 3, dtype=torch.bool)
    outputs = policy.sequence(obs, carry, reset, privileged=make_state_record((2, 3), 6))

    def reached(output):
        policy.zero_grad(set_to_none=True)
        output.square().sum().backward(retain_graph=True)
        return {
            name.split(".")[0]
            for name, parameter in policy.named_parameters()
            if parameter.grad is not None and parameter.grad.abs().sum() > 0
        }

    assert reached(outputs.value_logits) == {"state_critic"}
    policy_reached = reached(outputs.logits)
    assert {"encoder", "blocks", "heads"} <= policy_reached
    assert "state_critic" not in policy_reached


def test_the_policy_logits_do_not_depend_on_the_critic():
    """Another record or other critic weights change the value logits and nothing else; the
    policy logits equal the acting-only step's."""
    policy = live_critic(make_policy(state_critic=True, state_critic_trunk_features=True))
    obs = make_obs((3,), 6)
    carry = torch.randn(policy.initial_carry(3, 6, "cpu").shape)
    with torch.no_grad():
        given = policy.step(obs, carry, privileged=make_state_record((3,), 6))
        other = policy.step(obs, carry, privileged=make_state_record((3,), 6, seed=5))
        acting = policy.step(obs, carry, acting_only=True)
        live_critic(policy)  # new critic weights
        moved = policy.step(obs, carry, privileged=make_state_record((3,), 6))
    for output in (other, acting, moved):
        assert torch.equal(given[0], output[0])
        assert torch.equal(given[2], output[2])
    assert (given[1] - other[1]).abs().max() > 1e-3
    assert (given[1] - moved[1]).abs().max() > 1e-3
    with pytest.raises(ValueError, match="state-critic"):
        policy.step(obs, carry)


def test_step_and_sequence_give_one_value():
    policy = live_critic(make_policy(state_critic=True, state_critic_trunk_features=True))
    obs = make_obs((1, 3), 6)
    carry = torch.randn(policy.initial_carry(3, 6, "cpu").shape)
    record = make_state_record((1, 3), 6)
    with torch.no_grad():
        whole = policy.sequence(obs, carry, torch.zeros(1, 3, dtype=torch.bool), privileged=record)
        tick = type(obs)(**{name: value[0] for name, value in vars(obs).items()})
        _, value_logits, _ = policy.step(tick, carry, privileged=record[0])
    torch.testing.assert_close(whole.value_logits[0], value_logits, rtol=1e-5, atol=1e-5)


def make_critic(width: int = 32, outputs: int = 12, **keywords) -> StateCritic:
    """A small critic for teams of up to 4 and 6 field slots, its last layer away from its
    near-zero start."""
    torch.manual_seed(0)
    critic = StateCritic(width, outputs, 4, 6, **keywords)
    with torch.no_grad():
        critic.output.weight.normal_(std=0.1)
    return critic


def test_the_layout_and_its_widths():
    """The input's width at 4v4 and 16v16 with the default game's field slots (the ship's own
    inputs, a row of each other ship and of each field slot, the globals), the same width
    ego_inputs builds, and the network's shape; the default scales are the game's gun range
    and top level speed, the largest among the default lineup's types."""
    config = game.GameConfig()
    fields = field_slots(config)
    assert ModelConfig().state_critic_fields == fields
    for team_size in (4, 16):
        others = 2 * team_size - 1
        width = OWN_INPUTS + others * SHIP_INPUTS + fields * FIELD_INPUTS + GLOBAL_INPUTS
        assert sum(ego_layout(team_size, fields).values()) == width
    team_size, trunk_width = 4, 128
    critic = StateCritic(256, ModelConfig().value_bins, team_size, fields, trunk_width=trunk_width)
    obs = make_obs((1,), 2 * team_size, fields=fields)
    record = make_state_record((1,), 2 * team_size)
    built = critic.ego_inputs(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
    assert built.shape[-1] == critic.inputs == sum(ego_layout(team_size, fields).values())
    assert critic.hidden[0].linear.in_features == critic.inputs + trunk_width
    assert len(critic.hidden) == 3
    gun_range, speed_scale = lineup_scales()
    assert critic.gun_range == gun_range and critic.speed_scale == speed_scale
    types = [card.TYPE_NAMES.index(name) for name in config.lineup]
    assert gun_range == pytest.approx(max(game_value("gun_range", config, t) for t in types))
    assert speed_scale == pytest.approx(max(game_value("cruise_speed", config, t) for t in types))
    with pytest.raises(ValueError, match="at most"):
        obs = make_obs((1,), 10)
        critic(make_state_record((1,), 10), obs.globals, obs.field, obs.field_pos, obs.field_mask)


def rigid_motion(record, obs, angle: float, shift: tuple[float, float]):
    """The record and the observation's globals and field centres with the whole world rotated
    by `angle` about the origin and then moved by `shift` (metres)."""
    cos, sin = math.cos(angle), math.sin(angle)

    def turn(x, y):
        return cos * x - sin * y, sin * x + cos * y

    moved = record.clone()
    alive = record[..., ALIVE : ALIVE + 1]
    x, y = turn(record[..., 0], record[..., 1])
    moved[..., 0], moved[..., 1] = x + shift[0], y + shift[1]
    moved[..., 0:2] *= alive
    moved[..., 2], moved[..., 3] = turn(record[..., 2], record[..., 3])
    moved[..., 4], moved[..., 5] = turn(record[..., 4], record[..., 5])
    globals_ = obs.globals.clone()
    for centre in (0, 3):
        x, y = turn(obs.globals[..., centre], obs.globals[..., centre + 1])
        globals_[..., centre] = x + shift[0] / ZONE_SCALE
        globals_[..., centre + 1] = y + shift[1] / ZONE_SCALE
    x, y = turn(obs.field_pos[..., 0], obs.field_pos[..., 1])
    field_pos = torch.stack([x + shift[0], y + shift[1]], -1)
    return moved, globals_, field_pos


def test_every_ships_input_is_the_same_wherever_and_however_the_world_is_turned():
    """Rotating the whole world (ships, headings, velocities, zones, fields) about the origin
    and moving it leaves every ship's input unchanged, the dead ships' too (each team keeps a
    living ship)."""
    critic = make_critic()
    record = make_state_record((5,), 8, seed=3)
    record[:, [0, 4], ALIVE] = 1.0  # a living ship on each team
    record[..., 2:4] = record[..., 2:4] + torch.tensor([1.0, 0.0]) * (record[..., 2:4] == 0).all(
        -1, keepdim=True
    )  # the revived ships' headings
    obs = make_obs((5,), 8, fields=6)
    obs.field_mask[:, 2] = False
    obs.globals[..., [0, 1, 3, 4]] *= 0.5
    given = critic.ego_inputs(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
    assert (record[..., ALIVE] < 0.5).any()
    for angle, shift in ((0.7, (0.0, 0.0)), (0.0, (900.0, -300.0)), (-2.4, (-1500.0, 2200.0))):
        moved, globals_, field_pos = rigid_motion(record, obs, angle, shift)
        torch.testing.assert_close(
            critic.ego_inputs(moved, globals_, obs.field, field_pos, obs.field_mask),
            given,
            rtol=1e-4,
            atol=1e-4,
        )


def test_the_slots_are_nearest_first_and_the_unread_ones_last():
    """Each ship's allies and enemies are its team's and the other team's other living ships
    by distance, nearest first, then zero rows with the alive flag 0; the fields likewise by
    the centre's distance, the masked ones zero and last."""
    critic = make_critic()
    record = make_state_record((6,), 8, seed=7)
    obs = make_obs((6,), 8, fields=6)
    obs.field_mask[:, [1, 4]] = False
    inputs = critic.ego_inputs(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
    layout = ego_layout(4, 6)
    blocks = dict(zip(layout, inputs.split(list(layout.values()), -1)))
    allies = blocks["allies"].unflatten(-1, (3, SHIP_INPUTS))
    enemies = blocks["enemies"].unflatten(-1, (4, SHIP_INPUTS))
    fields = blocks["fields"].unflatten(-1, (6, FIELD_INPUTS))
    alive = record[..., ALIVE] > 0.5
    enemy = record[..., ENEMY] > 0.5
    position = record[..., :2]
    for seat in range(6):
        for ship in range(8):
            if not alive[seat, ship]:
                continue
            offsets = position[seat] - position[seat, ship]
            distance = offsets.norm(dim=-1)
            others = alive[seat] & (torch.arange(8) != ship)
            for rows, members in (
                (allies, others & (enemy[seat] == enemy[seat, ship])),
                (enemies, others & (enemy[seat] != enemy[seat, ship])),
            ):
                count = int(members.sum())
                expected = distance[members].sort().values / critic.gun_range
                read = rows[seat, ship, :count]
                torch.testing.assert_close(read[:, 2], torch.log1p(expected), rtol=1e-4, atol=1e-4)
                assert (read[:, -1] == 1).all()
                assert (rows[seat, ship, count:] == 0).all()
            field_distance = (obs.field_pos[seat] - position[seat, ship]).norm(dim=-1)
            expected = field_distance[obs.field_mask[seat]].sort().values / critic.gun_range
            read = fields[seat, ship, :4]
            torch.testing.assert_close(read[:, 2], torch.log1p(expected), rtol=1e-4, atol=1e-4)
            assert (read[:, -1] == 1).all() and (fields[seat, ship, 4:] == 0).all()


def test_another_ship_in_the_ships_own_frame():
    """An enemy one gun range dead ahead of a ship heading +y, flying to the ship's right, reads
    offset (symlog 1, 0), distance symlog 1, bearing (1, 0), heading and velocity to the right,
    its energy, shield and alive 1; the team-mate is the ally."""
    critic = make_critic()
    gun_range, speed_scale = critic.gun_range, critic.speed_scale
    record = torch.zeros(8, COLUMNS)
    record[:3, ALIVE] = 1.0
    record[0, :4] = torch.tensor([100.0, 200.0, 0.0, 1.0])  # heading +y
    record[1, :8] = torch.tensor(
        [100.0, 200.0 + gun_range, 1.0, 0.0, speed_scale, 0.0, 0.5, 0.25]
    )  # ahead, nose and velocity to +x
    record[1, ENEMY] = 1.0
    record[2, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    obs = make_obs((), 8, fields=0)
    inputs = critic.ego_inputs(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
    layout = ego_layout(4, 6)
    enemy_row = inputs[0, layout["own"] + layout["allies"] :][:SHIP_INPUTS]
    one = math.log1p(1.0)
    assert enemy_row.tolist() == pytest.approx(
        [one, 0.0, one, 1.0, 0.0, 0.0, -1.0, 0.0, -one, 0.5, 0.25, 1.0], abs=1e-5
    )
    ally_row = inputs[0, layout["own"] :][:SHIP_INPUTS]
    assert ally_row[-1] == 1.0 and inputs[0, layout["own"] + SHIP_INPUTS] == 0.0


def test_dead_ships_and_masked_or_absent_fields_are_not_read():
    """A dead ship's state columns (other than its flags) and a masked field's contents change
    no output; masking every field equals having no field slots, and a seat with no living
    enemy gives finite values."""
    critic = make_critic()
    record = make_state_record((4,), 8)
    obs = make_obs((4,), 8, fields=5)
    dead = record[..., ALIVE] < 0.5
    assert dead.any()

    def run(record, field, field_pos, field_mask):
        with torch.no_grad():
            return critic(record, obs.globals, field, field_pos, field_mask)

    base = run(record, obs.field, obs.field_pos, obs.field_mask)
    changed = record.clone()
    changed[..., :8][dead] = torch.randn(int(dead.sum()), 8) * 1000.0
    live = ~dead
    torch.testing.assert_close(
        run(changed, obs.field, obs.field_pos, obs.field_mask)[live], base[live]
    )

    mask = obs.field_mask.clone()
    mask[:, [1, 4]] = False
    field, field_pos = obs.field.clone(), obs.field_pos.clone()
    field[:, [1, 4]] = 1e3
    field_pos[:, [1, 4]] = 1e7
    kept = [0, 2, 3]
    torch.testing.assert_close(
        run(record, field, field_pos, mask),
        run(record, obs.field[:, kept], obs.field_pos[:, kept], obs.field_mask[:, kept]),
    )
    none = run(record, obs.field[:, :0], obs.field_pos[:, :0], obs.field_mask[:, :0])
    all_masked = run(record, field, field_pos, torch.zeros_like(mask))
    torch.testing.assert_close(none, all_masked)

    no_enemy = record.clone()  # every enemy dead
    enemy = record[..., ENEMY] > 0.5
    no_enemy[..., : ALIVE + 1] *= (~enemy)[..., None]
    assert torch.isfinite(run(no_enemy, obs.field, obs.field_pos, obs.field_mask)).all()


def test_a_living_ships_value_does_not_depend_on_the_slot_order():
    """Permuting the slots permutes the living ships' outputs."""
    critic = make_critic()
    record = make_state_record((3,), 8)
    obs = make_obs((3,), 8)
    order = torch.randperm(8)
    with torch.no_grad():
        given = critic(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
        permuted = critic(record[:, order], obs.globals, obs.field, obs.field_pos, obs.field_mask)
    alive = record[:, order, ALIVE] > 0.5
    torch.testing.assert_close(permuted[alive], given[:, order][alive])


def test_the_record_holds_the_true_state_whatever_the_fog():
    """state_critic_record against the game: every ship's true state on its row, the seat's
    team and the enemy told apart, dead ships zero but for their flags, the clock the game's
    seconds; an enemy hidden from the fogged view is at its true position."""
    config = game.GameConfig(training_spawn=True)
    assert config.fog
    envs = 4
    state = game.reset(
        config, envs, torch.full((envs, 2), 3), torch.Generator().manual_seed(0), "cpu"
    )
    for _ in range(30):
        action = torch.zeros(envs, state.exists.shape[1], 3, dtype=torch.long)
        action[..., 1] = 1
        state, _ = game.tick(config, state, action, torch.Generator().manual_seed(1))
    state = dataclasses.replace(state, flags=state.flags.clone())
    state.alive[0, 0] = False
    seat_environment = torch.arange(envs).repeat(2)
    seat_team = torch.arange(2).repeat_interleave(envs)
    record = state_critic_record(state, seat_environment, seat_team)
    assert record.shape == (2 * envs, state.exists.shape[1], COLUMNS)
    assert record.dtype == torch.float32

    team = state.team.index_select(0, seat_environment)
    alive = (state.alive & state.exists).index_select(0, seat_environment)
    exists = state.exists.index_select(0, seat_environment)
    assert torch.equal(record[..., ALIVE] > 0.5, alive)
    assert torch.equal(record[..., ENEMY] > 0.5, (team != seat_team[:, None]) & exists)
    assert (record[..., :8][~alive] == 0).all()
    for column, name in enumerate(("x", "y", "heading_cos", "heading_sin")):
        true = getattr(state, name).index_select(0, seat_environment)
        assert torch.equal(record[..., column][alive], true[alive]), name
    seconds = state.tick.float() * state.constants["tick_length"]
    assert torch.equal(
        record[..., CLOCK],
        seconds.index_select(0, seat_environment)[:, None].expand_as(record[..., CLOCK]),
    )
    view = game.observe(config, state, 0)
    hidden = (state.team != 0) & state.alive & ~view.visible
    assert hidden.any()
    assert torch.equal(record[:envs, :, 0][hidden], state.x[hidden])


def test_a_ships_value_moves_when_another_living_ship_moves_relative_to_it():
    """Moving one living enemy changes the value of a ship on the seat's team; moving a dead
    one changes nothing."""
    critic = make_critic()
    record = make_state_record((1,), 8, seed=4)
    record[0, :, ALIVE] = 1.0
    record[0, 7, ALIVE] = 0.0
    record[0, 7, :8] = 0.0
    obs = make_obs((1,), 8)

    def value(record):
        with torch.no_grad():
            return critic(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)[0, 0]

    base = value(record)
    moved = record.clone()
    moved[0, 5, 0] += 300.0
    assert (value(moved) - base).abs().max() > 1e-6
    dead_moved = record.clone()
    dead_moved[0, 7, 0] += 300.0
    torch.testing.assert_close(value(dead_moved), base)


@pytest.mark.slow
def test_a_fresh_critic_learns_a_state_dependent_value_quickly_under_bf16():
    """From the model's start (the output layer orthogonal with gain 0.01), 60 Adam steps at
    the learner's rate under bf16 autocast fit a value that depends on the state (the living
    count difference plus the ship's distance from the zone's centre in km) to an explained
    variance above 0.3."""
    from bnb.learn.config import LearnConfig
    from bnb.model.value import buffered_centres, decode_value, hl_gauss_targets

    torch.manual_seed(0)
    config = ModelConfig()
    centres = buffered_centres(-8.0, 8.0)
    critic = StateCritic(
        config.state_critic_width,
        centres.shape[-1],
        config.state_critic_team_size,
        config.state_critic_fields,
    )
    seats, slots = 256, 8
    record = make_state_record((seats,), slots, seed=1)
    obs = make_obs((seats,), slots, seed=1)
    alive, enemy = record[..., ALIVE] > 0.5, record[..., ENEMY] > 0.5
    difference = (alive & ~enemy).sum(-1, keepdim=True) - (alive & enemy).sum(-1, keepdim=True)
    zone = obs.globals[..., None, 0:2] * ZONE_SCALE
    target = difference.float() + (record[..., :2] - zone).norm(dim=-1) / 1000.0
    rows = alive & ~enemy
    goal = hl_gauss_targets(target, centres)
    optimiser = torch.optim.Adam(critic.parameters(), lr=LearnConfig().learning_rate)
    for _ in range(60):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = critic(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
        loss = -(goal * torch.log_softmax(logits.float(), -1)).sum(-1)[rows].mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    value = decode_value(logits.float().detach(), centres)[rows]
    explained = 1.0 - (target[rows] - value).var() / target[rows].var()
    assert explained > 0.3


@pytest.mark.gpu
@pytest.mark.slow
def test_the_critic_compiles_fullgraph_with_static_shapes_under_bf16(device):
    """torch.compile(fullgraph=True, dynamic=False) of the critic's forward and backward under
    bf16 autocast (no graph break, so no host read) gives the eager values and gradients."""
    critic = make_critic(trunk_width=16).to(device)
    record = make_state_record((4, 3), 8).to(device)
    obs = to_device(make_obs((4, 3), 8, fields=6), device)
    trunk = torch.randn(4, 3, 8, 16).to(device)

    def loss(module):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = module(record, obs.globals, obs.field, obs.field_pos, obs.field_mask, trunk)
        return logits.float().square().mean()

    compiled = torch.compile(critic, fullgraph=True, dynamic=False)
    eager_loss = loss(critic)
    eager_loss.backward()
    eager = [parameter.grad.clone() for parameter in critic.parameters()]
    critic.zero_grad()
    compiled_loss = loss(compiled)
    compiled_loss.backward()
    torch.testing.assert_close(compiled_loss, eager_loss, rtol=2e-2, atol=1e-4)
    for parameter, gradient in zip(critic.parameters(), eager, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, rtol=5e-2, atol=1e-3)
