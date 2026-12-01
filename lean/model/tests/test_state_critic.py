"""The state critic (lean.model.state_critic) and its place in the policy: it alone gives the
value logits, the trunk gets none of its gradient, and the policy logits never read it."""

import dataclasses

import pytest
import torch

from lean import game
from lean.model import ModelConfig, Policy
from lean.model.state_critic import (
    ALIVE,
    CLOCK,
    ENEMY,
    STATE_COLUMNS,
    StateCritic,
    state_critic_record,
)
from lean.model.tests.test_model import make_obs, make_policy

COLUMNS = len(STATE_COLUMNS)


def make_state_record(lead: tuple[int, ...], slots: int, seed: int = 2) -> torch.Tensor:
    """A record with the first half of the slots the seat's team and the rest enemies, about
    three quarters alive (the dead rows zero but for their flags), and one clock."""
    generator = torch.Generator().manual_seed(seed)
    record = torch.randn(*lead, slots, COLUMNS, generator=generator)
    record[..., :2] *= 2000.0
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


def test_dead_ships_and_masked_or_absent_fields_are_not_read():
    """A dead ship's state columns (other than its flags) and a masked field's contents change
    no output; masking every field equals having no field slots (zero fields), and a seat with
    no living enemy gives finite values."""
    torch.manual_seed(0)
    critic = StateCritic(32, 12)
    with torch.no_grad():
        critic.output.weight.normal_(std=0.1)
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


def test_the_ships_are_an_unordered_set():
    """Permuting the slots permutes the per-slot outputs and nothing else."""
    torch.manual_seed(0)
    critic = StateCritic(32, 12)
    record = make_state_record((3,), 8)
    obs = make_obs((3,), 8)
    order = torch.randperm(8)
    with torch.no_grad():
        given = critic(record, obs.globals, obs.field, obs.field_pos, obs.field_mask)
        permuted = critic(record[:, order], obs.globals, obs.field, obs.field_pos, obs.field_mask)
    torch.testing.assert_close(permuted, given[:, order])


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


def test_a_pair_reads_the_other_ship_in_the_ships_own_frame():
    """pair_features: an enemy 1,000 m dead ahead of a ship heading +y, flying to the ship's
    right, reads along symlog(1), across 0, unit direction (1, 0), its heading and velocity
    to the right, its energy and shield, and the enemy flag; a team-mate reads flag 0."""
    record = torch.zeros(3, COLUMNS)
    record[:, ALIVE] = 1.0
    record[0, :4] = torch.tensor([100.0, 200.0, 0.0, 1.0])  # heading +y
    record[1, :8] = torch.tensor([100.0, 1200.0, 1.0, 0.0, 150.0, 0.0, 0.5, 0.25])  # to +x
    record[1, ENEMY] = 1.0
    record[2, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    row = StateCritic.pair_features(record)[0, 1]
    assert row[0].item() == pytest.approx(torch.log1p(torch.tensor(1.0)).item(), abs=1e-5)
    assert row[1].item() == pytest.approx(0.0, abs=1e-5)
    assert row[3:5].tolist() == pytest.approx([1.0, 0.0], abs=1e-6)
    assert row[5:7].tolist() == pytest.approx([0.0, -1.0], abs=1e-6)  # nose to the right
    assert row[7].item() == pytest.approx(0.0, abs=1e-6) and row[8].item() < 0
    assert row[9:].tolist() == pytest.approx([0.5, 0.25, 1.0])
    assert StateCritic.pair_features(record)[0, 2, -1].item() == 0.0


def test_the_pairs_move_a_ships_value_when_another_ship_moves_relative_to_it():
    """Moving one living enemy changes the value of a ship on the seat's team; moving a dead
    one changes nothing."""
    torch.manual_seed(0)
    critic = StateCritic(32, 12)
    with torch.no_grad():
        critic.output.weight.normal_(std=0.1)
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


def test_a_fresh_critic_learns_a_state_dependent_value_quickly_under_bf16():
    """From the model's start (the output layer orthogonal with gain 0.01), 60 Adam steps at
    the learner's rate under bf16 autocast fit a value that depends on the state (the living
    count difference plus the ship's x in km) to an explained variance above 0.05. Catches
    hidden layers whose scale shrinks, so the start's per-state logits are too small to move
    (an unnormalised MLP took about 100 steps to reach 0.05 here)."""
    from lean.learn.config import LearnConfig
    from lean.model.value import buffered_centres, decode_value, hl_gauss_targets

    torch.manual_seed(0)
    critic = StateCritic(ModelConfig().state_critic_width, 63)
    seats, slots = 256, 8
    record = make_state_record((seats,), slots, seed=1)
    obs = make_obs((seats,), slots, seed=1)
    alive, enemy = record[..., ALIVE] > 0.5, record[..., ENEMY] > 0.5
    difference = (alive & ~enemy).sum(-1, keepdim=True) - (alive & enemy).sum(-1, keepdim=True)
    target = difference.float() + record[..., 0] / 1000.0
    rows = alive & ~enemy
    centres = buffered_centres(-8.0, 8.0)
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
    assert explained > 0.05
