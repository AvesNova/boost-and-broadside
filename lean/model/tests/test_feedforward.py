"""The feed-forward baselines (ModelConfig.kind "ffn" and "simba", lean.model.feedforward).
Each test names the assumption it guards."""

import math
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call, vmap

from lean import contract, game
from lean.model import ModelConfig, Packing, Policy, parameter_counts
from lean.model.agent import split_weights, stepper_weights
from lean.model.agent import template as agent_template
from lean.model.feedforward import (
    EXISTS,
    FIELD_SLOT_FEATURES,
    GLOBAL_SLOT_FEATURES,
    GRADIENT,
    OUTWARD,
    POSITION_SCALE,
    SAME_TEAM,
    SCALARS,
    SHIP_SLOT_FEATURES,
    VELOCITY,
    ZONE_CENTRES,
    ZONE_SCALE,
    slot_input_size,
    slot_inputs,
)
from lean.model.policy import OBS_FIELDS
from lean.model.tests.test_model import index_obs, make_obs, step_all

FFN = {"kind": "ffn", "width": 256, "blocks": 2}
SIMBA = {"kind": "simba", "width": 296, "blocks": 2}
KINDS = {"ffn": FFN, "simba": SIMBA}
DEFAULT_PARAMETERS = 2_248_967
# The baselines as the paper states them (lean/model/NOTES.md, "Feed-forward baselines";
# docs/rewrite/paper-experiments.md section D): the ego input's width with the default slot
# counts, and the parameters of FFN 2 x 256 and SimBa 296 x 2 with five value levels.
PAPER_EGO_INPUT = 445
PAPER_FFN_PARAMETERS = 825_031
PAPER_SIMBA_PARAMETERS = 2_255_351
# Obs.ship's heading cos and sin: the scalar columns lean.model.feedforward reads neither as
# frame-free scalars nor as one of its named world-frame pairs.
HEADING = tuple(
    column
    for column in range(contract.SHIP_SCALARS)
    if column not in {*VELOCITY, *OUTWARD, *GRADIENT, *SCALARS}
)
assert len(HEADING) == 2


def make(settings, seed=0) -> Policy:
    torch.manual_seed(seed)
    policy = Policy(ModelConfig(**settings))
    with torch.no_grad():  # the heads' last layers start near zero: let the trunk show
        for last in (*policy.heads.lasts, *policy.auxiliary_heads.lasts):
            last.weight.normal_(std=0.1)
    return policy.eval()


def game_obs(team_size=4, envs=3, ticks=40, seed=0, team=0):
    """A real observation (lean.game.observe, fog on) after `ticks` ticks of random actions,
    as a dict of OBS_FIELDS with a leading T of 1."""
    config = game.GameConfig()
    generator = torch.Generator().manual_seed(seed)
    sizes = torch.full((envs, 2), team_size, dtype=torch.long)
    state = game.reset(config, envs, sizes, generator, "cpu")
    for _ in range(ticks):
        action = torch.stack(
            [
                torch.randint(0, size, state.x.shape, generator=generator)
                for size in (contract.STICKS, contract.POWERS, contract.FIRES)
            ],
            -1,
        )
        state, _ = game.tick(config, state, action, generator)
    obs = game.observe(config, state, team)
    return {name: getattr(obs, name)[None] for name in OBS_FIELDS}


def transformed(obs: dict, angle: float, shift: tuple[float, float]) -> dict:
    """The observation of the same game with the whole world turned by `angle` about the
    origin, then moved by `shift` metres: positions, headings and every world-frame vector."""
    cos, sin = math.cos(angle), math.sin(angle)

    def turn(vector):
        x, y = vector[..., 0], vector[..., 1]
        return torch.stack([cos * x - sin * y, sin * x + cos * y], -1)

    shift_tensor = torch.tensor(shift)
    out = dict(obs)
    out["pos"] = turn(obs["pos"]) + shift_tensor
    out["field_pos"] = turn(obs["field_pos"]) + shift_tensor
    out["heading"] = obs["heading"] + angle
    ship = obs["ship"].clone()
    symlogged = ship[..., list(VELOCITY)]
    velocity = torch.sign(symlogged) * torch.expm1(symlogged.abs())
    ship[..., list(VELOCITY)] = contract.symlog(turn(velocity))
    for pair in (OUTWARD, HEADING, GRADIENT):
        ship[..., list(pair)] = turn(ship[..., list(pair)])
    out["ship"] = ship
    zone = obs["globals"].clone()
    for centre in ZONE_CENTRES:  # over ZONE_SCALE
        zone[..., list(centre)] = turn(zone[..., list(centre)]) + shift_tensor / ZONE_SCALE
    out["globals"] = zone
    return out


def ship_slot(inputs, slot):
    return inputs[..., slot * SHIP_SLOT_FEATURES : (slot + 1) * SHIP_SLOT_FEATURES]


def test_the_default_model_is_unchanged():
    """Catches the switch changing the attention model every checkpoint was trained as."""
    config = ModelConfig()
    assert config.kind == "attention" and config.carry_blocks == config.blocks
    assert parameter_counts(config)["total"] == DEFAULT_PARAMETERS


def test_parameter_counts():
    """Catches a baseline of another size than the paper states: the ego input (a slot of the
    ship, of each of the default's enemies and friends and of each of its fields, the
    globals) PAPER_EGO_INPUT wide; FFN 2x256 PAPER_FFN_PARAMETERS parameters (heads
    included); SimBa 296 x 2 PAPER_SIMBA_PARAMETERS, within 0.3% of the default model."""
    config = ModelConfig()
    ships = 1 + config.slot_enemies + config.slot_friends
    fields = config.slot_fields * FIELD_SLOT_FEATURES
    assert slot_input_size(config) == ships * SHIP_SLOT_FEATURES + fields + GLOBAL_SLOT_FEATURES
    assert slot_input_size(config) == PAPER_EGO_INPUT
    assert parameter_counts(ModelConfig(**FFN))["total"] == PAPER_FFN_PARAMETERS
    simba = parameter_counts(ModelConfig(**SIMBA))["total"]
    assert simba == PAPER_SIMBA_PARAMETERS
    assert abs(simba - DEFAULT_PARAMETERS) / DEFAULT_PARAMETERS < 0.003


def test_a_config_pickled_before_the_switch_loads_as_the_attention_model():
    """Catches an old checkpoint's ModelConfig (no kind field) loading as a baseline."""
    old = pickle.loads(pickle.dumps(ModelConfig()))
    for name in ("kind", "slot_enemies", "slot_friends", "slot_fields"):
        del old.__dict__[name]
    restored = pickle.loads(pickle.dumps(old))
    assert restored.kind == "attention"
    Policy(restored).load_state_dict(Policy(ModelConfig()).state_dict(), strict=True)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind"):
        Policy(ModelConfig(kind="transformer"))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("slots,fields", [(8, 13), (2, 13), (4, 0), (40, 3)])
def test_shapes_and_steps_equal_the_sequence(kind, slots, fields):
    """Catches a baseline whose outputs differ in shape from the attention model's, a carry
    with blocks, or a rollout step that differs from the learner's sequence: every size,
    fewer ships or fields than slots too (1v1, no fields)."""
    policy = make(KINDS[kind])
    reference = make({})
    ticks, envs = 3, 2
    obs = make_obs((ticks, envs), slots, fields=fields)
    reset = torch.zeros(ticks, envs, dtype=torch.bool)
    carry = policy.initial_carry(envs, slots, "cpu")
    assert carry.numel() == 0
    with torch.no_grad():
        out = policy.sequence(obs, carry, reset)
        expected = reference.sequence(obs, reference.initial_carry(envs, slots, "cpu"), reset)
        outputs, stepped = step_all(policy, obs, carry, reset)
    for name, tensor in out._asdict().items():
        if name == "carry":
            assert tensor.numel() == 0
        elif tensor is None:
            assert getattr(expected, name) is None, name
        else:
            assert tensor.shape == getattr(expected, name).shape, name
            assert torch.isfinite(tensor).all(), name
    for tick, (logits, values) in enumerate(outputs):
        assert torch.allclose(logits, out.logits[tick], atol=1e-5)
        assert torch.allclose(values, out.value_logits[tick], atol=1e-5)
    assert stepped.numel() == 0


def test_slots_are_the_nearest_living_ships_then_the_dead_then_zero():
    """Catches unsorted slots, a dead ship before a living one, a ship of the wrong team, the
    ego in its own friend slots, a ship absent from the view, or a padding slot that is not
    zero. 1 ego and 3 friends, 4 enemies, two enemy slots more than enemies."""
    config = ModelConfig(kind="ffn", slot_enemies=6, slot_friends=4, slot_fields=2)
    slots = 8
    obs = make_obs((1, 1), slots, fields=0)
    ship = torch.zeros(1, 1, slots, contract.SHIP_FEATURES)
    ship[..., SAME_TEAM] = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0.0])  # as the viewer
    ship[..., EXISTS] = 1.0
    ship[..., EXISTS][..., 7] = 0.0  # an enemy never seen
    obs.ship = ship
    obs.heading = torch.zeros(1, 1, slots)
    # Along x: the ego at 0, friends at 300, 100, 200; enemies at 900, 500 (dead), 700, -3000.
    xs = torch.tensor([0.0, 300.0, 100.0, 200.0, 900.0, 500.0, 700.0, -3000.0])
    obs.pos = torch.stack([xs, torch.zeros(slots)], -1)[None, None]
    obs.key_mask = torch.tensor([True, True, True, True, True, False, True, False])[None, None]
    inputs = slot_inputs({name: getattr(obs, name) for name in OBS_FIELDS}, config)[
        0, 0, 0
    ]  # ego 0
    present = SHIP_SLOT_FEATURES - 2

    def along(slot):
        return ship_slot(inputs, slot)[0].item()

    def expected(x):
        return contract.symlog(torch.tensor(x / POSITION_SCALE)).item()

    assert ship_slot(inputs, 0)[present].item() == 1.0  # own slot
    enemy_xs = [700.0, 900.0, 500.0]  # living by distance, then the dead one
    for slot, x in enumerate(enemy_xs, start=1):
        assert along(slot) == pytest.approx(expected(x), abs=1e-5)
        assert ship_slot(inputs, slot)[present].item() == 1.0
        assert ship_slot(inputs, slot)[present + 1].item() == float(x == 500.0)
    for slot in range(1 + len(enemy_xs), 1 + config.slot_enemies):  # no more enemies
        assert torch.equal(ship_slot(inputs, slot), torch.zeros(SHIP_SLOT_FEATURES))
    first_friend = 1 + config.slot_enemies
    for slot, x in enumerate([100.0, 200.0, 300.0], start=first_friend):
        assert along(slot) == pytest.approx(expected(x), abs=1e-5)
    assert torch.equal(ship_slot(inputs, first_friend + 3), torch.zeros(SHIP_SLOT_FEATURES))
    ships = 1 + config.slot_enemies + config.slot_friends
    fields = inputs[ships * SHIP_SLOT_FEATURES :][: config.slot_fields * FIELD_SLOT_FEATURES]
    assert torch.equal(fields, torch.zeros_like(fields))  # no field in this game


def test_fields_are_the_nearest_by_edge_and_unused_ones_are_left_out():
    config = ModelConfig(kind="ffn", slot_fields=2)
    obs = make_obs((1, 1), 2, fields=3)
    obs.pos = torch.zeros(1, 1, 2, 2)
    obs.heading = torch.zeros(1, 1, 2)
    obs.field_pos = torch.tensor([[[[1000.0, 0.0], [600.0, 0.0], [300.0, 0.0]]]])
    obs.field = torch.tensor([[[[0.5, 0.3], [0.05, 0.6], [0.1, -0.3]]]])  # radius / 1,000 m
    obs.field_mask = torch.tensor([[[True, True, False]]])
    inputs = slot_inputs({name: getattr(obs, name) for name in OBS_FIELDS}, config)[0, 0, 0]
    start = (1 + config.slot_enemies + config.slot_friends) * SHIP_SLOT_FEATURES
    first, second = inputs[start:][: 2 * FIELD_SLOT_FEATURES].split(FIELD_SLOT_FEATURES)
    assert first[4].item() == pytest.approx(0.5) and first[5].item() == pytest.approx(0.3)
    assert second[4].item() == pytest.approx(0.05) and second[6].item() == 1.0


@pytest.mark.parametrize("team", [0, 1])
def test_turning_or_moving_the_whole_world_leaves_the_inputs_unchanged(team):
    """Catches a world-frame quantity left in the ego input: a real fogged 4v4 view, turned
    and moved, gives the same input for every ship row."""
    config = ModelConfig(**FFN)
    obs = game_obs(team=team)
    inputs = slot_inputs(obs, config)
    for angle, shift in ((0.0, (1500.0, -700.0)), (2.1, (0.0, 0.0)), (-1.3, (-400.0, 2500.0))):
        other = slot_inputs(transformed(obs, angle, shift), config)
        assert torch.allclose(inputs, other, atol=2e-4), (angle, shift)


@pytest.mark.parametrize("kind", KINDS)
def test_a_ship_outside_the_slots_does_not_change_the_ego(kind):
    """Catches information flowing between ships beyond the slots: at 16v16 (32 rows, 7
    slots of others) a ship outside ego 0's slots, moved further out and with every feature
    changed, leaves ego 0's outputs unchanged; one inside them changes them."""
    policy = make(KINDS[kind])
    obs = game_obs(team_size=16, envs=1, ticks=5)
    config = policy.config
    with torch.no_grad():
        before = policy.sequence(index_obs_dict(obs), policy.initial_carry(1, 32, "cpu"), None)
    pos = obs["pos"][0, 0]
    distance = (pos - pos[0]).norm(dim=-1)
    team = obs["ship"][0, 0, :, SAME_TEAM] > 0.5
    shown = obs["ship"][0, 0, :, EXISTS] > 0.5  # in the view (an enemy seen at least once)
    enemies = (~team & shown).nonzero().flatten()
    far = enemies[distance[enemies].argmax()]
    near = enemies[distance[enemies].argmin()]
    assert enemies.numel() > config.slot_enemies
    for row, unchanged in ((far, True), (near, False)):
        changed = {name: value.clone() for name, value in obs.items()}
        changed["pos"][0, 0, row] = pos[0] + (pos[row] - pos[0]) * (1.5 if unchanged else 0.5)
        changed["ship"][0, 0, row, : contract.SHIP_SCALARS] += 0.3
        changed["pending"][0, 0, row] = 5
        with torch.no_grad():
            after = policy.sequence(
                index_obs_dict(changed), policy.initial_carry(1, 32, "cpu"), None
            )
        same = torch.equal(after.logits[0, 0, 0], before.logits[0, 0, 0])
        assert same == unchanged, row


def index_obs_dict(obs: dict):
    return SimpleNamespace(**obs)


@pytest.mark.parametrize("kind", KINDS)
def test_packed_games_see_only_their_own_game(kind):
    """Catches slots, fields or globals read across packed games: two 2v2 games packed in one
    row of 8 slots give each ship the outputs it has in its game alone."""
    policy = make(KINDS[kind])
    first = game_obs(team_size=2, envs=1, seed=1)
    second = game_obs(team_size=2, envs=1, seed=2)
    packed = {}
    for name in OBS_FIELDS:
        if name in ("globals", "field_mask"):
            packed[name] = torch.stack([first[name], second[name]], -2)
        elif name in ("field", "field_pos"):
            packed[name] = first[name]
        else:
            packed[name] = torch.cat([first[name], second[name]], 2)
    # Both games use the first game's field table, the second none of it.
    packed["field_mask"][..., 1, :] = False
    alone = {name: value.clone() for name, value in second.items()}
    alone["field_mask"] = torch.zeros_like(alone["field_mask"])
    slot_game = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        out = policy.sequence(
            index_obs_dict(packed),
            policy.initial_carry(1, 8, "cpu", games=2),
            torch.zeros(1, 1, 2, dtype=torch.bool),
            packing=Packing(slot_game),
        )
        one = policy.sequence(index_obs_dict(first), policy.initial_carry(1, 4, "cpu"), None)
        two = policy.sequence(index_obs_dict(alone), policy.initial_carry(1, 4, "cpu"), None)
    assert torch.allclose(out.logits[..., :4, :], one.logits, atol=1e-5)
    assert torch.allclose(out.logits[..., 4:, :], two.logits, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_the_league_s_batched_call_gives_each_network_s_own_outputs(kind):
    """Catches a trunk that does not run under torch.func.vmap over stacked weights (the
    league's and the evaluation runner's batched networks)."""
    policies = [make(KINDS[kind], seed) for seed in (0, 1)]
    template = agent_template(policies[0])
    weights = [split_weights(template, stepper_weights(policy)) for policy in policies]
    parameters = {name: torch.stack([w[0][name] for w in weights]) for name in weights[0][0]}
    buffers = {name: torch.stack([w[1][name] for w in weights]) for name in weights[0][1]}
    obs = make_obs((2,), 8, fields=5)
    views = {name: getattr(obs, name) for name in OBS_FIELDS}
    carry = torch.zeros(0, 2, 1, 9, 4, policies[0].config.state_width)
    offset = torch.zeros(2, 1, 2)

    def one(slot_parameters, slot_buffers, view, slot_carry, slot_offset):
        return functional_call(
            template,
            (slot_parameters, slot_buffers),
            (SimpleNamespace(**view), slot_carry, slot_offset),
        )

    stacked_views = {name: value[:, None] for name, value in views.items()}
    with torch.no_grad():
        logits, _, _ = vmap(one, in_dims=(0, 0, 0, 1, 0), out_dims=(0, 0, 1))(
            parameters, buffers, stacked_views, carry, offset
        )
        for index, policy in enumerate(policies):
            single = index_obs(obs, index)
            single = type(single)(**{name: value[None] for name, value in vars(single).items()})
            alone, _, _ = policy.step(single, policy.initial_carry(1, 8, "cpu"))
            assert torch.allclose(logits[index], alone, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_a_training_step_reaches_every_parameter(kind):
    """Catches a parameter the losses do not reach or a non-finite gradient."""
    from lean.model.tests.test_model import training_batch, training_loss

    torch.manual_seed(0)
    policy = Policy(ModelConfig(**KINDS[kind])).train()
    obs, reset, targets = training_batch()
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        optimiser.zero_grad()
        loss, _, _ = training_loss(policy, obs, reset, targets)
        loss.backward()
        dead = [name for name, p in policy.named_parameters() if p.grad is None]
        bad = [name for name, p in policy.named_parameters() if not torch.isfinite(p.grad).all()]
        assert not dead and not bad, (dead, bad)
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], losses
