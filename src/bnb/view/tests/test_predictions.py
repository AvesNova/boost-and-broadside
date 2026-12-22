"""What each side knows and predicts, as the frames carry it (`bnb.view.predictions`): the
full pass plays the match the acting step plays, the heads are decoded as the model decodes
them, and a team's memory is the game's own view. Every size is read from the code."""

import dataclasses

import numpy as np
import pytest
import torch

from bnb import contract, game, model, scripted
from bnb.game import core
from bnb.learn import (
    LearnConfig,
    WeightAverages,
    load_checkpoint,
    save_checkpoint,
    value_centres,
    value_knees,
)
from bnb.model.agent import network, network_step, sample_joint
from bnb.model.policy import motion_after, motion_before, next_state_change
from bnb.model.privileged import privileged_record
from bnb.model.state_critic import state_critic_record
from bnb.model.value import decode_value, hl_gauss_targets, symexp
from bnb.scripted.opponent import dead_reckon
from bnb.view import predictions
from bnb.view.match import OWN_TEMPERATURE, SCRIPTED, TEMPERATURE_RANGE, Match, MatchSettings
from bnb.view.play.game_process import Game
from bnb.view.snapshot import Snapshot

SIZES = (2, 2)
SEED = 3
TICKS = 24


def dealt(sizes=SIZES, seed: int = SEED, **settings):
    """A deal of the game with `settings` over its own: (config, state, generator)."""
    config = dataclasses.replace(core.GameConfig(), **settings)
    generator = torch.Generator().manual_seed(seed)
    state = game.deal(config, 1, sum(sizes), torch.tensor([list(sizes)]), generator, "cpu")
    return config, state, generator


def scripted_tick(config, state, generator):
    """The state after one tick of the scripted agent on both teams."""
    uniforms = scripted.draw_uniforms(1, state.x.shape[-1], generator, "cpu")
    action, _ = scripted.decide(scripted.ScriptedConfig(), state, None, None, uniforms)
    return game.tick(config, state, action, generator)[0]


def fresh_policy(seed: int = 0, **fields) -> model.Policy:
    """A fresh policy in eval mode. One whose critic reads a record has its zero-initialised
    parameters drawn too: the critic's own encoder starts at zero, and the record would
    change nothing."""
    torch.manual_seed(seed)
    policy = model.Policy(model.ModelConfig(**fields)).eval()
    if policy.config.critic_record is None:
        return policy
    with torch.no_grad():
        for parameter in policy.parameters():
            if not parameter.any():
                parameter.normal_(0.0, 0.1)
    return policy


def saved(directory, learn: LearnConfig | None = None, **fields) -> str:
    """The `net:` spec of a fresh untrained network's checkpoint in `directory`."""
    learn = LearnConfig() if learn is None else learn
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig(**fields))
    path = directory / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, learn), learn)
    return f"net:{path}:ema"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    """A fresh default network's checkpoint."""
    return saved(tmp_path_factory.mktemp("net"))


# The single pass --------------------------------------------------------------------------

RECORDS = {"privileged": privileged_record, "state": state_critic_record}
VARIATIONS = {
    "the default": {},
    "longer horizons and every optional head": dict(
        next_state_horizons=(1, 4, 16),
        angle_column=True,
        enemy_action_head=True,
        horizon_fate=True,
        horizon_incoming=True,
        horizon_shield=True,
    ),
    "a game token in the trunk": dict(game_token="full"),
    "no temporal sublayer": dict(temporal=False),
    "a feed-forward trunk": dict(kind="ffn"),
    "a privileged critic": dict(privileged_critic=True),
    "a state critic": dict(state_critic=True),
    "an opponent-win-rate critic": dict(opponent_win_rate_critic=True),
}


@pytest.mark.parametrize("fields", VARIATIONS.values(), ids=VARIATIONS.keys())
def test_the_full_pass_gives_the_acting_steps_joint_action_logits_and_carry(fields):
    """Tick after tick from one carry and one generator state, with the critic's record
    given when the true state has it: the policy logits, the sampled joint action and the
    carry are network_step's bit for bit; the value logits are its too exactly when the
    critic reads the observation alone or steps acting-only. Every variation's outputs
    decode for the frame."""
    policy = fresh_policy(**fields)
    config, state, generator = dealt()
    acting = network(policy, bf16=False)
    carry = policy.initial_carry(1, sum(SIZES), "cpu")
    offset = model.draw_position_offset(policy.config, 1, generator, "cpu")
    record = RECORDS.get(policy.config.critic_record)
    with torch.no_grad():
        for tick in range(6):
            view = game.observe(config, state, 0)
            draws = [torch.Generator().manual_seed(tick) for _ in range(2)]
            step = network_step(acting, view, carry, offset, draws[0])
            given, valued = predictions.critic_inputs(policy.config, state, 0, view.field.shape[-2])
            full, outputs = predictions.full_step(
                policy, False, view, carry, offset, draws[1], given, not valued
            )
            assert torch.equal(full.joint, step.joint)
            assert torch.equal(full.logits, step.logits)
            assert torch.equal(full.carry, step.carry)
            assert full.carry.dtype == carry.dtype
            assert torch.equal(draws[0].get_state(), draws[1].get_state())
            assert valued != policy.config.opponent_win_rate_critic
            if record is None:
                assert given is None and torch.equal(full.value_logits, step.value_logits)
            else:
                seat = torch.zeros(1, dtype=torch.long)
                assert torch.equal(given, record(state, seat, seat))
                assert not torch.equal(full.value_logits, step.value_logits)
            assert outputs.next_state.shape[-2:] == (
                len(policy.config.next_state_head_columns),
                policy.config.next_state_bins,
            )
            made = predictions.heads(policy, None, view, state, outputs, valued)
            assert made.next_state.change.shape == (sum(SIZES), policy.config.next_state_size)
            assert int(made.next_state.ticks) == policy.config.next_state_horizons[-1]
            assert (made.enemy_action is not None) == policy.config.enemy_action_head
            assert made.value is None  # no support given: nothing to decode with
            carry = step.carry
            state, _ = game.tick(config, state, contract.split_joint(step.joint), generator)


def test_the_policys_own_temperature_is_the_acting_steps_draw_and_another_keeps_its_logits():
    """At the policy's own temperature the full pass samples network_step's joint action bit
    for bit. At any other the logits, the carry and the generator's draws are the same, and
    at the greedy one the action is the logits' most likely."""
    policy = fresh_policy()
    config, state, generator = dealt()
    acting = network(policy, bf16=False)
    carry = policy.initial_carry(1, sum(SIZES), "cpu")
    offset = model.draw_position_offset(policy.config, 1, generator, "cpu")
    greedy, hottest = TEMPERATURE_RANGE
    others = (greedy, 0.5 * (greedy + OWN_TEMPERATURE), hottest)
    differed = False
    with torch.no_grad():
        for tick in range(6):
            view = game.observe(config, state, 0)
            draw = torch.Generator().manual_seed(tick)
            step = network_step(acting, view, carry, offset, draw)
            own, _ = predictions.full_step(
                policy,
                False,
                view,
                carry,
                offset,
                torch.Generator().manual_seed(tick),
                temperature=OWN_TEMPERATURE,
            )
            assert torch.equal(own.joint, step.joint)
            assert torch.equal(own.logits, step.logits) and torch.equal(own.carry, step.carry)
            for temperature in others:
                drawn = torch.Generator().manual_seed(tick)
                other, _ = predictions.full_step(
                    policy, False, view, carry, offset, drawn, temperature=temperature
                )
                assert torch.equal(other.logits, step.logits)
                assert torch.equal(other.carry, step.carry)
                assert torch.equal(drawn.get_state(), draw.get_state())
                differed = differed or not torch.equal(other.joint, step.joint)
                if temperature == greedy:
                    assert torch.equal(other.joint, step.logits.argmax(-1))
            carry = step.carry
            state, _ = game.tick(config, state, contract.split_joint(step.joint), generator)
    assert differed  # another temperature is another match


def test_a_colder_temperature_raises_the_modes_share_of_the_sampled_actions():
    """One row of joint logits sampled many times at each temperature from the same draws:
    the most likely action's share is all of them at the greedy temperature, falls as the
    temperature rises, and is near the tempered distribution's own at each."""
    rows = 4096
    logits = torch.linspace(-1.0, 1.0, contract.JOINT).expand(rows, contract.JOINT)
    mode = int(logits[0].argmax())
    greedy, hottest = TEMPERATURE_RANGE
    cold = 0.5 * (greedy + OWN_TEMPERATURE)
    assert greedy < cold < OWN_TEMPERATURE < hottest
    shares = {}
    for temperature in (greedy, cold, OWN_TEMPERATURE, hottest):
        generator = torch.Generator().manual_seed(SEED)
        joint = predictions.sampled_joint(logits, temperature, generator)
        assert joint.shape == (rows,) and int(joint.max()) < contract.JOINT
        shares[temperature] = float((joint == mode).float().mean())
    assert shares[greedy] == 1.0
    assert shares[greedy] > shares[cold] > shares[OWN_TEMPERATURE] > shares[hottest]
    for temperature in (cold, OWN_TEMPERATURE, hottest):
        expected = float(torch.softmax(logits[0] / temperature, -1)[mode])
        deviation = (expected * (1.0 - expected) / rows) ** 0.5
        assert abs(shares[temperature] - expected) < 5.0 * deviation
    own = predictions.sampled_joint(logits, OWN_TEMPERATURE, torch.Generator().manual_seed(SEED))
    model_own = sample_joint(logits, torch.Generator().manual_seed(SEED))
    assert torch.equal(own, model_own)


def test_a_state_critic_too_small_for_the_match_steps_acting_only():
    """A state critic reads at most twice its team size of ship slots: a larger match gives
    it no record and its value is not read."""
    policy = fresh_policy(state_critic=True)
    sizes = (policy.config.state_critic_team_size + 1,) * 2
    config, state, _ = dealt(sizes)
    view = game.observe(config, state, 0)
    slots = view.field.shape[-2]
    assert predictions.critic_inputs(policy.config, state, 0, slots) == (None, False)
    side = Seat(policy, policy.initial_carry(1, sum(sizes), "cpu"), torch.zeros(1, 2))
    with torch.no_grad():
        decided = predictions.network_decision(side, view, state, 0, torch.Generator())
    assert decided.heads.value is None and decided.heads.policy.shown.any()


@dataclasses.dataclass
class Seat:
    """What network_decision reads of a side (bnb.view.match.NetworkSide's fields)."""

    policy: object
    carry: torch.Tensor
    offset: torch.Tensor
    bf16: bool = False
    support: object = None


class ActingMatch(Match):
    """The match stepped as before the predictions: each network side by network_step, its
    step kept in `steps` by team."""

    def decide(self, state, flown=None):
        action = torch.zeros((1, self.slots, 3), dtype=torch.long)
        self.steps = {}
        if any(side is None for side in self.sides):
            uniforms = scripted.draw_uniforms(1, self.slots, self.generator, "cpu")
            action, _ = scripted.decide(self.agent, state, None, None, uniforms)
        for team, side in enumerate(self.sides):
            if side is None:
                continue
            view = game.observe(self.config, state, team)
            acting = network(side.policy, side.bf16)
            step = network_step(acting, view, side.carry, side.offset, self.generator)
            side.carry = step.carry
            self.steps[team] = step
            mine = (state.team == team)[..., None]
            action = torch.where(mine, contract.split_joint(step.joint), action)
        return action


def without_predictions(frame: Snapshot) -> dict:
    """Every array and number a frame had before it carried predictions, by name."""
    values = {}
    for field in dataclasses.fields(frame):
        value = getattr(frame, field.name)
        if field.name == "predictions":
            continue
        if dataclasses.is_dataclass(value):
            values |= {
                f"{field.name}.{part.name}": getattr(value, part.name)
                for part in dataclasses.fields(value)
            }
        else:
            values[field.name] = value
    return values


def arrays(value, prefix: str = "") -> dict:
    """Every array of a (nested) dataclass by its dotted name; None fields as None."""
    if value is None or isinstance(value, np.ndarray):
        return {prefix: value}
    found = {}
    for field in dataclasses.fields(value):
        found |= arrays(getattr(value, field.name), f"{prefix}.{field.name}")
    return found


def same_values(first: dict, second: dict) -> bool:
    """Whether two dicts of arrays, numbers and None hold the same values."""
    return first.keys() == second.keys() and all(
        np.array_equal(first[name], second[name]) for name in first
    )


@pytest.fixture(scope="module")
def played(checkpoint):
    """A fogged match, a network against the scripted agent, played both ways from one
    seed: (the frames with predictions, the acting-only frames, each tick's acting steps of
    team 0, the states before each tick)."""
    settings = MatchSettings(SIZES, SEED, (checkpoint, SCRIPTED))
    watched, acting = Match(settings), ActingMatch(settings)
    frames, reference, steps, states = [watched.frame()], [acting.frame()], [], []
    for _ in range(TICKS):
        states.append(watched.state)
        frames.append(watched.step())
        reference.append(acting.step())
        steps.append(acting.steps[0])
    assert torch.equal(watched.generator.get_state(), acting.generator.get_state())
    assert torch.equal(watched.sides[0].carry, acting.sides[0].carry)
    return frames, reference, steps, states


def test_a_network_sides_frames_are_the_acting_steps_frames(played):
    """Computing the predictions changes nothing of the match: every value the frames had
    before is the same, tick for tick."""
    frames, reference, _, _ = played
    for frame, before in zip(frames, reference, strict=True):
        assert same_values(without_predictions(frame), without_predictions(before))
    assert frames[0].predictions.team0.heads is None  # a deal: nothing decided yet
    assert all(frame.predictions.team0.heads is not None for frame in frames[1:])
    assert all(frame.predictions.team1.heads is None for frame in frames)


def test_the_value_is_the_models_own_decode_on_the_checkpoints_support(played):
    """The frame's values are decode_value of the acting step's value logits over the
    learn config's support, on the side's own living ships and zero elsewhere."""
    frames, _, steps, _ = played
    config = model.ModelConfig()
    learn = LearnConfig()
    centres, knees = value_centres(learn, config.value_bins), value_knees(learn)
    for frame, step in zip(frames[1:], steps, strict=True):
        heads = frame.predictions.team0.heads
        expected = decode_value(step.value_logits[0], centres, knees).numpy()
        assert list(heads.value.levels) == list(config.value_level_names)
        assert heads.value.values.shape == (sum(SIZES), config.value_levels)
        np.testing.assert_array_equal(heads.value.values[heads.own], expected[heads.own])
        assert not heads.value.values[~heads.own].any()
    assert any(frame.predictions.team0.heads.value.values.any() for frame in frames[1:])


def test_a_checkpoint_with_other_levels_than_its_model_shows_no_value(tmp_path):
    """A learn config whose critic levels are not the model's gives no support, so no
    value is decoded; the default checkpoint's support is the learn config's."""
    other = saved(tmp_path, LearnConfig(single_critic=True))
    config = model.ModelConfig()
    path = other.removeprefix("net:").removesuffix(":ema")
    learned = load_checkpoint(path, "cpu")["learn_config"]
    assert predictions.learned_value_support(learned, config) is None
    match = Match(MatchSettings(SIZES, SEED, (other, SCRIPTED), {"field_count": 0}))
    assert match.sides[0].support is None
    assert match.step().predictions.team0.heads.value is None


def test_the_policys_marginals_agree_with_the_joints_split(played):
    """Each marginal is the joint distribution summed over the joint indices that
    split_joint gives that stick, power or fire."""
    likely = torch.softmax(torch.randn(5, contract.JOINT, generator=torch.manual_seed(1)), -1)
    parts = contract.split_joint(torch.arange(contract.JOINT))
    sizes = (contract.STICKS, contract.POWERS, contract.FIRES)
    for marginal, part, size in zip(predictions.marginals(likely), parts.unbind(-1), sizes):
        expected = torch.zeros(5, size).index_add(1, part, likely)
        torch.testing.assert_close(marginal, expected)
    frames, _, steps, _ = played
    heads = frames[-1].predictions.team0.heads
    stick, power, fire = predictions.marginals(torch.softmax(steps[-1].logits[0], -1))
    np.testing.assert_allclose(heads.policy.stick[heads.own], stick.numpy()[heads.own])
    np.testing.assert_allclose(heads.policy.power[heads.own], power.numpy()[heads.own])
    np.testing.assert_allclose(heads.policy.fire[heads.own], fire.numpy()[heads.own])
    assert heads.policy.stick.shape == (sum(SIZES), contract.STICKS)
    assert (
        np.array_equal(heads.policy.shown, heads.own) and not heads.policy.stick[~heads.own].any()
    )
    np.testing.assert_allclose(heads.hit[heads.observed].sum(-1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(heads.incoming[heads.observed].sum(-1), 1.0, rtol=1e-5)
    assert heads.hit.shape == (sum(SIZES), model.ModelConfig().hit_classes)
    assert heads.incoming.shape == (sum(SIZES), len(model.ModelConfig().incoming_classes))
    low, high = model.ModelConfig().damage_column.low, model.ModelConfig().damage_column.high
    assert ((heads.damage[heads.observed] > low) & (heads.damage[heads.observed] < high)).all()
    assert ((heads.seen[heads.own] > 0.0) & (heads.seen[heads.own] < 1.0)).all()


# The next-state head ----------------------------------------------------------------------


def wrapped(angle: torch.Tensor) -> torch.Tensor:
    """An angle (rad) in (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def test_the_next_state_decode_inverts_the_targets_construction_within_a_bins_width():
    """At the longest horizon of a network with several: the exact change turned back is
    the later state's pose, and the head's decode of the HL-Gauss target of that change is
    within a bin of it, through `heads` as the frame carries it."""
    policy = fresh_policy(next_state_horizons=(1, 4))
    config = policy.config
    horizon = config.next_state_horizons[-1]
    size = config.next_state_size
    names = [column.name for column in config.motion_columns]
    game_config, state, generator = dealt((3, 3))
    for _ in range(10):
        state = scripted_tick(game_config, state, generator)
    later = state
    for _ in range(horizon):
        later = scripted_tick(game_config, later, generator)
    seconds = horizon * game_config.tick_length
    before = motion_before(state)[0]
    change = next_state_change(config, before, motion_after(later)[0], seconds)
    x, y, heading = predictions.next_state_pose(config, before, change, seconds)
    alive = (state.alive & later.alive)[0]
    assert alive.sum() >= 4
    torch.testing.assert_close(x[alive], later.x[0][alive], atol=1e-2, rtol=0)
    torch.testing.assert_close(y[alive], later.y[0][alive], atol=1e-2, rtol=0)
    true_heading = torch.atan2(later.heading_sin, later.heading_cos)[0]
    assert wrapped(heading - true_heading)[alive].abs().max() < 1e-4

    # The head's logits when it is certain of the true change (its own training target).
    centres, knees = policy.next_state_centres[-size:], policy.next_state_knees[-size:]
    target = hl_gauss_targets(change, centres, knees, config.next_state_sigma)
    real = symexp(centres, knees[:, None])
    widths = (real[:, 1:] - real[:, :-1]).amax(-1)  # each column's widest bin, target units
    inside = (change > real[:, 0]) & (change < real[:, -1])
    mean, spread = predictions.expectation(torch.log(target), centres, knees)
    assert ((mean - change).abs() < widths)[inside].all()
    assert (spread < 2.0 * widths).all()  # a certain head: a spread of about its sigma

    view = game.observe(game_config, state, 0)
    carry = policy.initial_carry(1, state.x.shape[-1], "cpu")
    with torch.no_grad():
        _, outputs = predictions.full_step(
            policy, False, view, carry, torch.zeros(1, 2), torch.Generator()
        )
    logits = torch.zeros_like(outputs.next_state)
    logits[0, 0, :, -size:] = torch.log(target)
    certain = outputs._replace(next_state=logits)
    made = predictions.heads(policy, None, view, state, certain, valued=True).next_state
    assert int(made.ticks) == horizon and list(made.columns) == names
    observed = (view.key_mask & view.visible)[0]
    rows = (observed & alive & inside.all(-1)).numpy()
    assert rows.sum() >= 3
    reach = float(torch.hypot(widths[names.index("along")], widths[names.index("across")]))
    error = np.hypot(made.x - later.x[0].numpy(), made.y - later.y[0].numpy())
    assert (error[rows] < reach).all()
    turned = wrapped(torch.from_numpy(made.heading) - true_heading).abs().numpy()
    assert (turned[rows] < float(widths[names.index("heading")])).all()
    np.testing.assert_allclose(made.change[rows], mean.numpy()[rows], rtol=1e-5, atol=1e-6)
    assert not made.x[~observed.numpy()].any() and (made.sigma[rows] > 0).all()


def test_the_enemy_action_head_is_carried_only_when_the_network_has_it(played):
    """A network with the head gives its marginals for the enemies it sees; the default
    network's frames have none."""
    frames, _, _, _ = played
    assert frames[-1].predictions.team0.heads.enemy_action is None
    policy = fresh_policy(enemy_action_head=True)
    config, state, _ = dealt(fog=False)
    view = game.observe(config, state, 0)
    side = Seat(policy, policy.initial_carry(1, sum(SIZES), "cpu"), torch.zeros(1, 2))
    with torch.no_grad():
        heads = predictions.network_decision(side, view, state, 0, torch.Generator()).heads
    actions = heads.enemy_action
    assert np.array_equal(actions.shown, ~heads.own)  # without fog: every enemy
    np.testing.assert_allclose(actions.stick[actions.shown].sum(-1), 1.0, rtol=1e-5)
    assert (
        actions.stick.shape == (sum(SIZES), contract.STICKS) and not actions.stick[heads.own].any()
    )


# A team's memory --------------------------------------------------------------------------


def test_last_seen_and_dead_reckoning_are_the_games_and_the_scripted_agents_own(played):
    """Per team, on every frame: the hidden enemies are the living rows of the game's team
    view the team does not see, at that view's pose, their age the ticks since seen; the
    scripted side's dead reckoning is its agent's own of the same rows, and the network
    side carries none."""
    frames, _, _, states = played
    tick_length = core.GameConfig().tick_length
    hidden_rows = 0
    for frame, state in zip(frames[1:], states[1:], strict=False):
        assert frame.tick == int(state.tick[0])
        enemies = core.enemy_view(state)
        age = state.ticks_since_seen.float() * tick_length
        reckoned = dead_reckon(enemies, age)
        for team in (0, 1):
            side = frame.predictions.of(team)
            view = core.team_view(state, team)
            enemy = frame.ships.team != team
            shown = enemy & ~frame.ships.visible[team] & view.alive[0].numpy()
            last = side.last_seen
            np.testing.assert_array_equal(last.shown, shown)
            np.testing.assert_array_equal(last.x[shown], view.x[0].numpy()[shown])
            np.testing.assert_array_equal(last.y[shown], view.y[0].numpy()[shown])
            heading = torch.atan2(view.heading_sin, view.heading_cos)[0].numpy()
            np.testing.assert_allclose(last.heading[shown], heading[shown], rtol=1e-6)
            np.testing.assert_allclose(last.age[shown], age[0].numpy()[shown])
            assert (last.age[shown] > 0).all() and not last.x[~shown].any()
            hidden_rows += int(shown.sum())
            if team == 0:  # the network side
                assert side.dead_reckoning is None
                continue
            reckoning = side.dead_reckoning
            np.testing.assert_array_equal(reckoning.shown, shown)
            np.testing.assert_array_equal(reckoning.x[shown], reckoned.x[0].numpy()[shown])
            np.testing.assert_array_equal(reckoning.y[shown], reckoned.y[0].numpy()[shown])
            np.testing.assert_array_equal(reckoning.age, last.age)
    assert hidden_rows > TICKS  # the fog hid someone on most ticks


def test_an_enemy_seen_dead_or_never_seen_is_not_remembered(played):
    """The game's record of a hidden ship, rewritten: once its last sighting says dead, or
    it was never seen, its enemy team keeps no ghost of it."""
    _, _, _, states = played
    state = next(state for state in states[1:] if (state.ticks_since_seen[0] > 0).any())
    ship = int(torch.nonzero(state.ticks_since_seen[0] > 0)[0, 0])
    watcher = 1 - int(state.team[0, ship])
    assert predictions.memory(state, (True, True))[watcher][0].shown[ship]
    for column in (core.SEEN_ALIVE, core.SEEN_KNOWN):
        seen = state.seen.clone()
        seen[0, column, ship] = 0.0
        forgotten = predictions.memory(dataclasses.replace(state, seen=seen), (True, True))
        for kept in forgotten[watcher]:
            assert not kept.shown[ship] and not kept.x[ship]


def test_a_match_without_fog_has_no_memory_and_a_scripted_side_nothing():
    match = Match(MatchSettings(SIZES, SEED, game={"fog": False, "field_count": 0}))
    assert match.frame().predictions is None and match.step().predictions is None


# Branching --------------------------------------------------------------------------------


def test_a_network_sides_branch_replays_its_frames_with_their_predictions(checkpoint):
    """The predictions are outputs of the state a moment keeps: a branch that changes
    nothing gives every frame again, its predictions included, and a moment holds none."""
    settings = MatchSettings(SIZES, SEED, (checkpoint, SCRIPTED), {"field_count": 0})
    played_game = Game(settings)
    frames = [played_game.first] + [played_game.step() for _ in range(TICKS)]
    branch = TICKS // 2
    moment = played_game.moments[branch]
    names = {field.name for field in dataclasses.fields(moment)}
    assert names == {"state", "generator", "settings", "sides", "pilot", "done"}
    played_game.branch(branch, settings, None)
    again = [played_game.step() for _ in range(TICKS - branch)]
    for frame, before in zip(again, frames[branch + 1 :], strict=True):
        assert same_values(without_predictions(frame), without_predictions(before))
        assert same_values(arrays(frame.predictions), arrays(before.predictions))
    assert arrays(frames[-1].predictions)[".team0.heads.next_state.x"].any()
