"""What each side knows and predicts, made where the game runs and decoded to numpy for the
frame (`lean.view.snapshot.Predictions`): the window draws the prediction overlays
(`lean.view.play.overlays`) from those plain numbers, with no model on its side.

A network side's tick is one full pass of its policy (`network_decision`:
`Policy.sequence` over the one tick), which gives the acting step's logits, value logits and
carry (lean.model.agent.network_step's, bit for bit on the CPU: lean/view/tests hold it) and
the auxiliary heads with them. The joint action is sampled from the logits as network_step
samples it, so the match is the one the evaluation runner would play, with or without anyone
watching the predictions. A side may sample at a temperature (`sampled_joint`; 1, the
policy's own distribution, is that same draw); the logits a step returns and the frame's
`Heads` are the network's own at any temperature.

Decoding (`heads`) uses the model's own supports: the next-state bins
(`Policy.next_state_centres`), the damage head's table (`Policy.support`) and, for the
critic, the checkpoint's value range (`learned_value_support`:
lean.train.checkpoint_learn_config of the checkpoint's `learn_config`, then
lean.learn.returns.value_support). The next-state head's
target is a change against dead reckoning in the ship's frame
(lean.model.policy.motion_changes); `next_state_pose` turns it back into a world pose.

A critic that reads more than the observation gets its record when the true state gives it
(`critic_inputs`: the privileged critic's and the state critic's, by the model's own
functions). The opponent-win-rate critic's input is the league's estimate, which a match
here does not have, and a state critic sized for fewer ships or fields than the match cannot
read it: those sides step with `acting_only` and carry no value.

`memory` is what a team keeps of the enemies it does not see: the game's last sighting
(lean.game.core.enemy_view) and, for a scripted side, its agent's dead reckoning of it
(lean.scripted.opponent.dead_reckon), each as the scripted agent's own decision reads them.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from lean import contract
from lean.contract import State
from lean.game import core
from lean.learn import load_checkpoint
from lean.learn.returns import ValueSupport, value_support
from lean.model.agent import AgentStep, precision, sample_joint
from lean.model.policy import Sequence, motion_before
from lean.model.privileged import privileged_record
from lean.model.state_critic import state_critic_record
from lean.model.value import decode_value, symexp
from lean.scripted.opponent import dead_reckon

from .snapshot import Actions, Critic, Heads, Hidden, NextState, Predictions, Side, numpy


def learned_value_support(learn_config: dict, config) -> ValueSupport | None:
    """The critic's support of a policy (its model config `config`) trained under a
    checkpoint's `learn_config`: the learn config's value range, by the trainer's own reading
    of it (lean.train.checkpoint_learn_config), on the model's bins. None when the learn
    config does not rebuild (a field this tree's LearnConfig no longer has) or its levels are
    not the model's: the values then have no known units and are not shown."""
    from lean.train import checkpoint_learn_config  # the trainer's module, only when asked

    try:
        learned = checkpoint_learn_config(learn_config)
    except TypeError:
        return None
    if tuple(learned.level_names) != tuple(config.value_level_names):
        return None
    return value_support(learned, config.value_bins, "cpu")


def checkpoint_value_support(checkpoint: str, config) -> ValueSupport | None:
    """`learned_value_support` of a checkpoint file's learn config."""
    return learned_value_support(load_checkpoint(checkpoint, "cpu")["learn_config"], config)


def critic_inputs(config, state: State, team: int, field_slots: int) -> tuple[Tensor | None, bool]:
    """(the record the critic of a policy with model config `config` reads beside the
    observation, for `team`'s seat in the one environment of `state`; whether its value
    logits are then a value). (None, True): a critic on the observation alone. The
    privileged and the state critics' records are the model's own, from the true state. An
    opponent-win-rate critic, and a state critic sized for fewer ship slots or field slots
    than the match has (`field_slots`: the observation's), cannot be given theirs: (None,
    False), the caller steps acting-only."""
    if config.opponent_win_rate_critic:
        return None, False
    kind = config.critic_record
    if kind is None:
        return None, True
    seat = torch.zeros(1, dtype=torch.long)
    seat_team = torch.full((1,), team, dtype=torch.long)
    if kind == "privileged":
        return privileged_record(state, seat, seat_team), True
    slots = state.x.shape[-1]
    if slots > 2 * config.state_critic_team_size or field_slots > config.state_critic_fields:
        return None, False
    return state_critic_record(state, seat, seat_team), True


OWN_TEMPERATURE = 1.0  # sampling the policy's own distribution
GREEDY_TEMPERATURE = 0.0  # the most likely action, no sampling


def sampled_joint(logits: Tensor, temperature: float, generator) -> Tensor:
    """One joint action per row of categorical logits (..., JOINT) at a sampling temperature:
    lean.model.agent.sample_joint of the logits over the temperature. At OWN_TEMPERATURE the
    logits go in untouched, so the sample is the model's own draw bit for bit; at
    GREEDY_TEMPERATURE the most likely action. `generator` gives the same draws at every
    temperature (at GREEDY_TEMPERATURE they are made and not used), so what the match draws
    after the sample does not depend on it."""
    if temperature == OWN_TEMPERATURE:
        return sample_joint(logits, generator)
    if temperature == GREEDY_TEMPERATURE:
        sample_joint(logits, generator)
        return logits.argmax(-1)
    return sample_joint(logits / temperature, generator)


def full_step(
    policy,
    bf16: bool,
    view,
    carry: Tensor,
    offset: Tensor,
    generator,
    privileged: Tensor | None = None,
    acting_only: bool = False,
    temperature: float = OWN_TEMPERATURE,
) -> tuple[AgentStep, Sequence]:
    """One tick of `policy` on `view` (rows E) with every head: the AgentStep
    lean.model.agent.network_step returns for the same weights (the joint action sampled
    from the logits the same way, the carry in the old carry's dtype) and the pass's Sequence
    (each output with a leading tick axis of 1). privileged: the critic's record (E, N,
    columns) when it reads one; acting_only: the value logits are not read (a critic whose
    inputs cannot be given); temperature: the joint action is sampled at it (`sampled_joint`),
    the step's logits staying the network's own."""
    one_tick = type(view)(
        **{field.name: getattr(view, field.name)[None] for field in dataclasses.fields(view)}
    )
    reset = torch.zeros((1, offset.shape[0]), dtype=torch.bool, device=offset.device)
    with precision(offset.device, bf16):
        outputs = policy.sequence(
            one_tick,
            carry,
            reset,
            offset,
            privileged=None if privileged is None else privileged[None],
            acting_only=acting_only,
        )
    logits = outputs.logits[0].float()
    step = AgentStep(
        sampled_joint(logits, temperature, generator),
        logits,
        outputs.value_logits[0],
        outputs.carry.to(carry.dtype),
    )
    return step, outputs


def marginals(probabilities: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """A joint action distribution (..., JOINT) as its marginals (stick (..., STICKS), power
    (..., POWERS), fire (..., FIRES)), the joint index laid out as lean.contract.split_joint
    reads it."""
    joint = probabilities.unflatten(-1, (contract.STICKS, contract.POWERS, contract.FIRES))
    return joint.sum((-2, -1)), joint.sum((-3, -1)), joint.sum((-3, -2))


def expectation(logits: Tensor, centres: Tensor, knees: Tensor) -> tuple[Tensor, Tensor]:
    """The mean and the standard deviation, in target units, of categorical logits (..., C,
    bins) over the supports `centres` (C, bins) (bin space) with `knees` (C,): the mean is
    lean.model.value.decode_value's."""
    real = symexp(centres.float(), knees[..., None])
    probabilities = torch.softmax(logits.float(), -1)
    mean = (probabilities * real).sum(-1)
    variance = (probabilities * (real - mean[..., None]) ** 2).sum(-1)
    return mean, variance.clamp_min(0.0).sqrt()


def next_state_pose(
    config, before: Tensor, change: Tensor, seconds: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The world pose (x, y, heading; each (...)) `seconds` after ships whose motion was
    `before` (..., len(MOTION_BEFORE); lean.model.policy.motion_before) when the next-state
    columns change by `change` (..., NEXT_STATE): lean.model.policy.motion_changes turned
    round. The position is the dead reckoning (the world velocity times the time) plus the
    along and across columns turned from the ship's frame at the start into the world; the
    heading the constant turn (the nose rate times the time) plus the heading column."""
    names = [column.name for column in config.motion_columns]
    x, y, cos, sin = before[..., 0], before[..., 1], before[..., 2], before[..., 3]
    velocity_x, velocity_y, nose_rate = before[..., -3], before[..., -2], before[..., -1]
    along, across = change[..., names.index("along")], change[..., names.index("across")]
    return (
        x + velocity_x * seconds + cos * along - sin * across,
        y + velocity_y * seconds + sin * along + cos * across,
        torch.atan2(sin, cos) + nose_rate * seconds + change[..., names.index("heading")],
    )


def _actions(probabilities: Tensor, shown: Tensor, exists: Tensor) -> Actions:
    stick, power, fire = (
        numpy((part * shown[:, None])[exists]) for part in marginals(probabilities)
    )
    return Actions(shown=numpy(shown[exists]), stick=stick, power=power, fire=fire)


def heads(
    policy, support: ValueSupport | None, view, state: State, outputs: Sequence, valued: bool
) -> Heads:
    """A network side's outputs of one tick as numpy, per ship (`Heads`): `outputs` the
    pass's Sequence (`full_step`) on `view` of `state` (one environment), `support` the
    critic's support (None: no value) and `valued` whether the value logits are a value
    (`critic_inputs`)."""
    config = policy.config
    exists = state.exists[0]
    own = view.own[0]
    observed = (view.key_mask & view.visible)[0]

    def rows(value: Tensor, shown: Tensor) -> np.ndarray:
        mask = shown.view(-1, *[1] * (value.dim() - 1))
        return numpy((value.float() * mask)[exists])

    policy_rows = _actions(torch.softmax(outputs.logits[0, 0].float(), -1), own, exists)
    # The longest horizon's columns are the head's last (ModelConfig.next_state_head_columns).
    size = config.next_state_size
    ticks = config.next_state_horizons[-1]
    seconds = ticks * float(state.constants["tick_length"])
    change, spread = expectation(
        outputs.next_state[0, 0, :, -size:],
        policy.next_state_centres[-size:],
        policy.next_state_knees[-size:],
    )
    x, y, heading = next_state_pose(config, motion_before(state)[0], change, seconds)
    names = [column.name for column in config.motion_columns]
    position = spread[:, [names.index("along"), names.index("across")]]
    next_state = NextState(
        ticks=np.array(ticks, np.int64),
        columns=np.array(names),
        change=rows(change, observed),
        spread=rows(spread, observed),
        x=rows(x, observed),
        y=rows(y, observed),
        heading=rows(heading, observed),
        sigma=rows(position.square().mean(-1).sqrt(), observed),
    )
    table = policy.support("damage")
    value = None
    if valued and support is not None:
        decoded = decode_value(outputs.value_logits[0, 0].float(), support.centres, support.knees)
        value = Critic(levels=np.array(config.value_level_names), values=rows(decoded, own))
    enemy_action = None
    if outputs.enemy_action is not None:
        likely = torch.softmax(outputs.enemy_action[0, 0].float(), -1)
        enemy_action = _actions(likely, observed & ~own, exists)
    return Heads(
        own=numpy(own[exists]),
        observed=numpy(observed[exists]),
        policy=policy_rows,
        next_state=next_state,
        hit=rows(torch.softmax(outputs.hit[0, 0].float(), -1), observed),
        incoming=rows(torch.softmax(outputs.incoming[0, 0].float(), -1), observed),
        damage=rows(decode_value(outputs.damage[0, 0], table.centres, table.knees), observed),
        seen=rows(torch.softmax(outputs.seen[0, 0].float(), -1)[:, 1], own),
        value=value,
        enemy_action=enemy_action,
    )


class Decision(NamedTuple):
    """A network side's tick: `step` as lean.model.agent.network_step gives it (the joint
    action, the logits, the value logits, the new carry) and `heads`, its outputs for the
    frame."""

    step: AgentStep
    heads: Heads


def network_decision(
    side, view, state: State, team: int, generator, temperature: float = OWN_TEMPERATURE
) -> Decision:
    """One tick of a network side (`lean.view.match.NetworkSide`: its policy, precision,
    carry, offset and value support) on `view`, `team`'s view of `state`: the full pass with
    the critic's record when the true state gives it, the joint action sampled from
    `generator` at `temperature`. The heads are the network's own, whatever the temperature
    (the Policy readout shows the distribution before it). The side's carry is not changed
    here."""
    policy = side.policy
    privileged, valued = critic_inputs(policy.config, state, team, view.field.shape[-2])
    step, outputs = full_step(
        policy,
        side.bf16,
        view,
        side.carry,
        side.offset,
        generator,
        privileged,
        not valued,
        temperature,
    )
    return Decision(step, heads(policy, side.support, view, state, outputs, valued))


def _hidden(shown: Tensor, pose, age: Tensor, exists: Tensor) -> Hidden:
    def rows(value: Tensor) -> np.ndarray:
        return numpy((value * shown)[0][exists])

    return Hidden(
        shown=numpy(shown[0][exists]),
        x=rows(pose.x),
        y=rows(pose.y),
        heading=rows(torch.atan2(pose.heading_sin, pose.heading_cos)),
        age=rows(age),
    )


def memory(state: State, scripted: tuple[bool, bool]) -> list[tuple[Hidden, Hidden | None] | None]:
    """Per team, what it keeps of the enemies it does not see in the one environment of
    `state`: (their last sighting, their dead reckoning when the team is `scripted`, else
    None); None per team without fog. A hidden enemy is one the team has seen, has not seen
    dead and does not see on this tick (lean.game.core.enemy_view's living rows with ticks
    since seen above 0). The dead reckoning is the scripted agent's own call
    (lean.scripted.opponent.explain: the enemy view carried forward by the time since
    seen)."""
    if state.seen is None:
        return [None, None]
    exists = state.exists[0]
    enemies = core.enemy_view(state)
    age = state.ticks_since_seen.to(state.x.dtype) * state.constants["tick_length"]
    hidden = state.exists & enemies.alive & (state.ticks_since_seen > 0)
    reckoned = dead_reckon(enemies, age) if any(scripted) else None
    sides = []
    for team in (0, 1):
        shown = hidden & (state.team != team)
        reckoning = _hidden(shown, reckoned, age, exists) if scripted[team] else None
        sides.append((_hidden(shown, enemies, age, exists), reckoning))
    return sides


def predictions(
    state: State, scripted: tuple[bool, bool], decided: list[Heads | None]
) -> Predictions | None:
    """The frame's `Predictions` of the one environment of `state`: each team's memory of
    this state (`memory`; `scripted`: the team is the scripted agent's) and `decided`, each
    network side's outputs on the tick that led here (None: none, a scripted side or a
    deal). None when neither team has anything."""
    sides = []
    for kept, made in zip(memory(state, scripted), decided, strict=True):
        if kept is None and made is None:
            sides.append(None)
            continue
        last_seen, reckoning = (None, None) if kept is None else kept
        sides.append(Side(last_seen=last_seen, dead_reckoning=reckoning, heads=made))
    if sides == [None, None]:
        return None
    return Predictions(*sides)
