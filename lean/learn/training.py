"""The update of both stages over a RolloutStore in micro-batches: PPO with a shrinking
teacher term (RL), or behaviour cloning of the teacher's full distribution (the BC stage)."""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from lean.contract import JOINT, STICKS
from lean.learn.config import LearnConfig, learning_rate
from lean.learn.diagnostics import (
    ENEMY_ACTION_NAMES,
    HIT_NAMES,
    POLICY_NAMES,
    SEEN_NAMES,
    TEACHER_NAMES,
    critic_metrics,
    critic_sums,
    damage_errors,
    diagnose,
    enemy_action_measures,
    factor_measures,
    group_norms,
    hit_measures,
    horizon_class_labels,
    horizon_class_measures,
    horizon_column_errors,
    horizon_means,
    incoming_labels,
    incoming_measures,
    masked_mean_vector,
    next_state_errors,
    parameter_groups,
    seen_measures,
)
from lean.learn.returns import (
    ValueSupport,
    advantage_shares,
    advantage_sums,
    fallen_team_values,
    generalised_advantages,
    join_segments,
    normalise_advantages,
    split_segments,
    usage_counts,
    usage_flags,
    usage_metrics,
    value_support,
)
from lean.learn.rewards import aggression_scales
from lean.learn.rollout import (
    TEACHER_WIDTH,
    Rollout,
    horizon_extra_targets,
    next_state_targets,
    observed_rows,
    own_slots,
    teacher_joint,
)
from lean.learn.schedule_free import ScheduleFreeAdamW
from lean.learn.store import RolloutStore
from lean.model.agent import precision
from lean.model.geometry import support_cross_entropy, support_targets
from lean.model.policy import (
    FATE_CLASSES,
    FATE_KINDS,
    Packing,
    enemy_action_targets,
    horizon_damage_columns,
    horizon_shield_columns,
    incoming_targets,
    next_state_cross_entropy,
    seen_targets,
)
from lean.model.privileged import PRIVILEGED_COLUMNS
from lean.model.state_critic import STATE_COLUMNS
from lean.model.value import decode_value, hl_gauss_targets

# What each pass reads from the store besides the carry and the observation's per-tick fields
# (the stored-target pass reads no observation).
OBSERVED = ("deal_row", "reset")
# "aggression": each row's dial (LearnConfig.aggression_dial), read when the rollout holds it.
TARGET_NAMES = OBSERVED + ("reward", "done", "fallen", "aggression")
STORED_TARGET_NAMES = ("own", "reward", "done", "value", "fallen", "aggression")
LOSS_NAMES = OBSERVED + (
    "action",
    "log_probability",
    "teacher",
    "next_state",
    "next_valid",
    "hit_label",
    "horizon_valid",
    "event_valid",
)
MEASURES = (
    "loss",
    "surrogate",
    "value",
    "entropy",
    "next_state",
    "hit",
    "incoming",
    "damage",
    "seen",
    "bc",
    "bc_kl",
    "approximate_kl",
    "clip_fraction",
)
# Views per micro-batch of the target pass from the stored values (no network runs there):
# fewer, larger chunks than the loss's micro-batches, so fewer host round trips (queue item
# 29: 1,536 chunks of 2 views took 1.7-1.9 s an update on the laptop). GAE is per view; the
# sums change only in their order of addition.
STORED_TARGET_VIEWS = 128
# The update's own tallies beside the measures.
UPDATE_TOTALS = MEASURES + ("gradient_norm", "skipped_steps", "clipped_steps", "hit_labelled")
# The update's tallies computed from values every process shares (the summed gradients and
# token counts): not summed over the processes.
SAME_ON_EVERY_PROCESS = ("gradient_norm", "skipped_steps", "clipped_steps", "hit_labelled")
# Power indices (lean.game.card: coast, dive, climb).
POWER_NAMES = ("coast", "dive", "climb")


# Vector measures whose entries have their own full names.
NAMED_VECTORS = {
    "policy/factors": POLICY_NAMES,
    "bc/factors": TEACHER_NAMES,
    "heads/hit": HIT_NAMES,
    "heads/seen": SEEN_NAMES,
    "heads/enemy_action": ENEMY_ACTION_NAMES,
}
# The optional heads' measures (ModelConfig.optional_heads; each head's nats, logged when
# on), in the heads' order. enemy_action is a term of its own (enemy_action_coefficient);
# the other four are columns of the longer horizons' next-state term (HORIZON_COLUMNS).
OPTIONAL_MEASURES = ("enemy_action", "fate", "horizon_incoming", "horizon_damage", "horizon_shield")
# The longer horizons' columns beyond the motion columns, in the loss's order: each one's
# name in the parts (`next_state_<name>_<h>`) and its head's measure. A horizon's next-state
# term is the mean nats over its motion columns and those of these that are on.
HORIZON_COLUMNS = {
    "shield": "horizon_shield",
    "fate": "fate",
    "incoming": "horizon_incoming",
    "damage": "horizon_damage",
}


def vector_labels(name: str, config: LearnConfig, policy) -> tuple[str, ...] | None:
    """The labels of a vector measure's entries (its metric names are `<name>/<label>`, or
    the full names of NAMED_VECTORS), None for a scalar one."""
    if name == "critic/value_loss":
        return tuple(config.level_names)
    if name == "heads/next_state":
        return tuple(column.name for column in policy.config.next_state_head_columns)
    if name == "heads/incoming":
        return incoming_labels(policy.config.incoming_classes)
    if name == "policy/usage/stick":
        return tuple(str(index) for index in range(STICKS))
    if name == "policy/usage/power":
        return POWER_NAMES
    horizons = policy.config.longer_horizons
    if name == "heads/fate":
        return tuple(
            f"{kind}_{horizon}/{label}"
            for horizon in horizons
            for kind in FATE_KINDS
            for label in horizon_class_labels(FATE_CLASSES)
        )
    if name == "heads/horizon_incoming":
        return tuple(
            f"{horizon}/{label}"
            for horizon in horizons
            for label in horizon_class_labels(policy.config.incoming_classes)
        )
    if name in ("heads/horizon_damage", "heads/horizon_shield"):
        return tuple(
            f"{horizon}/{label}" for horizon in horizons for label in ("nats", "prior_nats")
        )
    return None


def to_device(tensor: Tensor, device) -> Tensor:
    """A small host tensor on `device` without a host wait (through pinned memory on a GPU;
    a plain copy from pageable memory waits for the stream)."""
    device = torch.device(device)
    return (
        tensor.pin_memory().to(device, non_blocking=True)
        if device.type == "cuda"
        else tensor.to(device)
    )


OPTIMISERS = ("adam", "schedule_free_adamw")


def make_optimiser(config: LearnConfig, policy) -> torch.optim.Optimizer:
    """config.optimiser. "adam": Adam without weight decay, the configured epsilon, fused (one
    kernel per step on the GPU; the fused path also skips a step through `found_inf` without
    a host read, which `update` uses for non-finite gradients). "schedule_free_adamw":
    lean.learn.schedule_free.ScheduleFreeAdamW with the same epsilon, Adam's second-moment
    decay, config.schedule_free_momentum and config.weight_decay (it reads `found_inf` on the
    host). `update` sets the learning rate per step."""
    if config.optimiser == "adam":
        return torch.optim.Adam(
            policy.parameters(), lr=config.learning_rate, eps=config.adam_epsilon, fused=True
        )
    if config.optimiser == "schedule_free_adamw":
        return ScheduleFreeAdamW(
            policy.parameters(),
            learning_rate=config.learning_rate,
            momentum=config.schedule_free_momentum,
            epsilon=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"optimiser is {config.optimiser!r}, not one of {OPTIMISERS}")


def accumulate(summed: list | None, gradients) -> list:
    """`summed` + `gradients` per parameter (None: nothing yet), in place, as backward's
    accumulation into .grad (the same additions in the same order) in one multi-tensor add;
    a parameter without a gradient (None) keeps none until one arrives. The first gradients
    are copied: a CUDA graph's outputs are overwritten by its next replay."""
    if summed is None:
        return [None if gradient is None else gradient.clone() for gradient in gradients]
    both = [
        index
        for index, (total, gradient) in enumerate(zip(summed, gradients, strict=True))
        if total is not None and gradient is not None
    ]
    torch._foreach_add_([summed[index] for index in both], [gradients[index] for index in both])
    for index, gradient in enumerate(gradients):
        if summed[index] is None and gradient is not None:
            summed[index] = gradient
    return summed


@dataclass
class TeacherTerm:
    """RL's teacher term: weight teacher_coefficient * teacher_decay ** k at RL update k (a
    reverse warm-up), off for good once the win rate in the decided games against the
    yardstick reaches teacher_gate with at least teacher_gate_games decided games against it
    ended, or once the weight falls below teacher_cutoff. The win rate reads 0 until a decided
    game against the yardstick has ended."""

    updates: int = 0
    off: bool = False

    def weight(self, config: LearnConfig, win_rate: float, decided_games: float) -> float:
        """The term's weight for this update; advances the schedule by one update. `win_rate`
        (League.yardstick_win_rate) and `decided_games` (League.yardstick_decided_games): the
        decided games against the yardstick, draws left out."""
        weight = config.teacher_coefficient * config.teacher_decay**self.updates
        gate = win_rate >= config.teacher_gate
        if (gate and decided_games >= config.teacher_gate_games) or weight < config.teacher_cutoff:
            self.off = True
        self.updates += 1
        return 0.0 if self.off else weight


# The store records a critic option reads, each minibatch_loss's and minibatch_values' keyword
# of the same name.
CRITIC_INPUTS = ("privileged", "opponent_win_rate")


def critic_input_names(policy, store: RolloutStore) -> tuple[str, ...]:
    """The store records a pass that runs the critic also reads: "privileged" for a policy
    with a privileged critic or a state critic (ModelConfig.critic_record; the record is that
    critic's), "opponent_win_rate" for one with an opponent-win-rate critic. Raises ValueError
    when the store holds no such record (a rollout collected with the option off) or a
    privileged record of another critic's width."""
    names = []
    record = policy.config.critic_record
    if record is not None:
        if "privileged" not in store.data:
            raise ValueError(
                f"the policy has a {record} critic and the rollout holds no privileged record"
            )
        width = len(STATE_COLUMNS if record == "state" else PRIVILEGED_COLUMNS)
        if store.data["privileged"].shape[-1] != width:
            raise ValueError(
                f"the policy's {record} critic reads {width} columns, the rollout's privileged "
                f"record has {store.data['privileged'].shape[-1]}"
            )
        names.append("privileged")
    if policy.config.opponent_win_rate_critic:
        if "opponent_win_rate" not in store.data:
            raise ValueError(
                "the policy has the opponent_win_rate_critic option and the rollout holds no "
                "opponent_win_rate record"
            )
        names.append("opponent_win_rate")
    return tuple(names)


def critic_inputs(batch: dict) -> dict:
    """minibatch_loss's and minibatch_values' critic keywords (CRITIC_INPUTS) from a
    micro-batch of store.batches: the records the batch holds, and a packed run's "packing"
    (lean.model.Packing, RolloutStore.batches)."""
    return {name: batch[name] for name in CRITIC_INPUTS + ("packing",) if name in batch}


def loss_keywords(batch: dict) -> dict:
    """minibatch_loss's keywords from a micro-batch of store.batches: critic_inputs and, when
    the store holds it, "event_valid" (the horizons' event rows, ModelConfig.horizon_events)."""
    keywords = critic_inputs(batch)
    if "event_valid" in batch:
        keywords["event_valid"] = batch["event_valid"]
    return keywords


def masked_sum(values: Tensor, mask: Tensor) -> Tensor:
    """Sum of `values` over the tokens where `mask` (broadcast from the left) is set."""
    weight = mask.reshape(mask.shape + (1,) * (values.dim() - mask.dim())).to(values.dtype)
    return (values * weight).sum()


def hit_loss(
    hit_logits: Tensor, label: Tensor, rows: Tensor, denominator: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Cross-entropy (nats) of the hit head summed over the rows in `rows` that are labelled
    (label >= 0), divided by `denominator` (default: their count, so a mean), and that mask.
    hit_logits (..., HIT_CLASSES), label and rows (...) (the learner passes the observed rows,
    lean.learn.rollout.observed_rows). Other rows contribute nothing, to the loss or to the
    gradient; no labelled row gives 0."""
    labelled = rows & (label >= 0)
    log_probability = (
        torch.log_softmax(hit_logits.float(), -1)
        .gather(-1, label.clamp_min(0)[..., None])
        .squeeze(-1)
    )
    denominator = labelled.sum().clamp(min=1) if denominator is None else denominator
    return torch.where(labelled, -log_probability, 0.0).sum() / denominator, labelled


def teacher_cross_entropy(log_policy: Tensor, teacher: Tensor) -> tuple[Tensor, Tensor]:
    """Per row, the cross-entropy (nats) of the policy's joint distribution against the
    teacher's (its recorded joint distribution), and the teacher's own entropy (their
    difference is the KL from the teacher to the policy). log_policy and teacher (..., JOINT)."""
    target = teacher.float()
    cross_entropy = -(target * log_policy).sum(-1)
    entropy = -(target * torch.log(target.clamp(min=1e-30))).sum(-1)
    return cross_entropy, entropy


def minibatch_values(
    config: LearnConfig,
    policy,
    observation,
    carry: Tensor,
    reset: Tensor,
    position_offset: Tensor,
    support: ValueSupport | None = None,
    privileged: Tensor | None = None,
    opponent_win_rate: Tensor | None = None,
    packing: Packing | None = None,
) -> tuple[Tensor, Tensor]:
    """The critic's decoded values (T, B, N, LEVELS) of one batch of views, zero outside
    `own`, and the support's centres (LEVELS, BINS). `support` (returns.value_support) the
    critic's support on the device, else built here. `privileged` (T, B, N,
    PRIVILEGED_COLUMNS): the privileged critic's record (Policy.sequence), or None.
    `opponent_win_rate` (T, B): the opponent-win-rate critic's input, or None. `packing`: a
    packed run's (Policy.sequence)."""
    with precision(carry.device, config.bf16):
        value_logits = policy.sequence(
            observation,
            carry,
            reset,
            position_offset,
            privileged,
            opponent_win_rate=opponent_win_rate,
            packing=packing,
        ).value_logits
    value_logits = value_logits.float()
    if support is None:
        support = value_support(config, value_logits.shape[-1], value_logits.device)
    value = decode_value(value_logits, support.centres, support.knees)
    return value * observation.own[..., None], support.centres


def next_state_loss_weights(config: LearnConfig, horizons: tuple[int, ...]) -> list[float]:
    """Each next-state horizon's weight on its nats per column: next_state_coefficient for
    the one-tick horizon, next_state_horizon_coefficient split evenly over the longer ones."""
    longer = sum(1 for horizon in horizons if horizon != 1)
    return [
        config.next_state_coefficient
        if horizon == 1
        else config.next_state_horizon_coefficient / longer
        for horizon in horizons
    ]


def support_nats(
    logits: Tensor, values: Tensor, table, sigma: float, log_prior: Tensor
) -> tuple[Tensor, Tensor]:
    """The cross-entropy in nats (..., C) of logits (..., C, bins) against the HL-Gauss
    targets of `values` (..., C) on the SupportTable `table`
    (lean.model.geometry.support_cross_entropy), and the same of the constant predictor
    `log_prior` (C, bins) (the head's initial biases)."""
    target = support_targets(values, table, sigma)
    nats = -(target * torch.log_softmax(logits.float(), -1)).sum(-1)
    return nats, -(target * torch.log_softmax(log_prior, -1)).sum(-1)


def optional_head_terms(
    config: LearnConfig,
    policy,
    outputs,
    record: Tensor,
    event_valid: Tensor | None,
    observed: Tensor,
    own: Tensor,
    horizon_rows: Tensor,
    denominators: Tensor,
    errors: bool,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """The optional heads' nats for minibatch_loss (ModelConfig.optional_heads): each head's
    measure (OPTIONAL_MEASURES' names; enemy_action is the loss's term before its
    coefficient, the others the longer horizons' mean), the measures beyond those, and the
    longer horizons' extra columns (HORIZON_COLUMNS' names, each (longer horizons,) nats:
    what the horizons' next-state term averages with its motion columns); all empty with
    every option off. `outputs` Policy.sequence's, `record` the store's next-state record
    (T, B, N, record size), `event_valid` its event rows, `horizon_rows` next_state_targets'
    rows (T, B, N, HORIZONS), `denominators` minibatch_loss's. Each term is a sum over this
    micro-batch's rows divided by the whole minibatch's count:

    enemy_action: the cross-entropy (nats) of the 42-way head against the action the enemy
    chose on the tick, over the enemies the seat sees (observed and not own; their count is
    the observed tokens less the own ones).
    fate, horizon_incoming, horizon_damage: per longer horizon over its event rows (their
    count), then the horizons' mean: the fate's cross-entropy, each row on its kind's logits
    (own or enemy); the incoming class's; the damage's HL-Gauss cross-entropy on the rows
    with a hit in the window (nats per event row, as the one-tick damage per observed row).
    horizon_shield: per longer horizon the shield change's HL-Gauss cross-entropy over the
    horizon's next-state rows (horizon_valid: alive and visible at its end) and their count,
    then the horizons' mean.

    The measures (vectors, training.vector_labels): `heads/enemy_action`; `heads/fate` and
    `heads/horizon_incoming` (diagnostics.horizon_class_measures: nats against the base
    rate's, predicted against realised shares; the fate's per kind over that kind's rows);
    `heads/horizon_damage` and `heads/horizon_shield` (per horizon the nats and the nats of
    the head's prior, its initial bias, as a constant predictor). `errors`: the damage's and
    the shield's decoded errors in shield points (diagnostics.horizon_column_errors)."""
    model = policy.config
    terms: dict[str, Tensor] = {}
    extra: dict[str, Tensor] = {}
    columns: dict[str, Tensor] = {}
    if not model.optional_heads:
        return terms, extra, columns
    longer = len(model.longer_horizons)
    if model.enemy_action_head:
        label = enemy_action_targets(model, record)
        rows = observed & ~own
        count = (denominators[3] - denominators[0]).clamp(min=1.0)
        logits = outputs.enemy_action.float()
        nats = -torch.log_softmax(logits, -1).gather(-1, label[..., None])[..., 0]
        terms["enemy_action"] = masked_sum(nats, rows) / count
        with torch.no_grad():
            extra.update(enemy_action_measures(logits, label, rows, count))
    if not model.horizon_extra_columns:
        return terms, extra, columns
    if model.horizon_events and event_valid is None:
        raise ValueError(
            "the policy has a horizon event head (horizon_fate or horizon_incoming) and the "
            "rollout holds no event_valid record"
        )
    targets = horizon_extra_targets(model, record, event_valid)
    longer_counts = denominators[4 : 4 + longer].clamp(min=1.0)
    if model.horizon_events:
        rows, own_rows = targets["rows"], targets["own"]
        all_counts = denominators[4 + longer : 4 + 2 * longer]
        own_counts = denominators[4 + 2 * longer : 4 + 3 * longer]
        event_counts = all_counts.clamp(min=1.0)
    if model.horizon_fate:
        logits = outputs.fate.float()  # (T, B, N, L, kinds, classes): each row its kind's
        label = targets["fate"]
        kind_logits = torch.where(own_rows[..., None], logits[..., 0, :], logits[..., 1, :])
        nats = -torch.log_softmax(kind_logits, -1).gather(-1, label[..., None])[..., 0]
        columns["fate"] = horizon_means(nats, rows, event_counts)
        with torch.no_grad():
            kinds = (
                (own_rows, own_counts.clamp(min=1.0)),
                (rows & ~own_rows, (all_counts - own_counts).clamp(min=1.0)),
            )
            extra["heads/fate"] = torch.stack(
                [
                    horizon_class_measures(
                        logits[..., kind, :],
                        label,
                        kind_rows,
                        counts,
                        policy.fate_log_prior[:, kind],
                    )
                    for kind, (kind_rows, counts) in enumerate(kinds)
                ],
                1,
            ).flatten()
    if model.horizon_incoming:
        logits = outputs.horizon_incoming.float()
        label = targets["incoming"]
        nats = -torch.log_softmax(logits, -1).gather(-1, label[..., None])[..., 0]
        columns["incoming"] = horizon_means(nats, rows, event_counts)
        struck = rows & (label > 0)
        damage_logits = outputs.horizon_damage.float()
        damage_target = torch.where(struck, targets["damage"], 0.0)
        table = policy.support("horizon_damage")
        nats, prior_nats = support_nats(
            damage_logits,
            damage_target,
            table,
            model.next_state_sigma,
            policy.horizon_damage_log_prior,
        )
        damage_nats = horizon_means(nats, struck, event_counts)
        columns["damage"] = damage_nats
        with torch.no_grad():
            extra["heads/horizon_incoming"] = horizon_class_measures(
                logits, label, rows, event_counts, policy.horizon_incoming_log_prior
            ).flatten()
            extra["heads/horizon_damage"] = torch.stack(
                [damage_nats, horizon_means(prior_nats, struck, event_counts)], -1
            ).flatten()
        if errors:
            horizon_column_errors(
                extra,
                "heads/horizon_damage",
                tuple(column.name for column in horizon_damage_columns(model)),
                decode_value(damage_logits, table.centres, table.knees),
                damage_target,
                struck,
                "mean",
            )
    if model.horizon_shield:
        shield_rows = horizon_rows[..., horizon_rows.shape[-1] - longer :]
        logits = outputs.horizon_shield.float()
        centres, knees = policy.horizon_shield_centres, policy.horizon_shield_knees
        target = torch.where(shield_rows, targets["shield"].float(), 0.0)
        distribution = hl_gauss_targets(target, centres, knees, model.next_state_sigma)
        nats = -(distribution * torch.log_softmax(logits, -1)).sum(-1)
        prior_nats = -(distribution * torch.log_softmax(policy.horizon_shield_log_prior, -1)).sum(
            -1
        )
        shield_nats = horizon_means(nats, shield_rows, longer_counts)
        columns["shield"] = shield_nats
        with torch.no_grad():
            extra["heads/horizon_shield"] = torch.stack(
                [shield_nats, horizon_means(prior_nats, shield_rows, longer_counts)], -1
            ).flatten()
        if errors:
            horizon_column_errors(
                extra,
                "heads/horizon_shield",
                tuple(column.name for column in horizon_shield_columns(model)),
                decode_value(logits, centres, knees),
                target,
                shield_rows,
                "zero",
            )
    # In the loss's order, whatever order the heads were computed in.
    columns = {name: columns[name] for name in HORIZON_COLUMNS if name in columns}
    terms.update({HORIZON_COLUMNS[name]: nats.mean() for name, nats in columns.items()})
    terms = {name: terms[name] for name in OPTIONAL_MEASURES if name in terms}
    return terms, extra, columns


def minibatch_loss(
    config: LearnConfig,
    policy,
    observation,
    carry: Tensor,
    reset: Tensor,
    position_offset: Tensor,
    action: Tensor,
    old_log_probability: Tensor,
    advantage: Tensor,
    target: Tensor,
    teacher: Tensor,
    next_target: Tensor,
    next_valid: Tensor,
    hit_label: Tensor,
    horizon_valid: Tensor | None,
    weights: Tensor,
    denominators: Tensor,
    support: ValueSupport | None = None,
    parts: bool = False,
    errors: bool = False,
    privileged: Tensor | None = None,
    opponent_win_rate: Tensor | None = None,
    packing: Packing | None = None,
    event_valid: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]] | tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """One micro-batch's share of its minibatch's loss (see `update`) and of its measures,
    all 0-d tensors: every term is a sum over this micro-batch's valid tokens divided by
    the whole minibatch's count, `denominators` = (own tokens, next_valid tokens, labelled
    observed tokens, observed tokens, then each longer next-state horizon's horizon_valid
    tokens, then with the horizons' events each longer horizon's event rows and own-ship
    event rows; RolloutStore.counts), so the micro-batches' losses and gradients add up to the
    minibatch's. `event_valid` (T, B, N, 2 x longer horizons): the store's record of the
    horizons' event rows (None without it; the optional heads' terms, optional_head_terms).
    next_target, next_valid and horizon_valid (None without a longer horizon) are the store's
    records of whole segments (lean.learn.rollout.next_state_targets).
    teacher (T, B, M, TEACHER_WIDTH) the teacher's record on each view's own rows
    (Rollout.teacher; zeros when its weight is 0 and nothing was copied, `update`).
    weights = (surrogate, entropy bonus, teacher cross-entropy) coefficients. weights and
    denominators are tensors so that a compiled graph does not take each new value as a
    constant. `support` (returns.value_support) the critic's support on the device, else
    built here. `parts` (the gradient diagnostic, lean.learn.gradients; never compiled) also
    returns the loss's weighted terms, with their graphs, summing to the loss: surrogate,
    teacher (the teacher cross-entropy: bc in the BC stage), entropy (the bonus, negative),
    value_<level>, next_state_<column> (every horizon's motion columns, and at each longer
    horizon h the optional heads' columns that are on, next_state_<name>_<h> for
    HORIZON_COLUMNS' names), hit, incoming, damage and seen, then enemy_action when its
    head is on. `errors` (the
    diagnostics pass, lean.learn.diagnostics; never compiled) adds the heads' errors in game
    units to the measures. `privileged` (T, B, N, PRIVILEGED_COLUMNS): the privileged
    critic's record (Policy.sequence; the value term then reads it), or None;
    `opponent_win_rate` (T, B) the opponent-win-rate critic's input, likewise; `packing` a
    packed run's (Policy.sequence; lean.learn.packing).

    The measures beyond the loss terms (logging-22; extra reductions, none written back):
    the policy's per factor (diagnostics.factor_measures), the teacher's
    (diagnostics.teacher_measures: meaningful only when the teacher's record is read), the
    hit, incoming-hit and seen heads' predicted against realised shares, and two vectors:
    `critic/value_loss` (LEVELS,) and `heads/next_state` (HORIZONS x NEXT_STATE,), each in
    nats as their term."""
    own = observation.own
    observed = observed_rows(observation)
    own_count, next_count, labelled_count, observed_count = denominators[:4].clamp(min=1.0).unbind()
    surrogate_weight, entropy_weight, teacher_weight = weights.unbind()
    with precision(carry.device, config.bf16):
        outputs = policy.sequence(
            observation,
            carry,
            reset,
            position_offset,
            privileged,
            opponent_win_rate=opponent_win_rate,
            packing=packing,
        )
    # The losses in float32.
    logits, value_logits, next_state, hit_logits = (output.float() for output in outputs[:4])
    log_policy = torch.log_softmax(logits, -1)
    log_probability = log_policy.gather(-1, action[..., None]).squeeze(-1)
    log_ratio = log_probability - old_log_probability
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
    surrogate = masked_sum(-torch.minimum(ratio * advantage, clipped * advantage), own) / own_count
    entropy = masked_sum(-(log_policy.exp() * log_policy).sum(-1), own) / own_count
    # The teacher's rows are the own rows in own_slots' order (Rollout.teacher).
    slots = own_slots(own, teacher.shape[-2])
    log_own = log_policy.gather(-2, slots[..., None].expand(*slots.shape, log_policy.shape[-1]))
    teacher_own = own.gather(-1, slots)
    teacher_cross, teacher_entropy = teacher_cross_entropy(log_own, teacher_joint(teacher))
    bc = masked_sum(teacher_cross, teacher_own) / own_count
    with torch.no_grad():
        extra = factor_measures(
            log_policy, action, own, own_count, log_ratio, config.clip, teacher, slots, teacher_own
        )

    if support is None:
        support = value_support(config, value_logits.shape[-1], value_logits.device)
    target_distribution = hl_gauss_targets(
        target, support.centres, support.knees, config.value_sigma_ratio
    )
    cross_entropy = -(target_distribution * torch.log_softmax(value_logits, -1)).sum(-1)
    value_loss = masked_sum(cross_entropy, own) / (own_count * cross_entropy.shape[-1])
    extra["critic/value_loss"] = masked_mean_vector(cross_entropy.detach(), own, own_count)

    model = policy.config
    if (
        next_state.shape[:-2] != next_target.shape[:-1]
        or next_state.shape[-2] != len(model.next_state_head_columns)
        or next_target.shape[-1] != model.next_state_record_size
    ):
        raise ValueError(
            f"next-state head gives {tuple(next_state.shape)} (record of "
            f"{model.next_state_record_size} columns), the record is {tuple(next_target.shape)}"
        )
    incoming_label, damage_target = incoming_targets(model, next_target)
    seen_label = seen_targets(model, next_target)
    record = next_target
    next_target, horizon_rows = next_state_targets(model, next_target, next_valid, horizon_valid)
    next_target = next_target.float()
    next_cross_entropy = next_state_cross_entropy(
        model, next_state, next_target, policy.next_state_centres, policy.next_state_knees
    )
    # The optional heads' nats (none, and nothing computed, with every option off).
    optional, optional_extra, horizon_columns = optional_head_terms(
        config,
        policy,
        outputs,
        record,
        event_valid,
        observed,
        own,
        horizon_rows,
        denominators,
        errors,
    )
    extra.update(optional_extra)
    # Each horizon: nats per column over its own rows. The term is the one-tick horizon's at
    # the full next-state coefficient plus the longer horizons' mean at
    # next_state_horizon_coefficient (next_state_loss_weights), so one horizon (the default)
    # is the single-horizon term. A longer horizon's columns are its motion columns and the
    # optional heads' that are on (HORIZON_COLUMNS: each already a mean over its own rows),
    # so a head turned on shares the horizon's weight and the next-state weight is the same.
    size = model.next_state_size
    horizon_weights = next_state_loss_weights(config, model.next_state_horizons)
    longer_counts = list(denominators[4:].clamp(min=1.0).unbind())
    horizon_parts = []  # per horizon: its columns' cross-entropy, its rows, their count
    for index, horizon in enumerate(model.next_state_horizons):
        horizon_parts.append(
            (
                next_cross_entropy[..., index * size : (index + 1) * size],
                horizon_rows[..., index],
                next_count if horizon == 1 else longer_counts.pop(0),
            )
        )
    # Per horizon: the columns it averages over and its extra columns' nats, by name.
    horizon_sizes, horizon_extras = [], []
    position = 0
    for horizon in model.next_state_horizons:
        mine = {}
        if horizon != 1:
            mine = {name: nats[position] for name, nats in horizon_columns.items()}
            position += 1
        horizon_extras.append(mine)
        horizon_sizes.append(size + len(mine))
    horizon_nats = [
        (masked_sum(cross, rows) / count + sum(mine.values())) / columns
        if mine
        else masked_sum(cross, rows) / (count * size)
        for (cross, rows, count), mine, columns in zip(
            horizon_parts, horizon_extras, horizon_sizes, strict=True
        )
    ]
    next_state_loss = sum(
        weight * nats for weight, nats in zip(horizon_weights, horizon_nats, strict=True)
    )
    # The one-tick horizon's nats per column, else (no one-tick horizon) the horizons' mean.
    if model.next_state_horizons[0] == 1:
        next_state_measure = horizon_nats[0]
    else:
        next_state_measure = sum(horizon_nats) / len(horizon_nats)
    extra["heads/next_state"] = torch.cat(
        [masked_mean_vector(cross.detach(), rows, count) for cross, rows, count in horizon_parts]
    )

    hit, labelled = hit_loss(hit_logits, hit_label, observed, labelled_count)
    # The incoming-hit head and the damage head (the target's view): every observed row (alive
    # at the step's start: its step is defined), nats per observed row; the damage's
    # cross-entropy on the rows with a hit.
    incoming_logits, damage_logits = outputs.incoming.float(), outputs.damage.float()
    incoming = (
        masked_sum(
            -torch.log_softmax(incoming_logits, -1).gather(-1, incoming_label[..., None])[..., 0],
            observed,
        )
        / observed_count
    )
    struck = observed & (incoming_label > 0)
    damage_cross = support_cross_entropy(
        damage_logits[..., None, :],
        torch.where(struck, damage_target, 0.0)[..., None],
        policy.support("damage"),
        model.next_state_sigma,
    )[..., 0]
    damage = masked_sum(damage_cross, struck) / observed_count
    # The seen head (the viewer's own living rows only: an enemy's "seen by us" is observed),
    # nats per own row.
    seen_logits = outputs.seen.float()
    seen = (
        masked_sum(
            -torch.log_softmax(seen_logits, -1).gather(-1, seen_label[..., None])[..., 0], own
        )
        / own_count
    )
    with torch.no_grad():
        extra.update(hit_measures(hit_logits, hit_label, labelled, labelled_count))
        extra.update(
            incoming_measures(
                incoming_logits, incoming_label, observed, observed_count, policy.incoming_log_prior
            )
        )
        extra.update(seen_measures(seen_logits, seen_label, own, own_count, policy.seen_log_prior))
    if errors:
        for index, (_, rows, count) in enumerate(horizon_parts):
            extra.update(next_state_errors(policy, next_state, next_target, rows, count, index))
        extra.update(damage_errors(policy, damage_logits, damage_target, struck))

    loss = (
        surrogate_weight * surrogate
        + config.value_coefficient * value_loss
        - entropy_weight * entropy
        + next_state_loss
        + config.hit_coefficient * hit
        + config.incoming_coefficient * incoming
        + config.damage_coefficient * damage
        + config.seen_coefficient * seen
        + teacher_weight * bc
    )
    if "enemy_action" in optional:
        loss = loss + config.enemy_action_coefficient * optional["enemy_action"]
    with torch.no_grad():
        measures = {
            "loss": loss,
            "surrogate": surrogate,
            "value": value_loss,
            "entropy": entropy,
            "next_state": next_state_measure,
            "hit": hit,
            "incoming": incoming,
            "damage": damage,
            "seen": seen,
            "bc": bc,
            "bc_kl": masked_sum(teacher_cross - teacher_entropy, teacher_own) / own_count,
            "approximate_kl": masked_sum(ratio - 1.0 - log_ratio, own) / own_count,
            "clip_fraction": masked_sum(((ratio - 1.0).abs() > config.clip).float(), own)
            / own_count,
            **optional,
            **extra,
        }
    measures = {name: measure.detach() for name, measure in measures.items()}
    if not parts:
        return loss, measures
    terms = {
        "surrogate": surrogate_weight * surrogate,
        "teacher": teacher_weight * bc,
        "entropy": -entropy_weight * entropy,
    }
    value_scale = config.value_coefficient / (own_count * cross_entropy.shape[-1])
    for level, name in enumerate(config.level_names):
        terms[f"value_{name}"] = value_scale * masked_sum(cross_entropy[..., level], own)
    names = [column.name for column in model.next_state_head_columns]
    for index, (cross, rows, count) in enumerate(horizon_parts):
        next_scale = horizon_weights[index] / (count * horizon_sizes[index])
        for column in range(size):
            terms[f"next_state_{names[index * size + column]}"] = next_scale * masked_sum(
                cross[..., column], rows
            )
        horizon = model.next_state_horizons[index]
        for name, nats in horizon_extras[index].items():
            terms[f"next_state_{name}_{horizon}"] = (
                horizon_weights[index] / horizon_sizes[index] * nats
            )
    terms["hit"] = config.hit_coefficient * hit
    terms["incoming"] = config.incoming_coefficient * incoming
    terms["damage"] = config.damage_coefficient * damage
    terms["seen"] = config.seen_coefficient * seen
    if "enemy_action" in optional:
        terms["enemy_action"] = config.enemy_action_coefficient * optional["enemy_action"]
    return loss, measures, terms


@torch.no_grad()
def target_pass(
    config: LearnConfig,
    policy,
    store: RolloutStore,
    index: Tensor,
    values=minibatch_values,
    parallel=None,
) -> tuple[Tensor, Tensor]:
    """Advantages and value targets of every view, into store.targets(): the critic's
    values (`values`, minibatch_values or its compiled form, over the micro-batches of
    `index`, rows of store.chain_index; None takes the values stored at collection), zero
    outside `own`, run through GAE per level (one discount and lambda for every level),
    summed over levels (each level scaled by its row's aggression dial,
    rewards.aggression_scales, when the rollout holds an "aggression" record and the rewards
    are unscaled: mixed_advantages) and normalised over the whole rollout. GAE runs over each seat's
    segments chained in time (returns.join_segments: the value after a segment's last tick
    is the next segment's first value), bootstrapped only after the last segment from the
    value stored at collection; an episode end cuts as anywhere else.
    Returns, on the device, the targets' range measures, usage_flags (4, LEVELS), the
    advantages' tallies before scaling (returns.advantage_sums, for each level's share), and
    the critic's sums (lean.learn.diagnostics.critic_sums of the values used against the
    targets, own rows) with the summed advantage's (sum |A|, rows) before scaling, and the
    rollout's reward tally (reward_tally).
    `parallel` (lean.learn.parallel.DataParallel): the tallies and the advantages' scale are
    over every process's views."""
    levels = len(config.level_names)
    advantage, target = store.targets(levels)
    support = value_support(config, policy.config.value_bins, store.device)
    if values is not None:
        names = store.observation_names + TARGET_NAMES + critic_input_names(policy, store)
    else:
        names = STORED_TARGET_NAMES
    counts = paid = sums = critic = advantage_absolute = rewards = None
    for batch in store.batches(names, index):
        views = batch["views"]
        if values is not None:
            observation, offset = store.observation(batch)
            value, centres = values(
                config,
                policy,
                observation,
                batch["carry"],
                batch["reset"],
                offset,
                support,
                **critic_inputs(batch),
            )
        else:
            value, centres = batch["value"], store.centres
        packing = batch.get("packing")
        value = fallen_team_values(
            value,
            batch["own"],
            batch["fallen"],
            None if packing is None else packing.slot_game,
            own_levels=config.own_levels,
        )
        segments = store.segments
        last = views[views.numel() - views.numel() // segments :]  # each seat's last segment
        advantages, targets = generalised_advantages(
            join_segments(batch["reward"], segments),
            join_segments(value, segments),
            store.bootstrap.index_select(0, last),
            join_segments(batch["done"], segments),
            config.discount,
            config.gae_lambda,
        )
        advantages, targets = (
            split_segments(advantages, segments),
            split_segments(targets, segments),
        )
        aggression = batch.get("aggression")
        advantages = mixed_advantages(config, advantages, aggression)
        # Padding views all write the spare view, which owns nothing.
        advantage.index_copy_(1, views, advantages.sum(-1))
        target.index_copy_(1, views, targets)
        tally, part = (
            usage_counts(targets, batch["own"], centres, support.knees),
            advantage_sums(advantages, batch["own"]),
        )
        pays = (batch["reward"] != 0).flatten(0, -2).any(0)
        own = batch["own"]
        fit = critic_sums(value, targets, own, centres, support.knees)
        absolute = torch.stack(
            [
                (advantages.sum(-1).abs() * own).sum().double(),
                own.sum().double(),
            ]
        )
        paid_rewards = reward_tally(batch["reward"], own, aggression)
        if counts is None:
            counts, paid, sums, critic, advantage_absolute = tally, pays, part, fit, absolute
            rewards = paid_rewards
        else:
            counts, paid, sums = counts + tally, paid | pays, sums + part
            critic, advantage_absolute = critic + fit, advantage_absolute + absolute
            rewards = rewards + paid_rewards
    if parallel is not None:
        counts, paid, sums, critic, advantage_absolute, rewards = parallel.sum_many(
            [counts, paid, sums, critic, advantage_absolute, rewards]
        )
    advantage.copy_(
        normalise_advantages(
            advantage, store.resident["own"], None if parallel is None else parallel.sum_many
        )
    )
    return usage_flags(counts, paid, config), sums, (critic, advantage_absolute), rewards


def mixed_advantages(config: LearnConfig, advantages: Tensor, aggression: Tensor | None) -> Tensor:
    """The per-level advantages (..., LEVELS) as they are summed: each level scaled by its
    row's aggression dial (`aggression` (...), rewards.aggression_scales) when there is one and
    the rewards are unscaled; unchanged otherwise (no dial, or rewards the dial has already
    scaled: LearnConfig.rewards_scaled_by_aggression)."""
    if aggression is None or config.rewards_scaled_by_aggression:
        return advantages
    return advantages * aggression_scales(config, aggression)


def reward_tally(reward: Tensor, own: Tensor, aggression: Tensor | None) -> Tensor:
    """(LEVELS + 3,) float64, to be summed over batches: each critic level's reward summed over
    the own rows (reward (..., LEVELS), own (...) bool), the own rows' count, then among them
    the rows at the neutral dial (a = 1; every row without an "aggression" record) and the sum
    of their ln a (`aggression` (...) or None). Weights per level (`aggression` (..., K),
    aggression_mode "levels"): neutral when every weight is 1, and each row's mean |ln w| in
    place of ln a."""
    weight = own.to(reward.dtype)
    count = weight.sum()
    if aggression is None:
        neutral, log_sum = count, torch.zeros_like(count)
    else:
        at_one, log_aggression = aggression == 1.0, aggression.log()
        if aggression.dim() > own.dim():
            at_one, log_aggression = at_one.all(-1), log_aggression.abs().mean(-1)
        neutral = (at_one.to(reward.dtype) * weight).sum()
        log_sum = (log_aggression * weight).sum()
    level_sums = (reward * weight[..., None]).flatten(0, -2).sum(0)
    return torch.cat([level_sums, torch.stack([count, neutral, log_sum])]).double()


def loss_inputs(store: RolloutStore, batch: dict, blank_teacher) -> tuple:
    """minibatch_loss's arguments from `observation` to `horizon_valid` for one micro-batch of
    store.batches (the advantages and targets from the store's current ones): the teacher's
    record or `blank_teacher` when not None."""
    views = batch["views"]
    observation, offset = store.observation(batch)
    return (
        observation,
        batch["carry"],
        batch["reset"],
        offset,
        batch["action"],
        batch["log_probability"],
        store.advantage.index_select(1, views),
        store.target.index_select(1, views),
        batch["teacher"] if blank_teacher is None else blank_teacher,
        batch["next_state"],
        batch["next_valid"],
        batch["hit_label"],
        batch.get("horizon_valid"),
    )


def update(
    config: LearnConfig,
    policy,
    optimiser,
    data: RolloutStore | Rollout,
    *,
    teacher_weight: float = 0.0,
    cloning: bool = False,
    step_index: int = 0,
    total_steps: int | None = None,
    cooldown: tuple[int, int] | None = None,
    generator=None,
    compiled: bool = False,
    gradients: bool = False,
    diagnose_heads: bool = False,
    parallel=None,
) -> dict[str, float]:
    """One update on the views of `data` (a RolloutStore, or one collected Rollout). Returns
    means over all minibatches as floats.

    RL (`cloning` False):
        loss = surrogate - entropy_coefficient * entropy + teacher_weight * bc
               + value_coefficient * value + next_state_coefficient * next_state
               + next_state_horizon_coefficient * (the longer horizons' mean next state)
               + hit_coefficient * hit
    The BC stage (`cloning` True): no surrogate, the teacher's cross-entropy with weight
    bc_coefficient, the other terms as in RL, the entropy bonus included (author
    2026-11-24, on for the whole run; the critics learn the stage's own returns).
    `gradients` adds the gradient decomposition's measures (lean.learn.gradients, on the
    first minibatch before its step; eager, the training's results unchanged);
    `diagnose_heads` the diagnostics pass's (lean.learn.diagnostics.diagnose: the heads' errors
    in game units, representation health; the same way).
    Every update also returns the
    logging-22 measures (docs/rewrite/sections/logging-22.md): minibatch_loss's beyond the
    terms (vectors as `<name>/<label>`, vector_labels), the critic's from the target pass
    (diagnostics.critic_metrics, the values at collection: out of sample), the optimiser's
    (`optimiser/clip_share` of the steps taken, `optimiser/gradient_norm_max`,
    `optimiser/parameter_norm/<group>` after the update and `optimiser/update_ratio/<group>`
    = |w_after - w_before| / |w_before| per top-level module) and `policy/kl_first` (the
    approximate KL of the first minibatch, before any step: the behaviour-learner mismatch).

    Every term is a mean over its valid tokens in the minibatch: the learner's living ships (`own`)
    for surrogate, entropy, bc and value (value also averaged over the levels that train,
    LearnConfig.level_names, so it is nats per softmax group); bc is the cross-entropy of the
    policy's 42-way distribution against the scripted teacher's full distribution (Rollout.teacher,
    the joint of its factors; with its weight 0 in RL the record is neither copied nor read: a zero
    record of the same shape goes into the same graph); `next_valid` rows and their columns for the
    next-state head's HL-Gauss cross-entropy (nats per column,
    lean.model.policy.next_state_cross_entropy; a head whose columns differ from the recorded
    target's raises ValueError; with several ModelConfig.next_state_horizons each horizon is
    a mean over its own valid rows, the one-tick horizon reported and weighted at the full
    coefficient, the longer ones weighted by next_state_loss_weights); the hit head's
    cross-entropy (nats) over the `observed` rows that have a hit label (the store unlabels
    the rows whose bullet could not report a miss, store.unresolved_rows). With
    policy.config.privileged_critic the store's privileged record is read with every
    micro-batch and the value term includes the privileged encoder's; with
    policy.config.state_critic the record is the state critic's and the value term is the
    state critic's alone, so no value gradient reaches the trunk; likewise the per-view
    opponent_win_rate record with policy.config.opponent_win_rate_critic (critic_input_names;
    a store without the record raises ValueError).

    A minibatch is a random set of views (one seat's whole segment each), run as
    micro-batches of config.micro_batch_views views through Policy.sequence from the stored
    carry, the last padded with the store's empty spare view; gradients accumulate over a
    minibatch's micro-batches (each term divided by its whole-minibatch denominator), then
    one Adam step: the global gradient norm clipped to config.gradient_clip, and the step
    skipped (counted in `skipped_steps`) when that norm is not finite, through the fused
    optimiser's `found_inf` (no host read). With a ScheduleFreeAdamW (LearnConfig.optimiser)
    the policy's weights are the optimiser's average before and after the update and its
    gradient point during it (lean.train collects the rollout at the gradient point, so the
    ratio starts at 1) (the target pass and both diagnostics read that point; the
    update ratios compare the averages). The learning rate of the k-th step of the update
    is learning_rate(config, step_index + k, total_steps, cloning, cooldown) (`total_steps`:
    the stage's Adam steps, which the cosine and linear decays need; `cooldown`: the cool-down's
    window in Adam steps, lean.learn.config.learning_rate); `adam_steps` reports the steps
    attempted.

    Advantages and value targets (target_pass) come once per update from the values stored
    at collection; with config.targets_every_epoch they are recomputed from the current
    critic at the start of every epoch. Advantages are summed over levels and divided by
    their standard deviation over the update (mean kept); `advantage_share_<level>` is each
    level's share of the summed advantage's variance and `advantage_std` its scale before
    the division. The targets' range metrics (returns.usage_metrics) are averaged over the
    epochs; a warning flag reads above 0 when any epoch raised it. Each epoch's mean
    approximate KL is `approximate_kl_epoch_<k>`; `kl_warning` is 1 when one exceeds
    config.kl_warning (a monitor: nothing stops early). `entropy_fraction` is the entropy
    over ln 42. `generator` fixes the order of the data. `compiled` runs the loss (forward
    and backward) and the critic's target pass as lean.learn.compiled's graphs.

    Host reads and waits: the data order once and the wait for the store's copies (both at
    the start), the measures once at the end. Streaming adds a host wait per micro-batch
    only for a staging buffer's copy of two micro-batches before (RolloutStore.batches).

    `parallel` (lean.learn.parallel.DataParallel; None in a single process): this process's
    `data` is its share of the update's batch. Each epoch's minibatches are this process's
    views in its own random order split into config.minibatches parts, the k-th minibatch the
    union of every process's k-th part; the minibatch's token counts, the target pass's
    tallies and the advantages' scale are summed over the processes, the gradients summed
    before each step (so every process takes the same step) and the measures summed before
    they are read: the update is the one of the whole batch. The gradient decomposition and
    the diagnostics pass read this process's views only.
    """
    schedule_free = isinstance(optimiser, ScheduleFreeAdamW)
    if not (schedule_free or optimiser.defaults.get("fused")):
        raise ValueError(
            "update needs an optimiser that skips non-finite steps through found_inf (a "
            "fused one, or ScheduleFreeAdamW)"
        )
    store = data if isinstance(data, RolloutStore) else RolloutStore.of(data)
    if compiled:
        from lean.learn.compiled import graphs

        compiled_graphs = graphs(config.compile_shapes)
        loss_of, values = compiled_graphs.minibatch_loss, compiled_graphs.minibatch_values
        if config.loss_cuda_graphs and store.device.type == "cuda":
            loss_of = compiled_graphs.minibatch_loss_cuda_graphs
    else:
        loss_of, values = minibatch_loss, minibatch_values
    if cloning:
        weights = (0.0, config.entropy_coefficient, config.bc_coefficient)
    else:
        weights = (1.0, config.entropy_coefficient, teacher_weight)
    device = store.device
    weights = to_device(torch.tensor(weights), device)
    support = value_support(config, policy.config.value_bins, device)
    views = store.views
    size = min(config.micro_batch_views, views)

    # Every epoch's data order, drawn on the generator's device and read in one go, with the
    # host's wait for the store's copies.
    draw_device = generator.device if generator is not None else torch.device("cpu")
    orders = torch.stack(
        [
            torch.randperm(views, generator=generator, device=draw_device)
            for _ in range(config.epochs)
        ]
    )
    store.ready()
    orders = orders.cpu()
    # The critic's target pass runs the network on micro-batches only when it recomputes the
    # values (targets_every_epoch); from the stored values it takes larger chunks.
    target_index = store.chain_index(
        size if config.targets_every_epoch else max(size, STORED_TARGET_VIEWS)
    )
    counts = store.counts()
    loss_names = store.observation_names + LOSS_NAMES + critic_input_names(policy, store)
    # The teacher's record only where its term weighs (audit finding 6): otherwise a zero
    # record of its shape (the same graph), and nothing copied.
    blank_teacher = None
    if not cloning and teacher_weight == 0.0:
        loss_names = tuple(name for name in loss_names if name != "teacher")
        blank_teacher = torch.zeros(
            (store.ticks, size, min(config.team_size_maximum, store.resident["own"].shape[-1]))
            + (TEACHER_WIDTH,),
            device=device,
        )

    totals: dict[str, Tensor] = {name: torch.zeros((), device=device) for name in UPDATE_TOTALS}
    gradient_norm_max = torch.zeros((), device=device)
    kl_first = torch.zeros((), device=device)
    epoch_kl = torch.zeros(config.epochs, device=device)
    epoch_steps = []
    usage, shares, critic = [], [], None
    steps = 0
    rate = learning_rate(config, step_index, total_steps, cloning, cooldown)
    groups = parameter_groups(policy)
    before = {name: [p.detach().clone() for p in members] for name, members in groups.items()}
    diagnostics = {}
    if schedule_free:  # the weights to the point where the gradient is taken
        optimiser.train()
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    summed = None  # the current minibatch's gradients so far (accumulate)
    for epoch in range(config.epochs):
        if config.targets_every_epoch or epoch == 0:
            flags, sums, critic_part, reward_part = target_pass(
                config,
                policy,
                store,
                target_index,
                values if config.targets_every_epoch else None,
                parallel,
            )
            share, deviation = advantage_shares(sums)
            usage.append(flags)
            shares.append(torch.cat([share, deviation[None]]))
            if critic is None:  # the first epoch's: the values at collection, out of sample
                critic, advantage_absolute = critic_part
                reward_sums = reward_part
        else:
            usage.append(usage[-1])
            shares.append(shares[-1])
        index, owners = store.batch_index(orders[epoch], size, config.minibatches)
        if gradients and epoch == 0:
            from lean.learn.gradients import decompose

            diagnosis = decompose(
                config,
                policy,
                store,
                index,
                owners,
                counts,
                loss_names,
                blank_teacher,
                weights,
                support,
                cloning,
            )
        if diagnose_heads and epoch == 0:
            began = time.perf_counter()
            diagnostics = diagnose(
                config,
                policy,
                store,
                index,
                owners,
                counts,
                loss_names,
                blank_teacher,
                weights,
                support,
            )
            diagnostics["perf/diagnostics_seconds"] = time.perf_counter() - began
        index_device = to_device(index, device)
        epoch_steps.append(len(set(owners)))
        for row, batch in enumerate(store.batches(loss_names, index)):
            part = owners[row]
            first, last = (
                row == 0 or owners[row - 1] != part,
                row + 1 == len(owners) or owners[row + 1] != part,
            )
            if first:
                members = index_device[
                    row : row + owners.count(part)
                ].flatten()  # a minibatch's rows are consecutive
                denominators = counts.index_select(0, members).sum(0)
                if parallel is not None:
                    denominators = parallel.sum(denominators)
            # A new step for the CUDA graphs (LearnConfig.loss_cuda_graphs): the previous
            # micro-batch's outputs are consumed (its gradients added into `summed`).
            torch.compiler.cudagraph_mark_step_begin()
            loss, measures = loss_of(
                config,
                policy,
                *loss_inputs(store, batch, blank_teacher),
                weights,
                denominators,
                support,
                **loss_keywords(batch),
            )
            # The gradients summed over the minibatch's micro-batches as backward would, in
            # one multi-tensor add per micro-batch in place of one kernel per parameter.
            summed = accumulate(summed, torch.autograd.grad(loss, parameters, allow_unused=True))
            # The measures' sums likewise (the first micro-batch's start them).
            fresh = [name for name in measures if name not in totals]
            for name in fresh:
                totals[name] = measures[name].clone()
            kept = [name for name in measures if name not in fresh]
            torch._foreach_add_([totals[name] for name in kept], [measures[name] for name in kept])
            epoch_kl[epoch] += measures["approximate_kl"]
            if epoch == 0 and part == owners[0]:  # the first minibatch, before any step
                kl_first += measures["approximate_kl"]
            if last:
                rate = learning_rate(config, step_index + steps, total_steps, cloning, cooldown)
                for group in optimiser.param_groups:
                    group["lr"] = rate
                if parallel is not None:
                    summed = parallel.sum_gradients(summed, parameters)
                for parameter, gradient in zip(parameters, summed, strict=True):
                    parameter.grad = gradient
                summed = None
                norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), config.gradient_clip
                ).detach()
                finite = torch.isfinite(norm)
                optimiser.found_inf = (~finite).float()
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                totals["gradient_norm"] += torch.where(finite, norm, 0.0)
                totals["skipped_steps"] += (~finite).float()
                totals["clipped_steps"] += (finite & (norm > config.gradient_clip)).float()
                gradient_norm_max = torch.maximum(gradient_norm_max, torch.where(finite, norm, 0.0))
                totals["hit_labelled"] += denominators[2] / denominators[3].clamp(min=1.0)
                steps += 1
    optimiser.found_inf = None
    if schedule_free:  # the weights back to the average
        optimiser.eval()

    # The update's size per module group (one copy of the weights, a few kernels).
    moved = {
        name: [p.detach() - old for p, old in zip(groups[name], olds, strict=True)]
        for name, olds in before.items()
    }
    parameter_norms = group_norms({name: list(members) for name, members in groups.items()})
    before_norms, moved_norms = group_norms(before), group_norms(moved)
    del before, moved

    if parallel is not None:
        # The measures and the KL sums are this process's shares of the whole batch's; the
        # step's tallies (norms, skips, clips, labelled share) are the same on every process.
        shared = [name for name in totals if name not in SAME_ON_EVERY_PROCESS]
        reduced = parallel.sum_many([totals[name] for name in shared] + [epoch_kl, kl_first])
        totals.update(zip(shared, reduced[: len(shared)], strict=True))
        epoch_kl, kl_first = reduced[len(shared) :]
    names = list(totals)
    levels = len(config.level_names)
    pieces = [totals[name].reshape(-1) for name in names]
    extras = [
        torch.stack(usage).mean(0).flatten(),
        torch.stack(shares).mean(0),
        epoch_kl / torch.tensor(epoch_steps, device=device).clamp(min=1),
        torch.stack([gradient_norm_max, kl_first]),
        parameter_norms,
        moved_norms / before_norms.clamp(min=1e-30),
        advantage_absolute,
        critic.reshape(-1),
        reward_sums,
    ]
    # One host read for everything, in float64 (the critic's moments are float64 sums).
    read = torch.cat([piece.double() for piece in pieces + extras]).tolist()
    metrics = {}
    position = 0
    raw = {}  # the update's own tallies, not means
    for name, piece in zip(names, pieces, strict=True):
        values = read[position : position + piece.numel()]
        position += piece.numel()
        if name in ("gradient_norm", "skipped_steps", "clipped_steps"):
            raw[name] = values[0]
            continue
        labels = vector_labels(name, config, policy)
        if name in NAMED_VECTORS:
            for full, value in zip(NAMED_VECTORS[name], values, strict=True):
                metrics[full] = value / max(1, steps)
        elif labels is None:
            metrics[name] = values[0] / max(1, steps)
        else:
            for label, value in zip(labels, values, strict=True):
                metrics[f"{name}/{label}"] = value / max(1, steps)
    taken = max(1, steps - raw["skipped_steps"])
    metrics["skipped_steps"] = raw["skipped_steps"]
    metrics["gradient_norm"] = raw["gradient_norm"] / taken
    metrics["optimiser/clip_share"] = raw["clipped_steps"] / taken
    rows = [read[position + row * levels : position + (row + 1) * levels] for row in range(4)]
    metrics.update(usage_metrics(rows, config.level_names))
    position += 4 * levels
    for level, name in enumerate(config.level_names):
        metrics[f"advantage_share_{name}"] = read[position + level]
    metrics["advantage_std"] = read[position + levels]
    position += levels + 1
    kl = read[position : position + config.epochs]
    position += config.epochs
    for epoch, value in enumerate(kl):
        metrics[f"approximate_kl_epoch_{epoch}"] = value
    metrics["kl_warning"] = float(max(kl) > config.kl_warning)
    metrics["optimiser/gradient_norm_max"], metrics["policy/kl_first"] = read[
        position : position + 2
    ]
    position += 2
    for name in groups:
        metrics[f"optimiser/parameter_norm/{name}"] = read[position]
        metrics[f"optimiser/update_ratio/{name}"] = read[position + len(groups)]
        position += 1
    position += len(groups)
    metrics["critic/advantage_mean_absolute"] = read[position] / max(1.0, read[position + 1])
    position += 2
    width = critic.shape[-1]
    critic_rows = [
        read[position + row * width : position + (row + 1) * width] for row in range(levels)
    ]
    metrics.update(critic_metrics(critic_rows, config.level_names))
    position += levels * width
    rows_owned = max(1.0, read[position + levels])
    for level, name in enumerate(config.level_names):
        metrics[f"reward/{name}"] = read[position + level] / rows_owned
    metrics["aggression/neutral_share"] = read[position + levels + 1] / rows_owned
    metrics["aggression/mean_log"] = read[position + levels + 2] / rows_owned
    metrics["entropy_fraction"] = metrics["entropy"] / math.log(JOINT)
    metrics["teacher_weight"] = config.bc_coefficient if cloning else teacher_weight
    metrics["learning_rate"] = rate
    metrics["adam_steps"] = steps
    if blank_teacher is not None:  # no record read: the teacher's measures are of zeros
        metrics = {name: value for name, value in metrics.items() if not name.startswith("bc/")}
    if gradients:
        metrics.update(diagnosis)
    metrics.update(diagnostics)
    return metrics
