"""Training diagnostics beyond the loss terms (queue item 22, docs/rewrite/sections/logging-22.md):
the policy's factor measures, the critic's fit and calibration from the target pass, the heads'
errors in game units, representation health, the optimiser's update sizes. Diagnostics read
and never write: the training's results are the same with every one of them on.

Three places, by cost:
- inside the compiled loss (every update, extra reductions only; `factor_measures`,
  `hit_measures`): returned with minibatch_loss's measures;
- in the target pass (eager, every update, the values stored at collection, so before any
  step: out of sample; `critic_sums` then `critic_metrics` on the host);
- the diagnostics pass (`diagnose`, every LearnConfig.diagnostics_every updates, eager, no
  backward through the policy, the first `diagnostics_views` views of the update's first
  minibatch before its step): the heads' decoded expectations against their targets in game
  units and the trunk blocks' effective rank, dormant share and activation RMS (v2's
  representation series).

Units of the head errors (the name's suffix): metres `_m`, metres per second `_mps`,
milliradians `_mrad`, milliradians per second `_mradps`, store units `_store`, shield points
`_points`.
"""

import math

import torch
from torch import Tensor

from lean.contract import FIRES, POWERS, STICKS
from lean.game import train_angle
from lean.model.value import decode_value, symexp, symlog

FLIGHT = STICKS * POWERS
# The critic's calibration: bins of the predicted value, equal in the support's bin space.
CALIBRATION_BINS = 8
# Per level: count, sum G, sum G^2, sum V, sum V^2, sum G V, then per bin count, sum V, sum G.
MOMENTS = 6
# lean.eval.style.TAIL_CHASE_ANGLE (lean.eval imports lean.learn; test_diagnostics checks
# they agree): a hit from beyond it on the target's train angle is a tail-chase hit.
TAIL_CHASE_ANGLE = math.radians(120.0)
# The representation sample (v2: REPRESENTATION_TOKENS, DORMANT_THRESHOLD).
REPRESENTATION_TOKENS = 4096
DORMANT_THRESHOLD = 0.1
# Game units of the heads' columns: (suffix, scale from the head's units).
NEXT_STATE_UNITS = {
    "along": ("m", 1.0),
    "across": ("m", 1.0),
    "heading": ("mrad", 1000.0),
    "speed": ("mps", 1.0),
    "energy": ("store", 1.0),
}
# A diagnostics-pass measure named RATIO + name holds (numerator, denominator); `diagnose` sums
# both over the micro-batches and reports numerator / denominator under the name (a mean over
# all the diagnosed rows, whatever the micro-batching).
RATIO = "ratio:"


def masked_mean_vector(values: Tensor, mask: Tensor, denominator: Tensor) -> Tensor:
    """Sum over the rows of mask (...) of values (..., K), divided by `denominator`: (K,)."""
    weight = mask[..., None].to(values.dtype)
    return (values * weight).flatten(0, -2).sum(0) / denominator


def factor_marginals(log_policy: Tensor) -> tuple[Tensor, Tensor]:
    """The joint's log marginals: flight (..., STICKS * POWERS) and fire (..., FIRES), from
    log_policy (..., JOINT) (lean.contract's layout: stick, power, fire, fire fastest)."""
    joint = log_policy.unflatten(-1, (FLIGHT, FIRES))
    return torch.logsumexp(joint, -1), torch.logsumexp(joint, -2)


def entropy_of(log_probability: Tensor) -> Tensor:
    return -(log_probability.exp() * log_probability).sum(-1)


# The names of the stacked measures (one reduction each in the compiled loss; `update` names
# their entries).
POLICY_NAMES = (
    "policy/entropy/flight",
    "policy/entropy/fire",
    "policy/fire_probability",
    "policy/fire_rate",
    "policy/log_ratio_mean_absolute",
    "policy/far_ratio_share",
)
TEACHER_NAMES = (
    "bc/kl/flight",
    "bc/kl/fire",
    "bc/agreement/fire",
    "bc/agreement/flight",
    "bc/fire_probability/teacher",
    "bc/fire_probability/student",
)
HIT_NAMES = (
    "heads/hit/predicted_enemy",
    "heads/hit/predicted_team",
    "heads/hit/realised_enemy",
    "heads/hit/realised_team",
)


def take_rows(values: Tensor, slots: Tensor) -> Tensor:
    """Rows `slots` (..., M) of values (..., N, K)."""
    return values.gather(-2, slots[..., None].expand(*slots.shape, values.shape[-1]))


def factor_measures(
    log_policy: Tensor,
    action: Tensor,
    own: Tensor,
    own_count: Tensor,
    log_ratio: Tensor,
    clip: float,
    teacher: Tensor,
    slots: Tensor,
    teacher_rows: Tensor,
) -> dict[str, Tensor]:
    """The policy's measures over the `own` rows, sums divided by the minibatch's own count
    (as the loss terms), and the teacher's on its rows. `policy/factors` (POLICY_NAMES): flight and
    fire entropy (the joint's marginals), the policy's fire probability, the sampled actions'
    fire rate, the mean |log ratio| and the far-ratio share (|ratio - 1| above twice the
    clip); `policy/usage/stick` and `policy/usage/power` (mean marginal probabilities);
    `bc/factors` (TEACHER_NAMES) on the compact record's rows (`slots` own_slots' (..., M),
    `teacher`
    (..., M, FLIGHT + 1), `teacher_rows` its own rows): the KL from the teacher's flight and
    fire marginals to the policy's, the fire agreement (both above one half or both not),
    the flight top-1 match, the teacher's and student's fire probability."""
    log_flight, log_fire = factor_marginals(log_policy)
    flight = log_flight.exp()
    fire = log_fire[..., 1].exp()
    usage = flight.unflatten(-1, (STICKS, POWERS))
    per_row = torch.stack(
        [
            entropy_of(log_flight),
            entropy_of(log_fire),
            fire,
            (action % FIRES == 1).float(),
            log_ratio.abs(),
            ((log_ratio.exp() - 1.0).abs() > 2.0 * clip).float(),
        ],
        -1,
    )
    own_flight, own_fire = take_rows(log_flight, slots), take_rows(log_fire, slots)
    teacher = teacher.float()
    teacher_flight, teacher_fire = teacher[..., :FLIGHT], teacher[..., FLIGHT]
    teacher_fires = torch.stack([1.0 - teacher_fire, teacher_fire], -1)
    student_fire = own_fire[..., 1].exp()

    def kl(target: Tensor, log_student: Tensor) -> Tensor:
        return (target * (torch.log(target.clamp(min=1e-30)) - log_student)).sum(-1)

    teacher_row = torch.stack(
        [
            kl(teacher_flight, own_flight),
            kl(teacher_fires, own_fire),
            ((student_fire > 0.5) == (teacher_fire > 0.5)).float(),
            (own_flight.argmax(-1) == teacher_flight.argmax(-1)).float(),
            teacher_fire,
            student_fire,
        ],
        -1,
    )
    return {
        "policy/factors": masked_mean_vector(per_row, own, own_count),
        "policy/usage/stick": masked_mean_vector(usage.sum(-1), own, own_count),
        "policy/usage/power": masked_mean_vector(usage.sum(-2), own, own_count),
        "bc/factors": masked_mean_vector(teacher_row, teacher_rows, own_count),
    }


def hit_measures(hit_logits: Tensor, label: Tensor, labelled: Tensor, count: Tensor) -> dict:
    """`heads/hit` (HIT_NAMES): the hit head's predicted against realised class shares over
    the `labelled` rows (sums over the minibatch's labelled count): enemy hits (class 1) and
    team-mate hits (2)."""
    probability = torch.softmax(hit_logits.float(), -1)
    classes = torch.stack([label == 1, label == 2], -1).float()
    per_row = torch.cat([probability[..., 1:3], classes], -1)
    return {"heads/hit": masked_mean_vector(per_row, labelled, count)}


def incoming_labels(classes: tuple[str, ...]) -> tuple[str, ...]:
    """The entries of `heads/incoming` (incoming_measures): predicted_<class> and
    realised_<class> for every class but the first (none), then base_rate_nats."""
    rest = classes[1:]
    return (
        tuple(f"predicted_{name}" for name in rest)
        + tuple(f"realised_{name}" for name in rest)
        + ("base_rate_nats",)
    )


def incoming_measures(
    logits: Tensor, label: Tensor, rows: Tensor, count: Tensor, log_prior: Tensor
) -> dict:
    """`heads/incoming` (incoming_labels): the incoming-hit head's predicted against realised
    class shares over `rows` (sums over the minibatch's `count`), and the log-loss in nats of
    the base-rate predictor (the measured class shares, `log_prior`: the head's initial
    biases), the head's own loss (`incoming`) to compare it with."""
    probability = torch.softmax(logits.float(), -1)
    index = label.clamp_min(0)
    realised = torch.nn.functional.one_hot(index, logits.shape[-1]).float()
    per_row = torch.cat([probability[..., 1:], realised[..., 1:], -log_prior[index][..., None]], -1)
    return {"heads/incoming": masked_mean_vector(per_row, rows, count)}


SEEN_NAMES = (
    "heads/seen/predicted",
    "heads/seen/realised",
    "heads/seen/base_rate_nats",
)


def seen_measures(
    logits: Tensor, label: Tensor, rows: Tensor, count: Tensor, log_prior: Tensor
) -> dict:
    """`heads/seen` (SEEN_NAMES): the seen head's predicted against realised share of rows in
    an enemy's sight over `rows` (sums over the minibatch's `count`: the own rows), and the
    log-loss in nats of the base-rate predictor (the measured rate, `log_prior`: the head's
    initial biases), the head's own loss (`seen`) to compare it with."""
    probability = torch.softmax(logits.float(), -1)[..., 1]
    per_row = torch.stack([probability, label.float(), -log_prior[label]], -1)
    return {"heads/seen": masked_mean_vector(per_row, rows, count)}


# ---- the optional heads (ModelConfig.optional_heads; lean/learn/NOTES.md "Horizon event heads")

ENEMY_ACTION_NAMES = (
    "heads/enemy_action/accuracy",
    "heads/enemy_action/uniform_nats",
)


def enemy_action_measures(logits: Tensor, label: Tensor, rows: Tensor, count: Tensor) -> dict:
    """`heads/enemy_action` (ENEMY_ACTION_NAMES): over `rows` (the enemies the seat sees; sums
    over the minibatch's `count`), the share of rows whose most probable action is the one
    the enemy chose, and the log-loss in nats of the uniform predictor over the actions (ln
    42: the head's initial bias), the head's own loss (`enemy_action`) to compare it with."""
    uniform = math.log(logits.shape[-1])
    per_row = torch.stack(
        [(logits.argmax(-1) == label).float(), torch.full_like(logits[..., 0], uniform)], -1
    )
    return {"heads/enemy_action": masked_mean_vector(per_row, rows, count)}


def horizon_means(values: Tensor, rows: Tensor, counts: Tensor) -> Tensor:
    """(L,): per longer horizon the sum of values (..., L) over its rows (..., L) bool,
    divided by its count, `counts` (L,)."""
    return (values * rows.to(values.dtype)).flatten(0, -2).sum(0) / counts


def horizon_class_labels(classes: tuple[str, ...]) -> tuple[str, ...]:
    """The entries of one horizon's row of horizon_class_measures: nats, base_rate_nats, then
    predicted_<class> and realised_<class> for every class but the first."""
    rest = classes[1:]
    return (
        ("nats", "base_rate_nats")
        + tuple(f"predicted_{name}" for name in rest)
        + tuple(f"realised_{name}" for name in rest)
    )


def horizon_class_measures(
    logits: Tensor, label: Tensor, rows: Tensor, counts: Tensor, log_prior: Tensor
) -> Tensor:
    """(L, 2 C) per longer horizon (horizon_class_labels): a categorical head's log-loss in
    nats over its rows, the base-rate predictor's (the measured class shares, `log_prior`
    (L, C): the head's initial biases), and its predicted against realised shares of every
    class but the first. logits (..., L, C), label and rows (..., L), sums over each
    horizon's count, `counts` (L,)."""
    log_probability = torch.log_softmax(logits.float(), -1)
    index = label[..., None]
    nats = -log_probability.gather(-1, index)
    base = -log_prior.expand_as(log_probability).gather(-1, index)
    realised = torch.nn.functional.one_hot(label, logits.shape[-1]).to(nats.dtype)
    per_row = torch.cat([nats, base, log_probability.exp()[..., 1:], realised[..., 1:]], -1)
    weight = rows[..., None].to(per_row.dtype)
    return (per_row * weight).flatten(0, -3).sum(0) / counts[:, None]


def horizon_column_errors(
    out: dict,
    prefix: str,
    names: tuple[str, ...],
    decoded: Tensor,
    target: Tensor,
    rows: Tensor,
    baseline: str,
) -> None:
    """Into `out`, per longer horizon (the column `names`, e.g. `damage_4`): the RATIO
    measures `<prefix>/error/<name>_points` (the mean |decoded - target| over its rows,
    shield points) and `<prefix>/baseline/<name>_points`: `baseline` "mean" the rows' mean
    target as the constant predictor (the damage's), "zero" a zero change (the shield's).
    decoded, target and rows (..., L)."""
    for index, name in enumerate(names):
        weight = rows[..., index].float()
        total = weight.sum()
        value = torch.where(rows[..., index], target[..., index], 0.0)
        error = torch.where(rows[..., index], (decoded[..., index] - value).abs(), 0.0)
        centre = (value * weight).sum() / total.clamp(min=1e-12) if baseline == "mean" else 0.0
        out[f"{RATIO}{prefix}/error/{name}_points"] = ratio((error * weight).sum(), total)
        out[f"{RATIO}{prefix}/baseline/{name}_points"] = ratio(
            ((value - centre).abs() * weight).sum(), total
        )


# ---- the critic, from the target pass


def critic_sums(
    value: Tensor, target: Tensor, own: Tensor, centres: Tensor, knees: Tensor
) -> Tensor:
    """(LEVELS, MOMENTS + 3 CALIBRATION_BINS) float64 sums over the `own` rows (...) of the
    critic's values and their targets (..., LEVELS): the moments (count, sum G, sum G^2, sum V,
    sum V^2, sum G V) and per calibration bin (V's bin, equal widths in each level's bin space
    between its outermost centres, `centres` (LEVELS, BINS) and `knees` (LEVELS,)) the count,
    sum V and sum G."""
    levels = value.shape[-1]
    weight = own.reshape(-1).double()
    v = value.reshape(-1, levels).double()
    g = target.reshape(-1, levels).double()
    w = weight[:, None]
    moments = torch.stack(
        [
            w.expand_as(v).sum(0),
            (w * g).sum(0),
            (w * g * g).sum(0),
            (w * v).sum(0),
            (w * v * v).sum(0),
            (w * g * v).sum(0),
        ],
        -1,
    )
    low, high = centres[:, 0].double(), centres[:, -1].double()
    position = symlog(v.float(), knees.float()).double()
    bin_index = ((position - low) / (high - low) * CALIBRATION_BINS).floor()
    bin_index = bin_index.clamp(0, CALIBRATION_BINS - 1).long()  # (R, LEVELS)
    flat = bin_index + CALIBRATION_BINS * torch.arange(levels, device=v.device)
    calibration = []
    for values in (w.expand_as(v), w * v, w * g):
        calibration.append(
            torch.zeros(levels * CALIBRATION_BINS, dtype=torch.float64, device=v.device)
            .index_add_(0, flat.reshape(-1), values.reshape(-1))
            .view(levels, CALIBRATION_BINS)
        )
    return torch.cat([moments] + calibration, -1)


def explained_variance(count, sum_g, sum_g2, sum_v, sum_v2, sum_gv) -> float:
    """1 - Var(G - V) / Var(G) from the moments; NaN with no rows or constant returns."""
    if count <= 0:
        return math.nan
    mean_g = sum_g / count
    variance_g = sum_g2 / count - mean_g * mean_g
    mean_e = (sum_g - sum_v) / count
    variance_e = (sum_g2 - 2.0 * sum_gv + sum_v2) / count - mean_e * mean_e
    if variance_g <= 1e-12:
        return math.nan
    return 1.0 - variance_e / variance_g


def critic_metrics(sums: list[list[float]], level_names) -> dict[str, float]:
    """The host metrics of `critic_sums` (as nested lists, one row per level): explained
    variance, value bias, return mean and std, calibration error (the count-weighted mean
    |mean V - mean G| over the bins) and per bin the predicted and realised means and the
    rows' share (bins without rows left out)."""
    out = {}
    for name, row in zip(level_names, sums, strict=True):
        count, sum_g, sum_g2, sum_v, sum_v2, sum_gv = row[:MOMENTS]
        out[f"critic/explained_variance/{name}"] = explained_variance(
            count, sum_g, sum_g2, sum_v, sum_v2, sum_gv
        )
        if count > 0:
            mean_g = sum_g / count
            out[f"critic/value_bias/{name}"] = (sum_v - sum_g) / count
            out[f"critic/return_mean/{name}"] = mean_g
            out[f"critic/return_std/{name}"] = math.sqrt(max(0.0, sum_g2 / count - mean_g**2))
        bins = CALIBRATION_BINS
        counts = row[MOMENTS : MOMENTS + bins]
        predicted = row[MOMENTS + bins : MOMENTS + 2 * bins]
        realised = row[MOMENTS + 2 * bins :]
        gap = 0.0
        for index, (n, v, g) in enumerate(zip(counts, predicted, realised, strict=True)):
            if n <= 0:
                continue
            gap += abs(v - g)
            out[f"critic/calibration/{name}/predicted_{index}"] = v / n
            out[f"critic/calibration/{name}/realised_{index}"] = g / n
            out[f"critic/calibration/{name}/share_{index}"] = n / count
        if count > 0:
            out[f"critic/calibration_error/{name}"] = gap / count
    return out


# ---- the heads in game units (the diagnostics pass)


def circular_expectation(logits: Tensor, centres: Tensor, knee: float) -> Tensor:
    """The circular mean angle (radians) of a categorical over a circle of bins."""
    probability = torch.softmax(logits.float(), -1)
    angle = symexp(centres.float(), knee)
    return torch.atan2((probability * angle.sin()).sum(-1), (probability * angle.cos()).sum(-1))


def wrapped(angle: Tensor) -> Tensor:
    """An angle difference wrapped to (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def column_error(column, logits: Tensor, values: Tensor, centres: Tensor) -> Tensor:
    """|decoded expectation - target| per row (...), target units: the expectation over the
    centres mapped back to target units, an angle's circular mean (wrapped difference)."""
    if column.circular:
        return wrapped(circular_expectation(logits, centres, column.knee) - values).abs()
    return (decode_value(logits, centres, column.knee) - values).abs()


def ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    """A RATIO measure's (2,) tensor."""
    return torch.stack([numerator, denominator])


def baseline_deviation(column, values: Tensor, weight: Tensor) -> Tensor:
    """|target - c| per row (...), c the constant predictor of the weighted rows (`weight`
    (...), 0 for rows that do not count): a linear or symlog column's weighted mean; an angle's
    median (of the values wrapped to (-pi, pi], unweighted over the rows with weight; the
    deviation wrapped). Per micro-batch (the diagnosed views are one micro-batch when they fit)."""
    if column.circular:
        angles = wrapped(values)
        chosen = angles[weight > 0]
        centre = chosen.median() if chosen.numel() else angles.new_zeros(())
        return wrapped(angles - centre).abs()
    centre = (values * weight).sum() / weight.sum().clamp(min=1e-12)
    return (values - centre).abs()


def split_errors(
    out: dict, prefix: str, suffix: str, column, error, values, weight, groups: dict, scale=1.0
) -> None:
    """Into `out`: the RATIO measures `<prefix>/error[/<group>]/<suffix>` (the head's mean
    |decoded - target|) and `<prefix>/baseline[/<group>]/<suffix>` (baseline_deviation's, the
    constant fitted over all the rows) for each of `groups` ({name: mask}, "" every row),
    in game units (`scale`). Rows without weight are zeroed first (a masked row's target may
    be NaN: the spare view's zero record gives 0 / 0 in the time of flight)."""
    counted = weight > 0
    values = torch.where(counted, values, 0.0)
    error = torch.where(counted, error, 0.0)
    deviation = baseline_deviation(column, values, weight)
    for group, mask in groups.items():
        part = torch.where(mask & counted, weight, 0.0)
        tag = f"/{group}" if group else ""
        total = part.sum()
        out[f"{RATIO}{prefix}/error{tag}/{suffix}"] = ratio(scale * (error * part).sum(), total)
        out[f"{RATIO}{prefix}/baseline{tag}/{suffix}"] = ratio(
            scale * (deviation * part).sum(), total
        )


def head_error_names() -> set[str]:
    """Every name damage_errors can report on a diagnostics pass (left out of a pass without
    hits)."""
    return {f"heads/damage/{kind}/damage_points" for kind in ("error", "baseline")}


def damage_errors(policy, logits: Tensor, target: Tensor, hit: Tensor) -> dict:
    """The damage head's mean |decoded - target| in shield points over the rows with a hit
    (`hit` (...)), and the baseline (the rows' mean damage, baseline_deviation): RATIO measures
    `heads/damage/{error,baseline}/damage_points`."""
    column = policy.config.damage_column
    table = policy.support("damage")
    error = column_error(column, logits, target, table.centres[0])
    out: dict[str, Tensor] = {}
    split_errors(
        out, "heads/damage", "damage_points", column, error, target, hit.float(), {"": hit}
    )
    return out


def next_state_errors(
    policy, logits: Tensor, target: Tensor, valid: Tensor, count, horizon_index: int = 0
) -> dict:
    """The next-state head's mean |decoded - target| per column of one horizon (the
    `horizon_index`-th of ModelConfig.next_state_horizons; logits and target hold every
    horizon's columns) over `valid` rows (sums over the minibatch's `count`), and the
    zero-change baseline (mean |target|: the target is a change against dead reckoning, so 0
    is the do-nothing predictor). The names are the head columns' (`<column>_<horizon>`
    beyond one tick) with the column's unit."""
    config = policy.config
    size = config.next_state_size
    columns = slice(horizon_index * size, (horizon_index + 1) * size)
    decoded = decode_value(
        logits[..., columns, :].float(),
        policy.next_state_centres[columns],
        policy.next_state_knees[columns],
    )
    target = target[..., columns]
    error = masked_mean_vector((decoded - target).abs(), valid, count)
    baseline = masked_mean_vector(target.abs(), valid, count)
    out = {}
    names = config.next_state_head_columns[columns]
    for index, column in enumerate(config.next_state_columns):
        unit, scale = NEXT_STATE_UNITS.get(column.name, ("", 1.0))
        suffix = f"{names[index].name}_{unit}" if unit else names[index].name
        out[f"heads/next_state/error/{suffix}"] = error[index] * scale
        out[f"heads/next_state/baseline/{suffix}"] = baseline[index] * scale
    return out


# ---- representation health


def effective_rank(tokens: Tensor) -> float:
    """exp(entropy of the normalised singular values) of the centred tokens (R, width)."""
    if tokens.shape[0] < 2:
        return math.nan
    centred = tokens.float() - tokens.float().mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centred)
    total = singular.sum()
    if total <= 0:
        return 0.0
    p = singular / total
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def dormant_share(hidden: Tensor, threshold: float = DORMANT_THRESHOLD) -> float:
    """Share of the hidden units (R, H) whose mean |activation| is at most `threshold` x the
    mean over the units (ReDo's rule, v2's)."""
    activity = hidden.float().abs().mean(0)
    return float((activity <= threshold * activity.mean()).float().mean())


def sampled(tokens: Tensor, limit: int = REPRESENTATION_TOKENS) -> Tensor:
    """At most `limit` rows of tokens (R, width), evenly strided."""
    if tokens.shape[0] <= limit:
        return tokens
    index = torch.linspace(0, tokens.shape[0] - 1, limit, device=tokens.device).long()
    return tokens.index_select(0, index)


class Taps:
    """Forward hooks on each trunk block's last sublayer: its output tokens (the residual
    stream after the block) and its MLP's hidden activations (the input of mlp_output), on the
    live tokens only (`mask` (B, G + N) bool, set before each forward: the G game tokens (1,
    or a packed row's) and the attendable ships; (B, N) when the game token is not a trunk
    token)."""

    def __init__(self, policy) -> None:
        self.mask: Tensor | None = None
        self.outputs: dict[int, list[Tensor]] = {}
        self.hidden: dict[int, list[Tensor]] = {}
        self.handles = []
        for index, block in enumerate(policy.blocks):
            last = block.spatial[-1] if len(block.spatial) else block.temporal
            self.outputs[index], self.hidden[index] = [], []
            self.handles.append(last.register_forward_hook(self.output_hook(index)))
            self.handles.append(last.mlp_output.register_forward_pre_hook(self.hidden_hook(index)))

    def rows(self, tensor: Tensor) -> Tensor:
        flat = tensor.reshape(-1, tensor.shape[-1])
        if self.mask is not None and self.mask.numel() == flat.shape[0]:
            flat = flat[self.mask.reshape(-1)]
        return sampled(flat.detach().float())

    def output_hook(self, index: int):
        def hook(module, inputs, output):
            tokens = output[0] if isinstance(output, tuple) else output
            self.outputs[index].append(self.rows(tokens))

        return hook

    def hidden_hook(self, index: int):
        def hook(module, inputs):
            self.hidden[index].append(self.rows(inputs[0]))

        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()

    def measures(self) -> dict[str, float]:
        out = {}
        for index in self.outputs:
            if not self.outputs[index]:
                continue
            tokens = sampled(torch.cat(self.outputs[index]))
            hidden = sampled(torch.cat(self.hidden[index]))
            out[f"representation/effective_rank/block_{index}"] = effective_rank(tokens)
            out[f"representation/dormant_share/block_{index}"] = dormant_share(hidden)
            out[f"representation/activation_rms/block_{index}"] = float(tokens.pow(2).mean().sqrt())
        return out


# ---- the optimiser's update sizes


def parameter_groups(policy) -> dict[str, list[torch.nn.Parameter]]:
    """The policy's parameters by top-level module (encoder, blocks, heads, ...)."""
    groups: dict[str, list[torch.nn.Parameter]] = {}
    for name, parameter in policy.named_parameters():
        groups.setdefault(name.split(".")[0], []).append(parameter)
    return groups


def group_norms(tensors_by_group: dict[str, list[Tensor]]) -> Tensor:
    """(groups,) the L2 norm of each group's tensors, on their device."""
    return torch.stack(
        [
            torch.stack(torch._foreach_norm([t.float() for t in tensors])).pow(2).sum().sqrt()
            for tensors in tensors_by_group.values()
        ]
    )


# ---- the diagnostics pass


@torch.no_grad()
def diagnose(
    config,
    policy,
    store,
    index: Tensor,
    owners: list[int],
    counts: Tensor,
    loss_names: tuple[str, ...],
    blank_teacher: Tensor | None,
    weights: Tensor,
    support,
) -> dict[str, float]:
    """The heads' errors in game units and the representation measures on the first
    `config.diagnostics_views` views of the first minibatch (owner 0) of the micro-batches
    `index` (store.batch_index's, host), before its step: eager minibatch_loss with `errors`,
    the trunk tapped. Means over those views' valid rows. Draws nothing."""
    from lean.learn.training import loss_inputs, loss_keywords, minibatch_loss

    device = store.device
    rows = [row for row, owner in enumerate(owners) if owner == 0]
    size = index.shape[1]
    rows = rows[: max(1, math.ceil(config.diagnostics_views / size))]
    chosen = index[rows]
    denominators = counts.index_select(0, chosen.flatten().to(device)).sum(0)
    taps = Taps(policy)
    totals: dict[str, Tensor] = {}
    try:
        for batch in store.batches(loss_names, chosen):
            inputs = loss_inputs(store, batch, blank_teacher)
            observation = inputs[0]
            live = observation.key_mask
            if policy.config.game_token_in_trunk:
                games = observation.globals.shape[2] if observation.globals.dim() == 4 else 1
                lead = torch.ones_like(live[..., :1]).expand(*live.shape[:-1], games)
                live = torch.cat([lead, live], -1)
            taps.mask = live.flatten(0, 1)
            _, measures = minibatch_loss(
                config,
                policy,
                *inputs,
                weights,
                denominators,
                support,
                errors=True,
                **loss_keywords(batch),
            )
            for name, value in measures.items():
                if name.startswith(RATIO) or "/error/" in name or "/baseline/" in name:
                    totals[name] = totals.get(name, 0.0) + value
        out = {}
        if totals:
            values = [value.reshape(-1) for value in totals.values()]
            host = torch.cat(values).tolist()
            position = 0
            for name, value in zip(totals, values, strict=True):
                parts = host[position : position + value.numel()]
                position += value.numel()
                if name.startswith(RATIO):
                    numerator, denominator = parts
                    if denominator > 0:
                        out[name[len(RATIO) :]] = numerator / denominator
                else:
                    out[name] = parts[0]
        out.update(taps.measures())
    finally:
        taps.remove()
    return out


# ---- game statistics of the training games (inside the advance graph, every tick)

# Per side (the live policy's ships, then the league opponents' ships), summed over the ships
# alive at the tick's start.
SIDE_SUMS = (
    "ship_ticks",
    "shots",
    "bullet_hits",  # damaging real-bullet hits on enemies (one per shooter, target and tick)
    "collision_hits",
    "tail_hits",  # bullet hits from the target's rear cone (lean.eval.style.TAIL_CHASE_ANGLE)
    "damage_dealt",  # real bullets' damage to enemies
    "friendly_damage",  # real bullets' damage to team-mates
    "deaths",
    "deaths_bullet",  # by the largest part of the death tick's damage
    "deaths_collision",
    "deaths_zone",
)
# Per environment kind (self-play, then league games), over the games ending this tick.
GAME_SUMS = ("games_ended", "length_ticks", "draws")
SIDES = ("live", "opponent")
KINDS = ("self_play", "league")
GAME_WIDTH = len(SIDES) * len(SIDE_SUMS) + len(KINDS) * len(GAME_SUMS)


def tick_game_sums(state, next_state, step_out, live: Tensor, self_play: Tensor) -> Tensor:
    """(GAME_WIDTH,) float32 this tick's sums (SIDE_SUMS per side, then GAME_SUMS per kind):
    `state` at the tick's start, `next_state` after it, `step_out` its StepOut, `live` (E, N)
    the ships the live policy plays, `self_play` (E,) bool the self-play environments."""
    alive = state.alive & state.exists
    enemies = state.team[:, :, None] != state.team[:, None, :]
    others = ~torch.eye(state.team.shape[1], dtype=torch.bool, device=state.team.device)
    bullet = step_out.bullet_damage  # (E, N, N) [shooter, target]
    collision = step_out.collision_damage
    bullet_hit = (bullet > 0.0) & enemies
    angle = train_angle(
        state.heading_cos[:, None, :],
        state.heading_sin[:, None, :],
        state.x[:, :, None] - state.x[:, None, :],
        state.y[:, :, None] - state.y[:, None, :],
    )
    died = step_out.died
    cause = torch.stack([bullet.sum(1), collision.sum(1), step_out.boundary_damage], -1).argmax(-1)
    rows = torch.stack(
        [
            alive.float(),
            (next_state.fired & alive).float(),
            bullet_hit.sum(-1).float(),
            ((collision > 0.0) & enemies).sum(-1).float(),
            (bullet_hit & (angle.abs() > TAIL_CHASE_ANGLE)).sum(-1).float(),
            torch.where(enemies, bullet, 0.0).sum(-1),
            torch.where(~enemies & others, bullet, 0.0).sum(-1),
            died.float(),
            (died & (cause == 0)).float(),
            (died & (cause == 1)).float(),
            (died & (cause == 2)).float(),
        ],
        -1,
    )  # (E, N, SIDE_SUMS)
    sides = torch.stack([live & state.exists, ~live & state.exists], 0).float()  # (2, E, N)
    side_sums = torch.einsum("sen,enk->sk", sides, torch.where(alive[..., None], rows, 0.0))
    # deaths are counted on ships alive at the start (died implies it)
    done = step_out.done
    games = torch.stack(
        [
            done.float(),
            torch.where(done, state.tick.float() + 1.0, 0.0),
            (done & (step_out.result == 2)).float(),
        ],
        -1,
    )  # (E, GAME_SUMS)
    kinds = torch.stack([self_play, ~self_play], 0).float()  # (2, E)
    return torch.cat([side_sums.flatten(), (kinds @ games).flatten()])


def game_metrics(sums: list[float], tick_length: float) -> dict[str, float]:
    """The update's game statistics from the summed tick_game_sums (the training games' ticks
    within the update), per ship-minute and as shares; the opponents' as `game/opponent/...`
    (league games only)."""
    width = len(SIDE_SUMS)
    out = {}
    for side, name in enumerate(SIDES):
        values = dict(zip(SIDE_SUMS, sums[side * width : (side + 1) * width], strict=True))
        prefix = "game/" if name == "live" else "game/opponent/"
        minutes = values["ship_ticks"] * tick_length / 60.0
        if minutes <= 0:
            continue
        out[prefix + "ship_minutes"] = minutes
        for key in ("shots", "bullet_hits", "collision_hits", "deaths"):
            out[f"{prefix}{key}_per_ship_minute"] = values[key] / minutes
        if values["shots"] > 0:
            out[prefix + "hits_per_shot"] = values["bullet_hits"] / values["shots"]
        if values["bullet_hits"] > 0:
            out[prefix + "tail_share"] = values["tail_hits"] / values["bullet_hits"]
        dealt = values["damage_dealt"] + values["friendly_damage"]
        if dealt > 0:
            out[prefix + "friendly_damage_share"] = values["friendly_damage"] / dealt
        if values["deaths"] > 0:
            for cause in ("bullet", "collision", "zone"):
                out[f"{prefix}death_cause/{cause}"] = values[f"deaths_{cause}"] / values["deaths"]
    start = len(SIDES) * width
    for kind, name in enumerate(KINDS):
        ended, length, draws = sums[start + kind * 3 : start + (kind + 1) * 3]
        out[f"game/games_ended/{name}"] = ended
        if ended > 0:
            out[f"game/length_seconds/{name}"] = length * tick_length / ended
            out[f"game/draw_share/{name}"] = draws / ended
    return out
