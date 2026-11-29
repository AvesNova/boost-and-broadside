"""The relative-geometry losses (queue item 8c, author 2026-11-28): which pairs the pairwise
head evaluates, their targets from the game's own functions, and the losses.

Rows the team sees (`observed`): its own living ships and the enemies visible this tick
(Obs.key_mask and Obs.visible). A pair trains when both its ships are observed (a ship-field
pair when its ship is); a hidden or dead ship's pairs are masked. The targets come from the
geometry the team sees: the observation's positions and headings (exact for observed rows)
and the rollout's per-ship geometry record (lean.game.geometry_record), through
lean.game.pair_geometry and lean.game.field_edge_distance.

Cost control: per view and tick, K valid ship pairs (of the N (N - 1) / 2 with first <
second) and K_f valid ship-field pairs (of N F) are drawn uniformly without replacement,
before the pair layers, so the pair layers' cost scales with K. The draw is an input (`keys`,
uniform numbers drawn outside the compiled loss): the top K keys among the valid pairs, a
static shape. With c valid pairs on a tick, each sampled one counts c / min(K, c): the sum
over the sampled pairs divided by the minibatch's valid pairs is an unbiased estimate of the
mean over all of them (exact when K >= c). K at or above the pair count takes every pair, no
draw.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from lean import game
from lean.contract import random_keywords
from lean.game.core import FIELD_RADIUS_SCALE, GEOMETRY_COLUMNS
from lean.learn.diagnostics import geometry_errors
from lean.model.geometry import PairQuery, support_cross_entropy, take


def observed_rows(observation) -> Tensor:
    """(..., N) bool: the rows the team sees (its living ships and the visible living enemies):
    the rows the next-state, hit and geometry losses train."""
    return observation.key_mask & observation.visible


def ship_pairs(slots: int, device) -> tuple[Tensor, Tensor]:
    """The upper triangle's pairs (first < second), (N (N - 1) / 2,) long each."""
    first, second = torch.triu_indices(slots, slots, 1, device=device)
    return first, second


def field_pairs(slots: int, fields: int, device) -> tuple[Tensor, Tensor]:
    """Every ship-field pair, ship-major: (N F,) long ship slots and field slots."""
    ship = torch.arange(slots, device=device).repeat_interleave(fields)
    field = torch.arange(fields, device=device).repeat(slots)
    return ship, field


def pair_counts(observed: Tensor, fields: int) -> tuple[Tensor, Tensor]:
    """Valid ship pairs and ship-field pairs per row of observed (..., N): c (c - 1) / 2 and c F,
    c the observed ships. Float."""
    count = observed.sum(-1).float()
    return 0.5 * count * (count - 1.0), count * fields


def same_device(first, second) -> bool:
    """Whether two devices are one, a CUDA device without an index being the current one."""

    def resolved(device) -> torch.device:
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device

    return resolved(first) == resolved(second)


def draw_keys(
    samples: int,
    field_samples: int,
    ticks: int,
    views: int,
    slots: int,
    fields: int,
    generator,
    device,
) -> tuple[Tensor | None, Tensor | None]:
    """The pair draw's uniform keys of one micro-batch, (T, B, N (N - 1) / 2) and (T, B, N F)
    float32, each None where K covers every pair (no draw). Drawn on `device` from `generator`
    when it lives there (a device without an index is the current one: "cuda" and "cuda:0"
    are one device), else from the device's default generator."""
    if generator is not None and not same_device(generator.device, device):
        generator = None
    keywords = random_keywords(generator, device)
    pairs, field_count = slots * (slots - 1) // 2, slots * fields
    keys = torch.rand((ticks, views, pairs), **keywords) if samples < pairs else None
    field_keys = (
        torch.rand((ticks, views, field_count), **keywords)
        if 0 < field_count and field_samples < field_count
        else None
    )
    return keys, field_keys


class Sampled(NamedTuple):
    """Sampled pairs of one family: their indices into the family's pair table (T, B, K), whether
    each is a valid pair, and each valid one's weight c / min(K, c) (0 elsewhere)."""

    index: Tensor
    valid: Tensor
    weight: Tensor


def sample(valid: Tensor, keys: Tensor | None, samples: int) -> Sampled:
    """K pairs per row of valid (T, B, Q) bool: every pair when keys is None (K >= Q), else the
    K valid pairs with the largest keys (T, B, Q) in [0, 1) (invalid pairs score -1, so they
    are taken only when fewer than K are valid, and then marked invalid)."""
    count = valid.sum(-1, keepdim=True).float()
    if keys is None:
        index = torch.arange(valid.shape[-1], device=valid.device).expand(valid.shape)
        return Sampled(index, valid, valid.float())
    index = torch.where(valid, keys, -1.0).topk(samples, -1).indices
    chosen = valid.gather(-1, index)
    weight = count / count.clamp(max=float(samples)).clamp(min=1.0)
    return Sampled(index, chosen, torch.where(chosen, weight, 0.0))


def pair_query(
    observed: Tensor,
    fields: int,
    keys: Tensor | None,
    field_keys: Tensor | None,
    samples: int,
    field_samples: int,
) -> tuple[PairQuery, Sampled, Sampled | None]:
    """The pairs of one micro-batch (observed (T, B, N)): the PairQuery for the model and the
    two families' samples."""
    slots, device = observed.shape[-1], observed.device
    first, second = ship_pairs(slots, device)
    ships = sample(observed[..., first] & observed[..., second], keys, samples)
    query_first, query_second = first[ships.index], second[ships.index]
    if fields == 0:
        return PairQuery(query_first, query_second, None, None), ships, None
    ship, field = field_pairs(slots, fields, device)
    field_sample = sample(observed[..., ship], field_keys, field_samples)
    query = PairQuery(
        query_first, query_second, ship[field_sample.index], field[field_sample.index]
    )
    return query, ships, field_sample


def stacked_pair_targets(policy, observation, geometry: Tensor, query: PairQuery, ships: Sampled):
    """The pair columns' targets (T, B, R, C), whether each row trains (T, B, R) and each
    row's weight per column (T, B, R, C), R = 2K with an order-dependent column (rows K..2K-1
    second on first, PairHead.forward) else K, C the `pair_columns`: the sampled pair's
    Sampled.weight times the column's order weight (Policy.pair_order_weights: an
    order-dependent column half on each order, the others all on first < second). Also the
    rows' range (T, B, R) metres (the diagnostics' near / far split)."""
    position, heading = observation.pos, observation.heading
    first_rows = (
        take(position, query.first),
        take(heading, query.first),
        take(geometry, query.first),
    )
    second_rows = (
        take(position, query.second),
        take(heading, query.second),
        take(geometry, query.second),
    )
    names = [column.name for column in policy.config.pair_columns]
    forward = game.pair_geometry(*first_rows, second_rows[0], second_rows[2])
    values = torch.stack([forward[name] for name in names], -1)
    distance = forward["range"]
    order = policy.pair_order_weights  # (2, C)
    weight = ships.weight[..., None] * order[0]
    valid = ships.valid
    if policy.pair_head.reverse_columns:
        reverse = game.pair_geometry(*second_rows, first_rows[0], first_rows[2])
        values = torch.cat([values, torch.stack([reverse[name] for name in names], -1)], 2)
        weight = torch.cat([weight, ships.weight[..., None] * order[1]], 2)
        valid = torch.cat([valid, valid], 2)
        distance = torch.cat([distance, distance], 2)
    return values, valid, weight, distance


def geometry_losses(
    policy,
    outputs,
    observation,
    geometry: Tensor,
    query: PairQuery,
    ships: Sampled,
    field_sample: Sampled | None,
    denominators: Tensor,
    by_column: bool = False,
    errors: bool = False,
) -> tuple[Tensor, ...]:
    """The pair, field and map-edge losses of one micro-batch, each nats per column summed over
    its valid rows and divided by the minibatch's count (`denominators` = (observed rows, ship
    pairs, ship-field pairs)): the sampled pairs weighted by Sampled.weight. outputs: the
    policy's Sequence for `query`; geometry (T, B, N, GEOMETRY_COLUMNS) the record. Targets of
    rows that do not train are set to 0 before the loss (the spare view's zero record gives
    0 / 0 in the time of flight). The pair columns are stacked (queue item 25): one batched
    target, log-softmax and cross-entropy over (rows, columns). `by_column` (the gradient
    diagnostic, lean.learn.gradients; the update's `heads/pair` vector) also returns the pair
    loss's part from each of `pair_columns` ((C,), summing to it); `errors` (the diagnostics
    pass, lean.learn.diagnostics; eager) then also a dict of the heads' errors in game units
    (lean.learn.diagnostics.geometry_errors)."""
    config = policy.config
    sigma = config.next_state_sigma
    observed_count, pair_count, field_count = denominators.clamp(min=1.0).unbind()
    observed = observed_rows(observation)

    edge_target = geometry[..., GEOMETRY_COLUMNS.index("edge")]
    edge_cross = support_cross_entropy(
        outputs.edge[..., None, :],
        torch.where(observed, edge_target, 0.0)[..., None],
        policy.support("edge"),
        sigma,
    )[..., 0]
    edge = torch.where(observed, edge_cross, 0.0).sum() / observed_count

    values, valid, weight, distance = stacked_pair_targets(
        policy, observation, geometry, query, ships
    )
    cross = support_cross_entropy(
        outputs.pairs, torch.where(valid[..., None], values, 0.0), policy.support("pair"), sigma
    )
    scale = pair_count * len(config.pair_columns)
    column_totals = (cross * weight).flatten(0, -2).sum(0) / scale  # (C,)
    pair = column_totals.sum()

    field = edge.new_zeros(())
    field_distance = None
    if field_sample is not None:
        centre = take(observation.field_pos, query.field_index)
        radius = take(observation.field[..., 0] * FIELD_RADIUS_SCALE, query.field_index)
        at = take(observation.pos, query.field_ship)
        field_distance = game.field_edge_distance(
            centre[..., 0], centre[..., 1], radius, at[..., 0], at[..., 1]
        )
        cross = support_cross_entropy(
            outputs.fields[..., None, :],
            torch.where(field_sample.valid, field_distance, 0.0)[..., None],
            policy.support("field"),
            sigma,
        )[..., 0]
        field = (cross * field_sample.weight).sum() / field_count
    result = (pair, field, edge)
    if by_column:
        result += (column_totals,)
    if errors:
        result += (
            geometry_errors(
                policy,
                outputs,
                (edge_target, observed, observed_count),
                (values, valid, weight, distance, pair_count),
                None if field_sample is None else (field_distance, field_sample, field_count),
            ),
        )
    return result
