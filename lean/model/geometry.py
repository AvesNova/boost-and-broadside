"""Categorical supports for HL-Gauss targets (queue item 8c; queue item 25 stacked them): a
column's bins uniform in bin space (lean.model.value.symlog with the column's knee) across the
measured range plus the buffer columns (`buffered_centres`), or for an angle a circle of bins
over (-pi, pi] whose Gaussian wraps (`circular_centres`), uniform in the warped angle s(theta)
= symlog(theta, knee) (knee 0: uniform in the angle). A head's columns are stacked
(`SupportTable`): one batched target, log-softmax and cross-entropy (`support_targets`,
`support_cross_entropy`).

Used by the damage head (lean.model.policy DAMAGE_COLUMN) and the learner's detached pair
probe (lean.learn.probe: the relative geometry of ship pairs, PAIR_COLUMNS). The pairwise
head, the field-edge head and the map-edge head were removed from the model (queue item 27,
author 2026-11-29; docs/rewrite/sections/heads-27.md).
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from lean.model.value import buffered_centres, symlog


@dataclass(frozen=True)
class GeometryColumn:
    """One geometry target: `bins` bins; a measured range `low` to `high` (target units) in the
    bin space of `knee` (0 linear) with the buffer columns beyond, or `circular` (an angle in
    radians: the circle of bins, `low` and `high` unused)."""

    name: str
    bins: int
    knee: float
    low: float = 0.0
    high: float = 0.0
    circular: bool = False


# The pair probe's columns (lean.learn.probe; until queue item 27 the pairwise head's). Ranges
# and knees from the default scripted agent against itself under the training game, every 8th
# tick, both teams' views, the rows the team sees (2026-11-28, queue item 15, the core rules
# with the shrinking zone; docs/rewrite/sections/calibrate-15/): 4v4 (256 of 1,024
# environments x 8,000 ticks: 5.3M ship pairs), 1v1 and 16v16. Each range is the 99.9%
# interval rounded out over the three team sizes (the buffer columns take the rest), each knee
# about the finest scale that matters (a collision's tens of metres, a hit's 8 mrad aim
# tolerance at 300 m) traded against the bins' balance.
# Bin count (queue item 25, author 2026-11-29: one count per head from 15 / 31 / 63 / 127,
# 2^n - 1 so a symmetric range keeps a bin centred on 0; docs/rewrite/sections/heads-25.md):
# the smallest count that puts about 4 bins across the finest game scale (the HL-Gauss target,
# sigma 0.75 bins, spans about 3 bins at +-2 sigma): 127 (the 8 mrad aim tolerance: 3.6 bins
# at 127, 1.8 at 63; the 24 m collision distance at 20 m range 5.7 bins; the 30-45 deg armour
# cone 5.3 bins).
PAIR_BINS = 127
PAIR_COLUMNS = (
    GeometryColumn("range", PAIR_BINS, 100.0, 0.0, 6700.0),  # m
    GeometryColumn("range_rate", PAIR_BINS, 50.0, -1000.0, 1000.0),  # m/s
    GeometryColumn("line_of_sight_rate", PAIR_BINS, 0.05, -6.0, 6.0),  # rad/s
    GeometryColumn("energy_difference", PAIR_BINS, 0.0, -33000.0, 33000.0),  # store
    GeometryColumn("train_angle", PAIR_BINS, 0.0, circular=True),  # rad
    GeometryColumn("gun_error", PAIR_BINS, 0.02, circular=True),  # rad
)


def circular_centres(knee: float, bins: int) -> Tensor:
    """(bins,) float32 bin-space centres of a circle of bins over the angles (-pi, pi]: uniform
    in s = symlog(angle, knee) over [-s(pi), s(pi)), the first bin's lower edge at -s(pi)."""
    half = float(symlog(torch.tensor(math.pi), knee))
    width = 2.0 * half / bins
    return -half + width * (torch.arange(bins, dtype=torch.float32) + 0.5)


def column_centres(column: GeometryColumn) -> Tensor:
    """The column's bin-space centres, (bins,) float32."""
    if column.circular:
        return circular_centres(column.knee, column.bins)
    return buffered_centres(column.low, column.high, column.knee, column.bins)


class SupportTable(NamedTuple):
    """The supports of C columns of one head, stacked: `centres` (C, bins) float32 bin-space
    centres (`column_centres`), `knees` (C,) float32, `circular` (C,) bool (an angle's circle
    of bins). One bin count for the head's columns."""

    centres: Tensor
    knees: Tensor
    circular: Tensor


def support_table(columns: tuple[GeometryColumn, ...]) -> SupportTable:
    """The columns' SupportTable on the host; ValueError unless they share one bin count
    (stacked into one Linear, author 2026-11-29: one count per head)."""
    if len({column.bins for column in columns}) != 1:
        raise ValueError(
            "a head's columns share one bin count: "
            + ", ".join(f"{column.name} {column.bins}" for column in columns)
        )
    return SupportTable(
        torch.stack([column_centres(column) for column in columns]),
        torch.tensor([column.knee for column in columns], dtype=torch.float32),
        torch.tensor([column.circular for column in columns]),
    )


def support_targets(values: Tensor, table: SupportTable, sigma_bins: float = 0.75) -> Tensor:
    """HL-Gauss target probabilities (..., C, bins) of the targets `values` (..., C), each
    column in its own bin space (`table`): the Gaussian of standard deviation `sigma_bins` bin
    widths centred on s(value), integrated over each bin and renormalised. A linear or symlog
    column clamps s(value) to its outermost centres (as lean.model.value.hl_gauss_targets); a
    circular one (an angle, radians) wraps the angle to (-pi, pi] and each bin takes the mass
    over its nearest image (the offset wrapped to one period), so angles either side of +-pi
    get neighbouring distributions (no seam)."""
    centres = table.centres.float()
    width = centres[:, 1:2] - centres[:, 0:1]  # (C, 1)
    period = width * centres.shape[-1]
    values = values.float()
    angle = torch.atan2(torch.sin(values), torch.cos(values))
    position = symlog(torch.where(table.circular, angle, values), table.knees)
    clamped = torch.maximum(torch.minimum(position, centres[:, -1]), centres[:, 0])
    position = torch.where(table.circular, position, clamped)
    offset = centres - position[..., None]
    wrapped = torch.remainder(offset + 0.5 * period, period) - 0.5 * period
    offset = torch.where(table.circular[:, None], wrapped, offset)
    scale = sigma_bins * width * math.sqrt(2.0)
    mass = torch.erf((offset + 0.5 * width) / scale) - torch.erf((offset - 0.5 * width) / scale)
    return mass / mass.sum(-1, keepdim=True)


def support_cross_entropy(
    logits: Tensor, values: Tensor, table: SupportTable, sigma_bins: float = 0.75
) -> Tensor:
    """The cross-entropy in nats (..., C) of logits (..., C, bins) against the HL-Gauss
    targets of `values` (..., C): one log-softmax over every column."""
    target = support_targets(values, table, sigma_bins)
    return -(target * torch.log_softmax(logits.float(), -1)).sum(-1)


def take(tokens: Tensor, index: Tensor) -> Tensor:
    """Rows of tokens (T, E, N, ...) at slots index (T, E, K): (T, E, K, ...)."""
    shape = index.shape + tokens.shape[3:]
    flat = index.reshape(index.shape + (1,) * (tokens.dim() - 3)).expand(shape)
    return tokens.gather(2, flat)
