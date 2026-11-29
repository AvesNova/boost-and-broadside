"""The relative-geometry heads (representation shaping, queue item 8c, author 2026-11-28):
categorical targets of the current geometry as the team sees it, from the game's own
functions (lean.game.pair_geometry, field_edge_distance, geometry_record's edge column).

- Ship pairs (`PairHead`): per ship two projections of its normed trunk token, u (the ship's
  side, shared) and v (the other side, its entity kind's); a pair is GELU(RMSNorm(u_i x v_j))
  (queue item 25, author 2026-11-29: the product combine; `pair_combine` "sum" GELU(u_i + v_j)
  the item 8c form), then one Linear for every column (the columns share one bin count).
  Ship-field pairs the same with a field's own other-side projection of its map memory.
  The learner picks the pairs (lean.learn.geometry: K valid pairs per view and tick, sampled
  before the pair layers); symmetric and antisymmetric targets train on the upper triangle
  (first < second) only, the order-dependent ones in both orders.
- The map edge: a per-ship column on the auxiliary head group (lean.model.policy).

Every target is a categorical in nats over its own bins, HL-Gauss (`GeometryColumn`): uniform
in bin space (lean.model.value.symlog with the column's knee) across the measured range plus
the buffer columns (`buffered_centres`), or for an angle a circle of bins over (-pi, pi]
whose Gaussian wraps (`circular_centres`), uniform in the warped angle s(theta) =
symlog(theta, knee) (knee 0: uniform in the angle). A head's columns are stacked
(`SupportTable`): one batched target, log-softmax and cross-entropy (`support_targets`,
`support_cross_entropy`).
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean.model.priors import column_log_prior
from lean.model.value import buffered_centres, symlog


@dataclass(frozen=True)
class GeometryColumn:
    """One geometry target: `bins` bins; a measured range `low` to `high` (target units) in the
    bin space of `knee` (0 linear) with the buffer columns beyond, or `circular` (an angle in
    radians: the circle of bins, `low` and `high` unused). `both_orders`: a pair target that
    depends on the order (trained on both orders of a sampled pair; the others on the upper
    triangle only)."""

    name: str
    bins: int
    knee: float
    low: float = 0.0
    high: float = 0.0
    circular: bool = False
    both_orders: bool = False


# Ranges and knees from the default scripted agent against itself under the training game,
# every 8th tick, both teams' views, the rows the team sees (2026-11-28, queue item 15, the
# core rules with the shrinking zone; docs/rewrite/sections/calibrate-15/): 4v4 (256 of 1,024
# environments x 8,000 ticks: 5.3M ship pairs, 24.7M ship-field pairs, 2.5M ships), 1v1
# and 16v16. Each range is the 99.9% interval rounded out over the three team sizes (the
# buffer columns take the rest), each knee about the finest scale that matters (a
# collision's tens of metres, a hit's 8 mrad aim tolerance at 300 m, the field band's 160 m,
# the boundary ramp's 300 m) traded against the bins' balance. Changed by item 15: the field
# edge (-2,000 to 7,000 m, knee 50 -> -1,500 to 6,200 m, knee 200) and the map edge (16 bins,
# -4,200 to 300 m, knee 100 -> -3,900 to 300 m, knee 1,000).
# Bin counts (queue item 25, author 2026-11-29: one count per head from 15 / 31 / 63 / 127,
# 2^n - 1 so a symmetric range keeps a bin centred on 0; docs/rewrite/sections/heads-25.md):
# the smallest count that puts about 4 bins across the finest game scale (the HL-Gauss target,
# sigma 0.75 bins, spans about 3 bins at +-2 sigma). The ship pairs 127 (the 8 mrad aim
# tolerance: 3.6 bins at 127, 1.8 at 63; the 24 m collision distance at 20 m range 5.7 bins;
# the 30-45 deg armour cone 5.3 bins), the field edge 63 (the 160 m band: 8 bins at the
# edge), the map edge 63 (the 300 m ramp: 9 bins). Until item 25 every column had 32.
PAIR_BINS = 127
PAIR_COLUMNS = (
    GeometryColumn("range", PAIR_BINS, 100.0, 0.0, 6700.0),  # m
    GeometryColumn("range_rate", PAIR_BINS, 50.0, -1000.0, 1000.0),  # m/s
    GeometryColumn("line_of_sight_rate", PAIR_BINS, 0.05, -6.0, 6.0),  # rad/s
    GeometryColumn("energy_difference", PAIR_BINS, 0.0, -33000.0, 33000.0),  # store
    GeometryColumn("train_angle", PAIR_BINS, 0.0, circular=True, both_orders=True),  # rad
    GeometryColumn("gun_error", PAIR_BINS, 0.02, circular=True, both_orders=True),  # rad
)
FIELD_COLUMN = GeometryColumn("field_edge", 63, 200.0, -1500.0, 6200.0)  # m, negative inside
EDGE_COLUMN = GeometryColumn("map_edge", 63, 1000.0, -3900.0, 300.0)  # m, negative inside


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


def initialise_last(last: nn.Linear, columns: tuple[GeometryColumn, ...]) -> None:
    """A stacked last layer (C x bins outputs): each column's block orthogonal with gain 0.01,
    its bias the log of the column's measured marginal (lean.model.priors; 0, uniform, for a
    support without one)."""
    bins = columns[0].bins
    with torch.no_grad():
        for block, bias, column in zip(
            last.weight.split(bins), last.bias.split(bins), columns, strict=True
        ):
            nn.init.orthogonal_(block, 0.01)
            prior = column_log_prior(column)
            bias.copy_(torch.zeros(bins) if prior is None else prior)


class PairQuery(NamedTuple):
    """The pairs the pairwise head evaluates, per view and tick: ship pairs `first` < `second`
    (T, E, K) long ship slots, and ship-field pairs `field_ship` (T, E, K_f) slots with
    `field_index` (T, E, K_f) field slots (None with no fields)."""

    first: Tensor
    second: Tensor
    field_ship: Tensor | None
    field_index: Tensor | None


def take(tokens: Tensor, index: Tensor) -> Tensor:
    """Rows of tokens (T, E, N, ...) at slots index (T, E, K): (T, E, K, ...)."""
    shape = index.shape + tokens.shape[3:]
    flat = index.reshape(index.shape + (1,) * (tokens.dim() - 3)).expand(shape)
    return tokens.gather(2, flat)


class PairHead(nn.Module):
    """The pairwise relative-geometry head (module docstring). `ship_side`, `other_ship` and
    `other_field` are Linears of the normed trunk token or map memory to `pair_hidden` (with
    `pair_gates` each value x sigmoid(gate), one Linear of twice the width); a pair is
    GELU(RMSNorm(u_i x v_j)) (`pair_combine` "product", the default; the ship pairs and the
    field pairs each their own norm) or GELU(u_i + v_j) ("sum"), then one Linear for all the
    columns (`pair_columns` stacked, one bin count; the field column its own). The last
    layers start orthogonal with gain 0.01 per column, the biases at the log of each column's
    measured marginal (`initialise_last`)."""

    def __init__(self, config):
        super().__init__()
        hidden = config.pair_hidden
        self.combine = config.pair_combine
        if self.combine not in ("sum", "product"):
            raise ValueError(f"pair_combine {self.combine!r}, expected 'sum' or 'product'")
        self.gates = config.pair_gates
        sides = 2 * hidden if self.gates else hidden
        self.ship_norm = nn.RMSNorm(config.width, eps=config.norm_epsilon)
        self.ship_side = nn.Linear(config.width, sides)
        self.other_ship = nn.Linear(config.width, sides)
        self.field_norm = nn.RMSNorm(config.map_width, eps=config.norm_epsilon)
        self.other_field = nn.Linear(config.map_width, sides)
        # The product's scale (the product of the two sides' scales, at initialisation and
        # throughout) is set by a norm after it; the sum needs none.
        product = self.combine == "product"
        self.pair_norm = nn.RMSNorm(hidden, eps=config.norm_epsilon) if product else None
        self.field_pair_norm = nn.RMSNorm(hidden, eps=config.norm_epsilon) if product else None
        self.columns = config.pair_columns
        support_table(self.columns)  # one bin count
        self.bins = self.columns[0].bins
        self.reverse_columns = any(column.both_orders for column in self.columns)
        self.ship_last = nn.Linear(hidden, len(self.columns) * self.bins)
        self.field_last = nn.Linear(hidden, config.field_column.bins)
        initialise_last(self.ship_last, self.columns)
        initialise_last(self.field_last, (config.field_column,))

    def _side(self, layer: nn.Linear, tokens: Tensor) -> Tensor:
        if not self.gates:
            return layer(tokens)
        value, gate = layer(tokens).chunk(2, -1)
        return value * torch.sigmoid(gate)

    def _pair(self, this: Tensor, other: Tensor, norm: nn.RMSNorm | None) -> Tensor:
        if self.combine == "sum":
            return F.gelu(this + other)
        return F.gelu(norm(this * other))

    def forward(self, ships: Tensor, memory: Tensor, query: PairQuery):
        """ships (T, E, N, width) trunk tokens, memory (T, E, F, map_width). Returns the ship
        pairs' logits (T, E, 2K, C, bins): rows 0..K-1 first on second, K..2K-1 second on first
        (only the order-dependent columns train on those; (T, E, K, C, bins) when no column
        depends on the order), C the `pair_columns`; and the field pairs' (T, E, K_f, bins)
        (None with no fields)."""
        normed = self.ship_norm(ships)
        this, other = self._side(self.ship_side, normed), self._side(self.other_ship, normed)
        first_this, second_other = take(this, query.first), take(other, query.second)
        if self.reverse_columns:
            first_this = torch.cat([first_this, take(this, query.second)], 2)
            second_other = torch.cat([second_other, take(other, query.first)], 2)
        pairs = self._pair(first_this, second_other, self.pair_norm)
        ship_logits = self.ship_last(pairs).unflatten(-1, (len(self.columns), self.bins))
        field_logits = None
        if query.field_ship is not None:
            fields = self._side(self.other_field, self.field_norm(memory))
            field_logits = self.field_last(
                self._pair(
                    take(this, query.field_ship),
                    take(fields, query.field_index),
                    self.field_pair_norm,
                )
            )
        return ship_logits, field_logits
