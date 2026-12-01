"""The state critic's inputs and network (ModelConfig.state_critic): a separate, small,
feed-forward critic on the true game state, which gives the value outputs in place of the
trunk's value head.

`state_critic_record` builds the per-seat ship record from the game state; the fields and the
zone come from the seat's observation (`Obs.field`, `field_pos`, `field_mask`, `globals`),
which the fog does not touch. `StateCritic` encodes the ships and the fields as sets (an MLP
per item, mean and maximum over the masked items), joins them with the global features and
gives every ship slot its value logits from its own encoding and that context.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean import contract
from lean.contract import symlog

# The record's columns, per ship slot of the seat's environment: the true position (metres),
# heading, world velocity (m/s), energy and shield as fractions of the type's full values (all
# zero on a ship not alive), `alive`, `enemy` (1 on an existing ship of the other team) and
# `clock` (the game's seconds since the deal, the same on every row).
STATE_COLUMNS = (
    "x",
    "y",
    "heading_cos",
    "heading_sin",
    "velocity_x",
    "velocity_y",
    "energy",
    "shield",
    "alive",
    "enemy",
    "clock",
)
ALIVE = STATE_COLUMNS.index("alive")
ENEMY = STATE_COLUMNS.index("enemy")
CLOCK = STATE_COLUMNS.index("clock")
# Input scales: positions and distances over POSITION_SCALE metres (the globals' zone scale,
# so a ship's distance and the zone radius compare directly), speeds over SPEED_SCALE m/s, the
# clock over CLOCK_SCALE seconds.
POSITION_SCALE = 1000.0
SPEED_SCALE = 200.0
CLOCK_SCALE = 60.0
# The globals the critic reads from the observation: the zone now and at its stage's end and
# the time to the stage's end (the alive counts there are fogged; the record's are used).
ZONE_GLOBALS = contract.GLOBAL_COLUMNS.index("stage_time_left") + 1
ZONE_RADIUS = contract.GLOBAL_COLUMNS.index("zone_radius")
# Per-ship inputs (StateCritic.ship_features): position 2, distance from the centre, margin
# inside the zone, heading 2, velocity 2, energy, shield, enemy.
SHIP_INPUTS = 11
# Per-field inputs: the observation's field row, its centre 2 and the centre's distance.
FIELD_INPUTS = contract.FIELD_FEATURES + 3
# Per (ship, other ship) pair inputs (StateCritic.pair_features): the other's offset in the
# ship's frame (two components and length, symlog over POSITION_SCALE), its unit direction, its
# heading 2 and velocity 2 (symlog over SPEED_SCALE) in that frame, its energy and shield, and
# whether it is an enemy of the ship.
PAIR_INPUTS = 12
# Global inputs: the zone globals, the clock, each team's living share and their log ratio.
GLOBAL_INPUTS = ZONE_GLOBALS + 4


def state_critic_record(state, seat_environment: Tensor, seat_team: Tensor) -> Tensor:
    """The state critic's record of S seats, (S, N, STATE_COLUMNS) float32: `state` a
    lean.contract.State of E environments, seat s the team `seat_team[s]` of environment
    `seat_environment[s]` (both (S,) long). Read from the true state, whatever the fog."""
    constants = state.constants
    inverse_index = torch.exp(-state.log_index)
    alive = state.alive & state.exists
    columns = torch.stack(
        [
            state.x,
            state.y,
            state.heading_cos,
            state.heading_sin,
            state.velocity_x * inverse_index,
            state.velocity_y * inverse_index,
            state.energy * constants["inverse_max_energy"],
            state.shield / constants["max_shield"],
        ],
        -1,
    ) * alive[..., None].to(torch.float32)
    clock = (state.tick.to(torch.float32) * constants["tick_length"])[:, None].expand_as(state.x)
    columns = torch.cat(
        [
            columns,
            alive.to(torch.float32)[..., None],
            torch.zeros_like(columns[..., :1]),
            clock[..., None],
        ],
        -1,
    ).index_select(0, seat_environment)
    enemy = (
        state.team.index_select(0, seat_environment) != seat_team[:, None]
    ) & state.exists.index_select(0, seat_environment)
    columns[..., ENEMY] = enemy.to(torch.float32)
    return columns.float()


def masked_pool(hidden: Tensor, mask: Tensor) -> Tensor:
    """(..., 2 width): the mean and the maximum of `hidden` (..., K, width) over the items
    where `mask` (..., K) is set; zeros where none is. The maximum in float32 (under bf16
    autocast the compiled backward of a masked maximum gives non-finite gradients)."""
    if hidden.shape[-2] == 0:  # no items (no field slots): nothing to pool
        return hidden.new_zeros(hidden.shape[:-2] + (2 * hidden.shape[-1],), dtype=torch.float32)
    weight = mask[..., None]
    count = weight.sum(-2)
    mean = (hidden * weight.to(hidden.dtype)).sum(-2) / count.clamp_min(1).to(hidden.dtype)
    highest = hidden.float().masked_fill(~weight, -torch.inf).amax(-2)
    highest = torch.where(count > 0, highest, torch.zeros_like(highest))
    return torch.cat([mean.to(highest.dtype), highest], -1)


class Layer(nn.Module):
    """gelu(norm(Linear x)), the trunk heads' hidden layer: the Linear orthogonal with gain
    sqrt 2 and bias 0, an RMSNorm, so every hidden layer's output has a unit scale whatever
    its inputs' scale."""

    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.linear = nn.Linear(inputs, width)
        self.norm = nn.RMSNorm(width)
        with torch.no_grad():
            nn.init.orthogonal_(self.linear.weight, math.sqrt(2.0))
            self.linear.bias.zero_()

    def forward(self, inputs: Tensor) -> Tensor:
        return F.gelu(self.norm(self.linear(inputs)))


class SetEncoder(nn.Module):
    """Two Layers per item."""

    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.first = Layer(inputs, width)
        self.second = Layer(width, width)

    def forward(self, items: Tensor) -> Tensor:
        return self.second(self.first(items))


class StateCritic(nn.Module):
    """The value logits of every ship slot from the true state: the ships (one encoder, the
    enemy flag an input) pooled separately for the seat's team and the enemy team, the fields
    pooled, the global features, a Linear to the context; per slot the other living ships in
    its own frame (pair_features, an MLP of width // 2), pooled separately over its enemies
    and its allies; then per slot an MLP on its own encoding, its pairs' pools, the context
    and, with `trunk_width` > 0, the trunk's features of that ship (detached by the caller)
    to `outputs` logits. Every hidden layer is a Layer (normalised). The last Linear starts
    orthogonal with gain 0.01 and bias 0, as the trunk's value head (a near-uniform start)."""

    def __init__(self, width: int, outputs: int, trunk_width: int = 0):
        super().__init__()
        self.ships = SetEncoder(SHIP_INPUTS, width)
        self.fields = SetEncoder(FIELD_INPUTS, width)
        self.context = Layer(6 * width + GLOBAL_INPUTS, width)
        pair_width = width // 2
        self.pairs = SetEncoder(PAIR_INPUTS, pair_width)
        self.first = Layer(2 * width + 4 * pair_width + trunk_width, width)
        self.second = Layer(width, width)
        self.output = nn.Linear(width, outputs)
        with torch.no_grad():
            nn.init.orthogonal_(self.output.weight, 0.01)
            self.output.bias.zero_()

    @staticmethod
    def ship_features(record: Tensor, zone_radius: Tensor) -> Tensor:
        """(..., N, SHIP_INPUTS) float32 from the record (..., N, STATE_COLUMNS) and the zone
        radius (...) over POSITION_SCALE (the observation's global)."""
        record = record.float()
        position = record[..., 0:2] / POSITION_SCALE
        distance = position.norm(dim=-1, keepdim=True)
        margin = zone_radius.float()[..., None, None] - distance
        alive = record[..., ALIVE : ALIVE + 1]
        return torch.cat(
            [
                position,
                distance * alive,
                margin * alive,
                record[..., 2:4],
                record[..., 4:6] / SPEED_SCALE,
                record[..., 6:8],
                record[..., ENEMY : ENEMY + 1],
            ],
            -1,
        )

    @staticmethod
    def pair_features(record: Tensor) -> Tensor:
        """(..., N, N, PAIR_INPUTS) float32, row [i, j] ship j as ship i sees it in its own frame
        (along its nose, then to its left): the offset's two components and length, symlog
        over POSITION_SCALE; the offset's unit direction; j's heading (cos, sin) and world
        velocity (symlog over SPEED_SCALE) in that frame; j's energy and shield fractions; 1
        when j is on the other team from i. record (..., N, STATE_COLUMNS)."""
        record = record.float()
        columns = record.unbind(-1)
        x, y, other_cos, other_sin, velocity_x, velocity_y, energy, shield = (
            column[..., None, :] for column in columns[:8]
        )
        cos, sin = columns[2][..., None], columns[3][..., None]
        offset_x, offset_y = x - columns[0][..., None], y - columns[1][..., None]
        along, across = cos * offset_x + sin * offset_y, cos * offset_y - sin * offset_x
        distance = torch.sqrt(along * along + across * across).clamp_min(1.0)
        speed_along = cos * velocity_x + sin * velocity_y
        speed_across = cos * velocity_y - sin * velocity_x
        enemy = columns[ENEMY]
        opposed = (enemy[..., :, None] - enemy[..., None, :]).abs()
        return torch.stack(
            [
                symlog(along / POSITION_SCALE),
                symlog(across / POSITION_SCALE),
                symlog(distance / POSITION_SCALE),
                along / distance,
                across / distance,
                cos * other_cos + sin * other_sin,
                cos * other_sin - sin * other_cos,
                symlog(speed_along / SPEED_SCALE),
                symlog(speed_across / SPEED_SCALE),
                energy.expand_as(along),
                shield.expand_as(along),
                opposed,
            ],
            -1,
        )

    @staticmethod
    def global_features(record: Tensor, zone: Tensor) -> Tensor:
        """(..., GLOBAL_INPUTS) float32: the zone globals (..., ZONE_GLOBALS), the clock over
        CLOCK_SCALE, each team's living ships as a share of half the slots, and the log ratio
        of the living counts (each plus one)."""
        record = record.float()
        alive = record[..., ALIVE]
        enemy = record[..., ENEMY]
        half = record.shape[-2] / 2
        own_alive = (alive * (1.0 - enemy)).sum(-1)
        enemy_alive = (alive * enemy).sum(-1)
        return torch.cat(
            [
                zone.float(),
                record[..., 0, CLOCK : CLOCK + 1] / CLOCK_SCALE,
                (own_alive / half)[..., None],
                (enemy_alive / half)[..., None],
                torch.log((own_alive + 1.0) / (enemy_alive + 1.0))[..., None],
            ],
            -1,
        )

    def forward(
        self,
        record: Tensor,
        global_row: Tensor,
        field: Tensor,
        field_pos: Tensor,
        field_mask: Tensor,
        trunk: Tensor | None = None,
    ) -> Tensor:
        """(..., N, outputs): record (..., N, STATE_COLUMNS) (state_critic_record),
        global_row (..., GLOBAL_FEATURES), field (..., F, FIELD_FEATURES), field_pos (..., F,
        2) and field_mask (..., F) the observation's; trunk (..., N, trunk_width) or None."""
        alive = record[..., ALIVE] > 0.5
        enemy = record[..., ENEMY] > 0.5
        ships = self.ships(self.ship_features(record, global_row[..., ZONE_RADIUS]))
        centre = field_pos.float() / POSITION_SCALE
        fields = self.fields(
            torch.cat([field.float(), centre, centre.norm(dim=-1, keepdim=True)], -1)
        )
        pooled = torch.cat(
            [
                masked_pool(ships, alive & ~enemy),
                masked_pool(ships, alive & enemy),
                masked_pool(fields, field_mask),
                self.global_features(record, global_row[..., :ZONE_GLOBALS]),
            ],
            -1,
        )
        context = self.context(pooled.to(ships.dtype))
        # Each ship's view of the other living ships: its enemies and its allies apart.
        pairs = self.pairs(self.pair_features(record))
        slots = alive.shape[-1]
        other = alive[..., None, :] & ~torch.eye(slots, dtype=torch.bool, device=alive.device)
        opposed = enemy[..., :, None] != enemy[..., None, :]
        neighbours = torch.cat(
            [masked_pool(pairs, other & opposed), masked_pool(pairs, other & ~opposed)], -1
        )
        parts = [ships, neighbours.to(ships.dtype), context[..., None, :].expand_as(ships)]
        if trunk is not None:
            parts.append(trunk.to(ships.dtype))
        hidden = self.second(self.first(torch.cat(parts, -1)))
        return self.output(hidden)
