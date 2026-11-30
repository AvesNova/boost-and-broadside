"""The privileged critic's inputs and encoder (ModelConfig.privileged_critic): the true state of
each seat's living enemies, read by the value head only.

`privileged_record` builds the record from the game state; `PrivilegedEncoder` turns it into
one vector per ship slot, which Policy adds to the tokens its value head reads. The policy
head and the auxiliary heads never read it.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean.contract import symlog

# The record's columns, per ship slot: the true position (metres), heading, world velocity
# (m/s), energy and shield as fractions of the type's full values, then `enemy`: 1 on a living
# enemy of the seat. Every column is zero on the other rows.
PRIVILEGED_COLUMNS = (
    "x",
    "y",
    "heading_cos",
    "heading_sin",
    "velocity_x",
    "velocity_y",
    "energy",
    "shield",
    "enemy",
)
ENEMY = PRIVILEGED_COLUMNS.index("enemy")
# The encoder's input scales: ranges over RANGE_SCALE metres and speeds over SPEED_SCALE m/s,
# both through symlog.
RANGE_SCALE = 1000.0
SPEED_SCALE = 200.0
# A finite fill below GELU's least value (about -0.17) for the rows the maximum leaves out:
# with -inf the compiled backward gives a non-finite gradient norm on every step.
BELOW_GELU = -1.0
# The encoder's inputs per (ship, enemy) pair (PrivilegedEncoder.pair_features).
PAIR_FEATURES = 11


def privileged_record(state, seat_environment: Tensor, seat_team: Tensor) -> Tensor:
    """The privileged record of S seats, (S, N, PRIVILEGED_COLUMNS) float32: `state` a
    lean.contract.State of E environments, seat s the team `seat_team[s]` of environment
    `seat_environment[s]` (both (S,) long). Read from the true state, whatever the fog."""
    constants = state.constants
    inverse_index = torch.exp(-state.log_index)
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
    ).index_select(0, seat_environment)
    enemy = (
        state.team.index_select(0, seat_environment) != seat_team[:, None]
    ) & state.alive.index_select(0, seat_environment)
    enemy = enemy[..., None].to(columns.dtype)
    return torch.cat([columns * enemy, enemy], -1).float()


class PrivilegedEncoder(nn.Module):
    """A two-layer MLP on every (ship, enemy) pair, pooled over the ship's living enemies by
    mean and by maximum, then one Linear to the trunk's width. The last Linear starts at zero,
    so a fresh encoder adds nothing."""

    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.first = nn.Linear(PAIR_FEATURES, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.output = nn.Linear(2 * hidden, width)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()

    def pair_features(self, pos: Tensor, heading: Tensor, record: Tensor) -> Tensor:
        """(..., N, N, PAIR_FEATURES) float32, row [i, j] the enemy in slot j as ship i sees
        it in its own frame (along its nose, then to its left): the offset's two components
        and its length, symlog over RANGE_SCALE; the offset's unit direction; the enemy's
        heading (cos, sin) and world velocity (symlog over SPEED_SCALE) in that frame; its
        energy and shield fractions. pos (..., N, 2) and heading (..., N) are the ships' own
        (lean.contract.Obs), record (..., N, PRIVILEGED_COLUMNS)."""
        pos, heading, record = pos.float(), heading.float(), record.float()
        x, y, enemy_cos, enemy_sin, velocity_x, velocity_y, energy, shield = (
            column[..., None, :] for column in record[..., :ENEMY].unbind(-1)
        )
        cos, sin = heading.cos()[..., None], heading.sin()[..., None]
        offset_x, offset_y = x - pos[..., 0:1], y - pos[..., 1:2]
        along, across = cos * offset_x + sin * offset_y, cos * offset_y - sin * offset_x
        distance = torch.sqrt(along * along + across * across).clamp_min(1.0)
        speed_along = cos * velocity_x + sin * velocity_y
        speed_across = cos * velocity_y - sin * velocity_x
        return torch.stack(
            [
                symlog(along / RANGE_SCALE),
                symlog(across / RANGE_SCALE),
                symlog(distance / RANGE_SCALE),
                along / distance,
                across / distance,
                cos * enemy_cos + sin * enemy_sin,
                cos * enemy_sin - sin * enemy_cos,
                symlog(speed_along / SPEED_SCALE),
                symlog(speed_across / SPEED_SCALE),
                energy.expand_as(along),
                shield.expand_as(along),
            ],
            -1,
        )

    def forward(self, pos: Tensor, heading: Tensor, record: Tensor) -> Tensor:
        """(..., N, width): each ship slot's encoding of the record's living enemies; zero
        weight goes to the other rows, and a slot with no living enemy pools zeros. pos
        (..., N, 2), heading (..., N), record (..., N, PRIVILEGED_COLUMNS)."""
        features = self.pair_features(pos, heading, record)
        hidden = F.gelu(self.second(F.gelu(self.first(features))))
        enemy = (record[..., ENEMY] > 0.5)[..., None, :, None]
        count = enemy.sum(-2)
        mean = (hidden * enemy).sum(-2) / count.clamp_min(1)
        highest = hidden.masked_fill(~enemy, BELOW_GELU).amax(-2)
        highest = torch.where(count > 0, highest, torch.zeros_like(highest))
        return self.output(torch.cat([mean.to(highest.dtype), highest], -1))
