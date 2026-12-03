"""The state critic's inputs and network (ModelConfig.state_critic): a separate feed-forward
critic on the true game state, which gives the value outputs in place of the trunk's value
head.

`state_critic_record` builds the per-seat ship record from the game state; the fields and the
zone come from the seat's observation (`Obs.field`, `field_pos`, `field_mask`, `globals`),
which the fog does not touch. `StateCritic.ego_inputs` gives every ship slot one flat input
vector in that ship's body frame (`ego_layout`); `StateCritic` runs the same FFN on every
slot's vector to its value logits.
"""

import functools
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean.contract import symlog
from lean.game.core import FIELD_RADIUS_SCALE, ZONE_SCALE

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
# The observation's globals the critic reads (lean.contract.GLOBAL_COLUMNS): the zone now and
# at its stage's end (centre and radius over ZONE_SCALE), the stage's time left.
ZONE, NEXT_ZONE, STAGE_TIME_LEFT = slice(0, 3), slice(3, 6), 6
# The ship's own inputs: its velocity in its frame (2), energy, shield, alive, the zone (offset
# 2, radius, margin) and the next zone likewise, the stage's time left, the clock.
OWN_INPUTS = 15
# Per other ship: offset 2 and distance, unit bearing 2, relative heading 2, velocity 2,
# energy, shield, alive.
SHIP_INPUTS = 12
# Per field: offset 2 and distance, unit bearing 2, radius, level, present.
FIELD_INPUTS = 8
# Each team's living share and their log ratio.
GLOBAL_INPUTS = 3
CLOCK_SCALE = 60.0  # s, linear
# The sort key of a slot that is not read: after every real distance.
ABSENT_KEY = 1e9


@functools.cache
def lineup_scales(lineup: tuple[str, ...] | None = None) -> tuple[float, float]:
    """(gun_range, speed_scale) in metres and m/s: the gun range and the cruise speed (the top
    level speed) of the lineup's ship types (the largest of each), from the default game's
    card (lean.game.GameConfig; `lineup` None: its lineup)."""
    from lean import game
    from lean.game import card
    from lean.game.core import per_type_constants

    config = game.GameConfig()
    names = config.lineup if lineup is None else lineup
    types = torch.tensor([card.TYPE_NAMES.index(name) for name in names])
    constants = per_type_constants(config, types)
    return float(constants.gun_range.max()), float(constants.cruise_speed.max())


def ego_layout(team_size: int, fields: int) -> dict[str, int]:
    """The input vector's blocks in order and their widths: the ship's own inputs, its
    team_size - 1 allies, its team_size enemies, the `fields` field slots, the globals."""
    return {
        "own": OWN_INPUTS,
        "allies": (team_size - 1) * SHIP_INPUTS,
        "enemies": team_size * SHIP_INPUTS,
        "fields": fields * FIELD_INPUTS,
        "globals": GLOBAL_INPUTS,
    }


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


def nearest(features: Tensor, member: Tensor, distance: Tensor, count: int) -> Tensor:
    """(..., count, C): the rows of `features` (..., K, C) where `member` (..., K) is set,
    nearest (`distance`, (..., K)) first, then zero rows (the other rows and, when fewer than
    `count`, padding)."""
    short = count - member.shape[-1]
    if short > 0:
        member = F.pad(member, (0, short))
        distance = F.pad(distance, (0, short))
        features = F.pad(features, (0, 0, 0, short))
    key = torch.where(member, distance, ABSENT_KEY)
    order = torch.sort(key, dim=-1, stable=True).indices[..., :count]
    rows = features * member[..., None].to(features.dtype)
    return rows.gather(-2, order[..., None].expand(*order.shape, features.shape[-1]))


def rotate(world_x: Tensor, world_y: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """A world vector's components along and across the frame whose x axis is (cos, sin)."""
    return cos * world_x + sin * world_y, cos * world_y - sin * world_x


class Layer(nn.Module):
    """gelu(RMSNorm(Linear x)), the Linear orthogonal with gain sqrt 2 and bias 0."""

    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.linear = nn.Linear(inputs, width)
        self.norm = nn.RMSNorm(width)
        with torch.no_grad():
            nn.init.orthogonal_(self.linear.weight, math.sqrt(2.0))
            self.linear.bias.zero_()

    def forward(self, inputs: Tensor) -> Tensor:
        return F.gelu(self.norm(self.linear(inputs)))


class StateCritic(nn.Module):
    """The value logits of every ship slot: an FFN of three Layers of `width` and an output
    Linear (orthogonal with gain 0.01, bias 0) on the slot's ego input (`ego_inputs`, laid out
    by ego_layout(team_size, fields)) and, with `trunk_width` > 0, the trunk's features of that
    ship (detached by the caller). One network for every slot. The record holds at most 2
    team_size slots and the observation at most `fields` field slots (fewer are read as
    absent). gun_range and speed_scale (metres, m/s) default to lineup_scales()."""

    def __init__(
        self,
        width: int,
        outputs: int,
        team_size: int,
        fields: int,
        trunk_width: int = 0,
        gun_range: float | None = None,
        speed_scale: float | None = None,
    ):
        super().__init__()
        if team_size < 1 or fields < 0:
            raise ValueError(f"team_size {team_size} and fields {fields}")
        default_range, default_speed = lineup_scales()
        self.gun_range = default_range if gun_range is None else gun_range
        self.speed_scale = default_speed if speed_scale is None else speed_scale
        self.team_size, self.fields = team_size, fields
        self.inputs = sum(ego_layout(team_size, fields).values())
        self.hidden = nn.Sequential(
            Layer(self.inputs + trunk_width, width), Layer(width, width), Layer(width, width)
        )
        self.output = nn.Linear(width, outputs)
        with torch.no_grad():
            nn.init.orthogonal_(self.output.weight, 0.01)
            self.output.bias.zero_()

    def ego_inputs(
        self,
        record: Tensor,
        global_row: Tensor,
        field: Tensor,
        field_pos: Tensor,
        field_mask: Tensor,
    ) -> Tensor:
        """(..., N, self.inputs) float32: per ship slot i, the world in i's body frame (x along
        its nose, y to its left; a dead ship takes the frame of its team's first living slot,
        or the world frame at the origin when none lives). Lengths are symlog over the gun
        range, velocities symlog over the speed scale. The ego_layout blocks:

        - own: i's velocity (2), energy, shield, alive; the zone's centre offset (2), radius
          and margin (radius - distance) and the next zone's likewise; the stage's time left
          (over 60 s, the observation's) and the clock (over 60 s);
        - allies, then enemies: every other living ship j of i's team, then of the other,
          nearest first: offset (2) and distance, unit bearing (2), j's heading relative to
          i's (cos, sin), j's velocity (2), energy, shield, alive 1; then zero rows;
        - fields: the fields in use, nearest centre first: offset (2) and distance, unit
          bearing (2), radius, level (ln n), present 1; then zero rows;
        - globals: i's team's and the other team's living shares of team_size, and ln of the
          ratio of the counts plus one.

        record (..., N, STATE_COLUMNS) (state_critic_record), global_row (..., GLOBAL_FEATURES),
        field (..., F, FIELD_FEATURES), field_pos (..., F, 2) and field_mask (..., F)."""
        slots, field_slots = record.shape[-2], field.shape[-2]
        if slots > 2 * self.team_size or field_slots > self.fields:
            raise ValueError(
                f"{slots} ship slots and {field_slots} field slots; the critic reads at most "
                f"{2 * self.team_size} and {self.fields}"
            )
        record, global_row = record.float(), global_row.float()
        gun_range, speed_scale = self.gun_range, self.speed_scale
        x, y, cos, sin, velocity_x, velocity_y, energy, shield, alive, enemy, clock = record.unbind(
            -1
        )
        living = alive > 0.5
        same_team = enemy[..., :, None] == enemy[..., None, :]  # (..., i, j)
        own_slot = torch.eye(slots, dtype=torch.bool, device=record.device)
        # The frame's anchor: i itself when alive, else its team's first living slot.
        choice = torch.where(living[..., :, None], own_slot, same_team & living[..., None, :])
        first = (choice & (choice.long().cumsum(-1) == 1)).float()
        anchored = choice.any(-1)

        def at_anchor(column: Tensor) -> Tensor:
            return (first * column[..., None, :]).sum(-1)

        origin_x, origin_y = at_anchor(x), at_anchor(y)
        frame_cos = torch.where(anchored, at_anchor(cos), torch.ones_like(x))
        frame_sin = torch.where(anchored, at_anchor(sin), torch.zeros_like(x))

        def relation(world_x: Tensor, world_y: Tensor, cos: Tensor, sin: Tensor):
            """An offset in the frame: its symlog components and distance and its unit
            bearing (a list of five), and its distance in metres."""
            along, across = rotate(world_x, world_y, cos, sin)
            distance = torch.sqrt(along * along + across * across + 1e-6)
            features = [
                symlog(along / gun_range),
                symlog(across / gun_range),
                symlog(distance / gun_range),
                along / distance,
                across / distance,
            ]
            return features, distance

        # Own block.
        own_velocity = rotate(velocity_x, velocity_y, frame_cos, frame_sin)
        own = [symlog(component / speed_scale) for component in own_velocity]
        own += [energy, shield, alive]
        for block in (ZONE, NEXT_ZONE):
            zone = global_row[..., block] * ZONE_SCALE
            along, across = rotate(
                zone[..., None, 0] - origin_x, zone[..., None, 1] - origin_y, frame_cos, frame_sin
            )
            distance = torch.sqrt(along * along + across * across)
            radius = zone[..., None, 2].expand_as(distance)
            own += [
                symlog(along / gun_range),
                symlog(across / gun_range),
                symlog(radius / gun_range),
                symlog((radius - distance) / gun_range),
            ]
        own += [global_row[..., None, STAGE_TIME_LEFT].expand_as(x), clock / CLOCK_SCALE]
        own = torch.stack(own, -1)

        # Other ships, (..., i, j).
        pair_cos, pair_sin = frame_cos[..., :, None], frame_sin[..., :, None]
        geometry, distance = relation(
            x[..., None, :] - origin_x[..., :, None],
            y[..., None, :] - origin_y[..., :, None],
            pair_cos,
            pair_sin,
        )
        heading = rotate(cos[..., None, :], sin[..., None, :], pair_cos, pair_sin)
        velocity = rotate(velocity_x[..., None, :], velocity_y[..., None, :], pair_cos, pair_sin)
        read = living[..., None, :] & ~own_slot
        ships = torch.stack(
            geometry
            + list(heading)
            + [symlog(component / speed_scale) for component in velocity]
            + [
                energy[..., None, :].expand_as(distance),
                shield[..., None, :].expand_as(distance),
                torch.ones_like(distance),
            ],
            -1,
        )
        allies = nearest(ships, read & same_team, distance, self.team_size - 1)
        enemies = nearest(ships, read & ~same_team, distance, self.team_size)

        # Fields, (..., i, k).
        field, field_pos = field.float(), field_pos.float()
        geometry, distance = relation(
            field_pos[..., None, :, 0] - origin_x[..., :, None],
            field_pos[..., None, :, 1] - origin_y[..., :, None],
            pair_cos,
            pair_sin,
        )
        present = field_mask[..., None, :].expand_as(distance)
        radius = field[..., None, :, 0].expand_as(distance) * FIELD_RADIUS_SCALE
        field_rows = torch.stack(
            geometry
            + [
                symlog(radius / gun_range),
                field[..., None, :, 1].expand_as(distance),
                torch.ones_like(distance),
            ],
            -1,
        )
        fields = nearest(field_rows, present, distance, self.fields)

        # Globals.
        team_alive = (same_team & living[..., None, :]).float().sum(-1)
        other_alive = (~same_team & living[..., None, :]).float().sum(-1)
        shares = torch.stack(
            [
                team_alive / self.team_size,
                other_alive / self.team_size,
                torch.log((team_alive + 1.0) / (other_alive + 1.0)),
            ],
            -1,
        )
        return torch.cat(
            [own, allies.flatten(-2), enemies.flatten(-2), fields.flatten(-2), shares], -1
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
        """(..., N, outputs): the arguments as ego_inputs'; trunk (..., N, trunk_width) or
        None."""
        inputs = self.ego_inputs(record, global_row, field, field_pos, field_mask)
        if trunk is not None:
            inputs = torch.cat([inputs, trunk.float()], -1)
        return self.output(self.hidden(inputs))
