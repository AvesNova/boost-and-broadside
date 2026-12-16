"""The feed-forward baselines' trunks (ModelConfig.kind "ffn" and "simba"): one network per
ship on that ship's own ego-centric input, with no attention, no recurrence and no exchange
between ships. The policy's heads read the trunk's per-ship embedding as they read the
attention trunk's ship tokens (lean.model.policy.Policy).

The ego-centric input of ship i (`slot_inputs`, built from the team's observation, Obs, the
same one the attention trunk reads), in i's heading frame (x along the nose, y to its left)
and relative to its position:

- i's own slot, then the nearest `slot_enemies` ships of the other team and the nearest
  `slot_friends` ships of i's team (i left out): a ship that exists in the observation (an
  enemy never seen is not in it) is a candidate; living ships (key_mask) by distance, then dead
  ones by distance; a slot without a ship is zero. Every slot has SHIP_SLOT_FEATURES:
  position relative to i (symlog of metres over POSITION_SCALE, each axis and the distance),
  velocity and velocity relative to i's (symlog over SPEED_SCALE), heading relative to i's
  (cos, sin), the zone's outward direction and the medium's gradient turned into i's frame,
  the row's frame-free scalars (speed, nose rate, angle of attack, store, shield, shield wait,
  cooldown, zone distance, bullet share, ln n, local counts), alive and fired flags, the type
  one-hot, the fog pair (visible, since seen), the pending action as stick, power and fire
  one-hots plus a "none" flag, then present and dead flags.
- the nearest `slot_fields` fields in use by the distance to their edge (negative inside):
  centre relative to i (each axis and the distance), the edge distance, radius, ln n, present.
- the game's globals with the zone centres made relative to i (lean.contract.GLOBAL_COLUMNS):
  the zone now and at its stage's end (centre relative to i, radius), the stage's time left,
  the alive counts of i's team and the other team, and their log ratio (swapped and negated
  for a ship of the viewer's enemy).

Every row of the observation (own and enemy) gets its embedding from its own ego input, so
every per-ship head reads the same rows it reads in the attention trunk. With packed games
(lean.model.policy.Packing) a ship's candidates, fields and globals are its own game's.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean import contract
from lean.model.value import symexp

MODEL_KINDS = ("attention", "ffn", "simba")
FEEDFORWARD_KINDS = ("ffn", "simba")

# The scales of the ego-frame quantities: positions as symlog(metres / POSITION_SCALE), which
# keeps 10 m apart near 0.1 and the arena's 8.4 km diameter near 4.4; velocities as the
# observation's own symlog(m/s / SPEED_SCALE) (lean.game.core.SPEED_SCALE).
POSITION_SCALE = 100.0
SPEED_SCALE = 200.0
# A dead ship's sort key is its distance plus this, so every living ship comes first.
DEAD_PENALTY = 1.0e7
# Obs.ship's columns (lean.game.core.observe): the world-frame velocity x, y (symlog over
# SPEED_SCALE), the zone's outward direction x, y, the heading cos, sin, the medium's world
# gradient x, y; the frame-free scalars; the flags same team, alive, exists, fired; the type.
VELOCITY = (0, 1)
OUTWARD = (13, 14)
GRADIENT = (19, 20)
SCALARS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 18, 21, 22, 23, 24)
SAME_TEAM, ALIVE, EXISTS, FIRED = 25, 26, 27, 28
TYPE_START = contract.SHIP_SCALARS + contract.SHIP_FLAGS
# The pending action as one-hots of its parts plus a "none" flag (NO_PENDING).
PENDING_FEATURES = contract.STICKS + contract.POWERS + contract.FIRES + 1
# The frame-free columns of a ship's table row: the scalars, alive and fired, the type, the
# fog pair, the pending one-hots.
FRAME_FREE = len(SCALARS) + 2 + contract.SHIP_TYPES + 2 + PENDING_FEATURES
# A ship slot: position (x, y, distance), velocity, relative velocity, relative heading,
# outward direction and gradient (2 each), the frame-free columns, present and dead.
SHIP_SLOT_FEATURES = 3 + 2 + 2 + 2 + 2 + 2 + FRAME_FREE + 2
# A field slot: centre (x, y, distance), edge distance, radius, ln n, present.
FIELD_SLOT_FEATURES = 7
GLOBAL_SLOT_FEATURES = contract.GLOBAL_FEATURES
# lean.contract.GLOBAL_COLUMNS' positions in the globals row.
ZONE_CENTRES = ((0, 1), (3, 4))
ZONE_RADII = (2, 5)
STAGE_TIME, OWN_ALIVE, ENEMY_ALIVE, ALIVE_RATIO = 6, 7, 8, 9
ZONE_SCALE = 1000.0  # lean.game.core.ZONE_SCALE: the globals' and the fields' metres


def slot_input_size(config) -> int:
    """The width of one ship's ego-centric input for `config` (a ModelConfig)."""
    ships = 1 + config.slot_enemies + config.slot_friends
    return (
        ships * SHIP_SLOT_FEATURES + config.slot_fields * FIELD_SLOT_FEATURES + GLOBAL_SLOT_FEATURES
    )


def scaled_position(vector: Tensor) -> Tensor:
    """(..., 2) metres in the ego frame -> (..., 3): symlog of each axis and of the length,
    over POSITION_SCALE."""
    length = torch.sqrt((vector * vector).sum(-1, keepdim=True) + 1e-6)
    return contract.symlog(torch.cat([vector, length], -1) / POSITION_SCALE)


def into_frame(vector: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """World-frame (..., 2) turned into the frame of heading (cos, sin) (...): x along the
    heading, y to its left."""
    x, y = vector[..., 0], vector[..., 1]
    return torch.stack([cos * x + sin * y, cos * y - sin * x], -1)


def pending_one_hots(pending: Tensor) -> Tensor:
    """(...) long joint actions (NO_PENDING for none) -> (..., PENDING_FEATURES) float: stick,
    power and fire one-hots (zero for none), then the none flag."""
    none = pending >= contract.NO_PENDING
    parts = contract.split_joint(pending.clamp(max=contract.JOINT - 1))
    hots = [
        (parts[..., index, None] == torch.arange(size, device=pending.device)) & ~none[..., None]
        for index, size in enumerate((contract.STICKS, contract.POWERS, contract.FIRES))
    ]
    return torch.cat([*hots, none[..., None]], -1).float()


def ship_table(obs: dict) -> dict[str, Tensor]:
    """Each row's quantities, (T, E, N, ...) float32: world position, world velocity (m/s),
    heading cos and sin, outward direction and gradient (world frame), the frame-free
    columns; and per row its team flag, whether it is a candidate (exists in the view) and
    whether it lives (key_mask)."""
    ship = obs["ship"].float()
    heading = obs["heading"].float()
    frame_free = torch.cat(
        [
            ship[..., list(SCALARS)],
            ship[..., [ALIVE, FIRED]],
            ship[..., TYPE_START : TYPE_START + contract.SHIP_TYPES],
            obs["visible"].float()[..., None],
            obs["since_seen"].float()[..., None],
            pending_one_hots(obs["pending"]),
        ],
        -1,
    )
    return {
        "pos": obs["pos"].float(),
        "velocity": symexp(ship[..., list(VELOCITY)], 1.0) * SPEED_SCALE,
        "cos": torch.cos(heading),
        "sin": torch.sin(heading),
        "outward": ship[..., list(OUTWARD)],
        "gradient": ship[..., list(GRADIENT)],
        "frame_free": frame_free,
        "team": ship[..., SAME_TEAM] > 0.5,
        "candidate": ship[..., EXISTS] > 0.5,
        "alive": obs["key_mask"],
    }


VECTOR_PARTS = ("pos", "velocity", "outward", "gradient")


def slot_features(slots: dict[str, Tensor], ego: dict[str, Tensor]) -> Tensor:
    """Ship slots in the ego's frame: `slots` the gathered table rows (T, E, N, S, ...), `ego`
    each ego's row (T, E, N, ...); returns (T, E, N, S, SHIP_SLOT_FEATURES - 2) (present and
    dead are the caller's)."""
    cos, sin = ego["cos"][..., None], ego["sin"][..., None]
    relative = into_frame(slots["pos"] - ego["pos"][..., None, :], cos, sin)
    velocity = into_frame(slots["velocity"], cos, sin)
    closing = into_frame(slots["velocity"] - ego["velocity"][..., None, :], cos, sin)
    heading = torch.stack(
        [slots["cos"] * cos + slots["sin"] * sin, slots["sin"] * cos - slots["cos"] * sin], -1
    )
    return torch.cat(
        [
            scaled_position(relative),
            contract.symlog(velocity / SPEED_SCALE),
            contract.symlog(closing / SPEED_SCALE),
            heading,
            into_frame(slots["outward"], cos, sin),
            into_frame(slots["gradient"], cos, sin),
            slots["frame_free"],
        ],
        -1,
    )


def gather_slots(table: dict[str, Tensor], index: Tensor) -> dict[str, Tensor]:
    """The table's rows at `index` (T, E, N, S) long (into the table's N axis) for every
    ego: {name: (T, E, N, S, ...)}."""
    ticks, envs, egos, count = index.shape
    out = {}
    for name in ("pos", "velocity", "cos", "sin", "outward", "gradient", "frame_free"):
        value = table[name]
        trailing = value.shape[3:]
        rows = value[:, :, None].expand(ticks, envs, egos, *value.shape[2:])
        flat_index = index.view(ticks, envs, egos, count, *[1] * len(trailing)).expand(
            ticks, envs, egos, count, *trailing
        )
        out[name] = rows.gather(3, flat_index)
    return out


def nearest(key: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """The `count` smallest finite entries of `key` (..., C) by rising key: (index (...,
    count) long, present (..., count) bool). Fewer than `count` columns are padded with
    infinite keys (their index 0, not present)."""
    columns = key.shape[-1]
    if columns < count:
        key = torch.cat([key, key.new_full((*key.shape[:-1], count - columns), math.inf)], -1)
    values, index = torch.topk(key, count, dim=-1, largest=False, sorted=True)
    present = torch.isfinite(values)
    return torch.where(present, index, 0).clamp(max=max(columns - 1, 0)), present


def ship_slots(table, same_game: Tensor | None, enemies: int, friends: int) -> Tensor:
    """Every ego's ship slots: own, `enemies` nearest enemies, `friends` nearest friends,
    (T, E, N, (1 + enemies + friends) x SHIP_SLOT_FEATURES)."""
    pos = table["pos"]
    egos = pos.shape[-2]
    difference = pos[..., None, :, :] - pos[..., :, None, :]  # [ego, other]
    distance = torch.sqrt((difference * difference).sum(-1) + 1e-6)
    distance = distance + torch.where(table["alive"], 0.0, DEAD_PENALTY)[..., None, :]
    candidate = table["candidate"][..., None, :].expand_as(distance)
    others = ~torch.eye(egos, dtype=torch.bool, device=pos.device)
    candidate = candidate & others
    if same_game is not None:
        candidate = candidate & same_game
    same_team = table["team"][..., :, None] == table["team"][..., None, :]
    own = {name: table[name][..., None] for name in ("cos", "sin")}
    own.update({name: table[name][..., None, :] for name in (*VECTOR_PARTS, "frame_free")})
    ego = {name: table[name] for name in ("pos", "velocity", "cos", "sin")}
    own_alive = table["alive"][..., None]
    parts = [
        torch.cat(
            [
                slot_features(own, ego),
                torch.ones_like(own_alive, dtype=torch.float32)[..., None],
                (~own_alive).float()[..., None],
            ],
            -1,
        )
    ]
    for chosen, count in ((~same_team, enemies), (same_team, friends)):
        if count == 0:
            continue
        key = torch.where(candidate & chosen, distance, math.inf)
        index, present = nearest(key, count)
        slots = gather_slots(table, index)
        alive = table["alive"][..., None, :].expand_as(distance).gather(-1, index)
        features = torch.cat(
            [
                slot_features(slots, ego),
                present.float()[..., None],
                (present & ~alive).float()[..., None],
            ],
            -1,
        )
        parts.append(features * present[..., None])
    return torch.cat([part.flatten(-2) for part in parts], -1)


def field_slots(obs: dict, table, field_mask: Tensor, count: int) -> Tensor:
    """Every ego's `count` nearest fields in use, by edge distance: (T, E, N, count x
    FIELD_SLOT_FEATURES). `field_mask` (T, E, N, F) the fields each ego's game uses."""
    field_pos = obs["field_pos"].float()  # (T, E, F, 2)
    radius = obs["field"][..., 0].float() * ZONE_SCALE  # (T, E, F)
    level = obs["field"][..., 1].float()
    relative_world = field_pos[..., None, :, :] - table["pos"][..., :, None, :]  # (T, E, N, F, 2)
    distance = torch.sqrt((relative_world * relative_world).sum(-1) + 1e-6)
    edge = distance - radius[..., None, :]
    key = torch.where(field_mask, edge, math.inf)
    index, present = nearest(key, count)
    fields = field_pos.shape[-2]
    if fields == 0:  # no field slots: every slot empty
        return table["pos"].new_zeros((*index.shape, FIELD_SLOT_FEATURES)).flatten(-2)
    relative = relative_world.gather(-2, index[..., None].expand(*index.shape, 2))
    relative = into_frame(relative, table["cos"][..., None], table["sin"][..., None])
    radius = radius[..., None, :].expand_as(edge)
    level = level[..., None, :].expand_as(edge)
    features = torch.cat(
        [
            scaled_position(relative),
            contract.symlog(edge.gather(-1, index) / POSITION_SCALE)[..., None],
            (radius.gather(-1, index) / ZONE_SCALE)[..., None],
            level.gather(-1, index)[..., None],
            present.float()[..., None],
        ],
        -1,
    )
    return (features * present[..., None]).flatten(-2)


def global_slots(game_globals: Tensor, table) -> Tensor:
    """Every ego's globals (T, E, N, GLOBAL_FEATURES) from its game's row (T, E, N, globals):
    zone centres relative to the ego in its frame (symlog over POSITION_SCALE), radii and
    time as observed, the alive counts its own team's first."""
    game_globals = game_globals.float()
    parts = []
    for (x, y), radius in zip(ZONE_CENTRES, ZONE_RADII, strict=True):
        centre = game_globals[..., [x, y]] * ZONE_SCALE - table["pos"]
        centre = into_frame(centre, table["cos"], table["sin"])
        parts += [contract.symlog(centre / POSITION_SCALE), game_globals[..., radius, None]]
    viewer = table["team"][..., None]
    own = torch.where(
        viewer, game_globals[..., OWN_ALIVE, None], game_globals[..., ENEMY_ALIVE, None]
    )
    other = torch.where(
        viewer, game_globals[..., ENEMY_ALIVE, None], game_globals[..., OWN_ALIVE, None]
    )
    ratio = game_globals[..., ALIVE_RATIO, None]
    parts += [game_globals[..., STAGE_TIME, None], own, other, torch.where(viewer, ratio, -ratio)]
    return torch.cat(parts, -1)


def slot_inputs(obs: dict, config, slot_game: Tensor | None = None) -> Tensor:
    """Every ship row's ego-centric input, (T, E, N, slot_input_size(config)) float32, from the
    observation's fields `obs` (lean.model.policy.OBS_FIELDS, each with a leading T, E).
    `slot_game` (T, E, N) long: each slot's game with packed games (the globals then (T, E, G,
    globals), the field mask (T, E, G, F)), else None."""
    table = ship_table(obs)
    ticks, envs, slots = obs["key_mask"].shape
    if slot_game is None:
        same_game = None
        game_globals = obs["globals"][..., None, :].expand(ticks, envs, slots, -1)
        field_mask = obs["field_mask"][..., None, :].expand(
            ticks, envs, slots, obs["field_mask"].shape[-1]
        )
    else:
        same_game = slot_game[..., :, None] == slot_game[..., None, :]
        game_globals = obs["globals"].gather(
            -2, slot_game[..., None].expand(ticks, envs, slots, obs["globals"].shape[-1])
        )
        field_mask = obs["field_mask"].gather(
            -2, slot_game[..., None].expand(ticks, envs, slots, obs["field_mask"].shape[-1])
        )
    return torch.cat(
        [
            ship_slots(table, same_game, config.slot_enemies, config.slot_friends),
            field_slots(obs, table, field_mask, config.slot_fields),
            global_slots(game_globals, table),
        ],
        -1,
    )


def normc_(weight: Tensor, gain: float = 1.0) -> None:
    """RLlib's normc initialiser: normal draws, each output unit's weights scaled to norm
    `gain`."""
    with torch.no_grad():
        weight.normal_()
        weight.mul_(gain / weight.norm(dim=1, keepdim=True))


class FeedForward(nn.Module):
    """RLlib's default fully connected network (fcnet_hiddens [256, 256], fcnet_activation
    tanh, normc initialisation with gain 1, zero biases): `blocks` hidden layers of `width`
    with tanh, on one ship's ego input."""

    def __init__(self, inputs: int, config):
        super().__init__()
        sizes = [inputs] + [config.width] * config.blocks
        self.layers = nn.ModuleList(
            nn.Linear(fan_in, fan_out) for fan_in, fan_out in zip(sizes, sizes[1:], strict=False)
        )
        for layer in self.layers:
            normc_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = inputs
        for layer in self.layers:
            hidden = torch.tanh(layer(hidden))
        return hidden


class SimbaBlock(nn.Module):
    """SimBa's residual feed-forward block: x + W2 relu(W1 LayerNorm(x)), hidden mlp_ratio x
    width; He-normal weights, zero biases."""

    def __init__(self, config):
        super().__init__()
        hidden = config.mlp_ratio * config.width
        self.norm = nn.LayerNorm(config.width)
        self.up = nn.Linear(config.width, hidden)
        self.down = nn.Linear(hidden, config.width)
        for layer in (self.up, self.down):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.down(F.relu(self.up(self.norm(hidden))))


class Simba(nn.Module):
    """SimBa (Lee et al., ICLR 2025): an input projection (orthogonal, gain 1), `blocks`
    pre-LayerNorm residual feed-forward blocks, a final LayerNorm; on one ship's ego input.
    No running observation normalisation: the observation's columns are fixed-scaled to about
    unit size by the game (lean/game/NOTES.md "Feature scales") and the ego frame keeps those
    scales."""

    def __init__(self, inputs: int, config):
        super().__init__()
        self.projection = nn.Linear(inputs, config.width)
        nn.init.orthogonal_(self.projection.weight, 1.0)
        nn.init.zeros_(self.projection.bias)
        self.blocks = nn.ModuleList(SimbaBlock(config) for _ in range(config.blocks))
        self.norm = nn.LayerNorm(config.width)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.projection(inputs)
        for block in self.blocks:
            hidden = block(hidden)
        return self.norm(hidden)


class SlotTrunk(nn.Module):
    """The feed-forward trunk: each ship row's ego input (slot_inputs), then FeedForward
    ("ffn") or Simba ("simba"); (T, E, N, width)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        inputs = slot_input_size(config)
        self.network = (
            FeedForward(inputs, config) if config.kind == "ffn" else Simba(inputs, config)
        )

    def forward(self, obs: dict, slot_game: Tensor | None = None) -> Tensor:
        return self.network(slot_inputs(obs, self.config, slot_game))
