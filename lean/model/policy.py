"""The policy: v2's Yemong trunk without beliefs (src/bnb/models/yemong/): an encoder with one
first projection per token kind and a shared second; blocks of one temporal sublayer
(Griffin's recurrent block) and two spatial sublayers (gated rotary attention of the ship
and game tokens over themselves and the fields, then a gated MLP); per-ship MLP heads.

Sizes: T ticks, E environments, N ship slots, M = 1 + N trunk tokens (the game token first,
then the ship slots in the caller's order), F field slots (keys and values only). The model
has no parameter or buffer whose shape depends on N or F, and nothing is computed across the
entity axis except attention.
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean import contract
from lean.model.feedforward import MODEL_KINDS, SAME_TEAM, SlotTrunk
from lean.model.geometry import GeometryColumn, SupportTable, support_table
from lean.model.opponent import OpponentWinRateEncoder
from lean.model.position import BodyFrame, Frame, Rotary, make_position_code, ring_turn
from lean.model.priors import column_log_prior, log_prior
from lean.model.privileged import PrivilegedEncoder
from lean.model.state_critic import StateCritic
from lean.model.temporal import Temporal
from lean.model.value import buffered_centres, hl_gauss_targets


def _default_position_periods() -> tuple[float, ...]:
    return tuple(
        float(period) for period in torch.logspace(math.log10(64.0), math.log10(20000.0), 6)
    )


def range_at(points: tuple[tuple[int, float], ...], horizon: int, name: str) -> float:
    """A measured range `horizon` ticks ahead: `points` ((horizon, range), ...) by rising
    horizon, interpolated between the two nearest on log-log axes; ValueError outside them."""
    for (near, near_range), (far, far_range) in zip(points, points[1:], strict=False):
        if near <= horizon <= far:
            share = math.log(horizon / near) / math.log(far / near)
            return near_range * (far_range / near_range) ** share
    raise ValueError(
        f"{name} has no measured range {horizon} ticks ahead (measured: "
        f"{[point[0] for point in points]})"
    )


def shares_at(
    points: tuple[tuple[int, tuple[float, ...]], ...], horizon: int, name: str
) -> tuple[float, ...]:
    """Measured class shares `horizon` ticks ahead: `points` ((horizon, shares), ...) by
    rising horizon; a measured horizon's own shares, else each class interpolated between
    the two nearest horizons linearly in the logarithm of the horizon, then normalised;
    ValueError outside them."""
    for (near, near_shares), (far, far_shares) in zip(points, points[1:], strict=False):
        if near <= horizon <= far:
            share = math.log(horizon / near) / math.log(far / near)
            mixed = [
                (1.0 - share) * low + share * high
                for low, high in zip(near_shares, far_shares, strict=True)
            ]
            return tuple(value / sum(mixed) for value in mixed)
    raise ValueError(
        f"{name} has no measured shares {horizon} ticks ahead (measured: "
        f"{[point[0] for point in points]})"
    )


@dataclass(frozen=True)
class NextStateColumn:
    """One column of the next-state head: a categorical over `bins` bins whose centres are
    uniform in the column's bin space (lean.model.value.symlog with `knee`, target units; 0
    linear) from `low` to `high`, the measured range, plus the buffer columns beyond each end
    (next_state_centres; lean/model/NOTES.md has the table and the measurements behind the
    ranges and knees).

    `spread`: ((horizon, range), ...) by rising horizon, the column's measured symmetric range
    (+-range, target units) of the change over that many ticks; `at` gives the column of any
    horizon from 1 to the last of them."""

    name: str
    knee: float
    low: float
    high: float
    spread: tuple[tuple[int, float], ...] = ()

    def at(self, horizon: int) -> NextStateColumn:
        """The column `horizon` ticks ahead, named `<name>_<horizon>` (this column at 1): the
        range and the knee times range(horizon) / high, range(horizon) interpolated between
        the two nearest measured horizons on log-log axes (1 tick: `high`)."""
        if horizon == 1:
            return self
        factor = range_at(((1, self.high),) + self.spread, horizon, self.name) / self.high
        return NextStateColumn(
            f"{self.name}_{horizon}", self.knee * factor, self.low * factor, self.high * factor
        )


# The next-state columns (next_state_target). Measured 2026-11-28 (queue item 15, the core
# rules of items 12 and 13: nose armour, circle deflector, sight egg, the shrinking zone, no
# clock) from the per-tick changes of living ships, the default scripted agent against
# itself under the training game, 4v4 (1,024 environments x 8,000 ticks, 47M rows), 1v1
# (2,048 x 8,000) and 16v16 (256 x 8,000); docs/rewrite/sections/calibrate-15/. Each range is
# symmetric, +-the largest |0.1st| or |99.9th| percentile over the three team sizes, rounded
# out (until 2026-11-28 +-the measured extreme, which left a quarter to a third of the bins
# empty; the rare beyond goes into the buffer columns, at most 0.03% clamped). Knees from the
# flat-core data rule (docs/rewrite/sections/scoreboard/symlog-preview.md) where it improves
# the occupancy: energy 21.8 -> 0.18 (56% of rows are exactly 0; the largest bin 72% -> 58%,
# perplexity 4.7 -> 9.0); along, across, heading and speed keep theirs (the rule gives
# 2.8e-3, 2.0e-5, no core and 0.166: no better or worse occupancy). The shield column (99.3%
# of its rows exactly 0) was replaced by the incoming-hit and damage heads (queue item 25,
# author 2026-11-29; INCOMING_COLUMNS). 4v4 percentiles 0.1 / 99.9 (extremes):
# along -0.352 / 0.325 (-1.68, 1.82), across -0.477 / 0.481 (-1.80, 2.03), heading -0.0385 /
# 0.0385 (+-0.26), speed -3.37 / 1.83 (-10.1, 3.2), energy -380 / 439 (-672, 686); 1v1's
# along +-0.52 and across +-0.59 and 16v16's speed -3.58 and energy 455 set four ranges. The
# buffer columns lie beyond both ends.
# Each next-state column's symmetric range over SPREAD_HORIZONS ticks (NextStateColumn.spread):
# the largest |0.1st| or |99.9th| percentile over three team sizes, rounded out, of the change
# from a tick to that many ticks later for ships alive on both in one episode; the default
# scripted agent against itself under the training game on the CPU, 4v4 (128 environments x
# 3,000 ticks, 1.1M rows per horizon), 1v1 (512 x 2,000, 1.0M) and 16v16 (32 x 2,000, 0.55M);
# docs/rewrite/sections/horizons-46/measure.py and its spread_*.json. The same run at one
# tick gives 0.56, 0.58, 0.037, 3.5 and 470 against the columns' own ranges below.
SPREAD_HORIZONS = (2, 4, 8, 16, 32, 64)
SPREAD = {
    name: tuple(zip(SPREAD_HORIZONS, ranges, strict=True))
    for name, ranges in (
        ("along", (2.3, 9.1, 35.0, 120.0, 310.0, 900.0)),
        ("across", (2.3, 9.1, 34.0, 110.0, 310.0, 720.0)),
        ("heading", (0.12, 0.31, 0.77, 1.7, 3.3, 6.9)),
        ("speed", (6.9, 14.0, 26.0, 45.0, 70.0, 100.0)),
        ("energy", (920.0, 1800.0, 3500.0, 6300.0, 12000.0, 18000.0)),
    )
}
NEXT_STATE_COLUMNS = (
    NextStateColumn("along", 2.4e-3, -0.53, 0.53, SPREAD["along"]),  # metres
    NextStateColumn("across", 0.0244, -0.60, 0.60, SPREAD["across"]),  # metres
    NextStateColumn("heading", 7.7e-5, -0.039, 0.039, SPREAD["heading"]),  # radians
    NextStateColumn("speed", 0.156, -3.6, 3.6, SPREAD["speed"]),  # metres per second
    NextStateColumn("energy", 0.18, -460.0, 460.0, SPREAD["energy"]),  # store units
)
# The bin count of every next-state column (queue item 25: one count per head, 2^n - 1;
# docs/rewrite/sections/heads-25.md): 63 puts 4 to 5 bins across each column's median |change|
# (along 3.8, across 4.8, heading 4.2, speed 5.4; the energy, 56% exact zeros, 3.6 across its
# 90th percentile), the geometry heads' rule of about 4 bins across the finest scale (these
# columns have no game scale finer than their own spread).
NEXT_STATE_BINS = 63
# The critic's bin count (63, unchanged): from 0, one hit (0.219 damage units) spans 9 bins of
# the damage level, a kill (2.67 units) 15 of kill_death (the supports of queue item 28); the
# outcome's bins are 0.36 units (about 120 ticks of the discount near a game's end).
VALUE_BINS = 63

# The incoming-hit record (queue item 25, author 2026-11-29): beside the next-state columns,
# next_state_target records the damage each ship takes on the step by kind, shield points
# before the shield's clamp (lean.contract.StepOut: real bullets' and collisions'; the
# boundary's is left out, a function of a position the ship already sees).
INCOMING_COLUMNS = ("bullet_damage", "collision_damage")
# The incoming-hit head: what hits the ship on the step (one tick: the targets need no later
# tick, so no row is lost at a segment's end; longer horizons, e.g. 4, 16 and 32 ticks, are
# planned and would mask the rows whose horizon passes a segment's or episode's end).
# Bullets and collisions are separate classes: the bullets are invisible to the agents (the
# head must remember who fired and when), a collision is between two ships the team sees
# (geometry would predict it), so one class for both would let geometry carry it; they also
# differ in rate (16:1) and damage (median 7.0 against 13.5 points). A step with both is a
# collision (155 of the 2,652 collision steps; the larger damage).
# INCOMING_CLASS_FREQUENCIES: their measured shares, the initial biases: the default scripted
# agent against itself, 4v4 under the training game, 256 environments x 4,000 ticks on the CPU
# (finished games re-dealt; 2026-11-29, queue item 25,
# docs/rewrite/sections/heads-25/collect_damage.py): 6.17M ship steps (every ship alive at
# the step's start), 43,387 with a bullet hit only and 2,652 with a collision.
INCOMING_CLASSES = ("none", "bullet", "collision")
INCOMING_CLASS_FREQUENCIES = (0.99254, 0.00703, 0.00043)
# The damage head: the damage of a step with a hit (bullet plus collision), shield points,
# measured as above (46,039 hit steps): 1% / 10% / 50% / 90% / 99% / 99.9% 0.024 / 2.6 / 7.1 /
# 8.7 / 27 / 51, largest 90 (a bullet does at most 8 x the kinetic factor, about 1.35 at the
# muzzle; most steps over 20 are collisions or two bullets). Range 0 to 60 (the 99.9th
# percentile rounded out; the buffer columns take the rest), knee 8 (one bullet's damage),
# 31 bins (about 4 bins across the finest scale: 1.4-point bins at 8 points, 5.6 bins across
# one bullet; 15 would give 4.3-point bins): 99% of the hit steps in 18 bins, the largest
# 32% (the full bullets).
DAMAGE_COLUMN = GeometryColumn("damage", 31, 8.0, 0.0, 60.0)
# The seen head (queue item 27, author 2026-11-29): P(this ship is inside at least one living
# enemy's sight), the game's own sight test (lean.game.sighted_by_enemy: the sight egg, the
# tracking circle for a ship its enemies held on the tick before, the fields' cores blocking)
# after the tick's step, as the step's perceive tests it; trained on the viewer's own living
# ships only (an enemy's "seen by us" is in the observation, Obs.visible). Recorded after
# INCOMING_COLUMNS in next_state_target's record (0 or 1). SEEN_RATE: the measured share of
# living ship steps in sight, the head's initial bias (log of the two classes' shares): the
# default scripted agent against itself, 4v4 under the training game, 128 environments x 6,000
# ticks on the CPU, finished games re-dealt (2026-11-29, queue item 27,
# docs/rewrite/sections/heads-27/collect_seen.py): 2,677,655 of 4,555,159 ship steps (0.588;
# by the game's tick: 0.35 in the first 10 s, 0.67 to 33 s, 0.83 to 67 s, 0.89 after, as the
# zone closes the teams in).
SEEN_RATE = 0.588

# ---- The optional targets of branch feat/horizon-event-heads (lean/model/NOTES.md "Horizon
# event heads"; every one off by default, no parameter and no record column unless on).
# Measured 2026-12-12 on the CPU, the default scripted agent against itself under the
# training game, 4v4 (128 environments x 3,000 ticks), 1v1 (512 x 2,000) and 16v16 (32 x
# 2,000), finished games re-dealt: docs/rewrite/sections/horizon-events/measure.py and its
# events_*.json (horizons-46's sizes and method).
#
# The angle-of-attack column (ModelConfig.angle_column): the wrapped change of State.angle
# (radians), one more next-state column at every horizon. The shield column
# (ModelConfig.horizon_shield): the plain change of State.shield (shield points) at the
# longer horizons only (98.9% of the one-tick rows are exactly 0 at 4v4, the reason the
# one-tick column was dropped, queue item 25; 97.9% at 4 ticks, 86.0% at 64); its one-tick
# range is `at`'s anchor and is never a head column. Ranges as SPREAD's: the largest |0.1st|
# or |99.9th| percentile over the three team sizes, rounded out, of ships alive at both ends
# in one episode (1.0M to 1.1M rows per horizon at 4v4 and 1v1, 0.5M at 16v16). 4v4 / 1v1 /
# 16v16 at one tick: the angle 0.089 / 0.078 / 0.085, the shield 8.3 / 7.6 / 8.7 (all three
# the loss side: a recharge is +0.8 a tick).
# Knees, by the occupancy of the 4v4 rows' mean target (63 bins): the angle's is the median
# |change| at one tick (4.7e-3: the largest bin 5.7%, perplexity 40; linear 18.9% and 15; a
# quarter of it 3.0% and 48, four times it 10% and 28), scaled with the range at a longer
# horizon as every next-state column's (16 ticks: 0.039 against a median of 0.042, 4.9% and
# 41). The shield's is DAMAGE_COLUMN's 8 points at every horizon (horizon_shield_columns: a
# bullet's scale does not grow with the horizon): over the rows whose shield changed,
# perplexity 31 / 27 / 25 at 4 / 16 / 64 ticks (linear 26 / 19 / 17, knee 1: 30 / 26 / 23).
ANGLE_SPREAD = tuple(zip(SPREAD_HORIZONS, (0.18, 0.33, 0.54, 0.76, 0.95, 1.2), strict=True))
SHIELD_SPREAD = tuple(zip(SPREAD_HORIZONS, (18.0, 31.0, 44.0, 58.0, 70.0, 82.0), strict=True))
ANGLE_COLUMN = NextStateColumn("angle", 4.7e-3, -0.09, 0.09, ANGLE_SPREAD)  # radians
SHIELD_COLUMN = NextStateColumn("shield", 8.0, -8.8, 8.8, SHIELD_SPREAD)  # shield points
# The fate head (ModelConfig.horizon_fate): what became of a ship the seat observes at tick
# t by the end of tick t + h - 1, one categorical per longer horizon and per kind of row.
# Classes, both kinds: 0 alive and in sight, 1 alive and out of sight, 2 dead (it died on a
# tick of the window). "In sight" is the other side's sight of the ship: for the seat's own
# ship, inside a living enemy's sight (the seen head's label at the horizon); for an enemy
# the seat sees at t, still visible to the seat (its next view's Obs.visible). One head for
# death and visibility: the three are exclusive and exhaustive (a dead ship is in nobody's
# sight), so one softmax needs no "given alive" mask and death shares its rows with the
# sight classes. The kinds have their own logits (the base rates differ: an own ship is in
# sight 0.71 of the time, an enemy seen now is still seen two ticks later 0.99 of the time).
# FATE_FREQUENCIES: the measured 4v4 class shares by kind and horizon (the initial biases and
# the diagnostics' baseline; 2.2M own and 1.6M enemy rows per horizon), over the rows a team
# observes (lean.learn.rollout.observed_rows, both teams' views) whose window lies in one
# episode. The shares move with the team size (an own ship in sight at 2 ticks: 0.44 at 1v1,
# 0.85 at 16v16; dead by 64 ticks, own: 0.0003 / 0.044 / 0.069 at 1v1 / 4v4 / 16v16).
FATE_CLASSES = ("in_sight", "out_of_sight", "dead")
FATE_KINDS = ("own", "enemy")
FATE_FREQUENCIES = {
    "own": tuple(
        zip(
            SPREAD_HORIZONS,
            (
                (0.70915, 0.28938, 0.00147),
                (0.70918, 0.28800, 0.00282),
                (0.70926, 0.28522, 0.00552),
                (0.70952, 0.27954, 0.01094),
                (0.71016, 0.26801, 0.02183),
                (0.71043, 0.24571, 0.04386),
            ),
            strict=True,
        )
    ),
    "enemy": tuple(
        zip(
            SPREAD_HORIZONS,
            (
                (0.99212, 0.00583, 0.00205),
                (0.98768, 0.00839, 0.00393),
                (0.97902, 0.01328, 0.00770),
                (0.96279, 0.02194, 0.01528),
                (0.93372, 0.03578, 0.03050),
                (0.88458, 0.05420, 0.06122),
            ),
            strict=True,
        )
    ),
}
# The incoming-hit head at the longer horizons (ModelConfig.horizon_incoming): what hit the
# ship on ticks t to t + h - 1, INCOMING_CLASSES with the one-tick head's rule over the
# window (none; real bullets only; any collision: a window with a collision is a collision,
# as a step with both is), and the window's damage (bullets plus collisions, shield points
# before the clamp) on the rows with a hit. HORIZON_INCOMING_FREQUENCIES: the measured 4v4
# class shares by horizon over the same rows as FATE_FREQUENCIES (3.7M to 3.9M per horizon;
# hit within 64 ticks: 0.067 / 0.202 / 0.277 at 1v1 / 4v4 / 16v16). HORIZON_DAMAGE_RANGES:
# the damage column's upper end at each horizon (horizon_damage_columns; DAMAGE_COLUMN's bins
# and knee, one bullet's damage at any horizon): the 99.9th percentile of the window's damage
# on the rows with a hit, the largest over the three team sizes, rounded out, and never
# under the one-tick column's 60 (measured: 55 / 60 / 70 / 96 / 110 / 112 at 2 to 64 ticks;
# 60,000 struck 4v4 rows at 2 ticks, 745,000 at 64; the largest window seen 121).
HORIZON_INCOMING_FREQUENCIES = tuple(
    zip(
        SPREAD_HORIZONS,
        (
            (0.98443, 0.01442, 0.00115),
            (0.97577, 0.02196, 0.00228),
            (0.96042, 0.03511, 0.00447),
            (0.93294, 0.05826, 0.00881),
            (0.88401, 0.09862, 0.01738),
            (0.79827, 0.16752, 0.03421),
        ),
        strict=True,
    )
)
HORIZON_DAMAGE_RANGES = tuple(
    zip(SPREAD_HORIZONS, (60.0, 60.0, 70.0, 96.0, 110.0, 120.0), strict=True)
)
# The learner's record of one longer horizon's events (lean.learn.rollout.HorizonTargets):
# the fate class (FATE_CLASSES), the incoming class (INCOMING_CLASSES) and the window's damage.
HORIZON_EVENT_COLUMNS = ("fate", "incoming", "damage")
# The optional heads' names, in the order of Policy.optional_heads' outputs.
OPTIONAL_HEADS = ("enemy_action", "fate", "horizon_incoming", "horizon_damage", "horizon_shield")


def enemy_action_targets(config: ModelConfig, record: Tensor) -> Tensor:
    """The enemy-action head's class (...) long (the joint action, lean.contract.join_action)
    from next_state_target's record (..., record size) of a model with enemy_action_head."""
    column = config.next_state_size + len(INCOMING_COLUMNS) + 1
    return record[..., column].round().long().clamp(0, contract.JOINT - 1)


def horizon_extras(config: ModelConfig, record: Tensor) -> dict[str, Tensor]:
    """The learner's record's columns after the longer horizons' next-state columns, by name
    (ModelConfig.horizon_extra_columns), each (..., longer horizons), as recorded: on the
    tick the horizon ended (lean.learn.rollout.horizon_extra_targets moves them back)."""
    names = config.horizon_extra_columns
    block = record[..., config.horizon_extra_start :].unflatten(
        -1, (len(config.longer_horizons), len(names))
    )
    return {name: block[..., index] for index, name in enumerate(names)}


def horizon_damage_columns(config: ModelConfig) -> tuple[GeometryColumn, ...]:
    """The damage head's column at each longer horizon, `<name>_<horizon>`: the one-tick
    column (ModelConfig.damage_column: its bins, knee and lower end) with the upper end the
    window's measured range (HORIZON_DAMAGE_RANGES, interpolated as NextStateColumn.at, the
    one-tick column's upper end at 1)."""
    base = config.damage_column
    points = ((1, base.high),) + HORIZON_DAMAGE_RANGES
    return tuple(
        GeometryColumn(
            f"{base.name}_{horizon}",
            base.bins,
            base.knee,
            base.low,
            range_at(points, horizon, base.name),
        )
        for horizon in config.longer_horizons
    )


def horizon_shield_columns(config: ModelConfig) -> tuple[NextStateColumn, ...]:
    """The shield head's column at each longer horizon: SHIELD_COLUMN.at's range with
    SHIELD_COLUMN's own knee (one bullet's scale at any horizon, as the damage's)."""
    return tuple(
        dataclasses.replace(SHIELD_COLUMN.at(horizon), knee=SHIELD_COLUMN.knee)
        for horizon in config.longer_horizons
    )


def fate_shares(config: ModelConfig) -> Tensor:
    """The fate head's measured class shares, (longer horizons, FATE_KINDS, FATE_CLASSES)
    float32 (FATE_FREQUENCIES at each horizon, shares_at)."""
    return torch.tensor(
        [
            [shares_at(FATE_FREQUENCIES[kind], horizon, f"fate ({kind})") for kind in FATE_KINDS]
            for horizon in config.longer_horizons
        ],
        dtype=torch.float32,
    )


def horizon_incoming_shares(config: ModelConfig) -> Tensor:
    """The horizon incoming-hit head's measured class shares, (longer horizons, incoming
    classes) float32 (HORIZON_INCOMING_FREQUENCIES at each horizon, shares_at)."""
    return torch.tensor(
        [
            shares_at(HORIZON_INCOMING_FREQUENCIES, horizon, "horizon incoming")
            for horizon in config.longer_horizons
        ],
        dtype=torch.float32,
    )


def stacked_priors(priors: list[Tensor | None], bins: int) -> Tensor:
    """(columns, bins) float32 log priors of a head's columns: each recorded one
    (lean.model.priors.log_prior), the uniform distribution's where there is none."""
    uniform = torch.full((bins,), -math.log(bins))
    return torch.stack([uniform if prior is None else prior for prior in priors])


def seen_targets(config: ModelConfig, record: Tensor) -> Tensor:
    """The seen head's class (...) long (1 in an enemy's sight after the step, 0 not) from
    next_state_target's record (..., record size)."""
    return (record[..., config.next_state_size + len(INCOMING_COLUMNS)] > 0.5).long()


def incoming_targets(config: ModelConfig, record: Tensor) -> tuple[Tensor, Tensor]:
    """The incoming-hit class (..., ) long (INCOMING_CLASSES: 0 none, 1 bullet, 2 collision)
    and the damage (...) float32 shield points from next_state_target's record (..., record
    size)."""
    size = config.next_state_size
    bullet, collision = record[..., size].float(), record[..., size + 1].float()
    label = torch.where(collision > 0.0, 2, torch.where(bullet > 0.0, 1, 0))
    return label, bullet + collision


# ModelConfig.game_token's values.
GAME_TOKEN_MODES = ("full", "cross", "none", "register")


class Packing(NamedTuple):
    """Several games in one row (packed games, lean/model/NOTES.md "Packed games"): the row's
    G game tokens (trunk tokens with game_token "full" and "register", map memory rows with
    "cross", none with "none"), then its N ship slots; `slot_game` (B, N) long is each ship
    slot's game in its row (0 to G - 1). A game's tokens (its game token and its ships) attend
    only each other, their own game's map memory row ("cross") and their own game's field
    slots: the row's F field slots are shared, each game uses a subset of them. With packing
    the observation's globals are (..., G, GLOBAL_FEATURES), one row per game, its field_mask
    (..., G, F), each game's field slots in use (its field and field_pos are the row's: a slot
    in use by several games holds the same field in each), and a reset is (..., G), one per
    game."""

    slot_game: Tensor


# The rotary reach in arena radii: twice the arena diameter (author 2026-11-25: held at a constant
# ratio of the arena; revisit if the map gets too large).
ROTARY_REACH_ARENA_RADII = 4.0


# ModelConfig fields a checkpoint may predate, with the value its policy was built with.
CHECKPOINT_ABSENT = {"game_token": "full"}


@dataclass
class ModelConfig:
    """Sizes and constants of the policy (v2's defaults where v2 has one).

    position_code: the token inputs' position code, "fourier", "grid_cells" or "v2_codes"
    (lean.model.position). position_periods: the Fourier periods and the grid spacings
    (metres; the coarsest sets the position offset's range). grid_phases: grid-cell phases
    per lattice axis (phases^2 cells per spacing). colour_period, colour_levels: v2's
    categorical code (a new v2 run's: 236,196 m, 9 levels, finest colour 12 m).
    rotary_*: the rotary bands, two axes per band (v2's layout), periods rotary_finest *
    rotary_ratio^k up to the first period above rotary_reach (metres: ROTARY_REACH_ARENA_RADII
    arena radii, twice the largest separation one band alone must tell apart, the arena
    diameter; `for_arena` sets it from the game's arena radius), each band's axes
    turned rotary_turn degrees from the finer band's (an irrational fraction of 90 degrees,
    the golden section, so no band's axes repeat another's).
    heading_harmonics: multiples of the heading angle used as rotary angles.
    rotate_values: also rotate the attention values by the key's angles and the attended sum
    back by the query's.
    attention_scales_with_keys: every attention head's logits times key_scale x ln(n), n the
    keys the query may attend (the live trunk tokens and the fields) and key_scale a learned
    number per head and spatial sublayer, starting at 1 (the scalable softmax, Nakanishi
    2025: the attention's sharpness does not fall as the keys grow in number). Off (the
    default): the plain softmax, and no such parameter.
    body_frame: attention in each receiver's body frame (lean.model.position.BodyFrame) in
    place of the rotary angles: headings snapped to a ring of ring_directions directions (an
    even count), ring_bands position bands with periods spaced evenly in the logarithm from
    rotary_finest to the coarsest rotary period. With rotate_values the attended values
    arrive in the query's body frame.
    next_state_columns: the next-state head's columns (NextStateColumn, next_state_target's
    names; with angle_column the head has one more, `motion_columns`), each a categorical
    over `next_state_bins` bins; next_state_sigma: the HL-Gauss targets' standard deviation
    in bin widths (the geometry and damage columns' too).
    next_state_horizons: how many ticks ahead the next-state head predicts, rising; the head
    has every column once per horizon (`next_state_head_columns`: NextStateColumn.at), the
    change from the tick's state to the state that many ticks later. (1,) (the default): the
    step's own change only.
    incoming_classes: the incoming-hit head's classes (INCOMING_CLASSES: what hits the ship on
    the step); incoming_class_frequencies: their measured shares, its initial biases (log);
    damage_column: the damage head's support (shield points, on the steps with a hit).
    seen_rate: the seen head's measured base rate (SEEN_RATE: the share of own living ship
    steps in an enemy's sight), its initial bias.
    hit_classes: the hit head's outcomes for the bullet a ship emits on a tick, in
    lean.contract's StepOut.shot_outcome order (0 missed, 1 hit an enemy, 2 hit a team-mate);
    hit_class_frequencies: their measured shares, the hit head's initial biases (log).
    value_level_names: the critic's levels, `value_bins` each: the learner's levels that
    train (lean.learn.LearnConfig.level_names; a run sets them from its LearnConfig,
    lean.train; the names pick the value head's priors). The default is LearnConfig's default
    (the objective levels off): 5.
    recurrence: the temporal sublayer's recurrent cell, "rg_lru" (Griffin's RG-LRU) or "gru"
    (lean.model.gru). recurrent_width: the recurrent branch's width (its projections,
    convolution, state and carry rows); None is `width` (state_width).
    privileged_critic: the value head also reads the true state of the seat's living enemies
    through a separate encoder (lean.model.privileged; hidden width privileged_hidden), given
    to step and sequence as `privileged`. privileged_stop_gradient: the value head then reads
    the trunk's tokens detached, so the value loss trains the value head and the privileged
    encoder only.
    state_critic: the value logits come from a separate FFN on the true state in each ship's
    body frame (lean.model.state_critic, width state_critic_width, sized for teams of at most
    state_critic_team_size and state_critic_fields field slots) in place of the trunk's value
    head, so the value loss trains that network only and none of the trunk; its record is
    given to step and sequence as `privileged` (state_critic_record). With
    state_critic_trunk_features the network also reads the trunk's per-ship features,
    detached. Not with privileged_critic.
    opponent_win_rate_critic: the value head also reads, per seat, the league's estimate of the
    live policy's win probability against the game's opponent (lean.model.opponent: its logit
    through one zero-initialised Linear), given to step and sequence as `opponent_win_rate`.
    game_token: the game token's role (GAME_TOKEN_MODES). "full": a trunk token first, its
    input Obs.globals and the arena centre's position code; a query and a key in every
    spatial sublayer, with its own temporal state. "cross": the same input, encoded as the
    fields are (the shared Linear and norm, then the map memory's projection) into one more
    map memory row (one per game with packed games): a key and a value in every spatial
    sublayer, never a query, never updated by the blocks, no temporal state. "none": no game
    token. "register": a full trunk token whose input is a learned constant (no globals, no
    position code), extra compute only. In every mode the carry keeps the 1 + N layout (G + N
    with packed games); its game rows stay zero in "cross" and "none".
    globals_in_ships: every ship token's input also holds Obs.globals (the ship projection's
    input wider by GLOBAL_FEATURES).
    temporal: each block starts with a temporal sublayer (the default). False: no temporal
    sublayer and no recurrent state; a block is its `spatial_per_block` spatial sublayers,
    the carry has no blocks (`carry_blocks` 0) and a tick's outputs read only its
    observation.
    The optional targets (lean/model/NOTES.md "Horizon event heads"; each off by default,
    and off the policy has no parameter, output or record column of it):
    angle_column: the motion columns (`motion_columns`) are next_state_columns and then
    ANGLE_COLUMN, the angle of attack's change, at every horizon; the next_state_columns
    field is not changed by it.
    enemy_action_head: a 42-way categorical on every ship token, trained on the enemies the
    seat sees: the joint action that enemy chose on the tick (the pending action of the state
    after the step); one more column in next_state_target's record.
    horizon_fate, horizon_incoming, horizon_shield: heads with one output group per longer
    horizon (they need one): the ship's fate after the horizon (FATE_CLASSES, per FATE_KINDS);
    what hit it within the horizon (incoming_classes) and that damage (damage_column's bins
    over horizon_damage_columns); its shield's change (horizon_shield_columns).
    kind: the trunk (lean.model.feedforward.MODEL_KINDS). "attention" (the default): the
    trunk above. "ffn" and "simba": the feed-forward baselines (lean.model.feedforward), one
    network per ship on its own ego-centric input of its nearest slot_enemies enemies,
    slot_friends friends and slot_fields fields; no attention, no recurrent state (no carry
    blocks), no exchange between ships. "ffn" is `blocks` tanh layers of `width`; "simba"
    an input projection to `width`, `blocks` residual blocks of hidden mlp_ratio x width and
    a final LayerNorm. The heads read its per-ship output as they read the ship tokens; the
    attention trunk's settings (heads, map_width, position and rotary codes, game_token,
    recurrence, temporal, spatial_per_block) are not read.
    aggression_input: the aggression dial (lean.learn.LearnConfig.aggression_dial) as one
    more per-ship input feature of the own team's ship tokens: ln a in one more column of
    Obs.ship (the last; the rollout writes each own-team ship's dial there), taken off the
    features and added through `aggression_encoder` (one Linear from ln a to the first
    projection's width, 2 x width, no bias, starting at zero) to the ship token's first
    projection, before the shared projection and the trunk. So the whole trunk reads it, and
    team-mates see each other's dials through attention as they see any other feature. The
    other team's tokens carry none (the opponent's dial is not observable): the column is
    zeroed on rows without the SAME_TEAM flag. An observation without the column (an
    evaluation's) takes the dial from the `log_aggression` buffer (ln a, 0 unless set; not in
    the state dict) on every own-team row. Attention trunk only (a feed-forward kind refuses
    it). Off (the default): no column, no parameter, no buffer.
    aggression_level_inputs: K > 0 weights per ship in place of the one dial
    (lean.learn.LearnConfig.aggression_mode "levels"): K columns of ln w at the end of
    Obs.ship, added through `aggression_level_encoder` (one Linear from the K columns to 2 x
    width, no bias, starting at zero; its own name, so a checkpoint's one-column
    aggression_encoder is not loaded into it), the `log_aggression` buffer (K,) for an
    observation without the columns; otherwise as aggression_input, which it excludes. 0 (the
    default): none.
    ship_attention_nearest: (allies, enemies) or None (the default: every living ship is a
    key). Set, a ship token's keys among the ship tokens are itself and its `allies` nearest
    living team-mates and `enemies` nearest living ships of the other team, by the distance
    between the observation's positions (Obs.pos: the position the token is encoded at, an
    enemy's last-seen one under fog); with packed games, of its own game. The game token and
    the fields stay keys of every ship, the game token a query of every ship. No parameters,
    so a checkpoint runs with or without it (`nearest_ship_keys`).
    """

    width: int = 128
    blocks: int = 2
    spatial_per_block: int = 2
    heads: int = 2
    map_width: int = 64
    mlp_ratio: int = 4
    head_hidden: int = 256
    value_bins: int = VALUE_BINS
    next_state_bins: int = NEXT_STATE_BINS
    value_level_names: tuple[str, ...] = contract.level_names(objective_levels=False)
    hit_classes: int = 3  # the hit head: miss, enemy, team-mate
    # Shares of the outcomes of every bullet that ended (ghosts included), 65.0M bullets of
    # the default scripted agent against itself, 4v4 under the training game, 1,024
    # environments x 8,000 ticks re-dealt (2026-11-28, queue item 15: nose armour, circle
    # deflector, the shrinking zone; docs/rewrite/sections/calibrate-15/). Before: 0.9865 /
    # 0.0110 / 0.0025 (1.6M bullets, the egg deflector). 1v1 0.9958 / 0.0042 / 0; 16v16
    # 0.9792 / 0.0141 / 0.0067.
    hit_class_frequencies: tuple[float, ...] = (0.9863, 0.0109, 0.0028)
    recurrence: str = "rg_lru"
    recurrent_width: int | None = None
    recurrence_exponent: float = 8.0
    retention_low: float = 0.9
    retention_high: float = 0.999
    norm_epsilon: float | None = None  # torch's default: the dtype's machine epsilon (v2)
    position_code: str = "fourier"
    position_periods: tuple[float, ...] = _default_position_periods()
    grid_phases: int = (
        3  # 2 cannot tell a position from its point reflection (literature-model-choices.md)
    )
    colour_period: float = 36.0 * 3.0**8
    colour_levels: int = 9
    rotary_finest: float = 64.0
    rotary_ratio: float = 2.0
    # The default game's (lean.game.GameConfig.arena_radius 4,200 m) reach; a run builds its
    # config with `for_arena` (lean/model/tests checks this default matches the game's).
    rotary_reach: float = ROTARY_REACH_ARENA_RADII * 4200.0
    rotary_turn: float = 90.0 * (math.sqrt(5.0) - 1.0) / 2.0
    heading_harmonics: tuple[float, ...] = (1.0, 2.0)
    rotate_values: bool = True
    attention_scales_with_keys: bool = False
    body_frame: bool = False
    ring_directions: int = 12
    ring_bands: int = 4
    next_state_columns: tuple[NextStateColumn, ...] = NEXT_STATE_COLUMNS
    next_state_sigma: float = 0.75
    next_state_horizons: tuple[int, ...] = (1,)
    incoming_classes: tuple[str, ...] = INCOMING_CLASSES
    incoming_class_frequencies: tuple[float, ...] = INCOMING_CLASS_FREQUENCIES
    damage_column: GeometryColumn = DAMAGE_COLUMN
    seen_rate: float = SEEN_RATE
    privileged_critic: bool = False
    privileged_hidden: int = 64
    privileged_stop_gradient: bool = False
    state_critic: bool = False
    state_critic_width: int = 256
    state_critic_team_size: int = 4
    state_critic_fields: int = 13  # the default game's field slots (lean.game.field_slots)
    state_critic_trunk_features: bool = False
    opponent_win_rate_critic: bool = False
    game_token: str = "cross"
    globals_in_ships: bool = False
    temporal: bool = True
    angle_column: bool = False
    enemy_action_head: bool = False
    horizon_fate: bool = False
    horizon_incoming: bool = False
    horizon_shield: bool = False
    kind: str = "attention"
    slot_enemies: int = 4
    slot_friends: int = 3
    slot_fields: int = 5
    ship_attention_nearest: tuple[int, int] | None = None
    aggression_input: bool = False
    aggression_level_inputs: int = 0

    def __post_init__(self) -> None:
        """Refuses angle_column with a next_state_columns that already has a column of
        ANGLE_COLUMN's name (the switch adds it: motion_columns), and a negative
        ship_attention_nearest count, and aggression_input or aggression_level_inputs with a
        feed-forward kind, both at once, or a negative column count;
        ship_attention_nearest is held as a tuple of ints."""
        if (self.aggression_input or self.aggression_level_inputs) and self.kind != "attention":
            raise ValueError(f"aggression_input needs the attention trunk, not kind {self.kind!r}")
        if self.aggression_input and self.aggression_level_inputs:
            raise ValueError("aggression_input and aggression_level_inputs exclude each other")
        if self.aggression_level_inputs < 0:
            raise ValueError("aggression_level_inputs must be >= 0")
        if self.ship_attention_nearest is not None:
            allies, enemies = (int(count) for count in self.ship_attention_nearest)
            if allies < 0 or enemies < 0:
                raise ValueError(
                    f"ship_attention_nearest counts must be >= 0, not {self.ship_attention_nearest}"
                )
            self.ship_attention_nearest = (allies, enemies)
        names = [column.name for column in self.next_state_columns]
        if self.angle_column and ANGLE_COLUMN.name in names:
            raise ValueError(
                f"angle_column adds the {ANGLE_COLUMN.name!r} column: next_state_columns "
                "must not list it too"
            )

    def __setstate__(self, state: dict) -> None:
        """A pickled config (a checkpoint's model_config): the fields it lacks take
        CHECKPOINT_ABSENT's value, the one its run was built with, not the current default."""
        self.__dict__.update({**CHECKPOINT_ABSENT, **state})

    @property
    def carry_blocks(self) -> int:
        """The carry's leading size: one per temporal sublayer (`blocks`, or 0 without
        temporal sublayers or with a feed-forward kind)."""
        return self.blocks if self.temporal and self.kind == "attention" else 0

    @property
    def sublayers_per_block(self) -> int:
        """Residual sublayers in one block: the temporal one (when `temporal`) and the spatial."""
        return int(self.temporal) + self.spatial_per_block

    @property
    def game_token_in_trunk(self) -> bool:
        """Whether the trunk's tokens start with a game token (a query with temporal state):
        game_token "full" or "register"."""
        return self.game_token in ("full", "register")

    @property
    def critic_record(self) -> str | None:
        """The record the critic reads besides the observation (Policy.step's and sequence's
        `privileged`): "privileged" (lean.model.privileged.privileged_record), "state"
        (lean.model.state_critic.state_critic_record) or None."""
        if self.privileged_critic:
            return "privileged"
        if self.state_critic:
            return "state"
        return None

    @classmethod
    def for_arena(cls, arena_radius: float, **fields) -> ModelConfig:
        """The config for a game with this arena radius (metres): rotary_reach
        ROTARY_REACH_ARENA_RADII x arena_radius; the other fields their defaults or `fields`."""
        return cls(rotary_reach=ROTARY_REACH_ARENA_RADII * arena_radius, **fields)

    @property
    def state_width(self) -> int:
        """The recurrent branch's width: recurrent_width, or width when it is None."""
        return self.width if self.recurrent_width is None else self.recurrent_width

    @property
    def rotary_periods(self) -> tuple[float, ...]:
        """The rotary bands' periods in metres, finest first: up to the first above rotary_reach."""
        periods = [self.rotary_finest]
        while periods[-1] <= self.rotary_reach:
            periods.append(periods[-1] * self.rotary_ratio)
        return tuple(periods)

    @property
    def ring_periods(self) -> tuple[float, ...]:
        """The body frame's band periods in metres, finest first: ring_bands periods from
        rotary_finest to the coarsest rotary period at a constant ratio (the coarsest alone
        when ring_bands is 1)."""
        finest, coarsest = self.rotary_finest, self.rotary_periods[-1]
        if self.ring_bands == 1:
            return (coarsest,)
        ratio = (coarsest / finest) ** (1.0 / (self.ring_bands - 1))
        return tuple(finest * ratio**band for band in range(self.ring_bands))

    @property
    def rotary_pairs(self) -> int:
        """Rotated dimension pairs in each attention head: two axes per band, then heading;
        with body_frame, half the ring's directions per band."""
        if self.body_frame:
            return self.ring_bands * (self.ring_directions // 2)
        return 2 * len(self.rotary_periods) + len(self.heading_harmonics)

    @property
    def offset_span(self) -> float:
        """The position offset's range in metres: the position code's coarsest period."""
        return (
            self.colour_period if self.position_code == "v2_codes" else max(self.position_periods)
        )

    @property
    def value_levels(self) -> int:
        """The critic's levels."""
        return len(self.value_level_names)

    @property
    def motion_columns(self) -> tuple[NextStateColumn, ...]:
        """The next-state head's columns at one horizon, the ones every reader uses: the
        next_state_columns field as given, then ANGLE_COLUMN with angle_column."""
        return self.next_state_columns + ((ANGLE_COLUMN,) if self.angle_column else ())

    @property
    def next_state_size(self) -> int:
        """NEXT_STATE in the contract: the next-state head's columns (motion_columns)."""
        return len(self.motion_columns)

    @property
    def longer_horizons(self) -> tuple[int, ...]:
        """The next-state horizons beyond one tick."""
        return tuple(horizon for horizon in self.next_state_horizons if horizon != 1)

    @property
    def next_state_head_columns(self) -> tuple[NextStateColumn, ...]:
        """The next-state head's columns: motion_columns at each horizon, horizon by
        horizon."""
        return tuple(
            column.at(horizon)
            for horizon in self.next_state_horizons
            for column in self.motion_columns
        )

    @property
    def next_state_step_record_size(self) -> int:
        """next_state_target's columns: the next-state columns one tick ahead,
        INCOMING_COLUMNS, then the seen head's label, then (enemy_action_head) the joint
        action the ship chose on the tick."""
        return self.next_state_size + len(INCOMING_COLUMNS) + 1 + self.enemy_action_head

    @property
    def horizon_events(self) -> bool:
        """Whether the learner records each longer horizon's events (HORIZON_EVENT_COLUMNS
        and their rows): a head that reads them is on (horizon_fate or horizon_incoming)."""
        return self.horizon_fate or self.horizon_incoming

    @property
    def horizon_extra_columns(self) -> tuple[str, ...]:
        """The learner's record's columns per longer horizon after the next-state columns:
        "shield" (horizon_shield), then HORIZON_EVENT_COLUMNS (horizon_events)."""
        shield = ("shield",) if self.horizon_shield else ()
        return shield + (HORIZON_EVENT_COLUMNS if self.horizon_events else ())

    @property
    def horizon_extra_start(self) -> int:
        """The learner's record's first column after the longer horizons' next-state columns."""
        return self.next_state_step_record_size + self.next_state_size * len(self.longer_horizons)

    @property
    def next_state_record_size(self) -> int:
        """The learner's next-state record: next_state_target's columns, then the next-state
        columns of each longer horizon, then horizon_extra_columns of each longer horizon
        (lean.learn.rollout.HorizonTargets)."""
        return self.horizon_extra_start + len(self.horizon_extra_columns) * len(
            self.longer_horizons
        )

    @property
    def optional_heads(self) -> tuple[tuple[str, int], ...]:
        """The optional heads that are on, (name, outputs) in OPTIONAL_HEADS' order (Policy's
        `optional_heads` group; none by default)."""
        longer = len(self.longer_horizons)
        heads = {}
        if self.enemy_action_head:
            heads["enemy_action"] = contract.JOINT
        if self.horizon_fate:
            heads["fate"] = longer * len(FATE_KINDS) * len(FATE_CLASSES)
        if self.horizon_incoming:
            heads["horizon_incoming"] = longer * len(self.incoming_classes)
            heads["horizon_damage"] = longer * self.damage_column.bins
        if self.horizon_shield:
            heads["horizon_shield"] = longer * self.next_state_bins
        return tuple((name, heads[name]) for name in OPTIONAL_HEADS if name in heads)


def draw_position_offset(
    config: ModelConfig, envs: int, generator: torch.Generator | None, device
) -> Tensor:
    """A random translation per environment for the token position code, (E, 2) float32 metres.

    Uniform over a square one coarsest period wide (config.offset_span), so the phase of
    every scale is uniform and absolute positions cannot be memorised. Draw once per match.
    Drawn on `device` from `generator` (torch's default generator of the device when None, as
    inside a compiled graph).
    """
    uniform = torch.rand(envs, 2, **contract.random_keywords(generator, device))
    return (uniform - 0.5) * config.offset_span


def next_state_target(
    config: ModelConfig, state, next_state, step_out, tick_length: float, sighted: Tensor
) -> Tensor:
    """The next-state record of one step, (E, N, next_state_step_record_size) float32: the
    next-state head's one-tick targets in the columns' units, then INCOMING_COLUMNS (the
    incoming-hit and damage heads' source: the damage the ship took on the step from real
    bullets and from collisions, shield points before the shield's clamp;
    StepOut.bullet_damage and collision_damage summed over the attackers), then the seen
    head's label (`sighted` (E, N) bool: in a living enemy's
    sight after the step, lean.game.sighted_by_enemy; 1 or 0), then with
    config.enemy_action_head the joint action each ship chose on the tick (`next_state`'s
    pending action, the one the next tick applies; lean.contract.join_action, 0 to 41).

    `state` and `next_state` are consecutive lean.contract.State objects, `step_out` the
    StepOut of the step between them, `tick_length` the game's tick in seconds. Columns, by
    name (config.motion_columns picks and orders them):
    along, across: the move against dead reckoning (the move minus the world velocity times
    the tick), in the ship's frame at the tick's start (along the nose, then to its left).
    heading: the heading's change against constant turn (minus the nose rate times the tick).
    speed, energy: the plain change of the proper speed and of the store.
    The next-state columns of rows that are dead or absent in either state, and of ticks
    where the episode ended, must be masked by the caller; the incoming columns are defined
    for every row alive at the step's start (the step that kills a ship is a hit), and so is
    the seen label.
    """
    change = next_state_change(config, motion_before(state), motion_after(next_state), tick_length)
    incoming = (step_out.bullet_damage.sum(1), step_out.collision_damage.sum(1))
    labels = list(incoming) + [sighted.to(state.x.dtype)]
    if config.enemy_action_head:
        labels.append(contract.join_action(next_state.pending).to(state.x.dtype))
    return torch.cat([change, torch.stack(labels, -1)], -1).float()


# A ship's motion after a step (motion_after) and at a tick's start (motion_before: the same
# columns, then the world velocity and the nose rate): what motion_changes reads.
MOTION_AFTER = (
    "x",
    "y",
    "heading_cos",
    "heading_sin",
    "speed",
    "energy",
    "angle",
    "shield",
)
MOTION_BEFORE = MOTION_AFTER + ("velocity_x", "velocity_y", "nose_rate")


def motion_before(state) -> Tensor:
    """(E, N, len(MOTION_BEFORE)) float32 of a lean.contract.State."""
    inverse_index = torch.exp(-state.log_index)  # the world velocity is the stored one over n
    return torch.stack(
        [
            *(getattr(state, name) for name in MOTION_AFTER),
            state.velocity_x * inverse_index,
            state.velocity_y * inverse_index,
            state.nose_rate,
        ],
        -1,
    )


def motion_after(state) -> Tensor:
    """(E, N, len(MOTION_AFTER)) float32 of a lean.contract.State."""
    return torch.stack([getattr(state, name) for name in MOTION_AFTER], -1)


def motion_changes(before: Tensor, after: Tensor, seconds: float) -> dict[str, Tensor]:
    """Every change a head predicts, by column name, each (...) in the column's units, of
    ships whose motion was `before` (..., len(MOTION_BEFORE)) and is `after` (...,
    len(MOTION_AFTER)) `seconds` later: next_state_target's columns, "angle" (the angle of
    attack's change, wrapped into (-pi, pi]; ANGLE_COLUMN) and "shield" (the shield's plain
    change; SHIELD_COLUMN)."""
    x, y, cos, sin, speed, energy, angle, shield, velocity_x, velocity_y, nose_rate = before.unbind(
        -1
    )
    next_x, next_y, next_cos, next_sin, next_speed, next_energy, next_angle, next_shield = (
        after.unbind(-1)
    )
    drift_x = next_x - x - velocity_x * seconds
    drift_y = next_y - y - velocity_y * seconds
    turned = torch.atan2(cos * next_sin - sin * next_cos, cos * next_cos + sin * next_sin)
    # The turn against constant turn, wrapped into (-pi, pi] (a long horizon's can pass +-pi).
    heading = turned - nose_rate * seconds
    pitched = next_angle - angle
    return {
        "along": cos * drift_x + sin * drift_y,
        "across": cos * drift_y - sin * drift_x,
        "heading": torch.atan2(torch.sin(heading), torch.cos(heading)),
        "speed": next_speed - speed,
        "energy": next_energy - energy,
        "angle": torch.atan2(torch.sin(pitched), torch.cos(pitched)),
        "shield": next_shield - shield,
    }


def next_state_change(config: ModelConfig, before: Tensor, after: Tensor, seconds: float) -> Tensor:
    """The next-state columns, (..., NEXT_STATE) in the columns' units, of ships whose motion
    was `before` (..., len(MOTION_BEFORE)) and is `after` (..., len(MOTION_AFTER)) `seconds`
    later (next_state_target's columns: one tick apart there, a horizon's ticks apart for the
    longer horizons; motion_changes)."""
    columns = motion_changes(before, after, seconds)
    return torch.stack([columns[column.name] for column in config.motion_columns], -1)


def next_state_knees(config: ModelConfig, device=None) -> Tensor:
    """The next-state head columns' knees, (HORIZONS x NEXT_STATE,) float32 in target units
    (0 linear)."""
    return torch.tensor(
        [column.knee for column in config.next_state_head_columns],
        dtype=torch.float32,
        device=device,
    )


def next_state_centres(config: ModelConfig, device=None) -> Tensor:
    """The next-state bins' centres, (HORIZONS x NEXT_STATE, BINS) float32, in each head
    column's bin space: the column's measured range plus the buffer columns at each end
    (lean.model.value.buffered_centres)."""
    columns = config.next_state_head_columns
    low = torch.tensor([column.low for column in columns], dtype=torch.float32)
    high = torch.tensor([column.high for column in columns], dtype=torch.float32)
    return buffered_centres(low, high, next_state_knees(config), config.next_state_bins).to(device)


def next_state_distribution(
    config: ModelConfig, target: Tensor, centres: Tensor | None = None, knees: Tensor | None = None
) -> Tensor:
    """HL-Gauss target probabilities of the next-state head's columns: target (..., HORIZONS
    x NEXT_STATE) in target units to (..., HORIZONS x NEXT_STATE, BINS), each column in its
    own bin space. `centres`
    and `knees` the support already on the device (Policy's buffers), else built here."""
    return hl_gauss_targets(
        target,
        next_state_centres(config, target.device) if centres is None else centres,
        next_state_knees(config, target.device) if knees is None else knees,
        config.next_state_sigma,
    )


def next_state_cross_entropy(
    config: ModelConfig,
    logits: Tensor,
    target: Tensor,
    centres: Tensor | None = None,
    knees: Tensor | None = None,
) -> Tensor:
    """The next-state head's cross-entropy in nats per column, (..., HORIZONS x NEXT_STATE):
    logits (..., HORIZONS x NEXT_STATE, BINS) against the HL-Gauss distribution of target
    (..., HORIZONS x NEXT_STATE)."""
    distribution = next_state_distribution(config, target, centres, knees)
    return -(distribution * torch.log_softmax(logits.float(), -1)).sum(-1)


def rotate(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the first 2 * pairs dimensions of each head, pairing dimension i with i + pairs.

    tensor: (..., head_width); cos, sin: (..., pairs), broadcast against the tensor's
    leading axes. Dimensions past 2 * pairs pass through unchanged.
    """
    pairs = cos.shape[-1]
    first, second, rest = (
        tensor[..., :pairs],
        tensor[..., pairs : 2 * pairs],
        tensor[..., 2 * pairs :],
    )
    return torch.cat([first * cos - second * sin, first * sin + second * cos, rest], dim=-1)


def to_world(tensor: Tensor, frame: Frame, bands: int) -> Tensor:
    """Apply each token's pose to its head dimensions: the ring turned by the heading step,
    then the pairs rotated by the position phases. tensor (..., head_width); the frame's
    fields broadcast against its leading axes; `bands` the ring's bands."""
    half = frame.cos.shape[-1] // bands
    return rotate(ring_turn(tensor, frame.step, frame.isotropic, bands, half), frame.cos, frame.sin)


def to_body(tensor: Tensor, frame: Frame, bands: int) -> Tensor:
    """The inverse of to_world: the pairs rotated back by the position phases, then the ring
    turned back by the heading step."""
    half = frame.cos.shape[-1] // bands
    return ring_turn(
        rotate(tensor, frame.cos, -frame.sin), -frame.step, frame.isotropic, bands, half
    )


class KindProjection(nn.Module):
    """One token kind's first projection: gelu(norm(W x + b)), to 2 * width (v2).

    With `categories` > 0 the token also reads one category index (the ship's pending
    action): a learned row per category added to W x + b. This is a one-hot input's
    function (the row is that input's column of W) without building the one-hot: one gather
    in place of a 42-wide one-hot and 42 more input columns. The index `categories` means
    none (enemies, dead and absent slots): a zero row never trained (padding_idx), as an
    all-zero one-hot. The rows start as the one-hot columns of the Linear would (uniform
    within 1/sqrt(fan_in), the fan-in counting the categories).
    """

    def __init__(self, inputs: int, config: ModelConfig, categories: int = 0):
        super().__init__()
        self.first = nn.Linear(inputs, 2 * config.width)
        self.norm = nn.RMSNorm(2 * config.width, eps=config.norm_epsilon)
        self.category = None
        if categories:
            self.category = nn.Embedding(categories + 1, 2 * config.width, padding_idx=categories)
            bound = 1.0 / math.sqrt(inputs + categories)
            with torch.no_grad():
                self.category.weight.uniform_(-bound, bound)
                self.category.weight[categories].zero_()

    def forward(self, tokens: Tensor, category: Tensor | None = None) -> Tensor:
        projected = self.first(tokens)
        if self.category is not None:
            projected = projected + self.category(category).to(projected.dtype)
        return F.gelu(self.norm(projected))


class Encoder(nn.Module):
    """v2's Encoder without zones: a first projection per kind (ship, game, field), one
    shared Linear(2 width, width) and norm; the fields then go to the map memory width
    through a Linear without bias and a norm.

    By ModelConfig.game_token: "full", the game token is the first trunk token; "cross", it
    is the first map memory row (encoded as a field is); "none", there is no game
    projection; "register", the game token's first projection is a learned constant
    (`register_input`, gelu of it in place of gelu(norm(W x + b))), the first trunk token."""

    def __init__(self, ship_inputs: int, game_inputs: int, field_inputs: int, config: ModelConfig):
        super().__init__()
        self.game_token = config.game_token
        self.ship = KindProjection(ship_inputs, config, categories=contract.JOINT)
        self.game = (
            KindProjection(game_inputs, config) if config.game_token in ("full", "cross") else None
        )
        # The register's first projection: a learned constant, N(0, 1) as a normed
        # projection's output is at the start.
        self.register_input = (
            nn.Parameter(torch.randn(2 * config.width)) if config.game_token == "register" else None
        )
        self.field = KindProjection(field_inputs, config)
        self.shared = nn.Linear(2 * config.width, config.width)
        self.shared_norm = nn.RMSNorm(config.width, eps=config.norm_epsilon)
        self.map_memory = nn.Linear(config.width, config.map_width, bias=False)
        self.map_memory_norm = nn.RMSNorm(config.map_width, eps=config.norm_epsilon)

    def forward(
        self, ship: Tensor, pending: Tensor, game: Tensor, field: Tensor, ship_term=None
    ) -> tuple[Tensor, Tensor]:
        """ship (..., N, ship_inputs), pending (..., N) long (0 .. actions, `actions` for none),
        game (..., G, game_inputs) (G 1, or the packed games), field (..., F, field_inputs) to
        the trunk tokens (..., G + N, width), games first, and the map memory (..., F,
        map_width). With game_token "cross" the memory is (..., G + F, map_width), games
        first, and the tokens (..., N, width); "none": tokens (..., N, width); "register":
        tokens (..., G + N, width), a register per game first (`game`'s values are not read in
        either). `ship_term` (..., N, 2 width), when given, is added to the ships' first
        projection (an input that enters past it: the aggression dial's)."""
        ships = self.ship(ship, pending)
        if ship_term is not None:
            ships = ships + ship_term.to(ships.dtype)
        fields = self.field(field)
        if self.game_token == "full":
            first = [self.game(game), ships]
        elif self.game_token == "register":
            register = F.gelu(self.register_input).to(ships.dtype)
            games = game.shape[-2]
            first = [register.expand(ships.shape[:-2] + (games, register.shape[-1])), ships]
        else:
            first = [ships]
        if self.game_token == "cross":
            fields = torch.cat([self.game(game), fields], -2)
        tokens = self.shared_norm(self.shared(torch.cat(first, -2)))
        memory = self.map_memory_norm(self.map_memory(self.shared_norm(self.shared(fields))))
        return tokens, memory


class Spatial(nn.Module):
    """Spatial sublayer (v2's SpatialBlock): pre-norm rotary attention of the trunk tokens
    over themselves and the map memory in one softmax, an element-wise output gate, then a
    pre-norm gated MLP of 4 x width. No biases.

    The gate (Qiu et al. 2025, position G1): each head's attention output times
    sigmoid(W x), x the normed query token, before the output projection. W is extra output
    columns of the query projection with no bias, so it starts as the query projection does
    (centred on 0.5), as the released code does (docs/rewrite/rotary-and-gate-check.md).
    The map memory has its own norm and key/value projection; it is never a query.

    Initialisation: recurrentgemma's rule, as the temporal sublayer's
    (docs/rewrite/literature-model-choices.md section 3): the input projections (query,
    key, value and gate; the map's key and value; the MLP's gate and up rows) N(0,
    1/fan_in); the output projection and the MLP's down projection N(0, s/fan_in), s = 2 /
    residual_layers.
    """

    def __init__(self, config: ModelConfig, residual_layers: int):
        super().__init__()
        width, hidden = config.width, config.mlp_ratio * config.width
        self.heads = config.heads
        self.rotate_values = config.rotate_values
        self.ring_bands = config.ring_bands if config.body_frame else 0
        self.attention_norm = nn.RMSNorm(width, eps=config.norm_epsilon)
        self.query_key_value_gate = nn.Linear(width, 4 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.map_norm = nn.RMSNorm(config.map_width, eps=config.norm_epsilon)
        self.map_key_value = nn.Linear(config.map_width, 2 * width, bias=False)
        self.mlp_norm = nn.RMSNorm(width, eps=config.norm_epsilon)
        self.mlp_input = nn.Linear(width, 2 * hidden, bias=False)  # gate rows, then up rows
        self.mlp_output = nn.Linear(hidden, width, bias=False)
        self.key_scale = (
            nn.Parameter(torch.ones(config.heads)) if config.attention_scales_with_keys else None
        )

        final_scale = 2.0 / residual_layers
        with torch.no_grad():
            for layer in (self.query_key_value_gate, self.map_key_value, self.mlp_input):
                layer.weight.normal_(0.0, math.sqrt(1.0 / layer.in_features))
            self.output.weight.normal_(0.0, math.sqrt(final_scale / width))
            self.mlp_output.weight.normal_(0.0, math.sqrt(final_scale / hidden))

    def forward(
        self,
        tokens: Tensor,
        memory: Tensor,
        key_mask: Tensor,
        rotary: tuple[Tensor, ...],
        log_keys: Tensor | None = None,
    ) -> Tensor:
        """tokens (B, M, width); memory (B, F, map_width); key_mask (B, 1, 1, M + F) float,
        or (B, 1, M, M + F) per query (packed games, ship_attention_nearest),
        0 where a key may be attended and -inf elsewhere; rotary: cos and sin of the tokens (B, M,
        1, 1,
        pairs) and of the memory (B, F, 1, 1, pairs); with body_frame the tokens' Frame and
        the memory's; log_keys (B, 1, 1, 1): ln of the keys that may be attended (read with
        attention_scales_with_keys; (B, 1, M, 1) with a per-query key_mask). Returns (B, M,
        width)."""
        batch, count, width = tokens.shape
        head_width = width // self.heads
        # (B, M, [query, key, value, gate], heads, head_width): one rotation for every part
        # that takes the token's angles, one for the memory's keys (and values).
        projected = self.query_key_value_gate(self.attention_norm(tokens)).view(
            batch, count, 4, self.heads, head_width
        )
        memory = self.map_key_value(self.map_norm(memory)).view(
            batch, memory.shape[1], 2, self.heads, head_width
        )
        rotated = 3 if self.rotate_values else 2
        kept = rotated - 1  # the memory's key, and its value with rotate_values
        if not self.ring_bands:
            token_cos, token_sin, memory_cos, memory_sin = rotary
            posed = rotate(projected[:, :, :rotated], token_cos, token_sin)
            posed_memory = rotate(memory[:, :, :kept], memory_cos, memory_sin)
        else:
            token_frame, memory_frame = rotary
            posed = to_world(projected[:, :, :rotated], token_frame, self.ring_bands)
            posed_memory = to_world(memory[:, :, :kept], memory_frame, self.ring_bands)
        projected = torch.cat([posed, projected[:, :, rotated:]], 2)
        memory = torch.cat([posed_memory, memory[:, :, kept:]], 2)
        query, key, value, gate = projected.unbind(2)
        key = torch.cat([key, memory[:, :, 0]], 1).transpose(1, 2)
        value = torch.cat([value, memory[:, :, 1]], 1).transpose(1, 2)
        query = query.transpose(1, 2)
        if self.key_scale is not None:
            # Scaling the query scales its logits: (heads, 1, 1) x (B, 1, 1, 1).
            query = query * (self.key_scale[:, None, None] * log_keys)
        attended = F.scaled_dot_product_attention(
            *autocast_inputs(query, key, value, key_mask)
        ).transpose(1, 2)
        if self.rotate_values and not self.ring_bands:  # back from the keys' frames to the query's
            attended = rotate(attended, token_cos[:, :, 0], -token_sin[:, :, 0])
        elif self.rotate_values:  # from the world frame to the query's body frame
            frame = Frame(*(part[:, :, 0] for part in token_frame))
            attended = to_body(attended, frame, self.ring_bands)
        attended = attended * torch.sigmoid(gate)
        tokens = tokens + self.output(attended.reshape(batch, count, width))
        gate, up = self.mlp_input(self.mlp_norm(tokens)).chunk(2, -1)
        return tokens + self.mlp_output(F.gelu(gate) * up)


def autocast_inputs(*tensors: Tensor) -> tuple[Tensor, ...]:
    """The tensors in autocast's dtype while autocast is on (else as they are): the casts
    autocast gives scaled_dot_product_attention, made explicit because under torch.func.vmap
    (the league's batched networks, lean.learn.rollout.league_networks) autocast does not
    cast the attention's inputs and the attention ran in float32 (queue item 29). Outside vmap
    the same values autocast would pass."""
    device = tensors[0].device.type
    if not torch.is_autocast_enabled(device):
        return tensors
    dtype = torch.get_autocast_dtype(device)
    return tuple(tensor.to(dtype) for tensor in tensors)


class HeadGroup(nn.Module):
    """v2's HeadGroup: MLP heads reading the same token, each last(gelu(norm(first x))), the
    first projections one matrix. Initialisation: each head's block of `first` orthogonal with
    gain sqrt 2 (v2), each `last` orthogonal with gain 0.01 (near-uniform categoricals:
    docs/rewrite/literature-model-choices.md section 3), biases zero (the caller may set a
    last layer's bias)."""

    def __init__(self, inputs: int, hidden: int, outputs: tuple[int, ...], config: ModelConfig):
        super().__init__()
        self.hidden = hidden
        self.first = nn.Linear(inputs, hidden * len(outputs))
        self.norms = nn.ModuleList(nn.RMSNorm(hidden, eps=config.norm_epsilon) for _ in outputs)
        self.lasts = nn.ModuleList(nn.Linear(hidden, size) for size in outputs)
        with torch.no_grad():
            for block in self.first.weight.split(hidden):
                nn.init.orthogonal_(block, math.sqrt(2.0))
            self.first.bias.zero_()
            for last in self.lasts:
                nn.init.orthogonal_(last.weight, 0.01)
                last.bias.zero_()

    def forward(self, inputs: Tensor) -> list[Tensor]:
        parts = self.first(inputs).split(self.hidden, -1)
        return [
            last(F.gelu(norm(part)))
            for part, norm, last in zip(parts, self.norms, self.lasts, strict=True)
        ]

    def head(self, index: int, inputs: Tensor) -> Tensor:
        """Head `index` alone on `inputs`: its rows of the first projection, its norm and its
        last layer (forward's output `index` when every head reads `inputs`)."""
        rows = slice(index * self.hidden, (index + 1) * self.hidden)
        part = F.linear(inputs, self.first.weight[rows], self.first.bias[rows])
        return self.lasts[index](F.gelu(self.norms[index](part)))


class Block(nn.Module):
    """One temporal sublayer, then `spatial_per_block` spatial sublayers (v2's temporal_first);
    with ModelConfig.temporal False the spatial sublayers only (`temporal` None). Every
    sublayer is one residual block of recurrentgemma's depth scale."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        residual_layers = config.blocks * config.sublayers_per_block
        self.temporal = Temporal(config, residual_layers) if config.temporal else None
        self.spatial = nn.ModuleList(
            Spatial(config, residual_layers) for _ in range(config.spatial_per_block)
        )


class Policy(nn.Module):
    """The policy and critic for one team's view (lean/CONTRACT.md).

    Inputs are lean.contract's (SHIP_FEATURES, GLOBAL_FEATURES, FIELD_FEATURES). The carry
    is (blocks, E, 1 + N, 4, state_width) float32: token 0 is the game token (zero and
    unused when ModelConfig.game_token is "cross" or "none"), token 1 + n ship slot n; per
    token row 0 is the recurrent state (RG-LRU or GRU) and rows 1..3 the convolution's last
    three inputs, oldest first. Field slots have no carry. With ModelConfig.temporal False the
    carry has no blocks (carry_blocks 0) and is never read.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.kind not in MODEL_KINDS:
            raise ValueError(f"kind {config.kind!r} is not one of {MODEL_KINDS}")
        attention = config.kind == "attention"
        if attention and config.width % config.heads != 0:
            raise ValueError("width must be a multiple of heads")
        if attention and 2 * config.rotary_pairs > config.width // config.heads:
            raise ValueError("the rotary pairs do not fit in one attention head")
        horizons = config.next_state_horizons
        if not horizons or horizons[0] < 1 or list(horizons) != sorted(set(horizons)):
            raise ValueError(f"next_state_horizons {horizons} are not rising ticks from 1 up")
        if config.privileged_critic and config.state_critic:
            raise ValueError("privileged_critic and state_critic are alternatives")
        if config.opponent_win_rate_critic and config.state_critic:
            raise ValueError("opponent_win_rate_critic and state_critic are alternatives")
        if config.state_critic_trunk_features and not config.state_critic:
            raise ValueError("state_critic_trunk_features needs state_critic")
        if config.blocks < 1 or (attention and config.sublayers_per_block < 1):
            raise ValueError("the trunk needs at least one block of at least one sublayer")
        horizon_heads = [
            name
            for name in ("horizon_fate", "horizon_incoming", "horizon_shield")
            if getattr(config, name)
        ]
        if horizon_heads and not config.longer_horizons:
            raise ValueError(
                f"{', '.join(horizon_heads)}: no horizon beyond one tick in next_state_horizons "
                f"{horizons}"
            )
        self.config = config
        if attention:
            if config.body_frame and (config.ring_directions < 2 or config.ring_directions % 2):
                raise ValueError("ring_directions must be even")
            self.position_code = make_position_code(config)
            self.rotary = BodyFrame(config) if config.body_frame else Rotary(config)
            if config.game_token not in GAME_TOKEN_MODES:
                raise ValueError(
                    f"game_token {config.game_token!r} is not one of {GAME_TOKEN_MODES}"
                )
            code = self.position_code.features
            ship_globals = contract.GLOBAL_FEATURES if config.globals_in_ships else 0
            self.encoder = Encoder(
                contract.SHIP_FEATURES + FOG_FEATURES + code + ship_globals,
                contract.GLOBAL_FEATURES + code,
                contract.FIELD_FEATURES + code,
                config,
            )
            self.blocks = nn.ModuleList(Block(config) for _ in range(config.blocks))
        else:
            # A feed-forward baseline (lean.model.feedforward): one network per ship on its
            # ego-centric input; no attention blocks (an empty list, so readers of the blocks
            # find none).
            self.trunk = SlotTrunk(config)
            self.blocks = nn.ModuleList()
        self.heads = HeadGroup(
            config.width,
            config.head_hidden,
            (contract.JOINT, config.value_levels * config.value_bins),
            config,
        )
        # The learner's auxiliary heads, one group: next state (a categorical per column), hit
        # (the shooter's), incoming hit and damage (the target's), seen (in an enemy's sight).
        auxiliary = (
            len(config.next_state_head_columns) * config.next_state_bins,
            config.hit_classes,
            len(config.incoming_classes),
            config.damage_column.bins,
            2,
        )
        self.auxiliary_heads = HeadGroup(config.width, config.head_hidden, auxiliary, config)
        # The privileged critic's encoder: absent (no parameters) unless the option is on.
        self.privileged_encoder = (
            PrivilegedEncoder(config.privileged_hidden, config.width)
            if config.privileged_critic
            else None
        )
        # The state critic: absent (no parameters) unless the option is on.
        self.state_critic = (
            StateCritic(
                config.state_critic_width,
                config.value_levels * config.value_bins,
                config.state_critic_team_size,
                config.state_critic_fields,
                config.width if config.state_critic_trunk_features else 0,
            )
            if config.state_critic
            else None
        )
        # The opponent-win-rate critic's encoder: absent (no parameters) unless the option is on.
        self.opponent_win_rate_encoder = (
            OpponentWinRateEncoder(config.width) if config.opponent_win_rate_critic else None
        )
        # The aggression dial's input (ModelConfig.aggression_input): absent (no parameters)
        # unless the option is on.
        # The weights per level (aggression_level_inputs) likewise, under their own name.
        self.aggression_encoder = None
        self.aggression_level_encoder = None
        if config.aggression_input:
            self.aggression_encoder = nn.Linear(1, 2 * config.width, bias=False)
            with torch.no_grad():
                self.aggression_encoder.weight.zero_()
            self.register_buffer("log_aggression", torch.zeros(()), persistent=False)
        elif config.aggression_level_inputs:
            columns = config.aggression_level_inputs
            self.aggression_level_encoder = nn.Linear(columns, 2 * config.width, bias=False)
            with torch.no_grad():
                self.aggression_level_encoder.weight.zero_()
            self.register_buffer("log_aggression", torch.zeros(columns), persistent=False)
        # The optional heads (ModelConfig.optional_heads: the enemy's action, and per longer
        # horizon the fate, the incoming hit, its damage and the shield's change), their own
        # group: absent (no parameters) unless one is on. Made last, so the modules above
        # start from the same draws with or without it.
        self.optional_heads = (
            HeadGroup(
                config.width,
                config.head_hidden,
                tuple(size for _, size in config.optional_heads),
                config,
            )
            if config.optional_heads
            else None
        )
        # The supports on the device, built once (a table made inside a compiled graph is a
        # host-to-device copy at every call); not in the state dict.
        families = {"damage": (config.damage_column,)}
        if config.horizon_incoming:
            families["horizon_damage"] = horizon_damage_columns(config)
        for family, columns in families.items():
            for part, table in zip(SupportTable._fields, support_table(columns), strict=True):
                self.register_buffer(f"{family}_{part}", table, persistent=False)
        self.register_buffer("next_state_centres", next_state_centres(config), persistent=False)
        self.register_buffer("next_state_knees", next_state_knees(config), persistent=False)
        shares = torch.tensor(config.incoming_class_frequencies, dtype=torch.float32)
        # The incoming-hit head's base rate (its initial biases; the diagnostics' baseline).
        self.register_buffer(
            "incoming_log_prior", torch.log(shares / shares.sum()), persistent=False
        )
        # The seen head's base rate (its initial biases; the diagnostics' baseline).
        rate = torch.tensor([1.0 - config.seen_rate, config.seen_rate], dtype=torch.float64)
        self.register_buffer("seen_log_prior", torch.log(rate).float(), persistent=False)
        # The optional heads' supports and base rates, each only with its head.
        if config.horizon_fate:
            self.register_buffer("fate_log_prior", torch.log(fate_shares(config)), persistent=False)
        if config.horizon_incoming:
            self.register_buffer(
                "horizon_incoming_log_prior",
                torch.log(horizon_incoming_shares(config)),
                persistent=False,
            )
            priors = [column_log_prior(column) for column in horizon_damage_columns(config)]
            self.register_buffer(
                "horizon_damage_log_prior",
                stacked_priors(priors, config.damage_column.bins),
                persistent=False,
            )
        if config.horizon_shield:
            columns = horizon_shield_columns(config)
            priors = [
                log_prior(
                    f"next_state/{column.name}",
                    config.next_state_bins,
                    column.low,
                    column.high,
                    column.knee,
                )
                for column in columns
            ]
            self.register_buffer(
                "horizon_shield_log_prior",
                stacked_priors(priors, config.next_state_bins),
                persistent=False,
            )
            knees = torch.tensor([column.knee for column in columns], dtype=torch.float32)
            centres = buffered_centres(
                torch.tensor([column.low for column in columns], dtype=torch.float32),
                torch.tensor([column.high for column in columns], dtype=torch.float32),
                knees,
                config.next_state_bins,
            )
            self.register_buffer("horizon_shield_centres", centres, persistent=False)
            self.register_buffer("horizon_shield_knees", knees, persistent=False)
        self.initialise_priors()

    def initialise_priors(self) -> None:
        """Every categorical head's output bias at the log of its target's measured marginal
        (Lin et al. 2017's prior bias; lean.model.priors), the last weights staying small
        (orthogonal, gain 0.01): the next-state columns and the damage; the hit, incoming-hit
        and seen heads at their measured class shares. A next-state column of a longer
        horizon without its own record takes its one-tick column's prior: its support is the
        one-tick support scaled by the horizon's measured range (NextStateColumn.at), so the
        one-tick marginal in bin space is its marginal if the change scales with its range. A
        support without a recorded marginal keeps the bias 0 (uniform). The policy head keeps
        bias 0 (the PPO practice: a near-uniform policy, Andrychowicz et al. 2021).

        The critic's levels keep bias 0 (uniform, author 2026-11-29): a head's prior should be
        the marginal of the targets it trains on, and a level's targets are bootstrapped
        lambda-returns, not the finished-game returns the calibration measured. A fresh critic
        predicts one distribution everywhere, so the first targets land near its own mean; the
        outcome level's measured marginal (mass near +-10, little near its mean +0.97) started
        arm 3's BC at 8.6 nats against uniform's ln 63 = 4.14. Uniform (maximum entropy) is the
        principled start for a bootstrapped target whose marginal cannot be known before
        training."""
        config = self.config
        with torch.no_grad():
            next_bias = self.auxiliary_heads.lasts[0].bias.view(
                len(config.next_state_head_columns), config.next_state_bins
            )
            size = config.next_state_size
            for index, column in enumerate(config.next_state_head_columns):
                prior = None
                for candidate in (column, config.motion_columns[index % size]):
                    prior = log_prior(
                        f"next_state/{candidate.name}",
                        config.next_state_bins,
                        candidate.low,
                        candidate.high,
                        candidate.knee,
                    )
                    if prior is not None:
                        break
                if prior is not None:
                    next_bias[index].copy_(prior)
            shares = torch.tensor(config.hit_class_frequencies, dtype=torch.float32)
            self.auxiliary_heads.lasts[1].bias.copy_(torch.log(shares / shares.sum()))
            self.auxiliary_heads.lasts[2].bias.copy_(self.incoming_log_prior)
            prior = column_log_prior(config.damage_column)
            if prior is not None:
                self.auxiliary_heads.lasts[3].bias.copy_(prior)
            self.auxiliary_heads.lasts[4].bias.copy_(self.seen_log_prior)
            # The optional heads: the enemy-action head keeps bias 0 (uniform over the 42
            # actions, as the policy head: an opponent's action marginal is the league's, not
            # one measurement's); the fate and horizon incoming-hit heads start at their
            # measured class shares; a horizon's damage and shield columns at their recorded
            # marginal when priors.json has one for the support, else uniform (stacked_priors).
            for index, (name, _) in enumerate(config.optional_heads):
                if name != "enemy_action":
                    prior = getattr(self, f"{name}_log_prior")
                    self.optional_heads.lasts[index].bias.copy_(prior.flatten())

    def support(self, family: str) -> SupportTable:
        """A head's SupportTable on the device: "damage", and with horizon_incoming
        "horizon_damage" (a column per longer horizon)."""
        return SupportTable(*(getattr(self, f"{family}_{part}") for part in SupportTable._fields))

    def initial_carry(self, envs: int, slots: int, device, games: int = 1) -> Tensor:
        """The zero recurrent state, (carry_blocks, envs, games + slots, 4, state_width)
        float32 (no blocks, so no elements, without temporal sublayers); `games` the game
        tokens per row (more than 1 for packed games, Packing)."""
        config = self.config
        return torch.zeros(
            config.carry_blocks, envs, games + slots, 4, config.state_width, device=device
        )

    def step(
        self,
        obs,
        carry: Tensor,
        position_offset: Tensor | None = None,
        reset: Tensor | None = None,
        privileged: Tensor | None = None,
        acting_only: bool = False,
        opponent_win_rate: Tensor | None = None,
        packing: Packing | None = None,
    ):
        """One tick.

        obs: lean.contract.Obs with fields shaped (E, ...). carry: from initial_carry or a
        previous call. position_offset: optional (E, 2) metres added to positions in the
        token code only (see draw_position_offset). reset: optional (E,) bool, zero the
        carry of those environments before this tick. privileged: optional (E, N,
        PRIVILEGED_COLUMNS), lean.model.privileged.privileged_record: the value logits then
        include the privileged encoder's term (config.privileged_critic). A privileged-critic
        policy without it raises ValueError (its value would lack the term it was trained
        with) unless `acting_only` (the caller reads the policy logits only: the value logits
        are then the trunk's alone, not a calibrated value). opponent_win_rate: optional (E,)
        probability (lean.model.opponent), the opponent-win-rate critic's input
        (config.opponent_win_rate_critic), required as `privileged` is. packing: several
        games per row (Packing; obs.globals (E, G, GLOBAL_FEATURES), reset (E, G)).
        Returns policy logits (E, N, 42), value logits (E, N, value_levels, BINS) and the new
        carry. Outputs of rows with key_mask False are meaningless and their carry is zero.
        """
        logits, value_logits, _, _, carry, *_ = self._forward(
            {name: getattr(obs, name)[None] for name in OBS_FIELDS},
            carry,
            None if reset is None else reset[None],
            None if position_offset is None else position_offset[None],
            with_auxiliary=False,
            privileged=None if privileged is None else privileged[None],
            acting_only=acting_only,
            opponent_win_rate=None if opponent_win_rate is None else opponent_win_rate[None],
            packing=packing,
        )
        return logits[0], value_logits[0], carry

    def sequence(
        self,
        obs,
        carry: Tensor,
        reset: Tensor,
        position_offset: Tensor | None = None,
        privileged: Tensor | None = None,
        acting_only: bool = False,
        opponent_win_rate: Tensor | None = None,
        packing: Packing | None = None,
    ) -> Sequence:
        """T ticks for the learner; equal to T calls of step.

        obs: Obs whose fields carry a leading T, (T, E, ...). carry: the state before tick
        0. reset: (T, E) bool, zero the carry before that tick ((T, E, G) with `packing`, one
        per game). position_offset: optional (E, 2) or (T, E, 2) metres. privileged: optional
        (T, E, N, PRIVILEGED_COLUMNS), opponent_win_rate: optional (T, E), acting_only and
        packing, as step's.
        Returns a Sequence: policy logits (T, E, N, 42), value logits (T, E, N, value_levels,
        BINS), next-state logits (T, E, N, HORIZONS x NEXT_STATE, BINS) (a categorical per
        column of ModelConfig.next_state_head_columns, over the bins of next_state_centres),
        hit logits (T, E, N,
        HIT_CLASSES) (the outcome of the bullet each ship emits on that tick), the carry
        after the last tick; the incoming-hit logits (T, E, N, incoming classes) and the damage
        logits (T, E, N, damage bins) (what hits the ship on this tick's step, and its
        damage); and the seen logits (T, E, N, 2) (in an enemy's sight after the step).
        With an optional head on (ModelConfig.optional_heads; L the longer horizons), its
        logits, else None: enemy_action (T, E, N, 42); fate (T, E, N, L, FATE_KINDS,
        FATE_CLASSES); horizon_incoming (T, E, N, L, incoming classes) and horizon_damage
        (T, E, N, L, damage bins); horizon_shield (T, E, N, L, next_state_bins).
        """
        if position_offset is not None and position_offset.dim() == 2:
            position_offset = position_offset[None]
        return self._forward(
            {name: getattr(obs, name) for name in OBS_FIELDS},
            carry,
            reset,
            position_offset,
            with_auxiliary=True,
            privileged=privileged,
            acting_only=acting_only,
            opponent_win_rate=opponent_win_rate,
            packing=packing,
        )

    @property
    def aggression_columns(self) -> int:
        """The dial's columns at the end of Obs.ship: 1 with aggression_input, K with
        aggression_level_inputs, 0 without either."""
        return 1 if self.config.aggression_input else self.config.aggression_level_inputs

    def _split_aggression(self, obs: dict) -> tuple[dict, Tensor]:
        """(the observation with Obs.ship's aggression columns taken off, ln a per row and
        column (T, E, N, C), 0 on the other team's rows) for a policy with the dial's input
        (C aggression_columns); an observation without the columns takes them from the
        `log_aggression` buffer on every own-team row."""
        ship = obs["ship"]
        columns = self.aggression_columns
        if ship.shape[-1] == contract.SHIP_FEATURES + columns:
            obs = {**obs, "ship": ship[..., :-columns]}
            log_aggression = ship[..., -columns:].float()
        elif ship.shape[-1] == contract.SHIP_FEATURES:
            log_aggression = self.log_aggression.reshape(columns).expand(*ship.shape[:-1], columns)
        else:
            raise ValueError(
                f"Obs.ship has {ship.shape[-1]} columns: {contract.SHIP_FEATURES}, or "
                f"{columns} more for the aggression dial"
            )
        own_team = obs["ship"][..., SAME_TEAM, None] > 0.5
        return obs, torch.where(own_team, log_aggression, 0.0)

    def _check_packing(self, privileged, opponent_win_rate) -> None:
        """Packed games (Packing) need no critic input beside the observation (one record per
        seat, not per game)."""
        config = self.config
        if config.critic_record is not None or config.opponent_win_rate_critic:
            raise ValueError(
                "packed games do not support the privileged, state or opponent-win-rate critics"
            )
        if privileged is not None or opponent_win_rate is not None:
            raise ValueError("packed games take no privileged or opponent_win_rate input")

    def _frames(
        self, pos: Tensor, heading: Tensor, field_pos: Tensor, games: int = 1
    ) -> tuple[Frame, Frame]:
        """The body-frame poses, the leading (T, E) flattened: the trunk tokens' (the `games`
        game tokens isotropic at the origin when they are trunk tokens, then the ships at
        their positions and headings) and the map memory's (the `games` game tokens isotropic at
        the origin with game_token "cross", then each field at its centre, heading towards the
        origin)."""
        ships = (pos, heading, torch.zeros_like(heading, dtype=torch.bool))
        fields = (
            field_pos,
            field_heading(field_pos),
            torch.zeros_like(field_pos[..., 0], dtype=torch.bool),
        )
        if self.config.game_token_in_trunk:
            ships = with_centre(*ships, games)
        if self.config.game_token == "cross":
            fields = with_centre(*fields, games)
        tokens, fields = self.rotary.frame(*ships), self.rotary.frame(*fields)
        return (
            Frame(*(part.flatten(0, 1) for part in tokens)),
            Frame(*(part.flatten(0, 1) for part in fields)),
        )

    def _forward(
        self,
        obs: dict,
        carry,
        reset,
        position_offset,
        with_auxiliary,
        privileged=None,
        acting_only=False,
        opponent_win_rate=None,
        packing=None,
    ):
        if packing is not None:
            self._check_packing(privileged, opponent_win_rate)
        if privileged is None and self.config.critic_record is not None and not acting_only:
            raise ValueError(
                "a privileged-critic or state-critic policy needs its privileged input for a "
                "value (or acting_only=True when only the policy logits are read)"
            )
        if (
            opponent_win_rate is None
            and self.opponent_win_rate_encoder is not None
            and not acting_only
        ):
            raise ValueError(
                "an opponent-win-rate-critic policy needs its opponent_win_rate input for a "
                "value (or acting_only=True when only the policy logits are read)"
            )
        ticks, envs, slots = obs["key_mask"].shape
        log_aggression = None
        if self.aggression_columns:
            obs, log_aggression = self._split_aggression(obs)
        pos, field_pos = obs["pos"], obs["field_pos"]
        if packing is not None and obs["field_mask"].shape[:-1] != obs["globals"].shape[:-1]:
            raise ValueError(
                "packed games need the field mask per game, (..., G, F) as the globals are "
                f"(..., G, features), not {tuple(obs['field_mask'].shape)}"
            )
        if self.config.kind == "attention":
            ships, new_carry = self._attention_trunk(
                obs, carry, reset, position_offset, packing, log_aggression
            )
        else:
            slot_game = None if packing is None else packing.slot_game.expand(ticks, envs, slots)
            ships, new_carry = self.trunk(obs, slot_game), []
        # The critic's own terms, added to the tokens the value head reads and nothing else.
        critic_terms = []
        if privileged is not None and self.state_critic is None:
            if self.privileged_encoder is None:
                raise ValueError("privileged inputs given to a policy without a privileged critic")
            critic_terms.append(self.privileged_encoder(pos, obs["heading"], privileged))
        if opponent_win_rate is not None:
            if self.opponent_win_rate_encoder is None:
                raise ValueError(
                    "opponent_win_rate given to a policy without an opponent-win-rate critic"
                )
            critic_terms.append(self.opponent_win_rate_encoder(opponent_win_rate))
        if self.state_critic is not None and privileged is not None:
            # The policy head reads the tokens; the value logits are the state critic's, which
            # reads the trunk only detached.
            logits = self.heads.head(0, ships)
            value_logits = self.state_critic(
                privileged,
                obs["globals"],
                obs["field"],
                field_pos,
                obs["field_mask"],
                ships.detach() if self.config.state_critic_trunk_features else None,
            )
        elif not critic_terms:
            logits, value_logits = self.heads(ships)
        else:
            # The value head reads the tokens (detached under privileged_stop_gradient) plus
            # the critic's terms; the policy head reads the tokens alone.
            valued = ships.detach() if self.config.privileged_stop_gradient else ships
            extra = sum(term.to(valued.dtype) for term in critic_terms)
            logits = self.heads.head(0, ships)
            value_logits = self.heads.head(1, valued + extra)
        value_logits = value_logits.view(
            ticks, envs, slots, self.config.value_levels, self.config.value_bins
        )
        next_state = hit_logits = incoming_logits = damage_logits = seen_logits = None
        if with_auxiliary:
            next_state, hit_logits, incoming_logits, damage_logits, seen_logits = (
                self.auxiliary_heads(ships)
            )
            next_state = next_state.view(
                ticks,
                envs,
                slots,
                len(self.config.next_state_head_columns),
                self.config.next_state_bins,
            )
        optional = {}
        if with_auxiliary and self.optional_heads is not None:
            longer = len(self.config.longer_horizons)
            names = [name for name, _ in self.config.optional_heads]
            for name, output in zip(names, self.optional_heads(ships), strict=True):
                if name != "enemy_action":  # one group of outputs per longer horizon
                    output = output.unflatten(-1, (longer, -1))
                if name == "fate":
                    output = output.unflatten(-1, (len(FATE_KINDS), len(FATE_CLASSES)))
                optional[name] = output
        return Sequence(
            logits,
            value_logits,
            next_state,
            hit_logits,
            # Without temporal sublayers the carry has no blocks: the incoming one is not read.
            torch.stack(new_carry) if new_carry else carry.new_zeros((0, *carry.shape[1:])),
            incoming_logits,
            damage_logits,
            seen_logits,
            **optional,
        )

    def _attention_trunk(
        self, obs: dict, carry, reset, position_offset, packing, log_aggression=None
    ):
        """The attention trunk on the observation's fields (and each ship's ln a with the
        dial's input, (T, E, N, aggression_columns)): the ship tokens (T, E, N, width) and
        the new carry's blocks (a list, empty without temporal sublayers)."""
        ticks, envs, slots = obs["key_mask"].shape
        pos, field_pos = obs["pos"], obs["field_pos"]
        offset = (
            pos.new_zeros(ticks, envs, 2)
            if position_offset is None
            else position_offset.expand(ticks, envs, 2)
        )
        offset = offset.unsqueeze(-2)
        # Packed games: one globals row per game (G of them), the ship slots' games.
        games = 1 if packing is None else obs["globals"].shape[-2]
        slot_game = None if packing is None else packing.slot_game.expand(ticks, envs, slots)

        # Token inputs: the features and the position code of the offset positions; the game
        # token reads the arena centre's code (the origin, offset like any token; v2's inputs.py).
        code = self.position_code
        # Fog (C10): whether the row is seen this tick and how long since it was (symlog
        # seconds); with fog off every row is visible and current.
        dtype = obs["ship"].dtype
        seen = [obs["visible"].to(dtype)[..., None], obs["since_seen"].to(dtype)[..., None]]
        ship_parts = [obs["ship"], *seen, code(pos + offset).to(dtype)]
        if self.config.globals_in_ships and packing is None:
            ship_parts.append(obs["globals"].unsqueeze(-2).expand(ticks, envs, slots, -1).to(dtype))
        elif self.config.globals_in_ships:  # each ship its own game's globals
            index = slot_game[..., None].expand(ticks, envs, slots, obs["globals"].shape[-1])
            ship_parts.append(obs["globals"].gather(-2, index).to(dtype))
        ship_in = torch.cat(ship_parts, -1)
        if packing is None:
            game_in = torch.cat(
                [obs["globals"].unsqueeze(-2), code(offset).to(obs["globals"].dtype)], -1
            )
        else:  # every packed game at the row's one arena centre
            centre = code(offset).to(obs["globals"].dtype)
            game_in = torch.cat(
                [obs["globals"], centre.expand(ticks, envs, games, centre.shape[-1])], -1
            )
        field_in = torch.cat([obs["field"], code(field_pos + offset).to(obs["field"].dtype)], -1)
        ship_term = None
        if log_aggression is not None:
            encoder = self.aggression_encoder
            if encoder is None:
                encoder = self.aggression_level_encoder
            ship_term = encoder(log_aggression.to(dtype))
        tokens, field_memory = self.encoder(ship_in, obs["pending"], game_in, field_in, ship_term)
        memory = field_memory.flatten(0, 1)

        # Rotary uses the true positions, in which the arena centre (the boundary's) is the
        # origin: only differences enter a ship-ship score. The game token sits at the centre
        # with heading 0 (the identity rotation), as a trunk token or a map memory row; a
        # field at its centre, heading towards the arena centre (so the field's terms keep the
        # arena's rotational symmetry).
        in_trunk = self.config.game_token_in_trunk
        cross = self.config.game_token == "cross"
        if self.config.body_frame:
            rotary = self._frames(pos, obs["heading"], field_pos, games)
        else:
            ship_angles = self.rotary.angles(pos, obs["heading"])
            pairs = ship_angles.shape[-1]
            game_cos = ship_angles.new_ones((ticks, envs, games, pairs))
            game_sin = ship_angles.new_zeros((ticks, envs, games, pairs))
            field_angles = self.rotary.angles(field_pos, field_heading(field_pos))
            token_cos, token_sin = ship_angles.cos(), ship_angles.sin()
            memory_cos, memory_sin = field_angles.cos(), field_angles.sin()
            if in_trunk:
                token_cos = torch.cat([game_cos, token_cos], -2)
                token_sin = torch.cat([game_sin, token_sin], -2)
            if cross:
                memory_cos = torch.cat([game_cos, memory_cos], -2)
                memory_sin = torch.cat([game_sin, memory_sin], -2)
            rotary = tuple(
                part.flatten(0, 1)[:, :, None, None, :]
                for part in (token_cos, token_sin, memory_cos, memory_sin)
            )

        # The game token (a trunk token or a map memory row) is always a key, so every query
        # has one even with no field in use. Without it ("none"), a game with no living ship
        # and no field in use has every one of its ship slots as a key, so no query is left
        # without one (those rows' outputs are meaningless, as any masked row's).
        field_mask = obs["field_mask"]  # (T, E, F); with packing (T, E, G, F), per game
        always = torch.ones_like(obs["key_mask"][..., :1])
        ship_keys = obs["key_mask"]
        if self.config.game_token == "none" and packing is None:
            any_key = ship_keys.any(-1, keepdim=True) | field_mask.any(-1, keepdim=True)
            ship_keys = ship_keys | ~any_key
        elif self.config.game_token == "none":  # per game: its own ship slots and fields
            own_game = (
                slot_game[..., None, :] == torch.arange(games, device=slot_game.device)[:, None]
            )
            any_key = (own_game & ship_keys[..., None, :]).any(-1) | field_mask.any(-1)
            ship_keys = ship_keys | ~any_key.gather(-1, slot_game)
        if packing is not None:
            always = always.expand(ticks, envs, games)
        live = torch.cat([always, obs["key_mask"]], -1) if in_trunk else obs["key_mask"]
        trunk_keys = torch.cat([always, ship_keys], -1) if in_trunk else ship_keys
        # Nearest-ship attention: each ship query's ship keys limited to itself and its
        # nearest living allies and enemies; every other query-key pair as without it.
        nearest_counts = self.config.ship_attention_nearest
        restriction = None
        if nearest_counts is not None:
            chosen = nearest_ship_keys(
                pos, obs["ship"][..., SAME_TEAM] > 0.5, obs["key_mask"], *nearest_counts, slot_game
            )
            if in_trunk:
                lead_count = always.shape[-1]
                to_games = chosen.new_ones((ticks, envs, slots, lead_count))
                from_games = chosen.new_ones((ticks, envs, lead_count, lead_count + slots))
                chosen = torch.cat([from_games, torch.cat([to_games, chosen], -1)], -2)
            restriction = chosen
        if packing is None and restriction is None:
            memory_keys = torch.cat([always, field_mask], -1) if cross else field_mask
            attendable = torch.cat([trunk_keys, memory_keys], -1).flatten(0, 1)[:, None, None, :]
        elif packing is None:
            # Per query (T E, 1, Q, K): the trunk keys as restricted, the memory keys for all.
            memory_keys = torch.cat([always, field_mask], -1) if cross else field_mask
            queries = restriction.shape[-2]
            trunk_attendable = trunk_keys[..., None, :] & restriction
            memory_attendable = memory_keys[..., None, :].expand(
                ticks, envs, queries, memory_keys.shape[-1]
            )
            attendable = torch.cat([trunk_attendable, memory_attendable], -1).flatten(0, 1)[:, None]
        else:
            # Block-diagonal per query (T E, 1, Q, K): a game's tokens attend their own game's
            # tokens, its own map memory row ("cross") and its own field slots. A game token
            # (a trunk token or a map memory row) is always a key of its own game, so every
            # query has one.
            game_index = torch.arange(games, device=slot_game.device)
            token_game = (
                torch.cat([game_index.expand(ticks, envs, games), slot_game], -1)
                if in_trunk
                else slot_game
            )
            count = token_game.shape[-1]
            same_game = token_game[..., :, None] == token_game[..., None, :]
            memory_keys = field_mask.gather(
                -2, token_game[..., None].expand(ticks, envs, count, field_mask.shape[-1])
            )
            if cross:
                memory_keys = torch.cat([token_game[..., None] == game_index, memory_keys], -1)
            trunk_attendable = same_game & trunk_keys[..., None, :]
            if restriction is not None:
                trunk_attendable = trunk_attendable & restriction
            attendable = torch.cat([trunk_attendable, memory_keys], -1).flatten(0, 1)[:, None]
        # Additive, built once: a boolean mask costs a conversion in every sublayer.
        attention_mask = torch.zeros(attendable.shape, device=attendable.device).masked_fill(
            ~attendable, -math.inf
        )
        log_keys = None
        if self.config.attention_scales_with_keys:
            log_keys = attendable.sum(-1, keepdim=True).float().log()
        keep = live.unsqueeze(-1).float()
        if reset is None:
            fresh = keep.new_ones((ticks, envs, 1, 1))
        elif packing is None:
            fresh = (~reset)[:, :, None, None].float()
        else:  # per token: each game's tokens reset with their game
            token_reset = reset.gather(-1, slot_game)
            if in_trunk:
                token_reset = torch.cat([reset, token_reset], -1)
            fresh = (~token_reset)[..., None].float()

        # The trunk tokens before the ships: the game tokens' rows when they are trunk tokens.
        # Without them the carry's game rows (its first `games`) are not read and stay zero.
        lead = games if in_trunk else 0
        new_carry = []
        for index, block in enumerate(self.blocks):
            if block.temporal is not None:
                block_carry = carry[index] if in_trunk else carry[index][:, games:]
                tokens, block_carry = block.temporal(tokens, block_carry, fresh, keep)
                if not in_trunk:
                    unread = torch.zeros_like(carry[index][:, :games], dtype=block_carry.dtype)
                    block_carry = torch.cat([unread, block_carry], 1)
                new_carry.append(block_carry)
            tokens = tokens.flatten(0, 1)
            for spatial in block.spatial:
                tokens = spatial(tokens, memory, attention_mask, rotary, log_keys)
            tokens = tokens.view(ticks, envs, lead + slots, -1)

        return tokens[:, :, lead:], new_carry


def nearest_ship_keys(
    pos: Tensor,
    same_team: Tensor,
    alive: Tensor,
    allies: int,
    enemies: int,
    slot_game: Tensor | None = None,
) -> Tensor:
    """Which ship each ship attends (ModelConfig.ship_attention_nearest): (..., N, N) bool,
    row i the query ship, column j the key ship, True for j = i and for i's `allies` nearest
    living team-mates and `enemies` nearest living ships of the other team (fewer when there
    are fewer). pos (..., N, 2) metres (Obs.pos), same_team (..., N) bool (the viewer's team
    flag), alive (..., N) bool (Obs.key_mask); slot_game (..., N) long, packed games: only
    ships of the query's own game count. Distance ties are broken by torch.topk."""
    slots = pos.shape[-2]
    position = pos.float()
    distance = (position[..., :, None, :] - position[..., None, :, :]).square().sum(-1)
    itself = torch.eye(slots, dtype=torch.bool, device=pos.device)
    candidate = alive[..., None, :] & ~itself
    if slot_game is not None:
        candidate = candidate & (slot_game[..., :, None] == slot_game[..., None, :])
    team_mate = same_team[..., :, None] == same_team[..., None, :]
    chosen = itself.float().expand(distance.shape)
    for group, count in ((team_mate, allies), (~team_mate, enemies)):
        if count == 0:
            continue
        # `count` infinite columns appended, so topk never depends on whether N >= count.
        key = distance.masked_fill(~(candidate & group), math.inf)
        key = torch.cat([key, key.new_full((*key.shape[:-1], count), math.inf)], -1)
        values, index = torch.topk(key, count, dim=-1, largest=False, sorted=False)
        present = torch.isfinite(values)
        chosen = chosen.scatter_add(-1, torch.where(present, index, 0), present.float())
    return chosen > 0.0


def parameter_counts(config: ModelConfig) -> dict[str, int]:
    """The policy's parameter count for `config` ("total"), the temporal sublayers' recurrent
    cells' ("recurrent_cells": the RG-LRU's gates and decay, or the GRU's input and hidden
    projections) and the temporal sublayers' whole ("temporal"), all blocks; built on the
    meta device."""
    with torch.device("meta"):
        policy = Policy(config)
    cell_names = ("gates", "decay", "gru_input", "gru_hidden")
    counts = {"total": 0, "temporal": 0, "recurrent_cells": 0}
    for name, parameter in policy.named_parameters():
        size = parameter.numel()
        counts["total"] += size
        if ".temporal." in name:
            counts["temporal"] += size
            if name.split(".")[3] in cell_names:
                counts["recurrent_cells"] += size
    return counts


class Sequence(NamedTuple):
    """Policy.sequence's outputs (step keeps the policy and value logits and the carry)."""

    logits: Tensor
    value_logits: Tensor
    next_state: Tensor | None
    hit: Tensor | None
    carry: Tensor
    incoming: Tensor | None = None
    damage: Tensor | None = None
    seen: Tensor | None = None
    # The optional heads' logits (ModelConfig.optional_heads), None unless the head is on.
    enemy_action: Tensor | None = None
    fate: Tensor | None = None
    horizon_incoming: Tensor | None = None
    horizon_damage: Tensor | None = None
    horizon_shield: Tensor | None = None


def field_heading(field_pos: Tensor) -> Tensor:
    """A field's rotary heading, (..., F) radians: from its centre towards the arena centre
    (the origin; atan2 gives -pi for a field at the origin, where every heading is as good)."""
    return torch.atan2(-field_pos[..., 1], -field_pos[..., 0])


def with_centre(
    positions: Tensor, heading: Tensor, isotropic: Tensor, games: int = 1
) -> tuple[Tensor, Tensor, Tensor]:
    """Body-frame inputs (positions (..., K, 2), heading (..., K), isotropic (..., K) bool)
    with the `games` game tokens' first: at the origin, heading 0, isotropic."""
    lead = positions.shape[:-2]
    return (
        torch.cat([positions.new_zeros(lead + (games, 2)), positions], -2),
        torch.cat([heading.new_zeros(lead + (games,)), heading], -1),
        torch.cat([isotropic.new_ones(lead + (games,)), isotropic], -1),
    )


OBS_FIELDS = (
    "ship",
    "pos",
    "heading",
    "key_mask",
    "globals",
    "field",
    "field_pos",
    "visible",
    "since_seen",
    "pending",
    "field_mask",
)
FOG_FEATURES = 2  # visible, since_seen
