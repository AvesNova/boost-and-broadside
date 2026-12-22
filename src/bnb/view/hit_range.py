"""A hit range on the game's own step: a shooter and a target held where they are put, the
shooter always firing (`HitRange`), and the process that plays it for the live window (`run`;
bnb.view.play.range_loop is its other end).

Everything but the two poses is the real tick: the guns and their spread, the bullets' flight
and drag, the deflector circle, the hits, the nose armour and the damage. The target stands
still and is refilled when it dies, in an arena without fields."""

import dataclasses
import math
from collections import deque

import numpy as np
import torch

from bnb.game import core, tuning

from .snapshot import snapshot

# No fields, no fog and a boundary that never closes; the clock is only the snapshot's.
CONFIG = core.GameConfig(field_count=0, fog=False, zone_shrink_speed=0.0, clock_ticks=10**9)
WINDOW_SECONDS = 10.0  # what the readings look back on
SIGMAS = 2.0  # a miss is given as this many standard deviations: about 95% of the bullets
FEWEST = 5  # bullets a miss is measured from


@dataclasses.dataclass(frozen=True)
class Pose:
    """Where a ship is held: position (m) and heading (rad)."""

    x: float
    y: float
    heading: float


@dataclasses.dataclass(frozen=True)
class Reading:
    """The last WINDOW_SECONDS: the shots, the hits, the damage a second, and the time to kill
    as the full shield over it (None without damage) and as the mean of the kills made (from
    the first damage; None without one). Misses are SIGMAS standard deviations of the distance
    at which a bullet's line passes the target's centre, (metres, milliradians): `straight` the
    line it was fired along, `turned` the line after the deflector (None before FEWEST bullets
    are in). And the target as the game holds it: the deflector's, the hit and the core radius,
    and half its hit width (m)."""

    shots: int
    hits: int
    damage: float
    kill_time: float | None
    mean_kill_time: float | None
    straight: tuple[float, float] | None
    turned: tuple[float, float] | None
    deflector_radius: float
    hit_radius: float
    core_radius: float
    half_width: float


class HitRange:
    """The range at batch size 1 on the CPU, for the ship card in place in this process, with
    `inputs` (core.HIT_MODEL names) changed on top. Slot 0 shoots, slot 1 is the target."""

    def __init__(self, inputs: dict | None = None, seed: int = 0) -> None:
        self.generator = torch.Generator().manual_seed(seed)
        self.aim = np.random.default_rng(seed)
        state = core.reset(CONFIG, 1, torch.tensor([[1, 1]]), self.generator, "cpu")
        state = state.replace(constants=core.with_hit_model(state.constants, **(inputs or {})))
        zero, both = torch.zeros(1, 2), torch.ones(1, 2, dtype=torch.bool)
        self.state = core.spawn(CONFIG, state, both, zero, zero, zero + 1.0, zero, self.generator)
        self.speed = float(self.state.speed[0, 0])  # the shooter's
        self.tick = 0
        length = round(WINDOW_SECONDS / CONFIG.tick_length)
        self.shots: deque = deque(maxlen=length)  # per tick: damage, shots, hits
        self.misses: deque = deque()  # tick, the two misses (m), the range fired at
        self.kills: deque = deque()  # tick, seconds from the first damage
        self.fired: dict[int, tuple] = {}  # by ring slot, the flying bullets' miss entries
        self.hurt = 0  # ticks since the target's first damage

    def constant(self, name: str) -> float:
        """The target's constant."""
        return float(torch.as_tensor(self.state.constants[name]).expand(1, 2)[0, 1])

    def _pin(self, shooter: Pose, target: Pose) -> None:
        state = self.state
        for slot, (pose, speed) in enumerate(((shooter, self.speed), (target, 0.0))):
            cos, sin = math.cos(pose.heading), math.sin(pose.heading)
            state.x[0, slot], state.y[0, slot] = pose.x, pose.y
            state.heading_cos[0, slot], state.heading_sin[0, slot] = cos, sin
            state.speed[0, slot] = speed
            state.velocity_x[0, slot], state.velocity_y[0, slot] = speed * cos, speed * sin
            state.angle[0, slot], state.nose_rate[0, slot] = 0.0, 0.0
            state.angle_cos[0, slot], state.angle_sin[0, slot] = 1.0, 0.0
        state.alive[0] = True
        state.shield[0, 0] = self.constant("max_shield")

    @torch.no_grad()
    def advance(self, shooter: Pose, target: Pose, aim_error: float = 0.0) -> tuple:
        """One tick with the two held there, the shot thrown off by a Gaussian `aim_error`
        (milliradians): its (Snapshot, Reading)."""
        off = 1e-3 * aim_error * self.aim.standard_normal() if aim_error > 0.0 else 0.0
        self._pin(dataclasses.replace(shooter, heading=shooter.heading + off), target)
        slot = int(self.state.tick[0]) % self.state.bullet_x.shape[2]  # this tick's ring slot
        action = torch.zeros(1, 2, 3, dtype=torch.long)
        action[0, 0, 2] = 1  # fire
        self.state, out = core.tick(CONFIG, self.state, action, self.generator)
        self.tick += 1
        state, damage = self.state, float(out.hit_damage[0, 0, 1])
        shot = bool(state.fired[0, 0])
        if shot:
            x, y = shooter.x - target.x, shooter.y - target.y
            along = float(state.bullet_dir_x[0, 0, slot]), float(state.bullet_dir_y[0, 0, slot])
            straight = along[1] * x - along[0] * y  # the target's distance from the line
            self.fired[slot] = (straight, self._turned(x, y, *along, straight), math.hypot(x, y))
        hits = 0
        for k in list(self.fired):
            outcome = int(out.shot_outcome[0, 0, k])  # said once: 1 a hit, 0 a miss at its end
            if outcome >= 0:
                self.misses.append((self.tick, *self.fired.pop(k)))
                hits += outcome == 1
        self.shots.append((damage, shot, hits))
        self.hurt += damage > 0.0 or self.hurt > 0
        if bool(out.died[0, 1]):
            self.kills.append((self.tick, self.hurt * CONFIG.tick_length))
            self.hurt = 0
            state.shield[0, 1] = self.constant("max_shield")
        for past in (self.misses, self.kills):
            while past and past[0][0] <= self.tick - self.shots.maxlen:
                past.popleft()
        self._pin(shooter, target)
        return snapshot(CONFIG, state), self.reading()

    def _turned(self, x: float, y: float, dx: float, dy: float, straight: float) -> float:
        """The miss of a bullet's line after the deflector: the game's own circle on the path
        from (x, y), the target at the origin, along (dx, dy). A path that never enters the
        circle keeps its `straight` miss."""
        x, y, dx, dy = (torch.tensor(value, dtype=torch.float64) for value in (x, y, dx, dy))
        inverse_radius = self.constant("inverse_deflector_radius")
        far = 2.0 * (math.hypot(x, y) + 1.0 / inverse_radius) + 100.0
        entry = core.circle_entry(x, y, far * dx, far * dy, inverse_radius)
        if not bool(entry < torch.inf):
            return straight
        largest = torch.tensor(self.constant("deflector_turn"), dtype=torch.float64)
        turn = core.circle_turn(x, y, far * dx, far * dy, entry, inverse_radius, largest)
        x, y = x + entry * far * dx, y + entry * far * dy
        dx, dy = dx * turn.cos - dy * turn.sin, dx * turn.sin + dy * turn.cos
        return float(dy * x - dx * y)

    def reading(self) -> Reading:
        """The readings after the last tick."""
        damage, shots, hits = np.sum(self.shots, axis=0)
        damage /= len(self.shots) * CONFIG.tick_length

        def miss(column: int) -> tuple[float, float] | None:
            if len(self.misses) < FEWEST:
                return None
            metres = np.array([entry[column] for entry in self.misses])
            ranges = np.array([entry[3] for entry in self.misses])
            angles = metres / np.maximum(ranges, 1.0)
            return SIGMAS * float(metres.std()), 1e3 * SIGMAS * float(angles.std())

        return Reading(
            int(shots),
            int(hits),
            float(damage),
            self.constant("max_shield") / float(damage) if damage > 0.0 else None,
            float(np.mean([seconds for _, seconds in self.kills])) if self.kills else None,
            miss(1),
            miss(2),
            1.0 / self.constant("inverse_deflector_radius"),
            self.constant("hit_radius"),
            self.constant("core_radius"),
            0.5 * self.constant("hit_width"),
        )


def run(connection) -> None:
    """The process: each request, a dict of `row` (a ship card's), `inputs` and `advance`'s
    arguments, is one tick, answered ("tick", (Snapshot, Reading)). Another row or other inputs
    start the range anew. An error is answered ("failed", text) and ends the process, as None
    and a closed connection do."""
    torch.set_num_threads(1)
    try:
        request = connection.recv()
        while request is not None:
            row, inputs = request["row"], request["inputs"]
            with tuning.flying(row):
                ranged = HitRange(inputs)
                while request is not None and (request["row"], request["inputs"]) == (row, inputs):
                    poses = request["shooter"], request["target"]
                    connection.send(("tick", ranged.advance(*poses, request["aim_error"])))
                    request = connection.recv()
    except EOFError, OSError:
        return
    except Exception as error:  # every failure crosses the process boundary as text
        connection.send(("failed", f"{type(error).__name__}: {error}"))
