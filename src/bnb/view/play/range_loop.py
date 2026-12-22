"""The live hit range's loop: a shooter and a target the player places, and the bullets' paths.

`RangeLoop` shows bnb.view.hit_range, played one tick at a time in a process of its own on the
poses held here, so a ship follows the pointer that drags it. Pause, single steps, the speeds
and the scrubber are `loop.Playback`'s, over the last KEPT ticks. `draw` puts the bullets' last
flights and the target's circles over the battlefield."""

import math
import multiprocessing

import numpy as np

from bnb.contract import BULLET_SLOTS

from .. import hit_range
from ..index_map import build
from ..match import MatchSettings
from ..snapshot import Snapshot
from .loop import STOPPED, Playback
from .render.arcs import CIRCLE, arcs
from .render.lines import segments
from .themes import Theme

SHOOTER, TARGET = 0, 1  # the ships' indices
KEPT = 3600  # frames: 2 minutes
PATH_TICKS = 45  # a bullet's path fades out over this long after its shot
PATH_PIXELS, PATH_OPACITY = 1.5, 0.5
CIRCLE_PIXELS = 1.2


class RangeLoop(Playback):
    """`places` are the two ships' positions (m), `heading` the target's (rad), and `aim` how far
    off the target the shooter points (rad): it turns with the target. `row` (a ship card's),
    `hit_model` (core.HIT_MODEL names) and `aim_error` (mrad) are what is flown from the next
    tick on; another design starts the readings anew. `reading` is the tick on screen's."""

    replaying = True  # no match: nothing to branch, tune or save

    def __init__(
        self, settings: MatchSettings, row: dict, hit_model: dict, aim_error: float, metres: float
    ) -> None:
        """Start the process, the shooter `metres` astern of the target, and wait for the
        first tick. Fails with what the process said when the design does not fly."""
        self.row, self.hit_model, self.aim_error = row, hit_model, aim_error
        self.places = [(-0.5 * metres, 0.0), (0.5 * metres, 0.0)]
        self.heading = self.aim = 0.0
        context = multiprocessing.get_context("spawn")
        self.connection, theirs = context.Pipe()
        self.process = context.Process(target=hit_range.run, args=(theirs,), daemon=True)
        self.process.start()
        theirs.close()
        self.asked = False  # a tick is on its way
        self._starved()
        kind, payload = self._answer()
        if kind == "failed":
            self.close()
            raise ValueError(f"the hit range did not start: {payload}")
        frame, reading = payload
        self.readings = [reading]
        super().__init__(settings, [frame], build(frame.fields, frame.arena_radius))

    @property
    def reading(self) -> hit_range.Reading:
        """The readings at the tick on screen."""
        return self.readings[self.position]

    @property
    def bearing(self) -> float:
        """The direction from the shooter to the target (rad)."""
        (x, y), (to_x, to_y) = self.places
        return math.atan2(to_y - y, to_x - x)

    @property
    def distance(self) -> float:
        """The range (m)."""
        return math.dist(*self.places)

    @property
    def angle(self) -> float:
        """The shot's direction off the target's nose (rad, signed): 0 head-on, pi from astern."""
        return math.remainder(self.heading - self.bearing - math.pi, 2.0 * math.pi)

    # Placing the ships ------------------------------------------------------------------------

    def move(self, ship: int, x: float, y: float) -> None:
        """Put a ship at (x, y), and play on from the last tick."""
        if (x, y) != self.places[1 - ship]:
            self.places[ship] = (x, y)
        self._play_on()

    def turn(self, ship: int, x: float, y: float) -> None:
        """Turn a ship's nose to the point (x, y), and play on from the last tick."""
        from_x, from_y = self.places[ship]
        heading = math.atan2(y - from_y, x - from_x)
        if ship == TARGET:
            self.heading = heading
        else:
            self.aim = math.remainder(heading - self.bearing, 2.0 * math.pi)
        self._play_on()

    def set_distance(self, metres: float) -> None:
        """Move the shooter along its line to this range."""
        x, y = self.places[TARGET]
        bearing = self.bearing
        self.move(SHOOTER, x - metres * math.cos(bearing), y - metres * math.sin(bearing))

    def set_angle(self, angle: float) -> None:
        """Turn the target to this `angle`."""
        self.heading = self.bearing + math.pi + angle
        self._play_on()

    def _play_on(self) -> None:
        if self.position < self.replay.last:
            self.seek(self.replay.last)
        self.paused = False

    # The process ------------------------------------------------------------------------------

    def _starved(self) -> None:
        """Ask for the next tick, once."""
        if self.asked:
            return
        shooter = hit_range.Pose(*self.places[SHOOTER], self.bearing + self.aim)
        target = hit_range.Pose(*self.places[TARGET], self.heading)
        request = dict(
            row=dict(self.row),
            inputs=dict(self.hit_model),
            shooter=shooter,
            target=target,
            aim_error=self.aim_error,
        )
        try:
            self.connection.send(request)
        except OSError:
            pass  # a process that is gone shows at the answer
        self.asked = True

    def _answer(self) -> tuple:
        self.asked = False
        try:
            return self.connection.recv()
        except EOFError, OSError:
            return STOPPED

    def receive(self, block: bool = False) -> None:
        """Take the tick asked for, if it has come; the oldest frame past KEPT goes."""
        if self.finished or not self.asked or not (block or self.connection.poll()):
            return
        kind, payload = self._answer()
        if kind == "failed":
            self.finished, self.failure = True, payload
            return
        frame, reading = payload
        self.readings.append(reading)
        self._keep([frame])
        if len(self.frames) > KEPT:
            del self.frames[0], self.readings[0]
            self.replay.last -= 1
            self.position = max(self.position - 1, 0)

    def single_step(self) -> None:
        """While paused, one more tick, waiting for it when it has not been played."""
        if self.paused and self.position == self.replay.last:
            self._starved()
            self.receive(block=True)
        super().single_step()

    def close(self) -> None:
        """Stop the process."""
        self.connection.close()
        self.process.terminate()
        self.process.join(timeout=1.0)


def flights(frames: list[Snapshot], drawn: Snapshot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shooter's bullets' paths over `frames`, the last of them up to where it is `drawn`:
    segments (M, 4) start and end (m), whether each comes after the bullet reached the target
    (M,), and the ticks since its shot (M,).

    A frame has a bullet once a tick, after its move. Where the deflector turned it in between,
    the path bends where its line before meets its line after: on the circle."""
    shots = np.flatnonzero([frame.ships.fired[SHOOTER] for frame in frames])
    last, moves = len(frames) - 1, np.arange(BULLET_SLOTS)

    def column(name: str) -> np.ndarray:
        rows = [getattr(frame.bullets, name)[:BULLET_SLOTS] for frame in frames]
        return np.stack(rows).astype(np.float64)

    slots = column("moves_left")[shots].argmax(-1)[:, None]  # a shot's slot: the newest
    ticks = shots[:, None] + moves
    flown = ticks <= last
    at = np.minimum(ticks, last), slots
    ends = np.stack([column("x")[at], column("y")[at]], -1)
    ends[ticks == last] = np.stack([drawn.bullets.x, drawn.bullets.y], -1)[
        np.broadcast_to(slots, ticks.shape)[ticks == last]
    ]
    ships = [frames[shot].ships for shot in shots]
    muzzles = np.array([(s.x[SHOOTER], s.y[SHOOTER]) for s in ships], np.float64).reshape(-1, 1, 2)
    starts = np.concatenate([muzzles, ends[:, :-1]], 1)
    after = np.stack([column("direction_x")[at], column("direction_y")[at]], -1)
    before = np.concatenate([after[:, :1], after[:, :-1]], 1)
    step = ends - starts
    across = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    turned = np.abs(across) > 1e-6
    along = step[..., 0] * after[..., 1] - step[..., 1] * after[..., 0]
    along = np.divide(along, across, out=np.zeros_like(along), where=turned)
    bends = turned & (along > 0.0) & (along < np.hypot(*np.moveaxis(step, -1, 0)))
    middles = np.where(bends[..., None], starts + along[..., None] * before, ends)
    active = column("active")[at] > 0.5
    reached = np.concatenate([np.zeros_like(active[:, :1]), ~active[:, :-1]], 1)
    ages = np.broadcast_to((last - shots)[:, None], ticks.shape)
    first, second = np.concatenate([starts, middles], -1), np.concatenate([middles, ends], -1)
    return (
        np.concatenate([first[flown], second[flown & bends]]),
        np.concatenate([reached[flown], reached[flown & bends]]),
        np.concatenate([ages[flown], ages[flown & bends]]),
    )


def draw(renderer, camera, theme: Theme, loop: RangeLoop, drawn: Snapshot, target) -> None:
    """Over the frame `drawn`: each bullet's path in the shooter's colour, and in the target's
    once it has hit; and the target's deflector, hit and core circles."""
    frames = loop.frames[max(loop.position - PATH_TICKS, 0) : loop.position + 1]
    ends, reached, ages = flights(frames, drawn)
    colours = np.array([colour.floats() for colour in theme.team], np.float32)
    paths = segments(len(ends))
    paths[:, :4], paths[:, 4] = ends, PATH_PIXELS
    paths[:, 5:9] = colours[reached.astype(int)]
    paths[:, 8] *= PATH_OPACITY * (1.0 - ages / (PATH_TICKS + 1))
    reading = loop.reading
    circles = arcs(3)
    circles[:, 0], circles[:, 1] = drawn.ships.x[TARGET], drawn.ships.y[TARGET]
    circles[:, 2] = reading.deflector_radius, reading.hit_radius, reading.core_radius
    circles[:, 4], circles[:, 14] = CIRCLE_PIXELS, CIRCLE
    circles[:, 9:13] = colours[TARGET]
    circles[0, 9:13] = theme.outline.floats()
    target.use()
    renderer.lines.draw(camera.uniforms(), paths)
    renderer.arcs.draw(camera.uniforms(), circles)
