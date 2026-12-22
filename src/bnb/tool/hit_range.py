"""The web tool's Hit range tab: a shooter and a pinned target on the real game step
(`HitRange`), and its process (`run`). The card is process-global (`tuning.flying`), so a range
that flies a tuned design at its own time scale cannot share a process with the envelope
computations: `run` is the child's loop, which ticks the range at 30 Hz and sends a frame per
tick; the parent (bnb.tool.app) forwards the page's messages."""

import math
import time
from collections import deque

import torch

from bnb.contract import REAL
from bnb.game import card, core, tuning
from bnb.tool import flight_config


class HitRange:
    """The game at batch size 1 on the CPU. Slot 1 is a target pinned at the origin (zero
    velocity, heading set by the page), slot 0 the shooter pinned to a point, facing due east
    (+x), always firing. Each tick both poses are overwritten (before and after the step, so
    bullets leave the pinned muzzle and the frame shows the pinned poses); everything else is
    the real step: the guns, bullet flight, the hit test, the deflector circle, damage. The
    target is refilled when it dies. Statistics over a rolling window of ticks: damage, real
    shots fired and hits."""

    WINDOW_SECONDS = 10.0
    SIGMAS = 2.0  # the spreads are reported as 2 sigma (about 95 %)

    def __init__(self, config: core.GameConfig, seed: int = 0):
        self.config = config
        self.h = config.tick_length
        self.generator = torch.Generator().manual_seed(seed)
        self.hit_model: dict[str, float] = {}  # the inputs `set_hit_model` changed
        self.reset()

    def set_hit_model(self, **inputs: float) -> dict[str, float]:
        """Change hit-model inputs (core.HIT_MODEL names) live, for both ships: the next tick
        uses them (no restart, no recompile); kept across resets. Returns the whole model."""
        constants = core.with_hit_model(self.state.constants, **inputs)  # raises before keeping
        self.hit_model |= inputs
        self.state = self.state.replace(constants=constants)
        return core.hit_model_of(self.state.constants)

    def constant(self, name: str, slot: int) -> float:
        """One ship's constant (a number when equal for every type, else a per-slot row)."""
        return float(torch.as_tensor(self.state.constants[name]).expand(1, 2)[0, slot])

    def reset(self) -> None:
        """Both ships spawned by the game's rule (bnb.game.core.spawn: speed, store, shield as
        at a deal) in an arena without fields, and empty statistics."""
        state = core.reset(self.config, 1, torch.tensor([[1, 1]]), self.generator, "cpu")
        # no refractive-index fields: a clean range (every slot parked)
        state.fields[:, core.FIELD_X] = core.PARKED_FIELD
        state.fields[:, core.FIELD_Y] = core.PARKED_FIELD
        state.fields[:, core.FIELD_RADIUS] = 0.0
        state.fields[:, core.FIELD_TARGET] = 0.0
        if self.hit_model:
            constants = core.with_hit_model(state.constants, **self.hit_model)
            state = state.replace(constants=constants)
        zero = torch.zeros(1, 2)
        both = torch.ones(1, 2, dtype=torch.bool)
        self.state = core.spawn(
            self.config, state, both, zero, zero, zero + 1.0, zero, self.generator
        )
        self.tick = 0
        self.window = deque(maxlen=max(1, round(self.WINDOW_SECONDS / self.h)))
        self.paths: dict = {}  # live real bullets by ring slot: dict(points, contact, a, b, range)
        self.finished: list = []  # this tick's ended flights: [points, contact index or None]
        self.finished_hits: list = []
        self.spreads = deque()  # (end tick, straight miss a, turned miss b, range at fire)
        self.kill_log = deque()  # (tick, time to kill)
        self.shooter_speed = float(self.state.speed[0, 0])
        self.shooter_ground = math.hypot(
            float(self.state.velocity_x[0, 0]), float(self.state.velocity_y[0, 0])
        )
        self.target_heading = 0.0
        self.shooter_xy = (-200.0, 0.0)
        self.target_kills = 0
        self.alive_ticks = 0
        self.kill_times: list[float] = []

    def poses(self) -> list[tuple[float, float, float]]:
        """Each ship's x, y (m) and heading (rad)."""
        s = self.state
        return [
            (
                float(s.x[0, i]),
                float(s.y[0, i]),
                math.atan2(float(s.heading_sin[0, i]), float(s.heading_cos[0, i])),
            )
            for i in range(2)
        ]

    def _pin(self) -> None:
        s = self.state
        sx, sy = self.shooter_xy
        face = 0.0  # due east
        for slot, (x, y, heading, speed, ground) in enumerate(
            [
                (sx, sy, face, self.shooter_speed, self.shooter_ground),
                (0.0, 0.0, self.target_heading, 0.0, 0.0),
            ]
        ):
            s.x[0, slot], s.y[0, slot] = x, y
            s.heading_cos[0, slot], s.heading_sin[0, slot] = math.cos(heading), math.sin(heading)
            s.speed[0, slot] = speed
            s.velocity_x[0, slot], s.velocity_y[0, slot] = (
                ground * math.cos(heading),
                ground * math.sin(heading),
            )
            s.angle[0, slot] = 0.0
            s.angle_cos[0, slot], s.angle_sin[0, slot] = 1.0, 0.0
            s.nose_rate[0, slot] = 0.0
        s.alive[0, 0] = s.alive[0, 1] = True

    @torch.no_grad()
    def advance(self, shooter_xy: tuple[float, float], target_heading: float) -> None:
        """One 30 Hz game tick with the shooter firing from `shooter_xy` (m) at the target
        turned to `target_heading` (rad)."""
        self.shooter_xy, self.target_heading = shooter_xy, target_heading
        self._pin()
        slot = int(self.state.tick[0]) % self.state.bullet_x.shape[2]  # this tick's ring slot
        action = torch.zeros(1, 2, 3, dtype=torch.long)
        action[0, 0, 2] = 1  # fire
        self.state, out = core.tick(self.config, self.state, action, self.generator)
        self.tick += 1
        s = self.state
        fired = bool(s.fired[0, 0])  # a real shot left the gun this tick (else the slot is a ghost)
        damage = float(out.hit_damage[0, 0, 1])
        self._follow_bullets(out, slot, fired)
        hits = len(self.finished_hits)
        self.window.append((damage, int(fired), hits))
        if damage > 0.0 or self.alive_ticks:
            self.alive_ticks += 1  # the kill clock starts at the first damage
        if bool(out.died[0, 1]):
            self.target_kills += 1
            self.kill_times.append(self.alive_ticks * self.h)
            self.kill_log.append((self.tick, self.alive_ticks * self.h))
            self.alive_ticks = 0
            s.shield[0, 1] = self.constant("max_shield", 1)
        s.shield[0, 0] = self.constant("max_shield", 0)
        self._pin()

    def _follow_bullets(self, out, slot: int, fired: bool) -> None:
        """Follow every real bullet of the shooter for its whole life (a ring of BULLET_SLOTS
        ticks; a contact makes it CONTACTED and it flies on): its path (tick-end points), `contact`
        the index of the point where it first touched the target (None while it has not), a: the
        signed miss distance of its straight launch line from the target's centre, b: the same
        for the post-turn line (`_after_deflector`). The game's shot_outcome (1 hit an enemy, 0
        missed at the end of the life) reports it once; that is when its numbers go to `spreads`
        (only real bullets: a ghost reports too). At the end of its life the flight is moved to
        `finished`: [points, contact index]. `finished_hits` lists this tick's real first hits."""
        s = self.state
        life = s.bullet_x.shape[2]
        self.finished, self.finished_hits = [], []
        sx, sy = self.shooter_xy
        if fired:
            dx, dy = float(s.bullet_dir_x[0, 0, slot]), float(s.bullet_dir_y[0, 0, slot])
            # the straight line from the muzzle: signed distance of the target (origin) from it
            a = dx * (-sy) - dy * (-sx)
            self.paths[slot] = dict(
                born=self.tick - 1,
                points=[[sx, sy]],
                contact=None,
                reported=False,
                a=a,
                b=self._after_deflector(sx, sy, dx, dy, a),
                range=math.hypot(sx, sy),
            )
        for k, path in list(self.paths.items()):
            path["points"].append([float(s.bullet_x[0, 0, k]), float(s.bullet_y[0, 0, k])])
            outcome = int(out.shot_outcome[0, 0, k])
            if outcome == 1 and path["contact"] is None:
                path["contact"] = len(path["points"]) - 1
                self.finished_hits.append(k)
            if outcome >= 0 and not path["reported"]:
                path["reported"] = True
                self.spreads.append((self.tick, path["a"], path["b"], path["range"]))
            if self.tick - 1 - path["born"] >= life - 1:  # last tick of its life
                self.finished.append([path["points"], path["contact"]])
                del self.paths[k]
        horizon = self.tick - round(self.WINDOW_SECONDS / self.h)
        while self.spreads and self.spreads[0][0] <= horizon:
            self.spreads.popleft()
        while self.kill_log and self.kill_log[0][0] <= horizon:
            self.kill_log.popleft()

    def _after_deflector(self, x: float, y: float, dx: float, dy: float, straight: float) -> float:
        """The signed miss distance b' of the bullet's post-turn straight line from the target's
        centre (same sign convention as the straight line's `straight`): the game's own
        deflector circle on the bullet's straight path from (x, y) along (dx, dy):
        `core.circle_entry` finds the entry, `core.circle_turn` the turn (cos, sin) of the
        direction there; the line through the entry point along the turned direction, extended.
        A path that never enters the circle keeps its straight miss."""
        t = lambda v: torch.tensor(float(v), dtype=torch.float64)  # noqa: E731
        far = 2.0 * (math.hypot(x, y) + self.constant("deflector_radius", 1)) + 100.0
        mx, my = far * dx, far * dy
        inverse_radius = self.constant("inverse_deflector_radius", 1)
        entry = core.circle_entry(t(x), t(y), t(mx), t(my), inverse_radius)
        if not bool(entry < torch.inf):
            return straight
        turn = core.circle_turn(
            t(x), t(y), t(mx), t(my), entry, inverse_radius, t(self.constant("deflector_turn", 1))
        )
        cos, sin = float(turn.cos), float(turn.sin)
        px, py = x + float(entry) * mx, y + float(entry) * my
        ex, ey = dx * cos - dy * sin, dx * sin + dy * cos
        return ex * (-py) - ey * (-px)

    def _sigma(self, values: list[float]) -> float | None:
        if len(values) < 5:
            return None
        mean = sum(values) / len(values)
        return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

    def spread_readout(self) -> dict:
        """2 sigma (SIGMAS) of the signed miss distance at the target over the window, in metres
        and in milliradians (each miss over its own range at the shot): `straight` the line before
        any deflector turn, `turned` the miss b' of the post-turn line (`_after_deflector`).
        `width` the target's apparent half-width from the shooter: half the game's hit width
        (the constants' hit_width row, the agent's own; the same from every aspect); `radius`
        the hit radius with no deflector."""
        out = {}
        n = self.SIGMAS
        for name, index in (("straight", 1), ("turned", 2)):
            rows = [(r[index], r[3]) for r in self.spreads if r[index] is not None]
            sigma = self._sigma([m for m, _ in rows])
            angle = self._sigma([m / max(d, 1.0) for m, d in rows])
            out[name] = None if sigma is None else dict(metres=n * sigma, mrad=n * angle * 1000.0)
        half = 0.5 * self.constant("hit_width", 1)
        distance = max(math.hypot(*self.shooter_xy), 1.0)
        out["width"] = dict(metres=half, mrad=1000.0 * half / distance)
        radius = self.constant("hit_radius", 1)
        out["radius"] = dict(metres=radius, mrad=1000.0 * radius / distance)
        out["samples"] = len(self.spreads)
        radius_now = self.constant("hit_radius", 1)
        out["inside_radius"] = sum(1 for r in self.spreads if abs(r[2]) < radius_now)
        return out

    def range_readout(self) -> dict:
        window = max(len(self.window), 1) * self.h
        damage = sum(w[0] for w in self.window) / window
        full = self.constant("max_shield", 1)
        sx, sy = self.shooter_xy
        # aspect: 0 = shooter dead astern of the target, 180 = head on
        bearing = (math.atan2(sy, sx) - self.target_heading + math.pi) % (2 * math.pi) - math.pi
        return dict(
            distance=math.hypot(sx, sy),
            aspect=180.0 - abs(math.degrees(bearing)),
            damage_per_second=damage,
            shots=sum(w[1] for w in self.window),
            hits=sum(w[2] for w in self.window),
            window_seconds=window,
            full_shield=full,
            shield=float(self.state.shield[0, 1]),
            implied_time_to_kill=full / damage if damage > 0 else None,
            kills=self.target_kills,
            last_kill_time=self.kill_times[-1] if self.kill_times else None,
            mean_kill_time=(
                sum(t for _, t in self.kill_log) / len(self.kill_log) if self.kill_log else None
            ),
            spreads=self.spread_readout(),
        )

    def deflector(self) -> dict:
        """The target's deflector circle and hit circles as the game holds them (core.HIT_MODEL
        names)."""
        names = ("deflector_radius", "hit_radius", "core_radius")
        return {n: self.constant(n, 1) for n in names}


def frame(hit_range: HitRange) -> dict:
    """What the page draws after a tick: poses, bullets and the range's readouts; per ship its
    sight (the egg's reaches ahead, to the side and behind: core.sight_pairs) and whether the
    other ship knows it this tick: in its sight (or held by its tracking circle), or revealed by
    a shot or a hit (fog off: always)."""
    s = hit_range.state
    seen = [True, True] if s.ticks_since_seen is None else (s.ticks_since_seen[0] == 0).tolist()
    ships = [
        dict(
            x=x,
            y=y,
            heading=heading,
            alive=bool(s.alive[0, i]),
            angle=float(s.angle[0, i]),
            speed=float(s.speed[0, i]),
            vision_ahead=hit_range.constant("vision_ahead", i),
            vision_side=hit_range.constant("vision_side", i),
            vision_behind=hit_range.constant("vision_behind", i),
            tracking_radius=_tracking_radius(hit_range, i),
            seen=bool(seen[i]),
        )
        for i, (x, y, heading) in enumerate(hit_range.poses())
    ]
    bullets = []
    slots = s.bullet_x.shape[2]
    # The tick each slot's bullet left the gun (the newest was written on the tick before).
    fired_tick = (s.tick - 1)[:, None] - core.bullet_ages(s.tick - 1, slots)
    for ship in range(2):
        for k in range(slots):
            # Real bullets in flight (a contacted one is no longer drawn).
            if int(s.bullet_state[0, ship, k]) == REAL:
                step = float(s.bullet_speed[0, ship, k]) * hit_range.h
                bx, by = float(s.bullet_x[0, ship, k]), float(s.bullet_y[0, ship, k])
                bullets.append(
                    [
                        bx,
                        by,
                        float(s.bullet_dir_x[0, ship, k]) * step,
                        float(s.bullet_dir_y[0, ship, k]) * step,
                        ship,
                        # the bullet's identity: its slot and firing tick (the page joins a
                        # bullet's positions tick to tick, so a deflector's bend shows as a kink)
                        f"{ship * slots + k}:{int(fired_tick[0, k])}",
                    ]
                )
    return dict(
        type="frame",
        tick=hit_range.tick,
        ships=ships,
        bullets=bullets,
        range=hit_range.range_readout(),
        deflector=hit_range.deflector(),
        finished=hit_range.finished,
    )


def _tracking_radius(hit_range: HitRange, slot: int) -> float | None:
    """The tracking circle's radius (core.sight_pairs: a ship seen on the tick before is held
    within the observer's longest sight reach all round, the constants' tracking_range); None
    when the game has tracking off (GameConfig.fog_tracking) or fog off."""
    if not (hit_range.config.fog and hit_range.config.fog_tracking):
        return None
    return hit_range.constant("tracking_range", slot)


def hit_model_message(hit_range: HitRange) -> dict:
    """The hit model's inputs for the sliders (core.HIT_MODEL: name, label, unit, range, the
    range's value) and the deflector presets (card.DEFLECTOR_PRESETS): the page has no list of
    its own."""
    values = core.hit_model_of(hit_range.state.constants)
    return dict(
        hit_model=[dict(entry._asdict(), value=values[entry.name]) for entry in core.HIT_MODEL],
        deflector_presets=card.DEFLECTOR_PRESETS,
    )


def run(connection, row: dict, factor: float, max_ticks: int | None = None) -> None:
    """The child's loop: apply the messages the parent sent, tick, send a frame; stop on
    {"stop": true}, or after `max_ticks` (tests: these run as fast as they go, not at 30 Hz).
    Messages: {"shooter": [x, y], "target_heading": radians} places the shooter and turns the
    target; {"reset": true}; {"hit_model": {name: value}} changes hit-model inputs live
    (HitRange.set_hit_model; answered with the whole model)."""
    torch.set_num_threads(1)
    with tuning.flying(row, factor):
        hit_range = HitRange(flight_config())

        def send_setup() -> None:
            connection.send(dict(type="setup", tick=hit_range.h, **hit_model_message(hit_range)))

        aim = dict(shooter=[-200.0, 0.0], target_heading=0.0)
        send_setup()
        due = time.perf_counter()
        while max_ticks is None or hit_range.tick < max_ticks:
            while connection.poll():
                message = connection.recv()
                if message.get("stop"):
                    return
                if message.get("reset"):
                    hit_range.reset()
                    send_setup()
                if "hit_model" in message:
                    try:
                        hit_range.set_hit_model(**message["hit_model"])
                    except (KeyError, ValueError) as error:
                        connection.send(dict(type="error", message=str(error)))
                    connection.send(dict(type="hit_model", **hit_model_message(hit_range)))
                aim.update({k: message[k] for k in aim if k in message})
            hit_range.advance(tuple(aim["shooter"]), float(aim["target_heading"]))
            connection.send(frame(hit_range))
            if max_ticks is None:
                due += hit_range.h
                delay = due - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.25:  # fell behind (a slow machine): do not run to catch up
                    due = time.perf_counter()
