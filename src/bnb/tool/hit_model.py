"""What a hit model does to one bullet, measured with the game's own step on synthetic bullets,
on the CPU, in about a second: the Hit test section of the live window's Ships panel
(bnb.view.play.hit_testing, through bnb.tool.worker).

`measure(row)` runs a few ticks of core.step on E synthetic environments: a target at the origin
flying straight at its cruise speed, and one of the shooter's bullets placed outside the
target's deflector circle on a straight relative line that would pass the target's centre at a
given offset, at a given aspect (the bullet's path off the target's nose, 0 head-on) and range
(the bullet's speed is the launch speed, cruise plus muzzle, slowed by the game's drag over the
range). The damage is the steps' summed `hit_damage` (the deflector turns the bullet at the
circle as in play; the nose armour holds a hit within its inner angle to no damage). A bullet
that cannot get there (its life ends before the range, or it hardly gains on a target flying
away) does none. From it, by aspect and range:

- `effective_radius`: the integral of damage over the offset over twice the full damage at that
  range (a centred hit from astern with the deflector off: hit damage x kinetic);
- `per_bullet`, against a Gaussian aim error sigma (milliradians, the shooter's) plus the game's
  spread (spread_speed per axis over the launch speed): the hit chance (damage above 0) and the
  expected damage; damage per second while tracking is that times `fire_rate`;
- `time_to_kill` from a full shield: the shield over the expected damage, plus one more hit,
  over the fire rate; no recharge, since a hit restarts the wait.

Nothing here is a copy of a game number: every value is read from the constants of the state it
steps. Lengths in metres, times in the game's seconds.
"""

import dataclasses
import math
import threading

import numpy as np
import torch

from bnb.contract import BULLET_SLOTS, REAL
from bnb.game import core, tuning

ASPECTS_DEG = (0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 90, 120, 150, 180)
RANGES = (100.0, 200.0, 300.0, 400.0, 500.0, 650.0)
OFFSET_STEP = 0.1  # m
# The deflector's code on also at no turn, which it then plays as the skipped code.
CONFIG = core.GameConfig(field_count=0, fog=False, deflector="circle")
SLOT = 1  # the test bullet's slot in the shooter's ring
LEAST_TICKS, MOST_TICKS = 5, BULLET_SLOTS - 2  # steps per measurement: until the last pass
IDLE = threading.Event()  # a cancel that never comes


@dataclasses.dataclass
class Bench:
    """One ship's measurement: damage (aspect, range, offset) and the constants it used."""

    inputs: dict  # core.HIT_MODEL names
    offsets: np.ndarray  # (O,)
    damage: np.ndarray  # (A, R, O)
    full: np.ndarray  # (R,): a centred hit from astern, deflector and nose armour off
    reached: np.ndarray  # (A, R): whether a bullet gets there at all
    launch_speed: float
    fire_rate: float
    max_shield: float


def _value(constants, name: str) -> float:
    return float(torch.as_tensor(constants[name]).flatten()[0])


def _place(aspects, ranges, offsets, inputs: dict):
    """The synthetic state: E = A x R x O environments (aspect, range, offset); and, per
    environment, whether its bullet gets there, and the ticks until the last one has passed."""
    a, r, o = torch.meshgrid(aspects, ranges, offsets, indexing="ij")
    a, r, o = a.flatten(), r.flatten(), o.flatten()
    envs = len(a)
    state = core.reset(CONFIG, envs, torch.tensor([[1, 1]]).expand(envs, 2), None, "cpu")
    state = state.replace(constants=core.with_hit_model(state.constants, **inputs))
    c = state.constants
    cruise, launch = _value(c, "cruise_speed"), _value(c, "bullet_launch_speed")
    drag, life = _value(c, "bullet_drag"), BULLET_SLOTS * CONFIG.tick_length
    bullet_speed = launch * torch.exp(-drag * r)
    # The bullet flies +x; the target's nose is the aspect off the reversed path.
    nose = math.pi - a
    nose_x, nose_y = torch.cos(nose), torch.sin(nose)
    relative_x = bullet_speed - cruise * nose_x
    relative_y = -cruise * nose_y
    length = torch.sqrt(relative_x**2 + relative_y**2)
    across_x, across_y = -relative_y / length, relative_x / length
    # Back along the relative line from the pass, beyond the deflector circle.
    outside = 1.0 / _value(c, "inverse_deflector_radius") + 20.0
    start_x = o * across_x - outside * relative_x / length
    start_y = o * across_y - outside * relative_y / length
    reach = math.log1p(drag * launch * life) / drag if drag > 0.0 else launch * life
    passed = (outside + _value(c, "hit_radius")) / (length * CONFIG.tick_length)  # ticks
    arrives = (r <= reach) & (relative_x > 0.0) & (passed <= MOST_TICKS)
    ticks = max(LEAST_TICKS, math.ceil(float((passed * arrives).max())))
    zeros, ones = torch.zeros(envs), torch.ones(envs)
    state = core.with_velocity(
        state.replace(
            x=torch.stack([zeros - 5000.0, zeros], 1),
            y=torch.stack([zeros, zeros], 1),
            heading_cos=torch.stack([ones, nose_x], 1),
            heading_sin=torch.stack([zeros, nose_y], 1),
            speed=torch.stack([ones * cruise, ones * cruise], 1),
            angle=torch.zeros(envs, 2),
            angle_cos=torch.ones(envs, 2),
            angle_sin=torch.zeros(envs, 2),
            nose_rate=torch.zeros(envs, 2),
        )
    )
    bullets = state.bullets.clone()
    bullets[:, :, 0, SLOT] = 0.0
    bullets[:, core.BULLET_X, 0, SLOT] = start_x
    bullets[:, core.BULLET_Y, 0, SLOT] = start_y
    bullets[:, core.BULLET_DIR_X, 0, SLOT] = 1.0
    bullets[:, core.BULLET_SPEED, 0, SLOT] = bullet_speed
    bullet_state = state.bullet_state.clone()
    bullet_state[:, 0, SLOT] = REAL
    # The tick after the slot's: the test bullet flies BULLET_SLOTS - 1 more ticks.
    state = state.replace(
        bullets=bullets,
        bullet_state=bullet_state,
        tick=torch.full((envs,), SLOT + 1, dtype=torch.long),
    )
    return state, arrives, ticks


def _damage(
    aspects, ranges, offsets, inputs: dict, cancel
) -> tuple[np.ndarray, np.ndarray, object]:
    """The damage and whether the bullet gets there, (A, R, O) each, and the constants flown."""
    state, arrives, ticks = _place(aspects, ranges, offsets, inputs)
    constants, envs = state.constants, len(arrives)
    idle = torch.zeros(envs, 2, 3, dtype=torch.long)
    damage = torch.zeros(envs)
    for _ in range(ticks):
        if cancel.is_set():
            raise tuning.SolveCancelled("the hit test was cancelled")
        state, out = core.step(
            CONFIG, state.replace(pending=idle), idle, {"spread": torch.zeros(envs, 2, 2)}
        )
        damage = damage + out.hit_damage[:, 0, 1]
    shape = (len(aspects), len(ranges), len(offsets))
    return (damage * arrives).reshape(shape).numpy(), arrives.reshape(shape).numpy(), constants


@torch.no_grad()
def measure(row: dict, inputs: dict | None = None, cancel: threading.Event = IDLE) -> Bench:
    """The ship card row (game units) as target and shooter, with `inputs` (core.HIT_MODEL
    names) changed on top: the deflector is not a card field. The row is the process's card
    meanwhile (tuning.flying). Raises tuning.SolveCancelled once `cancel` is set."""
    inputs = inputs or {}
    with tuning.flying(row):
        probe = core.reset(CONFIG, 1, torch.tensor([[1, 1]]), None, "cpu").constants
        radius = _value(core.with_hit_model(probe, **inputs), "hit_radius")
        offsets = torch.arange(-radius - 1.0, radius + 1.0 + 1e-6, OFFSET_STEP)
        aspects, ranges = torch.deg2rad(torch.tensor(ASPECTS_DEG)), torch.tensor(RANGES)
        damage, arrives, constants = _damage(aspects, ranges, offsets, inputs, cancel)
        plain = inputs | dict(deflector_turn=0.0, nose_cone=0.0)
        full, _, _ = _damage(aspects[-1:], ranges, torch.zeros(1), plain, cancel)
    return Bench(
        core.hit_model_of(constants),
        offsets.numpy(),
        damage,
        full[0, :, 0],
        arrives[..., 0],
        _value(constants, "bullet_launch_speed"),
        1.0 / (_value(constants, "fire_interval") * CONFIG.tick_length),
        _value(constants, "max_shield"),
    )


def effective_radius(bench: Bench) -> np.ndarray:
    """(A, R) metres: the damage's integral over the offset over twice the full damage."""
    return bench.damage.sum(-1) * OFFSET_STEP / (2.0 * np.maximum(bench.full, 1e-9))


def per_bullet(bench: Bench, sigma_mrad: float) -> tuple[np.ndarray, np.ndarray]:
    """(A, R) hit chance and expected damage per bullet at aim error sigma (mrad) plus the
    game's spread: the lateral miss at range r is Gaussian with standard deviation r x
    sqrt(sigma^2 + (spread / launch speed)^2)."""
    spread = bench.inputs["bullet_spread"] / bench.launch_speed
    angle = math.hypot(sigma_mrad * 1e-3, spread)
    # No narrower than the offsets' step, where the sum below still reads a sure hit as 1.
    width = np.maximum(np.array(RANGES) * angle, OFFSET_STEP)[:, None]  # (R, 1)
    weight = np.exp(-0.5 * (bench.offsets / width) ** 2) / (width * math.sqrt(2 * math.pi))
    weight = weight * OFFSET_STEP  # (R, O); offsets beyond the grid do nothing
    return ((bench.damage > 0.0) * weight).sum(-1), (bench.damage * weight).sum(-1)


def time_to_kill(bench: Bench, sigma_mrad: float) -> np.ndarray:
    """(A, R) seconds from a full shield, infinite where no bullet does damage."""
    chance, expected = per_bullet(bench, sigma_mrad)
    shots = bench.max_shield / np.maximum(expected, 1e-9) + 1.0 / np.maximum(chance, 1e-9)
    return np.where(expected > 0.0, shots / bench.fire_rate, np.inf)
