"""The render snapshot: what drawing needs from one tick of one match, as numpy arrays.

These dataclasses are what the renderer, the trails, the hit test and the interface read.
`lean.view.snapshot.to_v2` fills them from a frame of the game (the only place the view reads
the game's state), so nothing here imports the game or torch. The game has no zones, respawns
or respawn waves: `Zones` is empty and the respawn fields are zero.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Ships:
    """(N,) per ship, in sim order (team-major). Angles in radians, counter-clockwise from
    +x: heading (the nose), flight_path (the velocity), angle_of_attack (heading minus
    flight path). shield and energy are fractions of the ship type's maxima; respawn_wait:
    the seconds until a dead ship respawns (in Frontline its minimum wait, then its team's
    next respawn wave); hit_radius and vision_range in metres.
    visible (2, N): team T sees ship n."""

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    flight_path: np.ndarray
    angle_of_attack: np.ndarray
    nose_rate: np.ndarray
    shield: np.ndarray
    energy: np.ndarray
    alive: np.ndarray
    team: np.ndarray
    ship_type: np.ndarray
    fired: np.ndarray
    spawned: np.ndarray
    respawn_wait: np.ndarray
    hit_radius: np.ndarray
    vision_range: np.ndarray
    visible: np.ndarray


@dataclasses.dataclass(frozen=True)
class Bullets:
    """(N K,) per bullet slot, by owner then slot: position, unit direction, active,
    moves_left, the shooter (sim index) and its team; age: seconds since it was fired (0
    for an idle slot), and speed (m/s): 0 in a tick's snapshot, the distance it flew over
    the tick in a drawn frame (`interpolate`)."""

    x: np.ndarray
    y: np.ndarray
    direction_x: np.ndarray
    direction_y: np.ndarray
    active: np.ndarray
    moves_left: np.ndarray
    owner: np.ndarray
    team: np.ndarray
    age: np.ndarray
    speed: np.ndarray


@dataclasses.dataclass(frozen=True)
class Fields:
    """(M,) the present fields (an episode's absent ones, field-count sampling, are left
    out): centre, radius and band width (m), level, and the band's two edges where the
    sight test changes: the core radius max(r - w / 2, 0) and the outer radius r + w / 2 (m)."""

    x: np.ndarray
    y: np.ndarray
    radius: np.ndarray
    band_width: np.ndarray
    level: np.ndarray
    core_radius: np.ndarray
    outer_radius: np.ndarray


@dataclasses.dataclass(frozen=True)
class Zones:
    """(Z,) Frontline's zones (none present in other modes): centre and radius (m); role
    in team 0's frame; meter, the capture progress in [0, 1];
    owner, the team the zone belongs to (-1 for the neutral zone); attacker, the team
    whose capture the meter counts (-1 for a zone without a meter); present; lock (2, Z),
    by team, the seconds left of the capture lock on that team (it lost the zone, and
    gains no progress on it until 0); lock_length (Z,), the seconds a fresh lock lasts on
    this ring, the same for every zone (0 outside Frontline)."""

    x: np.ndarray
    y: np.ndarray
    radius: np.ndarray
    role: np.ndarray
    meter: np.ndarray
    owner: np.ndarray
    attacker: np.ndarray
    present: np.ndarray
    lock: np.ndarray
    lock_length: np.ndarray


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """One tick of one match. tick: ticks into the episode; clock and episode_length in
    seconds. score (2,) by team and score_target (team deathmatch); front (positive for
    team 0) and front_threshold (Frontline). fogged: the match hides what each team cannot
    see (without it a team's view has no fog). log_index_per_level: ln n per field level;
    stall_angle (rad): the game's constants the drawing scales by. next_wave (2,): by team,
    the seconds to its next respawn wave (Frontline; zeros elsewhere): a player sees only
    their own team's, as the observation shows it. boundary_radius (m): the boundary as it
    stands (the arena radius, or less where it shrinks: elimination), and
    boundary_time_to_zero, the seconds until it reaches 0 (0 where it does not shrink)."""

    ships: Ships
    bullets: Bullets
    fields: Fields
    zones: Zones
    arena_radius: float
    mode: str
    tick: int
    clock: float
    episode_length: float
    tick_length: float
    score: np.ndarray
    score_target: int
    front: int
    front_threshold: int
    fogged: bool
    log_index_per_level: float
    stall_angle: float
    next_wave: np.ndarray
    boundary_radius: float
    boundary_time_to_zero: float
