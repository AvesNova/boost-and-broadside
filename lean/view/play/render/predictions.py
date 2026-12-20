"""The prediction overlays as drawing tables (`lean.view.play.overlays`): line segments,
circles and ghost ships, built in numpy from the overlays' arrays of one frame.

What each overlay draws:

- true bullet paths: each live bullet's flight ahead, a thin line in its team's colour
  that fades with the moves ahead;
- next-state ghosts: each ship's expected pose at the head's horizon, a translucent
  silhouette with its one-sigma circle in its team's colour; with the truth, a ring in the
  truth colour at the ship's true position at that tick and a line from the ghost to it;
- last seen: each hidden enemy where the side last saw it, a silhouette that fades with
  the time since; with the truth, as the next-state ghosts;
- dead reckoning: each hidden enemy where the scripted side reckons it is, fading the same
  way, with a line back to its last sighting; no circle (the agent states no sigma); with
  the truth, as the others.

The readouts (policy, value, shot outcome, incoming hit, seen, enemy action) draw in the
selection card (`interface.inspector`), not here.
"""

import dataclasses

import numpy as np

from ..overlays import BulletPaths, Ghosts, OverlaySettings, Reckoning
from ..themes import Theme
from .arcs import CIRCLE, arcs
from .lines import segments
from .ships import ring_radius

PATH_PIXELS = 1.4
PATH_OPACITY = 0.7
SIGMA_PIXELS = 1.1
GHOST_OPACITY = {"next_state": 0.35, "last_seen": 0.6, "dead_reckoning": 0.6}
SIGMA_OPACITY = 0.75
TRUTH_PIXELS = 1.6
TRUTH_GAP_PIXELS = 3.0  # the truth's ring sits this far outside the ship's ring
CONNECTOR_OPACITY = 0.55
SIGHTING_OPACITY = 0.45
GHOST_COLUMNS = ("x", "y", "heading", "size", "team", "ship_type", "opacity")


@dataclasses.dataclass
class OverlayDrawing:
    """One frame's overlay tables: segments and circles (`arcs`) and the ghost ships (per
    ship: GHOST_COLUMNS), drawn over the bullets."""

    segments: np.ndarray
    circles: np.ndarray
    ghosts: dict[str, np.ndarray]


def _colour(colour, opacity: float = 1.0) -> np.ndarray:
    floats = np.array(colour.floats(), np.float32)
    floats[3] *= opacity
    return floats


def path_segments(
    x: np.ndarray, y: np.ndarray, valid: np.ndarray, colour: np.ndarray, pixels: float
) -> np.ndarray:
    """Segments joining consecutive valid points of each path, (P, A) points: colour
    (P, 4) or (P, A - 1, 4), one per segment (a fading path)."""
    joined = valid[:, 1:] & valid[:, :-1]
    table = segments(int(joined.sum()))
    table[:, 0], table[:, 1] = x[:, :-1][joined], y[:, :-1][joined]
    table[:, 2], table[:, 3] = x[:, 1:][joined], y[:, 1:][joined]
    table[:, 4] = pixels
    per_segment = np.broadcast_to(
        colour if colour.ndim == 3 else colour[:, None, :], joined.shape + (4,)
    )
    table[:, 5:9] = per_segment[joined]
    return table


def bullet_path_segments(theme: Theme, paths: BulletPaths) -> np.ndarray:
    """The true bullet paths: each bullet's flight in its team's colour, fading to a third
    of PATH_OPACITY at its last move."""
    count, points = paths.x.shape
    team = np.array([colour.floats() for colour in theme.team], np.float32)[paths.team]
    fade = np.linspace(1.0, 1.0 / 3.0, max(points - 1, 1), dtype=np.float32)
    colour = np.repeat(team[:, None, :], max(points - 1, 1), 1)
    colour[..., 3] *= PATH_OPACITY * fade
    return path_segments(paths.x, paths.y, paths.valid, colour[:, : points - 1], PATH_PIXELS)


def circle_table(
    x: np.ndarray, y: np.ndarray, radius: np.ndarray, colour: np.ndarray, pixels: float
) -> np.ndarray:
    """Outline circles (arrays of one length), colour (4,) or (count, 4)."""
    table = arcs(len(x))
    table[:, 0], table[:, 1], table[:, 2] = x, y, radius
    table[:, 4] = pixels
    table[:, 9:13] = colour
    table[:, 14] = CIRCLE
    return table


def ghost_ships(ghosts: Ghosts, team: np.ndarray, ship_type: np.ndarray, size: np.ndarray, opacity):
    """The ghost silhouettes: per ghost its pose, its ship's size, team and type, and
    opacity (a float, or per ghost)."""
    ship = ghosts.ship
    return dict(
        x=ghosts.x.astype(np.float32),
        y=ghosts.y.astype(np.float32),
        heading=ghosts.heading.astype(np.float32),
        size=size[ship],
        team=team[ship],
        ship_type=ship_type[ship],
        opacity=np.broadcast_to(np.asarray(opacity, np.float32), ship.shape).copy(),
    )


def truth_tables(
    theme: Theme, ghosts: Ghosts, size: np.ndarray, metres_per_pixel: float
) -> tuple[np.ndarray, np.ndarray]:
    """The truth beside ghosts: (segments from each ghost to its true position, a ring at
    the true position just outside the ship's ring), for the living ones."""
    living = ghosts.true_alive.astype(bool)
    table = segments(int(living.sum()))
    table[:, 0], table[:, 1] = ghosts.x[living], ghosts.y[living]
    table[:, 2], table[:, 3] = ghosts.true_x[living], ghosts.true_y[living]
    table[:, 4] = SIGMA_PIXELS
    table[:, 5:9] = _colour(theme.truth, CONNECTOR_OPACITY)
    radius = size[ghosts.ship[living]] + TRUTH_GAP_PIXELS * metres_per_pixel
    rings = circle_table(
        ghosts.true_x[living], ghosts.true_y[living], radius, _colour(theme.truth), TRUTH_PIXELS
    )
    return table, rings


def sighting_segments(theme: Theme, reckoning: Reckoning, team: np.ndarray) -> np.ndarray:
    """A line from each dead-reckoned enemy's last sighting to its ghost, in its team's
    colour at the ghost's opacity."""
    recalled = reckoning.ghosts
    table = segments(len(recalled.ship))
    table[:, 0], table[:, 1] = reckoning.last_x, reckoning.last_y
    table[:, 2], table[:, 3] = recalled.x, recalled.y
    table[:, 4] = SIGMA_PIXELS
    colours = np.array([colour.floats() for colour in theme.team], np.float32)
    table[:, 5:9] = colours[team[recalled.ship]]
    table[:, 8] *= SIGHTING_OPACITY * recalled.opacity
    return table


def overlay_drawing(
    theme: Theme,
    settings: OverlaySettings,
    drawn: dict,
    frame,
    metres_per_pixel: float,
    true_size: bool = False,
) -> OverlayDrawing:
    """The tables of the overlays to draw this frame. drawn: overlay name to (team, its
    arrays) (`BulletPaths` with team -1, a side's `Ghosts` or `Reckoning`); frame: the
    snapshot drawn (each ship's team, type and hit radius); true_size: the ships are drawn
    at true size (`ships`), the ghosts' rings with them."""
    ships = frame.ships
    size = ring_radius(ships.hit_radius, metres_per_pixel, true_size)
    lines, circles, ghosts = [segments(0)], [arcs(0)], []

    def truth(shown: Ghosts) -> None:
        if settings.truth:
            truth_lines, truth_rings = truth_tables(theme, shown, size, metres_per_pixel)
            lines.append(truth_lines)
            circles.append(truth_rings)

    if "bullet_paths" in drawn:
        lines.append(bullet_path_segments(theme, drawn["bullet_paths"][1]))
    if "next_state" in drawn:
        forecast: Ghosts = drawn["next_state"][1]
        ghosts.append(
            ghost_ships(forecast, ships.team, ships.ship_type, size, GHOST_OPACITY["next_state"])
        )
        team = np.array([colour.floats() for colour in theme.team], np.float32)
        colour = team[ships.team[forecast.ship]]
        colour[:, 3] *= SIGMA_OPACITY
        circles.append(circle_table(forecast.x, forecast.y, forecast.sigma, colour, SIGMA_PIXELS))
        truth(forecast)
    if "last_seen" in drawn:
        sighted: Ghosts = drawn["last_seen"][1]
        opacity = GHOST_OPACITY["last_seen"] * sighted.opacity
        ghosts.append(ghost_ships(sighted, ships.team, ships.ship_type, size, opacity))
        truth(sighted)
    if "dead_reckoning" in drawn:
        reckoning: Reckoning = drawn["dead_reckoning"][1]
        recalled = reckoning.ghosts
        opacity = GHOST_OPACITY["dead_reckoning"] * recalled.opacity
        ghosts.append(ghost_ships(recalled, ships.team, ships.ship_type, size, opacity))
        lines.append(sighting_segments(theme, reckoning, ships.team))
        truth(recalled)
    ghost_table = {
        name: np.concatenate([ghost[name] for ghost in ghosts]) if ghosts else np.zeros(0)
        for name in GHOST_COLUMNS
    }
    return OverlayDrawing(
        segments=np.concatenate(lines), circles=np.concatenate(circles), ghosts=ghost_table
    )
