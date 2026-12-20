"""The selection card (right): what the player selected, on the battlefield, the minimap
or a card.

- A ship: its team, type and agent ("you" while the player flies it), kills and deaths, and
  its live state (shield, energy, speed, angle of attack, the flight path's turn rate and
  radius, the stick and the power it chose on the tick on screen, in the game's level names,
  the last shot); "Take control" (or "Release" on the flown ship) and "Follow". Speeds and
  rates are the game's own, per second of game time, whatever the playback speed.
- A field: its refractive index, radius and core.
- A zone: its role and owner, its progress, and the ships contesting it (the game has no
  zones yet, so none can be selected).

Nothing selected: the card does not show.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
from imgui_bundle import imgui

from .. import flight
from . import cards
from .controls import bar, button, tooltip, u32
from .fleets import side_label
from .shortcuts import shortcut
from .text import TEAM_NAMES, ship_name, type_name

if TYPE_CHECKING:
    from .interface import Interface
    from .layout import Layout

ROLE_NAMES = ("Team 0 spawn", "Team 0 defense", "Neutral", "Team 1 defense", "Team 1 spawn")
LABEL_COLUMN = 104.0  # pixels at scale 1


STRAIGHT_RADIUS = 100_000.0  # m: a turn wider than this reads as flying straight


def _wrapped(angle: float) -> float:
    """The angle (rad) in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _turn_radius_text(moved: float, turned: float) -> str:
    """The radius of the flight path's turn over one tick: the distance flown over the
    angle the velocity turned (the time scale cancels)."""
    if moved <= 0.0:
        return "-"
    if abs(turned) * STRAIGHT_RADIUS <= moved:
        return "straight"
    return f"{moved / abs(turned):.0f} m"


def _row(label: str, value: str, scale: float, column: float = LABEL_COLUMN) -> None:
    imgui.text_disabled(label)
    imgui.same_line(column * scale)
    imgui.text(value)


def _meter(label: str, fraction: float, colour, theme, scale: float) -> None:
    imgui.text_disabled(label)
    imgui.same_line(LABEL_COLUMN * scale)
    corner = imgui.get_cursor_screen_pos()
    line = imgui.get_text_line_height()
    width = imgui.get_content_region_avail().x - 44.0 * scale
    height = 7.0 * scale
    bar(
        imgui.get_window_draw_list(),
        corner.x,
        corner.y + 0.5 * (line - height),
        width,
        height,
        fraction,
        u32(colour),
        u32(theme.panel_line),
    )
    imgui.dummy(imgui.ImVec2(width, line))
    imgui.same_line()
    imgui.text(f"{100.0 * fraction:.0f}%")


def draw(interface: Interface, layout: Layout) -> None:
    """The selection card, its tab, or nothing."""
    session = interface.session
    rect = layout.selection
    if rect is None or session.selection is None:
        return
    if "selection" not in interface.open:
        cards.tab(interface, "selection", rect)
        return
    cards.window("###selection", rect, fit_height=True)
    selection = session.selection
    titles = {"ship": "Ship", "field": "Field", "zone": "Zone"}
    cards.header(interface, "selection", titles[selection.kind])
    if selection.kind == "ship":
        _ship(interface, selection.index)
    elif selection.kind == "field":
        _field(interface, selection.index)
    else:
        _zone(interface, selection.index)
    imgui.spacing()
    if button(interface.controls, "selection/clear", "Clear selection", "Deselect"):
        session.select(None)
    imgui.end()


def _ship(interface: Interface, index: int) -> None:
    session, controls = interface.session, interface.controls
    loop, frame, theme, scale = session.loop, session.frame, session.theme, session.scale
    ships = frame.ships
    team = int(ships.team[index])
    imgui.push_font(session.fonts.bold, imgui.get_font_size() * 1.15)
    imgui.text_colored(
        imgui.ImVec4(*theme.team[team].floats()), ship_name(ships.team, ships.ship_type, index)
    )
    imgui.pop_font()
    _row("team", TEAM_NAMES[team], scale)
    _row("type", type_name(int(ships.ship_type[index])), scale)
    flown = loop.pilot == index
    _row("agent", "you" if flown else side_label(loop, team), scale)
    _row("kills / deaths", f"{loop.kills[index]} / {loop.deaths[index]}", scale)
    if not session.frame.fogged or session.view_team < 0 or ships.visible[session.view_team, index]:
        imgui.separator()
        if ships.alive[index]:
            _meter("shield", float(ships.shield[index]), theme.shield[team], theme, scale)
            _meter("energy", float(ships.energy[index]), theme.energy, theme, scale)
            current, previous = loop.current.ships, loop.previous.ships
            moved = math.hypot(
                current.x[index] - previous.x[index], current.y[index] - previous.y[index]
            )
            speed = 0.0 if current.spawned[index] else moved / loop.tick_length
            _row("speed", f"{speed:.0f} m/s", scale)
            _row(
                "angle of attack",
                f"{math.degrees(float(ships.angle_of_attack[index])):+.1f}°",
                scale,
            )
            turned = _wrapped(
                float(current.flight_path[index]) - float(previous.flight_path[index])
            )
            turn_rate = 0.0 if current.spawned[index] else turned / loop.tick_length
            _row("turn rate", f"{math.degrees(turn_rate):+.1f}°/s", scale)
            _row(
                "turn radius",
                "-" if current.spawned[index] else _turn_radius_text(moved, turned),
                scale,
            )
            stick, power, fire = (int(v) for v in loop.frames[loop.position].ships.action[index])
            _row("stick", flight.stick_name(stick), scale)
            _row("power", flight.POWER_NAMES[power] + ("   firing" if fire else ""), scale)
            now = loop.ticks * loop.tick_length
            shot = session.last_shot[index]
            _row(
                "last shot",
                "none yet" if not np.isfinite(shot) else f"{now - shot:.1f} s ago",
                scale,
            )
        else:
            imgui.text_disabled("dead")
    else:
        imgui.text_disabled("out of this view's sight")
    imgui.spacing()
    if flown:
        if button(
            controls,
            "selection/release",
            "Release",
            "Hand the ship back to its side",
            shortcut("toggle_control"),
        ):
            session.release()
    elif button(
        controls,
        "selection/take control",
        "Take control",
        "Fly this ship from the tick on screen (W S A D, Shift, Ctrl, Space); what was "
        "played after that tick is replaced",
        shortcut("toggle_control"),
    ):
        session.take_control(index)
    imgui.same_line()
    following = session.following == index
    if button(
        controls,
        "selection/follow",
        "Following" if following else "Follow",
        "Keep the camera on this ship",
        shortcut("toggle_follow"),
        active=following,
    ):
        session.follow(None if following else index)


def _field(interface: Interface, index: int) -> None:
    session = interface.session
    fields, scale = session.frame.fields, session.scale
    level = int(fields.level[index])
    index_value = math.sqrt(2.0) ** level
    air = "thick air" if level > 0 else "thin air" if level < 0 else "ambient"
    _row("refractive index", f"{index_value:.2f}  ({air})", scale)
    _row("speed in it", f"{100.0 / index_value:.0f}% of the open sky's", scale)
    _row("radius", f"{fields.radius[index]:.0f} m", scale)
    _row("core", f"{fields.core_radius[index]:.0f} m (hides from outside)", scale)
    _row(
        "band",
        f"{fields.band_width[index]:.0f} m, to {fields.outer_radius[index]:.0f} m (sees in)",
        scale,
    )
    tooltip(
        "The core hides what is behind it. A ship in the core sees the core and the band, "
        "not past the outer edge; a ship in the band sees the core, the band and outside; "
        "from outside the core is hidden"
    )


def _zone(interface: Interface, index: int) -> None:
    session = interface.session
    frame, theme, scale = session.frame, session.theme, session.scale
    zones, ships = frame.zones, frame.ships
    role = int(zones.role[index])
    owner, attacker = int(zones.owner[index]), int(zones.attacker[index])
    _row("role", ROLE_NAMES[role] if 0 <= role < len(ROLE_NAMES) else str(role), scale)
    _row("owner", TEAM_NAMES[owner] if owner >= 0 else "nobody", scale)
    if attacker >= 0:
        _meter("progress", float(zones.meter[index]), theme.team[attacker], theme, scale)
        _row("attacker", TEAM_NAMES[attacker], scale)
    for team in range(2):
        if zones.lock[team, index] > 0.0:
            _row(f"locked for {TEAM_NAMES[team]}", f"{float(zones.lock[team, index]):.1f} s", scale)
            tooltip("The team that lost the zone gains no capture progress on it until 0")
    inside = ships.alive & (
        np.hypot(ships.x - zones.x[index], ships.y - zones.y[index]) <= zones.radius[index]
    )
    imgui.separator()
    imgui.text_disabled("contesting")
    shown = False
    for team in range(2):
        members = np.flatnonzero(inside & (ships.team == team))
        if session.view_team >= 0 and frame.fogged:
            members = [ship for ship in members if ships.visible[session.view_team, ship]]
        if len(members):
            names = ", ".join(ship_name(ships.team, ships.ship_type, int(ship)) for ship in members)
            imgui.text_colored(imgui.ImVec4(*theme.team[team].floats()), names)
            shown = True
    if not shown:
        imgui.text("nobody")
