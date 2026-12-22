"""The top bar, always shown, one row: the menu button, the view selector, the overlays
button and its submenu (`overlays`: the prediction overlays), the true-size switch, the dot
grid's pattern and the distance contours' shapes, the Map / mode panel's button, the Ships
button (`play.ships_panel`), New map and Restart on the left; the objective
and the clock in the middle; the speed controls on the right (pause or play, a tick while
paused, x1/4 to x8), and left of them, when it is on, the frame-rate readout
(`frame_rate`: frames per second, the smoothed frame time and the longest frame of the last
second).

The middle shows the ships each team has left and the shrinking boundary. While the hit range
(`range_loop`) is on, a button that leaves it stands in place of the match's own.

In a window too narrow for all of it the grid and contours buttons lose their setting's name
(the tooltip has it), the frame rate goes, and then the middle its least needed words, down
to the score and the clock. Narrower still, New map and Restart are on the Map / mode panel
only.
"""

import math
from typing import TYPE_CHECKING

from imgui_bundle import imgui

from ..loop import TIME_SCALE_LABELS, TIME_SCALES
from . import overlays
from .cards import window
from .controls import button, icon_button, menu_icon, pause_icon, play_icon, step_icon, tooltip, u32
from .shortcuts import shortcut
from .text import clock

if TYPE_CHECKING:
    from .interface import Interface
    from .layout import Layout, Rect

VIEW_BUTTONS = ("Spectator", "Team 0", "Team 1")
GRID_LABELS = {"off": "Off", "square": "Square", "triangle": "Triangle", "hex": "Hex"}
CONTOUR_LABELS = {
    "off": "Off",
    "fields": "Fields",
    "edge": "Edge",
    "fields+edge": "Fields + edge",
}
FULL_WIDTH = 1560.0  # pixels at scale 1: from here on the row holds every word
MATCH_BUTTONS_WIDTH = 1200.0  # and from here on the buttons New map and Restart
CONTOUR_HELP = (
    "Faint lines at equal distances from the map's shapes, inside and outside them: the "
    "fields, the map edge, or both"
)


def _begin(rect: Rect, theme) -> None:
    """Begin the bar's window (the caller ends it), with the line along its bottom."""
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
    window("###top bar", rect)
    imgui.pop_style_var(2)
    draw_list = imgui.get_window_draw_list()
    draw_list.add_line(
        imgui.ImVec2(rect.x, rect.bottom - 1),
        imgui.ImVec2(rect.right, rect.bottom - 1),
        u32(theme.panel_line),
    )


def draw_title(interface: Interface, layout: Layout, title: str) -> None:
    """A video's top bar: the view it shows, the objective and the clock, and the match's
    title; no controls (`presentation`)."""
    session = interface.session
    theme, scale = session.theme, session.scale
    rect = layout.top_bar
    _begin(rect, theme)
    line = imgui.get_text_line_height()
    y = 0.5 * (rect.height - line)
    imgui.set_cursor_pos(imgui.ImVec2(14.0 * scale, y))
    view = session.view
    colour = theme.text if view == 0 else theme.team[view - 1]
    imgui.text_colored(imgui.ImVec4(*colour.floats()), VIEW_BUTTONS[view])
    left = imgui.get_item_rect_max().x
    right = rect.width - 14.0 * scale - imgui.calc_text_size(title).x
    imgui.set_cursor_pos(imgui.ImVec2(right, y))
    imgui.text_disabled(title)
    _objective(interface, rect, left, right)
    imgui.end()


def draw(interface: Interface, layout: Layout) -> None:
    """The top bar, in the current ImGui frame."""
    session, controls = interface.session, interface.controls
    loop, theme, scale = session.loop, session.theme, session.scale
    rect = layout.top_bar
    _begin(rect, theme)
    row = imgui.get_frame_height()
    top = 0.5 * (rect.height - row)
    grid, contours = GRID_LABELS[session.grid], CONTOUR_LABELS[session.contours]
    named = rect.width >= FULL_WIDTH * scale

    # Left: the menu and the view selector.
    imgui.set_cursor_pos(imgui.ImVec2(8.0 * scale, top))
    if icon_button(controls, "menu", menu_icon, "Menu", shortcut("toggle_menu")):
        session.toggle_menu()
    imgui.same_line(0.0, 14.0 * scale)
    for view, label in enumerate(VIEW_BUTTONS):
        if view:
            imgui.same_line(0.0, 2.0 * scale)
        chosen = session.view == view
        if view:
            colour = theme.team[view - 1]
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*colour.floats()))
        if button(
            controls,
            f"view/{VIEW_BUTTONS[view].lower().replace(' ', '')}",
            label,
            "Show the battlefield as "
            + ("the spectator sees it" if view == 0 else f"{label} sees it"),
            shortcut("cycle_view"),
            active=chosen,
        ):
            session.set_view(view)
        if view:
            imgui.pop_style_color()
    imgui.same_line(0.0, 14.0 * scale)
    overlays.draw_button(interface)
    imgui.same_line(0.0, 2.0 * scale)
    if button(
        controls,
        "true size",
        "True size",
        "Draw the ships at their size in metres, the ring at the hitbox and the wingspan "
        "the real one (off: never smaller than a minimum on screen)",
        shortcut("toggle_true_size"),
        active=session.true_size,
    ):
        session.toggle_true_size()
    imgui.same_line(0.0, 2.0 * scale)
    if button(
        controls,
        "grid",
        f"Grid: {grid}###grid" if named else "Grid###grid",  # one ID whatever the pattern
        "Faint dots fixed to the map, so movement shows where nothing else is near: "
        f"off, square, triangle or hex (click for the next). Now: {grid.lower()}",
        shortcut("cycle_grid"),
        active=session.grid != "off",
    ):
        session.cycle_grid()
    if session.aside is None:  # the hit range's arena is empty
        imgui.same_line(0.0, 2.0 * scale)
        if button(
            controls,
            "contours",
            f"Contours: {contours}###contours" if named else "Contours###contours",
            f"{CONTOUR_HELP} (click for the next). Now: {contours.lower()}",
            shortcut("cycle_contours"),
            active=session.contours != "off",
        ):
            session.cycle_contours()
    imgui.same_line(0.0, 14.0 * scale)
    if button(
        controls,
        "map panel",
        "Map / mode",
        "The map and mode panel: ships per team, the arena, the fields, the spawn rule, the "
        "lineup and the fog, with New map, Restart and Save map",
        shortcut("toggle_map_panel"),
        active=session.map_panel.open,
    ):
        session.toggle_map_panel()
    imgui.same_line(0.0, 2.0 * scale)
    if button(
        controls,
        "ship panel",
        "Ships",
        "The Ships panel: the ships' design inputs, solved to a card that plays from the next "
        "match, or live from the tick on screen",
        shortcut("toggle_tuning"),
        active=session.ships_panel.open,
    ):
        session.toggle_tuning()
    if not loop.replaying and rect.width >= MATCH_BUTTONS_WIDTH * scale:
        imgui.same_line(0.0, 14.0 * scale)
        if button(
            controls,
            "new map",
            "New map",
            "A new match under the next seed: the same settings, fields and spawns drawn again",
        ):
            session.new_map()
        imgui.same_line(0.0, 2.0 * scale)
        if button(controls, "restart", "Restart", "The same settings and seed, a fresh match"):
            session.restart()
    if session.aside is not None:
        imgui.same_line(0.0, 14.0 * scale)
        if button(controls, "leave range", "Leave the hit range", "Back to the match"):
            session.close_range()
    left_end = imgui.get_item_rect_max().x

    # Right: the speed controls.
    spacing = imgui.get_style().item_spacing.x
    labels = [TIME_SCALE_LABELS.get(value, f"×{value:g}") for value in TIME_SCALES]
    widths = [
        imgui.calc_text_size(label).x + 2 * imgui.get_style().frame_padding.x for label in labels
    ]
    right_width = 2 * row + spacing + 14.0 * scale + sum(widths) + 2.0 * scale * (len(widths) - 1)
    replay = loop.replaying and session.aside is None
    if replay:
        right_width += imgui.calc_text_size("REPLAY").x + 14.0 * scale
    imgui.set_cursor_pos(imgui.ImVec2(rect.width - right_width - 10.0 * scale, top))
    right_start = imgui.get_cursor_screen_pos().x
    if replay:
        imgui.align_text_to_frame_padding()
        imgui.text_disabled("REPLAY")
        imgui.same_line(0.0, 14.0 * scale)
    if loop.paused:
        if icon_button(controls, "play", play_icon, "Play", shortcut("toggle_pause")):
            session.toggle_pause()
    elif icon_button(controls, "pause", pause_icon, "Pause", shortcut("toggle_pause")):
        session.toggle_pause()
    imgui.same_line()
    if icon_button(
        controls,
        "step",
        step_icon,
        "One tick (while paused)",
        shortcut("single_step"),
        enabled=loop.paused,
    ):
        session.single_step()
    imgui.same_line(0.0, 14.0 * scale)
    for index, (value, label) in enumerate(zip(TIME_SCALES, labels, strict=True)):
        if index:
            imgui.same_line(0.0, 2.0 * scale)
        if button(
            controls,
            f"speed/{value:g}",
            label,
            f"Play at {value:g} times real time",
            "+ / -",
            active=loop.time_scale == value,
        ):
            session.set_time_scale(value)

    if session.show_fps and named:
        right_start = _frame_rate(interface, rect, right_start)
    if session.aside is None:
        _objective(interface, rect, left_end, right_start)
    imgui.end()


def _frame_rate(interface: Interface, rect, right: float) -> float:
    """The frame-rate readout, muted, ending 14 px left of `right`; returns where it starts."""
    session = interface.session
    line = session.frame_rate.text()
    draw = imgui.get_window_draw_list()
    size = imgui.calc_text_size(line)
    x = right - 14.0 * session.scale - size.x
    y = rect.y + 0.5 * (rect.height - size.y)
    draw.add_text(imgui.ImVec2(x, y), imgui.get_color_u32(imgui.Col_.text_disabled), line)
    return x


def boundary_label(frame) -> str:
    """The boundary for the top bar: its radius now as a share of the arena's,
    and its time to zero (whole seconds, rounded up); "edge closed" once it has passed 0
    (every ship is beyond it)."""
    share = frame.boundary_radius / max(frame.arena_radius, 1e-6)
    seconds = math.ceil(frame.boundary_time_to_zero - 1e-6)
    if share <= 0.0 and seconds <= 0:
        return "edge closed"
    return f"edge {100.0 * share:.0f}%, {clock(seconds)}"


def _objective(interface: Interface, rect, left: float, right: float) -> None:
    """The ships each team has left, the boundary and the clock, centred between the two
    groups; without room for all of it, the parts marked to go first are left out."""
    session = interface.session
    frame, theme, scale = session.frame, session.theme, session.scale
    draw = imgui.get_window_draw_list()
    bold = session.fonts.bold
    text = u32(theme.text)
    muted = imgui.get_color_u32(imgui.Col_.text_disabled)
    team = [u32(colour) for colour in theme.team]
    middle_y = rect.y + 0.5 * rect.height
    small = imgui.get_font_size()
    big = small * 1.35
    alive = [int(frame.ships.alive[frame.ships.team == side].sum()) for side in range(2)]
    boundary = boundary_label(frame)
    # Each part: the gap before it (pixels at scale 1), its text, colour, size and font, and
    # its place in the order the parts go in (0: it stays).
    parts = [
        (0.0, f"{alive[0]}", team[0], big, bold, 0),
        (0.0, "  :  ", text, big, bold, 0),
        (0.0, f"{alive[1]}", team[1], big, bold, 0),
        (10.0, "ships left", muted, small, None, 2),
        (16.0, boundary, text, small, None, 3),
        (22.0, clock(frame.clock), text, big, bold, 0),
        (0.0, f"  / {clock(frame.episode_length)}", muted, small, None, 1),
    ]
    widths = []
    for _, line, _, size, font, _ in parts:
        imgui.push_font(font, size)
        widths.append(imgui.calc_text_size(line).x)
        imgui.pop_font()
    room = right - left - 16.0 * scale
    for goes in range(4):
        shown = [(part, width) for part, width in zip(parts, widths) if not 0 < part[-1] <= goes]
        total = sum(width + scale * part[0] for part, width in shown)
        if total <= room:
            break
    x = max(0.5 * (rect.x + rect.right - total), left + 16.0 * scale)
    if x + total > right - 16.0 * scale:
        x = 0.5 * (left + right - total)
    for (gap, line, colour, size, font, _), width in shown:
        x += gap * scale
        imgui.push_font(font, size)
        height = imgui.get_text_line_height()
        draw.add_text(imgui.ImVec2(x, middle_y - 0.5 * height), colour, line)
        imgui.pop_font()
        if line is boundary:
            imgui.set_cursor_screen_pos(imgui.ImVec2(x, middle_y - 0.5 * height))
            imgui.invisible_button("boundary", imgui.ImVec2(width, height))
            tooltip(
                "The boundary holds at the arena's edge, then shrinks to nothing by the "
                "clock's end; beyond it a ship takes boundary damage. Shown: its radius "
                "now, as a share of the arena's, and its time to zero (m:ss)."
            )
        x += width
