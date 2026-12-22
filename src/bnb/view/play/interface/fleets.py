"""The fleets card (left): one section per team, headed by the team's agent (the match
settings' `agents`: the scripted agent, or a network's short name), with a row per ship: its
type, shield and energy bars, and alive or dead ("you" on the ship the player flies). The
teams may differ in size. Clicking a row selects its ship. A team's agent is changed in its
heading, with the New match page's control (`agents.agent_control`): choosing scripted, or
Enter on a typed `net:` spec, plays it from the tick on screen (`Session.set_side`); a spec
that does not load stays in the box to be corrected; a run chosen from the runs dropdown
beside the box plays its latest checkpoint the same way. Under a network's agent is its
sampling temperature (`agents.temperature_control`), which plays from the tick on screen
when the slider is let go (`Session.set_temperature`). A network that the game process
found was trained on another game than the match (`loop.warnings`) has a mark before its
agent, with the differences in its tooltip. The card is wide enough for the longest ship
name (`width`), whose column both teams share, so their bars line up."""

from typing import TYPE_CHECKING

import numpy as np
from imgui_bundle import imgui

from ...match import SCRIPTED, side_name
from ..selection import Selection
from . import cards
from .agents import agent_control, agent_kind, temperature_control
from .controls import bar, right_edge, tooltip, u32
from .layout import FLEETS_WIDTH
from .text import TEAM_NAMES, ship_name

if TYPE_CHECKING:
    from .interface import Interface
    from .layout import Layout

BAR_WIDTH = 46.0
BAR_HEIGHT = 6.0
STATES = ("alive", "dead", "you")  # what a row's last column reads ("you": the flown ship)
AGENT_WIDTH = 150.0  # the agent dropdown, pixels at scale 1
WARNING_MARK = "(!)"  # before the agent of a network trained on another game
WARNING_HELP = "Trained on another game than this match (the side plays all the same):"


def side_label(loop, team: int) -> str:
    """A team's agent as the card and the selection card name it."""
    return side_name(loop.sides[team])


def warning_text(differences: tuple[str, ...]) -> str:
    """The warning mark's tooltip: one line per difference between the network's training
    game and the match, each the trained value then the match's."""
    return "\n".join([WARNING_HELP, *(f"  {difference}" for difference in differences)])


def mark_width() -> float:
    """The room the warning mark takes before an agent's dropdown, in pixels."""
    return imgui.calc_text_size(WARNING_MARK).x + imgui.get_style().item_spacing.x


def warning_mark(interface: Interface, team: int) -> None:
    """The mark before the agent of a team whose network was trained on another game,
    recorded as `fleet/team<team>/warning`; the tooltip names the differences. Nothing for
    any other side."""
    session = interface.session
    differences = session.loop.warnings[team]
    if not differences:
        return
    imgui.align_text_to_frame_padding()
    imgui.text_colored(imgui.ImVec4(*session.theme.selection.floats()), WARNING_MARK)
    interface.controls.record(f"fleet/team{team}/warning")
    tooltip(warning_text(differences))
    imgui.same_line()


def side_control(interface: Interface, team: int) -> None:
    """A team's agent control in its heading. The dropdown shows the agent playing; a spec
    typed or chosen is kept in `interface.typed_sides` until the match plays it, so one the
    game process refuses is still there to correct."""
    session = interface.session
    loop = session.loop
    playing = loop.sides[team]
    typed = interface.typed_sides[team]
    if typed is not None and typed.strip() == playing:
        typed = None  # the match plays it now
    spec, entered = agent_control(
        interface.controls,
        f"fleet/team{team}/agent",
        team,
        playing if typed is None else typed,
        AGENT_WIDTH * session.scale,
        interface.runs,
        preview=side_label(loop, team) if typed is None else agent_kind(typed),
        inline=False,
    )
    if entered:
        session.set_side(team, spec.strip())
    interface.typed_sides[team] = None if spec == playing else spec
    if playing != SCRIPTED:
        side_temperature(interface, team)


def side_temperature(interface: Interface, team: int) -> None:
    """A network side's temperature slider, under its agent. It shows the temperature asked
    for (the match's, once the game process has answered), or the value under the mouse
    while it is dragged (`interface.dragged_temperatures`); letting go plays it from the tick
    on screen."""
    session = interface.session
    dragged = interface.dragged_temperatures[team]
    asked = session.loop.wanted[0].temperatures[team]
    value, released = temperature_control(
        interface.controls, f"fleet/team{team}/agent", asked if dragged is None else dragged, -1.0
    )
    interface.dragged_temperatures[team] = None if released or value == asked else value
    if released:
        session.set_temperature(team, value)


def draw(interface: Interface, layout: Layout) -> None:
    """The fleets card, or its tab."""
    session, controls = interface.session, interface.controls
    if "fleets" not in interface.open:
        cards.tab(interface, "fleets", layout.fleets)
        return
    loop, frame, theme, scale = session.loop, session.frame, session.theme, session.scale
    cards.window("###fleets", layout.fleets, fit_height=True)
    cards.header(interface, "fleets", "Fleets")
    ships = frame.ships
    track = u32(theme.panel_line)
    names = name_width(ships)
    for team in range(2):
        right = right_edge()
        draw_list = imgui.get_window_draw_list()
        position = imgui.get_cursor_screen_pos()
        row = imgui.get_frame_height()
        swatch = 0.55 * row
        draw_list.add_rect_filled(
            imgui.ImVec2(position.x, position.y + 0.5 * (row - swatch)),
            imgui.ImVec2(position.x + swatch, position.y + 0.5 * (row + swatch)),
            u32(theme.team[team]),
            2.0 * scale,
        )
        imgui.dummy(imgui.ImVec2(swatch, row))
        imgui.same_line()
        imgui.push_font(session.fonts.bold, 0.0)
        imgui.align_text_to_frame_padding()
        imgui.text(TEAM_NAMES[team])
        imgui.pop_font()
        mark = mark_width() if loop.warnings[team] else 0.0
        imgui.same_line(max(right - AGENT_WIDTH * scale - mark, 0.0))
        warning_mark(interface, team)
        side_control(interface, team)
        flags = imgui.TableFlags_.sizing_fixed_fit | imgui.TableFlags_.no_pad_outer_x
        if imgui.begin_table(f"team {team}", 4, flags):
            # As wide as the longest name of either team, so both teams' bars line up.
            imgui.table_setup_column("ship", imgui.TableColumnFlags_.width_fixed, names)
            for index in (int(ship) for ship in np.flatnonzero(ships.team == team)):
                imgui.table_next_row()
                imgui.table_next_column()
                selected = session.selection == Selection("ship", index)
                label = ship_name(ships.team, ships.ship_type, index)
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*theme.team[team].floats()))
                clicked = imgui.selectable(
                    f"{label}##ship{index}",
                    selected,
                    imgui.SelectableFlags_.span_all_columns | imgui.SelectableFlags_.allow_overlap,
                )[0]
                imgui.pop_style_color()
                controls.record(f"fleet/ship/{index}")
                if clicked:
                    session.select(Selection("ship", index))
                alive = bool(ships.alive[index])
                for value, colour in (
                    (ships.shield[index], theme.shield[team]),
                    (ships.energy[index], theme.energy),
                ):
                    imgui.table_next_column()
                    corner = imgui.get_cursor_screen_pos()
                    height = BAR_HEIGHT * scale
                    width = BAR_WIDTH * scale
                    line = imgui.get_text_line_height()
                    bar(
                        imgui.get_window_draw_list(),
                        corner.x,
                        corner.y + 0.5 * (line - height),
                        width,
                        height,
                        float(value) if alive else 0.0,
                        u32(colour),
                        track,
                    )
                    imgui.dummy(imgui.ImVec2(width, line))
                imgui.table_next_column()
                if loop.pilot == index and alive:
                    imgui.text(STATES[2])
                else:
                    imgui.text_disabled(STATES[0] if alive else STATES[1])
            imgui.end_table()
        if team == 0:
            imgui.spacing()
    imgui.end()


def name_width(ships) -> float:
    """The widest ship name's width, in pixels (the type's name and the slot)."""
    return max(
        imgui.calc_text_size(ship_name(ships.team, ships.ship_type, i)).x
        for i in range(len(ships.team))
    )


def width(interface: Interface) -> float:
    """The fleets card's width at interface scale 1: FLEETS_WIDTH, or wider so that a row
    holds its ship's whole name (the type's and the slot's) beside the bars and the state,
    and a team's heading its agent's dropdown."""
    session = interface.session
    ships, scale = session.frame.ships, session.scale
    style = imgui.get_style()

    def text(value: str) -> float:
        return imgui.calc_text_size(value).x

    padding = 2.0 * style.window_padding.x + style.scrollbar_size
    row = (
        name_width(ships)
        + 2.0 * BAR_WIDTH * scale
        + max(text(state) for state in STATES)
        + 3.0 * 2.0 * style.cell_padding.x  # between the four columns
        + padding
    )
    heading = (
        imgui.get_frame_height()
        + max(text(f"{name}  ") for name in TEAM_NAMES)
        + (mark_width() if any(session.loop.warnings) else 0.0)
        + AGENT_WIDTH * scale
        + padding
    )
    return max(FLEETS_WIDTH, row / scale, heading / scale)
