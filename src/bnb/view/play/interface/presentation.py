"""The interface of a video (`bnb.view.video`): the window's top bar without its controls (the
view, the objective, the match's title), the minimap card, the kill feed, a label on each
collision and, on the last frame, the result card. Nothing here takes input."""

from typing import TYPE_CHECKING

import numpy as np
from imgui_bundle import imgui

from ... import marks
from . import cards, kill_feed, minimap, top_bar
from .controls import u32
from .layout import Layout, Rect
from .style import FONT_SIZE
from .text import TEAM_NAMES, clock

if TYPE_CHECKING:
    from .interface import Interface


def draw(interface: Interface, title: str, show_result: bool) -> None:
    """A video frame's interface. title: a short description of the match (right of the bar);
    show_result: the result card shows once the match has one."""
    session = interface.session
    width, height = imgui.get_io().display_size
    layout = Layout(
        width, height, session.scale, frozenset({"minimap"}), selected=False, scrubbed=False
    )
    top_bar.draw_title(interface, layout, title)
    minimap.draw(interface, layout, controls=False)
    kill_feed.draw(interface, layout)
    _collisions(session)
    if show_result and session.loop.frames[session.loop.position].result >= 0:
        _result(session, layout)


def _collisions(session) -> None:
    """The damage the two ships of each collision took, beside its ring."""
    theme, scale, loop = session.theme, session.scale, session.loop
    now = loop.frames[loop.position].clock
    draw_list = imgui.get_background_draw_list()
    for mark in marks.marks_at(loop.frames, loop.position):
        if mark.kind != "collision":
            continue
        px, py = session.camera.pixel(mark.x, mark.y)
        draw_list.add_text(
            imgui.ImVec2(px + 24.0 * scale, py - 22.0 * scale),
            u32(theme.outline, marks.fade(mark, now)),
            f"collision {mark.damage[0]:.0f} / {mark.damage[1]:.0f}",
        )


def result_text(frame) -> tuple[str, str]:
    """The result card's two lines (the last frame of a match)."""
    ships = frame.ships
    left = [int(np.sum(ships.alive & (ships.team == team))) for team in range(2)]
    when = clock(frame.clock)
    head = "Draw" if frame.result == 2 else f"{TEAM_NAMES[frame.result]} wins"
    if min(left) == 0:
        how = f"wipe at {when}"
    elif left[0] != left[1]:
        how = f"clock: {left[0]} - {left[1]} ships alive"
    else:
        how = f"clock: {left[0]} - {left[1]}, decided on shield"
    return head, how


def _result(session, layout: Layout) -> None:
    """The result, under the top bar, off the action."""
    theme, scale = session.theme, session.scale
    frame = session.loop.frames[session.loop.position]
    colour = theme.text if frame.result == 2 else theme.team[frame.result]
    head, how = result_text(frame)
    big = 2.0 * FONT_SIZE * scale
    imgui.push_font(session.fonts.bold, big)
    head_size = imgui.calc_text_size(head)
    imgui.pop_font()
    how_size = imgui.calc_text_size(how)
    width = max(head_size.x, how_size.x) + 48.0 * scale
    height = head_size.y + how_size.y + 40.0 * scale
    rect = Rect(0.5 * (layout.width - width), layout.top_bar.bottom + 16.0 * scale, width, height)
    cards.window("###result", rect)
    draw_list = imgui.get_window_draw_list()
    imgui.push_font(session.fonts.bold, big)
    middle, top = rect.x + 0.5 * width, rect.y + 14.0 * scale
    draw_list.add_text(imgui.ImVec2(middle - 0.5 * head_size.x, top), u32(colour), head)
    imgui.pop_font()
    top += head_size.y + 6.0 * scale
    draw_list.add_text(imgui.ImVec2(middle - 0.5 * how_size.x, top), u32(theme.text), how)
    imgui.end()
