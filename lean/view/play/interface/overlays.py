"""The overlays submenu: the top bar's Overlays button opens it under the button (a click
elsewhere closes it). It lists the overlays the frames on screen hold arrays for
(`lean.view.play.overlays`), each with a checkbox and, for a side's arrays, the team whose it
draws; whose arrays (the default, or a team); and the truth beside them.

The readouts (the policy, the critic's values, the shot outcome, the incoming hit, the seen
head, the enemy's action) are in the selection card (`inspector`)."""

from typing import TYPE_CHECKING

from imgui_bundle import imgui

from ..overlays import HELP, LABELS, PHYSICS, TRUTH
from .controls import button, tooltip
from .text import TEAM_NAMES

if TYPE_CHECKING:
    from .interface import Interface

POPUP = "overlays popup"


def draw_button(interface: Interface) -> None:
    """The top bar's Overlays button (shown chosen while an overlay is on) and its
    submenu."""
    session, controls = interface.session, interface.controls
    if button(
        controls,
        "overlays",
        "Overlays",
        "Draw what the sides know and predict, beside what is true",
        active=bool(session.active_overlays()),
    ):
        imgui.open_popup(POPUP)
    low = imgui.get_item_rect_min()
    high = imgui.get_item_rect_max()
    imgui.set_next_window_pos(imgui.ImVec2(low.x, high.y + 4.0 * session.scale))
    if imgui.begin_popup(POPUP):
        _submenu(interface)
        imgui.end_popup()


def _team_text(interface: Interface, team: int) -> None:
    theme = interface.session.theme
    imgui.same_line()
    imgui.text_colored(imgui.ImVec4(*theme.team[team].floats()), f"({TEAM_NAMES[team]})")


def _choice(controls, name: str, label: str, chosen: bool, help: str) -> bool:
    imgui.same_line(0.0, 2.0)
    return button(controls, name, label, help, active=chosen)


def _submenu(interface: Interface) -> None:
    session, controls = interface.session, interface.controls
    settings, reading = session.overlays, session.overlay_reading()
    imgui.push_font(session.fonts.bold, 0.0)
    imgui.text("Overlays")
    imgui.pop_font()
    imgui.separator()
    offered = reading.offered()
    for name in offered:
        changed, _ = imgui.checkbox(f"{LABELS[name]}##overlay {name}", name in settings.enabled)
        controls.record(f"overlays/{name}")
        tooltip(HELP[name])
        if changed:
            session.toggle_overlay(name)
        team = session.overlay_provider(name)
        if name not in PHYSICS and team is not None:
            _team_text(interface, team)
    if offered == PHYSICS:
        imgui.text_disabled("No side has anything to show")
        tooltip(
            "A network side predicts; in a fogged match every side remembers the enemies "
            "it does not see"
        )
    providing = sorted({team for name in offered for team in reading.providing(name)})
    if providing:
        imgui.separator()
        imgui.align_text_to_frame_padding()
        imgui.text_disabled("Whose")
        if _choice(
            controls,
            "overlays/side/default",
            "Default",
            settings.side is None,
            "The selected ship's side when it has this, else the other side",
        ):
            session.set_overlay_side(None)
        for team in providing:
            if _choice(
                controls,
                f"overlays/side/team{team}",
                TEAM_NAMES[team],
                settings.side == team,
                f"Draw what {TEAM_NAMES[team]} knows and predicts",
            ):
                session.set_overlay_side(team)
    if any(name in offered for name in TRUTH):
        changed, value = imgui.checkbox("Show the truth##overlay truth", settings.truth)
        controls.record("overlays/truth")
        tooltip(
            "The true positions beside the ghosts, and whether an enemy sees the ship "
            "beside the seen head"
        )
        if changed:
            settings.truth = value
