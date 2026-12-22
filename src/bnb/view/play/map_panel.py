"""The Map / mode panel: the current match's map, edited beside the match.

From the top: **New map** (the same settings under the next seed, which redraws the fields
and the spawns), **Restart match** (the same settings and seed) and **Save map** (the menu's
Maps page, starting from this match); then the map form (`interface.map_form`): ships per
team, a row per map setting and the ship card's line. An edit changes the session's settings
for the next match (`Session.settings`), so **New map** and **Restart match** are what show
it; the match on screen plays on as it was dealt. Opens with F3 or the top bar's
**Map / mode**.
"""

import math
from typing import TYPE_CHECKING

from imgui_bundle import imgui

from .interface.controls import button
from .interface.layout import MARGIN, TOP_BAR, Rect
from .interface.map_form import MapForm, draw_card, draw_fleets, draw_rows

if TYPE_CHECKING:
    from .interface.interface import Interface

PANEL_WIDTH = 400.0  # pixels at interface scale 1
BUTTON_HELP = dict(
    new_map="A new match under the next seed: the fields and the spawns are drawn again, "
    "with the settings as they are here",
    restart="The same settings and seed again, a fresh match",
    save="Save this match's map under a name (the menu's Maps page)",
)


class MapPanel:
    """open: whether the window shows; `window`: where it was last drawn; `form`: the
    session's settings as the rows edit them, made again when they change elsewhere
    (`source`: the settings the form shows); `message`: why the last edit was refused."""

    def __init__(self) -> None:
        self.open = False
        self.window: Rect | None = None
        self.form: MapForm | None = None
        self.source = None
        self.message = ""

    def show(self, session) -> MapForm:
        """The form of the session's settings (a new one when they changed elsewhere: a new
        match, the menu)."""
        if self.source is not session.settings:
            self.form, self.source = MapForm.of(session.settings), session.settings
            self.message = ""
        return self.form

    def apply(self, session) -> None:
        """Make the form the session's settings for the next match (the seed, the agents and
        their temperatures stay); a form no match takes is refused with `message`."""
        current = session.settings
        try:
            session.settings = self.form.match(current.seed, current.agents, current.temperatures)
        except ValueError as error:
            self.message = str(error)
            return
        self.source, self.message = session.settings, ""

    def draw(self, interface: Interface) -> None:
        """The window, in the current ImGui frame."""
        if not self.open:
            return
        session = interface.session
        scale = session.scale
        width, height = imgui.get_io().display_size
        panel = min(PANEL_WIDTH * scale, width - 2.0 * MARGIN * scale)
        top = (TOP_BAR + 2.0 * MARGIN) * scale
        # Beside the fleets card at first, clear of the selection card on the right.
        beside = interface.layout().fleets.right + MARGIN * scale
        imgui.set_next_window_pos((min(beside, width - panel), top), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(
            (panel, max(0.6 * (height - top), 0.0)), imgui.Cond_.first_use_ever
        )
        imgui.set_next_window_size_constraints((0.0, 0.0), (math.inf, max(height - top, 0.0)))
        expanded, self.open = imgui.begin("Map / mode###map panel", self.open)
        position, size = imgui.get_window_pos(), imgui.get_window_size()
        self.window = Rect(position.x, position.y, size.x, size.y)
        if expanded:
            form = self.show(session)
            self._buttons(interface)
            changed = draw_fleets(interface, "map", form)
            changed |= draw_rows(interface, "map", form)
            changed |= draw_card(interface, "map", form)
            if changed:
                self.apply(session)
            if self.message:
                imgui.text_wrapped(self.message)
        imgui.end()

    def _buttons(self, interface: Interface) -> None:
        session, controls = interface.session, interface.controls
        if button(controls, "map/new map", "New map", BUTTON_HELP["new_map"]):
            session.new_map()
        imgui.same_line()
        if button(controls, "map/restart", "Restart match", BUTTON_HELP["restart"]):
            session.restart()
        imgui.same_line()
        if button(controls, "map/save", "Save map", BUTTON_HELP["save"]):
            interface.menu.show("maps")
        if session.settings != session.loop.settings:
            imgui.text_disabled("Changed: New map or Restart match plays it")
        else:
            imgui.text_disabled("A change applies from the next match")
        imgui.separator()
