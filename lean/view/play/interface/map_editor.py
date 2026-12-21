"""The menu's Maps page: make, edit, save, rename, delete and play maps (`lean.view.maps`).

A dropdown chooses what the form starts from: this match (its settings, the Map / mode
panel's changes included), the game's own map, or a saved map. The form is the map form
(`map_form`): ships per team and a row per map setting, then the map's ship card in one line
("Ships: tuned, N values differ", with **Clear**; the Ships panel edits it). Below it, the
name and where the map is saved (yours, in the user's configuration directory; or the
project's, tracked in git), and **Save** (a new map, or the chosen saved map again when the
name is its own: editing it, and moving it when the place changed), **Rename**, **Delete**
(after a popup asks) and **Play** (a new match on the form, saved or not, with the current
match's seed and agents).
A saved map shows on the New match page and starts with `--map NAME`.

The page's actions (`choose`, `save`, `rename`, `delete`, `play`) are plain methods, so a
test runs them without a frame.
"""

from typing import TYPE_CHECKING

from imgui_bundle import imgui

from ...maps import DEFAULT, PLACE_LABELS, PLACES, Map
from .controls import button
from .map_form import LABEL_WIDTH, MapForm, draw_card, draw_fleets, draw_rows

if TYPE_CHECKING:
    from .interface import Interface
    from .menus import Menu

THIS_MATCH = "this match"  # the dropdown's first entry
DELETE = "Delete the map?###delete map"
PLACE_TITLES = {"user": "Yours", "project": "In the project"}


class MapEditor:
    """The Maps page's state: what the form started from (`chosen`: THIS_MATCH or a map's
    name), the form, the name and the place a save writes to, and the page's message."""

    def __init__(self, session) -> None:
        self.session = session
        self.chosen = THIS_MATCH
        self.form: MapForm | None = None
        self.name = ""
        self.place = PLACES[0]
        self.message = ""
        self._saved: list[Map] = []

    def open(self) -> None:
        """Start from this match (the menu opens the page), and say which files do not read."""
        self._saved = self.session.maps.saved()
        self.choose(THIS_MATCH)
        problems = self.session.maps.problems()
        self.message = "; ".join(f"unreadable: {problem}" for problem in problems)

    def choose(self, name: str) -> None:
        """Start the form from this match or from a map by name; fails for an unknown name."""
        session = self.session
        if name == THIS_MATCH:
            self.form, self.name, self.place = MapForm.of(session.settings), "", PLACES[0]
        else:
            game_map = session.maps.find(name)
            self.form = MapForm.of(game_map)
            self.name = game_map.name if game_map.saved else ""
            self.place = game_map.place if game_map.saved else PLACES[0]
        self.chosen, self.message = name, ""

    @property
    def chosen_saved(self) -> bool:
        """Whether the form started from a saved map."""
        return any(game_map.name == self.chosen for game_map in self._saved)

    # Actions --------------------------------------------------------------------------

    def save(self) -> None:
        """Save the form under the name, to the place: the chosen saved map again when the
        name is its own (moved when the place changed); a new map otherwise."""
        maps = self.session.maps
        name = self.name.strip()
        replacing = self.chosen if self.chosen_saved and name == self.chosen else None
        try:
            path = maps.save(self.form.map(name, self.place), replacing=replacing)
        except (ValueError, OSError) as error:
            self.message = str(error)
            return
        self._saved = maps.saved()
        self.chosen = name
        self.message = f"saved {path}"

    def rename(self) -> None:
        """Give the chosen saved map the typed name."""
        maps = self.session.maps
        name = self.name.strip()
        try:
            path = maps.rename(self.chosen, name)
        except (ValueError, OSError) as error:
            self.message = str(error)
            return
        self._saved = maps.saved()
        self.message = f"renamed {self.chosen} to {name}: {path}"
        self.chosen = name

    def delete(self) -> None:
        """Delete the chosen saved map; the form stays, as an unsaved map."""
        try:
            self.session.maps.delete(self.chosen)
        except (ValueError, OSError) as error:
            self.message = str(error)
            return
        self._saved = self.session.maps.saved()
        self.message = f"deleted {self.chosen}"
        self.chosen = THIS_MATCH

    def play(self) -> None:
        """A new match on the form, with the current match's seed, agents and
        temperatures."""
        session = self.session
        current = session.settings
        try:
            settings = self.form.match(current.seed, current.agents, current.temperatures)
        except ValueError as error:
            self.message = str(error)
            return
        if not session.new_match(settings):
            self.message = session.notice

    # Drawing --------------------------------------------------------------------------

    def draw(self, interface: Interface, menu: Menu) -> None:
        """The page."""
        session, controls = self.session, interface.controls
        scale = session.scale
        menu._title("Maps")
        label_width = LABEL_WIDTH * scale

        def label(text: str) -> None:
            imgui.align_text_to_frame_padding()
            imgui.text(text)
            imgui.same_line(label_width)

        label("Start from")
        self._choice(interface)
        imgui.separator()
        draw_fleets(interface, "maps", self.form)
        draw_rows(interface, "maps", self.form)
        draw_card(interface, "maps", self.form)
        imgui.separator()
        label("Name")
        imgui.set_next_item_width(-1.0)
        _, self.name = imgui.input_text_with_hint("##map name", "lowercase-with-hyphens", self.name)
        controls.record("maps/name")
        label("Saved")
        for place in PLACES:
            where = session.maps.directories[place]
            if button(
                controls,
                f"maps/place/{place}",
                PLACE_TITLES[place],
                str(where),
                active=self.place == place,
            ):
                self.place = place
            imgui.same_line()
        imgui.new_line()
        imgui.spacing()
        if button(controls, "maps/save", "Save", "Save the form under the name"):
            self.save()
        imgui.same_line()
        imgui.begin_disabled(not self.chosen_saved)
        if button(controls, "maps/rename", "Rename", "Give the chosen saved map the name"):
            self.rename()
        imgui.same_line()
        if button(controls, "maps/delete", "Delete", "Delete the chosen saved map"):
            imgui.open_popup(DELETE)
        imgui.end_disabled()
        self._confirm_delete(interface)
        imgui.same_line()
        if button(controls, "maps/play", "Play", "A new match on the form, saved or not"):
            self.play()
        imgui.same_line()
        if button(controls, "menu/back", "Back"):
            menu.page = "main"
        if self.message:
            imgui.spacing()
            imgui.text_wrapped(self.message)

    def _choice(self, interface: Interface) -> None:
        """The dropdown of what the form starts from, recorded as `maps/start from` and
        `maps/start from/<name>`."""
        controls = interface.controls
        imgui.set_next_item_width(-1.0)
        entries = [(THIS_MATCH, "This match")]
        entries += [
            (game_map.name, f"{game_map.name} ({PLACE_LABELS[game_map.place]})")
            for game_map in (DEFAULT, *self._saved)
        ]
        shown = dict(entries).get(self.chosen, self.chosen)
        opened = imgui.begin_combo("##start from", shown, imgui.ComboFlags_.height_largest)
        controls.record("maps/start from")
        if opened:
            for name, title in entries:
                if imgui.selectable(title, name == self.chosen)[0]:
                    try:
                        self.choose(name)
                    except ValueError as error:
                        self.message = str(error)
                controls.record(f"maps/start from/{name}")
            imgui.end_combo()

    def _confirm_delete(self, interface: Interface) -> None:
        """The modal that asks before **Delete** deletes a saved map's file."""
        if not imgui.begin_popup_modal(DELETE, None, imgui.WindowFlags_.always_auto_resize)[0]:
            return
        controls = interface.controls
        imgui.text(f"Delete the map {self.chosen}?")
        if button(controls, "maps/delete/confirm", "Delete##confirm"):
            self.delete()
            imgui.close_current_popup()
        imgui.same_line()
        if button(controls, "maps/delete/cancel", "Cancel"):
            imgui.close_current_popup()
        imgui.end_popup()
