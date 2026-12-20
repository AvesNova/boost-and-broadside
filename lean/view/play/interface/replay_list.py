"""The menu's Replays page: the saved matches (`lean.view.replays`), newest first, each with
its length and its file's size. **Open** (or a double click) plays the chosen one in place of
what is on screen; **Delete** deletes its file, after a popup asks. The page reads the
directory when it opens and after a delete, not every frame.

The page's actions (`open`, `choose`, `play`, `delete`) are plain methods, so a test runs
them without a frame.
"""

from typing import TYPE_CHECKING

from imgui_bundle import imgui

from ...replays import Entry
from .controls import button
from .text import clock

if TYPE_CHECKING:
    from .interface import Interface
    from .menus import Menu

DELETE = "Delete the replay?###delete replay"
ROWS = 10  # the list's height, in rows
BYTES_PER_MEGABYTE = 1e6


def size_text(size: int) -> str:
    """A file's size in megabytes ("2.4 MB")."""
    return f"{size / BYTES_PER_MEGABYTE:.1f} MB"


class ReplayList:
    """The Replays page's state: the directory's replays as last read (`entries`, newest
    first), the chosen one's name (None: none) and the page's message."""

    def __init__(self, session) -> None:
        self.session = session
        self.entries: list[Entry] = []
        self.chosen: str | None = None
        self.message = ""

    def open(self) -> None:
        """Read the directory (the menu opens the page): the newest replay is chosen, and
        the files that do not read are counted in the message."""
        self.read()
        self.chosen = self.entries[0].name if self.entries else None
        problems = self.session.replays.problems()
        self.message = f"{len(problems)} files here do not read: {problems[0]}" if problems else ""

    def read(self) -> None:
        """Read the directory again; the chosen replay stays chosen while its file does."""
        self.entries = self.session.replays.entries()
        if self.chosen not in {entry.name for entry in self.entries}:
            self.chosen = None

    @property
    def chosen_entry(self) -> Entry | None:
        """The chosen replay's entry, if one is chosen."""
        return next((entry for entry in self.entries if entry.name == self.chosen), None)

    # Actions --------------------------------------------------------------------------

    def choose(self, name: str) -> None:
        """Choose a replay by name."""
        self.chosen, self.message = name, ""

    def play(self) -> bool:
        """Open the chosen replay in the session (the menu closes); a file that does not
        read shows as the page's message. Returns whether it opened."""
        entry = self.chosen_entry
        if entry is None:
            self.message = "choose a replay"
            return False
        if not self.session.open_replay(entry.path):
            self.message = self.session.notice
            return False
        return True

    def delete(self) -> None:
        """Delete the chosen replay's file; the one after it in the list is chosen next."""
        entry = self.chosen_entry
        if entry is None:
            return
        try:
            self.session.replays.delete(entry.name)
        except (ValueError, OSError) as error:
            self.message = str(error)
            return
        index = self.entries.index(entry)
        self.read()
        later = self.entries[min(index, len(self.entries) - 1) :]
        self.chosen = later[0].name if later else None
        self.message = f"deleted {entry.name}"

    # Drawing --------------------------------------------------------------------------

    def draw(self, interface: Interface, menu: Menu) -> None:
        """The page: the list (recorded as `replays/<row>`), `replays/open`, `replays/delete`
        and its popup's `replays/delete/confirm` and `replays/delete/cancel`."""
        session, controls = self.session, interface.controls
        menu._title("Replays")
        if not self.entries:
            imgui.text_disabled(f"no replays in {session.replays.directory} yet")
        else:
            imgui.text_disabled(str(session.replays.directory))
        imgui.begin_child(
            "replay list",
            imgui.ImVec2(0.0, ROWS * imgui.get_frame_height_with_spacing()),
            imgui.ChildFlags_.borders,
        )
        if imgui.begin_table("replays", 3, imgui.TableFlags_.sizing_stretch_prop):
            imgui.table_setup_column("replay", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("length", imgui.TableColumnFlags_.width_fixed)
            imgui.table_setup_column("size", imgui.TableColumnFlags_.width_fixed)
            for row, entry in enumerate(self.entries):
                imgui.table_next_row()
                imgui.table_next_column()
                flags = (
                    imgui.SelectableFlags_.span_all_columns
                    | imgui.SelectableFlags_.allow_double_click
                )
                if imgui.selectable(entry.name, entry.name == self.chosen, flags)[0]:
                    self.choose(entry.name)
                    if imgui.is_mouse_double_clicked(0):
                        self.play()
                controls.record(f"replays/{row}")
                imgui.table_next_column()
                imgui.text(clock(entry.seconds))
                imgui.table_next_column()
                imgui.text(size_text(entry.size))
            imgui.end_table()
        imgui.end_child()
        imgui.begin_disabled(self.chosen_entry is None)
        if button(controls, "replays/open", "Open", "Watch the chosen replay"):
            self.play()
        imgui.same_line()
        if button(controls, "replays/delete", "Delete", "Delete the chosen replay's file"):
            imgui.open_popup(DELETE)
        imgui.end_disabled()
        self._confirm_delete(interface)
        imgui.same_line()
        if button(controls, "menu/back", "Back"):
            menu.page = "main"
        if self.message:
            imgui.spacing()
            imgui.text_wrapped(self.message)

    def _confirm_delete(self, interface: Interface) -> None:
        """The modal that asks before **Delete** deletes a replay's file."""
        if not imgui.begin_popup_modal(DELETE, None, imgui.WindowFlags_.always_auto_resize)[0]:
            return
        controls = interface.controls
        imgui.text(f"Delete the replay {self.chosen}?")
        if button(controls, "replays/delete/confirm", "Delete##confirm"):
            self.delete()
            imgui.close_current_popup()
        imgui.same_line()
        if button(controls, "replays/delete/cancel", "Cancel"):
            imgui.close_current_popup()
        imgui.end_popup()
