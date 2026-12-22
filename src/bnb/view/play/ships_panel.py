"""The Ships panel: the ships' tuning, edited beside the match (F2, or the top bar's
**Ships**). A second front on the web tool's solver (bnb.tool.design): the same design
inputs, profiles, units, warnings and saved designs.

What it edits is the one match description's ship card (`MatchSettings.card`: by ship type,
the card fields that differ from the game's own). The panel's state is a design, as the web
page's: a profile and a value per design input. Every change is solved to a card row in the
solver process (`Solver`: bnb.tool.worker in a process of its own, started when the panel
first opens; a solve takes seconds and swaps the process's card, so it runs neither in the
window nor in the game process), and the solved row's differences become the session's
settings for the next match, as the Map / mode panel's edits do. With **Live** on, each solved
row also plays from the tick on screen (`Session.retune`: a branch of the match).

From the top: the solver's status (starting, solving with its progress, solved, or why a
design has no solution) and the design's warnings; the profile and the units; **Reset** (the
game's own ships), **Restart match** (the session's settings from the deal: the tuned card)
and the **Live** switch; the name box with **Save design** and the **Load design** list (the
web tool's saved designs: bnb.tool.saved); the **Hit test** section (`hit_testing`, with the live
hit range); then the rows.

The rows are generated from the solver's "ready" message (`design.inputs` of the profile), in
its order, under a header per group: a label, a slider over the input's range (logarithmic
when the range is relative to the reference), a number box and the unit; a read-out is shown
and not set. A row's tooltip has its label, unit, source and reference value. No row is
written here: a design input added to bnb.game.tuning shows by itself.

When the session's card changes elsewhere (a map with a card is chosen, a replay opened,
Clear on the Map / mode panel), the values are derived again from the card's row, as
`MapPanel.show` derives its form: the solver measures the design the row flies.
"""

import dataclasses
import math
import multiprocessing
from typing import TYPE_CHECKING

from imgui_bundle import imgui

from bnb.tool import worker
from bnb.tool.saved import Saved

from ..match import SCRIPTED, card_differences
from .hit_testing import DEFLECTOR, HitTest
from .interface import sliders
from .interface.controls import button, switch, tooltip
from .interface.layout import MARGIN, TOP_BAR, Rect
from .interface.map_form import card_line

if TYPE_CHECKING:
    from .interface.interface import Interface

PANEL_WIDTH = 440.0  # pixels at interface scale 1
ERROR = imgui.ImVec4(0.85, 0.25, 0.25, 1.0)
WARNING = imgui.ImVec4(0.85, 0.65, 0.25, 1.0)
SOLVE_INTERVAL = 0.2  # seconds between two solves asked while one is still running (a drag)
MOVED = 1e-9  # a value this far from its reference (relative) is moved (design.solve's rule)
STOPPED = "the solver process stopped"
NETWORK_NOTE = (
    "A network side was trained on the game's own ships: under a tuned card it plays "
    "outside its training."
)
HELP = dict(
    reset="The game's own ships: every input back at its reference, no tuned card",
    restart="The session's settings from the deal, with the ships as they are here",
    live="On: every solved design also plays from the tick on screen (a branch: what was "
    "played after it is replaced). Off: a design plays from the next match",
    save="Save this design under the name, with the web tool's saved designs",
    load="Open a saved design (the web tool's, or one saved here)",
)


class Solver:
    """The solver process (bnb.tool.worker.serve) and the connection to it."""

    def __init__(self) -> None:
        context = multiprocessing.get_context("spawn")
        self.connection, theirs = context.Pipe()
        self.process = context.Process(target=worker.serve, args=(theirs,), daemon=True)
        self.process.start()
        theirs.close()

    def send(self, request: dict) -> None:
        """Ask the process (bnb.tool.worker has the requests); a process that is gone
        shows at the next `poll`."""
        try:
            self.connection.send(request)
        except OSError:
            pass

    def poll(self) -> list[dict]:
        """The messages that have arrived, without waiting; a last "failed" without an id
        once the process is gone."""
        messages = []
        try:
            while self.connection.poll():
                messages.append(self.connection.recv())
        except EOFError, OSError:
            failure = dict(reason="error", message=STOPPED, unmet=[], nearest=False)
            messages.append(dict(type="failed", id=worker.FAILED_AT_START, failure=failure))
        return messages

    def close(self) -> None:
        """Stop the process."""
        self.connection.close()
        self.process.terminate()
        self.process.join(timeout=1.0)


def placement(width: float, height: float, scale: float) -> tuple[float, float, float, float]:
    """The panel's first place on a display this size (x, y, width, height): at the right,
    below the top bar, as tall as the room under it."""
    margin, top = MARGIN * scale, (TOP_BAR + 2.0 * MARGIN) * scale
    panel_width = min(PANEL_WIDTH * scale, width - 2.0 * margin)
    return width - panel_width - margin, top, panel_width, max(height - top - margin, 0.0)


def display_factor(ready: dict, kind: str | None, system: str) -> float:
    """The number a game value of this kind is multiplied by to show it in a units system
    (bnb.tool.units, as the "ready" message carries it); 1 for a value without a kind."""
    if kind is None:
        return 1.0
    unit = ready["units"]["systems"][system][kind]
    return unit["scale"] * ready["time_factor"] ** -unit["time_power"]


def unit_label(ready: dict, row: dict, system: str) -> str:
    """An input's unit in a units system: its kind's label, or its own unit."""
    if row["kind"] is None:
        return row["unit"]
    return ready["units"]["systems"][system][row["kind"]]["label"]


def row_help(ready: dict, row: dict, system: str) -> str:
    """An input's tooltip: its label and unit, how it sets the card, its source and its
    reference value."""
    unit = unit_label(ready, row, system)
    reference = row["reference"] * display_factor(ready, row["kind"], system)
    how = "read-out: shown, not set" if row["readout"] else f"{row['method']}: {row['sets']}"
    lines = (
        row["label"] + (f", {unit}" if unit else ""),
        how,
        f"source: {row['source']}",
        f"reference: {sliders.short(reference)}",
    )
    return "\n".join(lines)


def measured(values: dict) -> dict[str, float]:
    """What a row measures, without the inputs it has no number for (a speed it cannot
    hold comes back as None)."""
    return {name: float(value) for name, value in values.items() if value is not None}


class ShipsPanel:
    """open: whether the window shows; `window`: where it was last drawn.

    `status` is the solver's: "closed" (never opened), "starting" (the process loads the
    design inputs), "ready", or "stopped" (it failed: `message` says why; opening the panel
    again starts another). `ready` is its "ready" message. The design: `kind` (the ship
    type), `profile`, `values` (every input that is not a read-out, game units) and `system`
    (the units shown). `source` is the session's card the values stand for (`follow`).
    `solving` is the id of the newest solve asked and not answered, `progress` its last
    progress message,
    `solve` the last solve's numbers, `flies` what the last row flies (the read-outs),
    `warnings` its warnings and `failure` why the last design was not solved. `live`: the
    Live switch. `name` and `message`: the name box and the line under the buttons. `hits`:
    the Hit test section.
    """

    def __init__(self, start=Solver, store: Saved | None = None) -> None:
        self.open = False
        self.window: Rect | None = None
        self.start = start
        self.store = Saved() if store is None else store
        self.link = None
        self.status = "closed"
        self.ready: dict | None = None
        self.kind = ""
        self.profile = ""
        self.values: dict[str, float] = {}
        self.system = "game"
        self.source: dict | None = None
        self.asked: dict[int, tuple] = {}  # the requests not answered yet, by id
        self.count = 0
        self.solving: int | None = None
        self.fresh = 0  # a solve asked before this id is of an earlier design: not taken
        self.waiting = False  # the values changed since the last solve was asked
        self.sent = -math.inf  # when (the session's clock)
        self.progress: dict | None = None
        self.solve: dict | None = None
        self.flies: dict = {}
        self.warnings: list[dict] = []
        self.failure: dict | None = None
        self.live = False
        self.name = ""
        self.message = ""
        self.hits = HitTest()

    # The solver -------------------------------------------------------------------------------

    def toggle(self) -> None:
        """Show or hide the panel; the first showing starts the solver process."""
        self.open = not self.open
        if self.open and self.link is None:
            self.link = self.start()
            self.status, self.message = "starting", ""

    def close(self) -> None:
        """Stop the solver process."""
        if self.link is not None:
            self.link.close()
            self.link = None

    def ask(self, what: str, note=None, **request) -> int:
        """Send a request to the solver; its answer comes back to `take`. Returns its id."""
        self.count += 1
        self.asked[self.count] = (what, note)
        self.link.send(dict(id=self.count, **request))
        return self.count

    def inputs(self, profile: str | None = None) -> list[dict]:
        """The design inputs of a profile (the panel's own when not given), in the table's
        order, as the "ready" message has them."""
        return self.ready["presets"][self.kind]["profiles"][profile or self.profile]

    def rows(self) -> list[dict]:
        """The inputs the panel sets: every input that is not a read-out."""
        return [row for row in self.inputs() if not row["readout"]]

    def reference(self, profile: str | None = None) -> dict[str, float]:
        """Every settable input's reference value under a profile: the game's own ship."""
        return {row["name"]: row["reference"] for row in self.inputs(profile) if not row["readout"]}

    def factor(self, kind: str | None) -> float:
        """`display_factor` in the units shown."""
        return display_factor(self.ready, kind, self.system)

    def unit(self, kind: str | None) -> str:
        """The label of a kind in the units shown ("" without a kind)."""
        return self.ready["units"]["systems"][self.system][kind]["label"] if kind else ""

    def moved(self) -> dict[str, float]:
        """The values that are not at their reference: what a saved design stores."""
        reference = self.reference()
        return {
            name: value
            for name, value in self.values.items()
            if abs(value - reference[name]) > MOVED * abs(reference[name])
        }

    def update(self, session) -> None:
        """Once a frame, shown or not: take the solver's answers, follow the session's card
        and ask for the solve that waits."""
        if self.link is None:
            return
        for message in self.link.poll():
            self.take(session, message)
        if self.status != "ready":
            return
        self.live = self.live and not session.loop.replaying  # a replay is only watched
        self.follow(session)
        idle = self.solving is None or session.clock - self.sent >= SOLVE_INTERVAL
        if self.waiting and idle:
            self.waiting, self.sent, self.progress = False, session.clock, None
            self.solving = self.ask(
                "solve",
                type=self.kind,
                profile=self.profile,
                values=dict(self.values),
                units=self.system,
            )
        self.hits.update(self, session)

    def take(self, session, message: dict) -> None:
        """One message of the solver (bnb.tool.worker has them)."""
        kind = message["type"]
        if kind == "ready":
            self.ready, self.status = message, "ready"
            self.kind = next(iter(message["presets"]))
            self.profile = message["presets"][self.kind]["profile"]
            self.values, self.source = self.reference(), None
            return
        what, note = self.asked.pop(message["id"], (None, None))
        if kind == "progress":
            self.asked[message["id"]] = (what, note)
            if message["id"] == self.solving:
                self.progress = message
        elif kind == "failed" and what is None:  # not a request's: the process itself
            self.status, self.message = "stopped", message["failure"]["message"]
            self.asked.clear()
            self.close()
        elif what == "solve" and message["id"] >= self.fresh:
            # During a drag the answers come slower than the asks: each solved row is taken
            # as it comes, in order, and only the newest ask's failure is said.
            newest = message["id"] == self.solving
            self.solving = None if newest else self.solving
            if kind == "done":
                self.fresh = message["id"] + 1
                self.solve, self.failure = message["solve"], None
                self.flies, self.warnings = message["flies"], message["warnings"]
                self.adopt(session, message["row"])
            elif kind == "failed" and newest:
                self.failure = message["failure"]
        elif what == "measure" and kind == "done" and note == (self.source, self.profile):
            self.flies = measured(message["values"])
            self.values |= {name: self.flies[name] for name in self.values if name in self.flies}
        elif what == "hits":
            self.hits.take(note, message)
        elif what == "record":
            self.recorded(note, message)
        elif what == "load":
            self.loaded(session, note, message)

    def follow(self, session) -> None:
        """Derive the values again when the session's card is not the one they stand for
        (it changed elsewhere, or the profile did): the references for the game's own
        ships, else what the card's row measures."""
        tuned = session.settings.card
        if tuned == self.source:
            return
        self.source, self.solving, self.waiting = tuned, None, False
        self.fresh = self.count + 1
        self.failure, self.solve, self.warnings, self.flies = None, None, [], {}
        self.values = self.reference()
        if tuned.get(self.kind):
            row = {**self.ready["rows"][self.kind], **tuned[self.kind]}
            self.ask("measure", (tuned, self.profile), measure=row, profile=self.profile)

    def adopt(self, session, row: dict) -> None:
        """Make a solved row the session's ship card for the next match, and with Live on
        the match's from the tick on screen. A row no description takes (a field that is
        not a finite number, another bullet life) is a failure, with the card as it was."""
        own = self.ready["rows"][self.kind]
        try:
            tuned = {**session.settings.card, self.kind: card_differences(self.kind, row, own)}
            session.settings = dataclasses.replace(session.settings, card=tuned)
        except (ValueError, TypeError) as error:
            message = f"the row is not a card a match takes: {error}"
            self.failure = dict(reason="error", message=message, unmet=[], nearest=False)
            return
        self.source = session.settings.card
        if self.live:
            session.retune(self.source)

    # The actions ------------------------------------------------------------------------------

    def set_value(self, name: str, value: float) -> None:
        """Move one input (game units); the design is solved again."""
        if math.isfinite(value) and value != self.values[name]:
            self.values[name] = value
            self.waiting = True

    def set_profile(self, profile: str) -> None:
        """Another design-input table: its values are derived from the session's card."""
        if profile != self.profile:
            self.profile, self.source = profile, None

    def reset(self, session) -> None:
        """The game's own ships: every input at its reference and no tuned card, and the
        game's own deflector in the hit test."""
        self.source, self.hits.deflector = None, dict(DEFLECTOR)
        tuned = {
            name: fields for name, fields in session.settings.card.items() if name != self.kind
        }
        session.settings = dataclasses.replace(session.settings, card=tuned)
        self.follow(session)
        if self.live:
            session.retune(session.settings.card)

    def set_live(self, session, live: bool) -> None:
        """The Live switch; turned on, the card as it is here plays from the tick on screen."""
        if live and not self.live:
            live = session.retune(session.settings.card)
        self.live = live

    def save(self) -> None:
        """Save the design under the name box's name: the solver makes its document
        (design.saved_record) and the store writes it when it comes back."""
        try:
            self.store.path(self.name)
        except ValueError as error:
            self.message = str(error)
            return
        state = dict(
            preset=self.kind,
            profile=self.profile,
            values=self.moved(),
            time_scale=self.ready["time_factor"],
            units=self.system,
        )
        self.ask("record", self.name, record=self.name.strip(), state=state)
        self.message = "saving..."

    def recorded(self, name: str, message: dict) -> None:
        """The solver's document of a design to save: write it."""
        if message["type"] != "done":
            self.message = f"not saved: {message['failure']['message']}"
            return
        try:
            self.message = f"saved {self.store.save(name, message['record'])}"
        except (OSError, ValueError) as error:
            self.message = f"not saved: {error}"

    def load(self, name: str) -> None:
        """Open a saved design by name: the solver reads its document (design.loaded_record)
        and `loaded` takes it."""
        try:
            record = self.store.find(name)
        except (OSError, ValueError) as error:
            self.message = f"{name} does not read: {error}"
            return
        self.ask("load", name, load=record)
        self.message = f"loading {name}..."

    def loaded(self, session, name: str, message: dict) -> None:
        """A saved design as the solver read it. Under today's table of its profile: its
        moved inputs, solved again. Under another table (or a ship saved as a fixed row):
        its stored row as it is, the values what the row measures."""
        document = message.get("loaded")
        if (
            message["type"] != "done"
            or document is None
            or document["profile"] not in (self.ready["profiles"])
        ):
            self.message = f"{name} is not a saved design this game reads"
            return
        self.profile, self.name = document["profile"], name
        self.failure, self.solve, self.warnings, self.flies = None, None, [], {}
        self.values = self.reference()
        if document["editable"]:
            state = document["state"].get("values") or {}
            self.values |= {key: float(state[key]) for key in self.values if key in state}
            self.waiting = True
            self.message = f"loaded {name}"
            return
        self.flies = measured(document["measured"])
        self.values |= {key: self.flies[key] for key in self.values if key in self.flies}
        self.solving, self.waiting, self.fresh = None, False, self.count + 1
        self.adopt(session, document["row"])
        self.message = f"loaded {name} as its saved row (its inputs' table has changed)"

    # Drawing ----------------------------------------------------------------------------------

    def draw(self, interface: Interface) -> None:
        """The window, in the current ImGui frame."""
        if not self.open:
            return
        session = interface.session
        width, height = imgui.get_io().display_size
        x, y, panel, tall = placement(width, height, session.scale)
        imgui.set_next_window_pos((x, y), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((panel, tall), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size_constraints((0.0, 0.0), (math.inf, tall))
        expanded, self.open = imgui.begin("Ships###ships panel", self.open)
        position, size = imgui.get_window_pos(), imgui.get_window_size()
        self.window = Rect(position.x, position.y, size.x, size.y)
        if expanded:
            if self.status == "ready":
                self._status(session)
                self._choices(interface)
                self._buttons(interface)
                self._saved(interface)
                self.hits.draw(interface, self)
                self._rows(interface)
            elif self.status == "starting":
                imgui.text_wrapped("Starting the solver: it loads the design inputs (seconds).")
            else:
                imgui.text_colored(ERROR, "The solver stopped")
                imgui.text_wrapped(self.message)
                imgui.text_disabled("Close the panel and open it again to start another")
        imgui.end()

    def _status(self, session) -> None:
        """The solver's line, a failure, the warnings and the notes."""
        if self.solving is not None or self.waiting:
            step = self.progress
            if step is None:
                imgui.text("Solving...")
            else:
                imgui.text(
                    f"Solving: iteration {step['iteration']}, error {step['error']:.1e}"
                    f" (to {step['tolerance']:.0e}), {step['elapsed']:.1f} s"
                )
        elif self.failure is not None:
            imgui.push_style_color(imgui.Col_.text, ERROR)
            imgui.text_wrapped(f"No design: {self.failure['message']}")
            imgui.pop_style_color()
        elif self.solve is not None:
            imgui.text_disabled(f"Solved in {self.solve['iterations']} iterations")
        else:
            imgui.text_disabled("Solver ready")
        if self.failure is not None:
            for unmet in self.failure["unmet"]:
                imgui.bullet_text(
                    f"{unmet['label']}: wanted {sliders.short(unmet['target'])}, nearest "
                    f"{sliders.short(unmet['achieved'])} {unmet['unit']} ({unmet['error']:+.1%})"
                )
        for warning in self.warnings:
            imgui.push_style_color(imgui.Col_.text, WARNING)
            imgui.text_wrapped(f"Warning: {warning['message']}")
            imgui.pop_style_color()
        imgui.text_disabled(card_line(session.settings.card))
        if session.settings.card != session.loop.settings.card:
            imgui.same_line()
            imgui.text_disabled("(Restart match, or Live, plays it)")
        networks = any(spec != SCRIPTED for spec in session.settings.agents)
        if networks and session.settings.card:
            imgui.text_wrapped(NETWORK_NOTE)

    def _choices(self, interface: Interface) -> None:
        """The profile and the units, each a dropdown."""
        controls = interface.controls
        half = 0.5 * (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x)
        profiles = self.ready["profiles"]
        imgui.set_next_item_width(half)
        opened = imgui.begin_combo("##ships profile", profiles[self.profile])
        controls.record("ships/profile")
        tooltip("The design inputs' table: what the sliders are")
        if opened:
            for name, label in profiles.items():
                if imgui.selectable(label, name == self.profile)[0]:
                    self.set_profile(name)
                controls.record(f"ships/profile/{name}")
            imgui.end_combo()
        imgui.same_line()
        units = self.ready["units"]
        imgui.set_next_item_width(half)
        opened = imgui.begin_combo("##ships units", units["names"][self.system])
        controls.record("ships/units")
        tooltip("The units the rows show; a design is kept in game units")
        if opened:
            for name in units["order"]:
                if imgui.selectable(units["names"][name], name == self.system)[0]:
                    self.system = name
                controls.record(f"ships/units/{name}")
            imgui.end_combo()

    def _buttons(self, interface: Interface) -> None:
        session, controls = interface.session, interface.controls
        if button(controls, "ships/reset", "Reset", HELP["reset"]):
            self.reset(session)
        imgui.same_line()
        if button(controls, "ships/restart", "Restart match", HELP["restart"]):
            session.restart()
        imgui.same_line()
        imgui.align_text_to_frame_padding()
        imgui.text("Live")
        imgui.same_line()
        imgui.begin_disabled(session.loop.replaying)
        live = switch(controls, "ships/live", self.live, HELP["live"])
        imgui.end_disabled()
        if live != self.live:
            self.set_live(session, live)

    def _saved(self, interface: Interface) -> None:
        """The name box with Save design, and the Load design list."""
        controls = interface.controls
        third = (imgui.get_content_region_avail().x - 2 * imgui.get_style().item_spacing.x) / 3
        imgui.set_next_item_width(third)
        _, self.name = imgui.input_text_with_hint("##ships name", "design name", self.name)
        controls.record("ships/name")
        imgui.same_line()
        imgui.begin_disabled(self.solving is not None or self.waiting)
        if button(controls, "ships/save", "Save design", HELP["save"]):
            self.save()
        imgui.end_disabled()
        imgui.same_line()
        imgui.set_next_item_width(-1.0)
        opened = imgui.begin_combo("##ships load", "Load design")
        controls.record("ships/load")
        tooltip(f"{HELP['load']}: {self.store.directory}")
        if opened:
            for name in self.store.names():
                if imgui.selectable(name, False)[0]:
                    self.load(name)
                controls.record(f"ships/load/{name}")
            imgui.end_combo()
        if self.message:
            imgui.text_wrapped(self.message)
        imgui.separator()

    def _rows(self, interface: Interface) -> None:
        """The inputs, a header per group in the table's order."""
        groups: dict[str, list[dict]] = {}
        for row in self.inputs():
            groups.setdefault(row["group"], []).append(row)
        scale = interface.session.scale
        for group, rows in groups.items():
            if not imgui.collapsing_header(group, imgui.TreeNodeFlags_.default_open):
                continue
            if not sliders.begin_rows(f"ships {group}", scale):
                continue
            for row in rows:
                self._row(interface, row)
            imgui.end_table()

    def _row(self, interface: Interface, row: dict) -> None:
        ready, name = self.ready, row["name"]
        factor = display_factor(ready, row["kind"], self.system)
        unit, help = unit_label(ready, row, self.system), row_help(ready, row, self.system)
        low, high = row["low"] * factor, row["high"] * factor
        if row["readout"]:
            value = self.flies.get(name, row["reference"]) * factor
            sliders.shown(row["label"], value, low, high, help, unit)
            return
        changed, value = sliders.number(
            interface.controls,
            f"ships/{name}",
            row["label"],
            self.values[name] * factor,
            low,
            high,
            log=row["relative"],
            help=help,
            unit=unit,
        )
        if changed:
            self.set_value(name, value / factor)
