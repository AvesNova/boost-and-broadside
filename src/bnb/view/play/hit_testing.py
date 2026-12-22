"""The Ships panel's **Hit test** section: how hard the ship as it is tuned is to hit and to
kill, by the angle a bullet comes from and the range, beside the game's own ship.

The solver process flies synthetic bullets at the design through the game's own step
(bnb.tool.hit_model, about a second) while the section is unfolded, whenever the design or
the deflector here has changed and no solve waits. The range and the aim error only read that
measurement, so they answer at once. The deflector's two numbers are not part of a ship's
card: they change this test alone, and a match plays the game's own."""

import math
from typing import TYPE_CHECKING

import numpy as np
from imgui_bundle import imgui

from bnb.game import card, core
from bnb.tool import hit_model

from .interface import sliders
from .interface.controls import tooltip

if TYPE_CHECKING:
    from .interface.interface import Interface
    from .ships_panel import ShipsPanel

MOST_AIM_ERROR = 40.0  # mrad
DEFLECTOR = card.DEFLECTOR_PRESETS[core.GameConfig().deflector]  # the game's own
AIM_HELP = (
    "How far off the shooter aims: one standard deviation, in milliradians (10 is 3 m at "
    "300 m). The guns' own spread comes on top."
)
DEFLECTOR_HELP = "Changes this test only: a match plays the game's own deflector"
ANGLE_HELP = "The bullet's path off the target's nose: 0 head-on, 180 from astern"
# Heading, unit kind (bnb.tool.units), how a value is written, tooltip.
COLUMNS = (
    ("Radius", "length", "{:.2f}", "Effective hit radius: a disc that takes full damage"),
    ("Chance", None, "{:.0%}", "The share of bullets that do damage, at this aim error"),
    ("Dmg/s", "frequency", "{:.1f}", "Damage per second while the guns stay on the target"),
    ("Kill", "time", "{:.2f}", "Time to kill from a full shield"),
)


def readings(bench: hit_model.Bench, aim_error: float) -> list[np.ndarray]:
    """COLUMNS, each by angle and range in game units; NaN where a bullet does
    not get there."""
    chance, expected = hit_model.per_bullet(bench, aim_error)
    found = (
        hit_model.effective_radius(bench),
        chance,
        expected * bench.fire_rate,
        hit_model.time_to_kill(bench, aim_error),
    )
    return [np.where(bench.reached, values, np.nan) for values in found]


def written(value: float, form: str) -> str:
    """A reading as the table writes it: "-" where no bullet gets there, "never" for a kill
    that takes no end or over 1000 seconds."""
    if math.isnan(value):
        return "-"
    return "never" if value > 1000.0 else form.format(value)


class HitTest:
    """aim_error (mrad), range_index (hit_model.RANGES) and deflector (core.HIT_MODEL names)
    are the section's own settings. `own` is the game's ship measured, `bench` the design as
    `measured` names it (its tuned card fields and deflector); `failure` why it could not be."""

    def __init__(self) -> None:
        self.unfolded = False
        self.aim_error = 10.0
        self.range_index = 2
        self.deflector = dict(DEFLECTOR)
        self.own: hit_model.Bench | None = None
        self.bench: hit_model.Bench | None = None
        self.measured: tuple | None = None
        self.failure = ""

    def design(self, panel: ShipsPanel, session) -> tuple[dict, dict]:
        """What the section measures now: the tuned card fields and the deflector."""
        return dict(session.settings.card.get(panel.kind, {})), dict(self.deflector)

    def update(self, panel: ShipsPanel, session) -> None:
        """Ask for the measurement that is missing; the solver takes one request at a time and
        a solve goes first."""
        if not (self.unfolded and panel.open) or panel.asked or panel.waiting:
            return
        design, row = self.design(panel, session), panel.ready["rows"][panel.kind]
        if self.own is None and not self.failure:
            panel.ask("hits", ({}, dict(DEFLECTOR)), hits=row, inputs=DEFLECTOR)
        elif design != self.measured:
            panel.ask("hits", design, hits={**row, **design[0]}, inputs=design[1])

    def take(self, design: tuple, message: dict) -> None:
        """The solver's answer; a measurement that a solve cancelled is asked again."""
        if message["type"] == "done":
            self.bench, self.measured, self.failure = message["bench"], design, ""
            if design == ({}, DEFLECTOR):
                self.own = self.bench
        elif message["type"] == "failed":
            self.measured, self.failure = design, message["failure"]["message"]

    def draw(self, interface: Interface, panel: ShipsPanel) -> None:
        """The section, in the panel's window."""
        self.unfolded = imgui.collapsing_header("Hit test")
        interface.controls.record("ships/hits")
        tooltip("How hard this ship is to hit and to kill, by angle and range")
        if not self.unfolded:
            return
        self._settings(interface, panel)
        if self.failure:
            imgui.text_wrapped(f"Not measured: {self.failure}")
        elif self.bench is None:
            imgui.text_disabled("Measuring...")
        else:
            self._table(panel)
            if self.measured != self.design(panel, interface.session):
                imgui.text_disabled("Measuring...")
            elif self.measured != ({}, DEFLECTOR):
                imgui.text_disabled("Dim: the game's own ship, where it differs")

    def _settings(self, interface: Interface, panel: ShipsPanel) -> None:
        controls = interface.controls
        metres = panel.factor("length")
        unit = panel.unit("length")
        ranges = [f"{sliders.short(r * metres)} {unit}" for r in hit_model.RANGES]
        imgui.set_next_item_width(-1.0)
        opened = imgui.begin_combo("##hits range", f"At {ranges[self.range_index]}")
        controls.record("ships/hits/range")
        tooltip("How far the bullet has flown")
        if opened:
            for index, label in enumerate(ranges):
                if imgui.selectable(label, index == self.range_index)[0]:
                    self.range_index = index
                controls.record(f"ships/hits/range/{index}")
            imgui.end_combo()
        if not sliders.begin_rows("ships hits", interface.session.scale):
            return
        changed, value = sliders.number(
            controls, "ships/hits/aim", "aim error", self.aim_error, 0.0, MOST_AIM_ERROR,
            help=AIM_HELP, unit="mrad",
        )  # fmt: skip
        if changed and math.isfinite(value):
            self.aim_error = max(value, 0.0)
        for entry in core.HIT_MODEL:
            if entry.name not in self.deflector:
                continue
            kind = "length" if entry.unit == "m" else None
            factor = panel.factor(kind)
            changed, value = sliders.number(
                controls, f"ships/hits/{entry.name}", entry.label,
                self.deflector[entry.name] * factor, entry.low * factor, entry.high * factor,
                help=f"{entry.label}\n{DEFLECTOR_HELP}", unit=panel.unit(kind) or entry.unit,
            )  # fmt: skip
            if changed and math.isfinite(value):
                self.deflector[entry.name] = min(max(value / factor, entry.low), entry.high)
        imgui.end_table()

    def _table(self, panel: ShipsPanel) -> None:
        """A row per angle; the game's own ship's numbers follow dim where the design's differ."""
        here = [values[:, self.range_index] for values in readings(self.bench, self.aim_error)]
        own = [
            values[:, self.range_index]
            for values in readings(self.own or self.bench, self.aim_error)
        ]
        flags = imgui.TableFlags_.sizing_stretch_same | imgui.TableFlags_.row_bg
        if not imgui.begin_table("##hits", 1 + len(COLUMNS), flags):
            return
        imgui.table_next_row()
        imgui.table_next_column()
        imgui.text_disabled("Angle, deg")
        tooltip(ANGLE_HELP)
        for heading, kind, _, help in COLUMNS:
            imgui.table_next_column()
            unit = panel.unit(kind) if kind in ("length", "time") else ""
            imgui.text_disabled(f"{heading}, {unit}" if unit else heading)
            tooltip(help)
        for index, angle in enumerate(hit_model.ASPECTS_DEG):
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text(f"{angle}")
            for (_, kind, form, _), values, others in zip(COLUMNS, here, own):
                factor = panel.factor(kind)
                shown = written(values[index] * factor, form)
                other = written(others[index] * factor, form)
                imgui.table_next_column()
                imgui.text(shown)
                if other != shown:
                    imgui.same_line()
                    imgui.text_disabled(other)
        imgui.end_table()
