"""A map being edited: the one form the New match page, the Maps page and the Map / mode panel
draw and fill.

`MapForm` holds both teams' sizes and a value for every map setting
(`lean.view.match.MAP_SETTINGS`), the game's own where the map sets none. Its rows are
generated: `ROWS` has one row per name of MAP_SETTINGS, and the row's widget follows the type
of the setting's value in GameConfig() (`kind_of`), so a setting added to MAP_SETTINGS gets
its row with no change here:

- a bool: an On / Off switch;
- an int (a count, never below 0): a whole-number box;
- a float: a number box;
- a str: a dropdown of its choices (`CHOICES`, the spawn rules), a text box without any;
- a tuple (the lineup): the lineup row (`lineups.lineup_row`).

`HELP` adds a tooltip where the name alone does not say enough; a setting without one still
shows. A form gives back the one match description: `game` (the settings that differ from the
game's own), `map` and `match`.

A map's ship card (`MatchSettings.card`) is no game setting and has no row: the form carries
it as it came and `draw_card` shows it as one line with **Clear**; the Ships panel
(`play.ships_panel`) edits it.
"""

import dataclasses
from typing import TYPE_CHECKING

from imgui_bundle import imgui

from lean.game import core

from ...maps import Map
from ...match import (
    MAP_SETTINGS,
    OWN_TEMPERATURE,
    SCRIPTED,
    SPAWN_RULES,
    MatchSettings,
    tuned_values,
)
from .controls import button, switch, tooltip
from .lineups import lineup_row
from .text import TEAM_NAMES

if TYPE_CHECKING:
    from .interface import Interface

LABEL_WIDTH = 170.0  # the label column, pixels at interface scale 1
KINDS = {bool: "switch", int: "count", float: "number", str: "choice", tuple: "lineup"}
CHOICES = {"spawn": SPAWN_RULES}  # a str setting's values
HELP = {
    "arena_radius": "The zone's radius at the deal, m",
    "zone_shrink_speed": "How fast the zone's radius shrinks, m/s (0: a fixed arena)",
    "boundary_ramp_width": "Beyond the zone's edge, boundary damage rises over this width, m",
    "spawn": "mixed: every ship anywhere on the spawn disc; sides: each team on its own half",
    "lineup": "Ship types by rank within a team, cycled over its ships; both teams the same",
    "field_count": "The most fields a deal draws (0: none)",
    "field_count_minimum": "The fewest fields a deal draws: a deal's count is uniform from "
    "here to the field count",
    "field_disc_fraction": "Field centres fall within this fraction of the arena's radius",
    "field_radius_median": "The fields' median radius at map scale 1, m",
    "field_radius_log_sigma": "The spread of the fields' radius (log-normal)",
    "field_radius_min": "The smallest field radius at map scale 1, m",
    "field_radius_max": "The largest field radius at map scale 1, m",
    "field_band_width": "The width of a field's edge band, m",
    "field_high_share": "The share of fields of thick air (the rest are thin)",
    "field_strong_share": "The share of fields two half-octaves from the open sky (the rest: one)",
    "fog": "Each team sees only what its ships see",
    "fog_tracking": "A seen enemy stays seen inside the tracking circle",
}


@dataclasses.dataclass(frozen=True)
class Row:
    """One map setting's row: the GameConfig field, its widget kind (a value of KINDS, or
    "text" for a str without choices), its label and its tooltip ("" for none)."""

    name: str
    kind: str
    label: str
    help: str


def kind_of(name: str) -> str:
    """The widget kind of a map setting, from the type of its value in GameConfig(); fails
    for a type no widget draws."""
    value = getattr(core.GameConfig(), name)
    if type(value) not in KINDS:
        raise TypeError(f"map setting {name}: no widget for a {type(value).__name__}")
    kind = KINDS[type(value)]
    return "text" if kind == "choice" and name not in CHOICES else kind


ROWS = tuple(
    Row(name, kind_of(name), name.replace("_", " ").capitalize(), HELP.get(name, ""))
    for name in MAP_SETTINGS
)


@dataclasses.dataclass
class MapForm:
    """A map's fleets and settings as widgets hold them: `ships_per_team` (two sizes) and
    `values`, every MAP_SETTINGS name to its value (a lineup as a list); `card` is the map's
    ship card as the description holds it, carried and not edited by a row."""

    ships_per_team: list[int]
    values: dict
    card: dict = dataclasses.field(default_factory=dict)

    @classmethod
    def of(cls, source: Map | MatchSettings) -> MapForm:
        """The form of a map or of a match's map: its settings, the game's own for the rest."""
        own = core.GameConfig()
        values = {name: source.game.get(name, getattr(own, name)) for name in MAP_SETTINGS}
        for name, value in values.items():
            if isinstance(value, tuple):
                values[name] = list(value)
        return cls(list(source.ships_per_team), values, source.card)

    def game(self) -> dict:
        """The settings that differ from the game's own, as `MatchSettings.game` holds them."""
        own = core.GameConfig()
        game = {}
        for name, value in self.values.items():
            value = tuple(value) if isinstance(value, list) else value
            if value != getattr(own, name):
                game[name] = value
        return game

    def map(self, name: str, place: str = "user") -> Map:
        """The form as a map of this name and place; fails saying what is wrong with it."""
        return Map(name, tuple(self.ships_per_team), self.game(), place, self.card)

    def match(
        self,
        seed: int = 0,
        agents: tuple[str, str] = (SCRIPTED, SCRIPTED),
        temperatures: tuple[float, float] = (OWN_TEMPERATURE, OWN_TEMPERATURE),
    ) -> MatchSettings:
        """A match on the form's map (`temperatures`: each team's sampling temperature);
        fails saying what is wrong with it."""
        return MatchSettings(
            tuple(self.ships_per_team),
            seed,
            tuple(agents),
            self.game(),
            self.card,
            tuple(temperatures),
        )


def _label(text: str, help: str, width: float) -> None:
    imgui.align_text_to_frame_padding()
    imgui.text(text)
    if help:
        tooltip(help)
    imgui.same_line(width)


def card_line(tuned: dict) -> str:
    """A ship card in one line: the game's own ships, or how many card values differ."""
    count = tuned_values(tuned)
    if not count:
        return "Ships: the game's own"
    return f"Ships: tuned, {count} value{'' if count == 1 else 's'} differ"


def draw_card(interface: Interface, prefix: str, form: MapForm) -> bool:
    """The form's ship card as one line, with **Clear** (the game's own ships again) when it
    is tuned. Returns whether it was cleared. Recorded as `<prefix>/card/clear`."""
    imgui.align_text_to_frame_padding()
    imgui.text(card_line(form.card))
    tooltip("The ships' tuning, saved with a map; the Ships panel (F2) edits it")
    if not form.card:
        return False
    imgui.same_line()
    help = "The game's own ships again"
    if button(interface.controls, f"{prefix}/card/clear", f"Clear##{prefix} card", help):
        form.card = {}
        return True
    return False


def draw_fleets(interface: Interface, prefix: str, form: MapForm) -> bool:
    """The ships per team row: a whole-number box per team (at least 1). Returns whether a
    size changed. Recorded as `<prefix>/ships/<team>`."""
    scale = interface.session.scale
    _label("Ships per team", "Each team's size; the two may differ", LABEL_WIDTH * scale)
    changed = False
    spacing = imgui.get_style().item_spacing.x
    width = 0.5 * (imgui.get_content_region_avail().x - spacing)
    for team, size in enumerate(form.ships_per_team):
        if team:
            imgui.same_line()
        imgui.set_next_item_width(width)
        edited, value = imgui.input_int(f"##{prefix} ships {team}", size)
        interface.controls.record(f"{prefix}/ships/{team}")
        tooltip(TEAM_NAMES[team])
        if edited and max(value, 1) != size:
            form.ships_per_team[team] = max(value, 1)
            changed = True
    return changed


def draw_rows(
    interface: Interface, prefix: str, form: MapForm, names: tuple[str, ...] = MAP_SETTINGS
) -> bool:
    """The rows of the map settings `names` (all of them by default), each editing its value
    in `form`. Returns whether a value changed. A row is recorded as `<prefix>/<name>` (a
    switch as `<prefix>/<name>/on` and `/off`, a choice also as `<prefix>/<name>/<choice>`)."""
    controls, scale = interface.controls, interface.session.scale
    values = form.values
    changed = False
    for row in ROWS:
        if row.name not in names:
            continue
        name, value = row.name, values[row.name]
        record = f"{prefix}/{name}"
        _label(row.label, row.help, LABEL_WIDTH * scale)
        new = value
        if row.kind == "switch":
            new = switch(controls, record, value, row.help or row.label)
        elif row.kind == "lineup":
            if lineup_row(interface, record, value):
                changed = True
        elif row.kind == "choice":
            imgui.set_next_item_width(-1.0)
            opened = imgui.begin_combo(f"##{record}", value)
            controls.record(record)
            if opened:
                for choice in CHOICES[name]:
                    if imgui.selectable(choice, choice == value)[0]:
                        new = choice
                    controls.record(f"{record}/{choice}")
                imgui.end_combo()
        else:
            imgui.set_next_item_width(-1.0)
            if row.kind == "count":
                edited, typed = imgui.input_int(f"##{record}", value)
                typed = max(typed, 0)
            elif row.kind == "number":
                edited, typed = imgui.input_double(f"##{record}", value, 0.0, 0.0, "%.6g")
            else:
                edited, typed = imgui.input_text(f"##{record}", value)
            controls.record(record)
            new = typed if edited else value
        if new != value:
            values[name] = new
            changed = True
    return changed
