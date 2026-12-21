"""The menu (from the top bar's menu button, or Escape), in the middle of the screen:

- the main page (the pause menu, which pauses the match): resume, restart (in a replay:
  play its match live), new match, maps, replays, save replay (a live match's frames so far;
  not shown in a replay), tune the ships (the Ships panel), settings, quit;
- New match: its draft is a match description being edited (`Draft`, a
  `lean.view.match.MatchSettings` in the making): the map (the game's own and the saved ones,
  `lean.view.maps`; choosing one loads its ships per team and settings), ships per team, the
  field count, the spawn rule, fog and tracking, the lineup, the seed, and each team's agent
  (scripted, or a network by its `net:` spec, typed or picked from the local runs, with its
  sampling temperature); "Start";
- Maps: make, edit, save, rename and delete maps (`map_editor`);
- Replays: the saved matches, newest first, to open or delete (`replay_list`);
- Settings: theme (and the theme editor), the dot grid, the distance contours, the
  look-ahead camera, the bullets' look (tracer or trail only, the head's size, the trail's
  widths and length), the frame-rate readout, interface scale, the key list.
"""

import dataclasses
from typing import TYPE_CHECKING

from imgui_bundle import imgui

from ...maps import Map, Maps
from ...match import OWN_TEMPERATURE, SCRIPTED, MatchSettings
from ..render.bullets import STYLES as BULLET_STYLES
from .agents import NETWORK, agent_control, agent_kind, temperature_control
from .controls import button, switch, tooltip
from .map_editor import MapEditor
from .map_form import LABEL_WIDTH, MapForm, draw_card, draw_fleets, draw_rows
from .replay_list import ReplayList
from .shortcuts import shortcut
from .style import SCALES
from .text import TEAM_NAMES
from .top_bar import CONTOUR_HELP, CONTOUR_LABELS, GRID_LABELS

if TYPE_CHECKING:
    from ..app import Session
    from .interface import Interface

WIDTH = 460.0  # the menu's width at scale 1
LOOK_AHEAD_LABELS = {"off": "Off", "flying": "Flying", "always": "Always"}
# The bullets' look's numbers (`render.bullets.BulletLook`): field, label, low, high, format,
# tooltip.
BULLET_SLIDERS = (
    ("head_pixels", "Head size", 0.5, 8.0, "%.1f px", "The head's radius (tracer style)"),
    ("trail_head_pixels", "Trail at head", 0.25, 16.0, "%.2f px", "The trail's width at the head"),
    ("trail_tail_pixels", "Trail at tail", 0.0, 16.0, "%.2f px", "The trail's width at its tail"),
    (
        "trail_seconds",
        "Trail length",
        0.0,
        0.5,
        "%.3f s",
        "The trail's length: the bullet's last seconds of flight as the screen shows them",
    ),
)
REPLAY_RESTART = "Play this match live"  # Restart's label while a replay is on screen
# The map settings the New match page shows (the Maps page has every one).
NEW_MATCH_ROWS = ("field_count", "spawn", "fog", "fog_tracking", "lineup")


@dataclasses.dataclass
class Draft:
    """The New match page's match, as its widgets hold it: the map's form (ships per team
    and the map settings), the seed, each team's agent spec and sampling temperature, and
    the map the form was last loaded from (None: from a match that is no saved map)."""

    form: MapForm
    seed: int = 0
    agents: list[str] = dataclasses.field(default_factory=lambda: [SCRIPTED, SCRIPTED])
    temperatures: list[float] = dataclasses.field(
        default_factory=lambda: [OWN_TEMPERATURE, OWN_TEMPERATURE]
    )
    loaded: Map | None = None

    @classmethod
    def of(cls, settings: MatchSettings, maps: Maps) -> Draft:
        """The draft of a match: its settings, on the first map that is its fleets, game
        settings and ship card, if any is."""
        draft = cls(
            MapForm.of(settings), settings.seed, list(settings.agents), list(settings.temperatures)
        )
        for name in maps.names():
            game_map = maps.find(name)
            if draft.on(game_map):
                draft.loaded = game_map
                break
        return draft

    def on(self, game_map: Map) -> bool:
        """Whether the form is this map as it is saved."""
        form = self.form
        return (
            tuple(form.ships_per_team) == game_map.ships_per_team
            and form.game() == dict(game_map.game)
            and form.card == game_map.card
        )

    @property
    def map(self) -> str | None:
        """The name of the map the form still is (None once edited away from it)."""
        loaded = self.loaded
        return loaded.name if loaded is not None and self.on(loaded) else None

    def choose_map(self, name: str, maps: Maps) -> None:
        """Load a map by name: its ships per team and its settings (the seed, the agents and
        their temperatures stay); fails for an unknown name."""
        self.loaded = maps.find(name)
        self.form = MapForm.of(self.loaded)

    def settings(self) -> MatchSettings:
        """The match of the draft; fails saying what is wrong with it."""
        agents = tuple(spec.strip() for spec in self.agents)
        return self.form.match(self.seed, agents, tuple(self.temperatures))


class Menu:
    """The menu's state: whether it is open, its page, the New match draft and the map names
    it offers (both made when the page opens), the Maps page's editor, the Replays page's
    list, the page's message, and whether opening it paused the match (closing resumes it)."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.page: str | None = None
        self.draft: Draft | None = None
        self.map_names: list[str] = []
        self.editor = MapEditor(session)
        self.replays = ReplayList(session)
        self.paused_by_menu = False
        self.message = ""

    @property
    def is_open(self) -> bool:
        """Whether the menu shows."""
        return self.page is not None

    def show(self, page: str) -> None:
        """Open the menu at a page (pausing a match that plays)."""
        session = self.session
        if self.page is None and not session.loop.paused:
            session.loop.paused = True
            self.paused_by_menu = True
        if page == "new match":
            self.draft = Draft.of(session.settings, session.maps)
            self.map_names = session.maps.names()
        if page == "maps":
            self.editor.open()
        if page == "replays":
            self.replays.open()
        self.page, self.message = page, ""

    def close(self) -> None:
        """Close the menu (resuming the match it paused)."""
        if self.paused_by_menu:
            self.session.loop.paused = False
        self.page, self.paused_by_menu = None, False

    def choose_map(self, name: str) -> None:
        """Load a map into the New match draft; a map that does not read shows as the page's
        message."""
        try:
            self.draft.choose_map(name, self.session.maps)
        except (ValueError, OSError) as error:
            self.message = str(error)
        else:
            self.message = ""

    def tune(self) -> None:
        """Show the Ships panel and close the menu."""
        if not self.session.ships_panel.open:
            self.session.toggle_tuning()
        self.close()

    def save_replay(self) -> None:
        """Save the match so far as a replay; where it went, or why not, is the page's
        message."""
        self.session.save_replay()
        self.message = self.session.notice

    def start_match(self) -> bool:
        """Start the draft's match. A draft no match takes (a bad agent spec, a bad setting)
        or a match that does not start shows as the page's message; returns whether it
        started."""
        try:
            settings = self.draft.settings()
        except ValueError as error:
            self.message = str(error)
            return False
        if not self.session.new_match(settings):
            self.message = self.session.notice
            return False
        return True

    # Drawing --------------------------------------------------------------------------------

    def draw(self, interface: Interface) -> None:
        """The menu, when open, in the middle of the screen."""
        if self.page is None:
            return
        session = self.session
        width, height = imgui.get_io().display_size
        imgui.set_next_window_pos(
            imgui.ImVec2(0.5 * width, 0.5 * height), imgui.Cond_.always, imgui.ImVec2(0.5, 0.5)
        )
        imgui.set_next_window_size_constraints(
            imgui.ImVec2(WIDTH * session.scale, 0.0),
            imgui.ImVec2(WIDTH * session.scale, 0.9 * height),
        )
        flags = (
            imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_collapse
        )
        imgui.push_style_color(imgui.Col_.window_bg, imgui.get_style().color_(imgui.Col_.popup_bg))
        imgui.begin("###menu", None, flags)
        imgui.pop_style_color()
        if imgui.is_window_appearing():
            imgui.set_window_focus()
        pages = {
            "main": self._main,
            "new match": self._new_match,
            "settings": self._settings,
            "maps": lambda interface: self.editor.draw(interface, self),
            "replays": lambda interface: self.replays.draw(interface, self),
        }
        page = self.page
        pages[page](interface)
        if self.message:
            imgui.spacing()
            imgui.text_wrapped(self.message)
        imgui.end()

    def _title(self, title: str) -> None:
        imgui.push_font(self.session.fonts.bold, imgui.get_font_size() * 1.3)
        imgui.text(title)
        imgui.pop_font()
        imgui.separator()
        imgui.spacing()

    def _back(self, interface: Interface) -> None:
        imgui.spacing()
        if button(interface.controls, "menu/back", "Back"):
            self.page = "main"
            self.message = ""

    def _main(self, interface: Interface) -> None:
        session, controls = self.session, interface.controls
        live = not session.loop.replaying
        self._title("Paused" if self.paused_by_menu else "Menu")
        full = imgui.ImVec2(-1.0, 0.0)
        entries = [
            ("resume", "Resume", "Back to the match"),
            (
                "restart",
                "Restart" if live else REPLAY_RESTART,
                "Start this match's settings again",
            ),
            ("new match", "New match", "Choose the map, the fleets and the agents"),
            ("maps", "Maps", "Make, edit, rename and delete your maps"),
            ("replays", "Replays", "Watch a saved match"),
            ("save replay", "Save replay", "Save this match so far as a replay"),
            ("tune", "Tune the ships", "The Ships panel: the ships' design inputs"),
            ("settings", "Settings", "Theme, dot grid, contours, look ahead, interface scale"),
            ("quit", "Quit", "Close the window"),
        ]
        if not live:  # a replay is saved already
            entries = [entry for entry in entries if entry[0] != "save replay"]
        actions = {
            "resume": self.close,
            "restart": session.restart,
            "replays": session.open_replays,
            "save replay": self.save_replay,
            "tune": self.tune,
            "quit": session.quit,
        }
        for key, label, help in entries:
            if button(controls, f"menu/{key}", label, help, size=(full.x, full.y)):
                if key in actions:
                    actions[key]()
                else:
                    self.show(key)

    def _new_match(self, interface: Interface) -> None:
        session, controls, draft = self.session, interface.controls, self.draft
        scale = session.scale
        self._title("New match")
        label_width = LABEL_WIDTH * scale

        def label(text: str) -> None:
            imgui.align_text_to_frame_padding()
            imgui.text(text)
            imgui.same_line(label_width)

        label("Map")
        imgui.begin_group()
        room = imgui.get_content_region_avail().x
        used = 0.0
        chosen = draft.map
        for name in self.map_names:
            title = name.replace("-", " ").capitalize()
            width = imgui.calc_text_size(title).x + 2.0 * imgui.get_style().frame_padding.x
            if used and used + width > room:
                used = 0.0
            elif used:
                imgui.same_line()
            used += width + imgui.get_style().item_spacing.x
            if button(
                controls,
                f"new match/map/{name}",
                f"{title}##map {name}",
                "Load this map: its ships per team and its settings",
                active=chosen == name,
            ):
                self.choose_map(name)
        imgui.end_group()
        draw_fleets(interface, "new match", draft.form)
        draw_rows(interface, "new match", draft.form, NEW_MATCH_ROWS)
        draw_card(interface, "new match", draft.form)
        label("Seed")
        imgui.set_next_item_width(120.0 * scale)
        _, draft.seed = imgui.input_int("##seed", draft.seed)
        controls.record("new match/seed")
        imgui.spacing()
        for team in range(2):
            label(TEAM_NAMES[team])
            self._agent(interface, team)
        imgui.spacing()
        imgui.text_disabled("The Maps page has every map setting")
        imgui.separator()
        if button(controls, "new match/start", "Start", "Start this match"):
            self.start_match()
        imgui.same_line()
        if button(controls, "menu/back", "Back"):
            self.page = "main"

    def _agent(self, interface: Interface, team: int) -> None:
        """A team's agent (`agents.agent_control`), recorded as `new match/agent<team>`,
        `new match/agent<team>/<kind>`, `new match/agent<team>/spec` and
        `new match/agent<team>/runs`, and under a network its sampling temperature
        (`new match/agent<team>/temperature`)."""
        draft = self.draft
        name = f"new match/agent{team}"
        draft.agents[team], _ = agent_control(
            interface.controls,
            name,
            team,
            draft.agents[team],
            110.0 * self.session.scale,
            interface.runs,
        )
        if agent_kind(draft.agents[team]) == NETWORK:
            imgui.dummy(imgui.ImVec2(0.0, 0.0))
            imgui.same_line(LABEL_WIDTH * self.session.scale)
            draft.temperatures[team], _ = temperature_control(
                interface.controls, name, draft.temperatures[team], -1.0
            )

    def _choices(
        self,
        interface: Interface,
        title: str,
        name: str,
        labels: dict[str, str],
        chosen: str,
        choose,
        help: str,
        key: str | None = None,
    ) -> None:
        """A settings row: a button per value (labels: value to label), the chosen one
        active; `choose` takes the value clicked."""
        scale = self.session.scale
        imgui.align_text_to_frame_padding()
        imgui.text(title)
        imgui.same_line(140.0 * scale)
        for index, (value, label) in enumerate(labels.items()):
            if index:
                imgui.same_line(0.0, 3.0 * scale)
            on = chosen == value
            labelled = f"{label}###{name}/{value}"  # two rows may share a label (Off)
            if button(interface.controls, f"{name}/{value}", labelled, help, key, active=on):
                choose(value)

    def _bullets(self, interface: Interface) -> None:
        """The bullets' look: the style, then a slider per number (the head's size only for
        the tracer)."""
        session, controls = self.session, interface.controls
        look = session.bullet_look
        self._choices(
            interface,
            "Bullets",
            "settings/bullets",
            BULLET_STYLES,
            look.style,
            lambda style: session.set_bullet_look(style=style),
            "A round head and its fading trail, or the fading trail alone",
        )
        for field, label, low, high, form, help in BULLET_SLIDERS:
            if field == "head_pixels" and look.style != "tracer":
                continue
            imgui.align_text_to_frame_padding()
            imgui.text(f"  {label}")
            imgui.same_line(140.0 * session.scale)
            imgui.set_next_item_width(220.0 * session.scale)
            changed, value = imgui.slider_float(
                f"##bullets {field}", getattr(look, field), low, high, form
            )
            controls.record(f"settings/bullets/{field}")
            tooltip(help)
            if changed:
                session.set_bullet_look(**{field: value})

    def _settings(self, interface: Interface) -> None:
        session, controls = self.session, interface.controls
        self._title("Settings")
        imgui.align_text_to_frame_padding()
        imgui.text("Theme")
        imgui.same_line(140.0 * session.scale)
        imgui.set_next_item_width(180.0 * session.scale)
        if imgui.begin_combo("##theme", session.theme.name):
            for name in session.theme_names:
                if imgui.selectable(name, name == session.theme.name)[0]:
                    session.set_theme(name)
                controls.record(f"settings/theme/{name}")
            imgui.end_combo()
        controls.record("settings/theme")
        imgui.same_line()
        if button(controls, "settings/editor", "Edit", "The theme editor", "E"):
            session.toggle_editor()
        self._choices(
            interface,
            "Dot grid",
            "settings/grid",
            GRID_LABELS,
            session.grid,
            session.set_grid,
            "Faint dots fixed to the map, so movement shows where nothing else is near",
            shortcut("cycle_grid"),
        )
        self._choices(
            interface,
            "Contours",
            "settings/contours",
            CONTOUR_LABELS,
            session.contours,
            session.set_contours,
            CONTOUR_HELP,
            shortcut("cycle_contours"),
        )
        self._choices(
            interface,
            "Look ahead",
            "settings/look ahead",
            LOOK_AHEAD_LABELS,
            session.look_ahead,
            session.set_look_ahead,
            "Lead a followed ship's view in its direction of travel: never, while flying it, "
            "or always",
        )
        self._bullets(interface)
        imgui.align_text_to_frame_padding()
        imgui.text("Frame rate")
        imgui.same_line(140.0 * session.scale)
        session.show_fps = switch(
            controls,
            "settings/fps",
            session.show_fps,
            "The frame rate in the top bar: frames per second and the frame time (smoothed), "
            "and the longest frame of the last second (F4)",
        )
        imgui.align_text_to_frame_padding()
        imgui.text("Interface scale")
        imgui.same_line(140.0 * session.scale)
        for value in SCALES:
            if button(
                controls, f"settings/scale/{value:g}", f"{value:g}", active=session.scale == value
            ):
                session.set_scale(value)
            imgui.same_line(0.0, 3.0 * session.scale)
        imgui.new_line()
        imgui.align_text_to_frame_padding()
        imgui.text("Keys")
        imgui.same_line(140.0 * session.scale)
        if button(controls, "settings/keys", "Show the key list", "Every shortcut", "F1"):
            session.toggle_keys()
        self._back(interface)
