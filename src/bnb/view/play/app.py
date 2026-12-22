"""The shell: a session (the match, the camera, the view, the selection, the theme and the
interface), the window that drives it (`window`), and the offscreen runner that renders
frames to PNG files without a window.

A match is one description, `bnb.view.match.MatchSettings`: the command line (`Options`),
the menu's New match and Maps pages and the Map / mode panel all make one and hand it to
`Session.new_match`. The session runs on one thread: each frame it advances the match loop
(`loop`: the frames the game process has sent), records the trails, draws the battlefield,
the game's marks (`bnb.view.marks`: sight eggs, tracking circles, deaths, collisions) and
the minimap, and then draws the interface (`interface`). All input reaches the session
through ImGui's input state, which the window (or a test) fills, so the same code serves a
window and an offscreen test. The interface's controls call the session's methods
(`toggle_pause`, `select`, `take_control`, `set_side`, `set_temperature`, `new_match`, ...).

Flying a ship, changing a team's agent or its sampling temperature and retuning the ships
during a match are branches of the match loop (`loop.MatchLoop.fly`, `play`, `temper`,
`retune`): the match plays on from the tick on screen, so after a seek back they replace what
was played after it.

A saved match (`bnb.view.replays`) plays in the same session: `open_replay` shows its frames
on a `loop.ReplayLoop`, `save_replay` writes the frames of the match on screen, and with
`--record` every live match is saved when the screen reaches its end and when it is left.

The prediction overlays (`overlays`) read the frames the loop holds: the session keeps
the viewer's choices (`Session.overlays`) and hands the renderer and the selection card the
arrays of the overlays on (`overlay_arrays`, `overlay_drawing`).

The Ships panel (`ships_panel`) edits the description's ship card: a solved design becomes
the session's settings for the next match and, with its Live switch on, a branch of the
match on screen (`Session.retune`, `loop.MatchLoop.retune`).
"""

import dataclasses
import pathlib
from typing import Literal

import moderngl
import numpy as np
from imgui_bundle import imgui

from .. import marks, replays
from ..maps import DEFAULT, Maps
from ..match import OWN_TEMPERATURE, SCRIPTED, MatchSettings, checked_agent, side_name
from ..snapshot import sight_egg
from . import range_loop, themes
from .camera import Camera, LookAhead
from .frame_rate import FrameRate
from .interface.interface import Interface
from .interface.kill_feed import FEED_SECONDS
from .interface.style import load_fonts
from .interface.text import TEAM_NAMES, ship_name
from .loop import TIME_SCALES, MatchEvent, MatchLoop, Playback, ReplayLoop
from .map_panel import MapPanel
from .overlays import NAMES as OVERLAY_NAMES
from .overlays import READOUTS, OverlaySettings, Reading
from .png import write_png
from .render.bullets import STYLES as BULLET_STYLES
from .render.bullets import BulletLook
from .render.contours import SHAPE_SETS as CONTOUR_SHAPE_SETS
from .render.grid import PATTERNS as GRID_PATTERNS
from .render.minimap import DOT_PIXELS
from .render.overlay import outline_table
from .render.predictions import OverlayDrawing, overlay_drawing
from .render.renderer import SPECTATOR, Renderer
from .selection import Selection, shown_ships
from .ships_panel import ShipsPanel
from .theme_editor import ThemeEditor
from .trails import Trails

VIEWS = ("spectator", "team0", "team1")
FRAME_SECONDS = 1.0 / 60.0  # the offscreen runner's clock
NOTICE_SECONDS = 6.0  # a notice stays this long (display time)
FLYING_ZOOM = 3.0  # taking control zooms in to at most this multiple of the fitted view
RANGE_VIEW = 100.0  # the hit range's fitted view shows at least a disc of this radius (m)
SEEK_BEFORE_MARKER = 3.0  # seconds before an event a marker seeks to


GridPattern = Literal[("off", *GRID_PATTERNS)]  # the dot grid's patterns (`render.grid`)
ContourShapes = Literal[("off", *CONTOUR_SHAPE_SETS)]  # the contours' shapes (`render.contours`)
BulletStyle = Literal[tuple(BULLET_STYLES)]  # tracer or trail only (`render.bullets`)
LOOK_AHEADS = themes.LOOK_AHEADS  # when the camera leads a followed ship
OverlayName = Literal[OVERLAY_NAMES]  # a prediction overlay (`overlays.OVERLAYS`)


@dataclasses.dataclass
class Options:
    """Watch a match. The match is a map by name with the flags given here over it
    (`settings`): the team sizes, the field count, the seed, each team's agent with its
    sampling temperature, and the tracking circle."""

    map: str = DEFAULT.name  # a map's name (bnb.view.maps): the game's own, or a saved one
    ships_per_team: tuple[int, ...] | None = None  # one number: both teams; two: each team's
    fields: int | None = None  # the most fields a deal draws (0: no fields); not given: the map's
    seed: int = 0
    agent0: str = SCRIPTED  # team 0's agent: scripted, or net:CHECKPOINT[:live|ema|uniform]
    agent1: str = SCRIPTED  # team 1's agent
    temperature0: float = OWN_TEMPERATURE  # team 0's network samples at it (1: its own; 0: greedy)
    temperature1: float = OWN_TEMPERATURE  # team 1's
    fly: int | None = None  # start flying this ship (its index, team 0's ships first)
    tracking: bool = True  # --no-tracking plays without the tracking circle
    draw_vision: bool = False  # draw each ship's sight egg, and the tracking circles
    overlays: tuple[OverlayName, ...] = ()  # prediction overlays on at the start (`overlays`)
    overlay_side: Literal[0, 1] | None = None  # whose arrays they draw (not given: the default)
    truth: bool = False  # draw the truth beside the predictions
    view: Literal["spectator", "team0", "team1"] = "spectator"
    theme: str = themes.DEFAULT
    fps: bool = True  # the frame-rate readout in the top bar (F4 toggles it)
    scale: float = 1.0  # the interface scale
    offscreen: pathlib.Path | None = None  # render --frames frames to PNG files here
    frames: int = 60
    width: int = 1920
    height: int = 1080
    vsync: bool = True
    threads: int = 2  # torch's CPU threads in the game process
    replay: pathlib.Path | None = None  # open this replay file instead of starting a match
    replays: pathlib.Path | None = None  # the replays' directory (not given: the user's own)
    runs: pathlib.Path | None = None  # the local runs' directory (not given: bnb.view.runs)
    record: bool = False  # save every live match there by itself (the oldest are pruned)
    # The look settings are the theme's (`themes.Theme`, saved with it). Left None, the
    # loaded theme's value stands; given, a flag overrides it for this session.
    true_size: bool | None = None  # draw the ships at their size in metres
    grid: GridPattern | None = None  # the dot grid fixed to the map, or "off"
    contours: ContourShapes | None = None  # the distance contours' shape set, or "off"
    look_ahead: Literal[LOOK_AHEADS] | None = None  # lead a followed ship: off, flown, always
    bullet_style: BulletStyle | None = None  # a round head and its trail, or the trail alone
    bullet_head_size: float | None = None  # the head's radius, screen pixels
    bullet_trail_head_width: float | None = None  # the trail at the head, px
    bullet_trail_tail_width: float | None = None  # the trail at its tail, px
    bullet_trail_seconds: float | None = None  # the trail's length, screen seconds

    def look_overrides(self) -> dict:
        """The look settings given as flags, by theme field."""
        flags = {"grid_pattern": self.grid, "contour_shapes": self.contours}
        flags |= {name: getattr(self, name) for name in themes.LOOK_FIELDS if hasattr(self, name)}
        return {name: value for name, value in flags.items() if value is not None}

    def settings(self, maps: Maps | None = None) -> MatchSettings:
        """The match these options describe: the map's fleets, game settings and ship card
        (`Maps.find`), with the flags given over them. Fails naming the maps for an unknown
        name, or saying what is wrong with a size or an agent."""
        game_map = (Maps() if maps is None else maps).find(self.map)
        sizes = game_map.ships_per_team
        if self.ships_per_team is not None:
            given = tuple(self.ships_per_team)
            if len(given) not in (1, 2):
                raise ValueError(f"--ships-per-team {given}: one number, or one per team")
            sizes = given * 2 if len(given) == 1 else given
        game = dict(game_map.game)
        if self.fields is not None:
            game["field_count"] = self.fields
        if not self.tracking:
            game["fog_tracking"] = False
        return MatchSettings(
            sizes,
            self.seed,
            (self.agent0, self.agent1),
            game,
            game_map.card,
            (self.temperature0, self.temperature1),
        )


class Session:
    """One match being watched, independent of any window.

    `loop` is the match on screen and `settings` the next match's description: the same as
    `loop.settings` until the Map / mode panel changes it, which `restart` and `new_map`
    then play."""

    def __init__(
        self,
        options: Options,
        context: moderngl.Context,
        width: int,
        height: int,
        library: themes.Library | None = None,
        maps: Maps | None = None,
        loop: Playback | None = None,
    ) -> None:
        """Start the options' match, or show `loop`; fails saying why when the match does not
        start."""
        self.options = options
        self.maps = Maps() if maps is None else maps  # the saved maps (`bnb.view.maps`)
        self.context = context
        self.imgui_context = imgui.create_context()
        imgui.set_current_context(self.imgui_context)
        io = imgui.get_io()
        io.set_ini_filename("")  # no imgui.ini next to wherever the shell was started
        io.display_size = (width, height)
        self.fonts = load_fonts()
        self.renderer = Renderer(context, width, height)
        self.camera = Camera(width, height)
        self.minimap_camera = Camera(1, 1)
        self.view = VIEWS.index(options.view)
        self.lead = LookAhead()
        self.library = themes.Library() if library is None else library
        self.theme_names = self.library.names()
        # The flags override the loaded theme's looks for the session (not its file).
        self.original = self.library.load(options.theme)  # what "Revert" restores
        self.theme = dataclasses.replace(self.original, **options.look_overrides())
        self.editor = ThemeEditor(self.library)
        self.map_panel = MapPanel()
        self.ships_panel = ShipsPanel()
        self.scale = options.scale
        self.draw_vision = options.draw_vision
        self.overlays = OverlaySettings(set(options.overlays), options.overlay_side, options.truth)
        self.interface = Interface(self)
        self.selection: Selection | None = None
        self.following: int | None = None
        self.show_keys = False
        self.show_fps = options.fps  # the frame-rate readout in the top bar
        self.frame_rate = FrameRate()
        self.show_interface = True  # False draws the battlefield alone (tests, screenshots)
        self.quit_requested = False
        self.notice, self.notice_until = "", 0.0
        self.clock = 0.0  # display seconds since the session started
        self.feed: list[tuple[float, MatchEvent]] = []
        self.last_shot = np.full(1, -np.inf)
        self.elapsed = 0.0
        self.loop: Playback | None = None
        self.aside: tuple | None = None  # the match and its view, while the hit range is on
        self.settings: MatchSettings | None = None
        self.replays = replays.Replays(options.replays)  # the saved replays
        self.recorded = None  # the last frame of the loop on screen that --record has saved
        try:
            if loop is not None:
                self.show(loop)
            elif not self.begin():
                raise ValueError(self.notice)
        except BaseException:
            imgui.destroy_context(self.imgui_context)
            raise
        self.interface.restyle()

    # Matches ----------------------------------------------------------------------------------

    def begin(self) -> bool:
        """What the options ask for first: their replay (`--replay`), or their match."""
        options = self.options
        if options.replay is not None:
            return self.open_replay(options.replay)
        return self.start(options.settings(self.maps), pilot=options.fly)

    def start(self, settings: MatchSettings, pilot: int | None = None) -> bool:
        """Play this match in place of what is on screen: a new game process, shown as
        `show` shows a loop (`pilot`: this ship flown from the deal, followed and zoomed in
        on). Returns False, with a notice, when the match does not start (what is on screen
        then plays on)."""
        try:
            loop = MatchLoop(settings, self.options.threads, pilot)
        except ValueError as error:
            self.say(str(error))
            return False
        self.show(loop)
        if pilot is not None:
            self.follow(pilot)
            self.camera.zoom_in_to(FLYING_ZOOM)
        return True

    def show(self, loop: Playback) -> None:
        """Put a loop on screen in place of the current one (a live match or a replay): its
        settings become the session's, with a new map, trails and feed, nothing selected and
        the arena fitted in the view. The loop it replaces is recorded (`--record`) and
        closed."""
        self.close_range()
        if self.loop is not None:
            self.record(leaving=True)
            self.loop.close()
        self.settings, self.recorded = loop.settings, None
        self._put_on(loop)
        self.warn(range(len(loop.sides)))

    def _put_on(self, loop: Playback) -> None:
        self.loop = loop
        loop.on_tick = self._on_tick
        frame = loop.current
        ships = len(frame.ships.x)
        self.trails = Trails(ships, frame.stall_angle)
        self.frame = loop.frame()
        self.feed = []
        self.last_shot = np.full(ships, -np.inf)
        self.selection, self.following = None, None
        self.interface.typed_sides = [None, None]
        self.interface.dragged_temperatures = [None, None]
        self.renderer.set_map(frame, loop.index)
        self.renderer.fog.egg = self.renderer.minimap.fog.egg = sight_egg(loop.frames[0])
        self.fit()

    def open_range(self, row: dict, hit_model: dict, aim_error: float, distance: float) -> None:
        """Set the match aside, as it is, for a live hit range (`range_loop.RangeLoop`) of this
        ship at this distance; `close_range` brings the match back. Says so when the range does
        not start."""
        self.close_range()
        try:
            loop = range_loop.RangeLoop(self.settings, row, hit_model, aim_error, distance)
        except ValueError as error:
            self.say(str(error))
            return
        self.aside = self.loop, self.camera, self.selection, self.following
        self.camera = Camera(self.camera.width, self.camera.height)
        self._put_on(loop)
        self.say("Drag a ship to move it, right-drag to turn it")

    def close_range(self) -> None:
        """Leave the hit range, if it is on, for the match as it was left."""
        if self.aside is None:
            return
        self.loop.close()
        match, camera, selection, following = self.aside
        self.aside = None
        self._put_on(match)
        camera.resize(self.camera.width, self.camera.height)
        self.camera, self.selection, self.following = camera, selection, following

    def new_match(self, settings: MatchSettings) -> bool:
        """Start a match from a menu page or a panel; the menu closes when it starts."""
        started = self.start(settings)
        if started:
            self.interface.close_menu()
        return started

    def restart(self) -> bool:
        """The session's settings again under the same seed: the current match from its
        deal, with any change the Map / mode panel made."""
        return self.new_match(self.settings)

    def new_map(self) -> bool:
        """The session's settings under the next seed, which redraws the fields and the
        spawns."""
        return self.new_match(dataclasses.replace(self.settings, seed=self.settings.seed + 1))

    def _on_tick(self, events: list[MatchEvent]) -> None:
        loop = self.loop
        now = loop.ticks * loop.tick_length
        self.last_shot[loop.current.ships.fired] = now
        self.feed += [(now, event) for event in events if event.kind == "kill"]

    # The ships' tuning ----------------------------------------------------------------------

    def toggle_tuning(self) -> None:
        """Show or hide the Ships panel (the first showing starts its solver process)."""
        self.ships_panel.toggle()

    def retune(self, card: dict) -> bool:
        """From the tick on screen, the ships fly this card (`MatchSettings.card`; {}: the
        game's own). A branch (`MatchLoop.retune`): after a seek back, what was played after
        the tick on screen is replaced. Returns False, with a notice, in a replay or for a
        card no description takes; a card the game cannot fly is refused by the game process
        a moment later (a notice, the match as it was). The next match's card is the
        session's settings', which the Ships panel sets."""
        if self.watched_only("Retuning the ships"):
            return False
        try:
            if card != self.loop.wanted[0].card:
                self.loop.retune(card)
        except ValueError as error:
            self.say(f"Ships: {error}")
            return False
        return True

    # Replays ----------------------------------------------------------------------------------

    def open_replays(self) -> None:
        """The menu's Replays page: the saved matches, to open or delete."""
        self.interface.menu.show("replays")

    def open_replay(self, path: str | pathlib.Path) -> bool:
        """Watch a saved match in place of what is on screen, from its start; the menu
        closes. Its settings become the session's, so Restart, New map and New match leave
        it for a live match of them. Returns False, with a notice, when the file does not
        read (what is on screen then plays on)."""
        try:
            frames, settings, meta = replays.load(path)
            loop = ReplayLoop(frames, settings, replays.started(meta))
        except replays.ReplayError as error:
            self.say(f"the replay does not open: {error}")
            return False
        self.show(loop)
        self.interface.close_menu()
        return True

    def save_replay(self) -> pathlib.Path | None:
        """Save the live match on screen as a replay: every frame received so far, which
        may be ahead of the screen (the match plays on). Says where it went; returns the
        file, or None with a notice when there is nothing to save or it cannot be written."""
        loop = self.loop
        if self.watched_only("Saving a replay"):
            return None
        loop.receive()
        if len(loop.frames) < 2:
            self.say("nothing has been played yet")
            return None
        try:
            path = self.replays.save(loop.frames, loop.settings, loop.started)
        except (OSError, ValueError) as error:
            self.say(f"the replay was not saved: {error}")
            return None
        self.say(f"saved the replay {path}")
        return path

    def record(self, leaving: bool = False) -> pathlib.Path | None:
        """With `--record`, save the live match on screen by itself: once the screen has
        reached its end, and (`leaving`) when it is left for another or the session closes,
        with all received by then. Not saved: a match of which no tick was shown, and one
        whose frames are those of its last recording. Returns the file written, if any."""
        loop = self.loop
        if not self.options.record or loop.replaying or loop.ticks == 0:
            return None
        if not leaving and not (loop.finished and loop.position >= loop.replay.last):
            return None
        if len(loop.frames) < 2 or loop.frames[-1] is self.recorded:
            return None
        self.recorded = loop.frames[-1]
        try:
            return self.replays.save(loop.frames, loop.settings, loop.started, automatic=True)
        except (OSError, ValueError) as error:
            self.say(f"the match was not recorded: {error}")
            return None

    def watched_only(self, asked: str) -> bool:
        """Whether a replay or the hit range is on screen and no match is played: then says that
        `asked` needs a live match."""
        if self.aside is not None:
            self.say(f"{asked}: leave the hit range first")
        elif self.loop.replaying:
            self.say(f"{asked}: a replay is only watched (the menu plays its match live)")
        return self.loop.replaying

    # Flying a ship, and the sides ------------------------------------------------------------

    def take_control(self, ship: int) -> None:
        """Fly this ship from the tick on screen (its side keeps the others): the camera
        follows it and zooms in. A branch (`MatchLoop.fly`): after a seek back, what was
        played after the tick on screen is replaced. A dead ship is not taken, nor any at
        the match's last tick."""
        loop = self.loop
        if loop.wanted[1] == ship or self.watched_only("Taking control"):
            return
        frame = loop.frames[loop.position]
        ships = frame.ships
        if frame.result >= 0 or not ships.alive[ship]:
            name = ship_name(ships.team, ships.ship_type, ship)
            self.say(f"{name} is dead" if frame.result < 0 else "the match is over at this tick")
            return
        loop.fly(ship)
        self.follow(ship)
        self.camera.zoom_in_to(FLYING_ZOOM)

    def release(self) -> None:
        """Stop flying: from the tick on screen the ship is its side's agent's again."""
        if self.loop.wanted[1] is not None:
            self.loop.fly(None)
            self.following = None

    def toggle_control(self) -> None:
        """Take control of the selected ship, or release the flown one (the C key)."""
        ship, flown = self.selected_ship(), self.loop.wanted[1]
        if flown is not None and (ship is None or ship == flown):
            self.release()
        elif ship is not None:
            self.take_control(ship)

    def set_side(self, team: int, spec: str) -> bool:
        """From the tick on screen, this agent plays `team` ("scripted", or a `net:` spec).
        A branch (`MatchLoop.play`): after a seek back, what was played after the tick on
        screen is replaced. Returns False, with a notice, for a spec of the wrong form; a
        spec that does not load is refused by the game process a moment later (a notice,
        the match and the settings as they were). The next Restart plays the agents on
        screen."""
        if self.watched_only("Changing a side"):
            return False
        agents = list(self.loop.wanted[0].agents)
        try:
            agents[team] = checked_agent(spec)
            if tuple(agents) != self.loop.wanted[0].agents:
                self.loop.play(tuple(agents))
        except ValueError as error:
            self.say(f"{TEAM_NAMES[team]}: {error}")
            return False
        return True

    def set_temperature(self, team: int, temperature: float) -> bool:
        """From the tick on screen, `team`'s network samples its actions at this temperature
        (`MatchSettings.temperatures`: 1 the policy's own distribution, 0 its most likely
        action). A branch (`MatchLoop.temper`): after a seek back, what was played after the
        tick on screen is replaced. Returns False, with a notice, in a replay or for a
        temperature no description takes. A scripted side has none: nothing is asked. The
        next Restart plays the temperatures on screen."""
        if self.watched_only("Changing a side's temperature"):
            return False
        wanted = self.loop.wanted[0]
        temperatures = list(wanted.temperatures)
        temperatures[team] = temperature
        try:
            asked = dataclasses.replace(wanted, temperatures=tuple(temperatures))
            if asked.temperatures != wanted.temperatures:
                self.loop.temper(asked.temperatures)
        except ValueError as error:
            self.say(f"{TEAM_NAMES[team]}: {error}")
            return False
        return True

    def warn(self, teams) -> None:
        """Say, as a notice, that the network seated on each of `teams` was trained on
        another game than the match on screen, when the game process found that it was
        (`loop.warnings`; the fleets card's mark beside the side lists every difference). A
        warning only: the side plays."""
        loop = self.loop
        said = []
        for team in teams:
            differences = loop.warnings[team]
            if differences:
                more = f" and {len(differences) - 1} more" if len(differences) > 1 else ""
                name = side_name(loop.sides[team])
                said.append(
                    f"{TEAM_NAMES[team]}: {name} was trained on another game "
                    f"({differences[0]}{more})"
                )
        if said:
            self.say("; ".join(said))

    def _answers(self) -> None:
        """Take what the game process said to the branches asked: a refusal is a notice; a
        branch taken makes the match's agents and their temperatures the next match's too,
        and a side it seated is warned about when its network was trained on another game
        (`warn`)."""
        loop = self.loop
        for kind, said in loop.answers:
            if kind == "refused":
                self.say(f"the match plays on as it was: {said}")
            else:
                seated = [
                    team
                    for team, spec in enumerate(loop.settings.agents)
                    if spec != self.settings.agents[team]
                ]
                self.settings = dataclasses.replace(
                    self.settings,
                    agents=loop.settings.agents,
                    temperatures=loop.settings.temperatures,
                )
                self.warn(seated)
        loop.answers.clear()

    # Commands (the controls and their shortcuts) ---------------------------------------------

    def say(self, text: str) -> None:
        """Show a notice under the top bar for a few seconds."""
        self.notice, self.notice_until = text, self.clock + NOTICE_SECONDS

    @property
    def view_team(self) -> int:
        """The view as the renderer takes it: SPECTATOR or a team."""
        return SPECTATOR if self.view == 0 else self.view - 1

    def set_view(self, view: int) -> None:
        """Show the battlefield as the spectator (0) or a team (1, 2) sees it."""
        self.view = view

    def cycle_view(self) -> None:
        """Switch to the next view: spectator, team 0, team 1."""
        self.view = (self.view + 1) % len(VIEWS)

    def _look(self, **changes) -> None:
        """Change the theme's look settings (they save with the theme)."""
        self.theme = dataclasses.replace(self.theme, **changes)

    @property
    def true_size(self) -> bool:
        """Ships at their size in metres (the theme's `true_size`)."""
        return self.theme.true_size

    @property
    def grid(self) -> str:
        """The dot grid's pattern, or "off" (the theme's `grid`)."""
        return self.theme.grid_pattern

    @property
    def contours(self) -> str:
        """The contours' shape set, or "off" (the theme's `contours`)."""
        return self.theme.contour_shapes

    @property
    def look_ahead(self) -> str:
        """When the camera leads a followed ship (the theme's `look_ahead`)."""
        return self.theme.look_ahead

    @property
    def bullet_look(self) -> BulletLook:
        """How bullets draw, from the theme's bullet settings."""
        theme = self.theme
        return BulletLook(
            style=theme.bullet_style,
            head_pixels=theme.bullet_head_size,
            trail_head_pixels=theme.bullet_trail_head_width,
            trail_tail_pixels=theme.bullet_trail_tail_width,
            trail_seconds=theme.bullet_trail_seconds,
        )

    def set_bullet_look(self, **changes) -> None:
        """Change the bullets' look: BulletLook fields (style, head_pixels,
        trail_head_pixels, trail_tail_pixels, trail_seconds)."""
        names = dict(
            style="bullet_style",
            head_pixels="bullet_head_size",
            trail_head_pixels="bullet_trail_head_width",
            trail_tail_pixels="bullet_trail_tail_width",
            trail_seconds="bullet_trail_seconds",
        )
        self._look(**{names[name]: value for name, value in changes.items()})

    def toggle_fps(self) -> None:
        """Show or hide the frame-rate readout (frames per second and frame time)."""
        self.show_fps = not self.show_fps

    def toggle_true_size(self) -> None:
        """Draw the ships at their size in metres, or never smaller than a minimum on
        screen (the default)."""
        self._look(true_size=not self.true_size)

    def set_grid(self, pattern: str) -> None:
        """Draw the dot grid in this pattern ("off": none)."""
        self._look(grid_pattern=pattern)

    def cycle_grid(self) -> None:
        """Switch the dot grid to the next pattern: off, square, triangle, hex."""
        patterns = ("off", *GRID_PATTERNS)
        self._look(grid_pattern=patterns[(patterns.index(self.grid) + 1) % len(patterns)])

    def set_contours(self, shapes: str) -> None:
        """Draw the distance contours from this shape set ("off": none)."""
        self._look(contour_shapes=shapes)

    def cycle_contours(self) -> None:
        """Switch the distance contours to the next shape set: off, fields, edge, fields
        and edge."""
        sets = ("off", *CONTOUR_SHAPE_SETS)
        self._look(contour_shapes=sets[(sets.index(self.contours) + 1) % len(sets)])

    def set_look_ahead(self, when: str) -> None:
        """Lead a followed ship's view in its direction of travel: "off", "flying" (the
        flown ship only) or "always"."""
        self._look(look_ahead=when)

    def leading(self) -> bool:
        """Whether the camera leads the followed ship now."""
        if self.look_ahead == "always":
            return True
        return self.look_ahead == "flying" and self.following == self.loop.pilot

    def cycle_theme(self) -> None:
        """Switch to the next theme in the library."""
        names = self.theme_names
        index = names.index(self.theme.name) if self.theme.name in names else -1
        self.set_theme(names[(index + 1) % len(names)])

    def set_theme(self, name: str) -> None:
        """Use the named theme."""
        self.theme = self.library.load(name)

    def set_scale(self, scale: float) -> None:
        """The interface scale (font and sizes)."""
        self.scale = scale
        self.interface.restyle()

    def toggle_editor(self) -> None:
        """Show or hide the theme editor."""
        self.editor.open = not self.editor.open

    def toggle_map_panel(self) -> None:
        """Show or hide the Map / mode panel."""
        self.map_panel.open = not self.map_panel.open

    def toggle_keys(self) -> None:
        """Show or hide the key list."""
        self.show_keys = not self.show_keys

    def toggle_menu(self) -> None:
        """Open the menu (pausing the match), or close it."""
        self.interface.toggle_menu()

    def toggle_pause(self) -> None:
        """Pause or play (a finished match paused at its end plays from its start)."""
        loop = self.loop
        if loop.paused and loop.finished and loop.position >= loop.replay.last:
            self.seek(0)
        loop.paused = not loop.paused

    def single_step(self) -> None:
        """One tick, while paused."""
        self.loop.single_step()

    def step_back(self) -> None:
        """One tick back, while paused."""
        if self.loop.paused:
            self.seek(self.loop.position - 1)

    def faster(self) -> None:
        """The next larger time scale."""
        self.loop.faster()

    def slower(self) -> None:
        """The next smaller time scale."""
        self.loop.slower()

    def set_time_scale(self, scale: float) -> None:
        """Play at this time scale (one of TIME_SCALES)."""
        if scale in TIME_SCALES:
            self.loop.time_scale = scale

    def fit(self) -> None:
        """Fit the arena in the view, or the hit range's two ships (and stop following)."""
        self.following = None
        self.camera.fit(self.frame.arena_radius)
        if self.aside is not None:
            ships = self.frame.ships
            across = float(np.hypot(np.ptp(ships.x), np.ptp(ships.y)))
            self.camera.follow(float(ships.x.mean()), float(ships.y.mean()))
            self.camera.zoom_in_to(self.frame.arena_radius / max(across, RANGE_VIEW))

    def select(self, selection: Selection | None) -> None:
        """Select a ship or a field (None clears the selection)."""
        self.selection = selection
        if selection is not None:
            self.interface.reveal("selection")

    def selected_ship(self) -> int | None:
        """The selected ship's sim index, if a ship is selected."""
        selection = self.selection
        return selection.index if selection is not None and selection.kind == "ship" else None

    def follow(self, ship: int | None) -> None:
        """Keep the camera on this ship (None: stop); it moves there now."""
        self.following = ship
        if ship is not None and self.frame.ships.alive[ship]:
            self.camera.follow(float(self.frame.ships.x[ship]), float(self.frame.ships.y[ship]))

    def toggle_follow(self) -> None:
        """Follow the selected ship, or stop following."""
        ship = self.selected_ship()
        self.following = None if self.following is not None or ship is None else ship

    def seek(self, tick: int) -> None:
        """Show this tick of the match (among those received)."""
        self.loop.seek(tick)
        self.feed = []
        self.last_shot[:] = -np.inf  # "last shot" counts from the shots seen since
        self.trails.clear()
        self.frame = self.loop.frame()

    def seek_marker(self, event: MatchEvent) -> None:
        """Show the moments before an event."""
        self.seek(event.tick - round(SEEK_BEFORE_MARKER / self.loop.tick_length))

    def quit(self) -> None:
        """Ask the window to close."""
        self.quit_requested = True

    def resize(self, width: int, height: int) -> None:
        """Take the target's new size in pixels."""
        self.renderer.resize(width, height)
        self.camera.resize(width, height)
        imgui.set_current_context(self.imgui_context)
        imgui.get_io().display_size = (width, height)

    # A frame ----------------------------------------------------------------------------------

    def update(self, elapsed: float) -> None:
        """Advance the match by `elapsed` seconds of display time and keep the trails, the
        followed ship's camera and the feed current."""
        self.elapsed = elapsed
        self.clock += elapsed
        self.frame_rate.add(elapsed)
        loop = self.loop
        loop.advance(elapsed)
        self.record()
        self._answers()
        self.ships_panel.update(self)
        if loop.failure is not None:  # said once
            self.say(f"the match stopped: {loop.failure}")
            loop.failure = None
        frame = loop.frame()
        self.trails.record(frame, loop.game_time, loop.restarted)
        loop.restarted[:] = False
        following = self.following
        if following is not None and frame.ships.alive[following]:
            x, y = float(frame.ships.x[following]), float(frame.ships.y[following])
            lead_x, lead_y = self.lead.update(
                following,
                x,
                y,
                loop.game_time,
                elapsed,
                self.camera,
                self.leading(),
            )
            self.camera.follow(x + lead_x, y + lead_y)
        else:
            self.lead.ship = None  # following again starts from no lead
        now = loop.ticks * loop.tick_length
        self.feed = [(when, event) for when, event in self.feed if now - when < FEED_SECONDS]
        self.frame = frame

    def outline(
        self, metres_per_pixel: float, ship_pixels: float | None = None
    ) -> np.ndarray | None:
        """The selection's outline (an arcs table) at this zoom, or None when nothing
        shown is selected (ship_pixels: see `outline_table`)."""
        selection = self.selection
        if selection is None:
            return None
        if (
            selection.kind == "ship"
            and not shown_ships(self.frame, self.view_team)[selection.index]
        ):
            return None
        return outline_table(
            self.theme,
            self.frame,
            selection.kind,
            selection.index,
            metres_per_pixel,
            ship_pixels,
            self.true_size,
        )

    # The prediction overlays of the frame (`overlays`): read from the loop's frames.

    def overlay_reading(self) -> Reading:
        """What the overlays read with the tick on screen (`overlays.Reading`)."""
        return Reading(self.loop.frames, self.loop.position)

    def offered_overlays(self) -> tuple[str, ...]:
        """The overlays the frames on screen hold arrays for."""
        return self.overlay_reading().offered()

    def toggle_overlay(self, name: str) -> None:
        """Turn an overlay on or off."""
        self.overlays.enabled ^= {name}

    def set_overlay_side(self, team: int | None) -> None:
        """Draw this team's arrays (None: the default, `overlays.Reading.provider`)."""
        self.overlays.side = team

    def _selected_team(self) -> int | None:
        ship = self.selected_ship()
        return None if ship is None else int(self.frame.ships.team[ship])

    def overlay_provider(self, name: str) -> int | None:
        """The team whose arrays overlay `name` draws now, or None."""
        reading = self.overlay_reading()
        return reading.provider(name, self.overlays.side, self._selected_team(), self.view_team)

    def active_overlays(self) -> tuple[str, ...]:
        """The overlays on that the frames on screen hold arrays for."""
        return tuple(name for name in self.offered_overlays() if name in self.overlays.enabled)

    def overlay_arrays(self) -> dict:
        """Each overlay on that has arrays this frame: its name to (the providing team, or
        -1 for physics, and its arrays). The bullet paths start at the drawn bullets."""
        bullets = self.frame.bullets
        return self.overlay_reading().drawn(
            self.overlays, self._selected_team(), self.view_team, (bullets.x, bullets.y)
        )

    def overlay_drawing(self) -> OverlayDrawing | None:
        """This frame's overlay tables, or None when no overlay draws on the battlefield
        (the readouts are the selection card's)."""
        drawn = self.overlay_arrays()
        drawn = {name: arrays for name, arrays in drawn.items() if name not in READOUTS}
        if not drawn:
            return None
        return overlay_drawing(
            self.theme,
            self.overlays,
            drawn,
            self.frame,
            self.camera.metres_per_pixel,
            self.true_size,
        )

    def draw(self, target: moderngl.Framebuffer) -> None:
        """Draw the last updated frame, the game's marks, the minimap and the interface
        onto `target`."""
        loop = self.loop
        self.renderer.draw(
            self.frame,
            self.view_team,
            self.camera,
            self.theme,
            self.trails,
            loop.game_time,
            target,
            overlay=self.outline(self.camera.metres_per_pixel),
            predictions=self.overlay_drawing(),
            true_size=self.true_size,
            playback=loop.time_scale,
            grid=self.grid,
            contours=self.contours if self.aside is None else "off",  # an empty arena has no shapes
            bullet_look=self.bullet_look,
        )
        marks.draw(
            self.renderer,
            self.camera,
            self.theme,
            loop.frames[loop.position],
            marks.marks_at(loop.frames, loop.position),
            self.view_team,
            self.draw_vision,
            target,
        )
        if self.aside is not None:
            range_loop.draw(self.renderer, self.camera, self.theme, loop, self.frame, target)
        imgui.set_current_context(self.imgui_context)
        imgui.get_io().delta_time = max(self.elapsed, 1e-4)
        imgui.new_frame()
        if self.show_interface:
            self.interface.draw()
        imgui.render()
        target.use()
        # The session's size, not target.size: moderngl's window framebuffer (context.screen)
        # keeps the size it had when the context was made, so after the window is resized
        # (or maximised at start) its size is stale and the interface drew into that corner,
        # its clip rectangles (in the display size) cutting most of it away.
        self.context.viewport = (0, 0, *self.renderer.size)
        self.renderer.draw_imgui(imgui.get_draw_data())

    def draw_minimap(self, side: int) -> int:
        """Draw the minimap at `side` pixels square; returns its texture's id for ImGui."""
        camera = self.minimap_camera
        camera.resize(side, side)
        camera.fit(self.frame.arena_radius)
        outline = self.outline(camera.metres_per_pixel, DOT_PIXELS)
        return self.renderer.draw_minimap(
            self.frame,
            self.view_team,
            camera,
            self.theme,
            shown_ships(self.frame, self.view_team),
            outline if outline is not None else np.zeros((0, 15), np.float32),
        )

    def close(self) -> None:
        """Record the match (`--record`), stop the game process and the Ships panel's solver
        and release the session's ImGui context."""
        self.close_range()
        self.record(leaving=True)
        self.loop.close()
        self.ships_panel.close()
        imgui.destroy_context(self.imgui_context)

    def file_theme(self) -> themes.Theme:
        """The current theme as its file holds it (what "Revert" restores)."""
        try:
            return self.library.load(self.theme.name)
        except FileNotFoundError:
            return self.theme


def offscreen_context() -> moderngl.Context:
    """An OpenGL 3.3 context without a window (EGL)."""
    return moderngl.create_context(standalone=True, backend="egl", require=330)


def read_pixels(framebuffer: moderngl.Framebuffer) -> np.ndarray:
    """(height, width, 3) uint8, top row first."""
    width, height = framebuffer.size
    data = np.frombuffer(framebuffer.read(components=3), np.uint8)
    return data.reshape(height, width, 3)[::-1]


def run_offscreen(options: Options) -> list[pathlib.Path]:
    """Render options.frames frames at 60 frames per second of display time; write each to
    options.offscreen/frame_NNNN.png (a check without a display). The context is its own,
    made current and released at the end: a caller with a context of its own makes that
    current again."""
    context = offscreen_context()
    size = (options.width, options.height)
    target = context.framebuffer(color_attachments=[context.texture(size, 4)])
    session = Session(options, context, options.width, options.height)
    session.show_fps = False  # its frames are a fixed step apart: the readout says nothing
    options.offscreen.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(options.frames):
        session.update(FRAME_SECONDS)
        session.draw(target)
        path = options.offscreen / f"frame_{index:04d}.png"
        write_png(path, read_pixels(target))
        paths.append(path)
    session.close()
    context.release()
    return paths
