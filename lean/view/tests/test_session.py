"""The session on an offscreen context (skipped where no EGL context can be made): it starts a
match from the options, plays the matches it is handed, and draws them with the interface.

One session serves the whole file (a match start costs a game process), so each test hands it
the match it needs and reads what the loop then plays. The file is slow: every match start
spawns a process that imports torch, seconds each on a loaded machine.
"""

import dataclasses

import numpy as np
import pytest
import torch

from lean.view.maps import DEFAULT, Map, Maps
from lean.view.match import (
    MAP_SETTINGS,
    OWN_TEMPERATURE,
    SCRIPTED,
    TEMPERATURE_RANGE,
    MatchSettings,
)
from lean.view.play import flight

WIDTH, HEIGHT = 1280, 900

pytestmark = pytest.mark.slow


@dataclasses.dataclass
class Shell:
    """The file's session, its render target, the options and the match it started with."""

    app: object
    session: object
    target: object
    options: object
    first: MatchSettings
    first_ships: int

    def draw(self, frames: int = 1) -> np.ndarray:
        """Advance and draw `frames` frames; the last one's pixels."""
        for _ in range(frames):
            self.session.update(self.app.FRAME_SECONDS)
            self.session.draw(self.target)
        return self.app.read_pixels(self.target)

    def click(self, control: str | None, across: float = 0.5) -> None:
        """Press and release the left button on a control of the last frame, by name, at
        `across` of its width from its left edge (None: in the middle of the screen, on the
        battlefield)."""
        from imgui_bundle import imgui

        io = imgui.get_io()
        if control is None:
            io.add_mouse_pos_event(0.5 * WIDTH, 0.5 * HEIGHT)
        else:
            rect = self.session.interface.controls.rect(control)
            io.add_mouse_pos_event(rect.x + across * rect.width, rect.y + 0.5 * rect.height)
        self.draw()
        io.add_mouse_button_event(0, True)
        self.draw()
        io.add_mouse_button_event(0, False)
        self.draw(2)

    def controls(self, prefix: str) -> set[str]:
        """The names under `prefix/` of the controls the last frame drew."""
        return {
            name.removeprefix(prefix + "/").split("/")[0]
            for name in self.session.interface.controls.current
            if name.startswith(prefix + "/")
        }


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    pytest.importorskip("moderngl")
    from lean.view.play import app

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    directory = tmp_path_factory.mktemp("maps")
    options = app.Options(width=WIDTH, height=HEIGHT)
    session = app.Session(
        options, context, WIDTH, HEIGHT, maps=Maps(directory / "user", directory / "project")
    )
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    ships = len(session.frame.ships.x)
    yield Shell(app, session, target, options, session.loop.settings, ships)
    session.close()
    context.release()


def answered(loop, last: int = 0) -> None:
    """Wait until the game process has answered every branch and sent tick `last`."""
    while loop.awaiting or (loop.replay.last < last and not loop.finished):
        loop.receive(block=True)


def fresh_checkpoint(directory, name: str = "net", **extra) -> str:
    """The `net:` spec of a fresh untrained network's checkpoint `name` in `directory`,
    holding `extra` beside what every checkpoint holds (a run's plan)."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = directory / f"{name}.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig(), **extra)
    return f"net:{path}:ema"


def other_than(settings: MatchSettings) -> MatchSettings:
    """A match that differs from `settings` in its seed, its (unequal) teams and its fields."""
    return MatchSettings((2, 3), settings.seed + 5, settings.agents, {"field_count": 0})


def test_a_session_starts_the_default_options_match_and_draws_a_frame(shell):
    assert shell.first == DEFAULT.match(seed=shell.options.seed) == shell.options.settings()
    assert shell.first_ships == sum(DEFAULT.ships_per_team)
    pixels = shell.draw()
    assert pixels.shape == (HEIGHT, WIDTH, 3)
    assert len(np.unique(pixels.reshape(-1, 3), axis=0)) > 50  # drawn, not one colour
    shell.session.show_interface = False
    bare = shell.draw()
    shell.session.show_interface = True
    assert (bare != shell.draw()).any()  # the interface draws over the battlefield


def test_a_new_match_plays_its_own_settings(shell):
    """Another seed, unequal teams and no fields reach the loop, the map and the cards."""
    session = shell.session
    settings = other_than(session.settings)
    before = session.loop
    assert session.new_match(settings)
    loop = session.loop
    assert loop is not before and loop.settings == session.settings == settings
    ships = session.frame.ships
    assert [int((ships.team == team).sum()) for team in (0, 1)] == list(settings.ships_per_team)
    assert len(loop.kills) == sum(settings.ships_per_team) == len(session.trails.x)
    assert len(session.frame.fields.x) == 0 and not loop.index.values.any()
    assert before.index.values.any()  # the match before had fields
    shell.draw(2)
    rows = {int(name) for name in shell.controls("fleet/ship")}
    assert rows == set(range(sum(settings.ships_per_team)))  # a row per ship of either team


def test_a_new_map_plays_the_same_settings_under_the_next_seed(shell):
    session = shell.session
    before, deal = session.settings, session.loop.frames[0]
    assert session.new_map()
    assert session.loop.settings == dataclasses.replace(before, seed=before.seed + 1)
    assert not np.array_equal(session.loop.frames[0].ships.x, deal.ships.x)


def test_a_restart_keeps_the_settings_and_deals_the_same_match(shell):
    session = shell.session
    before, loop, deal = session.settings, session.loop, session.loop.frames[0]
    shell.draw(3)
    assert session.restart()
    assert session.loop is not loop and session.loop.settings == before == session.settings
    again = session.loop.frames[0]
    assert np.array_equal(again.ships.x, deal.ships.x) and session.loop.position == 0


def test_a_change_in_the_map_panel_plays_from_the_next_match(shell):
    session, panel = shell.session, shell.session.map_panel
    playing = session.loop.settings
    form = panel.show(session)
    form.ships_per_team[1] += 1
    panel.apply(session)
    sizes = (playing.ships_per_team[0], playing.ships_per_team[1] + 1)
    assert session.settings == dataclasses.replace(playing, ships_per_team=sizes)
    assert session.loop.settings == playing and panel.show(session) is form
    form.ships_per_team[0] = 0  # no match takes it: refused, the settings stay
    panel.apply(session)
    assert panel.message and session.settings.ships_per_team == sizes
    form.ships_per_team[0] = sizes[0]
    assert session.restart()
    assert len(session.frame.ships.x) == sum(sizes) and session.loop.settings == session.settings
    played = session.settings
    session.settings = dataclasses.replace(played, seed=played.seed + 1)  # changed elsewhere
    assert panel.show(session) is not form and panel.show(session).ships_per_team == list(sizes)
    session.settings = played


def test_a_match_that_cannot_start_leaves_the_current_one_playing(shell):
    session = shell.session
    loop, settings = session.loop, session.settings
    missing = dataclasses.replace(settings, agents=(settings.agents[0], "net:/no/such/rl.pt"))
    assert not session.new_match(missing)
    assert session.loop is loop and session.settings == settings
    assert "rl.pt" in session.notice


def test_a_network_side_named_in_the_settings_plays_in_the_session(shell, tmp_path):
    """An agent spec reaches the game process: a fresh checkpoint's network plays team 0."""
    session = shell.session
    spec = fresh_checkpoint(tmp_path)
    settings = MatchSettings((1, 2), 0, (spec, SCRIPTED), {"field_count": 0})
    assert session.new_match(settings)
    loop = session.loop
    assert loop.sides == settings.agents
    loop.receive(block=True)
    assert loop.failure is None and loop.replay.last > 0
    shell.draw(2)
    assert "stopped" not in session.notice


def test_the_scrubber_seeks_among_the_ticks_received(shell):
    session = shell.session
    loop = session.loop
    while loop.replay.last == 0:
        loop.receive(block=True)
    last = loop.replay.last
    session.seek(last + 100)  # clamped to what has arrived
    assert loop.position == last and session.frame.tick == loop.frames[last].tick
    loop.paused = True
    session.step_back()
    assert loop.position == last - 1
    session.single_step()
    assert loop.position == last
    session.seek(0)
    loop.paused = False
    shown = loop.ticks
    shell.draw(4)  # 4 frames of display time: the match plays on from the start
    assert 0 < loop.position == loop.ticks - shown <= 4


def test_the_maps_page_and_the_map_panel_draw_a_row_for_every_map_setting(shell):
    session = shell.session
    session.maps.save(Map("big-sky", (2, 3), {"field_count": 2}))
    session.interface.menu.show("maps")
    session.map_panel.open = True
    shell.draw(4)
    session.interface.close_menu()
    session.map_panel.open = False
    for prefix in ("maps", "map"):
        assert set(MAP_SETTINGS) <= shell.controls(prefix), prefix
    session.interface.menu.show("new match")
    shell.draw(4)
    session.interface.close_menu()
    assert {"big-sky", DEFAULT.name} <= shell.controls("new match/map")
    assert {"start", "seed", "agent0", "agent1", "ships"} <= shell.controls("new match")


def test_a_ship_is_flown_with_the_keys_held_and_released_to_its_side(shell):
    """Take control at the tick on screen, a few ticks with a full left turn held, release:
    the camera follows and zooms in, the flying HUD and the Release controls draw, the held
    keys are the flown ship's action, and the ship is its side's again after."""
    from imgui_bundle import imgui

    from lean.view.play.interface import shortcuts

    session = shell.session
    assert session.new_match(MatchSettings((2, 2), 3, game={"field_count": 0}))
    loop, ship = session.loop, 1
    answered(loop, 12)
    session.seek(6)
    session.select(shell.app.Selection("ship", ship))
    shell.draw()
    assert "take control" in shell.controls("selection") and not shell.controls("flying")
    start = loop.position  # the tick on screen when control is taken
    assert 0 < start < loop.replay.last
    fitted = session.camera.metres_per_pixel
    session.toggle_control()  # the C key's method
    assert loop.awaiting == 1 and session.following == ship
    assert session.camera.metres_per_pixel == fitted / shell.app.FLYING_ZOOM
    answered(loop)
    assert loop.pilot == ship and loop.replay.last == start == loop.position
    io = imgui.get_io()
    keys = [shortcuts.FLIGHT_KEYS[name][0] for name in ("left", "snap")]
    for key in keys:
        io.add_key_event(key, True)
    held = [name in ("left", "snap") for name in flight.INPUTS]
    for _ in range(40):  # frames, until a few flown ticks are on screen
        shell.draw()
        answered(loop, loop.asked + 1)
        if loop.position >= start + 5:
            break
    assert loop.position >= start + 5 and list(loop.inputs) == held
    # The first flown tick was asked for before the interface had read the keys.
    rows = [tuple(frame.ships.action[ship]) for frame in loop.frames[start + 2 :]]
    assert rows and set(rows) == {flight.action(held)}
    assert {"release"} <= shell.controls("flying") and "release" in shell.controls("selection")
    assert session.interface.layout().flying_hud is not None
    for key in keys:
        io.add_key_event(key, False)
    shell.draw()
    assert not loop.inputs.any()
    flown = loop.position
    session.toggle_control()  # the same key releases
    answered(loop, flown + 10)
    assert loop.pilot is None and session.following is None and loop.replay.last >= flown + 10
    shell.draw(2)
    assert not shell.controls("flying") and "take control" in shell.controls("selection")
    session.select(None)


def test_a_dead_ship_or_one_at_the_matchs_last_tick_is_not_taken(shell):
    session = shell.session
    assert session.new_match(MatchSettings((2, 2), 3, game={"field_count": 0}))
    loop = session.loop
    while not loop.finished:
        loop.receive(block=True)
    session.seek(loop.replay.last)
    dead = np.flatnonzero(~loop.frames[loop.position].ships.alive)
    assert len(dead)  # the match ended: a ship died
    alive = np.flatnonzero(loop.frames[loop.position].ships.alive)
    for ship in (int(dead[0]), *(int(ship) for ship in alive[:1])):  # nor one at the last tick
        session.notice = ""
        session.take_control(ship)
        assert session.notice and loop.awaiting == 0 and loop.wanted[1] is None
    died = next(event.tick for event in loop.replay.events if event.kind == "kill")
    session.seek(died)
    session.notice = ""
    session.take_control(int(np.flatnonzero(~loop.frames[died].ships.alive)[0]))
    assert "dead" in session.notice and loop.awaiting == 0 and loop.wanted[1] is None


def test_a_side_changed_in_the_fleets_card_plays_from_the_tick_on_screen(shell, tmp_path):
    """The session's settings follow the match's agents, so a restart plays them; a spec that
    does not load, or of the wrong form, is a notice and nothing changes."""
    session = shell.session
    settings = MatchSettings((2, 2), 3, game={"field_count": 0})
    assert session.new_match(settings)
    loop, tick = session.loop, 5
    answered(loop, 4 * tick)
    session.seek(tick)
    before = list(loop.frames[: tick + 1])
    spec = fresh_checkpoint(tmp_path)
    assert session.set_side(0, spec)
    answered(loop, 2 * tick)
    shell.draw()
    changed = dataclasses.replace(settings, agents=(spec, SCRIPTED))
    assert loop.settings == changed == session.settings
    assert all(old is new for old, new in zip(before, loop.frames))
    assert {"team0", "team1"} <= shell.controls("fleet")
    assert shell.controls("fleet/team0") == {"agent"} == shell.controls("fleet/team1")
    assert "fleet/team0/agent/spec" in session.interface.controls.current  # a network: its box
    assert "fleet/team1/agent/spec" not in session.interface.controls.current
    session.notice = ""
    assert not session.set_side(1, "net:")  # the wrong form: said, nothing asked
    assert session.notice and loop.awaiting == 0
    session.notice = ""
    assert session.set_side(1, f"net:{tmp_path / 'missing.pt'}")  # asked, then refused
    answered(loop)
    shell.draw()
    assert "missing.pt" in session.notice and loop.settings == changed == session.settings
    assert session.restart() and session.loop.settings == changed  # the agents on screen
    assert session.set_side(0, SCRIPTED)
    answered(session.loop)
    shell.draw()
    assert session.settings == settings == session.loop.settings


def test_a_network_sides_temperature_slider_plays_from_the_tick_on_screen(shell, tmp_path):
    """The fleets card shows the slider under a network's agent and not under a scripted
    one. A click on it branches the match at the tick on screen to the temperature clicked;
    the session's settings follow, so a restart plays it; the menu's New match page has the
    same slider on its draft."""
    from lean.view.play.interface import agents

    session = shell.session
    spec = fresh_checkpoint(tmp_path)
    settings = MatchSettings((2, 2), 3, (spec, SCRIPTED), {"field_count": 0})
    assert session.new_match(settings)
    loop, tick = session.loop, 5
    answered(loop, 4 * tick)
    session.seek(tick)
    session.loop.paused = True
    shell.draw(2)
    slider = "fleet/team0/agent/temperature"
    current = session.interface.controls.current
    assert slider in current and "fleet/team1/agent/temperature" not in current
    before = list(loop.frames[: tick + 1])
    shell.click(slider, across=0.25)
    answered(loop, 2 * tick)
    shell.draw()
    low, _ = TEMPERATURE_RANGE
    cold, other = loop.settings.temperatures
    assert low < cold < OWN_TEMPERATURE == other
    written = (agents.TEMPERATURE_FORMAT % cold).split()[-1]
    assert cold == float(written)  # rounded to what the slider writes, so 1.00 is exactly 1
    assert loop.settings == dataclasses.replace(settings, temperatures=(cold, other))
    assert session.settings == loop.settings and loop.position == tick
    assert all(old is new for old, new in zip(before, loop.frames))
    assert session.interface.dragged_temperatures == [None, None]
    assert not session.set_temperature(0, low - 1.0) and session.notice and loop.awaiting == 0
    assert session.set_temperature(1, low) and loop.awaiting == 0  # a scripted side has none
    assert session.restart() and session.loop.settings.temperatures == (cold, other)
    session.interface.menu.show("new match")
    shell.draw(2)
    sliders = {name for name in shell.controls("new match") if name.startswith("agent")}
    current = session.interface.controls.current
    assert sliders == {"agent0", "agent1"} and "new match/agent0/temperature" in current
    assert "new match/agent1/temperature" not in current
    assert session.interface.menu.draft.temperatures == [cold, other]
    session.interface.close_menu()


def test_a_run_picked_from_the_runs_dropdown_plays_its_latest_checkpoint(shell, tmp_path):
    """The fleets card's runs dropdown, beside a network's spec box, lists the runs directory
    when it opens (none: it says so and nothing fails); a run clicked there plays its latest
    checkpoint from the tick on screen. The New match page has the same dropdown."""
    import shutil

    from lean import train
    from lean.view import runs

    session = shell.session
    spec = fresh_checkpoint(tmp_path)
    settings = MatchSettings((2, 2), 3, (spec, SCRIPTED), {"field_count": 0})
    assert session.new_match(settings)
    loop = session.loop
    answered(loop, 10)
    loop.paused = True
    local = session.interface.runs
    assert local.directory == runs.DIRECTORY  # no --runs: the data directory's
    local.directory = tmp_path / "runs"
    shell.draw(2)
    dropdown = "fleet/team0/agent/runs"
    current = session.interface.controls.current
    assert dropdown in current and "fleet/team1/agent/runs" not in current
    shell.click(dropdown)  # no such directory: an empty list
    assert local.listed == [] and not shell.controls(dropdown) and loop.awaiting == 0
    shell.click(None)  # elsewhere: the dropdown closes
    saved = local.directory / "first-run" / train.CHECKPOINTS / "rl_1.pt"
    saved.parent.mkdir(parents=True)
    shutil.copy(spec.removeprefix("net:").rsplit(":", 1)[0], saved)
    shell.click(dropdown)  # listed again as it opens
    (run,) = local.listed
    assert run.checkpoint == train.latest_checkpoint(saved.parents[1])
    assert shell.controls(dropdown) == {run.name}
    shell.click(f"{dropdown}/{run.name}")
    answered(loop, 10)
    shell.draw()
    assert loop.settings == dataclasses.replace(settings, agents=(run.spec, SCRIPTED))
    assert session.settings == loop.settings and not shell.controls(dropdown)
    session.interface.menu.show("new match")
    shell.draw(2)
    assert "new match/agent0/runs" in session.interface.controls.current
    assert "new match/agent1/runs" not in session.interface.controls.current
    shell.click("new match/agent0/runs")
    shell.click(f"new match/agent0/runs/{run.name}")
    assert session.interface.menu.draft.agents == [run.spec, SCRIPTED]
    session.interface.close_menu()
    local.directory = runs.DIRECTORY
    session.select(None)


def test_a_side_seated_from_a_checkpoint_trained_on_another_game_shows_the_warning(shell, tmp_path):
    """Seated at the deal or during the match, a network whose checkpoint records another
    game plays, with a notice and a mark before its agent on the fleets card; one whose
    checkpoint records nothing, a scripted side and a network on its training game have
    none."""
    from lean.view import trained
    from lean.view.play.interface import fleets

    from .test_trained import other_game, plan

    session = shell.session
    final = fresh_checkpoint(tmp_path)
    elsewhere = fresh_checkpoint(tmp_path, "elsewhere", plan=plan(**other_game()))
    settings = MatchSettings((2, 2), 3, (elsewhere, SCRIPTED), {"field_count": 0})
    expected = trained.differences(trained.recorded_game({"plan": plan(**other_game())}), settings)
    assert expected
    session.notice = ""
    assert session.new_match(settings)  # seated at the deal: it plays, and says so
    loop = session.loop
    answered(loop, 5)
    shell.draw(2)
    assert loop.warnings == (expected, ()) and loop.replay.last >= 5
    assert "another game" in session.notice and expected[0] in session.notice
    assert shell.controls("fleet/team0") == {"agent", "warning"}
    assert shell.controls("fleet/team1") == {"agent"}
    assert all(line in fleets.warning_text(expected) for line in expected)
    session.notice = ""
    assert session.set_side(1, elsewhere) and session.set_side(0, final)
    answered(loop, 10)
    shell.draw(2)
    assert loop.warnings == ((), expected) and expected[0] in session.notice
    assert shell.controls("fleet/team0") == {"agent"}
    assert shell.controls("fleet/team1") == {"agent", "warning"}
    session.notice = ""
    assert session.set_side(1, SCRIPTED)
    answered(loop, 10)
    shell.draw(2)
    assert loop.warnings == ((), ()) and not session.notice
    assert "warning" not in shell.controls("fleet/team0") | shell.controls("fleet/team1")
    at_home = dataclasses.replace(settings, game=other_game())
    assert session.new_match(at_home) and session.loop.warnings == ((), ())
    assert not session.notice
