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
from lean.view.match import MAP_SETTINGS, SCRIPTED, MatchSettings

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
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    session = shell.session
    settings = MatchSettings((1, 2), 0, (f"net:{path}:ema", SCRIPTED), {"field_count": 0})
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


def test_the_features_not_ported_say_so(shell):
    session = shell.session
    for ask in (
        session.toggle_tuning,
        session.toggle_overlays,
        session.toggle_control,
        lambda: session.take_control(0),
        session.open_replays,
        session.save_replay,
    ):
        session.notice = ""
        ask()
        assert "not ported" in session.notice
