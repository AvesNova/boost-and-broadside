"""Replays in the session, on an offscreen context (skipped where no EGL context can be made):
a live match saved and opened in the same session, what a replay on screen allows, the
`--replay` flag offscreen, and `--record`.

The file is slow: every live match spawns a game process that imports torch. Its matches are
tiny ones (`tiny`), which end within a few seconds of play.
"""

import dataclasses
import datetime

import numpy as np
import pytest

from lean.game import core
from lean.view import replays
from lean.view.match import Match, MatchSettings

from .test_branching import same

WIDTH, HEIGHT = 1280, 900
SMALL = (640, 480)  # the offscreen runs' frames
NETWORK = "net:RUN/checkpoints/rl.pt:ema"

pytestmark = pytest.mark.slow


def tiny(seed: int = 0) -> MatchSettings:
    """A match that is over soon: one ship a side, no fields, in an eighth of the arena, the
    boundary closing eight times as fast."""
    own = core.GameConfig()
    game = {
        "field_count": 0,
        "arena_radius": own.arena_radius / 8,
        "zone_shrink_speed": 8 * own.zone_shrink_speed,
    }
    return MatchSettings((1, 1), seed, game=game)


def received(loop, last: int | None = None) -> None:
    """Wait until the loop holds tick `last` (None: the whole match)."""
    while not loop.finished and (last is None or loop.replay.last < last):
        loop.receive(block=True)
    assert loop.failure is None


def all_same(first: list, second: list) -> bool:
    return len(first) == len(second) and all(same(*pair) for pair in zip(first, second))


def test_the_replay_flag_plays_a_file_offscreen_without_a_game_process(tmp_path, monkeypatch):
    """Before the file's session exists: the offscreen runner makes its own context."""
    pytest.importorskip("moderngl")
    from lean.view import live
    from lean.view.play import app, loop

    try:
        app.offscreen_context().release()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    match = Match(MatchSettings((2, 2), 3))
    frames = [match.frame()] + [match.step() for _ in range(20)]
    file = replays.save(tmp_path / "match.npz", frames, match.settings)

    def no_process(*arguments, **options):
        raise AssertionError("a replay starts no game process")

    monkeypatch.setattr(loop.MatchLoop, "__init__", no_process)
    out, count = tmp_path / "frames", 4
    flags = ("--offscreen", str(out), "--frames", str(count))
    live.main(["--replay", str(file), *flags, "--width", str(SMALL[0]), "--height", str(SMALL[1])])
    written = sorted(out.iterdir())
    assert len(written) == count and all(path.stat().st_size > 0 for path in written)
    assert written[0].read_bytes() != written[-1].read_bytes()  # the replay plays
    with pytest.raises(SystemExit, match="missing.npz"):
        live.main(["--replay", str(tmp_path / "missing.npz"), *flags])


@dataclasses.dataclass
class Shell:
    """The file's session, its render target and its context."""

    app: object
    session: object
    target: object
    context: object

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

    def shown(self, name: str) -> bool:
        """Whether the last frame drew a control of this name."""
        return name in self.session.interface.controls.current


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    pytest.importorskip("moderngl")
    from lean.view.play import app

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    kept = tmp_path_factory.mktemp("replays") / "kept"
    options = app.Options(ships_per_team=(1,), fields=0, width=WIDTH, height=HEIGHT, replays=kept)
    session = app.Session(options, context, WIDTH, HEIGHT)
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    yield Shell(app, session, target, context)
    session.close()
    context.release()


@pytest.fixture(scope="module")
def saved(shell) -> tuple:
    """A tiny match played live to its end and saved from the menu: its file and the frames
    the session held."""
    session = shell.session
    assert session.new_match(tiny())
    loop = session.loop
    received(loop)
    shell.draw(3)
    menu = session.interface.menu
    menu.show("main")
    shell.draw(2)
    assert "save replay" in shell.controls("menu")
    menu.save_replay()  # what the button does
    (entry,) = session.replays.entries()
    assert str(entry.path) in session.notice and menu.message == session.notice
    assert entry.path.parent == session.options.replays
    session.interface.close_menu()
    return entry, list(loop.frames), list(loop.markers())


def test_a_live_match_saved_from_the_menu_opens_in_the_same_session_as_a_replay(shell, saved):
    entry, live, markers = saved
    session = shell.session
    before = session.loop
    assert entry.ticks == len(live) - 1 and not entry.automatic and live[-1].result >= 0
    menu = session.interface.menu
    menu.show("replays")
    shell.draw(2)
    assert {"0", "open", "delete"} <= shell.controls("replays")
    assert menu.replays.chosen == entry.name
    assert menu.replays.play()  # what Open and a double click do
    loop = session.loop
    assert loop is not before and loop.replaying and loop.finished and not menu.is_open
    assert loop.settings == session.settings == tiny() and loop.pilot is None
    assert all_same(loop.frames, live) and loop.markers() == markers
    assert loop.position == 0 and session.selection is None and session.following is None
    assert len(session.trails.x) == len(loop.kills) == sum(tiny().ships_per_team)
    pixels = shell.draw(4)  # it plays from its start
    assert 0 < loop.position <= 4
    assert len(np.unique(pixels.reshape(-1, 3), axis=0)) > 50  # drawn, not one colour


def test_the_scrubber_seeks_a_replay_and_it_pauses_at_its_end(shell, saved):
    entry, live, markers = saved
    session = shell.session
    assert session.open_replay(entry.path)
    loop, last = session.loop, len(live) - 1
    session.seek(last + 100)  # clamped to the replay
    assert loop.position == last and session.frame.tick == live[last].tick
    loop.paused = True
    session.step_back()
    assert loop.position == last - 1
    session.single_step()
    assert loop.position == last
    kill = next(event for event in markers if event.kind == "kill")
    session.seek_marker(kill)
    lead = round(shell.app.SEEK_BEFORE_MARKER / loop.tick_length)
    assert loop.position == max(kill.tick - lead, 0)
    session.seek(kill.tick)
    by_then = [event for event in markers if event.kind == "kill" and event.tick <= kill.tick]
    assert loop.deaths[kill.ship] == 1 and loop.deaths.sum() == len(by_then)
    session.seek(last - 1)
    loop.paused = False
    shell.draw(6)
    assert loop.position == last and loop.paused  # the end: it stops there
    session.toggle_pause()  # play again: from the start
    assert loop.position == 0 and not loop.paused


def test_a_replay_shows_its_state_and_is_watched_not_played(shell, saved):
    """No New map or Restart in the top bar and no Save replay in the menu; taking control
    and changing a side say that a replay is only watched, and nothing changes."""
    entry, live, _ = saved
    session = shell.session
    assert session.new_match(tiny())  # a live match first: its controls
    shell.draw(2)
    assert shell.shown("restart") and shell.shown("new map")
    assert session.open_replay(entry.path)
    loop = session.loop
    shell.draw(2)
    assert not shell.shown("restart") and not shell.shown("new map") and shell.shown("pause")
    menu = session.interface.menu
    menu.show("main")
    shell.draw(2)
    assert "save replay" not in shell.controls("menu")
    assert {"restart", "replays", "new match"} <= shell.controls("menu")
    session.interface.close_menu()
    files = session.replays.entries()
    session.notice = ""
    assert session.save_replay() is None and "replay" in session.notice
    assert session.replays.entries() == files
    session.select(shell.app.Selection("ship", 0))
    for ask in (lambda: session.take_control(0), session.toggle_control):
        session.notice = ""
        ask()
        assert "replay" in session.notice
        assert loop.awaiting == 0 and loop.wanted == (tiny().agents, None) and loop.pilot is None
    session.notice = ""
    assert not session.set_side(0, NETWORK) and "replay" in session.notice
    assert session.loop is loop and loop.settings == session.settings == tiny()
    assert all_same(loop.frames, live)
    session.select(None)


def test_restart_and_new_map_leave_a_replay_for_a_live_match_of_its_settings(shell, saved):
    entry, live, _ = saved
    session = shell.session
    for leave, settings in (
        (session.restart, tiny()),
        (session.new_map, dataclasses.replace(tiny(), seed=tiny().seed + 1)),
    ):
        assert session.open_replay(entry.path) and session.loop.replaying
        assert leave()
        loop = session.loop
        assert not loop.replaying and isinstance(loop, shell.app.MatchLoop)
        assert loop.settings == session.settings == settings
        assert same(loop.frames[0], live[0]) == (settings == tiny())  # the same deal, or another


def test_a_file_that_does_not_read_leaves_what_is_on_screen(shell, tmp_path):
    session = shell.session
    loop, settings = session.loop, session.settings
    junk = tmp_path / "junk.npz"
    junk.write_text("not a replay")
    session.notice = ""
    assert not session.open_replay(junk)
    assert str(junk) in session.notice and session.loop is loop and session.settings == settings


def test_recording_saves_a_live_match_once_the_screen_reaches_its_end(shell, tmp_path, monkeypatch):
    """And not again while its frames are the same; a match left with no tick shown is not
    saved; one left midway is saved as far as it was received."""
    session = shell.session
    assert session.new_match(tiny(1))
    monkeypatch.setattr(session, "replays", replays.Replays(tmp_path))
    monkeypatch.setattr(session.options, "record", True)
    loop = session.loop
    received(loop)
    shell.draw(3)
    assert 0 < loop.position < loop.replay.last and session.replays.entries() == []
    session.seek(loop.replay.last)
    shell.draw()
    (entry,) = session.replays.entries()
    assert entry.automatic and entry.ticks == loop.replay.last
    assert entry.name.startswith(replays.name(loop.settings, loop.started))
    frames, settings, _ = replays.load(entry.path)
    assert all_same(frames, loop.frames) and settings == loop.settings
    session.seek(0)
    session.seek(loop.replay.last)
    shell.draw(3)
    assert session.new_match(tiny(2))  # left: its frames are the recording's
    assert session.replays.entries() == [entry]
    unseen = session.loop
    received(unseen, 5)  # frames of it came, and none was shown
    assert session.new_match(tiny(3))
    assert len(unseen.frames) > 5 and unseen.ticks == 0
    assert session.replays.entries() == [entry]
    midway = session.loop
    received(midway, 5)
    shell.draw(4)
    assert midway.ticks > 0
    assert session.new_match(tiny(4))
    newest, older = session.replays.entries()
    assert older == entry and newest.automatic
    assert newest.ticks == len(midway.frames) - 1 > 0
    assert replays.load(newest.path)[1] == tiny(3)


def test_recording_saves_on_quit_what_was_played_and_nothing_of_an_unwatched_match(shell, tmp_path):
    """A second session on the file's context, closed as the window closes it."""
    app = shell.app
    options = app.Options(
        ships_per_team=(1,), fields=0, width=WIDTH, height=HEIGHT, replays=tmp_path, record=True
    )
    unwatched = app.Session(options, shell.context, WIDTH, HEIGHT)
    received(unwatched.loop, 5)  # frames of it came, and none was shown
    unwatched.close()
    assert len(unwatched.loop.frames) > 5 and replays.Replays(tmp_path).entries() == []
    session = app.Session(options, shell.context, WIDTH, HEIGHT)
    loop = session.loop
    received(loop, 5)
    for _ in range(4):
        session.update(app.FRAME_SECONDS)
    assert loop.ticks > 0
    session.close()
    (entry,) = replays.Replays(tmp_path).entries()
    assert entry.automatic and entry.ticks == len(loop.frames) - 1
    assert replays.load(entry.path)[1] == options.settings()
    shell.draw()  # the file's session draws on


def click(shell, name: str, times: int = 1) -> None:
    """Click the control of this name with the mouse, as the window's input would."""
    from imgui_bundle import imgui

    shell.draw()  # a popup that has just opened takes a frame to settle where it draws
    rect = shell.session.interface.controls.rect(name)
    io = imgui.get_io()
    io.add_mouse_pos_event(rect.x + 0.5 * rect.width, rect.y + 0.5 * rect.height)
    shell.draw()
    for _ in range(times):
        io.add_mouse_button_event(0, True)
        shell.draw()
        io.add_mouse_button_event(0, False)
        shell.draw()


def test_the_replays_page_opens_on_a_double_click_and_deletes_after_its_popup(
    shell, saved, tmp_path, monkeypatch
):
    entry, live, _ = saved
    session = shell.session
    store = replays.Replays(tmp_path)
    monkeypatch.setattr(session, "replays", store)
    older = store.save(live[: len(live) // 2], tiny(), entry.started - datetime.timedelta(hours=1))
    newer = store.save(live, tiny(), entry.started)
    assert session.new_match(tiny())
    before, menu = session.loop, session.interface.menu
    menu.show("replays")
    shell.draw(2)
    assert [item.path for item in menu.replays.entries] == [newer, older]
    click(shell, "replays/1")  # one click chooses
    assert menu.replays.chosen == older.stem and session.loop is before and menu.is_open
    click(shell, "replays/delete")
    assert {"confirm", "cancel"} <= shell.controls("replays/delete")
    click(shell, "replays/delete/cancel")
    shell.draw()
    assert older.is_file() and not shell.controls("replays/delete")
    click(shell, "replays/0", times=2)  # a double click opens
    loop = session.loop
    assert loop is not before and loop.replaying and not menu.is_open
    assert all_same(loop.frames, live)
    menu.show("replays")
    shell.draw(2)
    click(shell, "replays/1")
    click(shell, "replays/delete")
    click(shell, "replays/delete/confirm")
    assert not older.exists() and newer.is_file()
    assert [item.path for item in menu.replays.entries] == [newer]
    session.interface.close_menu()
