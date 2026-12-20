"""The prediction overlays in the session, on an offscreen context (skipped where no EGL
context can be made): a network side's predictions cross the game process on its frames,
a branch replays them, each offered overlay draws, and the popup lists the offered ones.

One session and one match serve the file. The file is slow: the match start spawns a
process that imports torch and loads a checkpoint.
"""

import dataclasses

import numpy as np
import pytest
import torch

from lean.view.match import SCRIPTED, MatchSettings
from lean.view.play import overlays

WIDTH, HEIGHT = 1280, 900
TICKS = 150  # the ticks the tests wait for

pytestmark = pytest.mark.slow


def arrays(value, prefix: str = "") -> dict:
    """Every array and number of a (nested) dataclass by its dotted name."""
    if not dataclasses.is_dataclass(value):
        return {prefix: value}
    found = {}
    for field in dataclasses.fields(value):
        found |= arrays(getattr(value, field.name), f"{prefix}.{field.name}")
    return found


def same(first, second) -> bool:
    """Whether two frames hold the same values, their predictions included."""
    one, other = arrays(first), arrays(second)
    return one.keys() == other.keys() and all(
        np.array_equal(one[name], other[name]) for name in one
    )


def answered(loop, last: int = 0) -> None:
    """Wait until the game process has answered every branch and sent tick `last`."""
    while loop.awaiting or (loop.replay.last < last and not loop.finished):
        loop.receive(block=True)


@dataclasses.dataclass
class Shell:
    """The file's session, its render target and its app module."""

    app: object
    session: object
    target: object

    def draw(self, frames: int = 1) -> np.ndarray:
        """Advance and draw `frames` frames; the last one's pixels."""
        for _ in range(frames):
            self.session.update(self.app.FRAME_SECONDS)
            self.session.draw(self.target)
        return self.app.read_pixels(self.target).copy()

    def click(self, control: str) -> None:
        """Press and release the left button on a control of the last frame, by name."""
        from imgui_bundle import imgui

        rect = self.session.interface.controls.rect(control)
        io = imgui.get_io()
        io.add_mouse_pos_event(rect.x + 0.5 * rect.width, rect.y + 0.5 * rect.height)
        self.draw()
        io.add_mouse_button_event(0, True)
        self.draw()
        io.add_mouse_button_event(0, False)
        self.draw(2)


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    """A session on a fogged match, a fresh untrained network (team 0) against the scripted
    agent, with TICKS ticks received."""
    pytest.importorskip("moderngl")
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint
    from lean.view.maps import Maps
    from lean.view.play import app

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    directory = tmp_path_factory.mktemp("overlays")
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = directory / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    options = app.Options(width=WIDTH, height=HEIGHT, ships_per_team=(2, 2), seed=3)
    options.agent0 = f"net:{path}:ema"
    session = app.Session(
        options, context, WIDTH, HEIGHT, maps=Maps(directory / "user", directory / "project")
    )
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    answered(session.loop, TICKS)
    yield Shell(app, session, target)
    session.close()
    context.release()


def test_a_network_sides_frames_arrive_from_the_game_process_with_their_predictions(shell):
    loop = shell.session.loop
    assert loop.settings == MatchSettings((2, 2), 3, (loop.settings.agents[0], SCRIPTED))
    assert loop.failure is None and loop.replay.last >= TICKS
    deal, frame = loop.frames[0], loop.frames[TICKS // 2]
    assert deal.predictions.team0.heads is None and deal.predictions.team0.last_seen is not None
    heads = frame.predictions.team0.heads
    ships = len(frame.ships.x)
    assert heads.own.shape == (ships,) and heads.own.dtype == bool
    assert heads.next_state.x.dtype == np.float32 and heads.next_state.x[heads.observed].any()
    assert heads.value.values.shape == (ships, len(heads.value.levels))
    assert heads.enemy_action is None  # the default network has no such head
    assert frame.predictions.team1.heads is None
    assert frame.predictions.team1.dead_reckoning.shown.shape == (ships,)
    assert frame.predictions.team0.dead_reckoning is None
    for value in arrays(frame.predictions).values():  # numpy only crosses with the frame
        assert value is None or isinstance(value, np.ndarray)


def test_a_branch_through_the_game_process_replays_a_network_sides_predictions(shell):
    """A branch that changes nothing, asked at a tick already played: the process plays the
    ticks after it again and every frame comes back the same, predictions included."""
    session = shell.session
    loop, tick = session.loop, TICKS // 3
    before = list(loop.frames[: TICKS + 1])
    session.seek(tick)
    loop.fly(None)  # no ship is flown: the same agents, the same pilot
    answered(loop, TICKS)
    assert loop.position == tick and loop.settings.agents[1] == SCRIPTED
    assert all(old is new for old, new in zip(before[: tick + 1], loop.frames))
    again = loop.frames[tick + 1 : TICKS + 1]
    assert len(again) == TICKS - tick and all(
        new is not old for new, old in zip(again, before[tick + 1 :])
    )
    assert all(same(new, old) for new, old in zip(again, before[tick + 1 :], strict=True))


def busy_tick(frames: list) -> int:
    """A tick at which bullets fly, each team has an enemy it does not see, and team 0's
    first ship is alive."""
    return next(
        index
        for index in range(1, TICKS)
        if frames[index].bullets.active.any()
        and frames[index].predictions.team0.last_seen.shown.any()
        and frames[index].predictions.team1.dead_reckoning.shown.any()
        and frames[index].ships.alive[0]
    )


def test_the_session_draws_each_offered_overlay(shell):
    """Paused on one tick, each overlay alone changes the picture: the ones on the
    battlefield with the interface hidden (their tables have rows; the whole arena in view,
    but close on a ship for its next-state ghost, one tick ahead of it), the readouts in the
    selection card of a selected network ship (the card's own pixels: the scrubber grows
    while the game plays on)."""
    from lean.view.play.interface.layout import Layout

    session = shell.session
    loop = session.loop
    session.seek(busy_tick(loop.frames))
    loop.paused = True
    session.overlays = overlays.OverlaySettings()
    session.select(shell.app.Selection("ship", 0))
    session.show_fps = False  # its readout changes from frame to frame
    settle = 3  # frames: a card takes one to fit its new height
    card = Layout(WIDTH, HEIGHT, session.scale).selection  # where the card may draw
    rows, columns = slice(int(card.y), int(card.bottom)), slice(int(card.x), int(card.right))

    def picture(interface: bool) -> np.ndarray:
        pixels = shell.draw(settle)
        return pixels[rows, columns] if interface else pixels

    offered = session.offered_overlays()
    assert offered == tuple(name for name in overlays.NAMES if name != "enemy_action")
    assert session.active_overlays() == () and session.overlay_drawing() is None
    battlefield = [name for name in offered if name not in overlays.READOUTS]
    for names, interface in ((battlefield, False), (overlays.READOUTS, True)):
        session.show_interface = interface
        session.overlays.enabled = set()
        for name in names:
            if name not in offered:
                continue
            session.fit()
            if name == "next_state":
                session.camera.follow(
                    float(session.frame.ships.x[0]), float(session.frame.ships.y[0])
                )
                session.camera.zoom_in_to(shell.app.FLYING_ZOOM)
            plain = picture(interface)
            session.toggle_overlay(name)
            assert session.active_overlays() == (name,)
            drawing = session.overlay_drawing()
            if interface:
                assert drawing is None and name in session.overlay_arrays()
            else:
                made = len(drawing.segments) + len(drawing.circles) + len(drawing.ghosts["x"])
                assert made > 0, name
                if name in overlays.TRUTH:
                    session.overlays.truth = True
                    truth = session.overlay_drawing()
                    assert len(truth.circles) > len(drawing.circles), name
                    session.overlays.truth = False
            assert (picture(interface) != plain).any(), name
            session.toggle_overlay(name)
            assert (picture(interface) == plain).all(), name
    session.show_interface = True
    session.fit()


def test_the_overlays_button_opens_a_popup_that_lists_exactly_the_offered_overlays(shell):
    """A click on the top bar's button opens the submenu: a checkbox per offered overlay,
    whose arrays, and the truth; a click on a checkbox turns its overlay on."""
    session = shell.session
    session.overlays = overlays.OverlaySettings()
    session.show_interface = True
    session.select(None)
    shell.draw(2)
    assert shell_controls(shell) == set()  # closed: only the button itself
    shell.click("overlays")
    offered = session.offered_overlays()
    assert shell_controls(shell) == set(offered) | {"side", "truth"}
    sides = {
        name for name in session.interface.controls.current if name.startswith("overlays/side/")
    }
    assert sides == {"overlays/side/default", "overlays/side/team0", "overlays/side/team1"}
    shell.click(f"overlays/{offered[0]}")
    assert session.active_overlays() == (offered[0],)
    shell.click("overlays/side/team1")
    assert session.overlays.side == 1
    shell.click("overlays/truth")
    assert session.overlays.truth
    session.overlays = overlays.OverlaySettings()


def shell_controls(shell) -> set[str]:
    """The names under `overlays/` of the controls the last frame drew."""
    return {
        name.removeprefix("overlays/").split("/")[0]
        for name in shell.session.interface.controls.current
        if name.startswith("overlays/")
    }
