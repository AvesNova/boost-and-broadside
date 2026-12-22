"""A session of the play window drawn offscreen, for the tests: its controls clicked by name,
its matches waited for, and a network to play them."""

import contextlib
import dataclasses

import numpy as np
import pytest
import torch

WIDTH, HEIGHT = 1280, 900


@dataclasses.dataclass
class Shell:
    """A session with its app module, render target, context and options."""

    app: object
    session: object
    target: object
    context: object
    options: object
    first: tuple  # the settings of the match it started with and its number of ships

    def draw(self, frames: int = 1) -> np.ndarray:
        """Advance and draw `frames` frames; the last one's pixels."""
        for _ in range(frames):
            self.session.update(self.app.FRAME_SECONDS)
            self.session.draw(self.target)
        return self.app.read_pixels(self.target).copy()

    def click(self, control: str | None, across: float = 0.5, times: int = 1) -> None:
        """Press and release the left button `times` times on a control of the last frame, by
        name, at `across` of its width from its left edge (None: in the middle of the screen, on
        the battlefield)."""
        from imgui_bundle import imgui

        self.draw()  # a popup that has just opened takes a frame to settle where it draws
        io = imgui.get_io()
        if control is None:
            io.add_mouse_pos_event(0.5 * WIDTH, 0.5 * HEIGHT)
        else:
            rect = self.session.interface.controls.rect(control)
            io.add_mouse_pos_event(rect.x + across * rect.width, rect.y + 0.5 * rect.height)
        self.draw()
        for _ in range(times):
            io.add_mouse_button_event(0, True)
            self.draw()
            io.add_mouse_button_event(0, False)
            self.draw()
        self.draw()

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


@contextlib.contextmanager
def opened(maps=None, **options):
    """The Shell of a session with these options (bnb.view.play.app.Options), closed at the end;
    skips without a display context."""
    pytest.importorskip("moderngl")
    from bnb.view.play import app

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    settings = app.Options(width=WIDTH, height=HEIGHT, **options)
    session = app.Session(settings, context, WIDTH, HEIGHT, maps=maps)
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    first = (session.loop.settings, len(session.frame.ships.x))
    yield Shell(app, session, target, context, settings, first)
    session.close()
    context.release()


def answered(loop, last: int = 0) -> None:
    """Wait until the game process has answered every branch and sent tick `last`."""
    while loop.awaiting or (loop.replay.last < last and not loop.finished):
        loop.receive(block=True)


def fresh_checkpoint(directory, name: str = "net", **extra) -> str:
    """The `net:` spec of a fresh untrained network's checkpoint `name` in `directory`,
    holding `extra` beside what every checkpoint holds (a run's plan)."""
    from bnb import model
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = directory / f"{name}.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig(), **extra)
    return f"net:{path}:ema"
