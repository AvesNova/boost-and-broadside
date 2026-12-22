"""Replay videos of a match: simulate on the CPU (bnb.view.match), draw each tick offscreen
as the live window does (bnb.view.play), in a standalone OpenGL
context (EGL), and encode with ffmpeg (H.264, yuv420p, faststart). One frame per tick
(30 Hz), the last held with the result.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run --no-sync python -m bnb.view.video \
        --ships-per-team 4 --seeds 0 --out DIR [--no-fields] [--view spectator|0|1]
        [--agent0 SPEC] [--agent1 SPEC] [--temperature0 T] [--temperature1 T] [--name STEM]
        [--tracking on|off] [--draw-vision] [--theme NAME] [--stills T ...]
    ... python -m bnb.view.video --replay FILE --out DIR [--name STEM] [the drawing flags]

`--replay FILE` draws a saved match (`bnb.view.replays`) instead of simulating one: the team
sizes, the seed, the agents and the map are the file's, and the flags that choose a match
(--seeds, --ships-per-team, --agent0, --agent1, --temperature0, --temperature1, --no-fields,
--tracking) are not read.

SPEC: scripted (default) or net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES], ema
by default (bnb.eval.store.network_agents); networks run on the CPU at batch 1. T: the
temperature a network side samples its actions at (1, the policy's own distribution, by
default; 0 takes its most likely action).

See src/bnb/view/NOTES.md.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import replays
from .match import OWN_TEMPERATURE, SCRIPTED, MatchSettings, record, side_name
from .play import themes
from .play.app import VIEWS, Options, Session, offscreen_context, read_pixels
from .play.interface.kill_feed import FEED_SECONDS
from .play.loop import ReplayLoop
from .play.png import write_png
from .snapshot import SPECTATOR, Snapshot

FPS = 30
HOLD_SECONDS = 3.0
WIDTH, HEIGHT = 1920, 1080
SCALE = 1.5  # the interface scale at 1080 lines
MARGIN = 450.0  # m around the living ships
SMALLEST_HALF = 1100.0  # m: the camera's smallest half height


def camera_path(frames: list[Snapshot], arena: float, aspect: float) -> np.ndarray:
    """(T, 3) centre x, y and half height (m) per frame: the living ships' bounding box with a
    margin, smoothed forward and backward (1 s), never cutting a living ship off
    (docs/rewrite/sections/replay/replay.py's camera)."""
    whole = arena * 1.08
    raw = np.zeros((len(frames), 3))
    need = np.zeros(len(frames))
    for t, frame in enumerate(frames):
        ships = frame.ships
        live = ships.alive if ships.alive.any() else np.ones_like(ships.alive)
        x, y = ships.x[live], ships.y[live]
        half = max((x.max() - x.min()) / aspect, y.max() - y.min()) / 2 + MARGIN
        raw[t] = (
            (x.min() + x.max()) / 2,
            (y.min() + y.max()) / 2,
            min(max(half, SMALLEST_HALF), whole),
        )

    def smooth(values: np.ndarray, seconds: float) -> np.ndarray:
        keep = math.exp(-1.0 / (seconds * FPS))
        out = values.copy()
        for t in range(1, len(out)):
            out[t] = keep * out[t - 1] + (1 - keep) * out[t]
        for t in range(len(out) - 2, -1, -1):
            out[t] = keep * out[t + 1] + (1 - keep) * out[t]
        return out

    path = smooth(raw, 1.0)
    for t, frame in enumerate(frames):
        ships = frame.ships
        live = ships.alive if ships.alive.any() else np.ones_like(ships.alive)
        reach = np.maximum(
            np.abs(ships.x[live] - path[t, 0]) / aspect, np.abs(ships.y[live] - path[t, 1])
        )
        need[t] = min(reach.max() + 350.0, whole)
    window = FPS // 2
    held = np.array([need[max(0, t - window) : t + window + 1].max() for t in range(len(need))])
    path[:, 2] = np.maximum(smooth(np.maximum(path[:, 2], held), 0.3), need)
    return path


class VideoRenderer:
    """A recorded match drawn offscreen at WIDTH x HEIGHT: a session of the window
    (`play.app.Session`) that plays the frames back one tick at a time, with a video's
    interface (`play.interface.presentation`) and a camera that keeps the living ships in
    view (`camera_path`). settings: the match's description."""

    def __init__(
        self,
        frames: list[Snapshot],
        settings: MatchSettings,
        view: int,
        theme: str,
        title: str,
        draw_vision: bool,
    ) -> None:
        self.frames = frames
        self.context = offscreen_context()
        self.target = self.context.framebuffer(
            color_attachments=[self.context.texture((WIDTH, HEIGHT), 4)]
        )
        options = Options(
            view=VIEWS[view + 1],
            theme=theme,
            draw_vision=draw_vision,
            scale=SCALE,
            width=WIDTH,
            height=HEIGHT,
        )
        loop = ReplayLoop(frames, settings)
        loop.paused = True  # `frame` steps it
        self.session = Session(options, self.context, WIDTH, HEIGHT, loop=loop)
        self.session.interface.title = title
        self.path = camera_path(frames, frames[0].arena_radius, WIDTH / HEIGHT)

    def frame(self, t: int, final: bool = False) -> bytes:
        """The RGB bytes of tick t (top row first). final: with the result card."""
        session, loop = self.session, self.session.loop
        if (
            not loop.position <= t <= loop.position + 1
        ):  # out of order: play the trails and the feed up to it
            session.seek(max(t - round(FEED_SECONDS / loop.tick_length), 0))
            session.update(0.0)
        while loop.position < t:
            loop.single_step()
            session.update(0.0)
        centre_x, centre_y, half = self.path[t]
        session.camera.follow(centre_x, centre_y)
        session.camera.metres_per_pixel = 2.0 * half / HEIGHT
        session.interface.show_result = final
        session.draw(self.target)
        return read_pixels(self.target).tobytes()

    def close(self) -> None:
        """Release the session and its OpenGL context."""
        self.session.close()
        self.context.release()


def encode(video: VideoRenderer, path: Path) -> None:
    command = [
        "/usr/bin/ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = len(video.frames)
    for t in range(count):
        process.stdin.write(video.frame(t))
    final = video.frame(count - 1, final=True)
    for _ in range(int(HOLD_SECONDS * FPS)):
        process.stdin.write(final)
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def summary(frames: list[Snapshot]) -> str:
    """One line on a recorded match: the result and when, the ships left, the deaths by
    cause (a ship's damage on the tick, the boundary or a collision) and the shots fired."""
    last = frames[-1]
    ships = last.ships
    left = [int((ships.alive & (ships.team == team)).sum()) for team in (0, 1)]
    result = {0: "team 0 wins", 1: "team 1 wins", 2: "draw"}.get(last.result, "unfinished")
    died = by_ship = 0
    collisions = sum(len(frame.events.collision_first) for frame in frames)
    for frame in frames:
        died += int(frame.events.died.sum())
        by_ship += int((frame.events.died & (frame.events.killer >= 0)).sum())
    shots = sum(int(frame.ships.fired.sum()) for frame in frames)
    return (
        f"{result} at {last.clock:.0f} s, ships left {left[0]}:{left[1]}, {died} deaths "
        f"({by_ship} by a ship, {died - by_ship} by the boundary), {collisions} collisions, "
        f"{shots} shots"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="draw this saved match instead of simulating one (the match flags are not read)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ships-per-team", type=int, default=4)
    parser.add_argument("--no-fields", action="store_true")
    parser.add_argument("--view", default="spectator", choices=("spectator", "0", "1"))
    parser.add_argument(
        "--agent0", default=SCRIPTED, help="team 0's agent: scripted or net:CHECKPOINT[:ema|...]"
    )
    parser.add_argument("--agent1", default=SCRIPTED, help="team 1's agent (as --agent0)")
    for team in range(2):
        parser.add_argument(
            f"--temperature{team}",
            type=float,
            default=OWN_TEMPERATURE,
            help=f"team {team}'s network samples at this temperature (1: its own; 0: greedy)",
        )
    parser.add_argument("--name", default=None, help="the file stem before -<size>-seed<k>")
    parser.add_argument("--tracking", choices=("on", "off"), default="on")
    parser.add_argument(
        "--draw-vision",
        action="store_true",
        help="each ship's sight egg and tracking circle",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for the game and the networks (batch 1: more threads only contend)",
    )
    parser.add_argument("--theme", default=themes.DEFAULT, choices=themes.shipped_names())
    parser.add_argument(
        "--stills",
        type=float,
        nargs="*",
        default=[0.25, 0.5, 1.0],
        help="also save PNG stills at these fractions of the game",
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(arguments.threads)
    view = SPECTATOR if arguments.view == "spectator" else int(arguments.view)
    size = arguments.ships_per_team
    draw_vision = arguments.draw_vision
    agents = (arguments.agent0, arguments.agent1)
    for seed in arguments.seeds if arguments.replay is None else ():
        started = time.perf_counter()
        game = {"field_count": 0} if arguments.no_fields else {}
        if arguments.tracking == "off":
            game["fog_tracking"] = False
        settings = MatchSettings(
            ships_per_team=(size, size),
            seed=seed,
            agents=agents,
            game=game,
            temperatures=(arguments.temperature0, arguments.temperature1),
        )
        frames = record(settings)
        if arguments.name is not None:
            stem = f"{arguments.name}-{size}v{size}-seed{seed}"
        else:
            stem = f"{side_name(agents[0])}_vs_{side_name(agents[1])}_{size}v{size}"
            stem += ("_nofields" if arguments.no_fields else "_fields") + f"_{arguments.view}"
            stem += f"_seed{seed}"
        title = (
            f"{arguments.name or side_name(agents[0]) + ' vs ' + side_name(agents[1])}"
            f" {size}v{size}, seed {seed}" + (", no fields" if arguments.no_fields else "")
        )
        video = VideoRenderer(frames, settings, view, arguments.theme, title, draw_vision)
        print(
            f"seed {seed}: {len(frames)} frames, simulated in "
            f"{time.perf_counter() - started:.0f} s",
            flush=True,
        )
        write(arguments, video, stem, started)
    if arguments.replay is not None:
        replay_video(arguments, view)


def write(arguments: argparse.Namespace, video: VideoRenderer, stem: str, started: float) -> None:
    """Print the match's summary and write its stills and its video as `stem` in --out."""
    frames = video.frames
    print("  " + summary(frames), flush=True)
    for fraction in arguments.stills:
        t = min(int(fraction * (len(frames) - 1)), len(frames) - 1)
        video.frame(t, final=fraction >= 1.0)
        write_png(arguments.out / f"{stem}_t{t:04d}.png", read_pixels(video.target))
    path = arguments.out / f"{stem}.mp4"
    encode(video, path)
    video.close()
    print(f"  wrote {path} in {time.perf_counter() - started:.0f} s", flush=True)


def replay_video(arguments: argparse.Namespace, view: int) -> None:
    """The video and the stills of a saved match (`--replay FILE`), named after the file
    (or `--name`) and titled from the match's settings."""
    started = time.perf_counter()
    try:
        frames, settings, _ = replays.load(arguments.replay)
    except replays.ReplayError as error:
        raise SystemExit(str(error)) from error
    first, second = settings.ships_per_team
    sides = " vs ".join(side_name(spec) for spec in settings.agents)
    stem = arguments.name or arguments.replay.stem
    title = f"{arguments.name or sides} {first}v{second}, seed {settings.seed}"
    video = VideoRenderer(frames, settings, view, arguments.theme, title, arguments.draw_vision)
    print(
        f"{arguments.replay.name}: {len(frames)} frames, read in "
        f"{time.perf_counter() - started:.0f} s",
        flush=True,
    )
    write(arguments, video, stem, started)


if __name__ == "__main__":
    main()
