"""Frame times of the live window's session drawing a match offscreen.

For each team size and view it starts a match as the window does (`lean.view.play.app.Session`
on an EGL context, the game in its own process) and draws it on the display clock with no
frame cap: each frame waits for the GPU to finish, as a swap without vsync would. It reports
the frame time's mean, percentiles and worst, the mean time of the frame's three stages
(`update`: the session takes the game's frames and moves the camera and the trails; `draw`:
the session's draw call, its Python and the interface included; `finish`: the wait for the
GPU), and the ticks shown per second beside the game's own rate (below it, the game process
did not keep up with the screen). The timing starts once the game process has sent its first
ticks; `setup_s` is the time from starting the session to then.

A second, shorter run times each pass of the renderer with its own timer
(`lean.view.play.render.renderer.PassTimer`): the GPU time from timer queries and the pass's
Python, uploads included. Reading the queries stalls the pipeline, so these frames are not
in the frame times.

The interface is drawn with a ship selected. `--no-interface` draws the battlefield alone,
for the interface's cost by difference.

    PYTHONPATH=. uv run --no-sync python toolbox/benchmarks/view_frame_times.py
        [--sizes 4 16 64] [--views team0 spectator] [--map NAME] [--seed 0]
        [--seconds 10] [--profile-frames 240] [--warmup-frames 120]
        [--width 1920] [--height 1080] [--threads 2] [--no-interface]
        [--contours NAME] [--output FILE]

Prints one JSON line per size and view, and appends it to `--output` when given. `match_ended`
says the match finished inside the measurement: the frames after its end are of a still
screen, so use a shorter `--seconds` or another `--seed`.

Run it on the machine's GPU with nothing else drawing. On software OpenGL (llvmpipe: a
container, CI) it runs, and its numbers say nothing about a GPU.
"""

import dataclasses
import json
import pathlib
import time
from typing import Literal

import numpy as np
import tyro

from lean.view.maps import DEFAULT
from lean.view.play.app import ContourShapes, Options, Session, offscreen_context
from lean.view.play.render.renderer import PassTimer
from lean.view.play.selection import Selection

FRAME_SECONDS = 1.0 / 60.0  # the display step of the warm-up and of the per-pass run


@dataclasses.dataclass
class Benchmark:
    """What is timed: the matches, the views and for how long."""

    sizes: tuple[int, ...] = (4, 16, 64)  # ships per team, a match each
    views: tuple[Literal["spectator", "team0", "team1"], ...] = ("team0", "spectator")
    map: str = DEFAULT.name  # a map's name (lean.view.maps)
    seed: int = 0
    seconds: float = 10.0  # timed play per size and view
    profile_frames: int = 240  # frames of the per-pass run
    warmup_frames: int = 120
    width: int = 1920
    height: int = 1080
    threads: int = 2  # torch's CPU threads in the game process
    output: pathlib.Path | None = None  # also append the results here, one JSON line each
    interface: bool = True  # draw the interface, a ship selected
    contours: ContourShapes | None = None  # the distance contours or "off"; not given: the theme's


def _summary(seconds: list[float]) -> dict:
    data = np.array(seconds) * 1e3
    percentiles = {f"p{level}": float(np.percentile(data, level)) for level in (50, 90, 99)}
    return {"mean": float(data.mean())} | percentiles | {"max": float(data.max())}


def measure(
    session: Session, target, seconds: float, profile_frames: int, warmup_frames: int
) -> dict:
    """Time frames of the session's match offscreen and return the measurement."""
    context = session.context
    for _ in range(warmup_frames):  # the first draws build what later frames reuse
        session.update(FRAME_SECONDS)
        session.draw(target)
    context.finish()
    loop = session.loop
    frames, stages = [], {"update": [], "draw": [], "finish": []}
    started_ticks = loop.ticks
    started = last = time.perf_counter()
    while last - started < seconds:
        now = time.perf_counter()
        session.update(now - last)
        updated = time.perf_counter()
        session.draw(target)
        drawn = time.perf_counter()
        context.finish()
        finished = time.perf_counter()
        frames.append(finished - now)
        stages["update"].append(updated - now)
        stages["draw"].append(drawn - updated)
        stages["finish"].append(finished - drawn)
        last = now
    wall = time.perf_counter() - started
    tick_rate = (loop.ticks - started_ticks) / wall
    ended = bool(loop.finished and loop.position >= loop.replay.last)

    timer = PassTimer(context)
    session.renderer.timer = timer
    gpu, cpu = {}, {}
    for _ in range(profile_frames):
        session.update(FRAME_SECONDS)
        session.draw(target)
        for name, value in timer.gpu().items():
            gpu.setdefault(name, []).append(value)
        for name, value in timer.cpu.items():
            cpu.setdefault(name, []).append(value * 1e3)
    session.renderer.timer = None

    grid = session.renderer.fields.grid
    return dict(
        frames=len(frames),
        frame_ms=_summary(frames),
        stage_ms={name: float(np.mean(values)) * 1e3 for name, values in stages.items()},
        tick_rate=tick_rate,
        real_time_rate=loop.time_scale / loop.tick_length,
        match_ended=ended,
        gpu_ms={name: float(np.mean(values)) for name, values in gpu.items()},
        pass_cpu_ms={name: float(np.mean(values)) for name, values in cpu.items()},
        fog_mask=list(session.renderer.fog.size) if session.renderer.fog.size else None,
        index_grid=dict(origin=grid.origin, texel=grid.texel, size=grid.size),
    )


def main() -> None:
    """Time every size and view and print a JSON line for each."""
    benchmark = tyro.cli(Benchmark)
    context = offscreen_context()
    size = (benchmark.width, benchmark.height)
    target = context.framebuffer(color_attachments=[context.texture(size, 4)])
    for ships in benchmark.sizes:
        for view in benchmark.views:
            options = Options(
                map=benchmark.map,
                ships_per_team=(ships,),
                seed=benchmark.seed,
                view=view,
                width=benchmark.width,
                height=benchmark.height,
                threads=benchmark.threads,
                contours=benchmark.contours,
            )
            started = time.perf_counter()
            session = Session(options, context, *size)
            loop = session.loop
            while loop.replay.last == 0 and not loop.finished:  # the game's first ticks
                loop.receive(block=True)
            setup = time.perf_counter() - started
            session.show_interface = benchmark.interface
            session.select(Selection("ship", 0))
            result = dict(
                ships_per_team=ships,
                view=view,
                setup_s=setup,
                renderer=context.info["GL_RENDERER"],
                interface=benchmark.interface,
                contours=session.contours,
            ) | measure(
                session,
                target,
                benchmark.seconds,
                benchmark.profile_frames,
                benchmark.warmup_frames,
            )
            session.close()
            print(json.dumps(result), flush=True)
            if benchmark.output is not None:
                with open(benchmark.output, "a") as file:
                    file.write(json.dumps(result) + "\n")
    context.release()


if __name__ == "__main__":
    main()
