---
covers: [src/bnb/view/video.py]
reviewed: 2026-12-22 18:06
---

# Make a video of a match

`python -m bnb.view.video` draws a match offscreen with the viewer's renderer, one frame
per tick, and encodes it with ffmpeg. It needs EGL and ffmpeg
([Install](../getting-started/install.md)) and no display. It either simulates a match on
the CPU or draws a saved replay.

## From a replay

A replay is a file the viewer records ([Watch and fly a match](viewer.md#replays)). This
records a few ticks and renders them:

<!-- runnable: needs EGL -->
```bash
out="$(mktemp -d)"
uv run --no-sync python -m bnb.view.live --ships-per-team 2 --seed 0 --record \
    --replays "$out/replays" --offscreen "$out/frames" --frames 30
uv run --no-sync python -m bnb.view.video --replay "$out"/replays/*.npz \
    --out "$out/video" --name demo
ls "$out/video"
```

With `--replay`, the team sizes, the seed, the agents and the map are the file's: the
flags that choose a match are not read.

## From a simulated match

<!-- not-runnable: minutes of software rendering without a GPU; the first command was run here at 1 ship per team -->
```bash
uv run --no-sync python -m bnb.view.video --ships-per-team 4 --seeds 0 --out DIR
uv run --no-sync python -m bnb.view.video --ships-per-team 4 --seeds 0 1 2 --out DIR \
    --agent0 net:RUN/rl.pt:ema --agent1 net:RUN/rl.pt:ema --name NAME
```

Each seed is one match and one video. `--agent0` and `--agent1` take `scripted` or a
`net:CHECKPOINT`{.plain} spec; a network side runs on the CPU.

## What to check afterwards

- For each match the command prints the frame count and the simulation or reading time,
  then the result (the winner or `unfinished`, the ships left, deaths, collisions and
  shots), then `wrote`{.plain} with the video's path.
- The output directory holds one `.mp4`{.plain} per match and one PNG still per fraction
  of `--stills`, named with the tick.
- Without `--name`, a simulated match's files are named for the two sides, the team size,
  the fields, the view and the seed. With `--name` and `--replay`, the video is
  `NAME.mp4`{.plain}.

## Every flag

<!-- generated: video-flags -->
