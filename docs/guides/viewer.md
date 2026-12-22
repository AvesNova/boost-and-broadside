---
covers: [src/bnb/view/live.py, src/bnb/view/play/app.py, src/bnb/view/maps.py, src/bnb/view/replays.py]
reviewed: 2026-12-22 18:16
---

# Watch and fly a match in the viewer

The viewer, `python -m bnb.view.live`, opens a window on a match, lets you fly one of its
ships, and saves and reopens replays. Its flags are the fields of
`bnb.view.play.app.Options`:

<!-- generated: live-options -->

## Start a match

<!-- not-runnable: opens a window, needs a display; each flag was run here with --offscreen -->
```bash
uv run --no-sync python -m bnb.view.live                               # the default map, scripted against scripted
uv run --no-sync python -m bnb.view.live --ships-per-team 2 3 --seed 1  # 2 ships against 3
uv run --no-sync python -m bnb.view.live --agent0 net:DIR/rl.pt:ema     # team 0 plays a checkpoint
uv run --no-sync python -m bnb.view.live --fly 0                        # fly team 0's first ship
```

The command prints `window open`{.plain} with the time it took. In the window, F1 lists the
keys:

<!-- generated: play-keys -->

Without a display, `--offscreen` renders the same session to PNG files, one per frame, and
prints how many it wrote. This is the check that the viewer works on a machine:

<!-- runnable: needs EGL -->
```bash
out="$(mktemp -d)"
uv run --no-sync python -m bnb.view.live --ships-per-team 2 --seed 0 --fly 0 --draw-vision \
    --view team0 --offscreen "$out/frames" --frames 5
ls "$out/frames"
```

## Maps

`--map` takes a map's name. A map is the ships per team and the game settings below, where
they differ from the game's own; `default` is the game's own map
(`bnb.view.maps.DEFAULT`). An unknown name ends the command with the list of the names it
knows. Saved maps are JSON files, one per map, in your configuration directory
(`bnb.view.maps.USER`) or in the repository (`bnb.view.maps.PROJECT`). F3 opens the
map's settings in the window.

<!-- generated: map-settings -->

## Sides

`--agent0` and `--agent1` are `scripted` or a `net:CHECKPOINT`{.plain} spec with an
optional `:live`{.plain}, `:ema`{.plain} or `:uniform`{.plain} suffix, as in
[Rate agents](rate-agents.md). `--temperature0` and `--temperature1` set the temperature
a network side samples its actions at. `--runs` names the directory whose runs the window's
agent controls list (`bnb.view.runs.local_runs`).

## Replays

`--record` saves every live match as a replay file in the replays' directory: the one
`--replays` names, or `bnb.view.replays.DIRECTORY`. It keeps the newest `KEEP` automatic
recordings. `--replay` opens a saved match instead of starting one.

<!-- runnable: needs EGL -->
```bash
out="$(mktemp -d)"
uv run --no-sync python -m bnb.view.live --ships-per-team 2 --seed 0 --record \
    --replays "$out/replays" --offscreen "$out/frames" --frames 30
ls "$out/replays"
uv run --no-sync python -m bnb.view.live --replay "$out"/replays/*.npz \
    --offscreen "$out/again" --frames 3
```

Check that the replays' directory holds one file whose name carries the start time, the
team sizes, the two sides and the seed, and that the second command writes its frames.
[Make a video of a match](video.md) renders a replay file to a video.

## Overlays

`--overlays` turns prediction overlays on at the start, by name; `--overlay-side` picks
the side whose arrays they draw and `--truth` draws the truth beside them.

<!-- generated: overlay-names -->

<!-- runnable: needs EGL -->
```bash
out="$(mktemp -d)"
uv run --no-sync python -m bnb.train --smoke --device cpu --wandb off --out "$out/run"
uv run --no-sync python -m bnb.view.live --ships-per-team 2 --agent0 "net:$out/run/rl.pt:ema" \
    --overlays value --offscreen "$out/frames" --frames 2
```

## The Ships panel and themes

F2 opens the Ships panel on the ship's design inputs, the same inputs as
[the web tool](web-tool.md)'s. Its Hit test section, once unfolded, says how hard the design
is to hit and to kill: the effective hit radius, the hit chance, the damage per second and
the time to kill, by the angle a bullet comes from, at the range and aim error you set. The
game's own ship stands beside it, dim, where the two differ. The two deflector sliders there
change the test only; a match keeps the game's deflector.

Open the hit range, in the same section, sets the match aside for a live range: one ship
shoots at another without a pause. Drag either ship to move it and drag it with the right
button to turn it, or set the range and the angle in the panel. Each bullet leaves its path
on screen: it bends on the deflector's circle and changes to the target's colour where it
hits. The panel gives the last ten seconds' hits, damage per second and time to kill, and how
far from the target's centre the bullets pass before and after the turn. A change to the
design or the deflector flies from the next tick. Leave the hit range brings the match back
as it was.

`--theme` picks a shipped theme, T steps through them and E
opens the theme editor:

<!-- generated: play-themes -->
