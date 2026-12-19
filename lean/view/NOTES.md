# lean/view

Watching lean matches in v2's look: offscreen MP4 replays and the live window.

## NEEDS REVIEW: v2's play shell copied as-is

`lean/view/play/` is v2's `src/bnb/play` copied as it is, bloat and all, through an adaption
layer (author 2026-11-26; review and trim later). The project's no-legacy and naming rules are
waived for `lean/view/play/` until that review. It still imports `bnb.*` (core's `src/bnb`, v2's
game) for its rules objects, presets, maps and panels. Edits to the copy are few and marked
`lean:` in comments:

- the fog's sight test is lean's sight egg (lean.game.core.sight_pairs: the front half the
  ellipse of semi-axes ahead along the nose and side across, the rear half behind along): the
  observers' fourth value is the heading (v2: unused) and the three reaches a uniform `egg`
  (`render/fog.py`, `render/sight.frag.glsl`, `render/renderer.py`, `render/minimap.py`).
- the `NEEDS REVIEW` line in `play/__init__.py`.

## The adaption layer (lean code)

| Module | What it is |
|---|---|
| `snapshot.py` | `snapshot(config, state, ...)`: one lean environment as numpy (ships with the sight egg's reaches, the bullet ring in v2's slot layout (real bullets drawn; ghosts and contacted ones not), the fields in use (parked slots left out), the zone's current radius, the tick's deaths, kills and collisions, the result). The only place, with `index_map` and `match`, that reads lean's `State`. `to_v2(frame)` fills v2's `play.snapshot` dataclasses (no zones, no respawns; the shrinking boundary as v2's elimination boundary, shown at 0 once past it). |
| `index_map.py` | ln n on a grid from `lean.game.core.medium` (for the video; the live window uses v2's own builder, the same formula, built a few tiles per frame). |
| `match.py` | `MatchSettings` (sizes, seed, fields, tracking, each team's agent), `Match` (batch 1, CPU; each team the scripted yardstick or a network side), `record`. |
| `marks.py` | Lean's extras over v2's battlefield: sight egg outlines, tracking circles, death crosses, collision rings (v2's arcs and lines programs). |
| `interface.py` | The video's HUD in v2's ImGui style: top bar (view, ships left, clock, title), kill feed, minimap card, collision labels, the result card. |
| `video.py` | Offscreen MP4 + PNG stills: EGL context, v2's `Renderer`, `marks`, `interface`, ffmpeg. |
| `live.py` | The live window: v2's `Window` and `Session` (`LeanSession`) on a `LeanLoop`; the lean game runs in a child process and the window plays its ticks back like a replay. `--offscreen DIR --frames N` renders the session's frames to PNG (a check without a display). |

Commands (from the repository root, `PYTHONPATH=.:src`, `uv run --no-sync`):

    python -m lean.view.video --ships-per-team 4 --seeds 0 --out DIR [--no-fields]
        [--agent0 SPEC] [--agent1 SPEC] [--name STEM] [--threads 4]
        [--view spectator|0|1] [--tracking on|off] [--draw-vision] [--theme NAME]
        [--stills 0.25 0.5 1.0]
    python -m lean.view.live --ships-per-team 4 --seed 0 [--fields 0] [--view team0]
        [--draw-vision] [--theme NAME]
    python -m pytest lean/view -q

A self-play video of a checkpoint's averaged weights at 16v16 (`--name B16CR35C` writes
`B16CR35C-16v16-seed0.mp4` and its stills):

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:src uv run --no-sync python -m lean.view.video \
        --ships-per-team 16 --seeds 0 --agent0 net:RUN/rl.pt:ema --agent1 net:RUN/rl.pt:ema \
        --name B16CR35C --out DIR

Dependencies: the `view` extra (moderngl, imgui-bundle, glfw, pillow; also core dependencies
today) and the ffmpeg command line tool. On a Wayland session the `glfw` package loads its
Wayland library, which imgui-bundle cannot link against (`undefined symbol: glfwGetX11Window`):
set `PYGLFW_LIBRARY_VARIANT=x11`.

## Network sides

`--agent0` / `--agent1` take `scripted` (default) or an agent spec
`net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]` (lean.eval.store.network_agents;
ema, the averaged weights, by default; one weights kind per side). A network side is loaded by
`lean.eval.evaluator.load_policy` (the evaluator's own loader: the checkpoint's model config,
`nearest` applied, its bf16 setting) and stepped as the evaluation runner steps its seats:
`lean.model.agent.network_step` on the team's `lean.game.observe` view, the recurrent carry
starting at zero at the deal and carried tick to tick, one position offset per game drawn for
the network's `offset_span`, the joint action sampled from the logits (the match's generator).
On the CPU (bf16 only applies on a GPU, as in the runner), batch 1, `--threads` torch threads
(4 by default: at batch 1 more threads contend; 16 on the laptop was several times slower).
Check: B16CR35C's averaged weights against the scripted yardstick at 4v4, seed 0, won on both
sides (4:0 as team 0, 3:0 as team 1), as rated games say they should.

The video prints a one-line summary per match (result and time, ships left, deaths by a ship
or by the boundary, collisions, shots).

## What works through the adapter

The video: v2's sky, hatched boundary, fields (topographic fill, contours, band edges), the
distance contours (the theme's default), Komet silhouettes with shield and energy rings, trails
and wingtip vortices, tracers, fog per team (lean's sight egg), the minimap, the three themes.
Lean's extras: sight eggs and tracking circles (`--draw-vision`), death and collision marks
with the collision damage.

The live window: all of v2's session that does not drive v2's game: views, theme switch and
theme editor, true size, grid, contours, follow and zoom (v2's camera), the fleets card, the
selection/inspector card, the kill feed, the minimap, pause, step, x1/4 to x8, the scrubber
with kill markers and seek, the menus' New match (sizes and seed).

## Turned off (each needs more than an adapter)

| Feature | Why, and what adapting it would take |
|---|---|
| Prediction overlays (all, including True bullet paths) | They read v2's realtime game and Yemong's heads (`bnb.models.yemong.decode`). Lean's policy has next-state logits (6 bins per ship), hit logits and value logits: next-state ghosts and the value card could be decoded from them by running the lean network for a side in the game process and sending its outputs with each snapshot (about half a day); shot path, belief, density, enemy action and dead reckoning have no lean head. True bullet paths need lean's `bullet_motion` run forward in the game process (small). |
| Tuning panel ("Ships") | Retunes v2's realtime rules and card live; lean's card is derived by `lean.game.tuning`: a new panel over lean's design inputs, or the web tool's. Large. |
| Map editor / map panel | Edits v2's maps and modes (zones, shrink, spawns); lean has one fixed map and random fields per deal: adapting means a lean map format and deal from it. Medium. |
| Flying a ship | Needs the lean game stepped in step with the window with the human's action (the game now runs ahead in a child process): a command channel to the game process. Medium. |
| Changing sides in the live window (agent / Imugi / chaser) | v2's controllers; the video has network sides (`match.MatchSettings.agents`), the live window still plays the yardstick against itself: passing the agents to `LeanLoop`'s game process and a menu for them. Small. |
| v2 replays (record, open) | v2 replays re-simulate v2's game; the live window keeps every lean tick in memory instead. Saving lean frames would be small. |

Zones: lean has no frontline zones or respawn waves (the zone pass draws nothing); its one zone
is the shrinking boundary (35 m/s from the 4,200 m arena), drawn as v2's elimination boundary
(the hatched veil and the edge line; v2's top bar label in the live window).

## Numbers

Offscreen 1920x1080 on the laptop's 4070 (EGL), CPU game: a 4v4 match of about 1,050 ticks
simulates in 4-5 s and renders and encodes in about 10 s more (scripted, before core's
current game). Network self-play on the CPU (4 threads, with a BC job on the GPU and CPU
load about 11): B16CR35C 4v4, 3,609 ticks, 107 s to simulate and 165 s in all; B4DR13D 4v4,
2,968 ticks, 76 s and 185 s; 16v16 about 3,200 ticks, 80-115 s and 150-220 s; B29CR29C 64v64,
2,635 ticks, 167 s and 221 s. An MP4 is 15-60 MB (CRF 22).

## Open

- The review of `lean/view/play/` (trim to what lean uses, the naming and no-legacy rules).
- The prediction overlays on lean's model (above).
