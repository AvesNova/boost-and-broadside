# lean/view

Watching matches: offscreen MP4 replays and the live window.

## One match description

Every way of starting a match fills the one description, `match.MatchSettings`: ships per
team (the two teams may differ), the seed, each team's agent, and `game`, the GameConfig
fields a map sets (`match.MAP_SETTINGS`) where they differ from the game's own. A map is that
description saved by name without the seed and the agents (`maps.Map`, `maps.Maps`: JSON
files, yours or the project's). The command line (`play.app.Options.settings`), the menu's
New match and Maps pages and the live Map / mode panel all read and write it, and
`Session.new_match(settings)` plays it.

## The running path (no import of the old game)

`live`, `video` and everything they import load no `bnb` module and none of the reference
files below (`tests/test_imports.py` holds this in a fresh interpreter).

| Module | What it is |
|---|---|
| `match.py` | `MatchSettings`, `map_game`, `checked_agent`, `side_name`, and `Match` (batch 1, CPU; each team the scripted yardstick or a network side), `record`. |
| `maps.py` | `Map`, `DEFAULT` (the game's own), `Maps` (saved maps by name). |
| `snapshot.py` | `snapshot(config, state, ...)`: one environment as numpy (ships with the sight egg's reaches, the bullet ring by owner then slot (real bullets drawn; ghosts and contacted ones not), the fields in use, the zone's current radius, the tick's deaths, kills and collisions, the result). The only place, with `index_map` and `match`, that reads the game's `State`. `to_v2(frame)` fills the renderer's snapshot (`play.snapshot`: no zones, no respawns; the shrinking boundary shown at 0 once past it). |
| `index_map.py` | The one field texture builder: ln n on a grid from `lean.game.core.medium`, the whole grid at once, built where the game runs (`Match.index`). The live window's game process sends it with the deal and the renderer uploads it whole. |
| `marks.py` | Sight egg outlines, tracking circles, death crosses, collision rings, drawn after the renderer. |
| `interface.py` | The video's HUD: top bar, kill feed, minimap card, collision labels, the result card. |
| `video.py` | Offscreen MP4 + PNG stills: EGL context, `play.render.Renderer`, `marks`, `interface`, ffmpeg. |
| `live.py` | The entry point of the live window: `play.app.Options`, `Session`, `play.window.Window`; `--offscreen DIR --frames N` renders the session's frames to PNG (a check without a display). |
| `play/loop.py` | `MatchLoop`: the game runs in a child process (`produce`) ahead of the screen; the window keeps every frame and plays them back (pause, step, x1/4 to x8, scrubber, seek, kill markers). A match that cannot be dealt (an agent that does not load) fails with the game process's error. |
| `play/app.py` | `Options` and `Session`: `start`, `new_match`, `restart`, `new_map` (the next seed), views, themes, camera, selection, the notices of what is not ported. |
| `play/map_panel.py` | The Map / mode panel: New map, Restart match, Save map and the map form on the session's settings; an edit plays from the next match. |
| `play/interface/` | The cards and the menu. `map_form.py` is the form the New match page, the Maps page and the panel share: ships per team and a row per name of `MAP_SETTINGS`, each row's widget from the type of its value in `GameConfig()`, so a setting added to `MAP_SETTINGS` shows by itself. `menus.py` (New match: its `Draft` is a `MatchSettings` being edited), `map_editor.py` (the Maps page: save, rename, delete, play). |
| `play/render/`, `play/snapshot.py`, `play/camera.py`, `play/themes.py`, ... | The renderer and its passes, as copied, reading numpy snapshots only. |

The fog's sight test is the game's sight egg (lean.game.core.sight_pairs: the front half the
ellipse of semi-axes ahead along the nose and side across, the rear half behind along): the
observers' fourth value is the heading and the three reaches a uniform `egg` (`render/fog.py`,
`render/sight.frag.glsl`, `render/renderer.py`, `render/minimap.py`).

Commands (from the repository root, `PYTHONPATH=.`, `uv run --no-sync`):

    python -m lean.view.video --ships-per-team 4 --seeds 0 --out DIR [--no-fields]
        [--agent0 SPEC] [--agent1 SPEC] [--name STEM] [--threads 4]
        [--view spectator|0|1] [--tracking on|off] [--draw-vision] [--theme NAME]
        [--stills 0.25 0.5 1.0]
    python -m lean.view.live [--map NAME] [--ships-per-team 4 | --ships-per-team 2 3]
        [--seed 0] [--fields 0] [--agent0 SPEC] [--agent1 SPEC] [--no-tracking]
        [--draw-vision] [--view team0] [--theme NAME] [--threads 2]
        [--offscreen DIR --frames N]
    python -m pytest lean/view -q

`--map` is a map's name (`default`, the game's own, or a saved one); the other match flags go
over the map: `--ships-per-team` (one number for both teams, or two), `--fields N` (the map's
`field_count`; 0 plays without fields), `--no-tracking` (no tracking circle).

A self-play video of a checkpoint's averaged weights at 16v16 (`--name B16CR35C` writes
`B16CR35C-16v16-seed0.mp4` and its stills):

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. uv run --no-sync python -m lean.view.video \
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

## What works

The video: the sky, hatched boundary, fields (topographic fill, contours, band edges), the
distance contours (the theme's default), Komet silhouettes with shield and energy rings, trails
and wingtip vortices, tracers, fog per team (the sight egg), the minimap, the three themes;
sight eggs and tracking circles (`--draw-vision`), death and collision marks with the collision
damage.

The live window: views, theme switch and theme editor, true size, grid, contours, follow and
zoom, the fleets card (each team's agent in its heading; teams of unequal size), the
selection card, the kill feed, the minimap, pause, step, x1/4 to x8, the scrubber with kill
markers and seek, and the three screens on the one match description: the menu's New match
page (map, ships per team, field count, spawn rule, fog and tracking, lineup, seed, each
team's agent: scripted or a typed `net:` spec), the menu's Maps page (every map setting;
Save, Rename, Delete, Play) and the Map / mode panel (New map, Restart match, Save map, every
map setting; a change plays from the next match). Network sides play in the live window as
in the video (`--agent0`, `--agent1`, or the New match page).

## Not ported yet (each says so in the window when asked for)

| Feature | Its reference in `play/` (unchanged, importing the old game, not imported) | What porting takes |
|---|---|---|
| Tuning panel ("Ships") | `tuning.py`, `tuning_panel.py` | It retunes the old game's rules and card live; the game's card is derived by `lean.game.tuning`: a new panel over its design inputs, or the web tool's. Large. |
| Changing a side's agent during a match | `sides.py` | The agents are fixed at the match's start (`MatchSettings.agents`; the fleets card shows them). Changing one needs a command channel to the game process. |
| Flying a ship | `interface/flying.py`, `sides.py` | The game runs ahead in a child process: flying needs it stepped with the window and the human's action sent to it. The selection card's Take control and the C key say so; there are no flight keys. Medium. |
| Prediction overlays (all, including True bullet paths) | `overlays.py`, `predictions.py`, `render/predictions.py`, `interface/overlays.py` | They read the old game and Yemong's heads. The policy here has next-state logits (6 bins per ship), hit logits and value logits: next-state ghosts and the value card could be decoded by running the network for a side in the game process and sending its outputs with each frame; shot path, belief, density, enemy action and dead reckoning have no head. The renderer still takes a `predictions` argument for them. The selection card's readouts (the predicted action, the critic's values) went with the port: src/bnb/play/interface/inspector.py has them. |
| Replays (save, open) | `replay.py` | The old replays re-simulate the old game; the window keeps every frame of a match in memory instead. Saving the frames would be small. The menu's Replays and Save replay say so. |
| The frame-time benchmark | `benchmark.py` | It drives the old session's options. |
| The old maps and modes | `maps.py` | Replaced by `lean.view.maps`; kept for its modes (team deathmatch, frontline) and fixed layouts, which the game does not have yet. |

Also not shown: a ship's last action (the selection card's power and stick rows): a frame
carries no action yet (`State.pending` has it), and the game's stick and power levels need
their own names.

Zones: the game has no frontline zones or respawn waves (the zone pass draws nothing, and
the top bar's and the cards' code for those modes is still the copy's); its one zone is the
shrinking boundary (35 m/s from the 4,200 m arena), drawn as the hatched veil and the edge
line, with the top bar's edge label.

## Numbers

Offscreen 1920x1080 on the laptop's 4070 (EGL), CPU game: a 4v4 match of about 1,050 ticks
simulates in 4-5 s and renders and encodes in about 10 s more (scripted, before core's
current game). Network self-play on the CPU (4 threads, with a BC job on the GPU and CPU
load about 11): B16CR35C 4v4, 3,609 ticks, 107 s to simulate and 165 s in all; B4DR13D 4v4,
2,968 ticks, 76 s and 185 s; 16v16 about 3,200 ticks, 80-115 s and 150-220 s; B29CR29C 64v64,
2,635 ticks, 167 s and 221 s. An MP4 is 15-60 MB (CRF 22).

## Open

- The review of the copied play shell (`play/`): trim it to what the game has (the zone,
  respawn and score code of modes it does not have), and the naming rule (`to_v2`).
- Porting the features above; each port deletes its reference file.
- Starting a match blocks the window until the game process has dealt it (about 3 s on a
  laptop: the child's imports), as before.
