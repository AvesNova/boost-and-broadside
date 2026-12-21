# lean/view

Watching matches: offscreen MP4 replays and the live window.

## One match description

Every way of starting a match fills the one description, `match.MatchSettings`: ships per
team (the two teams may differ), the seed, each team's agent, `game`, the GameConfig
fields a map sets (`match.MAP_SETTINGS`) where they differ from the game's own, `card`,
the ships' tuning: by ship type, the card fields that differ from the game's own row
(`match.map_card`; The ships' tuning, below), and `temperatures`, each team's sampling
temperature (Network sides, below). A map is that description saved by name
without the seed, the agents and their temperatures (`maps.Map`, `maps.Maps`: JSON files,
yours or the project's; a map that tunes the ships holds its `card` inline). The command line
(`play.app.Options.settings`), the menu's New match and Maps pages, the live Map / mode
panel and the Ships panel all read and write it, and `Session.new_match(settings)` plays it.

## The running path (no import of the old game)

`live`, `video` and everything they import load no `bnb` module and not the reference
file below (`tests/test_imports.py` holds this in a fresh interpreter).

| Module | What it is |
|---|---|
| `match.py` | `MatchSettings`, `map_game`, `map_card`, `checked_agent`, `checked_temperatures`, `side_name`, and `Match` (batch 1, CPU; each team the scripted yardstick or a network side; `pilot`, one ship flown; `moment` / `restore` / `change`, the match kept at a tick, played on from it, its agents, their temperatures, its ship card and its pilot changed; `warnings`, what differs from the game a network side was trained on; `close`, the game's own card back), `place` (the process's ship card for one match), `record`. |
| `runs.py` | The local runs a network side is picked from: `local_runs` (the folders of `data/runs` beside the checkout, newest first, each with its latest checkpoint and that checkpoint's `net:` spec). Network sides, below. |
| `trained.py` | What a network was trained on against the match: `recorded_game` (the game a checkpoint's plan records) and `differences` (each setting that differs, and a tuned card). Network sides, below. |
| `maps.py` | `Map` (with its ship card), `DEFAULT` (the game's own), `Maps` (saved maps by name). |
| `replays.py` | A match saved as its frames: `save`, `load`, `Replays` (the directory of saved replays). The format is in its docstring; Replays, below. |
| `snapshot.py` | `snapshot(config, state, ...)`: one environment as numpy (ships with the sight egg's reaches and the action each chose on the tick, the bullet ring by owner then slot (real bullets drawn; ghosts and contacted ones not), the fields in use, the zone's current radius, the tick's deaths, kills and collisions, the result). The only place, with `index_map` and `match`, that reads the game's `State`. `to_v2(frame)` fills the renderer's snapshot (`play.snapshot`: no zones, no respawns; the shrinking boundary shown at 0 once past it). |
| `predictions.py` | What each side knows and predicts, made where the game runs and put on every frame as numpy (`snapshot.Predictions`): a network side's full pass (`network_decision`), its joint action sampled at the side's temperature (`sampled_joint`), and its heads decoded with the model's own supports, each team's last sighting of the enemies it does not see, a scripted side's dead reckoning of them. Prediction overlays, below. |
| `index_map.py` | The one field texture builder: ln n on a grid from `lean.game.core.medium`, the whole grid at once, built where the game runs (`Match.index`). The live window's game process sends it with the deal and the renderer uploads it whole. |
| `marks.py` | Sight egg outlines, tracking circles, death crosses, collision rings, drawn after the renderer. |
| `interface.py` | The video's HUD: top bar, kill feed, minimap card, collision labels, the result card. |
| `video.py` | Offscreen MP4 + PNG stills: EGL context, `play.render.Renderer`, `marks`, `interface`, ffmpeg. |
| `live.py` | The entry point of the live window: `play.app.Options`, `Session`, `play.window.Window`; `--offscreen DIR --frames N` renders the session's frames to PNG (a check without a display). |
| `play/loop.py` | `Playback`: the frames kept and played back (pause, step, x1/4 to x8, scrubber, seek, kill markers), with no game process. `MatchLoop` is the live match on it: the game runs in a child process ahead of the screen. `fly(ship)`, `play(agents)`, `temper(temperatures)` and `retune(card)` branch the match at the tick on screen; a flown ship's ticks are asked for one input at a time. A match that cannot be dealt (an agent that does not load) fails with the game process's error. `ReplayLoop` is a saved match on it: its frames, whole from the start. |
| `play/game_process.py` | The game process: `Game` (the match with its bounded history of moments; `branch(tick, settings, pilot)`: the description to play on as, its agents, their temperatures and its card) and `produce` (the messages both ways, in its docstring). |
| `play/flight.py` | The pilot's inputs as an action (`INPUTS`, `action`), and the names an action is written with (`stick_name`, `POWER_NAMES`). |
| `play/overlays.py` | The prediction overlays on the window's side: the table of them (`OVERLAYS`), the viewer's choices, and `Reading`, what they read from the frames with a tick on screen (which are offered, whose arrays, the bullet paths ahead, the ghosts). `render/predictions.py` turns the arrays into drawing tables, `interface/overlays.py` is the top bar's popup, and the selection card (`interface/inspector.py`) has the readouts. |
| `play/app.py` | `Options` and `Session`: `start`, `new_match`, `restart`, `new_map` (the next seed), `take_control`, `release`, `set_side`, `set_temperature`, `retune`, `warn` (the notice for a network trained on another game), views, themes, camera, selection. |
| `play/map_panel.py` | The Map / mode panel: New map, Restart match, Save map and the map form on the session's settings; an edit plays from the next match. |
| `play/ships_panel.py` | The Ships panel: the design inputs' rows generated from the solver's "ready" message, the profile and the units, Reset, Restart match, the Live switch, Save design / Load design; `Solver`, the solver process (`lean.tool.worker`) as the panel talks to it. The ships' tuning, below. |
| `play/interface/` | The cards and the menu. `agents.py` is a team's agent control (scripted, or a `net:` spec typed or picked from the local runs' dropdown, and a network's temperature slider), shared by the New match page and the fleets card; `flying.py` the flying HUD; `shortcuts.py` the shortcuts and the flight keys. `map_form.py` is the form the New match page, the Maps page and the panel share: ships per team and a row per name of `MAP_SETTINGS`, each row's widget from the type of its value in `GameConfig()`, so a setting added to `MAP_SETTINGS` shows by itself; the map's ship card is carried, shown as one line ("Ships: tuned, N values differ") with Clear. `sliders.py` has the rows of numbers (label, slider, number box, unit) the Ships panel draws. `menus.py` (New match: its `Draft` is a `MatchSettings` being edited), `map_editor.py` (the Maps page: save, rename, delete, play). |
| `play/render/`, `play/snapshot.py`, `play/camera.py`, `play/themes.py`, ... | The renderer and its passes, as copied, reading numpy snapshots only. |

The fog's sight test is the game's sight egg (lean.game.core.sight_pairs: the front half the
ellipse of semi-axes ahead along the nose and side across, the rear half behind along): the
observers' fourth value is the heading and the three reaches a uniform `egg` (`render/fog.py`,
`render/sight.frag.glsl`, `render/renderer.py`, `render/minimap.py`).

Commands (from the repository root, `PYTHONPATH=.`, `uv run --no-sync`):

    python -m lean.view.video --ships-per-team 4 --seeds 0 --out DIR [--no-fields]
        [--agent0 SPEC] [--agent1 SPEC] [--temperature0 T] [--temperature1 T]
        [--name STEM] [--threads 4]
        [--view spectator|0|1] [--tracking on|off] [--draw-vision] [--theme NAME]
        [--stills 0.25 0.5 1.0]
    python -m lean.view.live [--map NAME] [--ships-per-team 4 | --ships-per-team 2 3]
        [--seed 0] [--fields 0] [--agent0 SPEC] [--agent1 SPEC]
        [--temperature0 T] [--temperature1 T] [--no-tracking]
        [--draw-vision] [--view team0] [--theme NAME] [--threads 2] [--fly SHIP]
        [--offscreen DIR --frames N]
        [--replay FILE] [--replays DIR] [--record] [--runs DIR]
    python -m lean.view.video --replay FILE --out DIR [--name STEM] [the drawing flags]
    python -m pytest lean/view -q

`--map` is a map's name (`default`, the game's own, or a saved one); the other match flags go
over the map: `--ships-per-team` (one number for both teams, or two), `--fields N` (the map's
`field_count`; 0 plays without fields), `--no-tracking` (no tracking circle). `--fly SHIP`
starts the match with that ship flown (its index, team 0's ships first). `--replay FILE`
opens a saved match instead of starting one (also with `--offscreen`), `--replays DIR` is
where replays are kept (the user's data directory when not given) and `--record` saves every
live match there by itself (Replays, below). The video's `--replay FILE` draws a saved match
instead of simulating one. `--temperature0` / `--temperature1` are the temperatures the
teams' networks sample at and `--runs DIR` is where the agent controls list the local runs
from (Network sides, below).
`--overlays NAME ...` turns prediction overlays on at the start (the names of
`play.overlays.OVERLAYS`), `--overlay-side 0|1` picks whose arrays they draw and `--truth`
draws the truth beside them.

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
`nearest` applied, its bf16 setting) and stepped as the evaluation runner steps its seats, on
the team's `lean.game.observe` view, the recurrent carry starting at zero at the deal and
carried tick to tick, one position offset per game drawn for the network's `offset_span`, the
joint action sampled from the logits (the match's generator). The step is one full pass of
the policy (`predictions.full_step`: `Policy.sequence` over the one tick), which gives
`lean.model.agent.network_step`'s joint action, logits and carry bit for bit on the CPU and
the auxiliary heads with them (`tests/test_predictions.py` holds it for the default model and
seven variations, and that a match's frames are the acting step's).
On the CPU (bf16 only applies on a GPU, as in the runner), batch 1, `--threads` torch threads
(4 by default: at batch 1 more threads contend; 16 on the laptop was several times slower).
Check: B16CR35C's averaged weights against the scripted yardstick at 4v4, seed 0, won on both
sides (4:0 as team 0, 3:0 as team 1), as rated games say they should.

- **The sampling temperature** (`MatchSettings.temperatures`, one per team, 1 by default):
  a network side samples its joint action from its logits over the temperature
  (`predictions.sampled_joint`: the model's own `sample_joint` of `logits / T`). 1 is the
  policy's own distribution, and there the logits go to the model's sampler untouched, so
  the match is the one played before the temperature existed (checked against the commit
  before, 2026-12-21: 120 ticks of a scripted 4v4, a network on either side, on both, and
  without fog, every array of every frame equal; `tests/test_predictions.py` holds the step
  against `network_step`). 0 takes the most likely action; the range is 0 to 2, the old
  fleets card slider's, and the description refuses a value outside it. The generator gives
  the same draws at every temperature (at 0 they are made and not used). A scripted side
  has no temperature: the description holds 1 for it and no control shows. It goes where the
  description goes: `settings_to_json`, a replay's meta, the branch command, the command
  line (`--temperature0`, `--temperature1`). The slider is under the side's agent on the
  fleets card (let go, it plays from the tick on screen: `Session.set_temperature`, a
  branch like a side change, the side keeping its carry) and on the New match page. It
  writes two decimals and its value is rounded to them, so 1.00 is exactly 1.
  The frame's `Heads` and the selection card's Policy readout are the network's own
  distribution, before the temperature, at any temperature.
- **The local runs** (`runs.py`): beside a network's spec box the agent control has a
  dropdown of the runs in `data/runs` beside the checkout (`lean.tool.hf_backup.DATA`, the
  data directory the backup, the ratings and the saved designs use; `--runs DIR` for
  another), each run by its folder's name, the one whose checkpoint was written last first.
  A run gives the `net:` spec of its latest checkpoint as the trainer finds it for a resume
  (`lean.train.latest_checkpoint`: the newest of `checkpoints/`, RL after BC) with no
  weights kind named, so the averaged weights. On the fleets card choosing a run plays it
  from the tick on screen; on the New match page it fills the draft's spec. The typed spec
  stays for everything else. The listing reads directory names and one file time per run,
  opens no checkpoint, and is made again each time a dropdown opens; with no directory or
  no runs the dropdown says where it looked. Not listed: a run without a file in
  `checkpoints/` (one that kept only its stage's final `rl.pt` or `bc.pt`: type it), and
  the runs kept outside `data/runs` (`data/remote`).
- **A network trained on another game** (`trained.py`): a checkpoint from a run's
  `checkpoints/` holds the run's plan, with the game settings the run changed; the game it
  trained on is those over the trainer's game of this tree
  (`lean.runcodes.resolve.game_defaults`). When a side is seated (at the deal or by a side
  change) the game process compares that game with the match's (`Match.warnings`): every
  GameConfig field but the trainer's own spawn, the lineup among them, and whether the
  match tunes the ship card. A difference is a warning and never a refusal (flying a
  network on another map is done on purpose): a notice names the first, and a mark before
  the side's agent on the fleets card lists every one in its tooltip, the trained value
  then the match's. The mark follows the match: a live retune adds or drops the card's
  line. Recorded settings this tree's game no longer takes are one line saying so.
  Nothing is compared, and nothing said, where the checkpoint records nothing: a stage's
  final `rl.pt` or `bc.pt` and an averaged checkpoint hold no plan. No checkpoint records
  the ship card it trained with (training flies the game's own) nor a game version, and
  the team sizes a run was dealt are not compared with the match's fleets. A replay shows
  no mark: nothing loads a checkpoint for it.

The video prints a one-line summary per match (result and time, ships left, deaths by a ship
or by the boundary, collisions, shots).

## What works

The video: the sky, hatched boundary, fields (topographic fill, contours, band edges), the
distance contours (the theme's default), Komet silhouettes with shield and energy rings, trails
and wingtip vortices, tracers, fog per team (the sight egg), the minimap, the three themes;
sight eggs and tracking circles (`--draw-vision`), death and collision marks with the collision
damage.

The live window: views, theme switch and theme editor, true size, grid, contours, follow and
zoom, the fleets card (each team's agent in its heading, changed there during a match, with a
network's temperature slider and the mark of one trained on another game; teams of unequal
size), the selection card (with the stick and the power the ship chose, in the
game's level names), the kill feed, the minimap, pause, step, x1/4 to x8, the scrubber with
kill markers and seek, flying a ship (below), and the three screens on the one match description: the menu's New match
page (map, ships per team, field count, spawn rule, fog and tracking, lineup, seed, each
team's agent: scripted or a `net:` spec, typed or picked from the local runs, with its
sampling temperature), the menu's Maps page (every map setting;
Save, Rename, Delete, Play) and the Map / mode panel (New map, Restart match, Save map, every
map setting; a change plays from the next match). The Ships panel (F2, or the top bar's
Ships): the ships' design inputs, solved to a card that plays from the next match or live
(The ships' tuning, below). Network sides play in the live window as
in the video (`--agent0`, `--agent1`, or the New match page). The prediction overlays (the
top bar's Overlays button, or `--overlays`; their own section below).

Replays: a match saved from the menu or recorded by itself (`--record`), listed, opened and
deleted on the menu's Replays page, played back in the same window, and drawn as a video
(Replays, below).

## The ships' tuning (the Ships panel)

The description carries the tuning: `MatchSettings.card` is `{type name: {card field:
value}}`, only the fields that differ from the game's own row (the rule `game` follows), and
`MatchSettings.card_row(name)` is the row a type flies. `match.map_card` takes the types of
`card.TYPE_NAMES` and the fields of `card.CARD_FIELDS` but `bullet_life` (the game refuses
any other life than the ring's slot count: `core._per_type`), each a finite float. The card
goes where the description goes: `settings_to_json` (a replay's meta), a map's file (`card`
inline, only when tuned), the map form (carried; one line with Clear on the New match page,
the Maps page and the Map / mode panel).

- **At the deal.** The game's ship card is the process's (`lean.game.card.CARD`), read while
  a match plays (the snapshot's longest game reads it on every tick), so a tuned match holds
  it from its deal to `Match.close` (`match.place`: `lean.game.tuning.flying`, entered and
  left by hand). One tuned match at a time in a process, and no other match beside it: a
  second `Match` fails while a tuned one is open. `record` closes its match, so the videos
  and the tests leave the game's own card behind. `flying` holds one ship type: with more
  than one type in `card.TYPE_NAMES` a tuned card is refused with a message. A network's
  policy is built before the card goes in place, and under the game's own card when a side
  joins later (`Match.load` lifts the card for the load): a state critic's scales are read
  from the process's card when the first one is built and kept
  (`lean.model.state_critic.lineup_scales`). The generator's draws keep their order (the
  deal, then each network side's offset), so an untuned match plays the frames it played
  before the card existed (checked against the commit before, 2026-12-20: 120 ticks of
  scripted 4v4, a 2v3 map, a network on either side and on both, every array equal).
- **Live.** `MatchLoop.retune(card)` is a branch at the tick on screen whose description
  has another card. Between two ticks the game process puts the card in place and builds
  the state's ship constants again (`Match.retune`, as `lean.sandbox.world.World` swaps a
  ship type in flight): positions, speeds and stores are kept, and a store or a shield above
  its new maximum comes down to it. A moment remembers its description, so going back to a
  tick puts that tick's card in place: the ticks before a retune play again as they went.
  A card the game cannot build is refused and the match plays on as it was.
- **The solve** runs in a third process (`lean.tool.worker.serve`, started when the panel
  first opens): not the window (a solve takes seconds) and not the game process (measuring
  a design swaps the process's card while a match ticks). It answers with
  `lean.tool.design`'s own functions, the web tool's: the panel is a second front on the
  same solver, with the same inputs, profiles, units, warnings and failure messages.
- **The panel** (`play/ships_panel.py`). Its state is a design, as the web page's: a profile
  and a value per input. A change is solved to a row, the row's differences from the game's
  own become the session's card for the next match (Restart match plays it), and with Live
  on the match's from the tick on screen. While a slider is dragged a solve is asked at
  most every 0.2 s and the newest wins; the rows solved on the way are taken as they come.
  When the session's card changes elsewhere (a map with a card, a replay, Clear), the
  values are measured back from the card's row (`tuning.design_of`). With a network side
  and a tuned card the panel says that the network plays outside its training.
- **Saved designs** are the web tool's (`lean.tool.saved`: `data/tool-presets` beside the
  repository, the same documents, made and read by `design.saved_record` and
  `design.loaded_record` in the solver process), so a design saved in either opens in the
  other. One saved under a table that has changed since loads as its stored row, the values
  what the row measures.
- **Numbers** (the sandbox's 4 shared cores, 2026-12-20): the solver process is ready 17 s
  after the panel first opens (the references of both profiles, 13.5 s of it; the panel says
  "Starting the solver" meanwhile). A change under the card's own profile (airframe and
  engine: nothing is solved) answers in 0.8 to 1.0 s, which is measuring the row
  (`design.ship`: its performance, warnings and read-outs); under the documents profile a
  moved top speed or climb in 1.1 to 1.9 s (1 to 3 iterations). A live retune's branch,
  asked to answered, took 0.16 to 0.19 s at 2v2 and 4v4 (ten branches; 0.28 s once inside a
  drawing session). So a drag shows about a second behind the slider.
- **Not there.** The time factor (the old panel had one; `flying` takes it): it is more than
  one field, since it changes the rule constants the tick reads, the units every row shows
  and what a network was trained at, so the description has none. The hit model's live
  inputs (`core.HIT_MODEL`: the deflector, the nose cone) are a possible later group of
  rows; the old panel's Rules section has no table in this game. One ship type is edited
  (the game has one). A tuned card under a network side is said by the panel's note and,
  for a checkpoint that records its training game, by the fleets card's mark (Network
  sides, above); no checkpoint records the card it trained with.

## Flying a ship, and changing a side (branching)

These, a side's sampling temperature and a live retune of the ships (The ships' tuning,
below) go through one mechanism,
because the game runs ahead of the screen: the window asks the game process to go back to
the tick on screen and play on from there as a description (the match's own with other
agents or another ship card) with a pilot (`play/game_process.py` has the messages). The
process keeps a moment per tick (the game state, the generator's state, each network side's
carry and offset, the description as of the tick and the pilot), goes back to the tick's,
puts the new agents, the card or the pilot in place and plays on; the
window holds on the tick until the answer comes, then drops every frame after it. After a
seek back, a branch replaces everything played after the tick on screen: that is intended.
A branch that changes nothing plays the same frames again (the tests hold this, also with a
network side and with a thinned history).

- **Flying**: the selection card's Take control, the C key, or `--fly SHIP`. C or Release
  hands the ship back to its side's agent from the tick on screen. The camera follows the
  ship and zooms in to 3x the fitted view; the flying HUD shows its shield, its energy, the
  power and the stick the keys give. The view stays the one chosen (the fog does not switch
  to the pilot's team; the old shell did not either). While a ship is flown the game does not
  run ahead: one tick per input, sampled when the screen needs the next tick, so the screen
  holds on the last tick for the round trip. No prediction, no rollback. A dead ship is not
  taken, nor any ship at the match's last tick.
- **The keys** (`play/flight.py`, `interface/shortcuts.py`): W dive, S climb (neither or
  both: coast); A / D turn left / right at Max, with Shift at Snap, with Ctrl at Sustain (both:
  Snap; A and D together: straight); Space fires. These are the old shell's keys on the same
  action indices: its boost is power 1 (dive: speed from the store), its reverse power 2
  (climb: speed into the store), its lightest, middle and full turns the stick levels 1, 2
  and 3. There is no gamepad map: the old shell had none.
- **Sides**: the fleets card's heading has the New match page's agent control: scripted,
  or a `net:` spec typed and entered. The new agent plays from the tick on screen; a network
  that joins starts from a zero carry with a fresh position offset; the side that stays keeps
  its carry. The match's and the session's settings take the new agents, so Restart plays the
  agents on screen. A spec that does not load is a notice; the match and the settings stay,
  and the typed spec stays in the box. A run picked from the runs dropdown is entered the
  same way, and a network's temperature slider under its agent is a branch too: the side
  keeps its carry and samples at the new temperature from the tick on screen (Network
  sides, above).
- **The history's memory** (`game_process.HISTORY_BYTES`, 128 MiB of tensors): a moment at
  4v4 is 10.1 kB (4.7 kB of state, 5.1 kB the generator's state), about 15 kB resident with
  the objects around it; a 4v4 match of 1,557 ticks holds 16 MB, the longest possible game
  (3,934 ticks) 40 MB. A network side adds its carry (36.9 kB a tick at 4v4 for the default
  model, 528 kB at 64v64). While the history fits, every tick is kept and a branch is
  immediate; over the budget it keeps every 2nd, 4th, ... tick and a branch at a tick in
  between plays up to stride - 1 ticks again first (two default networks at 4v4: every 4th
  tick by the end of the longest game; at 64v64: every 64th, a few seconds of holding).
  Seeking is never limited: the window keeps every frame.
- **Tick time against the tick** (the sandbox's 4 shared cores, 2 threads, scripted 4v4,
  three runs of 600 ticks, 2026-12-20): one tick in the game process 25 to 29 ms mean, 43 to
  58 ms worst (the scripted decision 18 to 24 ms, the game 6 to 8 ms, the snapshot 1.3 to
  1.8 ms, keeping the moment 0.03 ms); the window's round trip, input sent to frame received,
  28 to 34 ms mean, 49 to 61 ms worst. A tick is 33.3 ms of display time at x1, so on that
  machine a flown game runs at about real time or a little under it, and the slow ticks hold
  the screen a frame or two. Not measured on the laptop, where a 4v4 match simulated in 4-5 s
  per 1,050 ticks (Numbers, below; about 5 ms a tick, before the game's current rules).

## Replays

A replay is the frames a match showed, saved (`replays.py`), not a way to simulate it again:
a re-simulation goes stale with every change to the game or a model and needs the
checkpoints, the frames need neither. The window already keeps every frame of a match, so
saving is writing them out.

- **The file**: one `NAME.npz` (`np.savez_compressed`, read without pickle; no class is
  pickled, so a file does not depend on a module's path). One array per value of a frame,
  keyed by its path in the frame's dataclasses (`ships.x` (T, N), `bullets.x` (T, N K),
  `tick` (T,)); the paths come from walking `dataclasses.fields`, so a field added to a frame
  is saved without a change to `replays.py`. A value equal on every frame is held once (the
  fields, a ship's team, the arena's radius); the collision arrays, whose length differs from
  tick to tick, are joined with an offsets array; a value that is None on some frames has a
  mask. One `meta` entry (JSON) has the format number (2 since the settings hold
  the match's ship card; a format 1 file reads and plays the game's own; 3 since they hold
  each team's sampling temperature; an older file holds the policies' own), the match's
  settings (`match.settings_to_json`), the tick count and length, the start (UTC), the
  game's and the inference's version numbers and source hashes, torch's version, and how
  each array is held.
  The fields' index grid (27 MB) is not saved: it is built again from the first frame's
  fields. Written as `NAME.npz.partial` and renamed when whole.
- **Reading**: a frame field the file lacks takes its dataclass default and one without a
  default is refused by name; an array no field takes is ignored; a newer format is refused.
  A replay whose settings the game no longer takes (a map setting renamed) is refused too,
  though its frames would still play: see Open.
- **Where**: `platformdirs.user_data_dir("boost-and-broadside")/replays`, or `--replays DIR`.
  A name is `<YYYYMMDD-HHMMSS>-<a>v<b>-<side0>-vs-<side1>-seed<k>` (the match's start in local
  time; `-2`, `-3` when the same match is saved again).
- **In the window**: the menu's **Save replay** writes every frame received so far (the game
  runs ahead of the screen, so it may hold more than was shown) and says where; the menu's
  **Replays** page lists the directory newest first with each replay's length and size, and
  opens one (Open, or a double click) or deletes it (after a popup asks). A replay plays in
  the same window on the same playback as a live match (`Session.show` puts either on
  screen): pause, step, speeds, scrubber, markers, views, selection. The top bar says REPLAY
  and has no New map or Restart; the menu's Restart reads "Play this match live". Restart,
  New map and New match leave the replay for a live match of the replay's settings.
- **Not in a replay**: taking control and changing a side. The old shell forked a live match
  from the replay's tick there; a replay here has no game state to play on from, so both say
  that a replay is only watched. Forking would mean saving the game's moments with the frames.
- **`--record`** (off by default) saves every live match by itself: when the screen reaches
  the match's end, and when the match is left (another match, a replay, quit) with what was
  received by then. A match of which no tick was shown is not saved, nor one whose frames are
  those of its last recording. Recordings are marked in their `meta` and pruned to the newest
  50 (`replays.KEEP`); a replay saved by hand is never pruned.
- **Numbers** (the sandbox, 2026-12-20): a whole scripted 4v4 match, 1,558 frames (52 s of
  play, 8.9 MB of arrays), is a 2.4 MB file, saved in 0.22 s and read in 0.05 s; opening it
  takes 0.3 to 0.5 s more for the index grid. The first 601 frames of a scripted 16v16:
  13.2 MB of arrays, a 3.5 MB file, saved in 0.26 s; the first 201 of a 64v64: 17.5 MB,
  4.6 MB, 0.34 s. At those rates a whole 64v64 match of 2,600 ticks would be about 230 MB of
  arrays, a 60 MB file and 4 to 5 s to save (not measured).

## Prediction overlays

What each side knows and predicts is computed in the game process on every tick, decoded
there to plain numbers and carried by the frame (`snapshot.Predictions`: a `Side` per team),
whether or not an overlay is on. So a toggle never changes the match, scrubbing shows the
predictions of any tick, and whatever saves the frames keeps them. An overlay is offered
when the frames on screen hold its arrays (`play.overlays.Reading.offered`).

Timing: a frame's `Heads` are the network's outputs on the tick that led to it (it read the
state of the frame before), as `Ships.action` is that tick's action. With tick p on screen
the ghosts and the state readouts read frame p + 1's heads, what the side predicts from the
state on screen (at the last frame received, and always while a ship is flown, frame p's,
one tick old); the two action readouts read frame p's own heads, the decision behind the
action the card shows. A team's memory is of the frame's own state.

| Overlay | Offered | What feeds it |
|---|---|---|
| True bullet paths | always | No game code: a bullet keeps its slot while it flies, so its path is its positions in the later frames the window holds; past the last frame, straight on from its velocity (approximate: a bullet slows about 3% a tick, so after 11 ticks the straight line is about 70 m too long, and it does not bend in a field). |
| Next-state ghosts | a network side | The `next_state` head at the network's longest horizon: each column's expectation and spread over the model's own bins (`Policy.next_state_centres`), turned back into a world pose by inverting the target (`predictions.next_state_pose`: dead reckoning plus the along and across columns in the ship's frame, constant turn plus the heading column), for the rows the head trains on (the side's living ships and the living enemies in its sight). The sigma circle is the root mean square of the along and across spreads. Truth: the frame at the ghost's tick. |
| Last seen | fog on, either kind of side | The game's own record (`core.enemy_view`: seen once, not seen dead, ticks since seen above 0), opacity by age (`FADE_SECONDS`). Replaces the old belief ghosts: there is no belief head. |
| Dead reckoning | fog on, a scripted side | The scripted agent's own call (`scripted.opponent.dead_reckon` of the enemy view by the time since seen), opacity by age, a line back to the last sighting. |
| Policy (card) | a network side | The marginals of its joint action distribution (stick, power, fire) for the selected ship of its own, the action taken outlined. The distribution is the network's own, before the side's sampling temperature: at another temperature than 1 the action was drawn from a sharper or flatter one. |
| Value (card) | a network side whose value decodes | `value_logits` decoded per level (`lean.model.value.decode_value`) in the critic's units. There is no win-probability head, so no outcome meters. |
| Shot outcome (card) | a network side | The `hit` head: P(enemy), P(team-mate) for the bullet of the tick. Replaces the old shot path's readout; there is no path head, so no path. |
| Incoming hit (card) | a network side | The `incoming` head's P(bullet), P(collision) and the `damage` head's expected damage of a hit. |
| Seen by the enemy (card) | a network side | The `seen` head for its own ships; with the truth, the frame's own sight test. |
| Enemy action (card) | a network with `enemy_action_head` | Its marginals for the selected enemy in sight, the action taken outlined. |

Dropped with their settings, for want of a head: the predicted shot path, the belief ghosts'
sigma circles, the density cells (and the triangle pass that only drew them), the four-way
outcome meters.

The critic's values need the checkpoint's value range, which `lean.eval.evaluator.load_policy`
does not return: `predictions.checkpoint_value_support` reads the checkpoint's `learn_config`
through `lean.train.checkpoint_learn_config` (the trainer's own reading of a saved learn
config) and builds `lean.learn.returns.value_support` on the model's bins. That loads the
checkpoint file a second time when a side is seated. When the learn config does not rebuild,
or its critic levels are not the model's, no value is carried and the Value overlay is not
offered for that side.

Critics that read more than the observation (`predictions.critic_inputs`): the privileged
critic and the state critic get their records from the true state by the model's own
functions (`privileged_record`, `state_critic_record`), and the policy logits and the carry
stay the acting step's (tested). A state critic sized for fewer ship slots or field slots than
the match has, and the opponent-win-rate critic (its input is the league's estimate, which a
match here does not have), step with `acting_only` and carry no value.

Cost at 4v4 (the sandbox's 4 shared cores, 2 threads, the default model, 2026-12-20, two
runs of 400 ticks, medians, the first with other jobs on the machine): the acting step 4.6 to
6.0 ms a network side a tick, the full pass 4.2 to 5.8 ms (never slower than the acting step
in a run), the full pass with its decode 4.8 to 6.9 ms, so 0.2 to 0.8 ms more than the
acting step; the two teams' memory 0.2 to 0.3 ms a tick, 0.65 to 1.1 ms when a scripted
side's dead reckoning is made too. A frame's arrays grow from 5,696 B to 7,764 B
(a network against the scripted agent: 1,796 B in 25 arrays for the network side, 272 B in 10
for the scripted one), 9,288 B (two networks) or 6,240 B (two scripted sides); pickled, as it
crosses to the window, from 8,068 B to 11,576 B, 13,683 B or 9,354 B. The arrays are per ship,
so the bytes grow with the ship count.

## Not ported yet

| Feature | Its reference in `play/` (unchanged, not imported by what runs) | What porting takes |
|---|---|---|
| The frame-time benchmark | `benchmark.py` | It drives the old session's options. |

Not ported, and with no reference file here any more (they need game code, not view code):

- **Team deathmatch and frontline modes, and fixed spawn layouts.** The old maps had them;
  this game has one mode (elimination under the shrinking boundary) and two spawn rules.
  They live in git history at d360a367, `src/bnb/play/maps.py`. `lean.view.maps` is the
  maps' port for what the game has.
- **The old sides' scripted agents and its CUDA graph.** The chaser, Imugi and its doctrines
  are the old game's agents (this game's scripted side is `lean.scripted`), and the graphed
  GPU step served the old model; a network here steps on the CPU. In git history at
  d360a367, `src/bnb/play/sides.py`. The rest of the old sides is ported: changing a side,
  the sampling temperature, the local runs' list and the warning for a network trained on
  another game (Network sides, above).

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
- Porting the benchmark, the last reference file (the old sides and the old maps are
  ported or noted above, and their files deleted).
- Network sides: the runs dropdown lists `data/runs` only and a run's latest file of
  `checkpoints/` (not a final `rl.pt`, not `data/remote`); the warning compares the game
  settings and the card, not the team sizes a run trained at; a replay keeps no warning.
- The ships' tuning: what its section lists under Not there.
- Flying: a gamepad map (none existed); whether the view should switch to the pilot's team.
- Replays: forking a live match from a replay's tick (above); reading a replay whose settings
  the game no longer takes (play its frames and say that Restart cannot); a save blocks the
  window while it writes and stacks every frame in memory first (Numbers, under Replays: a
  whole 64v64 match would hold the window for seconds).
- Prediction overlays: the bullet paths past the last frame ignore the bullet's slowing
  and the fields; the overlays draw in a team's fogged view too (the old shell's did); the
  optional horizon heads (fate, horizon incoming, damage and shield) have no readout.
- Starting a match blocks the window until the game process has dealt it (about 3 s on a
  laptop: the child's imports), as before.
