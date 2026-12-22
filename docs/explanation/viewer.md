---
covers: [src/bnb/view/match.py, src/bnb/view/snapshot.py, src/bnb/view/predictions.py, src/bnb/view/play/game_process.py, src/bnb/view/play/loop.py, src/bnb/view/play/overlays.py, src/bnb/view/play/ships_panel.py, src/bnb/view/replays.py, src/bnb/view/maps.py, src/bnb/view/video.py]
reviewed: 2026-12-22 18:16
---

# The viewer

The viewer shows one match: in a live window where the match can be paused, rewound and
changed while it plays (`bnb.view.live`), or as a video rendered offscreen
(`bnb.view.video`). Both play the real game on the CPU at batch size one, and both draw
from the same frames. The code is `src/bnb/view/`; `src/bnb/view/match.py` is the match and
`src/bnb/view/play/` is the window.

## One match description

Every way of starting a match fills one description, `bnb.view.match.MatchSettings`:
ships per team, the seed, each team's agent, the map's game settings, the ships' tuning and
each team's sampling temperature. The command line, the window's menus and panels, a saved
map and a replay all read and write it.

A map is that description without the seed, the agents and their temperatures
(`bnb.view.maps.Map`). The game settings a map may set are the ones that describe a place
and its fleets. Flight, damage and the observation are the game's own and no match changes
them.

<!-- generated: map-settings -->

## The match

`bnb.view.match.Match` holds one game state and steps it tick by tick. Each team is a
side: the scripted opponent at its defaults, or a network given as an agent spec. A network
side is loaded by the evaluation's own loader and stepped as the evaluation runner steps
its seats, on the team's `bnb.game.observe` view, so the match is the one the runner
would play. The game half of the tick is `bnb.game.tick`.

## Frames

After every tick `bnb.view.snapshot.snapshot` copies what drawing needs out of the state
into numpy arrays: one frame. With the field texture's builder and the match, it is the
only place the viewer reads the game's state. A frame is a copy, so it never changes when
the game steps on, and the renderer, the playback and the replays need nothing but frames.

## The game runs ahead in its own process

In the live window the match runs in a child process
(`bnb.view.play.game_process.produce`). It sends the deal, then plays ahead of the screen
and sends the ticks in batches. A drawn frame therefore never waits on the game.

The window's side is `bnb.view.play.loop.Playback`. It keeps every frame it has received
and plays them back on the display's clock, interpolating between the two last shown
ticks. Because the frames are kept, pause, single steps, the speeds, the scrubber and
seeking all work on a match while it is still being played.

## Branching

The game is ahead of the screen, so a change made at the tick on screen has to go back in
time. One mechanism does this for every kind of change: flying a ship by hand, changing a
team's agent, changing a network's temperature, retuning the ships.

The game process keeps a `bnb.view.match.Moment` of the ticks it has played: the game
state, the generator's state, each network side's carry and position offset, the
description as of the tick and the flown ship. That is everything the match consumes, so
playing on from a moment repeats the match exactly. Keeping a moment is cheap: the state's
tensors are never changed in place, so only the generator's state is copied.

On a branch (`bnb.view.play.game_process.Game.branch`) the process goes back to the
tick's moment, puts the new agents, temperatures, card or pilot in place, drops everything
after the tick and plays on. The window holds on the tick until the answer comes, then
drops its own frames after it. A branch the process refuses, such as an agent that does
not load, leaves the match as it was.

The history is bounded in bytes (`bnb.view.play.game_process.HISTORY_BYTES`). Over the
budget the moments are thinned, the spacing between kept ticks doubling each time. A
branch at a tick without a moment starts from the last one before it and replays the ticks
between as they went.

While a ship is flown the game does not run ahead. The window sends the pilot's action when
the screen needs the next tick, and the process plays that one tick. There is no prediction
and no rollback: a slow game process shows as a slower game.

## Replays

A replay is the frames a match showed, saved (`bnb.view.replays`). It is not a recipe to
simulate the match again. A re-simulation would play whatever the game or a network has
become since and would need the checkpoints; the frames need neither.

The file is one compressed numpy archive, read without pickle. It holds one array per
value of a frame, keyed by the value's path in the frame's dataclasses, so a field added
to a frame is saved without a change to the replay code. A `meta`{.plain} entry holds the
match's settings and the game and inference versions as of the save
([Evaluation](evaluation.md#versions)).

A replay plays in the same window on the same playback as a live match
(`bnb.view.play.loop.ReplayLoop`). It has no game behind it, so it cannot be branched.

## Prediction overlays

What each side knows and predicts is computed where the game runs, on every tick, and
carried by the frame as plain numbers (`bnb.view.snapshot.Predictions`). The window draws
the overlays from frames alone, with no model on its side. So a toggle never changes the
match, scrubbing shows the predictions of any tick, and a saved match keeps them.

To have the predictions, a network side's tick is one full pass of its policy
(`Policy.sequence` over the one tick), which returns the auxiliary heads with the acting
step's outputs ([The model](model.md#heads)).

<!-- generated: play-overlays -->

An overlay is offered when the frames on screen hold its arrays
(`bnb.view.play.overlays.Reading`).

## Tuning the ships

A description may tune the ships: `MatchSettings.card` holds, by ship type, the card
fields that differ from the game's own. The ship card belongs to the process
([Flight, guns and sight](flight-guns-sight.md#the-ship-card)), so a tuned match puts its
card in place for as long as it plays, and one process holds one tuned match at a time.

The live window's Ships panel edits a design: a value per design input. Each change is
solved to a card row in a third process (`bnb.tool.worker.serve`), because a solve takes
seconds and swaps its own process's card. The panel's Hit test measures there too: synthetic
bullets through the game's own step (`bnb.tool.hit_model.measure`). Its live hit range has a
process of its own (`bnb.view.hit_range.run`), which holds the two ships where the window puts
them and plays a tick at a time, while the match waits unchanged. With the panel's Live
switch on, each solved row is a branch of the match at the tick on screen.

## The video

`bnb.view.video` simulates the same match on the CPU, or reads a replay, and draws each
tick offscreen as the live window does: the same session plays the frames back, with a
camera that keeps the living ships in view and an interface without controls. It encodes
one frame per tick with ffmpeg.
