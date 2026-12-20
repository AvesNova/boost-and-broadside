"""The play shell: a window that shows a match at the display rate, interpolating the 30 Hz
game, in the game's look: spectator and per-team views, themes, the menu (New match, Maps,
Settings) and the Map / mode panel; a ship can be flown with the keys and a team's agent
changed while the match plays. `python -m lean.view.live --help` lists the options.

The shell started as a copy of the old play shell (src/bnb/play). The running path (the
session, the loop, the renderer, the interface) imports nothing of the old game; the files
of features not ported yet are kept as they were, as the reference to port from, and are
not imported (lean/view/NOTES.md lists them)."""
