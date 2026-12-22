"""The play shell: a window that shows a match at the display rate, interpolating the 30 Hz
game, in the game's look: spectator and per-team views, themes, the menu (New match, Maps,
Settings), the Map / mode panel and the Ships panel; a ship can be flown with the keys, a
team's agent changed and the ships retuned while the match plays.
`python -m bnb.view.live --help` lists the options.

The shell started as a copy of the old play shell (d360a367:src/bnb/play). The running path (the
session, the loop, the renderer, the interface) imports nothing of the old game; the files
of features not ported yet are kept as they were, as the reference to port from, and are
not imported (src/bnb/view/NOTES.md lists them)."""
