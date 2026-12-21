"""The running view imports nothing of the old game (src/bnb), nor the play shell file that
is kept only as the reference to port from (lean/view/NOTES.md)."""

import json
import os
import pathlib
import subprocess
import sys

REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
OLD_GAME = "bnb"
# What runs: the two entry points, the session, the window, its pages and its panels (the
# Ships panel with the solver process's module and the saved designs' store), the local runs'
# listing and the comparison of a network's training game with the match.
RUNNING = (
    "lean.view.live",
    "lean.view.video",
    "lean.view.replays",
    "lean.view.runs",
    "lean.view.trained",
    "lean.view.play.app",
    "lean.view.play.loop",
    "lean.view.play.game_process",
    "lean.view.play.flight",
    "lean.view.play.window",
    "lean.view.play.map_panel",
    "lean.view.play.ships_panel",
    "lean.view.play.interface.sliders",
    "lean.tool.worker",
    "lean.tool.saved",
    "lean.view.play.interface.interface",
    "lean.view.play.interface.agents",
    "lean.view.play.interface.fleets",
    "lean.view.play.interface.flying",
    "lean.view.play.interface.inspector",
    "lean.view.predictions",
    "lean.view.play.overlays",
    "lean.view.play.render.predictions",
    "lean.view.play.interface.overlays",
    "lean.view.play.interface.menus",
    "lean.view.play.interface.map_editor",
    "lean.view.play.interface.map_form",
    "lean.view.play.interface.replay_list",
)
# The play shell's file of the feature not ported yet, kept as the reference to port from.
REFERENCE = ("lean.view.play.benchmark",)
LOADED = """
import importlib, json, sys
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
print(json.dumps(sorted(sys.modules)))
"""


def test_the_running_view_imports_no_old_game_and_no_reference_file():
    """In a fresh interpreter with only the repository's root on the path (not src), importing
    everything that runs loads no `bnb` module and no reference file."""
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY)}
    result = subprocess.run(
        [sys.executable, "-c", LOADED, json.dumps(RUNNING)],
        env=environment,
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout))
    assert set(RUNNING) <= loaded
    old = sorted(name for name in loaded if name == OLD_GAME or name.startswith(OLD_GAME + "."))
    assert old == []
    assert sorted(loaded & set(REFERENCE)) == []
    # The window does not load the solver (a solve belongs to the solver process) nor the
    # web tool's server.
    assert sorted(loaded & {"lean.tool.design", "lean.tool.app", "fastapi"}) == []


def test_every_reference_file_is_still_there():
    """The list above names real files: a reference file renamed or ported leaves it."""
    for name in REFERENCE:
        assert (REPOSITORY / (name.replace(".", "/") + ".py")).is_file(), name
