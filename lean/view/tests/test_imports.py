"""Nothing here imports the old game (the bnb package, deleted; in history at d360a367):
not the running view in a fresh interpreter, and no source file under lean or the toolbox."""

import json
import os
import pathlib
import re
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
SOURCES = ("lean", "toolbox")  # the folders whose Python files are checked for the import
IMPORTS_OLD_GAME = re.compile(rf"^\s*(from|import)\s+{OLD_GAME}\b", re.MULTILINE)
LOADED = """
import importlib, json, sys
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
print(json.dumps(sorted(sys.modules)))
"""


def test_the_running_view_imports_no_old_game():
    """In a fresh interpreter with only the repository's root on the path (not src), importing
    everything that runs loads no `bnb` module."""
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
    # The window does not load the solver (a solve belongs to the solver process) nor the
    # web tool's server.
    assert sorted(loaded & {"lean.tool.design", "lean.tool.app", "fastapi"}) == []


def test_no_source_file_imports_the_old_game():
    files = [path for folder in SOURCES for path in (REPOSITORY / folder).rglob("*.py")]
    assert files
    importing = [
        str(path.relative_to(REPOSITORY))
        for path in files
        if IMPORTS_OLD_GAME.search(path.read_text())
    ]
    assert importing == []
