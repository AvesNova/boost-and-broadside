"""The running view imports on its own, and without the solver or the web tool's server."""

import json
import os
import pathlib
import subprocess
import sys

REPOSITORY = pathlib.Path(__file__).resolve().parents[4]
# What runs: the two entry points, the session, the window, its pages and its panels (the
# Ships panel with the solver process's module and the saved designs' store), the local runs'
# listing and the comparison of a network's training game with the match.
RUNNING = (
    "bnb.view.live",
    "bnb.view.video",
    "bnb.view.replays",
    "bnb.view.runs",
    "bnb.view.trained",
    "bnb.view.play.app",
    "bnb.view.play.loop",
    "bnb.view.play.game_process",
    "bnb.view.play.flight",
    "bnb.view.play.window",
    "bnb.view.play.map_panel",
    "bnb.view.play.ships_panel",
    "bnb.view.play.interface.sliders",
    "bnb.tool.worker",
    "bnb.tool.saved",
    "bnb.view.play.interface.interface",
    "bnb.view.play.interface.agents",
    "bnb.view.play.interface.fleets",
    "bnb.view.play.interface.flying",
    "bnb.view.play.interface.inspector",
    "bnb.view.predictions",
    "bnb.view.play.overlays",
    "bnb.view.play.render.predictions",
    "bnb.view.play.interface.overlays",
    "bnb.view.play.interface.menus",
    "bnb.view.play.interface.map_editor",
    "bnb.view.play.interface.map_form",
    "bnb.view.play.interface.replay_list",
)
LOADED = """
import importlib, json, sys
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
print(json.dumps(sorted(sys.modules)))
"""


def test_the_window_loads_neither_the_solver_nor_the_web_server():
    """In a fresh interpreter with only this checkout's src/ on the path, everything that runs
    imports, and loads neither the solver (a solve belongs to the solver process) nor the web
    tool's server."""
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY / "src")}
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
    assert sorted(loaded & {"bnb.tool.design", "bnb.tool.app", "fastapi"}) == []
