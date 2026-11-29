"""lean.wandb_views: the views build offline and every panel plots series a run logs."""

import re
import sys

import pytest

from lean import train, wandb_views
from lean.learn.diagnostics import GAME_WIDTH, game_metrics, head_error_names
from lean.model import ModelConfig

# Logged on a GPU only (lean.train: peak memory, nvidia-smi).
GPU_ONLY = ("peak_allocated_gib", "perf/peak_allocated_update_gib", "perf/gpu_")


class Recorder:
    """lean.wandb_log.WandbLog's stand-in: keeps every record's keys by stage."""

    keys: dict[str, set[str]] = {}

    def __init__(self, mode, directory, stage, config, *arguments, **options):
        self.stage = stage
        Recorder.keys.setdefault(stage, set())

    def log(self, record):
        Recorder.keys[self.stage] |= set(record)

    def finish(self):
        pass


@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    """The keys a smoke BC then RL run logs, with both diagnostics on every update."""
    out = tmp_path_factory.mktemp("views")
    patch = pytest.MonkeyPatch()
    patch.setattr(train.wandb_log, "WandbLog", Recorder)
    patch.setattr(
        sys,
        "argv",
        [
            "lean.train",
            "--smoke",
            "--device",
            "cpu",
            "--out",
            str(out),
            "--gradient-diagnostics-every",
            "1",
            "--diagnostics-every",
            "1",
        ],
    )
    try:
        train.main()
    finally:
        patch.undo()
    return Recorder.keys


@pytest.mark.parametrize("stage", wandb_views.STAGES)
def test_every_panel_plots_a_logged_series(logged, stage):
    """Catches a panel whose names drifted from the metrics (a typo, a renamed metric)."""
    # The game statistics that need an event (a hit, a death, damage, a game ending) are
    # absent from a smoke run's few ticks: their names from sums where every event happened.
    # The same for the league's dealt shares (a game dealt within the update).
    keys = logged[stage] | set(game_metrics([1.0] * GAME_WIDTH, 1.0 / 30.0))
<<<<<<< HEAD
    keys |= {"league/dealt_share/yardstick", "league/share_distance"}
=======
    keys |= {"league/dealt_share/yardstick"}
    # The heads' error splits that need rows of a kind (near pairs, the nose, a hit): every
    # name the diagnostics can report, after checking the smoke run reported no other.
    possible = head_error_names(ModelConfig())
    reported = {key for key in logged[stage] if key in possible or "/error/" in key}
    heads = ("heads/pair/", "heads/field/", "heads/edge/", "heads/damage/")
    assert {key for key in reported if key.startswith(heads)} <= possible
    keys |= possible
>>>>>>> origin/heads-25
    missing = []
    for section in wandb_views.sections_for(stage):
        for item in section.panels:
            for pattern in item.series:
                if pattern.startswith(GPU_ONLY):
                    continue
                expression = re.compile(wandb_views.regex((pattern,)))
                if not any(expression.match(key) for key in keys):
                    missing.append(f"{section.name} / {item.title}: {pattern}")
    assert not missing, missing


@pytest.mark.parametrize("stage", wandb_views.STAGES)
def test_the_views_build_offline(stage):
    view = wandb_views.workspace(stage, "offline")
    assert view.name == f"lean {stage}"
    assert len(view.sections) == len(wandb_views.sections_for(stage))
    assert "Throughput" in wandb_views.describe(stage)
