"""lean.eval.arms_metrics: speed, machine, shared GPU time, health, FLOPs and standing of runs."""

import json
from datetime import datetime

import pytest

from lean.eval import arms_metrics
from lean.eval.arms_metrics import (
    FlopsCache,
    health_of,
    read_training_log,
    rl_updates,
    run_log_intervals,
    runner_intervals,
    shared_with,
    size_mixed,
    speed_of,
    standing_of,
    training_samples,
)

HEALTHY = "kl_first=8e-05 entropy=0.6"


def update(stage, index, steps, rate, extra="skipped_steps=0 entropy=0.6"):
    return (
        f"{stage} update {index} steps {steps} agent_steps {8 * steps} scripted_win_rate 0.5 "
        f"steps_per_second {rate} agent_steps_per_second {8 * rate} peak_allocated_gib 1.50 "
        f"loss=0.9 {extra}"
    )


def detail(stage, index, kl="8e-05", outcome="0.98"):
    return (
        f"{stage} update {index} detail critic/explained_variance/outcome={outcome} "
        f"policy/kl_first={kl}"
    )


def write_log(path, segments):
    path.write_text("\n".join(line for segment in segments for line in segment) + "\n")
    return path


def test_segments_machines_and_a_resume_keeps_the_last_lines(tmp_path):
    first = [
        "model: recurrence rg_lru",
        "/workspace/bnb/.venv/lib/python3.14/site-packages/triton/knobs.py:504: warning",
        update("rl", 0, 100, 1000),
        detail("rl", 0),
        update("rl", 1, 200, 15000),
        detail("rl", 1),
        update("rl", 2, 300, 15000),
        detail("rl", 2, kl="0.5"),  # a broken update, replayed by the resume below
    ]
    second = [
        "resume: /home/vizia/data/runs/X/checkpoints/rl_000000000200.pt (rl update 2)",
        "model: recurrence rg_lru",
        "/home/vizia/v2/.venv/lib/python3.14/site-packages/triton/knobs.py:504: warning",
        update("rl", 2, 300, 9000),
        detail("rl", 2),
        update("rl", 3, 400, 9000),
        detail("rl", 3),
    ]
    log = read_training_log(write_log(tmp_path / "train.log", [first, second]))
    assert log.segment_machines == ["box", "laptop"]
    updates = rl_updates(log, 300)
    assert [item.index for item in updates] == [0, 1, 2]
    assert updates[-1].segment == 1 and "kl_first=8e-05" in updates[-1].detail
    speed = speed_of(log, updates, [], None)
    # Two box updates (1,000 and 15,000) against one laptop update: the box is the main
    # machine, its median over its updates.
    assert speed.machine.key == "box" and speed.median == 8000
    assert speed.mixed == ["laptop (RTX 4070 Laptop GPU)"]
    assert speed.hours_per_100m == pytest.approx(1e8 / 8000 / 3600)
    assert speed.agent_median == 64000
    assert speed.hours_per_1b_agent_steps == pytest.approx(1e9 / 64000 / 3600)
    assert updates[-1].agent_steps == 8 * 300
    assert speed.power_profiles == ["unknown"] and speed.peak_gib == 1.5
    assert not health_of(updates).suspect


def test_machine_json_names_the_machine_and_power_profile(tmp_path):
    lines = ["model: x", update("rl", 0, 100, 5000), update("rl", 1, 200, 5000)]
    log = read_training_log(write_log(tmp_path / "train.log", [lines]))
    starts = [
        dict(stage="bc", steps=0, gpu="NVIDIA GeForce RTX 5090", hostname="h"),
        dict(stage="rl", steps=0, gpu="NVIDIA GeForce RTX 4070 Laptop GPU", hostname="laptop",
             power_profile="balanced"),
    ]  # fmt: skip
    speed = speed_of(log, rl_updates(log, 200), starts, None)
    assert speed.machine.label == "laptop (NVIDIA GeForce RTX 4070 Laptop GPU)"
    assert speed.power_profiles == ["balanced"]
    # A run under data/remote/server4 with no record: the 4-GPU server.
    speed = speed_of(log, rl_updates(log, 200), [], "server")
    assert speed.machine.key == "server"


@pytest.mark.parametrize(
    ("extra", "detail_options", "reason"),
    [
        ("skipped_steps=0 entropy=0.6 value=nan", {}, "nan/inf"),
        ("skipped_steps=12 entropy=0.6", {}, "12 skipped steps"),
        ("skipped_steps=0 entropy=0.6", {"kl": "0.3"}, "kl_first 0.3"),
        ("skipped_steps=0 entropy=0.6", {"outcome": "0.2"}, "outcome EV 0.20"),
        ("skipped_steps=0 entropy=0.002", {}, "entropy 0.002"),
        ("skipped_steps=0 entropy=3.5", {}, "entropy 3.5"),
    ],
)
def test_health_marks_suspect_runs(tmp_path, extra, detail_options, reason):
    lines = ["model: x", update("rl", 0, 100, 5000, extra), detail("rl", 0, **detail_options)]
    log = read_training_log(write_log(tmp_path / "train.log", [lines]))
    health = health_of(rl_updates(log, 100))
    assert health.suspect and health.reasons == [reason]
    assert health_of([]) is None


def test_a_gradient_line_with_nan_is_not_a_health_failure(tmp_path):
    lines = [
        "model: x",
        update("rl", 0, 100, 5000),
        detail("rl", 0),
        "rl update 0 gradients [trunk share] surrogate=[0 0 nan nan]",
    ]
    log = read_training_log(write_log(tmp_path / "train.log", [lines]))
    assert not health_of(rl_updates(log, 100)).suspect


def test_shared_gpu_time_from_run_logs_and_the_runner(tmp_path):
    now = datetime(2026, 12, 10, 12, 0, 0)
    one, two, three = (tmp_path / name for name in ("one", "two", "three"))
    for directory in (one, two, three):
        directory.mkdir()
    (one / "run.log").write_text(
        "2026-12-08 10:00:00 start core@1\n2026-12-08 12:00:00 end exit 0\n"
        "2026-12-08 12:00:05 rating start\n2026-12-08 12:00:09 rated\n"
    )
    # On the box, GPU 1 then GPU 0: only the same GPU counts.
    (two / "run.log").write_text(
        "2026-12-08 11:00:00 start on box gpu 1 at core@2\n2026-12-08 13:00:00 end exit 0\n"
    )
    (three / "run.log").write_text(
        "2026-12-08 11:30:00 start on box gpu 0 at core@3\n2026-12-08 12:30:00 end exit 0\n"
    )
    runner = tmp_path / "runner.log"
    runner.write_text(
        "2026-12-08 09:59:59 runner: start\n"
        "2026-12-08 09:59:59 010-ONE-train.sh: start\n"
        "2026-12-08 12:00:00 010-ONE-train.sh: done\n"
        "2026-12-08 11:00:00 filler: started (pid 1)\n"
        "2026-12-08 11:30:00 filler: stopping (pid 1)\n"
        "2026-12-08 13:00:00 020-TWO-rate.sh: start\n"
    )
    intervals = runner_intervals(runner, now)
    assert {item.name for item in intervals} == {"010-ONE-train.sh", "filler", "020-TWO-rate.sh"}
    intervals += run_log_intervals(one, "ONE", now)
    intervals += run_log_intervals(two, "TWO", now)
    intervals += run_log_intervals(three, "THREE", now)
    own = [item for item in intervals if item.name == "ONE"]
    assert len(own) == 1  # the rating lines are not training time
    assert shared_with(own, intervals, "ONE") == ["filler"]
    assert shared_with([item for item in intervals if item.name == "TWO"], intervals, "TWO") == []
    assert shared_with([], intervals, "FOUR") is None


class Fit:
    def __init__(self, ratings):
        self.ratings = ratings
        self.members = tuple(ratings)

    def rated(self, member):
        return member in self.ratings

    def rating(self, member):
        return self.ratings[member], 10.0


def test_standing_ranks_and_scripted_win_rate():
    fits = {4: Fit({"a": 1500.0, "b": 1700.0, "yard": 1000.0}), 1: Fit({"yard": 1000.0})}
    ranked = arms_metrics.ranked_ratings(fits)
    # Pairings are canonical (first, second, sizes): (first wins, second wins, draws).
    counts = {("a", "yard", 4, 4): (6, 2, 2), ("b", "yard", 4, 4): (1, 0, 0),
              ("a", "yard", 4, 8): (9, 0, 0)}  # fmt: skip
    standing = standing_of("a", fits, ranked, counts, "yard")
    assert standing[4]["rank"] == 2 and standing[4]["members"] == 3
    assert standing[4]["scripted_win_rate"] == pytest.approx(0.7)
    assert standing[4]["scripted_games"] == 10
    assert 1 not in standing
    counts = {("yard", "z", 4, 4): (3, 1, 0)}
    assert standing_of("z", fits, ranked, counts, "yard")[4]["scripted_win_rate"] == 0.25


def test_training_samples_and_size_mix():
    config = dict(
        run=dict(bc_updates=96, environments=2048),
        learn=dict(environments=2048, segments_per_update=1, segment_ticks=512, epochs=4,
                   self_play_share=0.5, team_size_minimum=4, team_size_maximum=4),
    )  # fmt: skip
    per_update = 2048 * 512
    assert training_samples(config, 96 * per_update) == pytest.approx(192 * per_update * 1.5 * 4)
    assert not size_mixed(config["learn"])
    assert size_mixed({**config["learn"], "size_mix": [[1, 1]]})
    assert size_mixed({**config["learn"], "team_size_minimum": 1})


def test_flops_are_measured_once_per_configuration(tmp_path):
    from lean.model import ModelConfig

    measured = arms_metrics.measure_flops(ModelConfig())
    assert measured["parameters"] > 1_000_000
    # A forward and backward pass costs more than the forward of the 4 ships' view.
    assert (
        measured["training_flops_per_sample_tick"]
        > 2 * 4 * (measured["inference_flops_per_agent_step"])
    )
    cache = FlopsCache(tmp_path / "flops.json")
    calls = []

    def measure():
        calls.append(1)
        return measured

    assert cache.get("key", measure) == measured
    cache.save()
    again = FlopsCache(tmp_path / "flops.json")
    assert again.get("key", measure) == json.loads(json.dumps(measured))
    assert len(calls) == 1


def test_a_log_without_agent_fields_has_environment_speed_only(tmp_path):
    line = "rl update 0 steps 100 steps_per_second 5000 peak_allocated_gib 1.0"
    log = read_training_log(write_log(tmp_path / "train.log", [["model: x", line]]))
    speed = speed_of(log, rl_updates(log, 100), [], None)
    assert speed.median == 5000 and speed.agent_median is None
    assert speed.hours_per_1b_agent_steps is None
    assert rl_updates(log, 100)[-1].agent_steps is None
