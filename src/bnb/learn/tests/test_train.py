"""bnb.train end to end at smoke size: the BC stage hands its averaged weights to RL."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from bnb import model, train
from bnb.learn import load_checkpoint, policy_weights
from bnb.learn.pool import SnapshotSchedule
from bnb.learn.weights import write_checkpoint

# The smoke run's sizes, from bnb.train's own settings: 4 environments (bnb.train's --smoke)
# x its segments x its ticks an update, and RL runs of UPDATES updates below.
SMOKE = train.smoke_config()
PER_UPDATE = 4 * SMOKE.segments_per_update * SMOKE.segment_ticks
UPDATES = 4
UPDATE_STEPS = [PER_UPDATE * (index + 1) for index in range(UPDATES)]
CHECKPOINT_STEPS = [steps for steps in UPDATE_STEPS if steps % SMOKE.checkpoint_every == 0]
# A snapshot at the first update past each of the schedule's points.
SNAPSHOT_STEPS = sorted(
    {
        -(-point // PER_UPDATE) * PER_UPDATE
        for point in SnapshotSchedule(
            SMOKE.league_snapshot_steps, SMOKE.league_snapshot_period
        ).points(UPDATE_STEPS[-1])
    }
)


def checkpoint_name(steps: int) -> str:
    return f"rl_{steps:012d}.pt"


def run(monkeypatch, *arguments):
    monkeypatch.setattr(
        sys, "argv", ["bnb.train", "--smoke", "--device", "cpu", "--wandb", "off", *arguments]
    )
    train.main()


@pytest.mark.slow
def test_bc_then_rl_from_the_bc_checkpoint(monkeypatch, tmp_path, capsys):
    smoke = SMOKE
    run(monkeypatch, "--stage", "bc", "--out", str(tmp_path))
    bc = load_checkpoint(tmp_path / "bc.pt")
    assert bc["stage"] == "bc" and bc["updates"] == smoke.bc_updates
    assert bc["averages"]["count"] > 0
    run(monkeypatch, "--stage", "rl", "--start", str(tmp_path / "bc.pt"), "--out", str(tmp_path))
    rl = load_checkpoint(tmp_path / "rl.pt")
    assert rl["stage"] == "rl" and rl["teacher"] == {"updates": smoke.rl_updates, "off": False}
    # Every stage start records its machine in DIR/machine.json (bnb.learn.machine).
    starts = json.loads((tmp_path / "machine.json").read_text())["starts"]
    assert [(entry["stage"], entry["steps"]) for entry in starts] == [("bc", 0), ("rl", 0)]
    assert starts[1]["end_steps"] == rl["steps"] and starts[1]["gpu"] == "cpu"
    # A CPU run applies no speed profile and records none.
    assert all("speed" not in entry for entry in starts)
    lines = capsys.readouterr().out.splitlines()
    # The update lines print teacher_weight with :.4g (bnb.train): BC's is the BC coefficient,
    # RL's first the teacher term's starting weight.
    bc_weight = f"teacher_weight={smoke.bc_coefficient:.4g} "
    rl_weight = f"teacher_weight={smoke.teacher_coefficient:.4g} "
    assert sum(line.startswith("bc update") and bc_weight in line for line in lines) == (
        smoke.bc_updates
    )
    assert sum(line.startswith("rl update 0") and rl_weight in line for line in lines) == 1
    # RL started from the BC stage's EMA (the hand-off): its EMA began there.
    start = model.Policy(bc["model_config"])
    start.load_state_dict(policy_weights(bc, "ema"))
    name, parameter = next(iter(start.named_parameters()))
    live_rl = rl["live"][name]
    assert not torch.equal(live_rl, parameter)  # RL moved it
    assert torch.allclose(rl["averages"]["ema"][name], parameter, atol=0.1)


@pytest.mark.slow
def test_a_single_critic_run_trains_bc_and_rl_with_one_value_level(monkeypatch, tmp_path, capsys):
    """--settings {"learn": {"single_critic": true}}: BC, then RL from the BC checkpoint, with
    one value level ("total") in the policy, the loss terms and the critic's metrics; the
    checkpoints load into a Policy as the evaluator loads them."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"learn": {"single_critic": True}}))
    run(monkeypatch, "--stage", "bc", "--settings", str(settings), "--out", str(tmp_path))
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--settings",
        str(settings),
        "--start",
        str(tmp_path / "bc.pt"),
        "--out",
        str(tmp_path),
    )
    for name in ("bc.pt", "rl.pt"):
        checkpoint = load_checkpoint(tmp_path / name, "cpu")
        assert checkpoint["learn_config"]["single_critic"] is True
        assert checkpoint["model_config"].value_level_names == ("total",)
        policy = model.Policy(checkpoint["model_config"])
        policy.load_state_dict(policy_weights(checkpoint, "ema"))
        assert policy.config.value_levels == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("rl update") for line in lines)
    with pytest.raises(ValueError, match="single critic has 1"):
        run(
            monkeypatch,
            "--stage",
            "rl",
            "--start",
            str(tmp_path / "bc.pt"),
            "--out",
            str(tmp_path / "default"),
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "model_settings",
    [{"kind": "ffn", "width": 256, "blocks": 2}, {"kind": "simba", "width": 296, "blocks": 2}],
    ids=["ffn", "simba"],
)
def test_a_feedforward_baseline_trains_bc_and_rl(monkeypatch, tmp_path, capsys, model_settings):
    """--settings {"model": {"kind": ...}}: BC, then RL from the BC checkpoint (league,
    rollout and update with the feed-forward trunk); the checkpoints load into a Policy from
    their own model config, as the evaluator loads them."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"model": model_settings}))
    run(monkeypatch, "--stage", "bc", "--settings", str(settings), "--out", str(tmp_path))
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--settings",
        str(settings),
        "--start",
        str(tmp_path / "bc.pt"),
        "--out",
        str(tmp_path),
    )
    for name in ("bc.pt", "rl.pt"):
        checkpoint = load_checkpoint(tmp_path / name, "cpu")
        assert checkpoint["model_config"].kind == model_settings["kind"]
        policy = model.Policy(checkpoint["model_config"])
        policy.load_state_dict(policy_weights(checkpoint, "ema"))
        assert policy.config.carry_blocks == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("rl update") for line in lines)


def without_timing(lines: list[str], numbers) -> list[str]:
    """The update lines (and their detail lines) of RL updates `numbers`, without the
    wall-clock rate and times and the process's peak memory."""
    return [
        re.sub(
            r" perf/\S+=\S+",
            "",
            re.sub(r" (steps_per_second|agent_steps_per_second|peak_\w+_gib) \S+", "", line),
        )
        for line in lines
        if any(line.startswith(f"rl update {number} steps ") for number in numbers)
        or any(line.startswith(f"rl update {number} detail ") for number in numbers)
    ]


# The options off by default, all on.
OPTIONS = (
    "--optimiser",
    "schedule_free_adamw",
    "--learning-rate-decay",
    "cosine",
    "--attention-scales-with-keys",
    "--next-state-horizons",
    "1",
    "2",
    "4",
)


@pytest.mark.slow
@pytest.mark.parametrize("options", [(), OPTIONS], ids=["defaults", "options"])
def test_checkpoints_every_period_and_a_resume_gives_the_same_next_updates(
    monkeypatch, tmp_path, capsys, options
):
    """RL at smoke size (bnb.train.smoke_config: a checkpoint every checkpoint_every steps,
    none deleted): resuming from the first checkpoint gives the same later updates as the run
    that never stopped: the same metrics, live weights, averages, league tallies and games
    (eagerly on the CPU, to rounding); with the default settings and with OPTIONS."""
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    run(monkeypatch, "--stage", "rl", "--updates", str(UPDATES), "--out", str(straight), *options)
    first = capsys.readouterr().out.splitlines()
    names = sorted(path.name for path in (straight / "checkpoints").iterdir())
    assert names == [checkpoint_name(steps) for steps in CHECKPOINT_STEPS]
    assert len(names) >= 2  # a resume from the first, a comparison at the last
    middle = load_checkpoint(straight / "checkpoints" / names[0])
    resumed_at = CHECKPOINT_STEPS[0] // PER_UPDATE
    assert middle["updates"] == resumed_at and middle["steps"] == CHECKPOINT_STEPS[0]
    assert middle["adam_steps"] > 0 and middle["optimiser"]["state"]
    assert middle["league"]["taken"] == sum(
        steps <= CHECKPOINT_STEPS[0] for steps in SNAPSHOT_STEPS
    )
    assert {"generator", "torch"} <= set(middle["random"]) and middle["carry"] is not None
    assert middle["carry"].next_episodes is None  # redrawn at each segment's start

    (resumed / "checkpoints").mkdir(parents=True)
    write_checkpoint(resumed / "checkpoints" / names[0], middle)
    shutil.copytree(
        straight / "snapshots", resumed / "snapshots"
    )  # the checkpoint names its snapshots
    monkeypatch.setattr(
        sys, "argv", ["bnb.train", "--device", "cpu", "--wandb", "off", "--resume", str(resumed)]
    )
    train.main()
    second = capsys.readouterr().out.splitlines()

    after = tuple(range(resumed_at, UPDATES))
    assert len(without_timing(second, after)) == 2 * len(after) > 0
    assert without_timing(first, after) == without_timing(second, after)
    a, b = load_checkpoint(straight / "rl.pt"), load_checkpoint(resumed / "rl.pt")
    for name, value in a["live"].items():
        assert torch.allclose(value, b["live"][name], rtol=1e-5, atol=1e-6), name
    for which in ("ema", "uniform"):
        for name, value in a["averages"][which].items():
            assert torch.allclose(value, b["averages"][which][name], rtol=1e-5, atol=1e-6), name
    end_a = load_checkpoint(straight / "checkpoints" / names[1])
    end_b = load_checkpoint(resumed / "checkpoints" / names[1])
    assert torch.equal(end_a["carry"].member, end_b["carry"].member)
    assert torch.allclose(end_a["league"]["games"], end_b["league"]["games"])
    # The league resumes where it stopped: the same slots, routes and capacities.
    for name in ("slot_state", "slot_holder", "slot_source", "stored", "loads"):
        assert end_a["league"][name] == end_b["league"][name], name
    for name in ("member_slots", "member_capacity", "dealt"):
        assert torch.equal(end_a["league"][name], end_b["league"][name]), name
    assert torch.equal(end_a["carry"].slot, end_b["carry"].slot)
    assert torch.allclose(
        end_a["game_state"].ships, end_b["game_state"].ships, rtol=1e-5, atol=1e-4
    )


@pytest.mark.slow
def test_a_resume_writes_into_the_resumed_directory(monkeypatch, tmp_path):
    """A copy of a run directory resumes into the copy: its checkpoints, final checkpoint and
    snapshots land there, and the original directory is not written."""
    original, copy = tmp_path / "original", tmp_path / "copy"
    run(monkeypatch, "--stage", "rl", "--updates", str(UPDATES), "--out", str(original))
    shutil.copytree(original, copy)
    shutil.rmtree(original)
    (copy / "rl.pt").unlink()
    names = sorted((copy / "checkpoints").iterdir())
    for later in names[1:]:
        later.unlink()
    monkeypatch.setattr(
        sys, "argv", ["bnb.train", "--device", "cpu", "--wandb", "off", "--resume", str(copy)]
    )
    train.main()
    assert not original.exists()
    assert (copy / "rl.pt").exists()
    assert load_checkpoint(train.latest_checkpoint(copy), "cpu")["plan"]["out"] == str(copy)
    assert sorted(path.name for path in (copy / "checkpoints").iterdir()) == [
        checkpoint_name(steps) for steps in CHECKPOINT_STEPS
    ]


@pytest.mark.slow
def test_a_checkpoint_holds_no_snapshot_weights_and_resume_reads_them_from_the_snapshot_files(
    monkeypatch, tmp_path, capsys
):
    """Each snapshot is written once to DIR/snapshots/<steps>.pt; a checkpoint names the
    snapshots its league's pool holds and carries no weights for them, nor any slot's
    weights, and a resume gives the pool and the slots back from the files and the
    averages."""
    run(monkeypatch, "--stage", "rl", "--updates", str(UPDATES), "--out", str(tmp_path))
    files = sorted((tmp_path / "snapshots").iterdir())
    assert [file.name for file in files] == [f"{steps:012d}.pt" for steps in SNAPSHOT_STEPS]
    last = tmp_path / "checkpoints" / checkpoint_name(CHECKPOINT_STEPS[-1])
    checkpoint = load_checkpoint(last)
    league = checkpoint["league"]
    assert sorted(league["stored"]) == SNAPSHOT_STEPS
    assert all(weights is None for weights in league["stored"].values())
    assert "slot_weights" not in league
    size = last.stat().st_size
    # live weights, two averages (float32) and Adam's two moments: about five snapshots, not the
    # four snapshots and the slots again
    assert size < 5.5 * files[0].stat().st_size
    saved = torch.load(files[0], weights_only=True)
    assert all(
        tensor.dtype == checkpoint["live"][name.removeprefix("policy.")].dtype
        for name, tensor in saved.items()
        if name.removeprefix("policy.") in checkpoint["live"]
    )

    from bnb.learn import League, LearnConfig, WeightAverages

    config = LearnConfig(**checkpoint["learn_config"])
    policy = model.Policy(checkpoint["model_config"])
    policy.load_state_dict(checkpoint["live"])
    averages = WeightAverages(policy, config)
    averages.load(checkpoint["averages"])
    restored = League(config)
    restored.load(league, policy, averages, tmp_path / "snapshots")
    networks = 0
    for slot, source in enumerate(league["slot_source"]):
        if source is None or source[0] == "scripted":
            continue
        networks += 1
        if source[0] == "snapshot":
            for name, value in torch.load(
                tmp_path / "snapshots" / f"{source[1]:012d}.pt", weights_only=True
            ).items():
                assert torch.equal(restored.slot_weights[slot][name], value)
        else:
            for name, value in getattr(averages, source[0]).items():
                assert torch.equal(restored.slot_weights[slot][f"policy.{name}"], value)
    assert networks > 0


def test_a_checkpoint_write_that_fails_leaves_the_previous_file_whole(monkeypatch, tmp_path):
    """Review B4: a checkpoint is written to a temporary file and then replaces the old one
    (as snapshots are), so a write that dies part way (a full disk, a kill) never leaves a
    truncated checkpoint behind."""
    from bnb.learn import LearnConfig, WeightAverages, save_checkpoint

    policy = model.Policy(model.ModelConfig())
    config = LearnConfig()
    path = tmp_path / "rl.pt"
    save_checkpoint(path, policy, WeightAverages(policy, config), config, updates=1)
    save = torch.save

    def dies_part_way(_, file):
        with open(file, "wb") as handle:
            handle.write(b"partial")
        raise OSError("no space left on device")

    monkeypatch.setattr(torch, "save", dies_part_way)
    try:
        save_checkpoint(path, policy, WeightAverages(policy, config), config, updates=2)
    except OSError:
        pass
    monkeypatch.setattr(torch, "save", save)
    assert load_checkpoint(path)["updates"] == 1


def test_start_without_the_rl_stage_is_refused(monkeypatch, tmp_path):
    """Review B6: --start names the BC checkpoint RL starts from; with another stage it would
    be ignored silently, so it is refused."""
    with pytest.raises(SystemExit):
        run(monkeypatch, "--stage", "bc", "--start", str(tmp_path / "bc.pt"))
    with pytest.raises(SystemExit):
        run(monkeypatch, "--start", str(tmp_path / "bc.pt"))


@pytest.mark.slow
def test_start_accepts_model_settings_only_when_they_match_its_checkpoint(monkeypatch, tmp_path):
    """--start with model settings: the BC checkpoint's own model is accepted, another model is
    refused."""
    run(monkeypatch, "--stage", "bc", "--out", str(tmp_path / "bc"))
    start = tmp_path / "bc" / "bc.pt"
    width = load_checkpoint(start, "cpu")["model_config"].width
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"model": {"width": width * 2}}))
    with pytest.raises(SystemExit):
        run(monkeypatch, "--stage", "rl", "--start", str(start), "--settings", str(settings))
    settings.write_text(json.dumps({"model": {"width": width}}))
    out = tmp_path / "rl"
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--start",
        str(start),
        "--settings",
        str(settings),
        "--updates",
        "1",
        "--out",
        str(out),
    )
    assert load_checkpoint(out / "rl.pt", "cpu")["model_config"].width == width


ROOT = Path(__file__).resolve().parents[4]
STOP_UPDATES = 6


def train_process(*arguments) -> subprocess.Popen:
    """bnb.train at smoke size in its own process (eager, the CPU, 2 threads, no W&B)."""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    return subprocess.Popen(
        [sys.executable, "-m", "bnb.train", "--device", "cpu", "--threads", "2", *arguments],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def signalled(process: subprocess.Popen, signals: int) -> list[str]:
    """The process's lines; `signals` SIGTERMs sent, the first once update 0 is printed, the
    second once the first is acknowledged (two pending SIGTERMs merge into one)."""
    lines = []
    for line in process.stdout:
        lines.append(line.rstrip("\n"))
        if signals > 0 and line.startswith("rl update 0 steps"):
            process.send_signal(signal.SIGTERM)
        if signals > 1 and line.startswith("SIGTERM: stopping"):
            process.send_signal(signal.SIGTERM)
    process.wait(timeout=600)
    return lines


@pytest.mark.slow
def test_sigterm_finishes_the_update_writes_a_checkpoint_and_a_resume_continues_exactly(tmp_path):
    """The graceful stop (bnb.train's docstring): SIGTERM during an update, the run finishes
    it, writes a checkpoint, says so and exits 0; resuming from the directory gives the same
    later updates as a run that never stopped. A second signal ends the process at once."""
    smoke = ("--smoke", "--stage", "rl", "--updates", str(STOP_UPDATES), "--wandb", "off")
    straight = train_process(*smoke, "--out", str(tmp_path / "straight"))
    first = signalled(straight, 0)
    assert straight.returncode == 0, first

    stopped = train_process(*smoke, "--out", str(tmp_path / "stopped"))
    lines = signalled(stopped, 1)
    assert stopped.returncode == 0, lines
    assert any(line.startswith("SIGTERM: stopping after the update") for line in lines)
    (stop_line,) = [line for line in lines if line.startswith("rl: stopped after update ")]
    last = int(stop_line.split()[4])
    assert last < STOP_UPDATES - 1  # it stopped early
    path = tmp_path / "stopped" / "checkpoints" / checkpoint_name((last + 1) * PER_UPDATE)
    assert path.exists() and str(path) in stop_line
    assert not (tmp_path / "stopped" / "rl.pt").exists()  # the stage did not end
    assert not any(line.startswith(f"rl update {last + 1} ") for line in lines)
    checkpoint = load_checkpoint(path)
    assert checkpoint["updates"] == last + 1 and checkpoint["steps"] == (last + 1) * PER_UPDATE

    resumed = train_process("--resume", str(tmp_path / "stopped"), "--wandb", "off")
    second = signalled(resumed, 0)
    assert resumed.returncode == 0, second
    after = tuple(range(last + 1, STOP_UPDATES))
    assert len(without_timing(second, after)) == 2 * len(after)
    assert without_timing(first, after) == without_timing(second, after)
    a = load_checkpoint(tmp_path / "straight" / "rl.pt")
    b = load_checkpoint(tmp_path / "stopped" / "rl.pt")
    for name, value in a["live"].items():
        assert torch.allclose(value, b["live"][name], rtol=1e-5, atol=1e-6), name

    twice = train_process(*smoke, "--out", str(tmp_path / "twice"))
    lines = signalled(twice, 2)
    assert twice.returncode == -signal.SIGTERM, lines
    assert any(line.startswith("SIGTERM again: exiting now") for line in lines)
    assert not any(line.startswith("rl: stopped") for line in lines)


@pytest.mark.slow
def test_wandb_offline_keeps_one_run_id_that_a_resume_continues(monkeypatch, tmp_path):
    """W&B offline (bnb.wandb_log): the run is named for the directory and stage, its id kept
    in DIR/wandb.json, and a resume logs to the same id."""
    monkeypatch.setenv("WANDB_SILENT", "true")
    out = tmp_path / "logged" / "rl"
    arguments = ["--stage", "rl", "--updates", "2", "--out", str(out)]
    monkeypatch.setattr(
        sys, "argv", ["bnb.train", "--smoke", "--device", "cpu", "--wandb", "offline", *arguments]
    )
    train.main()
    ids = json.loads((out / "wandb.json").read_text())
    assert set(ids) == {"rl"}
    monkeypatch.setattr(
        sys,
        "argv",
        ["bnb.train", "--device", "cpu", "--wandb", "offline", "--resume", str(out)],
    )
    train.main()
    assert json.loads((out / "wandb.json").read_text()) == ids
    runs = sorted((out / "wandb").glob("offline-run-*"))
    assert len(runs) == 2 and all(run.name.endswith(ids["rl"]) for run in runs)
    from bnb import wandb_log

    assert wandb_log.run_name(out, "rl") == "logged-rl"
    assert wandb_log.run_name(tmp_path / "logged", "rl") == "logged-rl"


@pytest.mark.slow
def test_a_settings_file_changes_the_configs_and_the_plan_keeps_it(monkeypatch, tmp_path):
    """--settings: LearnConfig and GameConfig changes reach the run, its checkpoints and the
    plan a resume reads; an unknown field is refused."""
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "learn": {"entropy_coefficient": 0.01},
                "game": {"field_count": 4, "field_count_minimum": 4},
            }
        )
    )
    out = tmp_path / "run"
    run(monkeypatch, "--stage", "bc", "--settings", str(settings), "--out", str(out))
    final = load_checkpoint(out / "bc.pt", "cpu")
    assert final["learn_config"]["entropy_coefficient"] == 0.01
    checkpoint = load_checkpoint(train.latest_checkpoint(out), "cpu")
    assert checkpoint["plan"]["settings"]["game"] == {"field_count": 4, "field_count_minimum": 4}
    assert checkpoint["game_state"].fields.shape[2] == 4
    with pytest.raises(SystemExit):
        run(monkeypatch, "--resume", str(out), "--settings", str(settings))
    settings.write_text(json.dumps({"learn": {"no_such_setting": 1}}))
    with pytest.raises(ValueError, match="no_such_setting"):
        run(monkeypatch, "--stage", "bc", "--settings", str(settings))


@pytest.mark.slow
def test_an_extended_resume_keeps_the_decay_falling(monkeypatch, tmp_path, capsys):
    """A cosine decay planned over 2 RL updates, resumed with --updates 4: the checkpoint keeps
    the decay's plan, the learning rate never rises, and the extension runs at the floor."""
    out = tmp_path / "run"
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--updates",
        "2",
        "--out",
        str(out),
        "--learning-rate-decay",
        "cosine",
    )
    first = capsys.readouterr().out.splitlines()
    latest = max((out / "checkpoints").iterdir())
    assert load_checkpoint(latest)["decay_updates"] == 2
    monkeypatch.setattr(
        sys,
        "argv",
        ["bnb.train", "--device", "cpu", "--wandb", "off", "--resume", str(out), "--updates", "4"],
    )
    train.main()
    second = capsys.readouterr().out.splitlines()
    assert any(line.startswith("warning: rl extended to 4 updates") for line in second)
    rates = [
        float(re.search(r" learning_rate=(\S+)", line).group(1))
        for line in first + second
        if re.match(r"rl update \d+ steps ", line)
    ]
    resumed_at = load_checkpoint(latest)["updates"]
    assert len(rates) == 2 + 4 - resumed_at
    assert all(later <= earlier for earlier, later in zip(rates, rates[1:], strict=False))
    assert load_checkpoint(max((out / "checkpoints").iterdir()))["decay_updates"] == 2


@pytest.mark.slow
def test_a_fork_at_another_learning_rate_steps_at_it(monkeypatch, tmp_path, capsys):
    """A fork with --settings' learning_rate: every forked update's Adam steps use it (the
    optimiser's restored state held the source's), and the fork's checkpoint records it."""
    source, forked = tmp_path / "source", tmp_path / "forked"
    run(monkeypatch, "--stage", "rl", "--updates", "2", "--out", str(source))
    settings = tmp_path / "rate.json"
    rate = SMOKE.learning_rate / 3
    settings.write_text(json.dumps({"learn": {"learning_rate": rate}}))
    checkpoint = train.latest_checkpoint(source)
    assert load_checkpoint(checkpoint)["optimiser"]["param_groups"][0]["lr"] == pytest.approx(
        SMOKE.learning_rate
    )
    capsys.readouterr()
    run(
        monkeypatch,
        "--fork",
        str(checkpoint),
        "--out",
        str(forked),
        "--updates",
        "4",
        "--settings",
        str(settings),
    )
    rates = [
        float(re.search(r" learning_rate=(\S+)", line).group(1))
        for line in capsys.readouterr().out.splitlines()
        if re.match(r"rl update \d+ steps ", line)
    ]
    assert len(rates) == 4 - load_checkpoint(checkpoint)["updates"]
    assert rates == pytest.approx([rate] * len(rates))
    final = load_checkpoint(train.latest_checkpoint(forked), "cpu")
    assert final["learn_config"]["learning_rate"] == pytest.approx(rate)
    assert final["plan"]["settings"]["learn"]["learning_rate"] == pytest.approx(rate)
    assert final["optimiser"]["param_groups"][0]["lr"] == pytest.approx(rate)


def printed_rates(lines: list[str]) -> dict[int, float]:
    """The printed learning rate of each RL update line, by update index."""
    rates = {}
    for line in lines:
        found = re.match(r"rl update (\d+) steps .* learning_rate=(\S+)", line)
        if found:
            rates[int(found.group(1))] = float(found.group(2))
    return rates


@pytest.mark.slow
def test_a_fork_cools_the_learning_rate_down_to_its_end_and_a_resume_keeps_the_window(
    monkeypatch, tmp_path, capsys
):
    """A fork with a linear cool-down (floor 0.1) from RL update 2 to 6: every forked update's
    rate (its last Adam step's) follows the fall from the source's rate to the floor at the
    window's last step; the checkpoints keep the window and the settings, and a resume of the
    fork's middle checkpoint, extended to 8 updates, repeats updates 4 and 5 and runs the
    extension at the floor."""
    source, forked, resumed = tmp_path / "source", tmp_path / "forked", tmp_path / "resumed"
    run(monkeypatch, "--stage", "rl", "--updates", "2", "--out", str(source))
    checkpoint = train.latest_checkpoint(source)
    assert load_checkpoint(checkpoint)["updates"] == 2
    settings = tmp_path / "cooldown.json"
    settings.write_text(
        json.dumps(
            {"learn": {"learning_rate_cooldown": "linear", "learning_rate_cooldown_floor": 0.1}}
        )
    )
    capsys.readouterr()
    run(
        monkeypatch,
        "--fork",
        str(checkpoint),
        "--out",
        str(forked),
        "--updates",
        "6",
        "--settings",
        str(settings),
    )
    first = capsys.readouterr().out.splitlines()
    assert any("linear learning-rate cool-down over rl updates 2-6" in line for line in first)
    steps_per_update = SMOKE.epochs * SMOKE.minibatches
    begin, end = 2 * steps_per_update, 6 * steps_per_update
    peak = SMOKE.learning_rate

    def expected(update: int) -> float:
        last_step = (update + 1) * steps_per_update - 1
        progress = min(1.0, (last_step - begin) / (end - 1 - begin))
        return peak * (0.1 + 0.9 * (1.0 - progress))

    rates = printed_rates(first)
    assert sorted(rates) == [2, 3, 4, 5]
    for update, rate in rates.items():
        assert rate == pytest.approx(expected(update), rel=1e-3), update
    assert rates[5] == pytest.approx(0.1 * peak, rel=1e-3)
    final = load_checkpoint(train.latest_checkpoint(forked), "cpu")
    assert tuple(final["cooldown_updates"]) == (2, 6)
    assert final["learn_config"]["learning_rate_cooldown"] == "linear"
    assert final["plan"]["settings"]["learn"]["learning_rate_cooldown"] == "linear"

    middle = forked / "checkpoints" / f"rl_{4 * PER_UPDATE:012d}.pt"
    assert tuple(load_checkpoint(middle, "cpu")["cooldown_updates"]) == (2, 6)
    (resumed / "checkpoints").mkdir(parents=True)
    shutil.copy(middle, resumed / "checkpoints" / middle.name)
    shutil.copytree(forked / "snapshots", resumed / "snapshots")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bnb.train",
            "--device",
            "cpu",
            "--wandb",
            "off",
            "--resume",
            str(resumed),
            "--updates",
            "8",
        ],
    )
    train.main()
    second = capsys.readouterr().out.splitlines()
    assert any(
        line.startswith("warning: rl extended to 8 updates; the linear cool-down")
        for line in second
    )
    again = printed_rates(second)
    assert sorted(again) == [4, 5, 6, 7]
    assert without_timing(first, (4, 5)) == without_timing(second, (4, 5))
    assert again[6] == again[7] == pytest.approx(0.1 * peak, rel=1e-3)
    assert tuple(load_checkpoint(train.latest_checkpoint(resumed), "cpu")["cooldown_updates"]) == (
        2,
        6,
    )


@pytest.mark.slow
def test_a_fork_of_the_last_bc_checkpoint_repeats_the_runs_rl_stage(monkeypatch, tmp_path, capsys):
    """A stage-all run's last BC checkpoint forked without settings: the BC stage is done, its
    hand-off starts RL with the BC's generator states, so the RL updates are the straight
    run's (`--stage rl --start bc.pt` reseeds and deals other games)."""
    straight, forked = tmp_path / "straight", tmp_path / "forked"
    run(monkeypatch, "--out", str(straight))
    first = capsys.readouterr().out.splitlines()
    last_bc = straight / "checkpoints" / f"bc_{SMOKE.bc_updates * PER_UPDATE:012d}.pt"
    assert load_checkpoint(last_bc, "cpu")["updates"] == SMOKE.bc_updates
    run(monkeypatch, "--fork", str(last_bc), "--out", str(forked), "--updates", "2")
    second = capsys.readouterr().out.splitlines()
    after = (0, 1)
    assert len(without_timing(second, after)) == 4
    assert without_timing(first, after) == without_timing(second, after)


@pytest.mark.slow
def test_speed_only_settings_change_on_a_fork_and_on_a_resume_and_are_recorded(
    monkeypatch, tmp_path
):
    """A fork with --settings' micro_batch_views and a resume with the speed flags run on and
    record the new values in their checkpoints' LearnConfig and plan."""
    source, forked = tmp_path / "source", tmp_path / "forked"
    run(monkeypatch, "--stage", "rl", "--updates", "2", "--out", str(source))
    assert SMOKE.micro_batch_views != 1 or SMOKE.policy_step_chunks != 1
    settings = tmp_path / "speed.json"
    settings.write_text(json.dumps({"learn": {"micro_batch_views": 1}}))
    run(
        monkeypatch,
        "--fork",
        str(train.latest_checkpoint(source)),
        "--out",
        str(forked),
        "--updates",
        "4",
        "--settings",
        str(settings),
    )
    final = load_checkpoint(train.latest_checkpoint(forked), "cpu")
    assert final["updates"] == 4
    assert final["learn_config"]["micro_batch_views"] == 1
    assert final["plan"]["settings"]["learn"]["micro_batch_views"] == 1
    run(
        monkeypatch,
        "--resume",
        str(forked),
        "--updates",
        "6",
        "--micro-batch-views",
        "3",
        "--policy-step-chunks",
        "2",
        "--no-stream-rollout",
    )
    final = load_checkpoint(train.latest_checkpoint(forked), "cpu")
    assert final["updates"] == 6
    assert final["learn_config"]["micro_batch_views"] == 3
    assert final["learn_config"]["policy_step_chunks"] == 2
    assert final["learn_config"]["stream_rollout"] is False
    assert final["plan"]["settings"]["learn"]["policy_step_chunks"] == 2


def speed_start(monkeypatch, tmp_path, learn_settings: dict, enabled: bool = True):
    """applied_speed_profile on a (pretended) RTX 5080 whose profile chooses 16 / 1 / no
    streaming, for a run whose plan names `learn_settings`."""
    import argparse

    from bnb.game.core import GameConfig
    from bnb.learn import speed_profile

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setattr(train, "gpu_description", lambda device: ("NVIDIA GeForce RTX 5080", ""))
    game_config = GameConfig()
    model_config = model.ModelConfig.for_arena(game_config.arena_radius)
    config = train.with_settings(train.LearnConfig(), learn_settings)
    key = speed_profile.shape_key(config, model_config, game_config, 2048)
    path = speed_profile.profile_path("NVIDIA GeForce RTX 5080", key)
    chosen = dict(micro_batch_views=16, policy_step_chunks=1, stream_rollout=False)
    speed_profile.write_profile(path, {"chosen": chosen})
    plan = {"settings": {"learn": dict(learn_settings), "game": {}, "model": {}}}
    arguments = argparse.Namespace(speed_profile=enabled)
    applied, entry = train.applied_speed_profile(
        arguments, config, model_config, game_config, plan, 2048, torch.device("cuda")
    )
    return applied, entry, path


def test_a_speed_profile_sets_the_speed_settings_the_run_does_not_name(monkeypatch, tmp_path):
    applied, entry, path = speed_start(monkeypatch, tmp_path, {"micro_batch_views": 4})
    assert applied.micro_batch_views == 4  # named in the settings: explicit wins
    assert applied.policy_step_chunks == 1 and applied.stream_rollout is False
    assert entry["profile"] == str(path)
    assert entry["sources"]["micro_batch_views"] == "settings"
    assert entry["sources"]["policy_step_chunks"] == "profile"
    assert "profile" in train.speed_line(entry) and str(path) in train.speed_line(entry)


def test_no_speed_profile_keeps_the_config(monkeypatch, tmp_path):
    applied, entry, _ = speed_start(monkeypatch, tmp_path, {}, enabled=False)
    defaults = train.LearnConfig()
    assert (applied.micro_batch_views, applied.policy_step_chunks, applied.stream_rollout) == (
        defaults.micro_batch_views,
        defaults.policy_step_chunks,
        defaults.stream_rollout,
    )
    assert entry["profile"] is None and set(entry["sources"].values()) == {"config"}
    assert "--no-speed-profile" in train.speed_line(entry)


@pytest.mark.slow
def test_a_levels_run_starts_rl_from_a_dial_bc_checkpoint(monkeypatch, tmp_path):
    """--start from a dial run's BC checkpoint with {"aggression_mode": "levels"}: the dial's
    one-column encoder is dropped, the per-level one starts at zero, the rest loads; RL trains
    with (E, N, 5) weights and the checkpoints load as the evaluator loads them."""
    dial = tmp_path / "dial.json"
    dial.write_text(json.dumps({"learn": {"aggression_dial": True}}))
    levels = tmp_path / "levels.json"
    levels.write_text(json.dumps({"learn": {"aggression_dial": True, "aggression_mode": "levels"}}))
    run(monkeypatch, "--stage", "bc", "--settings", str(dial), "--out", str(tmp_path / "bc"))
    out = tmp_path / "rl"
    start = tmp_path / "bc" / "bc.pt"
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--settings",
        str(levels),
        "--start",
        str(start),
        "--out",
        str(out),
    )
    checkpoint = load_checkpoint(out / "rl.pt", "cpu")
    config = checkpoint["model_config"]
    assert not config.aggression_input and config.aggression_level_inputs == 5
    weights = policy_weights(checkpoint, "ema")
    assert "aggression_encoder.weight" not in weights
    assert weights["aggression_level_encoder.weight"].shape[1] == 5
    model.Policy(config).load_state_dict(weights)
    (resumable,) = sorted((out / "checkpoints").glob("rl_*.pt"))
    carry = load_checkpoint(resumable, "cpu")["carry"]
    assert carry.aggression.shape[-1] == 5


@pytest.mark.slow
@pytest.mark.parametrize(
    "learn_settings",
    [
        {"aggression_dial": True},
        {"aggression_dial": True, "aggression_sampling": "ship", "single_critic": True},
        {"aggression_dial": True, "aggression_scales_rewards": True, "aggression_in_bc": True},
    ],
)
def test_an_aggression_dial_run_trains_bc_and_rl(monkeypatch, tmp_path, capsys, learn_settings):
    """--settings {"learn": {"aggression_dial": true, ...}}: BC (every ship at 1, or drawn
    dials with aggression_in_bc, which then trains the dial's input), then RL from the BC
    checkpoint (drawn dials), the policy with the dial's input; the checkpoints load as the
    evaluator loads them."""
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"learn": learn_settings}))
    run(monkeypatch, "--stage", "bc", "--settings", str(settings), "--out", str(tmp_path))
    (bc_checkpoint,) = sorted((tmp_path / "checkpoints").glob("bc_*.pt"))
    bc_dials = load_checkpoint(bc_checkpoint, "cpu")["carry"].aggression
    bc_encoder = policy_weights(load_checkpoint(tmp_path / "bc.pt", "cpu"), "live")[
        "aggression_encoder.weight"
    ]
    in_bc = learn_settings.get("aggression_in_bc", False)
    assert (bc_dials != 1.0).any() == in_bc
    assert bool(bc_encoder.abs().sum() > 0) == in_bc
    run(
        monkeypatch,
        "--stage",
        "rl",
        "--settings",
        str(settings),
        "--start",
        str(tmp_path / "bc.pt"),
        "--out",
        str(tmp_path),
    )
    for name in ("bc.pt", "rl.pt"):
        checkpoint = load_checkpoint(tmp_path / name, "cpu")
        assert checkpoint["learn_config"]["aggression_dial"] is True
        assert checkpoint["model_config"].aggression_input
        policy = model.Policy(checkpoint["model_config"])
        policy.load_state_dict(policy_weights(checkpoint, "ema"))
    (resumable,) = sorted((tmp_path / "checkpoints").glob("rl_*.pt"))
    carry = load_checkpoint(resumable, "cpu")["carry"]
    assert carry.aggression is not None
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("rl update") for line in lines)
