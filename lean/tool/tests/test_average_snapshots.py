"""LearnConfig.live_snapshots at smoke size and lean.tool.average_snapshots over its files."""

import json
import sys

import pytest
import torch

from lean import train
from lean.eval.evaluator import Evaluator
from lean.eval.rate import agents_of
from lean.eval.store import Store
from lean.game import GameConfig
from lean.learn import load_checkpoint
from lean.learn.weights import live_snapshot_path
from lean.tool import average_snapshots

SMOKE = train.smoke_config()
PER_UPDATE = 4 * SMOKE.segments_per_update * SMOKE.segment_ticks
UPDATES = 4
UPDATE_STEPS = [PER_UPDATE * (index + 1) for index in range(UPDATES)]


def run(monkeypatch, *arguments):
    monkeypatch.setattr(
        sys, "argv", ["lean.train", "--smoke", "--device", "cpu", "--wandb", "off", *arguments]
    )
    train.main()


@pytest.fixture(scope="module")
def snapshot_run(tmp_path_factory):
    """A smoke RL run of UPDATES updates with --live-snapshots."""
    directory = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as monkeypatch:
        run(
            monkeypatch,
            "--stage", "rl", "--updates", str(UPDATES), "--out", str(directory),
            "--live-snapshots",
        )  # fmt: skip
    return directory


def parameter_names(checkpoint: dict) -> list[str]:
    return list(checkpoint["averages"]["ema"])


@pytest.mark.slow
def test_the_option_writes_the_live_weights_after_every_update(snapshot_run):
    found = average_snapshots.live_snapshots(snapshot_run)
    assert [steps for steps, _ in found] == UPDATE_STEPS
    for index, (steps, path) in enumerate(found):
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        assert (snapshot["steps"], snapshot["update"]) == (steps, index)
    rl = load_checkpoint(snapshot_run / "rl.pt")
    assert rl["learn_config"]["live_snapshots"] is True
    last = torch.load(found[-1][1], map_location="cpu", weights_only=True)["live"]
    assert last.keys() == rl["live"].keys()
    assert all(torch.equal(last[name], rl["live"][name]) for name in last)


@pytest.mark.slow
def test_the_option_is_off_by_default_and_leaves_training_unchanged(snapshot_run, tmp_path):
    with pytest.MonkeyPatch.context() as monkeypatch:
        run(monkeypatch, "--stage", "rl", "--updates", str(UPDATES), "--out", str(tmp_path))
    assert not list((tmp_path / "snapshots").glob("live_*.pt"))
    plain, snapshotted = (
        load_checkpoint(tmp_path / "rl.pt"),
        load_checkpoint(snapshot_run / "rl.pt"),
    )
    assert plain["learn_config"]["live_snapshots"] is False
    for name, value in plain["live"].items():
        torch.testing.assert_close(snapshotted["live"][name], value)


@pytest.mark.slow
def test_the_rebuilt_averages_match_the_trainers(snapshot_run, tmp_path):
    """From the first snapshot (the smoke run's warm-up ends with its first update, where the
    trainer's averages start): EMA 0.95 and the uniform mean of all the updates equal the run's
    own; live.pt is the last live weights."""
    assert SMOKE.ema_decay == 0.95
    written = average_snapshots.build(snapshot_run, tmp_path, (0.8, 0.95), (2, UPDATES, 50))
    assert sorted(written) == ["ema0.80.pt", "ema0.95.pt", "live.pt", "uniform2.pt", "uniform4.pt"]
    assert json.loads((tmp_path / "averages.json").read_text()).keys() == written.keys()
    rl = load_checkpoint(snapshot_run / "rl.pt")
    names = parameter_names(rl)
    rebuilt = {name: load_checkpoint(tmp_path / name) for name in written}
    for name in names:
        torch.testing.assert_close(
            rebuilt["ema0.95.pt"]["averages"]["ema"][name], rl["averages"]["ema"][name]
        )
        torch.testing.assert_close(
            rebuilt[f"uniform{UPDATES}.pt"]["averages"]["ema"][name],
            rl["averages"]["uniform"][name],
        )
        assert torch.equal(rebuilt["live.pt"]["live"][name], rl["live"][name])
    assert not torch.equal(
        rebuilt["ema0.80.pt"]["live"][names[0]], rebuilt["ema0.95.pt"]["live"][names[0]]
    )


@pytest.mark.slow
def test_an_ema_seeded_from_a_checkpoint_continues_the_trainers(snapshot_run, tmp_path):
    """The snapshots after the first checkpoint, the EMA started at that checkpoint's EMA:
    the run's own EMA at its end."""
    checkpoint = sorted((snapshot_run / "checkpoints").glob("rl_*.pt"))[0]
    after = load_checkpoint(checkpoint)["steps"]
    assert after < UPDATE_STEPS[-1]
    written = average_snapshots.build(
        snapshot_run, tmp_path, (0.95,), (), start=f"{checkpoint}:ema", from_steps=after + 1
    )
    assert written["ema0.95.pt"]["first_steps"] == after + PER_UPDATE
    rl = load_checkpoint(snapshot_run / "rl.pt")
    seeded = load_checkpoint(tmp_path / "ema0.95.pt")
    for name in parameter_names(rl):
        torch.testing.assert_close(seeded["averages"]["ema"][name], rl["averages"]["ema"][name])


@pytest.mark.slow
def test_the_files_load_as_net_agents(snapshot_run, tmp_path):
    average_snapshots.main([str(snapshot_run), "--out", str(tmp_path), "--windows", "2"])
    evaluator = Evaluator(Store(tmp_path / "store.sqlite"), GameConfig(), device="cpu")
    for name in ("ema0.80.pt", "ema0.90.pt", "ema0.95.pt", "ema0.98.pt", "uniform2.pt", "live.pt"):
        [agent] = agents_of(f"net:{tmp_path / name}")
        policy, _ = evaluator.policy(agent)
        expected = load_checkpoint(tmp_path / name)["live"]
        for key, value in policy.state_dict().items():
            assert torch.equal(value, expected[key])


def steps_written(directory) -> list[int]:
    return [steps for steps, _ in average_snapshots.live_snapshots(directory)]


@pytest.mark.slow
def test_fork_and_resume_set_the_option(snapshot_run, tmp_path, monkeypatch):
    """A fork keeps its checkpoint's setting unless --live-snapshots / --no-live-snapshots or
    its --settings change it; a resume keeps it unless the flag changes it. Each writes the
    files of its own updates only."""
    first = sorted((snapshot_run / "checkpoints").glob("rl_*.pt"))[0]  # after update 1, on
    assert load_checkpoint(first)["steps"] == UPDATE_STEPS[1]
    inherited = tmp_path / "inherited"
    run(monkeypatch, "--fork", str(first), "--out", str(inherited), "--updates", "3")
    assert steps_written(inherited) == [UPDATE_STEPS[2]]
    off = tmp_path / "off"
    run(
        monkeypatch,
        "--fork",
        str(first),
        "--out",
        str(off),
        "--updates",
        "4",
        "--no-live-snapshots",
    )
    assert steps_written(off) == []
    assert load_checkpoint(off / "rl.pt")["learn_config"]["live_snapshots"] is False
    run(monkeypatch, "--resume", str(off), "--updates", "5", "--live-snapshots")
    assert steps_written(off) == [PER_UPDATE * 5]
    assert load_checkpoint(off / "rl.pt")["learn_config"]["live_snapshots"] is True
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"learn": {"live_snapshots": True}}))
    forked = tmp_path / "forked"
    source = off / "checkpoints" / f"rl_{UPDATE_STEPS[3]:012d}.pt"  # the option off
    run(
        monkeypatch,
        "--fork", str(source), "--out", str(forked), "--updates", "5", "--settings", str(settings),
    )  # fmt: skip
    assert steps_written(forked) == [PER_UPDATE * 5]
    assert live_snapshot_path(forked / "snapshots", PER_UPDATE * 5).exists()
