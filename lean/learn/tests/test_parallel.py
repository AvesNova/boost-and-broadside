"""Data-parallel training on the CPU: torchrun with 2 processes (gloo), each with 1 thread.
The learner's checks are lean.learn.tests.parallel_check; lean.train's smoke run under
torchrun checkpoints, and a resume from its first checkpoint gives the same later updates."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lean.learn import League, load_checkpoint, parallel
from lean.learn.config import LearnConfig
from lean.learn.tests.setting import SMALL

ROOT = Path(__file__).resolve().parents[3]
PROCESSES = 2
UPDATES = 4


def torchrun(*arguments) -> subprocess.CompletedProcess:
    """`torchrun --standalone --nproc_per_node 2 -m <arguments>` on the CPU, 1 thread each."""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(PROCESSES),
            "-m",
            *arguments,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )


def test_the_process_group_waits_the_collective_timeout(monkeypatch):
    """start gives the process group COLLECTIVE_TIMEOUT."""
    calls = []
    monkeypatch.setattr(
        parallel.distributed,
        "init_process_group",
        lambda *arguments, **keywords: calls.append((arguments, keywords)),
    )
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    group, device = parallel.start("cpu")
    assert (group.rank, group.processes, device.type) == (1, 2, "cpu")
    assert calls == [(("gloo",), {"timeout": parallel.COLLECTIVE_TIMEOUT})]


@pytest.mark.slow
def test_summed_gradients_whole_batch_and_same_weights():
    result = torchrun("lean.learn.tests.parallel_check")
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("summed gradients", "whole batch", "same weights"):
        assert f"parallel_check {name}: ok" in result.stdout, result.stdout


def update_lines(text: str, numbers) -> list[str]:
    """The RL update lines of `numbers` without the machine's numbers (wall clock, memory)."""
    machine = r" (steps_per_second|agent_steps_per_second|peak_\w+_gib) \S+"
    return [
        re.sub(r" perf/\S+=\S+", "", re.sub(machine, "", line))
        for line in text.splitlines()
        if any(line.startswith(f"rl update {number} steps ") for number in numbers)
        or any(line.startswith(f"rl update {number} detail ") for number in numbers)
    ]


@pytest.mark.slow
def test_smoke_run_checkpoints_per_rank_and_resumes_exactly(tmp_path):
    train = ("lean.train", "--smoke", "--device", "cpu", "--wandb", "off")
    straight = torchrun(
        *train, "--stage", "rl", "--updates", str(UPDATES), "--out", str(tmp_path / "straight")
    )
    assert straight.returncode == 0, straight.stdout + straight.stderr
    # Only rank 0 prints the updates.
    assert len(update_lines(straight.stdout, (0,))) == 2
    checkpoints = sorted((tmp_path / "straight" / "checkpoints").glob("*.pt"))
    assert len(checkpoints) >= 2
    first = load_checkpoint(checkpoints[0])
    assert first["plan"]["processes"] == PROCESSES
    share = load_checkpoint(checkpoints[0].parent / "rank1" / checkpoints[0].name)
    assert set(share) == {"league", "game_state", "carry", "random"}
    # The pool and its tallies are the same on both ranks; the games are each rank's own.
    for name in League.TALLIES:
        assert torch.equal(first["league"][name], share["league"][name]), name
    assert first["league"]["snapshot_step"] == share["league"]["snapshot_step"]
    assert not torch.equal(first["random"]["generator"], share["random"]["generator"])
    assert first["game_state"].exists.shape[0] == 4 // PROCESSES

    resumed = tmp_path / "resumed"
    shutil.copytree(tmp_path / "straight" / "snapshots", resumed / "snapshots")
    for path in (checkpoints[0], checkpoints[0].parent / "rank1" / checkpoints[0].name):
        target = resumed / path.relative_to(tmp_path / "straight")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    second = torchrun("lean.train", "--device", "cpu", "--wandb", "off", "--resume", str(resumed))
    assert second.returncode == 0, second.stdout + second.stderr
    after = tuple(range(first["updates"], UPDATES))
    assert len(update_lines(second.stdout, after)) == 2 * len(after) > 0
    assert update_lines(straight.stdout, after) == update_lines(second.stdout, after)
    a = load_checkpoint(tmp_path / "straight" / "rl.pt")
    b = load_checkpoint(resumed / "rl.pt")
    for name, value in a["live"].items():
        assert torch.allclose(value, b["live"][name], rtol=1e-5, atol=1e-6), name


def test_merged_tallies_of_one_process_are_its_own():
    """One process's merge leaves its tallies as they are (the sum over one process)."""
    config = LearnConfig(**{**SMALL})
    league = League(config)
    previous = league.tallies()
    member = torch.tensor([0, 0, 0])
    league.record(
        member,
        torch.tensor([True, True, False]),
        torch.tensor([True, False, False]),
        torch.zeros(3, dtype=torch.bool),
    )
    expected = league.tallies()
    league.merge(previous, lambda tensors: tensors)
    for name in League.TALLIES:
        assert torch.allclose(getattr(league, name), expected[name]), name


def merge_all(leagues: list, previous: list) -> None:
    """League.merge on every one of `leagues` as processes would: each one's tensors summed
    over all of them (gathered first from copies)."""
    sent = []
    for league, before in zip(leagues, previous, strict=True):
        copy = copy_league(league)
        copy.merge(before, lambda tensors: sent.append(tensors) or tensors)
    totals = [sum(parts) for parts in zip(*sent, strict=True)]
    for league, before in zip(leagues, previous, strict=True):
        league.merge(before, lambda tensors: totals)


def copy_league(league):
    copy = League.__new__(League)
    copy.__dict__.update(league.__dict__)
    for name in League.TALLIES:
        setattr(copy, name, getattr(league, name).clone())
    return copy


def test_two_processes_merged_tallies_match_one_process_holding_both_games():
    """Two processes each ending one game against the yardstick (one won, one drawn): the
    merged tallies equal one process's that ended both on one tick, to the decay's order
    (each process decays by league_decay squared per game), the win rate exactly."""
    config = LearnConfig(**SMALL)
    one = League(config)
    member, finished = torch.tensor([0, 0]), torch.tensor([True, True])
    one.record(member, finished, torch.tensor([True, False]), torch.tensor([False, True]))
    halves = [League(config, processes=2) for _ in range(2)]
    previous = [league.tallies() for league in halves]
    halves[0].record(member[:1], finished[:1], torch.tensor([True]), torch.tensor([False]))
    halves[1].record(member[:1], finished[:1], torch.tensor([False]), torch.tensor([True]))
    merge_all(halves, previous)
    for league in halves:
        assert torch.equal(league.ended, one.ended)
        assert torch.equal(league.decided, one.decided)
        assert torch.allclose(league.games, one.games, rtol=1 - config.league_decay)
        assert torch.allclose(league.win_rates(), one.win_rates())
    for name in League.TALLIES:
        assert torch.equal(getattr(halves[0], name), getattr(halves[1], name)), name
