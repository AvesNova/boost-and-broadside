"""The offload plan: what stays local (pool, named, resume, small, active) and what goes."""

import json
import os
import sqlite3
import time

import pytest

from lean.tool import hf_offload


def make(path, size=10, age=10_000.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


BIG = hf_offload.SMALL


def actions(entries):
    return {entry.remote: ("keep" if entry.keep else "offload") for entry in entries}


def test_resume_checkpoint_matches_lean_train(tmp_path):
    """The name resume_checkpoint picks from a checkpoints folder's names is the file
    lean.train.latest_checkpoint resumes a run with those files from (RL after BC, then by
    steps; only `.pt` files); neither finds one in a folder without any."""
    from lean import train

    cases = (
        (
            ["bc_000000000020.pt", "rl_000000000010.pt", "rl_000000000030.pt", "bc.pt"],
            "rl_000000000030.pt",
        ),
        (["bc_000000000010.pt", "bc_000000000020.pt", "run.log"], "bc_000000000020.pt"),
    )
    for index, (names, latest) in enumerate(cases):
        run = tmp_path / f"run{index}"
        for name in names:
            make(run / train.CHECKPOINTS / name)
        assert hf_offload.resume_checkpoint(names) == train.latest_checkpoint(run).name == latest
    empty = tmp_path / "empty"
    make(empty / train.CHECKPOINTS / "run.log")
    assert hf_offload.resume_checkpoint(["run.log"]) is None
    with pytest.raises(FileNotFoundError):
        train.latest_checkpoint(empty)


def test_plan_keeps_pool_named_latest_final_snapshots_and_small(tmp_path):
    data = tmp_path / "data"
    run = data / "runs" / "B1AR1A"
    for name in ("bc_000000000010", "bc_000000000020", "rl_000000000010", "rl_000000000020"):
        make(run / "checkpoints" / f"{name}.pt", BIG)
    make(run / "checkpoints" / "rl_000000000030.pt", BIG)
    make(run / "snapshots" / "000000000010.pt", BIG)
    make(run / "rl.pt", BIG)
    make(run / "run.log", 100)
    make(run / "events.jsonl", BIG)
    make(run / "wandb" / "run-1" / "run-1.wandb", BIG)
    old = data / "runs" / "old" / "rl"
    for step in ("000000000010", "000000000020"):
        make(old / f"rl_{step}.pt", BIG)
    active = data / "runs" / "B2AR2A" / "checkpoints"
    make(active / "rl_000000000010.pt", BIG)
    make(active / "rl_000000000020.pt", BIG, age=60.0)

    pool = {(run / "checkpoints" / "bc_000000000010.pt").resolve()}
    named = {(run / "checkpoints" / "rl_000000000010.pt").resolve()}
    areas = [hf_offload.Area(data / "runs", "runs", True)]
    entries = hf_offload.plan(areas, pool, named, set(), set(), time.time())
    assert actions(entries) == {
        "runs/B1AR1A/checkpoints/bc_000000000010.pt": "keep",  # rating pool
        "runs/B1AR1A/checkpoints/bc_000000000020.pt": "offload",
        "runs/B1AR1A/checkpoints/rl_000000000010.pt": "keep",  # named
        "runs/B1AR1A/checkpoints/rl_000000000020.pt": "offload",
        "runs/B1AR1A/checkpoints/rl_000000000030.pt": "keep",  # resume
        "runs/B1AR1A/snapshots/000000000010.pt": "keep",
        "runs/B1AR1A/rl.pt": "keep",
        "runs/B1AR1A/run.log": "keep",
        "runs/B1AR1A/events.jsonl": "keep",  # large, not a checkpoint
        "runs/old/rl/rl_000000000010.pt": "offload",
        "runs/old/rl/rl_000000000020.pt": "keep",
        "runs/B2AR2A/checkpoints/rl_000000000010.pt": "keep",  # active run
        "runs/B2AR2A/checkpoints/rl_000000000020.pt": "keep",
    }  # the W&B folder is the backup's to ignore: not in the plan


def test_v1_layout_keeps_ladder_and_latest_of_each_prefix(tmp_path):
    run = tmp_path / "checkpoints" / "good-leaf-719"
    for name in ("step_000010", "step_000020", "avg_step_000010", "avg_step_000020"):
        make(run / f"{name}.pt", BIG)
    make(run / "ladder_step_000005.pt", BIG)
    make(run / "best_training.pt", BIG)
    make(tmp_path / "wandb" / "offline-run-1" / "run-1.wandb", BIG)
    areas = [
        hf_offload.Area(tmp_path / "checkpoints", "v1/checkpoints", False),
        hf_offload.Area(tmp_path / "wandb", "v1/wandb", False),
    ]
    planned = actions(hf_offload.plan(areas, set(), set(), set(), set(), time.time()))
    prefix = "v1/checkpoints/good-leaf-719/"
    assert {name for name, action in planned.items() if action == "offload"} == {
        prefix + "step_000010.pt",
        prefix + "avg_step_000010.pt",
        "v1/wandb/offline-run-1/run-1.wandb",
    }


def test_references_from_stores_scripts_and_pending_jobs(tmp_path):
    data = tmp_path / "data"
    ratings = data / "ratings"
    ratings.mkdir(parents=True)
    store = sqlite3.connect(ratings / "store-4v4.sqlite")
    store.execute("create table agents (id integer, kind text, description text)")
    pooled = str(data / "runs" / "A" / "checkpoints" / "rl_000000000010.pt")
    store.execute(
        "insert into agents values (1, 'network', ?)", (json.dumps({"checkpoint": pooled}),)
    )
    store.execute("insert into agents values (2, 'scripted', '{}')")
    store.commit()
    store.close()
    rungs = f'RUNG={data}/runs/B/checkpoints\nRUNGS="net:$RUNG/rl_000000000020.pt"\n'
    (ratings / "rate.sh").write_text(rungs)
    jobs = data / "queue" / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "001-done.sh").write_text(f"X={data}/runs/C\n")
    (jobs / "001-done.sh.done").write_text("")
    (jobs / "002-pending.sh").write_text(
        f"R={data}/runs\nD=$R/D\nF=$D/checkpoints/rl_000000000030.pt\n"
    )
    tree = tmp_path / "repository"
    (tree / "docs").mkdir(parents=True)
    (tree / "docs" / "runs.md").write_text("| start data/runs/E/bc.pt |")

    pool, named = hf_offload.references(data, [tree])
    assert pool == {data / "runs" / "A" / "checkpoints" / "rl_000000000010.pt"}
    assert data / "runs" / "B" / "checkpoints" / "rl_000000000020.pt" in named
    assert data / "runs" / "D" / "checkpoints" / "rl_000000000030.pt" in named
    assert tmp_path / "data" / "runs" / "E" / "bc.pt" in named
    folders = hf_offload.pending_job_folders(data / "queue", data)
    assert data / "runs" / "D" in folders
    assert data / "runs" not in folders
