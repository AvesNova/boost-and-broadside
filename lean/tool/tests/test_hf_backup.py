"""The backup's plan: ignored files, settling, loose sources and consistent store snapshots."""

import os
import sqlite3
import time

from lean.tool import hf_backup


def make(path, size=10, age=1000.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def test_plan_skips_ignored_and_unsettled_files(tmp_path):
    run = tmp_path / "runs" / "B1AR1A"
    make(run / "checkpoints" / "rl_1.pt", 7)
    make(run / "train.log", 3)
    make(run / "wandb" / "run-1" / "files" / "output.log")
    make(run / "run.pid")
    make(run / "fresh.pt", age=5.0)
    planned = dict(hf_backup.plan(hf_backup.Source(run, "runs/B1AR1A"), time.time()))
    assert planned == {"checkpoints/rl_1.pt": 7, "train.log": 3}


def test_ratings_upload_store_snapshots_not_live_files(tmp_path):
    ratings = tmp_path / "ratings"
    (tmp_path / "runs").mkdir()
    ratings.mkdir()
    store = sqlite3.connect(ratings / "store-sd-elo.sqlite")
    store.execute("pragma journal_mode=wal")
    store.execute("create table games (id integer)")
    store.executemany("insert into games values (?)", [(i,) for i in range(50)])
    store.commit()  # rows still in the WAL file, not the main file
    make(ratings / "rate.sh", age=1000.0)
    make(ratings / "sd-elo" / "collection.jsonl", age=1000.0)
    sources = {source.prefix: source for source in hf_backup.sources(tmp_path)}
    assert set(sources) == {"ratings", "ratings/sd-elo", "ratings/stores"}
    now = time.time()
    assert [name for name, _ in hf_backup.plan(sources["ratings"], now)] == ["rate.sh"]
    assert [name for name, _ in hf_backup.plan(sources["ratings/stores"], now)] == [
        "store-sd-elo.sqlite"
    ]
    snapshot = sqlite3.connect(sources["ratings/stores"].folder / "store-sd-elo.sqlite")
    assert snapshot.execute("select count(*) from games").fetchone()[0] == 50
    store.close()
