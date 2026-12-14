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


def test_scan_withholds_secrets_and_personal_data_only(tmp_path):
    lines = {
        "clean.log": "torch==2.15.0 nvidia-cufft==11.3.3.83 driver 595.112.07 at 127.0.0.1\n",
        "token.log": "HF_TOKEN=hf_" + "a" * 34 + "\n",
        "email.json": '{"user": "someone@example.org"}\n',
        "address.sh": "rsync -e 'ssh -p 2222' 203.0.113.7:/workspace .\n",
        "login.sh": "ssh root@ssh5.vast.ai\n",
        "key.txt": "-----BEGIN OPENSSH PRIVATE KEY-----\n",
        "wandb.yaml": "WANDB_API_KEY: " + "0123456789abcdef" * 2 + "\n",
    }
    for name, text in lines.items():
        (tmp_path / name).write_text("line one\n" + text)
    (tmp_path / "weights.pt").write_bytes(b"someone@example.org")
    (tmp_path / "wandb.tar").write_bytes(b"")
    reasons = hf_backup.withheld(tmp_path, [*lines, "weights.pt", "wandb.tar"])
    assert set(reasons) == set(lines) - {"clean.log"} | {"wandb.tar"}
    assert reasons["address.sh"] == "IPv4 address at line 2"
    assert all("example" not in reason and "hf_" not in reason for reason in reasons.values())
