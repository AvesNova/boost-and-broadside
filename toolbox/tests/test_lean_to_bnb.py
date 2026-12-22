"""The rename's converter, on throwaway checkpoints: a file of today's code, its classes put
back under the old package name."""

import dataclasses
import importlib.util
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
import torch

from bnb import game, model
from bnb.eval import NetworkAgent, ScriptedAgent, Store
from bnb.eval.store import file_hash
from bnb.learn import LearnConfig, WeightAverages, load_checkpoint, save_checkpoint

SPEC = importlib.util.spec_from_file_location(
    "lean_to_bnb", Path(__file__).resolve().parents[1] / "rename" / "lean_to_bnb.py"
)
lean_to_bnb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lean_to_bnb)
SMALL = model.ModelConfig(blocks=1)


@pytest.fixture
def files(tmp_path):
    """(the run directory with an old `rl.pt` and a tensors-only snapshot, today's `rl.pt`)."""
    torch.manual_seed(0)
    policy = model.Policy(SMALL)
    today = tmp_path / "today.pt"
    # The text is not a class: it stays as it is.
    extra = dict(stage="rl", steps=7, plan={"command": "python -m lean.train"})
    save_checkpoint(today, policy, WeightAverages(policy, LearnConfig()), LearnConfig(), **extra)
    run = tmp_path / "run"
    (run / "snapshots").mkdir(parents=True)
    lean_to_bnb.write_renamed(today, run / "rl.pt", old="bnb", new="lean")
    torch.save({"live": policy.state_dict()}, run / "snapshots" / "000000000007.pt")
    return run, today


def converted(run: Path, tmp_path: Path) -> Path:
    map_path = tmp_path / "map.tsv"
    lean_to_bnb.convert([run], map_path, tmp_path / "backup", apply=True)
    return map_path


def test_an_old_checkpoint_loads_again_with_every_value(files, tmp_path):
    run, today = files
    old = run / "rl.pt"
    assert "lean.model.policy.ModelConfig" in lean_to_bnb.classes(old)
    with pytest.raises(ModuleNotFoundError, match="lean"):
        load_checkpoint(old, "cpu")
    before = old.read_bytes()
    snapshot = (run / "snapshots" / "000000000007.pt").read_bytes()
    map_path = converted(run, tmp_path)
    assert lean_to_bnb.classes(old) == []
    loaded, expected = load_checkpoint(old, "cpu"), load_checkpoint(today, "cpu")
    assert loaded["model_config"] == expected["model_config"] == SMALL
    assert loaded["plan"] == expected["plan"] and loaded["learn_config"] == expected["learn_config"]
    assert list(loaded["live"]) == list(expected["live"])
    for part in ("live", "ema"):
        a = loaded[part] if part == "live" else loaded["averages"][part]
        b = expected[part] if part == "live" else expected["averages"][part]
        assert all(torch.equal(a[name], b[name]) for name in b)
    # The old file is kept, the tensors-only one is untouched, and a second run finds nothing.
    kept = lean_to_bnb.moved(old, tmp_path / "backup")
    assert kept.read_bytes() == before
    assert (run / "snapshots" / "000000000007.pt").read_bytes() == snapshot
    assert list(lean_to_bnb.read_map(map_path)) == [file_hash(str(kept))]
    assert converted(run, tmp_path) == map_path and len(map_path.read_text().splitlines()) == 1


def test_a_dry_run_writes_nothing(files, tmp_path):
    run, _ = files
    before = (run / "rl.pt").read_bytes()
    result = lean_to_bnb.convert([run], tmp_path / "map.tsv")
    assert [path.name for path in result["converted"]] == ["rl.pt"]
    assert (run / "rl.pt").read_bytes() == before and not (tmp_path / "map.tsv").exists()


def test_a_run_stopped_before_the_swap_finishes(files, tmp_path):
    """Stopped after the map line and the backup copy, before the new file took the place."""
    run, _ = files
    old = (run / "rl.pt").read_bytes()
    map_path = converted(run, tmp_path)
    (run / "rl.pt").write_bytes(old)
    file_hash.cache_clear()
    converted(run, tmp_path)
    assert len(map_path.read_text().splitlines()) == 2 and len(lean_to_bnb.read_map(map_path)) == 1
    assert lean_to_bnb.classes(run / "rl.pt") == []


def test_the_stored_games_follow_the_converted_file(files, tmp_path):
    """Every id kind (plain, nearest-ship, dial, level weights) and the reports' ids; another
    file's agent and the scripted agent keep theirs. The new ids are NetworkAgent's own."""
    run, _ = files
    checkpoint = str(run / "rl.pt")
    settings = (
        {},
        dict(weights="live"),
        dict(ship_attention_nearest=(3, 4)),
        dict(aggression=2.0),
        dict(levels=(2.0, 1.0, 1.0, 1.0, 0.5)),
    )
    agents = [NetworkAgent(checkpoint, **setting) for setting in settings]
    other = tmp_path / "other.pt"
    other.write_bytes(b"another network")
    stranger, scripted = NetworkAgent(str(other)), ScriptedAgent.of()
    pool = tmp_path / "ratings"
    pool.mkdir()
    store = Store(pool / "store-1v1.sqlite")
    conditions = store.add_conditions(game.GameConfig(), (1, 1))
    old = [store.add_agent(agent) for agent in agents]
    for agent in (stranger, scripted):
        store.add_agent(agent)
    for index, identity in enumerate(old):
        store.add_games(identity, scripted.id, conditions, [0, 1], [0, index % 3], [10, 12])
        store.add_games(stranger.id, identity, conditions, [0], [2], [9])
    rows = "SELECT side, conditions, result, length FROM games ORDER BY rowid"
    games = store.connection.execute(rows).fetchall()
    store.connection.close()
    (pool / "rate-a").mkdir()
    report = pool / "rate-a" / "report.json"
    report.write_text(json.dumps({"decision": {"arm": old[0], "control": stranger.id}}))

    hashes = lean_to_bnb.read_map(converted(run, tmp_path))
    dry = lean_to_bnb.rewrite_ratings(pool, hashes)["store-1v1.sqlite"]
    assert (dry["agents"], dry["games"], dry["unknown"]) == (len(old), 3 * len(old), [])
    assert old[0] in report.read_text()
    kept = tmp_path / "backup-ratings"
    assert lean_to_bnb.rewrite_ratings(pool, hashes, kept, apply=True)["store-1v1.sqlite"] == dry

    file_hash.cache_clear()
    new = [dataclasses.replace(agent).id for agent in agents]
    assert not set(new) & set(old)
    connection = sqlite3.connect(pool / "store-1v1.sqlite")
    stored = dict(connection.execute("SELECT id, description FROM agents"))
    assert set(stored) == {*new, stranger.id, scripted.id}
    assert [NetworkAgent.of(json.loads(stored[identity])) for identity in new] == agents
    assert connection.execute(rows).fetchall() == games
    pairs = connection.execute("SELECT agent_a, agent_b FROM games ORDER BY rowid").fetchall()
    assert pairs == [
        pair
        for identity in new
        for pair in ((identity, scripted.id), (identity, scripted.id), (stranger.id, identity))
    ]
    decision = json.loads(report.read_text())["decision"]
    assert decision == {"arm": new[0], "control": stranger.id}
    backed_up = sqlite3.connect(kept / "store-1v1.sqlite")
    assert set(old) <= {row[0] for row in backed_up.execute("SELECT id FROM agents")}
    # Again: nothing left to rewrite.
    shutil.rmtree(kept)
    again = lean_to_bnb.rewrite_ratings(pool, hashes, kept, apply=True)["store-1v1.sqlite"]
    assert again["agents"] == again["games"] == 0


def test_an_agent_whose_id_its_description_does_not_give_is_left_alone(files, tmp_path):
    run, _ = files
    agent = NetworkAgent(str(run / "rl.pt"))
    path = tmp_path / "store.sqlite"
    store = Store(path)
    with store.connection:
        store.connection.execute(
            "INSERT INTO agents VALUES ('odd', 'network', ?)", (json.dumps(agent.description()),)
        )
    store.connection.close()
    counts = lean_to_bnb.rewrite_store(path, {file_hash(agent.checkpoint): "f" * 16}, apply=True)
    assert counts["unknown"] == ["odd"] and counts["agents"] == 0
