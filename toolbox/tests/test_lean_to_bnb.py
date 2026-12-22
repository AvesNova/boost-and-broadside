"""The converter of old checkpoints, on throwaway ones: today's content pickled the old way,
its classes under the old package name."""

import dataclasses
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest
import torch

from bnb import contract, game, model
from bnb.eval import NetworkAgent, ScriptedAgent, Store
from bnb.eval.sd_elo import Pool
from bnb.eval.store import file_hash, short_hash
from bnb.eval.versions import GAME_VERSION
from bnb.learn import LearnConfig, WeightAverages, load_checkpoint, save_checkpoint, weights

SPEC = importlib.util.spec_from_file_location(
    "lean_to_bnb", Path(__file__).resolve().parents[1] / "rename" / "lean_to_bnb.py"
)
lean_to_bnb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lean_to_bnb)
SMALL = model.ModelConfig(blocks=1)
CORE_ID = "506252db41d0"  # core's id for the default game at 1v1 (4977e1d5)


def write_old(path, content: dict) -> None:
    """`content` as the old code saved it: a pickle of its objects, every class of the package
    under `lean`."""
    with pytest.MonkeyPatch.context() as patch:
        for kind in weights.CLASSES.values():
            old = "lean" + kind.__module__.removeprefix("bnb")
            parts = old.split(".")
            for count in range(1, len(parts) + 1):
                today = sys.modules[".".join(["bnb", *parts[1:count]])]
                patch.setitem(sys.modules, ".".join(parts[:count]), today)
            patch.setattr(kind, "__module__", old)
        torch.save(content, path)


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
    write_old(run / "rl.pt", load_checkpoint(today))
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
    with pytest.raises(ValueError, match="lean_to_bnb.py"):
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
    kept = lean_to_bnb.back_up(old, tmp_path / "backup")
    assert kept.read_bytes() == before
    assert (run / "snapshots" / "000000000007.pt").read_bytes() == snapshot
    assert list(lean_to_bnb.read_map(map_path)) == [file_hash(str(kept))]
    assert converted(run, tmp_path) == map_path and len(map_path.read_text().splitlines()) == 1


def test_a_dry_run_writes_nothing(files, tmp_path):
    run, _ = files
    before = (run / "rl.pt").read_bytes()
    config = dataclasses.replace(SMALL)
    vars(config).update(body_frame=True)
    write_old(run / "gone.pt", {"model_config": config})
    result = lean_to_bnb.convert([run], tmp_path / "map.tsv")
    assert [path.name for path in result["converted"]] == ["rl.pt"]
    # A file that --apply refuses is named here already.
    assert [path.name for path in result["failed"]] == ["gone.pt"]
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


def test_links_modes_copies_and_unreadable_files(files, tmp_path, capsys):
    """A link stays a link and a file keeps its mode; two copies of a file give one new hash
    (the map holds one per old hash); a broken file is named and the others are converted; a
    half-written backup copy is no backup."""
    run, _ = files
    (run / "copy.pt").write_bytes((run / "rl.pt").read_bytes())
    (run / "link.pt").symlink_to("rl.pt")
    (run / "broken.pt").write_bytes(b"not a checkpoint")
    (run / "rl.pt").chmod(0o600)
    kept = tmp_path / "backup" / (run / "rl.pt").relative_to("/")
    kept.parent.mkdir(parents=True)
    kept.with_name("rl.pt.tmp").write_bytes(b"half")
    result = lean_to_bnb.convert([run], tmp_path / "map.tsv", tmp_path / "backup", apply=True)
    assert [path.name for path in result["converted"]] == ["copy.pt", "rl.pt"]
    assert [path.name for path in result["failed"]] == ["broken.pt"]
    assert "NOT converted" in (printed := capsys.readouterr().out) and "broken.pt" in printed
    assert (run / "link.pt").is_symlink() and (run / "rl.pt").stat().st_mode & 0o777 == 0o600
    assert len(lean_to_bnb.read_map(tmp_path / "map.tsv")) == 1
    assert load_checkpoint(run / "link.pt")["steps"] == 7
    with pytest.raises(SystemExit):
        lean_to_bnb.main(["checkpoints", str(run), "--map", str(tmp_path / "map.tsv")])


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

    map_path = converted(run, tmp_path)
    dry = lean_to_bnb.rewrite_ratings(pool, map_path)["store-1v1.sqlite"]
    assert (dry["agents"], dry["games"], dry["unknown"]) == (len(old), 3 * len(old), [])
    assert old[0] in report.read_text()
    kept = tmp_path / "backup-ratings"
    # A run that stops after the stores, before the reports: the next one finishes the reports.
    with pytest.MonkeyPatch.context() as patch, pytest.raises(OSError):
        patch.setattr(lean_to_bnb, "back_up", lambda *_: (_ for _ in ()).throw(OSError("stopped")))
        lean_to_bnb.rewrite_ratings(pool, map_path, kept, apply=True)
    assert old[0] in report.read_text()
    lean_to_bnb.rewrite_ratings(pool, map_path, kept, apply=True)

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
    backed_up = sqlite3.connect(lean_to_bnb.back_up_store(pool / "store-1v1.sqlite", kept))
    assert set(old) <= {row[0] for row in backed_up.execute("SELECT id FROM agents")}
    # Again: nothing left to rewrite.
    again = lean_to_bnb.rewrite_ratings(pool, map_path, kept, apply=True)["store-1v1.sqlite"]
    assert again["agents"] == again["games"] == 0


def old_conditions(store: Store, sizes, **settings) -> str:
    """Match conditions as core wrote them, with settings that are gone; their id."""
    played = json.loads(json.dumps(dataclasses.asdict(game.GameConfig())))
    description = {"game": {**played, **settings}, "sizes": list(sizes)}
    identity = short_hash(description, GAME_VERSION)
    with store.connection:
        store.connection.execute(
            "INSERT INTO conditions VALUES (?, ?, ?)",
            (identity, GAME_VERSION, json.dumps(description)),
        )
    return identity


def test_games_under_a_setting_that_is_gone_count_again(files, tmp_path):
    """A store written by core: its conditions name `count_encoding`. The games under the value
    today's code plays count again, with those of the converted file that were played before
    this step; the ones under another value stay apart."""
    run, _ = files
    agent, scripted = NetworkAgent(str(run / "rl.pt")), ScriptedAgent.of()
    pool = tmp_path / "ratings"
    pool.mkdir()
    store = Store(pool / "store-1v1.sqlite")
    for one in (agent, scripted):
        store.add_agent(one)
    kept = old_conditions(store, (1, 1), count_encoding="fractions")
    assert kept == CORE_ID
    other = old_conditions(store, (1, 1), count_encoding="logs")
    store.add_games(agent.id, scripted.id, kept, [0, 1, 0], [0, 1, 2], [10, 12, 9])
    store.add_games(agent.id, scripted.id, other, [0], [0], [10])
    assert Pool.read(pool, game.GameConfig()).stores["store-1v1.sqlite"]["eligible"] == 0
    map_path = converted(run, tmp_path)
    file_hash.cache_clear()
    new, today = store.add_agent(agent), store.add_conditions(game.GameConfig(), (1, 1))
    store.add_games(new, scripted.id, today, [0], [1], [8])
    store.connection.close()

    backup = tmp_path / "backup-ratings"
    counts = lean_to_bnb.rewrite_ratings(pool, map_path, backup, apply=True)["store-1v1.sqlite"]
    assert (counts["agents"], counts["conditions"], counts["games"]) == (1, 1, 4)
    assert counts["unknown"] == [other] and counts["games_in_store"] == 5
    read = Pool.read(pool, game.GameConfig())
    assert read.stores["store-1v1.sqlite"] == dict(total=5, eligible=4, equal_self_play=0)
    assert set(read.kinds) == {new, scripted.id} and list(read.agents) == [new]
    connection = sqlite3.connect(pool / "store-1v1.sqlite")
    rows = connection.execute("SELECT id, description FROM conditions WHERE id != ?", (other,))
    assert [(name, json.loads(text)["game"].get("count_encoding")) for name, text in rows] == [
        (today, None)
    ]
    again = lean_to_bnb.rewrite_ratings(pool, map_path, backup, apply=True)["store-1v1.sqlite"]
    assert again["agents"] == again["conditions"] == again["games"] == 0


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


def test_an_old_file_gets_the_settings_and_loses_the_game_it_predates(tmp_path, capsys):
    """A setting the file lacks takes its run's value (ModelConfig's and the learner's), and a
    game state without a field of today's is left out: the weights still load."""
    config = dataclasses.replace(SMALL)
    del config.__dict__["game_token"]
    learn = dataclasses.asdict(LearnConfig())
    del learn["lopsided_spread"]
    state = contract.State.__new__(contract.State)  # no field at all
    old = tmp_path / "old.pt"
    write_old(old, {"model_config": config, "learn_config": learn, "steps": 7, "game_state": state})
    lean_to_bnb.write_converted(old, tmp_path / "new.pt")
    loaded = load_checkpoint(tmp_path / "new.pt")
    assert loaded["model_config"].game_token == "full" != model.ModelConfig().game_token
    assert loaded["learn_config"]["lopsided_spread"] == 0.0 != LearnConfig().lopsided_spread
    assert loaded["steps"] == 7 and "game_state" not in loaded
    assert "cannot be resumed" in capsys.readouterr().out


def test_a_setting_that_is_gone_is_left_out_at_the_value_today_plays(tmp_path):
    """In the model's, the learner's and the plan's settings; at another value the file is
    refused, and a setting nobody knows is refused too."""
    config = dataclasses.replace(SMALL)
    vars(config).update(body_frame=False, ring_bands=4, norm_epsilon=None)
    learn = {**dataclasses.asdict(LearnConfig()), "handoff": "ema", "learning_rate_floor": 0.0}
    plan = {"settings": {"learn": {"handoff": "ema", "epochs": 2}, "game": {}, "model": {}}}
    content = {"model_config": config, "learn_config": learn, "plan": plan, "decay_updates": 9}
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    write_old(old, content)
    lean_to_bnb.write_converted(old, new)
    loaded = load_checkpoint(new)
    assert loaded["model_config"] == SMALL
    assert LearnConfig(**loaded["learn_config"]) == LearnConfig()
    assert loaded["plan"]["settings"]["learn"] == {"epochs": 2} and "decay_updates" not in loaded
    for part, name, value in (
        ("model", "body_frame", True),
        ("learn", "handoff", "live"),
        ("game", "count_encoding", "logs"),
        ("game", "no_such_setting", 1),
    ):
        with pytest.raises(ValueError, match=name):
            lean_to_bnb.kept_settings(part, {name: value})
