import json
import shutil
import sqlite3
from pathlib import Path

import pytest

import lean.eval.versions as versions
from lean import game
from lean.eval import NetworkAgent, ScriptedAgent, Store
from lean.eval.migrate import alias, identities, migrate, register
from lean.eval.store import conditions_of, short_hash

GAME = game.GameConfig()


def test_recorded_hashes_match_the_source():
    """Fails when the source of the game or of a network's inference changed."""
    stale = versions.stale_kinds()
    assert not stale, (
        f"the {', '.join(stale)} source changed since its hash was recorded in "
        "lean/eval/versions.py. If the change alters behaviour (games or a network's actions), "
        "run `python -m lean.eval versions --bump KIND --reason TEXT` (a new number: stored "
        "games under the old one are not reused). If it does not (a comment, a refactor), run "
        "`python -m lean.eval versions --acknowledge --reason TEXT`."
    )


def test_record_bumps_or_acknowledges(tmp_path, monkeypatch):
    path = tmp_path / "versions.py"
    shutil.copy(versions.__file__, path)
    changelog = tmp_path / "VERSIONS.md"
    changelog.write_text("| kind | version | commit | reason |\n")
    monkeypatch.setattr(versions, "current_hashes", lambda: {"inference": "aaa", "game": "bbb"})
    number = versions.record(
        "game", "faster tick", bump=False, commit="c1", versions_path=path, changelog_path=changelog
    )
    assert number == versions.GAME_VERSION
    number = versions.record(
        "inference",
        "new head",
        bump=True,
        commit="c2",
        versions_path=path,
        changelog_path=changelog,
    )
    assert number == versions.INFERENCE_VERSION + 1
    text = path.read_text()
    assert f"INFERENCE_VERSION = {number}" in text
    assert 'RECORDED_INFERENCE_HASH = "aaa"' in text and 'RECORDED_GAME_HASH = "bbb"' in text
    lines = changelog.read_text().splitlines()[1:]
    assert lines == [
        f"| game | {versions.GAME_VERSION} | c1 | no behaviour change: faster tick |",
        f"| inference | {number} | c2 | new head |",
    ]


def old_network_id(path, weights):
    return short_hash(
        "network", store_file_hash(path), weights, versions.current_hashes()["inference"]
    )


def store_file_hash(path):
    from lean.eval.store import file_hash

    return file_hash(str(path))


def make_old_store(tmp_path):
    """A store as the hash-derived formulas wrote it, with one row from another hash."""
    checkpoint = tmp_path / "a.pt"
    checkpoint.write_bytes(b"weights")
    store = Store(tmp_path / "old.sqlite")
    network = NetworkAgent(str(checkpoint), "ema")
    scripted = ScriptedAgent.of()
    hashes = versions.current_hashes()
    description = {
        "game": json.loads(json.dumps(__import__("dataclasses").asdict(GAME))),
        "sizes": [2, 2],
    }
    old_conditions = short_hash(description, hashes["game"])
    other_conditions = short_hash(description, "someotherhash")
    old_network = old_network_id(checkpoint, "ema")
    other_network = short_hash("network", "x" * 16, "ema", "someotherhash")
    connection = store.connection
    store.add_agent(scripted)
    with connection:
        connection.execute(
            "INSERT INTO agents VALUES (?, 'network', ?)",
            (
                old_network,
                json.dumps({**network.description(), "inference_version": hashes["inference"]}),
            ),
        )
        connection.execute(
            "INSERT INTO agents VALUES (?, 'network', ?)",
            (
                other_network,
                json.dumps(
                    {
                        "checkpoint": "b.pt",
                        "weights": "ema",
                        "file_hash": "x" * 16,
                        "inference_version": "someotherhash",
                    }
                ),
            ),
        )
        for identity, version in (
            (old_conditions, hashes["game"]),
            (other_conditions, "someotherhash"),
        ):
            connection.execute(
                "INSERT INTO conditions VALUES (?, ?, ?)",
                (identity, version, json.dumps(description)),
            )
    store.add_games(old_network, scripted.id, old_conditions, [0, 1], [0, 1], [10, 12])
    store.add_games(other_network, scripted.id, other_conditions, [0], [2], [9])
    store.add_games(scripted.id, scripted.id, old_conditions, [0], [2], [8])
    return network, scripted, old_network, other_network, old_conditions, other_conditions


def test_migration_gives_the_new_ids_to_the_current_hashes_rows_only(tmp_path):
    network, scripted, old_network, other_network, old_conditions, other_conditions = (
        make_old_store(tmp_path)
    )
    path = tmp_path / "old.sqlite"
    dry = migrate(path)
    assert dry["agents"] == 1 and dry["conditions"] == 1 and dry["games"] == 4
    assert dry["games_naming_agents"] == 2 and dry["games_in_conditions"] == 3
    assert (
        sqlite3.connect(path)
        .execute("SELECT COUNT(*) FROM agents WHERE id = ?", (old_network,))
        .fetchone()[0]
        == 1
    )
    assert migrate(path, apply=True) == dry
    new_conditions, _ = conditions_of(GAME, (2, 2))
    assert new_conditions not in (old_conditions, other_conditions)
    connection = sqlite3.connect(path)
    assert connection.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 4
    assert {row[0] for row in connection.execute("SELECT id FROM agents")} == {
        network.id,
        scripted.id,
        other_network,
    }
    assert {row[0] for row in connection.execute("SELECT id FROM conditions")} == {
        new_conditions,
        other_conditions,
    }
    assert connection.execute(
        "SELECT version FROM conditions WHERE id = ?", (new_conditions,)
    ).fetchone() == (str(versions.GAME_VERSION),)
    assert (
        json.loads(
            connection.execute(
                "SELECT description FROM agents WHERE id = ?", (network.id,)
            ).fetchone()[0]
        )["inference_version"]
        == versions.INFERENCE_VERSION
    )
    # The old rows' games are read through the new ids; the other hash's rows stay apart.
    store = Store(path)
    row = store.connection.execute(
        "SELECT games FROM counts WHERE conditions = ? AND agent_a = ? AND agent_b = ?",
        (new_conditions, network.id, scripted.id),
    ).fetchone()
    assert row == (2,)
    assert store.sizes_played(GAME) == [(2, 2)]
    assert store.connection.execute(
        "SELECT COUNT(*) FROM games WHERE conditions = ?", (other_conditions,)
    ).fetchone() == (1,)
    # Again: nothing left to rewrite.
    assert migrate(path)["agents"] == 0 and migrate(path)["conditions"] == 0


def test_scripted_and_random_ids_do_not_hold_a_version(tmp_path, monkeypatch):
    """A new inference and a new game version leave the scripted and the random agent's ids
    as they were (their stored games stay theirs); the same change gives a network a new id
    (the control: the versions the ids are built with are the ones changed here)."""
    import lean.eval.store as store_module
    from lean.eval.store import RandomAgent

    checkpoint = tmp_path / "a.pt"
    checkpoint.write_bytes(b"weights")
    network = NetworkAgent(str(checkpoint), "ema")
    before = ScriptedAgent.of().id, RandomAgent().id, network.id
    monkeypatch.setattr(store_module, "INFERENCE_VERSION", store_module.INFERENCE_VERSION + 1)
    monkeypatch.setattr(store_module, "GAME_VERSION", store_module.GAME_VERSION + 1)
    assert (ScriptedAgent.of().id, RandomAgent().id) == before[:2]
    assert network.id != before[2]


@pytest.mark.parametrize("kind", versions.KINDS)
def test_numbers_are_positive_integers(kind):
    assert isinstance(versions.numbers()[kind], int) and versions.numbers()[kind] >= 1


ALIASES = ["4325a5960d35", "4f63cd103068"]


def make_aliased_store(tmp_path):
    """One checkpoint under two older inference hashes and version 1, and a scripted agent."""
    checkpoint = tmp_path / "a.pt"
    checkpoint.write_bytes(b"weights")
    store = Store(tmp_path / "aliased.sqlite")
    network = NetworkAgent(str(checkpoint), "ema")
    scripted = ScriptedAgent.of()
    store.add_agent(scripted)
    store.add_agent(network)
    file_hash = store_file_hash(checkpoint)
    older = {}
    with store.connection:
        for hash_ in ALIASES:
            older[hash_] = short_hash("network", file_hash, "ema", hash_)
            store.connection.execute(
                "INSERT INTO agents VALUES (?, 'network', ?)",
                (older[hash_], json.dumps({**network.description(), "inference_version": hash_})),
            )
    store.add_games(older[ALIASES[0]], scripted.id, "c", [0, 1], [0, 1], [10, 12])
    store.add_games(scripted.id, older[ALIASES[1]], "c", [0], [2], [9])
    store.add_games(network.id, scripted.id, "c", [0, 1, 0], [0, 0, 1], [8, 9, 7])
    return network, scripted, older


def test_alias_merges_the_identities_of_one_checkpoint_and_keeps_every_game(tmp_path):
    network, scripted, older = make_aliased_store(tmp_path)
    path = tmp_path / "aliased.sqlite"
    connection = sqlite3.connect(path)
    before = connection.execute("SELECT * FROM games ORDER BY rowid").fetchall()
    dry = alias(path, ALIASES)
    assert dry == {
        "agents_rewritten": 0,
        "agents_merged": 2,
        "games_repointed": 3,
        "games_before": 6,
        "games_after": 6,
    }
    assert connection.execute("SELECT * FROM games ORDER BY rowid").fetchall() == before
    assert connection.execute("SELECT COUNT(*) FROM agents").fetchone() == (4,)
    assert alias(path, ALIASES, apply=True) == dry
    connection = sqlite3.connect(path)
    assert {row[0] for row in connection.execute("SELECT id FROM agents")} == {
        network.id,
        scripted.id,
    }
    assert connection.execute("SELECT COUNT(*) FROM games").fetchone() == (6,)
    assert connection.execute(
        "SELECT COUNT(*) FROM games WHERE agent_a NOT IN (SELECT id FROM agents)"
        " OR agent_b NOT IN (SELECT id FROM agents)"
    ).fetchone() == (0,)
    assert connection.execute(
        "SELECT COUNT(*) FROM games WHERE agent_a = ? OR agent_b = ?", (network.id, network.id)
    ).fetchone() == (6,)
    again = alias(path, ALIASES, apply=True)
    assert again["agents_rewritten"] == again["agents_merged"] == again["games_repointed"] == 0
    assert again["games_after"] == 6


def test_alias_renames_an_identity_with_no_version_1_agent(tmp_path):
    network, scripted, older = make_aliased_store(tmp_path)
    path = tmp_path / "aliased.sqlite"
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("DELETE FROM agents WHERE id = ?", (network.id,))
    result = alias(path, ALIASES, apply=True)
    assert result["agents_rewritten"] == 1 and result["agents_merged"] == 1
    connection = sqlite3.connect(path)
    description = json.loads(
        connection.execute("SELECT description FROM agents WHERE id = ?", (network.id,)).fetchone()[
            0
        ]
    )
    assert description["inference_version"] == versions.INFERENCE_VERSION
    assert connection.execute("SELECT COUNT(*) FROM games").fetchone() == (6,)
    assert [row["games"] for row in identities(path)] == [6]


def test_register_writes_the_missing_agent_rows_of_stored_games(tmp_path):
    """Games stored without their agents' rows (written by `rate` before it stored them) are
    not read into the pool; register writes the rows from the checkpoints."""
    checkpoint = tmp_path / "net.pt"
    checkpoint.write_bytes(b"weights")
    ema, live = NetworkAgent(str(checkpoint), "ema"), NetworkAgent(str(checkpoint), "live")
    path = tmp_path / "store-1v1.sqlite"
    store = Store(path)
    yardstick = ScriptedAgent.of()
    store.add_agent(yardstick)
    conditions = store.add_conditions(GAME, (1, 1))
    store.add_games(ema.id, yardstick.id, conditions, [0, 1] * 3, [0] * 6, [10] * 6)
    store.add_games("0123456789ab", yardstick.id, conditions, [0, 1], [1, 1], [10, 10])
    store.connection.close()
    dry = register(path, [str(checkpoint)])
    assert set(dry["registered"]) == {ema.id} and live.id not in dry["registered"]
    assert dry["games"] == 6 and dry["still_unknown"] == {"0123456789ab": 2}
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM agents").fetchone() == (1,)
    assert register(path, [str(checkpoint)], apply=True)["games"] == 6
    assert register(path, [str(checkpoint)])["registered"] == {}
    with sqlite3.connect(path) as connection:
        row = connection.execute("SELECT kind, description FROM agents WHERE id = ?", (ema.id,))
        kind, description = row.fetchone()
    assert kind == "network" and json.loads(description) == ema.description()


REAL_COPY = Path(__file__).resolve().parents[3] / ".tmp" / "pristine" / "store-1v1.sqlite"


@pytest.mark.skipif(not REAL_COPY.exists(), reason="no copy of the real 1v1 store")
def test_alias_on_a_copy_of_the_real_1v1_store(tmp_path):
    """The numbers are those of the copy taken 2026-12-04 (26896 games)."""
    path = tmp_path / "store.sqlite"
    shutil.copy(REAL_COPY, path)
    dry = alias(path, ALIASES)
    assert dry["games_before"] == dry["games_after"] == 26896
    assert (dry["agents_rewritten"], dry["agents_merged"], dry["games_repointed"]) == (5, 13, 14000)
    assert alias(path, ALIASES, apply=True) == dry
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM games").fetchone() == (26896,)
    assert alias(path, ALIASES)["agents_rewritten"] == 0
