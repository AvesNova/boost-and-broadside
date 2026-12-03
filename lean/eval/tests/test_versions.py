import json
import shutil
import sqlite3
from pathlib import Path

import pytest

import lean.eval.versions as versions
from lean import game
from lean.eval import NetworkAgent, ScriptedAgent, Store
from lean.eval.migrate import alias, identities, migrate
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


def test_scripted_and_random_ids_do_not_hold_a_version():
    from lean.eval.store import RandomAgent

    assert ScriptedAgent.of().id == short_hash("scripted", ScriptedAgent.of().description())
    assert RandomAgent().id == short_hash("random")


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
