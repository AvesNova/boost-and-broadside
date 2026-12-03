"""Rewrites a result store made under hash-derived ids to the numbered versions.

    python -m lean.eval migrate STORE [--apply]

A network agent's id was a hash of its checkpoint file, weights and a hash of the inference
source; a conditions id was a hash of the game config, the sizes and a hash of the game source.
A row whose id equals what that formula gives at this tree's current source hashes takes the id
of the numbered formula (lean.eval.store) in agents, conditions and every game that names it;
its version column and its description's inference_version become the number. Rows from other
hashes, scripted agents and the random agent (whose ids never held a version) are untouched.
Without --apply nothing is written.
"""

import argparse
import json
import sqlite3

from lean.eval import versions
from lean.eval.store import short_hash


def migration_plan(connection: sqlite3.Connection, hashes: dict[str, str] | None = None):
    """The rows to rewrite: ({old id: (new id, new description)} for the network agents,
    the same for the conditions)."""
    hashes = hashes or versions.current_hashes()
    agents = {}
    for identity, description in connection.execute(
        "SELECT id, description FROM agents WHERE kind = 'network'"
    ):
        description = json.loads(description)
        parts = ("network", description["file_hash"], description["weights"])
        if identity == short_hash(*parts, hashes["inference"]):
            description["inference_version"] = versions.INFERENCE_VERSION
            agents[identity] = (short_hash(*parts, versions.INFERENCE_VERSION), description)
    conditions = {}
    for identity, description in connection.execute("SELECT id, description FROM conditions"):
        description = json.loads(description)
        if identity == short_hash(description, hashes["game"]):
            conditions[identity] = (short_hash(description, versions.GAME_VERSION), description)
    return agents, conditions


def migrate(path, apply: bool = False, hashes: dict[str, str] | None = None) -> dict[str, int]:
    """Counts of what is (or with `apply` was) rewritten: agents, conditions and the games that
    name them, with the store's games, agents and conditions in all."""
    connection = sqlite3.connect(str(path))
    agents, conditions = migration_plan(connection, hashes)

    def count(table, column, ids):
        return sum(
            connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (identity,)
            ).fetchone()[0]
            for identity in ids
        )

    result = {
        "agents": len(agents),
        "conditions": len(conditions),
        "games_naming_agents": connection.execute(
            "SELECT COUNT(*) FROM games WHERE agent_a IN ({0}) OR agent_b IN ({0})".format(
                ",".join("?" * len(agents)) or "NULL"
            ),
            [*agents, *agents],
        ).fetchone()[0],
        "games_in_conditions": count("games", "conditions", conditions),
        "games": connection.execute("SELECT COUNT(*) FROM games").fetchone()[0],
        "agents_in_store": connection.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
        "conditions_in_store": connection.execute("SELECT COUNT(*) FROM conditions").fetchone()[0],
    }
    if apply:
        with connection:
            for old, (new, description) in agents.items():
                renamed = connection.execute("SELECT 1 FROM agents WHERE id = ?", (new,)).fetchone()
                if renamed:
                    connection.execute("DELETE FROM agents WHERE id = ?", (old,))
                else:
                    connection.execute(
                        "UPDATE agents SET id = ?, description = ? WHERE id = ?",
                        (new, json.dumps(description), old),
                    )
                connection.execute("UPDATE games SET agent_a = ? WHERE agent_a = ?", (new, old))
                connection.execute("UPDATE games SET agent_b = ? WHERE agent_b = ?", (new, old))
            for old, (new, description) in conditions.items():
                if connection.execute("SELECT 1 FROM conditions WHERE id = ?", (new,)).fetchone():
                    connection.execute("DELETE FROM conditions WHERE id = ?", (old,))
                else:
                    connection.execute(
                        "UPDATE conditions SET id = ?, version = ? WHERE id = ?",
                        (new, str(versions.GAME_VERSION), old),
                    )
                connection.execute(
                    "UPDATE games SET conditions = ? WHERE conditions = ?", (new, old)
                )
    connection.close()
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m lean.eval migrate", description=__doc__)
    parser.add_argument("store")
    parser.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    arguments = parser.parse_args(argv)
    stale = versions.stale_kinds()
    if stale:
        raise SystemExit(
            f"the source differs from the recorded hashes ({', '.join(stale)}): run versions first"
        )
    counts = migrate(arguments.store, arguments.apply)
    print(("applied" if arguments.apply else "dry run") + ":")
    for name, value in counts.items():
        print(f"  {name}: {value}")
