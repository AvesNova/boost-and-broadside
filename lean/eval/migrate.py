"""Rewrites a result store made under hash-derived ids to the numbered versions.

    python -m lean.eval migrate STORE [--apply]
    python -m lean.eval migrate STORE --alias HASH [--alias HASH ...] [--apply]
    python -m lean.eval migrate STORE --register CHECKPOINT [CHECKPOINT ...] [--apply]

A network agent's id was a hash of its checkpoint file, weights and a hash of the inference
source; a conditions id was a hash of the game config, the sizes and a hash of the game source.
A row whose id equals what that formula gives at this tree's current source hashes takes the id
of the numbered formula (lean.eval.store) in agents, conditions and every game that names it;
its version column and its description's inference_version become the number. Rows from other
hashes, scripted agents and the random agent (whose ids never held a version) are untouched.
Without --apply nothing is written.

With --alias, the network agents whose inference_version is one of the given hashes are instead
acknowledged equivalent to version 1: each takes its version-1 id (from the checkpoint file hash
and weights in its description, so no checkpoint file is needed) and its games are re-pointed
to it; when that agent already exists the two become one agents row. No game is deleted.

With --register, the agents rows missing for games already stored (games whose agent id has no
row are not read into the pool) are written for the given checkpoints' live, averaged and
uniform weights, where those ids name such games. Ids still without a row are listed.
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


def alias_plan(connection: sqlite3.Connection, aliases) -> dict[str, tuple[str, dict]]:
    """{old id: (version-1 id, description with inference_version 1)} for the network agents
    whose inference_version is one of `aliases`."""
    plan = {}
    for identity, description in connection.execute(
        "SELECT id, description FROM agents WHERE kind = 'network'"
    ):
        description = json.loads(description)
        if str(description.get("inference_version")) not in aliases:
            continue
        parts = ("network", description["file_hash"], description["weights"])
        description["inference_version"] = versions.INFERENCE_VERSION
        plan[identity] = (short_hash(*parts, versions.INFERENCE_VERSION), description)
    return plan


def alias(path, aliases, apply: bool = False) -> dict[str, int]:
    """Counts of what is (or with `apply` was) rewritten when the inference hashes `aliases`
    become version 1: agents rewritten to a new id, agents merged into an existing id, games
    re-pointed, and the store's games before and after."""
    aliases = set(aliases) - {str(versions.INFERENCE_VERSION)}
    connection = sqlite3.connect(str(path))
    plan = alias_plan(connection, aliases)
    existing = {row[0] for row in connection.execute("SELECT id FROM agents")}
    games_before = connection.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    marks = ",".join("?" * len(plan)) or "NULL"
    repointed = connection.execute(
        f"SELECT COUNT(*) FROM games WHERE agent_a IN ({marks}) OR agent_b IN ({marks})",
        [*plan, *plan],
    ).fetchone()[0]
    rewritten = merged = 0
    for old, (new, description) in plan.items():
        if new in existing:
            merged += 1
            if apply:
                connection.execute("DELETE FROM agents WHERE id = ?", (old,))
        else:
            rewritten += 1
            existing.add(new)
            if apply:
                connection.execute(
                    "UPDATE agents SET id = ?, description = ? WHERE id = ?",
                    (new, json.dumps(description), old),
                )
        if apply:
            connection.execute("UPDATE games SET agent_a = ? WHERE agent_a = ?", (new, old))
            connection.execute("UPDATE games SET agent_b = ? WHERE agent_b = ?", (new, old))
    games_after = connection.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    if apply:
        if games_after != games_before:
            connection.rollback()
            raise RuntimeError("the games count changed: nothing written")
        connection.commit()
    connection.close()
    return {
        "agents_rewritten": rewritten,
        "agents_merged": merged,
        "games_repointed": repointed,
        "games_before": games_before,
        "games_after": games_after,
    }


def unknown_agents(connection: sqlite3.Connection) -> dict[str, int]:
    """Agent ids named by games without an agents row, with their game counts."""
    known = {row[0] for row in connection.execute("SELECT id FROM agents")}
    unknown: dict[str, int] = {}
    for a, b, games in connection.execute(
        "SELECT agent_a, agent_b, count(*) FROM games GROUP BY agent_a, agent_b"
    ):
        for identity in {a, b} - known:
            unknown[identity] = unknown.get(identity, 0) + games
    return unknown


def register(path, checkpoints, apply: bool = False) -> dict:
    """Writes the agents rows of the checkpoints' network agents (live, ema, uniform) whose ids
    name games of the store without a row. Returns {"registered": {id: description},
    "games": the games made readable, "still_unknown": {id: games}}."""
    from lean.eval.store import NetworkAgent

    uri = f"file:{path}" + ("" if apply else "?mode=ro")
    connection = sqlite3.connect(uri, uri=True, timeout=60)
    try:
        unknown = unknown_agents(connection)
        registered = {}
        for checkpoint in checkpoints:
            for weights in ("live", "ema", "uniform"):
                agent = NetworkAgent(checkpoint, weights)
                if agent.id in unknown and agent.id not in registered:
                    registered[agent.id] = agent.description()
        if apply and registered:
            with connection:
                connection.executemany(
                    "INSERT OR IGNORE INTO agents VALUES (?, 'network', ?)",
                    [(identity, json.dumps(spec)) for identity, spec in registered.items()],
                )
    finally:
        connection.close()
    return dict(
        registered=registered,
        games=sum(unknown[identity] for identity in registered),
        still_unknown={k: v for k, v in unknown.items() if k not in registered},
    )


def identities(path) -> list[dict]:
    """Per checkpoint file hash and weights, each network identity in the store with its agent
    id, inference_version, checkpoint name and games (as either seat)."""
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = []
    for identity, description in connection.execute(
        "SELECT id, description FROM agents WHERE kind = 'network'"
    ):
        description = json.loads(description)
        games = connection.execute(
            "SELECT COUNT(*) FROM games WHERE agent_a = ? OR agent_b = ?", (identity, identity)
        ).fetchone()[0]
        rows.append(
            {
                "file_hash": description["file_hash"],
                "weights": description["weights"],
                "checkpoint": description.get("checkpoint", ""),
                "id": identity,
                "inference_version": str(description.get("inference_version")),
                "games": games,
            }
        )
    connection.close()
    return sorted(
        rows, key=lambda row: (row["file_hash"], row["weights"], row["inference_version"])
    )


def identities_main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lean.eval identities",
        description="List each network checkpoint's identities in a store (read-only).",
    )
    parser.add_argument("store")
    arguments = parser.parse_args(argv)
    previous = None
    for row in identities(arguments.store):
        key = (row["file_hash"], row["weights"])
        if key != previous:
            print(f"{row['file_hash']} {row['weights']} {row['checkpoint']}")
            previous = key
        print(
            f"  {row['id']}  inference_version {row['inference_version']:<14} games {row['games']}"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m lean.eval migrate", description=__doc__)
    parser.add_argument("store")
    parser.add_argument(
        "--alias",
        action="append",
        default=[],
        help="an inference hash acknowledged equivalent to version 1 (repeatable)",
    )
    parser.add_argument(
        "--register",
        nargs="+",
        default=[],
        metavar="CHECKPOINT",
        help="write the missing agents rows of these checkpoints' weights",
    )
    parser.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    arguments = parser.parse_args(argv)
    if arguments.register:
        result = register(arguments.store, arguments.register, arguments.apply)
        print(("applied" if arguments.apply else "dry run") + ":")
        for identity, spec in result["registered"].items():
            print(f"  register {identity}: {spec['checkpoint']} ({spec['weights']})")
        print(f"  games made readable: {result['games']}")
        for identity, games in result["still_unknown"].items():
            print(f"  still without a row: {identity} ({games} games)")
        return
    stale = versions.stale_kinds()
    if stale:
        raise SystemExit(
            f"the source differs from the recorded hashes ({', '.join(stale)}): run versions first"
        )
    if arguments.alias:
        counts = alias(arguments.store, arguments.alias, arguments.apply)
    else:
        counts = migrate(arguments.store, arguments.apply)
    print(("applied" if arguments.apply else "dry run") + ":")
    for name, value in counts.items():
        print(f"  {name}: {value}")
