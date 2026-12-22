"""Moves old checkpoints, and the rating stores that know them, to the package's new name.

    PYTHONPATH=src python toolbox/rename/lean_to_bnb.py checkpoints PATH... --map MAP.tsv
        [--apply --backup DIR]
    PYTHONPATH=src python toolbox/rename/lean_to_bnb.py ratings POOL_DIRECTORY --map MAP.tsv
        [--apply --backup DIR]

The package was called `lean` until December 2026. Two things written before then hold on to
the old name, and each command fixes one. Both only print what they would do without --apply.

checkpoints: a checkpoint pickles objects of the package (the ModelConfig, and a resumable one
the game's state and the carry), and a pickle names each class by its module, so an old file
does not load ("No module named 'lean'"). Each `.pt` file (a directory is searched) that names
the old package is written again with the new name in its pickle and every other record
byte for byte the same (the weights are never decoded), checked, and put in the old file's
place; the old file moves to --backup, under its own path. Files with tensors only (the
league's snapshots) name no class and are left alone. --map gets a line per file: the old file
hash, the new one, the path. A stopped run is run again: files already converted are left alone.

ratings: a network's id in a rating store is made from its checkpoint file's hash, which the
first command changes, so without this step every game a converted checkpoint played would
belong to an agent nobody can name. With the map, each store (`*.sqlite`) of the directory gets
the ids the new files have, in its agents and its games, and so do the arm tests' reports
(`*/report.json`). No game is added, changed or dropped. Stop the queue first.

Do both together, checkpoints first, on the tree that has the new name; then regenerate the
leaderboards (`python -m bnb.eval leaderboard`), which print ids.
"""

import argparse
import json
import pickletools
import shutil
import sqlite3
import sys
from pathlib import Path

import torch

from bnb.eval.store import file_hash, short_hash

OLD, NEW = "lean", "bnb"
PICKLE = "data.pkl"
# Written by the archive writer itself when it closes.
WRITER_RECORDS = ("version", ".data/serialization_id")


def renamed_pickle(content: bytes, old: str = OLD, new: str = NEW) -> tuple[bytes, list[str]]:
    """The pickle with every class of package `old` named in package `new`, and those classes'
    old names. torch.save writes protocol 2: a class is one GLOBAL opcode, `c`, the module and
    the name each up to a newline, so the text can change length. Strings are left as they are."""
    pieces, names, copied = [], [], 0
    for operation, argument, position in pickletools.genops(content):
        if operation.name == "STACK_GLOBAL":
            raise ValueError("a pickle of protocol 4 or later: not written by torch.save")
        if operation.name != "GLOBAL":
            continue
        module, name = argument.split(" ", 1)
        if module != old and not module.startswith(old + "."):
            continue
        written = f"c{module}\n{name}\n".encode()
        if content[position : position + len(written)] != written:
            raise ValueError(f"unexpected bytes for the class {argument!r}")
        pieces += [content[copied:position], f"c{new}{module[len(old) :]}\n{name}\n".encode()]
        copied = position + len(written)
        names.append(f"{module}.{name}")
    return b"".join([*pieces, content[copied:]]), sorted(set(names))


def _records(path) -> tuple[torch._C.PyTorchFileReader, list[str]]:
    reader = torch._C.PyTorchFileReader(str(path))
    return reader, [name for name in reader.get_all_records() if name not in WRITER_RECORDS]


def classes(path, package: str = OLD) -> list[str]:
    """The classes of `package` a checkpoint file names; [] for one that names none."""
    reader, _ = _records(path)
    return renamed_pickle(reader.get_record(PICKLE), package, package)[1]


def write_renamed(source, target, old: str = OLD, new: str = NEW) -> None:
    """`source` written to `target` with package `old`'s classes named in `new`, then read back:
    every other record must be equal and no class of `old` left."""
    reader, names = _records(source)
    content = renamed_pickle(reader.get_record(PICKLE), old, new)[0]
    with open(target, "wb") as file:
        writer = torch._C.PyTorchFileWriter(file)
        for name in names:
            data = content if name == PICKLE else reader.get_record(name)
            writer.write_record(name, data, len(data))
        writer.write_end_of_file()
    copy, copied = _records(target)
    if copied != names:
        raise RuntimeError(f"{target}: the records differ from {source}'s")
    for name in names:
        expected = content if name == PICKLE else reader.get_record(name)
        if copy.get_record(name) != expected:
            raise RuntimeError(f"{target}: record {name} differs from {source}'s")


def checkpoint_files(paths) -> list[Path]:
    """The `.pt` files named, and those under the directories named."""
    files = []
    for path in map(Path, paths):
        if not path.exists():
            raise SystemExit(f"{path} does not exist")
        files += sorted(path.rglob("*.pt")) if path.is_dir() else [path]
    return files


def moved(path: Path, backup: Path) -> Path:
    """Where `path` goes under `backup`: its absolute path without the leading slash."""
    absolute = path.resolve()
    return backup / absolute.relative_to(absolute.anchor)


def convert(paths, map_path: Path, backup: Path | None = None, apply: bool = False) -> dict:
    """The checkpoints command. Returns {"converted": files, "left": files that name no old
    class}; without `apply` nothing is written and "converted" is what would be."""
    result = {"converted": [], "left": []}
    for path in checkpoint_files(paths):
        names = classes(path)
        if not names:
            result["left"].append(path)
            continue
        result["converted"].append(path)
        if not apply:
            print(f"would convert {path}: {len(names)} classes")
            continue
        kept = moved(path, backup)
        if kept.exists() and file_hash(str(kept)) != file_hash(str(path)):
            raise SystemExit(f"{kept} exists already and differs: {path} was not converted")
        kept.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        write_renamed(path, temporary)
        # The map line comes before the swap: a stop between the two leaves a line for a file
        # that is still the old one, and the next run converts it to the same bytes.
        with map_path.open("a") as file:
            file.write(f"{file_hash(str(path))}\t{file_hash(str(temporary))}\t{path.resolve()}\n")
        shutil.copy2(path, kept)
        temporary.replace(path)
        file_hash.cache_clear()
        print(f"converted {path}")
    return result


def read_map(path: Path) -> dict[str, str]:
    """{old file hash: new file hash}."""
    pairs = {}
    for line in path.read_text().splitlines():
        old, new, _ = line.split("\t", 2)
        if pairs.setdefault(old, new) != new:
            raise SystemExit(f"{path}: two new hashes for {old}")
    return pairs


def network_id(description: dict) -> str:
    """The id of a stored network agent's description (bnb.eval.store.NetworkAgent.id), for any
    file, present or not, and any inference version."""
    parts = ["network", description["file_hash"], description["weights"]]
    parts.append(description["inference_version"])
    for option in ("ship_attention_nearest", "aggression", "levels"):
        if option in description:
            parts.append({option: description[option]})
    return short_hash(*parts)


def renamed_agents(connection: sqlite3.Connection, hashes: dict[str, str]):
    """({old id: (new id, new description)} of the store's agents whose file was converted, the
    ids of those whose id is not what their description gives, which are left alone)."""
    agents, unknown = {}, []
    for identity, text in connection.execute(
        "SELECT id, description FROM agents WHERE kind = 'network'"
    ):
        description = json.loads(text)
        if description["file_hash"] not in hashes:
            continue
        if network_id(description) != identity:
            unknown.append(identity)
            continue
        description["file_hash"] = hashes[description["file_hash"]]
        agents[identity] = (network_id(description), description)
    return agents, unknown


def rewrite_store(path: Path, hashes: dict[str, str], apply: bool = False) -> dict:
    """One store's counts: agents and games that get new ids, agents left alone (`unknown`)
    and games in all. {old id: new id} is under "ids"."""
    connection = sqlite3.connect(f"file:{path}" + ("" if apply else "?mode=ro"), uri=True)
    try:
        agents, unknown = renamed_agents(connection, hashes)

        def games() -> int:
            return connection.execute("SELECT COUNT(*) FROM games").fetchone()[0]

        def naming(ids) -> int:
            marks = ",".join("?" * len(ids))
            return connection.execute(
                f"SELECT COUNT(*) FROM games WHERE agent_a IN ({marks}) OR agent_b IN ({marks})",
                [*ids, *ids],
            ).fetchone()[0]

        before, touched = games(), naming(agents)
        if apply:
            with connection:  # one transaction: an exception below leaves the store as it was
                for old, (new, description) in agents.items():
                    if connection.execute("SELECT 1 FROM agents WHERE id = ?", (new,)).fetchone():
                        raise RuntimeError(f"{path}: {new} is in the store already")
                    connection.execute(
                        "UPDATE agents SET id = ?, description = ? WHERE id = ?",
                        (new, json.dumps(description), old),
                    )
                    for seat in ("agent_a", "agent_b"):
                        connection.execute(
                            f"UPDATE games SET {seat} = ? WHERE {seat} = ?", (new, old)
                        )
                if games() != before or naming([new for new, _ in agents.values()]) != touched:
                    raise RuntimeError(f"{path}: the games' counts changed")
    finally:
        connection.close()
    ids = {old: new for old, (new, _) in agents.items()}
    return dict(agents=len(agents), games=touched, unknown=unknown, games_in_store=before, ids=ids)


def rewrite_ratings(
    directory: Path, hashes: dict[str, str], backup: Path | None = None, apply: bool = False
) -> dict[str, dict]:
    """The ratings command: {store's name: rewrite_store's counts}."""
    stores = sorted(directory.glob("*.sqlite"))
    if not stores:
        raise SystemExit(f"no *.sqlite in {directory}")
    results, ids = {}, {}
    for store in stores:
        if apply:
            backup.mkdir(parents=True, exist_ok=True)
            if (backup / store.name).exists():
                raise SystemExit(f"{backup / store.name} exists already: {store} was not changed")
            source, copy = sqlite3.connect(str(store)), sqlite3.connect(str(backup / store.name))
            source.backup(copy)
            source.close()
            copy.close()
        results[store.name] = counts = rewrite_store(store, hashes, apply)
        ids |= counts["ids"]
        print(
            f"{store.name}: {counts['agents']} agents and {counts['games']} of "
            f"{counts['games_in_store']} games"
            + (f"; left alone, unrecognised: {counts['unknown']}" if counts["unknown"] else "")
        )
    for report in sorted(directory.glob("*/report.json")):
        text = renamed = report.read_text()
        for old, new in ids.items():
            renamed = renamed.replace(f'"{old}"', f'"{new}"')
        if renamed == text:
            continue
        print(f"{report.relative_to(directory)}: its agents' ids")
        if apply:
            kept = backup / report.relative_to(directory)
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report, kept)
            report.write_text(renamed)
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    checkpoints = commands.add_parser("checkpoints", help="rewrite checkpoint files")
    checkpoints.add_argument("paths", nargs="+", metavar="PATH")
    ratings = commands.add_parser("ratings", help="give the rating stores the new files' ids")
    ratings.add_argument("directory", type=Path)
    for command in (checkpoints, ratings):
        command.add_argument("--map", type=Path, required=True, help="old and new file hashes")
        command.add_argument("--backup", type=Path, help="where the old files go")
        command.add_argument("--apply", action="store_true", help="write (default: print only)")
    arguments = parser.parse_args(argv)
    if arguments.apply and arguments.backup is None:
        parser.error("--apply needs --backup")
    if arguments.command == "checkpoints":
        result = convert(arguments.paths, arguments.map, arguments.backup, arguments.apply)
        converted = "converted" if arguments.apply else "to convert"
        print(f"{len(result['converted'])} {converted}, {len(result['left'])} left alone")
    else:
        hashes = read_map(arguments.map)
        rewrite_ratings(arguments.directory, hashes, arguments.backup, arguments.apply)
    if not arguments.apply:
        print("dry run: nothing written (--apply --backup DIR writes)")


if __name__ == "__main__":
    sys.exit(main())
