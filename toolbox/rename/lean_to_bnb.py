"""Moves what was written before December 2026 to today's package name and checkpoint format.

    PYTHONPATH=src python toolbox/rename/lean_to_bnb.py checkpoints PATH... --map MAP.tsv
        [--apply --backup DIR]
    PYTHONPATH=src python toolbox/rename/lean_to_bnb.py ratings POOL_DIRECTORY --map MAP.tsv
        [--apply --backup DIR]

The package was called `lean` and a checkpoint pickled its objects (the ModelConfig, and in a
resumable one the game's state and the carry) under their modules' names, so an old file does
not load. Both commands only print what they would do without --apply.

checkpoints: each `.pt` file (a directory is searched) that names a class of the package is read,
written again in today's format (bnb.learn.weights: tensors and plain values), read back and
compared bit for bit, and put in the old file's place; the old file moves to --backup, under its
own path. A link is not followed: the file it points to is converted where it is found. A file that
cannot be read is named and left alone, and the command exits with an error at the end. A setting
that a file predates gets the value its run was played with, and one that is gone is left out (a
file at a value that today's code cannot play is not converted). A file whose game state predates a
field of today's cannot be resumed by today's code: it is written without the state and the carry,
and a line says so. Files with tensors only (the league's snapshots) are left alone. --map gets a
line per file: the old file hash, the new one, the path. A stopped run is run again: files already
converted are left alone. The backup is a full second copy: check that there is room, and keep it
outside the directories that `bnb.tool.hf_backup` uploads. Without --apply every file is read and
brought to today's settings all the same, so a file that --apply would refuse is named.

ratings: a network's id in a rating store is made from its checkpoint file's hash, which the
first command changes, so without this step every game a converted checkpoint played would
belong to an agent nobody can name. With the map, each store (`*.sqlite`) of the directory gets
the ids the new files have, in its agents and its games, and so do the arm tests' reports
(`*/report.json`). A store also records the whole game config its games were played under, and
only games under today's exact config count: a record of GAME_VERSION that names a setting that is
gone, at the value today's code plays, loses the setting, and it and its games get the id that
leaves. An id that a store holds already (games played after the first command) becomes one with
the old one. No game is added or dropped. The old and new ids are written to MAP.tsv.ids before
the first store changes, so a stopped run is run again too. Stop the queue first.

Do both together, checkpoints first, on the tree that has the new name; then regenerate the
leaderboards (`python -m bnb.eval leaderboard`), which print ids.
"""

import argparse
import dataclasses
import json
import pickle
import pickletools
import shutil
import sqlite3
import sys
import types
from collections import Counter
from pathlib import Path

import torch
from torch import Tensor

from bnb.eval.store import file_hash, short_hash
from bnb.eval.versions import GAME_VERSION
from bnb.game import GameConfig
from bnb.learn import LearnConfig
from bnb.learn.weights import load_checkpoint, packed, write_checkpoint
from bnb.model import ModelConfig

PACKAGES = ("lean", "bnb")  # the package's names in old checkpoints, the last today's
# Settings a file may predate, with the value its run was played with where that is not today's
# default: the game was a trunk token, and the lopsided league's games were dealt at their
# member's handicap itself, without a spread.
ABSENT = {"model": {"game_token": "full"}, "learn": {"lopsided_spread": 0.0}}
# Settings that are gone, with the values today's code still plays: every recorded run had them.
# ANY: read only beside one that is gone too.
ANY = object()
REMOVED = {
    "model": {
        "recurrent_width": (None,),
        "norm_epsilon": (None,),
        "position_code": ("fourier", "grid_cells"),
        "colour_period": ANY,
        "colour_levels": ANY,
        "attention_scales_with_keys": (False,),
        "body_frame": (False,),
        "ring_directions": ANY,
        "ring_bands": ANY,
        "privileged_critic": (False,),
        "privileged_hidden": ANY,
        "privileged_stop_gradient": (False,),
        "state_critic_trunk_features": (False,),
    },
    "learn": {
        "targets_every_epoch": (False,),
        "learning_rate_decay": ("constant",),
        "learning_rate_floor": ANY,
        "handoff": ("ema",),
    },
    "game": {"count_encoding": ("fractions",)},
}
CONFIGS = {"model": ModelConfig, "learn": LearnConfig, "game": GameConfig}


def classes(path) -> list[str]:
    """The classes of the package a checkpoint file names; [] for one in today's format."""
    content = torch._C.PyTorchFileReader(str(path)).get_record("data.pkl")
    names = {
        argument.replace(" ", ".")
        for operation, argument, _ in pickletools.genops(content)
        if operation.name == "GLOBAL"
    }
    return sorted(name for name in names if name.split(".")[0] in PACKAGES)


class _Unpickler(pickle.Unpickler):
    """Reads a class of the package under either name as today's."""

    def find_class(self, module, name):
        package, *rest = module.split(".")
        if package in PACKAGES:
            module = ".".join([PACKAGES[-1], *rest])
        return super().find_class(module, name)


def read_old(path) -> dict:
    """An old checkpoint's content (this project's own files: full unpickling)."""
    reader = types.ModuleType("reader")  # what torch.load asks of a pickle module
    reader.Unpickler, reader.load = _Unpickler, pickle.load
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=reader)


def kept_settings(part: str, settings: dict) -> dict:
    """`settings` (some of the model's, learn's or game's) without the ones that are gone.
    ValueError for one at a value that today's code no longer plays."""
    known = {field.name for field in dataclasses.fields(CONFIGS[part])}
    for name, value in settings.items():
        allowed = REMOVED[part].get(name, ANY if name in known else ())
        if allowed is not ANY and value not in allowed:
            raise ValueError(f"{part} setting {name} = {value!r}: today's code cannot play it")
    return {name: value for name, value in settings.items() if name in known}


def modern(content: dict, path) -> dict:
    """An old checkpoint's content with every setting today's code reads and none that it does
    not, and without a game that today's code cannot go on with."""
    content = {name: value for name, value in content.items() if name != "decay_updates"}
    if "model_config" in content:
        model = {**ABSENT["model"], **vars(content["model_config"])}
        content["model_config"] = ModelConfig(**kept_settings("model", model))
    if "learn_config" in content:
        learn = {**ABSENT["learn"], **content["learn_config"]}
        content["learn_config"] = kept_settings("learn", learn)
    if "settings" in content.get("plan", {}):
        settings = content["plan"]["settings"]
        settings = {part: kept_settings(part, settings[part]) for part in settings}
        content["plan"] = {**content["plan"], "settings": settings}
    try:
        packed({name: content.get(name) for name in ("game_state", "carry")})
    except AttributeError as error:
        print(f"{path}: cannot be resumed, its game is left out ({error})")
        content = {name: content[name] for name in content if name not in ("game_state", "carry")}
    return content


def same(a, b) -> bool:
    """Whether two packed values are equal, tensors bit for bit."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Tensor):
        flat = [value.contiguous().reshape(-1).view(torch.uint8) for value in (a, b)]
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(*flat)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b or (a != a and b != b)  # or both not a number


def write_converted(source, target) -> None:
    """The old checkpoint `source` in today's format at `target`, read back and compared."""
    content = modern(read_old(source), source)
    write_checkpoint(target, content)
    if not same(packed(content), packed(load_checkpoint(target, "cpu"))):
        raise RuntimeError(f"{target} does not hold what {source} does")


def checkpoint_files(paths) -> list[Path]:
    """The `.pt` files named (a link's target), and those under the directories named (links to
    files left out: a line names each)."""
    files = []
    for path in map(Path, paths):
        if not path.exists():
            raise SystemExit(f"{path} does not exist")
        for file in sorted(path.rglob("*.pt")) if path.is_dir() else [path.resolve()]:
            if file.is_symlink():
                print(f"a link, left alone: {file} -> {file.resolve()}")
            else:
                files.append(file)
    return files


def back_up(path: Path, backup: Path) -> Path:
    """`path` copied under `backup`, at its absolute path without the leading slash, unless a
    copy is there. The copy takes its name once it is whole."""
    absolute = path.resolve()
    kept = backup / absolute.relative_to(absolute.anchor)
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        temporary = kept.with_name(kept.name + ".tmp")
        shutil.copy2(path, temporary)
        temporary.replace(kept)
    return kept


def convert_file(path: Path, map_path: Path, backup: Path) -> None:
    kept = back_up(path, backup)
    if file_hash(str(kept)) != file_hash(str(path)):
        raise RuntimeError(f"{kept} exists already and differs")
    temporary = path.with_name(path.name + ".tmp")
    write_converted(path, temporary)
    shutil.copymode(path, temporary)
    # The map line comes before the swap: a stop between the two leaves a line for a file that
    # is still the old one, and the next run converts it to the same bytes.
    with map_path.open("a") as file:
        file.write(f"{file_hash(str(path))}\t{file_hash(str(temporary))}\t{path.resolve()}\n")
    temporary.replace(path)
    file_hash.cache_clear()


def convert(paths, map_path: Path, backup: Path | None = None, apply: bool = False) -> dict:
    """The checkpoints command. Returns {"converted": files, "left": files that name no
    class, "failed": files that could not be converted, unchanged}; without `apply` nothing is
    written and "converted" is what would be."""
    result = {"converted": [], "left": [], "failed": []}
    for path in checkpoint_files(paths):
        try:
            names = classes(path)
            if names and apply:
                convert_file(path, map_path, backup)
            elif names:
                packed(modern(read_old(path), path))  # fails where --apply would
        except Exception as error:  # whatever is wrong with one file, the others go on
            print(f"NOT converted: {path}: {type(error).__name__}: {error}")
            result["failed"].append(path)
            continue
        result["converted" if names else "left"].append(path)
        if names:
            print(f"{'converted' if apply else 'would convert'} {path}")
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


def renamed_conditions(connection: sqlite3.Connection):
    """({old id: (new id, new description)} of the store's match conditions that name a setting
    that is gone, at the value today's code plays; the ids of those that today's code cannot play
    or whose id is not what their description gives, which are left alone)."""
    conditions, unknown = {}, []
    for identity, text in connection.execute(
        "SELECT id, description FROM conditions WHERE version = ?", (str(GAME_VERSION),)
    ):
        description = json.loads(text)
        if not description["game"].keys() & REMOVED["game"].keys():
            continue
        try:
            game = kept_settings("game", description["game"])
        except ValueError:
            game = None
        if game is None or short_hash(description, GAME_VERSION) != identity:
            unknown.append(identity)
            continue
        description["game"] = game
        conditions[identity] = (short_hash(description, GAME_VERSION), description)
    return conditions, unknown


def rename(connection: sqlite3.Connection, table: str, columns, rows: dict) -> None:
    """Gives the rows of `table` their new ids and descriptions, {old id: (new id, new
    description)}, and the games that name them in `columns` the new ids. A row that has the new
    id already is the same agent or the same conditions: the renamed one takes its place."""
    for old, (new, description) in rows.items():
        connection.execute(f"DELETE FROM {table} WHERE id = ?", (new,))
        connection.execute(
            f"UPDATE {table} SET id = ?, description = ? WHERE id = ?",
            (new, json.dumps(description), old),
        )
        for column in columns:
            connection.execute(f"UPDATE games SET {column} = ? WHERE {column} = ?", (new, old))


def rewrite_store(path: Path, hashes: dict[str, str], apply: bool = False) -> dict:
    """One store's counts: agents, match conditions and games that get new ids, the ids of agents
    and conditions left alone (`unknown`) and games in all. The agents' {old id: new id} is under
    "ids"."""
    connection = sqlite3.connect(f"file:{path}" + ("" if apply else "?mode=ro"), uri=True)
    try:
        agents, unknown = renamed_agents(connection, hashes)
        conditions, others = renamed_conditions(connection)
        ids = {old: new for old, (new, _) in agents.items()}
        renamed = ids | {old: new for old, (new, _) in conditions.items()}
        select = "SELECT agent_a, agent_b, conditions, SUM(games) FROM counts GROUP BY 1, 2, 3"
        pairings = connection.execute(select).fetchall()
        expected, touched = Counter(), 0
        for *names, games in pairings:
            new = tuple(renamed.get(name, name) for name in names)
            expected[new] += games
            touched += games if new != tuple(names) else 0
        if apply:
            with connection:  # one transaction: an exception below leaves the store as it was
                rename(connection, "agents", ("agent_a", "agent_b"), agents)
                rename(connection, "conditions", ("conditions",), conditions)
                if {(a, b, c): games for a, b, c, games in connection.execute(select)} != expected:
                    raise RuntimeError(f"{path}: a game does not name what it should")
    finally:
        connection.close()
    return dict(
        agents=len(agents),
        conditions=len(conditions),
        games=touched,
        unknown=unknown + others,
        games_in_store=expected.total(),
        ids=ids,
    )


def rewrite_ratings(
    directory: Path, map_path: Path, backup: Path | None = None, apply: bool = False
) -> dict[str, dict]:
    """The ratings command: {store's name: rewrite_store's counts}."""
    stores = sorted(directory.glob("*.sqlite"))
    if not stores:
        raise SystemExit(f"no *.sqlite in {directory}")
    hashes = read_map(map_path)
    found = {store: rewrite_store(store, hashes) for store in stores}
    ids = {old: new for counts in found.values() for old, new in counts["ids"].items()}
    # An earlier run may have stopped between the stores, which then name no old id any more,
    # and the reports.
    ids_path = map_path.with_name(map_path.name + ".ids")
    if ids_path.exists():
        ids |= json.loads(ids_path.read_text())
    if apply:
        write_whole(ids_path, json.dumps(ids, indent=1))
    for store, counts in found.items():
        if apply and counts["agents"] + counts["conditions"]:
            back_up_store(store, backup)
            rewrite_store(store, hashes, apply=True)
        print(
            f"{store.name}: {counts['agents']} agents, {counts['conditions']} match conditions "
            f"and {counts['games']} of {counts['games_in_store']} games"
            + (f"; left alone: {counts['unknown']}" if counts["unknown"] else "")
        )
    for report in sorted(directory.glob("*/report.json")):
        text = renamed = report.read_text()
        for old, new in ids.items():
            renamed = renamed.replace(f'"{old}"', f'"{new}"')
        if renamed == text:
            continue
        print(f"{report.relative_to(directory)}: its agents' ids")
        if apply:
            back_up(report, backup)
            write_whole(report, renamed)
    return {store.name: counts for store, counts in found.items()}


def write_whole(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def back_up_store(path: Path, backup: Path) -> Path:
    """back_up for a store: SQLite's own copy, so a write-ahead log is in it."""
    absolute = path.resolve()
    kept = backup / absolute.relative_to(absolute.anchor)
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        temporary = kept.with_name(kept.name + ".tmp")
        temporary.unlink(missing_ok=True)
        source, copy = sqlite3.connect(str(path)), sqlite3.connect(str(temporary))
        source.backup(copy)
        source.close()
        copy.close()
        temporary.replace(kept)
    return kept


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
        failed = result["failed"]
        print(
            f"{len(result['converted'])} {converted}, {len(result['left'])} left alone, "
            f"{len(failed)} not readable"
        )
        if failed:
            raise SystemExit(f"look at the {len(failed)} files named above, then run this again")
    else:
        rewrite_ratings(arguments.directory, arguments.map, arguments.backup, arguments.apply)
    if not arguments.apply:
        print("dry run: nothing written (--apply --backup DIR writes)")


if __name__ == "__main__":
    sys.exit(main())
