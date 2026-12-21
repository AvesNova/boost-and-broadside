"""Replays: a match saved as the frames it showed, one file each, to watch again.

A replay is the frames (`lean.view.snapshot.Snapshot`), not a way to simulate them again: it
plays whatever the game or a network has become since, and needs no checkpoint. `save` writes
them, `load` reads them back with the match's settings, and `Replays` is the directory they
are kept in (the user's data directory unless another is given).

The file is `NAME.npz` (`np.savez_compressed`, read without pickle), written beside itself as
`NAME.npz.partial` and renamed when whole. It holds:

- one array per value of a frame, keyed by its path in the frame's dataclasses (`ships.x`,
  `events.killer`, `tick`). The paths come from walking the dataclasses, so a field added to
  a frame is saved without a change here. `meta`'s `layout` says how each is held: "each"
  (stacked, one row per frame: `ships.x` is (T, N)), "once" (equal on every frame, held once:
  the fields, a ship's team, the arena's radius), "ragged" (a length that differs between
  frames, the collisions: the rows joined, with `PATH#offsets` (T + 1,) where each frame's
  begin) or "none" (None on every frame). A value that is None on some frames has
  `PATH#present` (T,) and holds the others' rows;
- `meta`, a JSON string: `format` (FORMAT), `settings` (`match.settings_to_json`), `ticks`
  (the last frame's index: the file has ticks + 1 frames), `tick_length` (s), `started` (when
  the match was dealt, UTC, ISO), `versions` (the game's and the inference's numbers and
  source hashes from `lean.eval.versions`, and torch's version, as of the save), `automatic`
  (written by the window's recording, not by Save replay: only those are pruned) and
  `layout`.

Reading: a frame field the file lacks takes its dataclass default, and a field without one
is refused by name; an array no field takes is ignored; a file of a newer format is refused.
A file of an older format reads: what its settings lack takes the description's default
(`match.LATER_ENTRIES`: a replay saved before the ship card plays the game's own, one saved
before the sampling temperatures holds the policies' own).
The fields' index grid is not saved: `lean.view.index_map.build` makes it again from the
first frame's fields.

A file's name is `<YYYYMMDD-HHMMSS>-<a>v<b>-<side0>-vs-<side1>-seed<k>.npz`: the match's
start in local time, its team sizes, each team's agent (`match.side_name`) and its seed.
"""

import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import re
import types
import typing
import zipfile
import zlib

import numpy as np
import platformdirs
import torch

from lean.eval import versions

from .match import MatchSettings, settings_from_json, settings_to_json, side_name
from .snapshot import Snapshot

# 2: the settings hold the match's ship card (a format 1 file plays the game's own).
# 3: and each team's sampling temperature (an older file holds the policy's own).
FORMAT = 3
DIRECTORY = pathlib.Path(platformdirs.user_data_dir("boost-and-broadside")) / "replays"
SUFFIX = ".npz"
PARTIAL = ".partial"  # a file being written: NAME.npz.partial
KEEP = 50  # the automatic recordings `Replays.save` keeps
META = "meta"
PRESENT, OFFSETS = "#present", "#offsets"
EACH, ONCE, RAGGED, NONE = "each", "once", "ragged", "none"
STAMP = "%Y%m%d-%H%M%S"
UNSAFE = re.compile(r"[^A-Za-z0-9._=,+-]+")  # what a side's name may not put in a file name


class ReplayError(ValueError):
    """A replay that cannot be read, with the reason."""


# Writing -----------------------------------------------------------------------------------


def _child(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _columns(values: list, path: str, arrays: dict, layout: dict) -> None:
    """Put one frame value's column (`values`: it on every frame) into `arrays` and `layout`
    under `path`: a dataclass by its fields, anything else as arrays."""
    present = [value is not None for value in values]
    if not any(present):
        layout[path] = NONE
        return
    if not all(present):
        arrays[path + PRESENT] = np.array(present)
        values = [value for value in values if value is not None]
    first = values[0]
    if dataclasses.is_dataclass(first):
        if any(type(value) is not type(first) for value in values):
            raise ValueError(f"{path}: frames hold different classes there")
        for field in dataclasses.fields(first):
            column = [getattr(value, field.name) for value in values]
            _columns(column, _child(path, field.name), arrays, layout)
        return
    rows = [np.asarray(value) for value in values]
    if any(row.dtype.hasobject for row in rows):
        raise ValueError(
            f"{path}: a replay saves arrays, numbers, text and dataclasses of them, "
            f"not {type(first).__name__}"
        )
    if all(row.shape == rows[0].shape for row in rows):
        stacked = np.stack(rows)
        if bool((stacked == stacked[:1]).all()):
            arrays[path], layout[path] = np.asarray(stacked[0]), ONCE
        else:
            arrays[path], layout[path] = stacked, EACH
        return
    if any(row.ndim == 0 or row.shape[1:] != rows[0].shape[1:] for row in rows):
        raise ValueError(f"{path}: its arrays differ between frames in more than their length")
    arrays[path] = np.concatenate(rows)
    arrays[path + OFFSETS] = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int64)
    layout[path] = RAGGED


def current_versions() -> dict:
    """What played a match saved now: the game's and the inference's numbers and source
    hashes (lean.eval.versions) and torch's version."""
    hashes = versions.current_hashes()
    return {
        "game": versions.GAME_VERSION,
        "inference": versions.INFERENCE_VERSION,
        "game_hash": hashes["game"],
        "inference_hash": hashes["inference"],
        "torch": torch.__version__,
    }


def save(
    path: str | pathlib.Path,
    frames: list[Snapshot],
    settings: MatchSettings,
    started: datetime.datetime | None = None,
    automatic: bool = False,
) -> pathlib.Path:
    """Write a match's frames (the deal's first) and its settings to `path` (its directory
    is made if missing), whole or not at all. `started`: when the match was dealt (now, when
    not given); `automatic`: the window's own recording, which `Replays.prune` may delete."""
    frames = list(frames)
    if not frames:
        raise ValueError("a replay holds at least the deal's frame")
    arrays, layout = {}, {}
    _columns(frames, "", arrays, layout)
    if META in arrays:
        raise ValueError(f"a frame field named {META!r} would hide the replay's own entry")
    started = datetime.datetime.now(datetime.UTC) if started is None else started
    meta = {
        "format": FORMAT,
        "settings": settings_to_json(settings),
        "ticks": len(frames) - 1,
        "tick_length": frames[0].tick_length,
        "started": started.astimezone(datetime.UTC).isoformat(timespec="seconds"),
        "versions": current_versions(),
        "automatic": automatic,
        "layout": layout,
    }
    arrays[META] = np.array(json.dumps(meta))
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + PARTIAL)
    try:
        with open(partial, "wb") as file:  # a file object: numpy adds no suffix to the name
            np.savez_compressed(file, **arrays)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path


# Reading -----------------------------------------------------------------------------------

_MISSING = object()  # a column the file does not hold


@dataclasses.dataclass(frozen=True)
class _Same:
    """A column whose value on every frame is this one object."""

    value: object


def _plain(kind):
    """A field's type without its `| None`."""
    if typing.get_origin(kind) in (typing.Union, types.UnionType):
        rest = [choice for choice in typing.get_args(kind) if choice is not type(None)]
        return rest[0] if len(rest) == 1 else kind
    return kind


def _reader(kind):
    """What turns a stored array back into a value of a field's type: a number, text, a
    tuple or a list from the array's values, the array itself for anything else."""
    kind = _plain(kind)
    kind = typing.get_origin(kind) or kind
    if kind in (int, float, bool, str, tuple, list):
        return lambda array: kind(array.tolist())
    return lambda array: array


def _each(column, count: int) -> list:
    return [column.value] * count if isinstance(column, _Same) else column


class _File:
    """An open replay file while its frames are read: the arrays, the layout and the path
    (for what a refusal says)."""

    def __init__(self, path, arrays, layout: dict) -> None:
        self.path, self.arrays, self.layout = path, arrays, layout
        self.names = set(arrays.files)

    def array(self, name: str) -> np.ndarray:
        """A stored array; fails when the file lacks one its layout names."""
        if name not in self.names:
            raise ReplayError(f"{self.path} lacks the array {name!r} its layout names")
        return self.arrays[name]

    def holds(self, path: str) -> bool:
        """Whether the file holds anything at or under a path."""
        return any(key == path or key.startswith(path + ".") for key in self.layout)

    def column(self, kind, path: str, count: int):
        """The values on `count` frames of a field of type `kind` at `path`: a list, a
        `_Same`, or `_MISSING` when the file holds nothing there."""
        if self.layout.get(path) == NONE:
            return _Same(None)
        if path + PRESENT not in self.names:
            return self.values(kind, path, count)
        present = self.array(path + PRESENT).tolist()
        if len(present) != count:
            raise ReplayError(f"{self.path}: {path + PRESENT!r} is not one per frame")
        held = self.values(kind, path, sum(present))
        if held is _MISSING:
            return _MISSING
        rows = iter(_each(held, sum(present)))
        return [next(rows) if here else None for here in present]

    def values(self, kind, path: str, count: int):
        """`column` for the frames that hold a value there."""
        made = _plain(kind)
        if isinstance(made, type) and dataclasses.is_dataclass(made):
            return self.objects(made, path, count)
        held = self.layout.get(path)
        if held is None:
            return _MISSING
        data, read = self.array(path), _reader(kind)
        if held == ONCE:
            return _Same(read(data))
        if held == EACH:
            if len(data) != count:
                raise ReplayError(f"{self.path}: {path!r} is not one row per frame")
            return [read(data[index, ...]) for index in range(count)]
        if held == RAGGED:
            offsets = self.array(path + OFFSETS).tolist()
            if len(offsets) != count + 1:
                raise ReplayError(f"{self.path}: {path + OFFSETS!r} is not one per frame and one")
            return [read(data[low:high]) for low, high in zip(offsets[:-1], offsets[1:])]
        raise ReplayError(
            f"{self.path}: {path!r} is held as {held!r}, which this build cannot read"
        )

    def objects(self, made: type, path: str, count: int):
        """`values` for a dataclass: one object per frame, or one for all when every field
        of it is the same on every frame (a match's fields)."""
        if path and not self.holds(path):
            return _MISSING
        hints = typing.get_type_hints(made)
        columns = {}
        for field in dataclasses.fields(made):
            if not field.init:
                continue
            child = _child(path, field.name)
            column = self.column(hints[field.name], child, count)
            if column is not _MISSING:
                columns[field.name] = column
            elif (
                field.default is dataclasses.MISSING
                and field.default_factory is dataclasses.MISSING
            ):
                raise ReplayError(
                    f"{self.path} has no {child!r}, which a frame needs (the field has no "
                    "default): the replay was saved before the frame had it"
                )
        if all(isinstance(column, _Same) for column in columns.values()):
            return _Same(made(**{name: column.value for name, column in columns.items()}))
        rows = {name: _each(column, count) for name, column in columns.items()}
        return [made(**{name: row[index] for name, row in rows.items()}) for index in range(count)]


def _meta(path, arrays) -> dict:
    """The meta entry of an open file, checked: a replay, of a format this build reads."""
    if META not in arrays.files:
        raise ReplayError(f"{path} is not a replay: it has no {META!r} entry")
    try:
        meta = json.loads(str(arrays[META][()]))
    except ValueError as error:
        raise ReplayError(f"{path} is not a replay: its {META!r} entry does not read") from error
    if not isinstance(meta, dict) or type(meta.get("format")) is not int:
        raise ReplayError(f"{path} is not a replay: its {META!r} entry names no format")
    if meta["format"] > FORMAT:
        raise ReplayError(
            f"{path} is replay format {meta['format']}, written by a newer build: "
            f"this one reads up to format {FORMAT}"
        )
    if type(meta.get("ticks")) is not int or meta["ticks"] < 0:
        raise ReplayError(f"{path}: its {META!r} entry names no tick count")
    if not isinstance(meta.get("layout"), dict):
        raise ReplayError(f"{path}: its {META!r} entry names no layout")
    return meta


@contextlib.contextmanager
def _opened(path):
    """The arrays of a replay file while it is read (no pickle); fails saying that the file
    is not there, is not a replay or is damaged."""
    try:
        file = open(path, "rb")
    except FileNotFoundError as error:
        raise ReplayError(f"no replay {path}") from error
    except OSError as error:
        raise ReplayError(f"{path} cannot be read: {error}") from error
    with file:
        try:
            arrays = np.load(file, allow_pickle=False)
        except (ValueError, EOFError, zipfile.BadZipFile) as error:
            raise ReplayError(f"{path} is not a replay: {error}") from error
        if not isinstance(arrays, np.lib.npyio.NpzFile):
            raise ReplayError(f"{path} is not a replay: it holds one array")
        with arrays:
            try:
                yield arrays
            except (zipfile.BadZipFile, zlib.error, EOFError) as error:
                raise ReplayError(f"{path} is damaged: {error}") from error


def read_meta(path: str | pathlib.Path) -> dict:
    """A replay file's `meta` alone (its arrays are not read); fails as `load` does."""
    with _opened(path) as arrays:
        return _meta(path, arrays)


def load(
    path: str | pathlib.Path, frame: type = Snapshot
) -> tuple[list[Snapshot], MatchSettings, dict]:
    """A replay file's frames, its match's settings and its `meta`. Fails (`ReplayError`)
    saying what is wrong: not a replay, a newer format, a frame field the file lacks that
    has no default, settings no match takes. `frame`: the frames' class (the game's)."""
    with _opened(path) as arrays:
        meta = _meta(path, arrays)
        count = meta["ticks"] + 1
        frames = _each(_File(path, arrays, meta["layout"]).column(frame, "", count), count)
    try:
        settings = settings_from_json(meta["settings"])
    except (ValueError, KeyError, TypeError) as error:
        raise ReplayError(f"{path}: its match settings do not read: {error}") from error
    return frames, settings, meta


def started(meta: dict) -> datetime.datetime:
    """When a replay's match was dealt (UTC), from its meta."""
    try:
        moment = datetime.datetime.fromisoformat(meta["started"])
    except (KeyError, TypeError, ValueError) as error:
        raise ReplayError(f"a replay's start time does not read: {error}") from error
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=datetime.UTC)


# The directory -----------------------------------------------------------------------------


def name(settings: MatchSettings, started: datetime.datetime) -> str:
    """A replay's file name without the suffix: the match's start (local time), its team
    sizes, each team's agent and its seed."""
    sides = [UNSAFE.sub("-", side_name(spec)).strip("-") or "agent" for spec in settings.agents]
    first, second = settings.ships_per_team
    stamp = started.astimezone().strftime(STAMP)
    return f"{stamp}-{first}v{second}-{sides[0]}-vs-{sides[1]}-seed{settings.seed}"


@dataclasses.dataclass(frozen=True)
class Entry:
    """A saved replay in a listing: its file, its name (the file's, without the suffix), the
    file's size in bytes, the match's length in ticks and in seconds, when it was dealt (UTC)
    and whether the window recorded it by itself."""

    path: pathlib.Path
    name: str
    size: int
    ticks: int
    seconds: float
    started: datetime.datetime
    automatic: bool


def entry(path: str | pathlib.Path) -> Entry:
    """A replay file's listing entry (its meta is read, its frames are not); fails as `load`
    does."""
    path = pathlib.Path(path)
    meta = read_meta(path)
    try:
        seconds = meta["ticks"] * float(meta["tick_length"])
        size = path.stat().st_size
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise ReplayError(f"{path}: its {META!r} entry does not read: {error}") from error
    return Entry(
        path, path.stem, size, meta["ticks"], seconds, started(meta), bool(meta.get("automatic"))
    )


class Replays:
    """The saved replays of one directory (`DIRECTORY`, the user's, when none is given)."""

    def __init__(self, directory: str | pathlib.Path | None = None) -> None:
        self.directory = pathlib.Path(DIRECTORY if directory is None else directory)

    def _files(self) -> list[pathlib.Path]:
        if not self.directory.is_dir():
            return []
        return sorted(self.directory.glob(f"*{SUFFIX}"))

    def entries(self) -> list[Entry]:
        """The replays, newest first (by the match's start, then by name). A file that does
        not read is left out (`problems` names it)."""
        found = []
        for path in self._files():
            try:
                found.append(entry(path))
            except ReplayError:
                continue
        return sorted(found, key=lambda item: (item.started, item.name), reverse=True)

    def problems(self) -> list[str]:
        """Why each file here that does not read does not."""
        found = []
        for path in self._files():
            try:
                entry(path)
            except ReplayError as error:
                found.append(str(error))
        return found

    def new_path(self, settings: MatchSettings, started: datetime.datetime) -> pathlib.Path:
        """Where a new replay of this match goes: `name`, with -2, -3, ... when a file of
        that name is there already (the same match saved again)."""
        stem = name(settings, started)
        path, copy = self.directory / f"{stem}{SUFFIX}", 1
        while path.exists():
            copy += 1
            path = self.directory / f"{stem}-{copy}{SUFFIX}"
        return path

    def save(
        self,
        frames: list[Snapshot],
        settings: MatchSettings,
        started: datetime.datetime | None = None,
        automatic: bool = False,
        keep: int = KEEP,
    ) -> pathlib.Path:
        """Save a match here under a new name (`save`, `new_path`); an automatic recording
        then prunes the automatic ones to the newest `keep`."""
        started = datetime.datetime.now(datetime.UTC) if started is None else started
        path = save(self.new_path(settings, started), frames, settings, started, automatic)
        if automatic:
            self.prune(keep)
        return path

    def delete(self, name: str) -> None:
        """Delete the replay of this name (its file's, without the suffix)."""
        path = self.directory / f"{name}{SUFFIX}"
        if pathlib.Path(name).name != name or not path.is_file():
            raise ValueError(f"no replay {name!r} in {self.directory}")
        path.unlink()

    def prune(self, keep: int = KEEP) -> list[pathlib.Path]:
        """Delete all but the newest `keep` automatic recordings (a replay saved by hand is
        never pruned); returns the files deleted."""
        stale = [item.path for item in self.entries() if item.automatic][max(keep, 0) :]
        for path in stale:
            path.unlink()
        return stale
