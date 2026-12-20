"""The saved designs: named JSON documents in one directory, shared by the web tool's Ships
tab and the live window's Ships panel (lean.view.play.ships_panel), so a design saved in
one opens in the other.

A document is what `lean.tool.design.saved_record` makes (the state, the design-input table's
version and the solved card row) and `lean.tool.design.loaded_record` reads; this module only
keeps the files: `<name>.json` in `Saved.directory`, the name made safe for a file
(`safe_name`). The default directory is `data/tool-presets` beside the repository
(`DIRECTORY`: the repository's parent holds `data/`, as for the runs, the ratings and the
GPU lock), found from the package's place: local files, not in git.
"""

import json
import os
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[2].parent / "data" / "tool-presets"
SUFFIX = ".json"
NAME_LENGTH = 80


def safe_name(name: str) -> str:
    """A name as its file's stem: letters, digits, "-", "_" and "." kept, any other character
    "_", no dot at either end, at most NAME_LENGTH characters ("" for a name with nothing
    to keep)."""
    kept = "".join(c if c.isalnum() or c in "-_." else "_" for c in name.strip())
    return kept.strip(".")[:NAME_LENGTH]


class Saved:
    """The documents of one directory, by name. The directory is made when a document is
    first saved."""

    def __init__(self, directory: Path | str = DIRECTORY) -> None:
        self.directory = Path(directory)

    def path(self, name: str) -> Path:
        """The file of a name; fails for a name with nothing to keep (`safe_name`)."""
        stem = safe_name(name)
        if not stem:
            raise ValueError(f"name {name!r}: letters, digits, '-', '_' or '.'")
        return self.directory / f"{stem}{SUFFIX}"

    def names(self) -> list[str]:
        """Every document's name (its file's stem), sorted; a file that does not read is
        listed too."""
        return sorted(path.stem for path in self.directory.glob(f"*{SUFFIX}"))

    def records(self) -> list[dict]:
        """Every document that reads as a JSON object, in the order of `names`; the files
        that do not are skipped."""
        records = []
        for name in self.names():
            try:
                records.append(self.find(name))
            except OSError, ValueError:
                continue
        return records

    def find(self, name: str) -> dict:
        """The document of a name. Fails with FileNotFoundError when there is none and with
        ValueError when its file is not a JSON object."""
        path = self.path(name)
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            raise ValueError(f"{path}: not a JSON object")
        return record

    def save(self, name: str, record: dict) -> Path:
        """Write a document under a name, over the one that was there (whole or not at all:
        written beside its file and renamed). Returns its file."""
        path = self.path(name)
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        partial.write_text(json.dumps(record, indent=2))
        os.replace(partial, path)
        return path

    def delete(self, name: str) -> None:
        """Delete a name's document; fails with FileNotFoundError when there is none."""
        self.path(name).unlink()
