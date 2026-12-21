"""The local training runs a network side can be picked from.

The runs are the folders of `runs/` in the data directory beside the checkout
(`lean.tool.hf_backup.DATA`, whose backup takes every folder of `runs/` as a run), and a
run's network is its latest checkpoint as the trainer finds it for a resume
(`lean.train.latest_checkpoint`: the newest file of the run's `checkpoints/`, RL after BC).

`local_runs` reads directory names and one file time per run, and opens no checkpoint: it is
cheap enough to call each time a dropdown opens. A run with no checkpoint yet is left out.
Runs kept elsewhere (the folders pulled from rented machines under `remote/`) are not
listed: their spec is typed.
"""

import dataclasses
import pathlib

from lean.tool import hf_backup
from lean.train import latest_checkpoint

DIRECTORY = hf_backup.DATA / "runs"
SPEC_SEPARATOR = ":"  # between a `net:` spec's parts (lean.eval.store.network_agents)


@dataclasses.dataclass(frozen=True)
class Run:
    """One local run: its folder's name, its latest checkpoint and when that was written
    (seconds since the epoch, the file's modification time)."""

    name: str
    checkpoint: pathlib.Path
    written: float

    @property
    def spec(self) -> str:
        """The `net:` spec of the run's latest checkpoint, with the default weights kind."""
        return f"net:{self.checkpoint}"


def local_runs(directory: pathlib.Path | str = DIRECTORY) -> list[Run]:
    """The runs of `directory`, the one written last first (then by name). None when the
    directory is not there or cannot be read. Left out: a folder without a checkpoint, and
    one whose path a spec cannot hold (it has the spec's separator in it)."""
    directory = pathlib.Path(directory)
    try:
        folders = sorted(path for path in directory.iterdir() if path.is_dir())
    except OSError:
        return []
    found = []
    for folder in folders:
        try:
            checkpoint = latest_checkpoint(folder)
            written = checkpoint.stat().st_mtime
        except OSError:  # no checkpoint in it, or one that went while it was listed
            continue
        if SPEC_SEPARATOR not in str(checkpoint):
            found.append(Run(folder.name, checkpoint, written))
    return sorted(found, key=lambda run: (-run.written, run.name))
