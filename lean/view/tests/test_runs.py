"""The local runs an agent control offers (`lean.view.runs`), on a directory tree whose
folders are the trainer's and the backup's own names. The checkpoint files are empty
stand-ins; which of a run's files is its latest is the trainer's own answer
(`lean.train.latest_checkpoint`)."""

import os

from lean import train
from lean.tool import hf_backup
from lean.view import runs
from lean.view.match import WEIGHTS, checked_agent, side_name

FIRST = 1_000_000_000  # a file time, seconds; each later file is written a second after


def written(run, name: str, at: float):
    """An empty checkpoint file `name` in a run folder's checkpoints directory, written at
    `at`."""
    path = run / train.CHECKPOINTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    os.utime(path, (at, at))
    return path


def data_directory(tmp_path):
    """A data directory with three runs (`old`, written first, with two stages; `new`,
    written last; `middle`), a run without a checkpoint, a run whose checkpoints directory
    is empty, and a loose file. Returns (the data directory, its runs directory)."""
    data = tmp_path / "data"
    directory = data / runs.DIRECTORY.relative_to(hf_backup.DATA)
    written(directory / "old", "bc_1.pt", FIRST)
    written(directory / "old", "rl_1.pt", FIRST + 1)
    written(directory / "old", "bc_2.pt", FIRST + 2)
    written(directory / "middle", "rl_7.pt", FIRST + 4)
    written(directory / "new", "bc_3.pt", FIRST + 5)
    (directory / "empty").mkdir()
    (directory / "started" / train.CHECKPOINTS).mkdir(parents=True)
    (directory / "notes.txt").write_text("not a run")
    return data, directory


def test_the_runs_are_listed_newest_first_each_with_its_latest_checkpoints_spec(tmp_path):
    data, directory = data_directory(tmp_path)
    listed = runs.local_runs(directory)
    assert [run.name for run in listed] == ["new", "middle", "old"]
    backed_up = {source.folder for source in hf_backup.sources(data)}
    assert {run.checkpoint.parents[1] for run in listed} <= backed_up  # the backup's run folders
    for run in listed:
        assert run.checkpoint == train.latest_checkpoint(directory / run.name)
        assert run.written == run.checkpoint.stat().st_mtime
        assert checked_agent(run.spec) == run.spec  # a spec a match takes
        assert run.spec.endswith(str(run.checkpoint))  # no weights kind named: the default
        assert side_name(run.spec) == run.name
    assert not any(run.spec.endswith(kind) for run in listed for kind in WEIGHTS)
    old = next(run for run in listed if run.name == "old")
    assert old.written < max(path.stat().st_mtime for path in old.checkpoint.parent.iterdir())


def test_a_run_written_since_moves_to_the_top_of_the_next_listing(tmp_path):
    _, directory = data_directory(tmp_path)
    newest = max(run.written for run in runs.local_runs(directory))
    written(directory / "old", "rl_9.pt", newest + 1)
    written(directory / "started", "bc_1.pt", newest + 2)
    assert [run.name for run in runs.local_runs(directory)] == ["started", "old", "new", "middle"]


def test_no_runs_directory_or_one_without_runs_lists_none(tmp_path):
    assert runs.local_runs(tmp_path / "absent") == []
    (tmp_path / "bare").mkdir()
    assert runs.local_runs(tmp_path / "bare") == []
    (tmp_path / "file").write_text("")
    assert runs.local_runs(tmp_path / "file") == []
    assert runs.DIRECTORY.parent == hf_backup.DATA  # beside the checkout, with the other data
