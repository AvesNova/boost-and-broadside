"""The menu's Replays page without a frame (its logic on a stand-in session, the replays in a
temporary directory), and the command line's replay flags."""

import dataclasses
import datetime

import pytest

from lean.view import replays
from lean.view.match import Match, MatchSettings

pytest.importorskip("imgui_bundle")
pytest.importorskip("moderngl")
tyro = pytest.importorskip("tyro")

from lean.view.play.app import Options  # noqa: E402
from lean.view.play.interface import replay_list  # noqa: E402
from lean.view.play.interface.replay_list import ReplayList  # noqa: E402

SETTINGS = MatchSettings((1, 1), 0, game={"field_count": 0})
STARTED = datetime.datetime(2026, 3, 4, 5, 6, 7, tzinfo=datetime.UTC)


class StandIn:
    """What the page uses of a session: the replays, `open_replay` (which records the file,
    or refuses it with a notice) and the notice."""

    def __init__(self, store: replays.Replays, refuses: str = "") -> None:
        self.replays, self.refuses = store, refuses
        self.notice = ""
        self.opened = []

    def open_replay(self, path) -> bool:
        if self.refuses:
            self.notice = self.refuses
            return False
        self.opened.append(path)
        return True


@pytest.fixture(scope="module")
def frames() -> list:
    match = Match(SETTINGS)
    return [match.frame()] + [match.step() for _ in range(3)]


def page(tmp_path, frames, count: int = 3, refuses: str = "") -> tuple[ReplayList, list]:
    """The page opened on `count` replays, and their files, oldest first."""
    store = replays.Replays(tmp_path)
    paths = [
        store.save(frames, SETTINGS, STARTED + datetime.timedelta(minutes=minute))
        for minute in range(count)
    ]
    listing = ReplayList(StandIn(store, refuses))
    listing.open()
    return listing, paths


def test_the_page_opens_on_the_newest_replay_and_lists_them_newest_first(tmp_path, frames):
    listing, paths = page(tmp_path, frames)
    assert [entry.path for entry in listing.entries] == paths[::-1]
    assert listing.chosen == paths[-1].stem and listing.chosen_entry.path == paths[-1]
    assert listing.message == ""


def test_open_plays_the_chosen_replay_and_says_why_one_does_not_open(tmp_path, frames):
    listing, paths = page(tmp_path, frames)
    listing.choose(paths[0].stem)
    assert listing.play() and listing.session.opened == [paths[0]]
    refusing, _ = page(tmp_path / "other", frames, refuses="it does not read")
    assert not refusing.play() and refusing.message == "it does not read"
    assert refusing.session.opened == []


def test_delete_removes_the_chosen_file_and_chooses_the_next(tmp_path, frames):
    listing, paths = page(tmp_path, frames)
    listing.choose(paths[1].stem)
    listing.delete()
    assert not paths[1].exists() and paths[0].is_file() and paths[2].is_file()
    assert [entry.path for entry in listing.entries] == [paths[2], paths[0]]
    assert listing.chosen == paths[0].stem  # the one that was after it
    assert paths[1].stem in listing.message
    listing.delete()
    listing.delete()
    assert listing.entries == [] and listing.chosen is None
    listing.delete()  # nothing chosen: nothing happens
    assert not listing.play() and listing.message


def test_an_empty_directory_and_a_file_that_does_not_read_show_in_the_page(tmp_path, frames):
    empty = ReplayList(StandIn(replays.Replays(tmp_path / "none")))
    empty.open()
    assert empty.entries == [] and empty.chosen is None and empty.message == ""
    (tmp_path / f"junk{replays.SUFFIX}").write_text("not a replay")
    listing, paths = page(tmp_path, frames, count=1)
    assert [entry.path for entry in listing.entries] == paths
    assert "junk" in listing.message


def test_a_files_size_reads_in_megabytes():
    whole = int(3 * replay_list.BYTES_PER_MEGABYTE)
    assert replay_list.size_text(whole) == "3.0 MB"
    assert replay_list.size_text(whole // 2) == "1.5 MB"


# The flags ---------------------------------------------------------------------------------


def parsed(*arguments: str) -> Options:
    return tyro.cli(Options, args=list(arguments))


def test_no_flag_starts_a_match_keeps_replays_in_the_users_directory_and_records_none():
    options = parsed()
    assert options.replay is None and options.replays is None and not options.record
    assert replays.Replays(options.replays).directory == replays.DIRECTORY


def test_the_replay_flags_name_a_file_to_open_a_directory_and_recording(tmp_path):
    file, directory = tmp_path / "match.npz", tmp_path / "kept"
    options = parsed("--replay", str(file), "--replays", str(directory), "--record")
    assert (options.replay, options.replays, options.record) == (file, directory, True)
    assert replays.Replays(options.replays).directory == directory
    assert parsed("--replays", str(directory)).replay is None
    offscreen = parsed("--replay", str(file), "--offscreen", str(tmp_path), "--frames", "3")
    assert dataclasses.replace(offscreen, replay=None, offscreen=None, frames=Options().frames) == (
        Options()
    )
