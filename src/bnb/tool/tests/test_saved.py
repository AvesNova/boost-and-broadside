"""The saved designs' store (bnb.tool.saved): documents by name in one directory, in the
format the web tool and the live window's Ships panel share."""

import json
from pathlib import Path

import pytest

from bnb.game import card, tuning
from bnb.tool import design, saved
from bnb.tool.saved import Saved


def a_record(name: str = "seven") -> dict:
    """A document in the web tool's format (design.saved_record's entries) without a solve:
    the game's own row under its own profile's table."""
    kind = card.TYPE_NAMES[0]
    profile = tuning.REAL_AIRCRAFT[kind].profile
    state = {"preset": kind, "profile": profile, "values": {}, "time_scale": 2.0, "units": "game"}
    return dict(
        name=name,
        saved_at="2026-12-20T12:00:00",
        base_preset=kind,
        state=state,
        profile=profile,
        inputs_version=tuning.inputs_version(tuning.PROFILES[profile].inputs),
        row=tuning.row_of(kind),
    )


def test_the_default_directory_is_the_tool_presets_of_the_data_beside_the_repository():
    """Where the web tool has always kept them (it named the place by its full path on one
    machine): `data/` is beside the checkout, as bnb.experiment.spec's GPU lock says too."""
    from bnb.experiment import spec

    root = Path(design.__file__).resolve().parents[3]
    assert (root / "pyproject.toml").is_file() and (root / "src" / "bnb" / "tool").is_dir()
    assert saved.DIRECTORY == root.parent / "data" / "tool-presets" == Saved().directory
    assert saved.DIRECTORY.parent == spec.default_lock().parent


def test_documents_are_saved_listed_found_and_deleted_by_name(tmp_path):
    store = Saved(tmp_path / "designs")  # made at the first save
    assert store.names() == [] == store.records()
    record = a_record()
    path = store.save("seven", record)
    assert path == tmp_path / "designs" / "seven.json" and json.loads(path.read_text()) == record
    other = a_record("a b/c")
    assert store.save("a b/c", other).name == f"{saved.safe_name('a b/c')}.json"
    assert store.names() == sorted(["seven", saved.safe_name("a b/c")])
    assert store.find("seven") == record and store.find("a b/c") == other
    assert store.records() == [store.find(name) for name in store.names()]
    again = record | {"saved_at": "later"}
    store.save("seven", again)  # over the one that was there
    assert store.find("seven") == again and len(store.names()) == 2
    assert not list(store.directory.glob("*.partial"))
    store.delete("seven")
    assert store.names() == [saved.safe_name("a b/c")]
    for missing in (lambda: store.find("seven"), lambda: store.delete("seven")):
        with pytest.raises(FileNotFoundError):
            missing()
    for refused in (lambda: store.save(" ", record), lambda: store.find("..")):
        with pytest.raises(ValueError, match="name"):
            refused()


def test_files_that_do_not_read_are_named_but_not_listed_as_documents(tmp_path):
    store = Saved(tmp_path)
    store.save("good", a_record("good"))
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "a-list.json").write_text("[1, 2]")
    (tmp_path / "notes.txt").write_text("not a document")
    assert store.names() == ["a-list", "broken", "good"]
    assert [record["name"] for record in store.records()] == ["good"]
    with pytest.raises(ValueError):
        store.find("a-list")


def test_a_record_in_the_web_tools_format_reads_back_as_the_web_tool_loads_it(tmp_path):
    store = Saved(tmp_path)
    record = a_record()
    store.save(record["name"], record)
    loaded = design.loaded_record(store.find(record["name"]))
    assert loaded["editable"] and loaded["row"] == record["row"]
    assert loaded["state"] == record["state"] and loaded["profile"] == record["profile"]
    assert design.loaded_record({"name": "old", "state": record["state"]}) is None  # no row
