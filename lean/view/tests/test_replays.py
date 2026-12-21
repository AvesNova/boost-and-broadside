"""Replays without a game process: a match's frames through a file and back, the file's
layout and meta, what a reader refuses, the settings as JSON, the replay loop against the
playback of the same frames, and the directory of saved replays."""

import dataclasses
import datetime
import json
import re

import numpy as np
import pytest
import torch

from lean.eval import versions
from lean.game import card, core
from lean.view import replays
from lean.view.index_map import build
from lean.view.match import (
    LATER_ENTRIES,
    OWN_TEMPERATURE,
    SCRIPTED,
    SETTINGS_ENTRIES,
    TEMPERATURE_RANGE,
    Match,
    MatchSettings,
    settings_from_json,
    settings_to_json,
    side_name,
)
from lean.view.play.loop import Playback, ReplayLoop
from lean.view.snapshot import Snapshot

SETTINGS = MatchSettings((2, 2), 3)  # the game's own map: with fields
TICKS = 12
NETWORK = "net:RUN/checkpoints/rl.pt:ema"
STARTED = datetime.datetime(2026, 3, 4, 5, 6, 7, tzinfo=datetime.UTC)


@dataclasses.dataclass(frozen=True)
class Guess:
    """A nested value some frames have and others do not."""

    x: np.ndarray
    weight: float


@dataclasses.dataclass(frozen=True)
class Extended(Snapshot):
    """A frame with fields a later build might add: each has a default."""

    guess: Guess | None = None
    note: np.ndarray | None = None
    label: str = "unnamed"


@pytest.fixture(scope="module")
def played() -> tuple[Match, list[Snapshot]]:
    """A match and its first frames: the deal and TICKS ticks."""
    match = Match(SETTINGS)
    return match, [match.frame()] + [match.step() for _ in range(TICKS)]


@pytest.fixture(scope="module")
def frames(played) -> list[Snapshot]:
    return played[1]


def leaves(value, path: str = ""):
    """Every value of a frame that is not a dataclass, with its path ("ships.x")."""
    for field in dataclasses.fields(value):
        inner = getattr(value, field.name)
        name = f"{path}.{field.name}" if path else field.name
        if dataclasses.is_dataclass(inner):
            yield from leaves(inner, name)
        else:
            yield name, inner


def assert_same(first, second, path: str = "frame") -> None:
    """Two frame values are equal in class, type, shape and content, field by field."""
    assert type(first) is type(second), path
    if dataclasses.is_dataclass(first):
        for field in dataclasses.fields(first):
            assert_same(
                getattr(first, field.name), getattr(second, field.name), f"{path}.{field.name}"
            )
    elif isinstance(first, np.ndarray):
        assert first.dtype == second.dtype and first.shape == second.shape, path
        assert np.array_equal(first, second, equal_nan=first.dtype.kind == "f"), path
    else:
        assert first == second, path


def assert_all_same(first: list, second: list) -> None:
    assert len(first) == len(second)
    for tick, (one, other) in enumerate(zip(first, second, strict=True)):
        assert_same(one, other, f"frame {tick}")


def with_events(frames: list[Snapshot], **changes) -> list[Snapshot]:
    """The frames with some ticks' events changed: `changes` maps "tick<N>" to the Events
    fields to replace there."""
    out = list(frames)
    for key, fields in changes.items():
        tick = int(key.removeprefix("tick"))
        events = dataclasses.replace(out[tick].events, **fields)
        out[tick] = dataclasses.replace(out[tick], events=events)
    return out


def ragged_names(frames: list[Snapshot]) -> list[str]:
    """The Events fields that are per collision: empty on a deal."""
    deal = frames[0].events
    return [field.name for field in dataclasses.fields(deal) if len(getattr(deal, field.name)) == 0]


def with_collisions(frames: list[Snapshot], counts: dict[int, int]) -> list[Snapshot]:
    """The frames with `counts[tick]` made-up collisions on each tick named."""
    deal = frames[0].events
    changes = {}
    for tick, count in counts.items():
        changes[f"tick{tick}"] = {
            name: (np.arange(count) + tick).astype(getattr(deal, name).dtype)
            for name in ragged_names(frames)
        }
    return with_events(frames, **changes)


def with_kills(frames: list[Snapshot]) -> tuple[list[Snapshot], list[tuple[int, int, int]]]:
    """The frames with made-up kills, as (tick, ship, killer) (-1: the boundary), and the
    match won by team 0 on the last frame."""
    ships = len(frames[0].ships.x)
    kills = [(4, 1, ships - 1), (4, 2, 0), (9, 0, -1)]
    changes = {}
    for tick in sorted({tick for tick, _, _ in kills}):
        died, killer = np.zeros(ships, bool), np.full(ships, -1, frames[0].events.killer.dtype)
        for when, ship, other in kills:
            if when == tick:
                died[ship], killer[ship] = True, other
        changes[f"tick{tick}"] = {"died": died, "killer": killer}
    out = with_events(frames, **changes)
    out[-1] = dataclasses.replace(out[-1], result=0)
    return out, kills


def rewritten(path, drop: tuple[str, ...] = (), arrays: dict | None = None, **meta_changes):
    """A replay file written again without the arrays `drop` (and their layout entries),
    with `arrays` added and `meta_changes` over its meta."""
    with np.load(path, allow_pickle=False) as file:
        held = {name: file[name] for name in file.files}
    meta = json.loads(str(held.pop(replays.META)[()]))
    for name in drop:
        del held[name]
        del meta["layout"][name]
    meta |= meta_changes
    held |= arrays or {}
    target = path.with_name(f"changed-{path.name}")
    with open(target, "wb") as file:
        np.savez_compressed(file, **held, **{replays.META: np.array(json.dumps(meta))})
    return target


# The file ---------------------------------------------------------------------------------


def test_every_field_of_a_frame_comes_back_from_a_file_as_it_was_saved(frames, tmp_path):
    """Every value the frame's dataclasses hold has an entry in the file, so a field added
    to a frame is saved and compared here without a change."""
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    loaded, settings, meta = replays.load(path)
    assert_all_same(frames, loaded)
    assert settings == SETTINGS
    assert set(meta["layout"]) == {name for name, _ in leaves(frames[0])}
    assert list(tmp_path.iterdir()) == [path]  # nothing left of the partial file


@pytest.mark.slow
def test_a_network_sides_predictions_come_back_from_a_file(tmp_path):
    """A network side's frames carry its heads (arrays of names, a number without a shape,
    parts a scripted side lacks): the file holds them like any other value."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    checkpoint = tmp_path / "net.pt"
    save_checkpoint(checkpoint, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    settings = dataclasses.replace(SETTINGS, agents=(f"net:{checkpoint}:ema", SCRIPTED))
    match = Match(settings)
    frames = [match.frame()] + [match.step() for _ in range(TICKS)]
    sides = frames[-1].predictions
    assert sides.team0.heads is not None and sides.team1.heads is None
    loaded, read, _ = replays.load(replays.save(tmp_path / "match.npz", frames, settings))
    assert_all_same(frames, loaded)
    assert read == settings


def test_a_value_equal_on_every_frame_is_held_once_and_the_others_a_row_per_frame(frames, tmp_path):
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    loaded, _, meta = replays.load(path)
    layout = meta["layout"]
    with np.load(path, allow_pickle=False) as file:
        for name, first in leaves(frames[0]):
            if first is None:  # a part these sides do not have (a scripted side's heads)
                assert all(dict(leaves(frame))[name] is None for frame in frames), name
                assert layout[name] == replays.NONE and name not in file, name
                continue
            column = [np.asarray(dict(leaves(frame))[name]) for frame in frames]
            constant = all(np.array_equal(first, value) for value in column)
            assert layout[name] == (replays.ONCE if constant else replays.EACH), name
            shape = np.shape(first) if constant else (len(frames), *np.shape(first))
            assert file[name].shape == shape, name
    assert {replays.ONCE, replays.EACH} <= set(layout.values())  # this match has both kinds
    assert all(layout[f"fields.{name}"] == replays.ONCE for name, _ in leaves(frames[0].fields))
    assert all(frame.fields is loaded[0].fields for frame in loaded)  # one object, as a match's


def test_arrays_whose_length_differs_between_frames_come_back_frame_by_frame(frames, tmp_path):
    counts = {3: 1, 5: 2, 6: 1}
    collided = with_collisions(frames, counts)
    path = replays.save(tmp_path / "match.npz", collided, SETTINGS)
    loaded, _, meta = replays.load(path)
    assert_all_same(collided, loaded)
    lengths = [counts.get(tick, 0) for tick in range(len(frames))]
    with np.load(path, allow_pickle=False) as file:
        for name in ragged_names(frames):
            assert meta["layout"][f"events.{name}"] == replays.RAGGED
            offsets = file[f"events.{name}{replays.OFFSETS}"]
            assert offsets.shape == (len(frames) + 1,)
            assert list(np.diff(offsets)) == lengths and offsets[0] == 0
            assert len(file[f"events.{name}"]) == sum(lengths)


def test_a_value_that_is_none_on_some_frames_or_on_all_comes_back_none_there(frames, tmp_path):
    extended = [
        Extended(
            **{field.name: getattr(frame, field.name) for field in dataclasses.fields(frame)},
            guess=Guess(frame.ships.x + 1.0, 0.5 * tick) if tick % 3 else None,
            label=f"tick {tick}",
        )
        for tick, frame in enumerate(frames)
    ]
    assert any(frame.guess is None for frame in extended)
    path = replays.save(tmp_path / "match.npz", extended, SETTINGS)
    loaded, _, meta = replays.load(path, frame=Extended)
    assert_all_same(extended, loaded)
    assert meta["layout"]["note"] == replays.NONE
    with np.load(path, allow_pickle=False) as file:
        present = file[f"guess{replays.PRESENT}"]
        assert list(present) == [frame.guess is not None for frame in extended]
        assert len(file["guess.x"]) == present.sum()


def test_a_field_the_file_lacks_takes_its_default(frames, tmp_path):
    """A file written before a frame had a field still reads, the field at its default."""
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    loaded, _, _ = replays.load(path, frame=Extended)
    added = [field for field in dataclasses.fields(Extended) if field.name not in vars(frames[0])]
    assert added
    for old, new in zip(frames, loaded, strict=True):
        assert type(new) is Extended
        assert all(getattr(new, field.name) == field.default for field in added)
        assert_same(old, Snapshot(**{name: getattr(new, name) for name in vars(old)}))


@pytest.mark.parametrize("lacking", ["ships.x", "tick"])
def test_a_field_without_a_default_that_the_file_lacks_is_refused_by_name(
    frames, tmp_path, lacking
):
    path = rewritten(replays.save(tmp_path / "match.npz", frames, SETTINGS), drop=(lacking,))
    with pytest.raises(replays.ReplayError, match=re.escape(repr(lacking))):
        replays.load(path)


def test_a_whole_part_of_a_frame_that_the_file_lacks_is_refused_by_name(frames, tmp_path):
    saved = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    events = tuple(f"events.{name}" for name, _ in leaves(frames[0].events))
    path = rewritten(saved, drop=events)
    with pytest.raises(replays.ReplayError, match=re.escape(repr("events"))):
        replays.load(path)


def test_an_array_no_field_takes_is_ignored(frames, tmp_path):
    saved = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    _, _, meta = replays.load(saved)
    stray = {"ships.mood": np.zeros((len(frames), 4)), "weather": np.ones(3)}
    layout = meta["layout"] | {"ships.mood": replays.EACH, "weather": replays.ONCE}
    loaded, _, _ = replays.load(rewritten(saved, arrays=stray, layout=layout))
    assert_all_same(frames, loaded)


def test_a_file_of_a_newer_format_is_refused_saying_so(frames, tmp_path):
    saved = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    newer = rewritten(saved, format=replays.FORMAT + 1)
    with pytest.raises(replays.ReplayError, match=f"format {replays.FORMAT + 1}.*newer"):
        replays.load(newer)
    with pytest.raises(replays.ReplayError, match="newer"):
        replays.entry(newer)


def test_what_is_not_a_replay_file_is_refused_saying_so(frames, tmp_path):
    noise = tmp_path / "noise.npz"
    noise.write_bytes(bytes(range(256)) * 8)
    text = tmp_path / "text.npz"
    text.write_text(json.dumps(settings_to_json(SETTINGS)))
    arrays = tmp_path / "arrays.npz"
    np.savez(arrays, x=frames[0].ships.x)
    one = tmp_path / "one.npy"
    np.save(one, frames[0].ships.x)
    for path in (noise, text, arrays, one):
        with pytest.raises(replays.ReplayError, match=f"{re.escape(str(path))} is not a replay"):
            replays.load(path)
    missing = tmp_path / "missing.npz"
    with pytest.raises(replays.ReplayError, match=re.escape(str(missing))):
        replays.load(missing)
    saved = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    cut = tmp_path / "cut.npz"
    cut.write_bytes(saved.read_bytes()[: saved.stat().st_size // 2])
    with pytest.raises(replays.ReplayError, match=re.escape(str(cut))):
        replays.load(cut)


def test_settings_no_match_takes_are_refused_saying_why(frames, tmp_path):
    saved = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    settings = settings_to_json(SETTINGS) | {"agents": ["imugi", SCRIPTED]}
    with pytest.raises(replays.ReplayError, match="imugi"):
        replays.load(rewritten(saved, settings=settings))


def test_a_save_that_fails_leaves_the_file_that_was_there_and_no_partial_one(
    frames, tmp_path, monkeypatch
):
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    before = path.read_bytes()

    def fails(file, **arrays):
        file.write(b"half a file")
        raise OSError("the disk is full")

    monkeypatch.setattr(np, "savez_compressed", fails)
    with pytest.raises(OSError, match="disk is full"):
        replays.save(path, frames[:3], SETTINGS)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_a_frame_value_that_is_no_array_number_or_text_is_refused_by_name(frames, tmp_path):
    odd = [Extended(**vars(frame), note=np.array([object()], dtype=object)) for frame in frames[:2]]
    with pytest.raises(ValueError, match="note"):
        replays.save(tmp_path / "match.npz", odd, SETTINGS)
    with pytest.raises(ValueError):
        replays.save(tmp_path / "match.npz", [], SETTINGS)
    assert list(tmp_path.iterdir()) == []


def test_the_meta_names_the_match_its_length_its_start_and_what_played_it(frames, tmp_path):
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS, started=STARTED)
    _, _, meta = replays.load(path)
    assert meta == replays.read_meta(path)
    assert meta["format"] == replays.FORMAT
    assert meta["settings"] == settings_to_json(SETTINGS)
    assert meta["ticks"] == len(frames) - 1 == frames[-1].tick
    assert meta["tick_length"] == frames[0].tick_length == SETTINGS.game_config().tick_length
    assert replays.started(meta) == STARTED
    assert datetime.datetime.fromisoformat(meta["started"]).utcoffset() == datetime.timedelta(0)
    assert meta["automatic"] is False
    hashes = versions.current_hashes()
    assert meta["versions"] == {
        "game": versions.GAME_VERSION,
        "inference": versions.INFERENCE_VERSION,
        "game_hash": hashes["game"],
        "inference_hash": hashes["inference"],
        "torch": torch.__version__,
    }
    before = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    unstamped = replays.save(tmp_path / "now.npz", frames, SETTINGS, automatic=True)
    meta = replays.read_meta(unstamped)
    assert meta["automatic"] is True
    assert before <= replays.started(meta) <= datetime.datetime.now(datetime.UTC)


def test_the_index_grid_is_not_saved_and_builds_again_from_the_first_frame(played, tmp_path):
    match, frames = played
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS)
    loaded, _, _ = replays.load(path)
    grid = build(loaded[0].fields, loaded[0].arena_radius)
    assert match.index.values.any()  # the match has fields
    assert np.array_equal(grid.values, match.index.values)
    assert (grid.origin, grid.texel, grid.size) == (
        match.index.origin,
        match.index.texel,
        match.index.size,
    )
    with np.load(path, allow_pickle=False) as file:
        assert all(file[name].size < grid.values.size for name in file.files)


# The settings as JSON ------------------------------------------------------------------------


def a_match() -> MatchSettings:
    """A match that differs from the game's own in its fleets, its seed, a side (a
    network), and a float, a switch and the lineup of the map."""
    own = core.GameConfig()
    game = {
        "arena_radius": 1.5 * own.arena_radius,
        "fog_tracking": not own.fog_tracking,
        "lineup": (card.TYPE_NAMES[0],) * 3,
    }
    return MatchSettings((2, 3), 7, (NETWORK, SCRIPTED), game)


def test_a_matchs_settings_come_back_from_json_with_a_map_setting_and_a_network_side(
    frames, tmp_path
):
    settings = a_match()
    data = settings_to_json(settings)
    assert set(data) == set(SETTINGS_ENTRIES) | set(LATER_ENTRIES)
    assert settings_from_json(json.loads(json.dumps(data))) == settings
    assert settings_from_json(settings_to_json(MatchSettings())) == MatchSettings()
    path = replays.save(tmp_path / "match.npz", frames, settings)  # and through a file
    assert replays.load(path)[1] == settings


def test_a_description_with_temperatures_comes_back_from_json_and_a_replays_meta(frames, tmp_path):
    """Each team's sampling temperature goes where the description goes; a file written
    before it holds the policies' own, and a scripted side holds no other."""
    greedy, hottest = TEMPERATURE_RANGE
    both = dataclasses.replace(a_match(), agents=(NETWORK, NETWORK))
    settings = dataclasses.replace(both, temperatures=(greedy, hottest))
    assert settings.temperatures == (greedy, hottest) != MatchSettings().temperatures
    data = json.loads(json.dumps(settings_to_json(settings)))
    assert settings_from_json(data) == settings
    path = replays.save(tmp_path / "match.npz", frames, settings)
    assert replays.load(path)[1] == settings
    before = {name: value for name, value in data.items() if name != "temperatures"}
    older = rewritten(path, settings=before, format=replays.FORMAT - 1)
    assert replays.load(older)[1] == both  # an older replay: the policies' own distributions
    assert both.temperatures == (OWN_TEMPERATURE, OWN_TEMPERATURE)
    scripted = dataclasses.replace(settings, agents=(NETWORK, SCRIPTED))
    assert scripted.temperatures == (greedy, OWN_TEMPERATURE)  # a scripted side has none
    for refused in ((greedy,), (hottest + 1.0, greedy), (greedy - 1.0, greedy), ("1", greedy)):
        with pytest.raises(ValueError, match="temperature"):
            dataclasses.replace(both, temperatures=refused)
        with pytest.raises(ValueError, match="temperature"):
            settings_from_json(data | {"temperatures": list(refused)})


def test_settings_json_no_match_takes_is_refused_saying_what_is_wrong():
    data = settings_to_json(a_match())
    with pytest.raises(ValueError, match="mode"):
        settings_from_json(data | {"mode": "frontline"})
    for name in SETTINGS_ENTRIES:
        with pytest.raises(ValueError, match=name):
            settings_from_json({key: value for key, value in data.items() if key != name})
    with pytest.raises(ValueError, match="seed"):
        settings_from_json(data | {"seed": "seven"})
    with pytest.raises(ValueError, match="no_such_setting"):
        settings_from_json(data | {"game": {"no_such_setting": 1}})
    with pytest.raises(ValueError):
        settings_from_json(data | {"agents": [NETWORK]})
    with pytest.raises(ValueError):
        settings_from_json([data])


# The loops ---------------------------------------------------------------------------------


def counts(kills: list[tuple[int, int, int]], ships: int, tick: int) -> tuple[list, list]:
    """Each ship's kills and deaths up to a tick."""
    scored, died = [0] * ships, [0] * ships
    for when, ship, other in kills:
        if when <= tick:
            died[ship] += 1
            if other >= 0:
                scored[other] += 1
    return scored, died


def test_a_replay_loop_seeks_counts_and_marks_as_the_playback_of_the_same_frames(played, tmp_path):
    match, frames = played
    frames, kills = with_kills(frames)
    last, ships = len(frames) - 1, len(frames[0].ships.x)
    path = replays.save(tmp_path / "match.npz", frames, SETTINGS, started=STARTED)
    loaded, settings, meta = replays.load(path)
    live = Playback(SETTINGS, frames, match.index)
    replay = ReplayLoop(loaded, settings, replays.started(meta))
    assert replay.replaying and not live.replaying
    assert replay.finished and not live.finished
    assert replay.pilot is None and replay.awaiting == 0 and replay.answers == []
    assert replay.settings == SETTINGS and replay.started == STARTED
    assert replay.tick_length == frames[0].tick_length
    assert np.array_equal(replay.index.values, match.index.values)
    assert replay.replay.last == live.replay.last == last
    assert replay.markers() == live.markers()
    marked = [(event.tick, event.ship, event.other) for event in replay.markers()[:-1]]
    assert marked == kills and replay.markers()[-1].kind == "end"
    for tick in (last, 0, kills[0][0], kills[0][0] - 1, kills[-1][0], last + 5, -3):
        for loop in (live, replay):
            loop.seek(tick)
        shown = min(max(tick, 0), last)
        assert replay.position == live.position == shown
        assert (list(replay.kills), list(replay.deaths)) == counts(kills, ships, shown)
        assert (list(live.kills), list(live.deaths)) == counts(kills, ships, shown)
        assert_same(replay.frame(), live.frame())
    for loop in (live, replay):
        loop.seek(0)
    for tick in range(1, last + 1):
        assert live.step() and replay.step()
        assert replay.position == live.position == tick and replay.ticks == live.ticks
        assert (list(replay.kills), list(replay.deaths)) == counts(kills, ships, tick)
        assert list(replay.kills) == list(live.kills)
    assert not replay.step() and replay.paused  # whole from the start: it pauses at its end
    assert not live.step() and not live.paused  # a playback that may still get frames holds


def test_nothing_feeds_a_replay_loop_and_closing_it_does_nothing(frames, tmp_path):
    loaded, settings, _ = replays.load(replays.save(tmp_path / "match.npz", frames, SETTINGS))
    replay = ReplayLoop(loaded, settings)
    held = list(replay.frames)
    replay.receive()
    replay.receive(block=True)  # returns: there is nothing to wait for
    replay.close()
    assert replay.frames == held and replay.finished and replay.failure is None
    assert replay.advance(replay.tick_length) == 1 and replay.position == 1  # it still plays


# The directory -----------------------------------------------------------------------------


def test_a_replays_name_is_its_start_its_sizes_its_sides_and_its_seed():
    settings = a_match()
    stamp = STARTED.astimezone().strftime(replays.STAMP)
    sides = [side_name(spec) for spec in settings.agents]
    first, second = settings.ships_per_team
    name = replays.name(settings, STARTED)
    assert name == f"{stamp}-{first}v{second}-{sides[0]}-vs-{sides[1]}-seed{settings.seed}"
    assert re.fullmatch(r"\d{8}-\d{6}-.*", name)
    spaced = dataclasses.replace(settings, agents=("net:my run/checkpoints/rl.pt", SCRIPTED))
    assert " " in side_name(spaced.agents[0])
    assert re.fullmatch(r"[A-Za-z0-9._=,+-]+", replays.name(spaced, STARTED))


def test_the_same_match_saved_again_keeps_both_files(frames, tmp_path):
    store = replays.Replays(tmp_path / "replays")  # made by the first save
    first = store.save(frames[:3], SETTINGS, STARTED)
    second = store.save(frames, SETTINGS, STARTED)
    third = store.save(frames, SETTINGS, STARTED)
    stem = replays.name(SETTINGS, STARTED)
    assert first == store.directory / f"{stem}{replays.SUFFIX}"
    assert [path.stem for path in (second, third)] == [f"{stem}-2", f"{stem}-3"]
    assert len(replays.load(first)[0]) == 3 and len(replays.load(second)[0]) == len(frames)


def test_the_listing_is_newest_first_with_each_files_size_and_length(frames, tmp_path):
    store = replays.Replays(tmp_path)
    assert store.entries() == [] and replays.Replays(tmp_path / "none").entries() == []
    hours = (2, 0, 3, 1)  # saved out of order
    paths = {
        hour: store.save(frames[: 2 + hour], SETTINGS, STARTED + datetime.timedelta(hours=hour))
        for hour in hours
    }
    (tmp_path / f"junk{replays.SUFFIX}").write_text("not a replay")
    (tmp_path / f"half{replays.SUFFIX}{replays.PARTIAL}").write_text("a save that stopped")
    entries = store.entries()
    assert [entry.path for entry in entries] == [paths[hour] for hour in sorted(hours)[::-1]]
    for entry, hour in zip(entries, sorted(hours)[::-1], strict=True):
        assert entry.name == paths[hour].stem
        assert entry.size == paths[hour].stat().st_size > 0
        assert entry.ticks == 1 + hour
        assert entry.seconds == pytest.approx(entry.ticks * frames[0].tick_length)
        assert entry.started == STARTED + datetime.timedelta(hours=hour)
        assert not entry.automatic
    (problem,) = store.problems()
    assert "junk" in problem and "not a replay" in problem


def test_a_replay_is_deleted_by_name_and_a_name_that_is_not_there_is_refused(frames, tmp_path):
    store = replays.Replays(tmp_path)
    kept = store.save(frames[:2], SETTINGS, STARTED)
    gone = store.save(frames[:3], SETTINGS, STARTED + datetime.timedelta(minutes=1))
    store.delete(gone.stem)
    assert [entry.path for entry in store.entries()] == [kept]
    for name in (gone.stem, "no-such-replay", f"../{tmp_path.name}/{kept.stem}"):
        with pytest.raises(ValueError, match="no replay"):
            store.delete(name)
    assert kept.is_file()


def test_pruning_keeps_the_newest_automatic_recordings_and_every_replay_saved_by_hand(
    frames, tmp_path
):
    store, keep = replays.Replays(tmp_path), 2

    def at(minute: int) -> datetime.datetime:
        return STARTED + datetime.timedelta(minutes=minute)

    by_hand = [store.save(frames[:2], SETTINGS, at(minute)) for minute in (0, 1)]
    recorded = [
        store.save(frames[:2], SETTINGS, at(minute), automatic=True, keep=keep)
        for minute in (2, 3, 4, 5)
    ]
    left = {entry.path for entry in store.entries()}
    assert left == {*by_hand, *recorded[-keep:]}  # the oldest files of all are the hand-saved
    assert [entry.automatic for entry in store.entries()] == [True] * keep + [False] * 2
    assert store.prune(keep) == [] and store.prune(1) == [recorded[-2]]
    assert store.prune(0) == [recorded[-1]]
    assert {entry.path for entry in store.entries()} == set(by_hand)
