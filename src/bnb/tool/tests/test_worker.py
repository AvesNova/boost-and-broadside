"""The solver process (bnb.tool.worker): its "ready" message, a solve against the same solve
in this process, a measure, a hit test, a saved document, and the newest request winning.

The file is slow: the process solves the references first (seconds)."""

import multiprocessing
import threading
import time

import numpy as np
import pytest

from bnb.game import card, tuning
from bnb.tool import design, hit_model, units, worker

pytestmark = pytest.mark.slow

KIND = card.TYPE_NAMES[0]
SOLVED_PROFILE = "documents"  # its top speed and climb are solved; the card's own solves nothing
WAIT = 120.0  # seconds a test waits for an answer


def answers(connection, ident, until=("done", "failed", "cancelled")) -> list[dict]:
    """The messages about request `ident`, up to its last one."""
    seen = []
    while not seen or seen[-1]["type"] not in until:
        assert connection.poll(WAIT), f"no answer to request {ident} in {WAIT} s"
        message = connection.recv()
        if message["id"] == ident:
            seen.append(message)
    return seen


@pytest.fixture(scope="module")
def solver():
    """A running solver process: its connection and its "ready" message."""
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    process = context.Process(target=worker.serve, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    assert ours.poll(WAIT)
    yield ours, ours.recv()
    ours.close()
    process.join(10.0)
    assert not process.is_alive()  # it ends when the connection closes
    process.close()


def test_ready_carries_the_design_inputs_per_profile_the_profiles_and_the_units(solver):
    _, ready = solver
    assert ready["type"] == "ready" and ready["time_factor"] == tuning.TIME_FACTOR
    assert set(ready["presets"]) == set(card.TYPE_NAMES)
    assert ready["profiles"] == design.profiles() and list(ready["profiles"]) == list(
        tuning.PROFILES
    )
    own = ready["presets"][KIND]
    assert own["profile"] == tuning.REAL_AIRCRAFT[KIND].profile
    for name, profile in tuning.PROFILES.items():
        rows = own["profiles"][name]
        assert [row["name"] for row in rows] == [spec.name for spec in profile.inputs]
        assert all(row["low"] <= row["value"] <= row["high"] for row in rows)
        assert ready["versions"][name] == tuning.inputs_version(profile.inputs)
    assert ready["units"]["order"] == units.SYSTEMS
    assert ready["units"]["systems"] == units.descriptors()


def test_a_moved_input_is_solved_to_the_row_the_solve_gives_in_this_process(solver, monkeypatch):
    monkeypatch.setattr(design, "_SOLVED", {})  # other tests' solves would warm this one's start
    monkeypatch.setattr(design, "_WARM", {})
    connection, ready = solver
    reference = {
        row["name"]: row["value"] for row in ready["presets"][KIND]["profiles"][SOLVED_PROFILE]
    }
    values = {"best_climb": 1.03 * reference["best_climb"]}
    connection.send(dict(id=1, type=KIND, profile=SOLVED_PROFILE, values=values))
    *progress, done = answers(connection, 1)
    assert done["type"] == "done" and progress
    assert all(message["type"] == "progress" for message in progress)
    assert progress[-1]["error"] <= progress[-1]["tolerance"] < progress[0]["error"]
    here = design.solve(KIND, values, profile=SOLVED_PROFILE)
    assert set(done["row"]) == set(card.CARD_FIELDS)
    for name, value in here.row.items():
        assert done["row"][name] == pytest.approx(value, rel=1e-9), name
    assert done["flies"]["best_climb"] == pytest.approx(values["best_climb"], rel=2e-5)
    assert done["solve"]["iterations"] == here.iterations > 0
    assert isinstance(done["warnings"], list)


def test_a_row_is_measured_back_to_the_design_it_flies(solver):
    connection, ready = solver
    profile = ready["presets"][KIND]["profile"]
    connection.send(dict(id=2, measure=tuning.row_of(KIND), profile=profile))
    (done,) = answers(connection, 2)
    reference = {row["name"]: row["value"] for row in ready["presets"][KIND]["profiles"][profile]}
    assert done["type"] == "done" and set(done["values"]) == set(reference)
    for name, value in reference.items():
        assert done["values"][name] == pytest.approx(value, rel=1e-6), name
    connection.send(dict(id=3, measure={"max_shield": 1.0}, profile=profile))
    (failed,) = answers(connection, 3)
    assert failed["type"] == "failed" and "fields" in failed["failure"]["message"]


def test_a_saved_document_is_made_and_loaded_as_the_web_tool_does(solver):
    connection, ready = solver
    profile = ready["presets"][KIND]["profile"]
    g_limit = next(
        row for row in ready["presets"][KIND]["profiles"][profile] if row["name"] == "g_limit"
    )
    state = dict(preset=KIND, profile=profile, values={"g_limit": 0.9 * g_limit["value"]})
    connection.send(dict(id=4, record="lighter", state=state))
    (done,) = answers(connection, 4)
    record = done["record"]
    assert record["name"] == "lighter" and record["state"] == state
    assert record["inputs_version"] == ready["versions"][profile]
    assert record["row"]["max_acceleration"] == pytest.approx(0.9 * g_limit["value"] * card.GRAVITY)
    connection.send(dict(id=5, load=record))
    (loaded,) = answers(connection, 5)
    assert loaded["loaded"]["editable"] and loaded["loaded"]["row"] == record["row"]
    connection.send(dict(id=6, load=record | {"inputs_version": "another"}))
    (fixed,) = answers(connection, 6)
    assert not fixed["loaded"]["editable"]
    assert fixed["loaded"]["measured"]["g_limit"] == pytest.approx(0.9 * g_limit["value"])


def test_a_hit_test_is_what_it_measures_in_this_process(solver):
    connection, _ = solver
    row, inputs = tuning.row_of(KIND) | {"hit_radius": 9.0}, {"deflector_turn": 0.4}
    connection.send(dict(id=20, hits=row, inputs=inputs))
    (done,) = answers(connection, 20)
    here = hit_model.measure(row, inputs)
    assert np.array_equal(done["bench"].damage, here.damage) and done["bench"].inputs == here.inputs


def test_a_newer_request_cancels_the_running_solve_and_is_answered(solver):
    connection, ready = solver
    reference = {
        row["name"]: row["value"] for row in ready["presets"][KIND]["profiles"][SOLVED_PROFILE]
    }
    far = {"top_speed": 5.0 * reference["top_speed"]}  # no such ship: the solve runs on
    connection.send(dict(id=7, type=KIND, profile=SOLVED_PROFILE, values=far))
    first = answers(connection, 7, until=("progress", "done", "failed", "cancelled"))
    assert first[-1]["type"] == "progress"
    asked = time.monotonic()
    near = {"best_climb": 1.03 * reference["best_climb"]}
    connection.send(dict(id=8, type=KIND, profile=SOLVED_PROFILE, values=near))
    seen = []
    while not seen or seen[-1]["id"] != 8 or seen[-1]["type"] == "progress":
        assert connection.poll(WAIT)
        seen.append(connection.recv())
        if seen[-1] == dict(type="cancelled", id=7):
            assert time.monotonic() - asked < 2.0  # within an evaluation
    assert dict(type="cancelled", id=7) in seen
    assert seen[-1]["type"] == "done" and seen[-1]["id"] == 8
    assert not any(message["type"] == "done" and message["id"] == 7 for message in seen)


def test_a_design_with_no_solution_fails_naming_the_inputs_not_met(solver):
    connection, ready = solver
    reference = {
        row["name"]: row["value"] for row in ready["presets"][KIND]["profiles"][SOLVED_PROFILE]
    }
    far = {"top_speed": 5.0 * reference["top_speed"]}
    connection.send(dict(id=9, type=KIND, profile=SOLVED_PROFILE, values=far))
    *_, failed = answers(connection, 9)
    failure = failed["failure"]
    assert failed["type"] == "failed" and failure["reason"] in ("stalled", "time", "impossible")
    assert failure["message"] and isinstance(failure["unmet"], list)
    connection.send(dict(id=10, type=KIND, profile=SOLVED_PROFILE, values={"no_such_input": 1.0}))
    (unknown,) = answers(connection, 10)
    assert unknown["type"] == "failed" and "no_such_input" in unknown["failure"]["message"]


class Queued:
    """A connection whose requests all wait already: `recv` hands them out in order and
    fails with EOFError after the last, `send` records."""

    def __init__(self, requests: list[dict]) -> None:
        self.requests, self.sent = list(requests), []

    def recv(self) -> dict:
        if not self.requests:
            raise EOFError
        return self.requests.pop(0)

    def poll(self) -> bool:
        return bool(self.requests)

    def send(self, message: dict) -> None:
        self.sent.append(message)


def test_of_the_requests_that_wait_only_the_newest_solve_is_run(monkeypatch):
    """Without the solver: the loop of `serve` alone, its answers recorded."""
    monkeypatch.setattr(design, "SHUTDOWN", threading.Event())  # serve sets it when it ends
    monkeypatch.setattr(worker, "ready", lambda: dict(type="ready"))
    answered = threading.Event()

    def answer(request, cancel, send):
        send(dict(type="done", id=request["id"]))
        if request["id"] == 4:
            answered.set()

    monkeypatch.setattr(worker, "answer", answer)
    solve = dict(type=KIND, profile=SOLVED_PROFILE, values={})
    waiting = [
        dict(id=1, **solve),
        dict(id=2, measure={}),
        dict(id=3, **solve),
        dict(id=4, **solve),
    ]
    connection = Queued(waiting)
    worker.serve(connection)
    assert answered.wait(10.0) and design.SHUTDOWN.is_set()
    assert connection.sent == [
        dict(type="ready"),
        dict(type="cancelled", id=1),
        dict(type="done", id=2),  # not a solve: short, answered in its turn
        dict(type="cancelled", id=3),
        dict(type="done", id=4),
    ]
