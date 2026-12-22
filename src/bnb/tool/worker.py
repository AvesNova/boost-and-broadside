"""The design solver as a process of its own: `serve(connection)`, for a front end that must
not block on a solve or share the process's ship card (the live window's Ships panel,
bnb.view.play.ships_panel; the web tool's server solves in its own threads instead).

A solve takes seconds and swaps the process-global card while it measures
(bnb.game.tuning.performance), so it runs neither in a window's process nor beside a match.
The process computes nothing itself: every answer is bnb.tool.design's.

Messages are dicts over a `multiprocessing` connection. Sent once, when the design inputs
are known (the first references are solved then, which takes seconds):

    {"type": "ready", "presets", "profiles", "versions", "rows", "units", "time_factor"}
        presets: per ship type its own profile and, per profile, its design inputs
        (design.presets); profiles: the profiles' labels (design.profiles); versions: each
        profile's table version (tuning.inputs_version); rows: the game's own card row per
        ship type; units: bnb.tool.units' systems (descriptors, names, kinds, order);
        time_factor: the game's.

Requests (each with an "id" the answers repeat):

    {"id", "type", "profile", "values"[, "units"]}
        Solve the design of ship type `type` under `profile` with the inputs `values`
        (game units; the ones at their reference are not moved).
    {"id", "measure": row, "profile"}
        The design a card row flies under `profile` (tuning.design_of).
    {"id", "hits": row, "inputs"}
        How hard a card row is to hit and kill (hit_model.measure), with `inputs`
        (core.HIT_MODEL names) on top.
    {"id", "record": name, "state"}
        The document a saved design stores (design.saved_record), for bnb.tool.saved.
    {"id", "load": document}
        A saved document as a front end loads it (design.loaded_record; None for one
        without a row).

Answers:

    {"type": "progress", "id", "iteration", "error", "residuals", "step", "elapsed",
     "tolerance"}                       one per iteration of a solve
    {"type": "done", "id", ...}         a solve: "row", "flies", "warnings", "solve",
                                        "implied" (design.ship); a measure: "values"; a
                                        record: "record"; a load: "loaded"; a hits:
                                        "bench" (hit_model.Bench)
    {"type": "failed", "id", "failure"} failure: {"reason", "message", "unmet", "nearest"}
                                        (design.failure_report for a solve that stopped
                                        early; the error's text otherwise)
    {"type": "cancelled", "id"}         a newer request arrived while this one was solved

One request is answered at a time and the newest wins: a request that arrives while a solve or
a hits runs cancels it (within one evaluation, as the web tool's solve socket does) and is
answered next; of several solves that wait, only the newest is run (the others are
"cancelled"). The process ends when the connection closes.
"""

import datetime
import threading

FAILED_AT_START = None  # the id of the "failed" sent when the design inputs do not load


def ready() -> dict:
    """The "ready" message: what a front end builds its rows, combos and units from."""
    from bnb.game import tuning

    from . import design, units

    return dict(
        type="ready",
        presets=design.presets(),
        profiles=design.profiles(),
        versions={
            name: tuning.inputs_version(profile.inputs) for name, profile in tuning.PROFILES.items()
        },
        rows={name: dict(row) for name, row in design.PRESET_ROWS.items()},
        units=dict(
            systems=units.descriptors(),
            names=units.NAMES,
            kinds=list(units.KINDS),
            order=units.SYSTEMS,
        ),
        time_factor=tuning.TIME_FACTOR,
    )


def answer(request: dict, cancel: threading.Event, send) -> None:
    """Answer one request through `send` (this module's docstring has the messages)."""
    from bnb.game import card, tuning

    from . import design, hit_model, units

    ident = request.get("id")

    def progress(step) -> None:
        send(
            dict(
                type="progress",
                id=ident,
                iteration=step.iteration,
                error=step.worst,
                residuals=dict(zip(step.names, step.residuals)),
                step=step.step,
                elapsed=step.elapsed,
                tolerance=step.tolerance,
            )
        )

    try:
        if "measure" in request:
            row = request["measure"]
            if set(row) != set(card.CARD_FIELDS):
                raise ValueError("a row to measure must have the card's fields")
            table = tuning.PROFILES[request["profile"]].inputs
            with design.LOCK:
                values = design._plain(tuning.design_of(row, table))
            send(dict(type="done", id=ident, values=values))
        elif "hits" in request:
            with design.LOCK:
                bench = hit_model.measure(request["hits"], request["inputs"], cancel)
            send(dict(type="done", id=ident, bench=bench))
        elif "record" in request:
            saved_at = datetime.datetime.now().isoformat(timespec="seconds")
            record = design.saved_record(request["record"], request["state"], saved_at)
            send(dict(type="done", id=ident, record=design._plain(record)))
        elif "load" in request:
            send(dict(type="done", id=ident, loaded=design.loaded_record(request["load"])))
        else:
            kind, profile, values = request["type"], request["profile"], request["values"]
            design.solve(kind, values, None, profile, progress=progress, cancel=cancel)
            send(dict(type="done", id=ident, **design.ship(kind, values, None, profile)))
    except tuning.SolveCancelled:
        send(dict(type="cancelled", id=ident))
    except tuning.SolveFailed as error:
        failure = design.failure_report(
            error,
            request["type"],
            request["profile"],
            units.system_of(request.get("units")),
            tuning.TIME_FACTOR,
            sorted(request["values"]),
        )
        send(dict(type="failed", id=ident, failure=failure))
    except Exception as error:  # every failure crosses the process boundary as text
        message = f"{type(error).__name__}: {error}"
        failure = dict(reason="error", message=message, unmet=[], nearest=False)
        send(dict(type="failed", id=ident, failure=failure))


def serve(connection) -> None:
    """The solver process: send "ready", then answer the connection's requests, the newest
    first (a running solve is cancelled), until the connection closes."""
    import torch

    from . import design

    # As fast alone as 4 threads, and beside a match 4 mostly wait for each other.
    torch.set_num_threads(1)
    lock = threading.Lock()

    def send(message: dict) -> None:
        with lock:
            try:
                connection.send(message)
            except OSError:  # the front end is gone: nothing to tell
                pass

    try:
        send(ready())
    except Exception as error:  # the design inputs do not load: said, then nothing to serve
        message = f"{type(error).__name__}: {error}"
        failure = dict(reason="error", message=message, unmet=[], nearest=False)
        send(dict(type="failed", id=FAILED_AT_START, failure=failure))
        return
    running: tuple[threading.Thread, threading.Event] | None = None
    try:
        while True:
            try:
                waiting = [connection.recv()]
                while connection.poll():
                    waiting.append(connection.recv())
            except EOFError, OSError:
                return
            if running is not None:
                running[1].set()
                running[0].join()
            *earlier, request = waiting
            for passed in earlier:  # a solve a newer request overtook; the rest are short
                if "type" in passed:
                    send(dict(type="cancelled", id=passed.get("id")))
                else:
                    answer(passed, threading.Event(), send)
            cancel = threading.Event()
            thread = threading.Thread(target=answer, args=(request, cancel, send), daemon=True)
            thread.start()
            running = (thread, cancel)
    finally:
        design.SHUTDOWN.set()  # a solve under way ends within one evaluation
