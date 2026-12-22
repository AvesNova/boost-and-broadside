"""The test suite's two rules: how many processes run it, and what a fast test is.

Parallel runs. pytest runs the tests on several processes (pytest-xdist: `-n auto --dist
loadfile` in pyproject.toml's addopts), one file's tests together in one process and in file
order, so a file's module fixtures and caches are built once. `-n auto` is the machine's cores
up to MAX_WORKERS (a worker holds about 1.5 GB); `-n 0` runs in one process (a debugger, a
profile), `PYTEST_XDIST_AUTO_NUM_WORKERS=N` sets another count.

Fast and slow. A test that trains, plays full games, compiles or vmaps a network, or takes
more than a few seconds is marked `slow`; `pytest -m "not slow"` is the suite to run before a
push. So that the split does not drift, a test without the mark fails when its set-up or its
call takes longer than FAST_LIMIT seconds: mark it slow or make it cheaper.
`BNB_FAST_TEST_LIMIT=SECONDS` sets another limit (a loaded or slower machine), 0 none.
"""

import os

import pytest

MAX_WORKERS = 8
FAST_LIMIT = 10.0  # seconds; the measured fast tests take at most half of it on 4 busy cores


def fast_limit() -> float:
    """The limit in force: BNB_FAST_TEST_LIMIT when set, else FAST_LIMIT (0: no limit)."""
    return float(os.environ.get("BNB_FAST_TEST_LIMIT", FAST_LIMIT))


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config) -> int:
    """`-n auto`: one worker per core the process may use, at most MAX_WORKERS."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, min(cores or 1, MAX_WORKERS))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Fail a test without the slow mark whose set-up or call ran past the fast limit."""
    report = (yield).get_result()
    limit = fast_limit()
    if (
        limit > 0
        and report.passed
        and call.when in ("setup", "call")
        and call.duration > limit
        and item.get_closest_marker("slow") is None
    ):
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid}: the {call.when} took {call.duration:.1f} s, over the fast tests' "
            f"{limit:g} s limit (src/bnb/conftest.py). Mark it @pytest.mark.slow or make it "
            "cheaper; BNB_FAST_TEST_LIMIT=0 turns the limit off on a loaded machine."
        )
