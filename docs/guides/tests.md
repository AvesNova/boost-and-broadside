---
covers: [.github/workflows/ci.yml, src/bnb/conftest.py, pyproject.toml]
reviewed: 2026-12-22 18:06
---

# Run the tests and the CI checks locally

CI (`.github/workflows/ci.yml`) runs five jobs on every push to the working branches: lint,
the fast tests, the web tool's tests, an offscreen render of the viewer and the docs. The
slow tests and the GPU tests run at milestones: before a review and before a merge into
main. This page gives each one's command for your machine. Run them from
the repository root as [Install](../getting-started/install.md) describes.

## Lint

<!-- runnable -->
```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

Both exit with status 0 on a clean tree. `ruff format .` rewrites the files the second
command names.

## The fast tests

<!-- not-runnable: runs the test suite, which itself runs these examples -->
```bash
uv run --no-sync pytest -m "not slow" -q
```

This is the suite to run before a push. pytest runs it on several processes
(`addopts`{.plain} in `pyproject.toml`), and `src/bnb/conftest.py` holds the two rules: how
many processes, and that a test under `src/bnb/` without the `slow` mark fails when it takes
longer than `FAST_LIMIT` seconds. Check the last line: it counts the tests that passed and
were skipped, and a failure lists the test's id above it. To run one file or one test in
one process:

<!-- runnable -->
```bash
uv run --no-sync pytest -n 0 -q src/bnb/game/tests/test_rules.py::test_there_is_no_clock_only_a_wipe_ends_the_game
```

## The slow tests and the web tool's

<!-- not-runnable: trains and plays full games, tens of minutes -->
```bash
uv run --no-sync pytest -m "slow and not gpu" -q \
    --ignore=src/bnb/tool/tests/test_tool.py --ignore=src/bnb/tool/tests/test_units.py \
    --ignore=src/bnb/tool/tests/test_worker.py
uv run --no-sync pytest src/bnb/tool/tests/test_tool.py src/bnb/tool/tests/test_units.py \
    src/bnb/tool/tests/test_worker.py -m slow -n 0 -q
```

CI runs the first command when you start it by hand: on GitHub, Actions, CI, Run workflow,
and pick the branch. A break that only these tests catch can therefore sit until the next
milestone.

The second command, the web tool's server and the solver process, runs on every push, in a
job of its own and in one process, because several of its tests time a solve or need one to
finish in time. The job raises the limit of a solve (`TIME_LIMIT` in
`src/bnb/tool/design.py`) with `BNB_SOLVE_TIME_LIMIT`; do the same on a slow or busy machine.

## The GPU tests

<!-- not-runnable: compiles every network on a GPU -->
```bash
uv run --no-sync pytest -m gpu -n 2 -q
```

These compile the network as training does, or need a GPU to run at all (the `gpu` mark,
`src/bnb/conftest.py`). Run them on a GPU with no training run beside them. Each of the two
processes holds a compiler in main memory, so raise `-n` with care. Without a GPU the
compiled ones run on the CPU, up to 18 minutes a test, and the rest skip.

## The viewer, offscreen

<!-- runnable: needs EGL -->
```bash
frames="$(mktemp -d)"
uv run --no-sync python -m bnb.view.live --ships-per-team 4 --seed 0 --offscreen "$frames" --frames 30
test "$(ls "$frames"/*.png | wc -l)" -eq 30
```

CI also opens the last frame and fails when its middle holds too few colours to be a render.

## The docs

<!-- not-runnable: the docs checks run these examples; the build is the build test -->
```bash
uv run --no-sync mkdocs build --strict --site-dir /tmp/site
uv run --no-sync pytest toolbox/tests/docs -n 0 -q
```

The build's last line is `Documentation built`{.plain} with the time, and any warning
above it fails the strict build. [Writing docs](../contributing/writing-docs.md#checks)
lists what each docs check holds.

## After a change to the trainer's graphs

The compile tripwire is not a CI job, because it needs the GPU. `src/bnb/README.md` says when
to run `toolbox/benchmarks/compile_check.py` and what it fails on.
