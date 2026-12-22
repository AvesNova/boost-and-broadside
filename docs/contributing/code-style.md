---
covers: [pyproject.toml, src/bnb/README.md, src/bnb/conftest.py, docs/rewrite/core-brief.md, .github/workflows/ci.yml]
reviewed: 2026-12-23 00:07
---

# Code style

The rules the code and its tests follow. Each rule here is either held by a check, which is
named, or stated in one of two files, which is cited: `src/bnb/README.md` (the code's own
notes) and `docs/rewrite/core-brief.md` (the goals and standards; "the brief" below).
[Writing docs](writing-docs.md) covers the documentation.

## Tooling

- Python 3.14 (`requires-python`{.plain} in `pyproject.toml`), managed with uv. Run a
  command from the repository root as `uv run --no-sync ...` with `PYTHONPATH=src`
  (`src/bnb/README.md`).
- `ruff check .` and `ruff format --check .` must pass: CI's lint job runs both
  (`.github/workflows/ci.yml`). The rule sets, the line length and what is left out are in
  `[tool.ruff]`{.plain} in `pyproject.toml`.
- Libraries are fine; a tooling-only one goes in an optional extra (the brief, Standards,
  Code).

## Tests

- **Where:** a package's tests are in its `tests`{.plain} directory, and the scripts' are in
  `toolbox/tests/`. `testpaths`{.plain} in `pyproject.toml` names what pytest collects.
- **Parallel by default:** pytest runs on several processes, one file's tests together in
  one process. `-n 0` runs in one process. `src/bnb/conftest.py` has the details.
- **Fast and slow:** a test that trains, plays full games, compiles or takes more than a
  few seconds is marked `slow`. Under `src/bnb/`, a test without the mark fails when its
  set-up or its call takes longer than `FAST_LIMIT` seconds (`src/bnb/conftest.py`;
  `BNB_FAST_TEST_LIMIT` sets another limit, as CI does for its slower machines).
- **GPU:** a test that compiles a network is also marked `gpu` and takes the `device` fixture:
  CI has no GPU and leaves it out ([the GPU tests](../guides/tests.md#the-gpu-tests)).
- **Tests read the code's values** (`src/bnb/README.md`). A test never copies a number the
  code defines: it reads it and derives its thresholds from it. A scenario input the test
  chooses is fine, unless it silently depends on a game value; then it is written as a
  share of that value. An external reference the code must reproduce is fixed and named
  once. A measured result is kept only as a bound derived from the game's values.
- Tests name the assumption or bug they guard; no goldens without a reason (the brief,
  Standards, Code).

## Code

From the brief (Standards, Code):

- Full-word names everywhere; only universal abbreviations (`cos`, `exp`, `max`).
- No legacy code, shims or dead options. A temporary compatibility layer is removed once
  native tests replace it.
- One source of truth: every tool (training, evaluation, play, the hit range, charts) calls the
  same game code through shared entry points.
- Correctness is within rounding, not bitwise.
- Throughput first: steady speed, then compile time, which is a budget.
- New features are on by default; a setting turns them off for an ablation.

## Docstrings

The [reference](../reference/index.md) is generated from the docstrings.

- **Every public module has a docstring.** `toolbox/tests/docs/test_docstrings.py` holds
  this. A package's reference page opens with its docstring.
- Public classes, functions and methods without a docstring are reported, not held:

  <!-- runnable -->
  ```bash
  uv run --no-sync python -m toolbox.tests.docs.docstrings
  ```

- The reference renders a docstring as Markdown. Outside code spans and indented blocks,
  two bracket pairs in a row are kept as text (`docs/hooks/literal_brackets.py`), so a
  docstring cannot hold a reference link. Write a name in backticks.

## The recorded source hashes

`src/bnb/eval/versions.py` records a hash of the source of the game (`game_files`) and of a
network's inference (`inference_files`).
`src/bnb/eval/tests/test_versions.py::test_recorded_hashes_match_the_source` fails when either
differs from the source. The hash is of the files' bytes, so a comment or a docstring
counts. After a change to one of those files, record it:

<!-- not-runnable: rewrites src/bnb/eval/versions.py and src/bnb/eval/VERSIONS.md -->
```bash
uv run --no-sync python -m bnb.eval versions --acknowledge --reason TEXT       # no change of behaviour
uv run --no-sync python -m bnb.eval versions --bump KIND --reason TEXT         # behaviour changed
```

`src/bnb/eval/VERSIONS.md` lists every change and its reason.

## Measurement

From the brief (Standards, Measurement):

- Never state a number that was not measured. Mark provisional numbers as provisional.
- Measure in proportion to the decision: the quick tests on every merge, the compile
  tripwire and one rough speed run only for hot-path changes, a careful quiet-machine
  measurement only when a decision depends on the number.
- Speed claims use the general path, not a load-tuned one, and compare like with like.

The compile tripwire is `toolbox/benchmarks/compile_check.py`: a cold compile of every
training graph, compared with a recorded baseline. `src/bnb/README.md` says when to run it and
what it fails on.

## Notes and commits

- One short `NOTES.md` per package: what is, and what is open (the brief, Standards,
  Documentation). `src/bnb/README.md` lists them.
- Small commits. A run traces to one committed set of settings (the brief, Standards,
  Process).
