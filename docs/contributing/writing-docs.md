---
covers: [docs/hooks/literal_brackets.py, toolbox/tests/docs/pages.py, toolbox/tests/docs/resolve.py, toolbox/tests/docs/staleness.py, toolbox/tests/docs/test_examples.py]
reviewed: 2026-12-22
---

# Writing docs

The docs are a MkDocs Material site built from `docs/`, with the reference generated from
the code by mkdocstrings. `mkdocs.yml` keeps the old working files in `docs/` out of the
site: `docs/rewrite/`, `docs/questions.md` and `docs/provenance.md`. It also leaves out
`docs/portfolio/`, a dated white paper on an earlier version. These rules do not apply to
any of them.

## The owner's rules for this site

The project's owner set these when the site was started. The checks below enforce what a
check can; the rest is on the writer.

- Wrong is worse than missing. A claim that cannot be checked against the code or
  generated from it is cut.
- Every page is written against the code as it is, not edited from the old working docs.
- No working or planning docs on the site.
- Numbers and charts are referenced or generated, not pasted.

## Build and preview

<!-- not-runnable: starts a server; the build test runs the strict build -->
```bash
uv run --no-sync mkdocs serve                        # preview at http://127.0.0.1:8000
uv run --no-sync mkdocs build --strict --site-dir /tmp/site
```

- Build into a directory outside the repository. `mkdocs build` without `--site-dir`
  writes `site/` into the tree; `.gitignore` lists it.
- `mkdocs build --strict -q` exits 0 even when there are warnings: quiet mode hides the
  warnings strict mode counts. Build without `-q` to check by hand.

## Kinds of page

| Kind | Directory | For | Holds |
|---|---|---|---|
| Getting started | `docs/getting-started/` | a first visit | one path from nothing to a working setup, in order |
| Guides | `docs/guides/` | a task | the steps to do one thing, and what to check |
| Explanation | `docs/explanation/` | understanding | how a part works and why it is built that way |
| Reference | `docs/reference/` | looking something up | generated from docstrings and signatures; never written by hand |
| Results | `docs/results/` | what was measured | tables and charts generated from recorded data |
| Lessons learned | `docs/lessons/` | not repeating a mistake | what was tried, dropped or reversed, with where the working notes of the time record it |
| Contributing | `docs/contributing/` | changing the docs or the code | these rules |

- A **reference** page is one `:::` directive for one package or top-level module. The
  checks hold the set: every package and top-level module of the code has its page, and
  no other page is there. Improve the reference by improving the docstrings
  ([Code style](code-style.md#docstrings)).
- An **explanation** page describes what exists. It does not record how a design was
  argued or what is planned (the owner's rules).
- A **lessons** page is dated: it speaks of the code at the commit it names and covers no
  file (`covers: []`), so it does not go stale; a lesson the code has since overturned is
  rewritten or cut by hand.

## Add a page

1. Put the file in its kind's directory. `pyproject.toml` records that the package's name
   is temporary, so keep that name, and the names of the old versions and branches, out of
   file names, page titles and nav labels. Write the dotted name of a module or a function
   only where that name is meant.
2. Start it with front matter: what it covers and when it was reviewed
   ([What a page covers](#what-a-page-covers)).
3. Add it to `nav`{.plain} in `mkdocs.yml`. A page left out of the nav fails the strict
   build.

## Linking code

- **Full names:** write the full dotted name in backticks, `bnb.game.core.GameConfig` or
  `bnb.game.core.GameConfig.lineup`. The checks import every backticked name that starts
  with the code's package or with `toolbox`, so a renamed or deleted name fails the suite.
  The build turns each one into a link to its reference entry, and the strict build fails
  if the reference has no such entry.
- **No reference entry:** some full names exist and have no entry: a constant assigned in
  a tuple (`bnb.contract.STICKS`{.nolink}), a value a module makes on first use
  (`bnb.game.card.CARD`{.nolink}), test code and `conftest.py`. These take
  `{.nolink}`{.plain} after the span. The name is still imported by the checks, but not
  linked.
- **Short names:** `GameConfig`, `GameConfig.lineup` or `MAP_SETTINGS` are resolved against
  an index of the classes, functions, members and constants in the code, the scripts and
  the docs hooks (`toolbox/tests/docs/names.py`). A short name must name exactly one thing;
  write an ambiguous one in full (`bnb.contract.LEVEL_NAMES`, not `LEVEL_NAMES`{.plain}).
- **Lowercase words** in backticks (`lineup`, `fog_tracking`, `damage_dealt`) must be words
  the code uses: names, attributes, arguments or string constants such as level names.
- **Not code:** a backticked word that is not a Python name, such as a configuration key,
  opts out with `{.plain}`{.plain} right after the span: `` `nav`{.plain} ``. The check
  skips it, and the page renders it as code.
- **Commands:** for every `python -m` command of the code or the scripts, in a fence or in
  backticks, runnable or not, the checks find the module and compare each flag with the
  flags the module's source defines (`toolbox/tests/docs/resolve.py`). Values and
  positional arguments are not checked: run the command.
- **Links into the reference** by hand: `[the game's settings][bnb.game.core.GameConfig]`.
- **Repository paths:** write them in backticks from the root, `src/bnb/game/core.py` or
  `src/bnb/game/tests/`. A test can be named as
  `src/bnb/game/tests/test_rules.py::test_there_is_no_clock_only_a_wipe_ends_the_game`. The
  checks fail if the path, or the test, does not exist. A bare file name (`pyproject.toml`)
  must exist somewhere in the repository.
- **Pages:** link with relative paths to the `.md`{.plain} file,
  `[Install](../getting-started/install.md)`. The strict build checks the page and the
  anchor.

`README.md` is read on GitHub without the hook, so it cannot hold generated blocks. The
checks cover its full names, paths, commands and links.

## Generated blocks

Values that live in the code are generated at build time, never copied by hand. Put the
marker on a line of its own:

```markdown
<!-- generated: map-settings -->
```

The build replaces it with the block, built by `docs/hooks/generated.py`. An unknown name
fails the build. The blocks:

<!-- generated: block-names -->

To add a block, write a function in the hook that reads the value from the code and
returns Markdown, give it a short docstring that says what it reads, and add it to
`generated.BLOCKS`. Import the code through the hook's `_module`, so the
package's name stays in one place (`CODE`). A function with a `page` argument receives the
page's path, for links. The dataclass tables read the comment on a field's own line as its
note.

## Fences and examples

Every fence names its language: `python`{.plain}, `bash`{.plain}, `markdown`{.plain},
`text`{.plain}, `yaml`{.plain} and so on. A `python`{.plain}, `bash`{.plain} or
`text`{.plain} block, or any block whose first word is one of `COMMAND_WORDS`, says whether
it runs, on the line before the fence:

```markdown
<!-- runnable -->
<!-- runnable: needs EGL -->
<!-- not-runnable: needs a GPU -->
```

- A **runnable** block runs in the suite, from the repository root, with CUDA hidden: a
  Python block in a fresh interpreter, a command block in bash. It gets the environment of
  the test run, so `uv run --no-sync` in a block runs in that environment, with the
  repository root on the Python path. It must finish on the CPU well inside the test's
  time limit (`TIMEOUT_S` seconds) and leave the repository as it was: write to a
  directory from `mktemp -d`{.plain}.
- A runnable block that **needs** something a machine may lack names it, and is skipped
  where it is missing. The names the check knows are the keys of `NEEDS` in
  `toolbox/tests/docs/test_examples.py`; a new one is added there with its probe.
- A **not-runnable** block gives its reason: it needs a GPU, a display, minutes, or it
  changes the environment. Its Python still has to parse and its imports of the code have
  to resolve, and its commands' flags are still checked.

Run every command you put on a page, runnable or not, before you commit the page: wrong
is worse than missing.

## What a page covers

Each page declares in its front matter the code it describes and when it was last checked
against it:

```markdown
---
covers: [src/bnb/game/core.py, src/bnb/game/card.py]
reviewed: 2026-12-22
---
```

- A page that describes no particular code declares `covers: []` and needs no `reviewed`
  line. The paths must exist.
- The suite fails when a covered path changed in a commit after the page's last commit.
  Reread the page against the change and fix it. If the page is still correct, set
  `reviewed` to the date, or the date and time (`2026-12-21 14:20`), and commit the page:
  the failure clears once the page has a commit newer than the code. Changing the code
  and its pages in one commit never fails.
- When a covered path has uncommitted changes and the page has none, the suite warns, so
  the notice shows before the commit.
- The check compares commits, not dates. Nothing reads the date in `reviewed`; the checks
  only hold that it is one. The line is there so that confirming a page is a change to
  commit.
- The check needs the git history. In a shallow clone it is skipped; CI's docs job fetches
  the history and sets `BNB_DOCS_NEED_HISTORY`, which makes a missing history a failure.
- A page that fails on most commits covers too much; narrow its `covers` to the files its
  own sentences depend on. A file that a generated block or a runnable example reads
  needs no entry for that: the build and the suite read it every time.

The report on its own:

<!-- runnable -->
```bash
uv run --no-sync python -m toolbox.tests.docs.staleness
```

## Voice

- Precision and understatement: no hype, and no talk about the documentation itself
  (`docs/rewrite/core-brief.md`, Standards, Documentation).
- Never state a number that was not measured, and mark a provisional number as
  provisional (the same file, Measurement).
- Every score names the player (the live policy, the EMA or the uniform average), the
  opponent and the version of the code (the same file, Measurement).
- Do not type a value the code defines, such as a count, a default or a list of names:
  embed the generated block or link the name (the owner's rules).

## Checks

`toolbox/tests/docs/` runs with the rest of the suite. The strict build and the examples
are marked `slow`.

| Check | Test | Fails when |
|---|---|---|
| strict build | `toolbox/tests/docs/test_build.py` | a link, anchor, page, nav entry, reference link (including every linked full name) or generated block is broken |
| code references | `toolbox/tests/docs/test_references.py` | a full name, short name, word, path, `:::` target, command flag or Python import does not resolve; a fence has no language or no run marker; a page has no `covers`, or covers code without a `reviewed` date; a block name is unknown; a package has no reference page; a README link is broken |
| examples | `toolbox/tests/docs/test_examples.py` | a runnable example fails |
| coverage map | `toolbox/tests/docs/test_staleness.py` | a page's covered code changed in a commit after the page's last commit |
| docstrings | `toolbox/tests/docs/test_docstrings.py` | a public module has no docstring |
