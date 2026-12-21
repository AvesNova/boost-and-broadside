"""The coverage map: a page whose covered code changed in a commit after the page's own
last commit fails, until the page is reread and committed (`reviewed:` in its front
matter). Uncommitted changes to covered code only warn.

The comparison needs the history. In a shallow clone the check skips; where the history
must be there (CI's docs job, which fetches it), BNB_DOCS_NEED_HISTORY=1 makes that a
failure instead.
"""

import os
import subprocess
import warnings

import pytest

from . import staleness

NEED_HISTORY = "BNB_DOCS_NEED_HISTORY"


class CoveredCodeHasUncommittedChanges(UserWarning):
    """A page's covered code has uncommitted changes and the page has none."""


def test_no_page_is_older_than_the_code_it_covers():
    pytest.importorskip("mkdocs", reason="the docs checks need the docs dependency group: uv sync")
    reason = staleness.unavailable()
    if reason and os.environ.get(NEED_HISTORY):
        pytest.fail(f"{NEED_HISTORY} is set and there is no git history to compare: {reason}")
    if reason:
        pytest.skip(f"no git history to compare: {reason}")
    for found in staleness.pending():
        warnings.warn(staleness.describe(found), CoveredCodeHasUncommittedChanges, stacklevel=1)
    stale = staleness.stale()
    assert not stale, (
        "reread each page against the code, fix it or set `reviewed:`, and commit it:\n"
        + "\n".join(staleness.describe(found) for found in stale)
    )


# ------------------------------------------------------------------ the rule, on a small one

PAGE, CODE_FILE = "docs/page.md", "code/game.py"
PAGES = {PAGE: ("code/",)}


def _git(root, *arguments: str) -> None:
    identity = ["-c", "user.name=docs test", "-c", "user.email=docs-test@example.invalid"]
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def _commit(root, message: str, **files: str) -> None:
    """Write each file (path from the root to its text) and commit them together."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


@pytest.fixture
def repository(tmp_path):
    """A repository with one page and the code it covers, committed together."""
    if staleness._git(tmp_path, "--version") is None:
        pytest.skip("git is not installed")
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, "page and code", **{PAGE: "reviewed: day 1\n", CODE_FILE: "value = 1\n"})
    return tmp_path


def test_a_page_committed_with_its_code_is_not_stale(repository):
    assert staleness.unavailable(repository) is None
    assert staleness.stale(PAGES, repository) == []
    assert staleness.pending(PAGES, repository) == []


def test_a_page_is_stale_once_its_code_changes_in_a_later_commit(repository):
    _commit(repository, "change the value", **{CODE_FILE: "value = 2\n"})
    (found,) = staleness.stale(PAGES, repository)
    assert found.page == PAGE
    assert [change.split(" ", 1)[1] for change in found.changes] == ["change the value"]


def test_a_change_outside_the_covered_paths_leaves_the_page_alone(repository):
    _commit(repository, "another file", **{"other/notes.py": "value = 2\n"})
    assert staleness.stale(PAGES, repository) == []


def test_committing_the_page_after_the_change_clears_it(repository):
    _commit(repository, "change the value", **{CODE_FILE: "value = 2\n"})
    _commit(repository, "reread the page", **{PAGE: "reviewed: day 2\n"})
    assert staleness.stale(PAGES, repository) == []


def test_a_page_changed_in_the_same_commit_as_its_code_is_not_stale(repository):
    _commit(repository, "both", **{CODE_FILE: "value = 2\n", PAGE: "reviewed: day 2\n"})
    assert staleness.stale(PAGES, repository) == []


def test_an_uncommitted_change_to_covered_code_is_pending_until_the_page_changes(repository):
    (repository / CODE_FILE).write_text("value = 3\n")
    (found,) = staleness.pending(PAGES, repository)
    assert (found.page, found.changes) == (PAGE, (CODE_FILE,))
    assert staleness.stale(PAGES, repository) == []
    (repository / PAGE).write_text("reviewed: day 3\n")
    assert staleness.pending(PAGES, repository) == []


def test_a_shallow_clone_says_its_history_is_cut(repository, tmp_path_factory):
    _commit(repository, "change the value", **{CODE_FILE: "value = 2\n"})
    clone = tmp_path_factory.mktemp("clone")
    _git(clone, "clone", "-q", "--depth", "1", repository.as_uri(), ".")
    assert "shallow" in staleness.unavailable(clone)
