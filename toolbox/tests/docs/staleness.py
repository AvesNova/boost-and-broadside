"""The coverage map: pages whose covered code changed after the page last did.

Each page declares in its front matter the paths it describes (`covers: [src/bnb/game/]`) and
when it was last checked against them (`reviewed: 2026-12-21`). A page is stale when a
commit after the page's last commit touched one of its paths. It is pending when one of
them has uncommitted changes and the page has none, so the notice shows before the commit.

    PYTHONPATH=src uv run --no-sync python -m toolbox.tests.docs.staleness

prints both lists. The comparison is between commits, not dates: `reviewed:` is what a
writer changes to commit a page that is still correct. So the check needs the history.
Outside git, or in a shallow clone (where history is cut), it says why it cannot tell.
"""

import dataclasses
import pathlib
import subprocess

from .pages import ROOT, site_pages


@dataclasses.dataclass(frozen=True)
class Stale:
    page: str
    covers: tuple[str, ...]
    changes: tuple[str, ...]  # "hash subject" of each later commit, newest first; or paths


def _git(root: pathlib.Path, *args: str) -> str | None:
    """stdout of a git command in the repository at `root`, or None if git fails."""
    try:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60)
    except OSError, subprocess.TimeoutExpired:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def unavailable(root: pathlib.Path = ROOT) -> str | None:
    """Why the history cannot be read, or None when it can."""
    if _git(root, "rev-parse", "--is-inside-work-tree") != "true":
        return "not inside a git work tree"
    if _git(root, "rev-parse", "--is-shallow-repository") != "false":
        return "a shallow clone: the history is cut"
    return None


def uncommitted(root: pathlib.Path = ROOT) -> set[str]:
    """Paths with changes not committed yet: modified, staged or untracked."""
    changed = (_git(root, "diff", "--name-only", "HEAD") or "").splitlines()
    untracked = (_git(root, "ls-files", "--others", "--exclude-standard") or "").splitlines()
    return set(changed) | set(untracked)


def _under(path: str, covered: str) -> bool:
    return path == covered.rstrip("/") or path.startswith(covered.rstrip("/") + "/")


def covering() -> dict[str, tuple[str, ...]]:
    """Each page of the site that covers any path, to the paths it covers."""
    found = {page.name: tuple(page.front_matter().get("covers", ())) for page in site_pages()}
    return {name: covers for name, covers in found.items() if covers}


def stale(
    pages: dict[str, tuple[str, ...]] | None = None, root: pathlib.Path = ROOT
) -> list[Stale]:
    """Every page with a commit to its covered paths after its own last commit. A page
    never committed was written against the code as it is. `pages`: `covering()` unless
    given. Call `unavailable()` first."""
    out = []
    for name, covers in (covering() if pages is None else pages).items():
        last = _git(root, "log", "-1", "--format=%H", "--", name)
        if not last:
            continue
        commits = _git(root, "log", "--format=%h %s", f"{last}..HEAD", "--", *covers)
        if commits:
            out.append(Stale(name, covers, tuple(commits.splitlines())))
    return out


def pending(
    pages: dict[str, tuple[str, ...]] | None = None, root: pathlib.Path = ROOT
) -> list[Stale]:
    """Every page with uncommitted changes to its covered paths and none of its own (a page
    being edited is being brought up to date)."""
    changed = uncommitted(root)
    out = []
    for name, covers in (covering() if pages is None else pages).items():
        if name in changed:
            continue
        paths = sorted(path for path in changed if any(_under(path, one) for one in covers))
        if paths:
            out.append(Stale(name, covers, tuple(paths)))
    return out


def describe(found: Stale) -> str:
    lines = [
        f"{found.page} (covers {', '.join(found.covers)}): "
        f"{len(found.changes)} later change(s) to its code"
    ]
    lines += [f"    {change}" for change in found.changes[:10]]
    if len(found.changes) > 10:
        lines.append(f"    ... and {len(found.changes) - 10} more")
    return "\n".join(lines)


def main() -> None:
    reason = unavailable()
    if reason:
        print(f"staleness: cannot tell ({reason})")
        return
    committed, waiting = stale(), pending()
    if not committed and not waiting:
        print("staleness: every page is newer than the code it covers")
    if committed:
        print(f"staleness: {len(committed)} page(s) are older than their code; reread them")
        print("\n".join(describe(found) for found in committed))
    if waiting:
        print(f"staleness: {len(waiting)} page(s) cover files with uncommitted changes")
        print("\n".join(describe(found) for found in waiting))


if __name__ == "__main__":
    main()
