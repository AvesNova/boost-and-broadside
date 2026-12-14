"""Back up run folders and rating data to a Hugging Face repository.

    with-secrets huggingface -- uv run --no-sync python -m lean.tool.hf_backup
    uv run --no-sync python -m lean.tool.hf_backup --dry-run      # the plan with sizes, no token

Sources, under the data folder (default: the `data` folder next to the repository):

- every folder in `runs/`, each one source at `runs/<name>` in the repository;
- `ratings/`: its loose files and each subfolder, at `ratings/...`. SQLite stores are copied with
  the SQLite backup API into `cache/hf-backup/` first, so a store that a collector is writing is
  uploaded as a consistent snapshot, never as a half-checkpointed file;
- `archive/`, at `archive/...`;
- `remote/` (run folders pulled from rented machines), each subfolder at `remote/...`.

Each source is one `HfApi.upload_folder` call; files the repository already holds at the same size
are skipped, so a finished run costs one listing. Never uploaded: W&B folders (the runs are on
W&B), compile caches, bytecode, virtual environments, `.git`, pid, lock and key files, and files
changed in the last two minutes (picked up by the next backup). The repository is public, so
every text file about to go up is first scanned for secrets and personal data (API tokens and
keys, private keys, email addresses, IPv4 addresses, ssh logins to rented machines), and
archives are not uploaded: a flagged file is withheld and named with the kind and line, never
the value. A lock keeps two backups from overlapping. The token comes from HF_TOKEN only and is
never printed. One log line per source;
exit status 1 if any source failed (the others still run).
"""

import argparse
import contextlib
import dataclasses
import fcntl
import os
import pathlib
import re
import sqlite3
import sys
import time

REPOSITORY = "julianzia/boost-and-broadside-runs"
DATA = pathlib.Path(__file__).resolve().parents[3] / "data"
SETTLE_SECONDS = 120

IGNORED_FOLDERS = (
    "__pycache__",
    ".git",
    "venv",
    ".venv",
    "wandb",
    "inductor",
    "torchinductor*",
    "triton",
    ".triton",
    "dumps",
)
IGNORED_FILES = (
    "*.pid",
    "*.key",
    "*.env",
    "*.pyc",
    "*.tmp",
    "*.lock",
    "*.sqlite-shm",
    "*.sqlite-wal",
    "*.sqlite-journal",
)

# Files with these suffixes are read as text and scanned before upload; others are not scanned.
SCANNED_SUFFIXES = (
    ".log", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".csv", ".tsv", ".md", ".sh",
    ".py", ".cfg", ".ini", ".out", ".err", ".smi", ".service", ".timer", ".slurm", "",
)  # fmt: skip
SENSITIVE_PATTERNS = {
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "API key (sk-)": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "credential assignment": re.compile(
        r"(?:WANDB_API_KEY|HF_TOKEN|VAST_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|"
        r"OPENROUTER_API_KEY|api_key|Authorization)[\"']?\s*[=:]\s*[\"']?(?:Bearer\s+)?"
        r"[A-Za-z0-9_\-]{16,}",
        re.IGNORECASE,
    ),
    "email address": re.compile(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    ),
    "ssh login": re.compile(r"\broot@|\bssh\d*\.vast\.ai\b"),
    # Four dot-separated numbers not inside a longer dotted or package==version string.
    "IPv4 address": re.compile(r"(?<![\w.=~<>-])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
}
HARMLESS_ADDRESSES = ("127.0.0.1", "0.0.0.0", "255.255.255.255")
# Archives are withheld whole: their contents are not scanned.
ARCHIVE_SUFFIXES = (".tar", ".tgz", ".gz", ".zip", ".7z", ".xz", ".bz2", ".zst")


def sensitive(path: pathlib.Path) -> str | None:
    """'<kind> at line <n>' for the first secret or personal datum in a scanned text file, else
    None. Archives are flagged unread; files with other suffixes are not read."""
    if path.suffix.lower() in ARCHIVE_SUFFIXES:
        return "archive (contents not scanned)"
    if path.suffix.lower() not in SCANNED_SUFFIXES:
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as text:
            for number, line in enumerate(text, 1):
                for kind, pattern in SENSITIVE_PATTERNS.items():
                    for match in pattern.finditer(line):
                        if kind == "IPv4 address" and (
                            match.group() in HARMLESS_ADDRESSES
                            or any(int(part) > 255 for part in match.group().split("."))
                        ):
                            continue
                        return f"{kind} at line {number}"
    except OSError:
        return None
    return None


def withheld(folder: pathlib.Path, names: list[str]) -> dict[str, str]:
    """{name: reason} of the files under `folder` that `sensitive` flags."""
    reasons = {}
    for name in names:
        reason = sensitive(folder / name)
        if reason is not None:
            reasons[name] = reason
    return reasons


def ignore_patterns() -> list[str]:
    """The fnmatch patterns (on the path relative to a source; `*` crosses `/`) never uploaded."""
    patterns = list(IGNORED_FILES)
    for name in IGNORED_FOLDERS:
        patterns += [name, f"{name}/*", f"*/{name}/*"]
    return patterns


def ignored(name: str) -> bool:
    from huggingface_hub.utils import filter_repo_objects

    return not list(filter_repo_objects([name], ignore_patterns=ignore_patterns()))


@dataclasses.dataclass
class Source:
    folder: pathlib.Path
    prefix: str  # the path in the repository
    loose: bool = False  # only the folder's top-level files
    settle: bool = True  # skip files changed in the last SETTLE_SECONDS


def children(root: pathlib.Path, prefix: str) -> list[Source]:
    """One source per subfolder of `root`, and one for its loose top-level files."""
    if not root.is_dir():
        return []
    sources = [
        Source(child, f"{prefix}/{child.name}")
        for child in sorted(root.iterdir())
        if child.is_dir() and not ignored(child.name)
    ]
    if any(child.is_file() for child in root.iterdir()):
        sources.append(Source(root, prefix, loose=True))
    return sources


def snapshot_stores(ratings: pathlib.Path, cache: pathlib.Path) -> Source | None:
    """Consistent copies of the SQLite stores in `ratings`, as one source at `ratings/stores`."""
    stores = sorted(ratings.glob("*.sqlite"))
    if not stores:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    for store in stores:
        target = cache / store.name
        if target.exists() and target.stat().st_mtime >= max(
            path.stat().st_mtime for path in ratings.glob(store.name + "*")
        ):
            continue
        partial = target.with_suffix(".partial")
        source = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        destination = sqlite3.connect(partial)
        with source, destination:
            source.backup(destination)
        source.close()
        destination.close()
        partial.replace(target)
    return Source(cache, "ratings/stores", loose=True, settle=False)


def sources(data: pathlib.Path) -> list[Source]:
    found = [Source(run, f"runs/{run.name}") for run in sorted((data / "runs").iterdir())]
    ratings = data / "ratings"
    found += children(ratings, "ratings")
    stores = snapshot_stores(ratings, data / "cache" / "hf-backup" / "stores")
    if stores is not None:
        found.append(stores)
    found += children(data / "archive", "archive")
    found += children(data / "remote", "remote")
    return [source for source in found if source.folder.is_dir()]


def plan(source: Source, now: float) -> list[tuple[str, int]]:
    """(path relative to the source, size) of the settled files the source would upload."""
    files = []
    for directory, folders, names in os.walk(source.folder):
        if source.loose:
            folders[:] = []
        folders[:] = [folder for folder in folders if not ignored(folder)]
        relative = pathlib.Path(directory).relative_to(source.folder)
        for name in names:
            path = relative / name if str(relative) != "." else pathlib.Path(name)
            if ignored(str(path)) or (source.prefix == "ratings" and name.endswith(".sqlite")):
                continue  # the stores go up as snapshots, at ratings/stores
            with contextlib.suppress(OSError):  # a file removed mid-scan
                status = (source.folder / path).stat()
                if not source.settle or now - status.st_mtime >= SETTLE_SECONDS:
                    files.append((str(path), status.st_size))
    return files


def size_text(size: int) -> str:
    return f"{size / 1e9:.2f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"


def remote_sizes(api, repository: str, prefix: str) -> dict[str, int]:
    from huggingface_hub.errors import EntryNotFoundError

    sizes = {}
    with contextlib.suppress(EntryNotFoundError):
        for entry in api.list_repo_tree(repository, path_in_repo=prefix, recursive=True):
            if getattr(entry, "size", None) is not None:
                sizes[entry.path] = entry.size
    return sizes


def upload(api, repository: str, source: Source, now: float) -> tuple[int, int, int]:
    """Upload one source's new or changed files; returns (bytes uploaded, bytes skipped, files)."""
    files = plan(source, now)
    remote = remote_sizes(api, repository, source.prefix)
    changed = [
        (name, size) for name, size in files if remote.get(f"{source.prefix}/{name}") != size
    ]
    flagged = withheld(source.folder, [name for name, _ in changed])
    for name, reason in flagged.items():
        print(f"hf_backup: withheld {source.prefix}/{name}: {reason}", flush=True)
    changed = [(name, size) for name, size in changed if name not in flagged]
    if changed:
        api.upload_folder(
            repo_id=repository,
            folder_path=source.folder,
            path_in_repo=source.prefix,
            allow_patterns=[name for name, _ in changed],
            commit_message=f"backup {source.prefix}",
        )
    uploaded = sum(size for _, size in changed)
    return uploaded, sum(size for _, size in files) - uploaded, len(files)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--repository", default=REPOSITORY)
    parser.add_argument("--dry-run", action="store_true", help="list the plan with sizes; no token")
    args = parser.parse_args()

    now = time.time()
    if args.dry_run:
        total = 0
        for source in sources(args.data):
            files = plan(source, now)
            for name, reason in withheld(source.folder, [name for name, _ in files]).items():
                print(f"withheld {source.prefix}/{name}: {reason}", flush=True)
            size = sum(size for _, size in files)
            total += size
            print(f"{source.prefix:70s} {len(files):6d} files {size_text(size):>10s}", flush=True)
        print(f"{'total':70s} {'':6s}       {size_text(total):>10s}")
        return 0

    lock = open(args.data / "cache" / "hf-backup.lock", "w")  # noqa: SIM115 - held until exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("hf_backup: another backup holds the lock; nothing done", flush=True)
        return 0
    if not os.environ.get("HF_TOKEN"):
        print(
            "hf_backup: HF_TOKEN is not set (run under with-secrets huggingface)", file=sys.stderr
        )
        return 2
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_exists(args.repository):
        api.create_repo(args.repository, private=False)
    failed = 0
    for source in sources(args.data):
        started = time.monotonic()
        try:
            uploaded, skipped, count = upload(api, args.repository, source, now)
            status = "ok"
        except Exception as error:  # report and go on with the other sources
            uploaded = skipped = count = 0
            failed += 1
            status = f"FAILED {type(error).__name__}"
        print(
            f"hf_backup: {source.prefix} {status} uploaded={size_text(uploaded)} "
            f"skipped={size_text(skipped)} files={count} "
            f"seconds={time.monotonic() - started:.0f}",
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
