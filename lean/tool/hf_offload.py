"""Offload checkpoints to the Hugging Face backup repository and delete the local copies not kept.

    uv run --no-sync python -m lean.tool.hf_offload                  # the plan only, no token
    with-secrets huggingface -- uv run --no-sync python -m lean.tool.hf_offload --upload
    with-secrets huggingface -- uv run --no-sync python -m lean.tool.hf_offload --upload --delete

The policy (author 2026-12-09): every file goes to the repository; on the laptop stay only

- checkpoints in the rating pool (any `.pt` path in an agent description of
  `data/ratings/store-*.sqlite`);
- checkpoints named by the run registry, the queue and the rating scripts (`docs/rewrite`,
  `data/queue`, `data/ratings` and any `--reference-tree`; shell variables are expanded);
- what a resume or fork needs: in each `checkpoints` folder the checkpoint `lean.train --resume`
  takes (RL after BC, then the highest step; the same name in its `rank<k>` folders), every
  `snapshots` file, and every `.pt` without a step number (`bc.pt`, `rl.pt`, `best_training.pt`);
  in other folders (older layouts: `rl/`, `bc/`, the v1 run folders) the highest step of each
  name prefix (`step_`, `avg_step_`, `ema_step_`), and every v1 `ladder_` checkpoint;
- small files (under 10 MB: settings, configs, logs, plans, W&B metadata) and every large file
  that is not a checkpoint (`.pt`) or W&B log (`.wandb`).

Runs are left whole when they are active: named by `--skip`, a folder named in a queue job with
no `.done` / `.failed` marker, or a top-level run folder with a file changed in the last two hours.

Areas: `data/runs` at `runs/` and `data/remote` at `remote/`, plus each `--area FOLDER=PREFIX`.
Inside `data/` the backup's ignore rules hold (W&B folders, caches, pid and lock files).

Every run writes the plan to `data/cache/offload-plan.tsv` (path, bytes, keep|offload, reason,
repository path). `--upload` uploads every file the repository lacks at the same size, one
commit per chunk of an area (at most UPLOAD_CHUNK bytes and UPLOAD_FILES files: the Hub limits
commits per hour), recording each commit's files in
`data/cache/hf-offload/uploaded.tsv` (the repository listing is what a restart trusts). A text
file the backup's scan flags (secrets, email or IP addresses) is withheld, so never deleted.
`--delete` deletes an offload file only when the repository holds it at the same size with an
LFS sha256 equal to the local file's, and logs each deletion to `data/cache/offload-deleted.tsv`
(path, bytes, repository path). Local sha256 values are kept in `data/cache/hf-offload/hashes.tsv`
by path, size and modification time. The backup's lock keeps the timer's backup from overlapping.
The token comes from HF_TOKEN only and is never printed.
"""

import argparse
import concurrent.futures
import dataclasses
import datetime
import fcntl
import hashlib
import json
import os
import pathlib
import re
import sqlite3
import sys
import time

from lean.tool import hf_backup

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
SMALL = 10_000_000
ACTIVE_SECONDS = 2 * 3600
UPLOAD_CHUNK = 4_000_000_000
UPLOAD_FILES = 1000
OFFLOADED_SUFFIXES = (".pt", ".wandb")
STEPPED = re.compile(r"^(?P<prefix>.*?)(?P<step>\d{6,})\.pt$")
CHECKPOINT_REFERENCE = re.compile(r"[\w$/{}.-]*\.pt\b")
SHELL_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?(\w+)=([^\s;]+)", re.MULTILINE)
TEXT_SUFFIXES = (".md", ".json", ".py", ".sh", ".yaml", ".yml", ".toml", ".txt")
SKIPPED_TREE_FOLDERS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "wandb",
    "checkpoints",
    "node_modules",
}


@dataclasses.dataclass
class Area:
    folder: pathlib.Path
    prefix: str  # the path in the repository
    backup_ignores: bool  # apply the backup's ignore rules (inside data/)


@dataclasses.dataclass
class Entry:
    path: pathlib.Path
    size: int
    keep: bool
    reason: str
    remote: str  # the path in the repository


# References: the checkpoints something still names.


def expand_shell(text: str) -> str:
    """`text` with the $NAME / ${NAME} of its own simple assignments substituted (a few passes)."""
    values = {name: value.strip("\"'") for name, value in SHELL_ASSIGNMENT.findall(text)}
    for _ in range(4):
        expanded = re.sub(
            r"\$\{(\w+)\}|\$(\w+)",
            lambda match: values.get(match.group(1) or match.group(2), match.group(0)),
            text,
        )
        if expanded == text:
            break
        text = expanded
    return text


def resolve_reference(text: str, tree: pathlib.Path, data: pathlib.Path) -> pathlib.Path:
    if text.startswith("/"):
        return pathlib.Path(text)
    if text.startswith("data/"):
        return data.parent / text
    return tree / text


def text_references(path: pathlib.Path, tree: pathlib.Path, data: pathlib.Path) -> set:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return set()
    if path.suffix == ".sh":
        text = expand_shell(text)
    return {
        resolve_reference(match.rstrip(".:"), tree, data)
        for match in CHECKPOINT_REFERENCE.findall(text)
        if "$" not in match
    }


def tree_files(tree: pathlib.Path):
    for directory, folders, names in os.walk(tree):
        folders[:] = [folder for folder in folders if folder not in SKIPPED_TREE_FOLDERS]
        for name in names:
            if name.endswith(TEXT_SUFFIXES):
                path = pathlib.Path(directory) / name
                if path.stat().st_size < 5_000_000:
                    yield path


def pool_references(ratings: pathlib.Path) -> set:
    """Every `.pt` path in the agent descriptions of the rating stores (read only)."""
    found = set()

    def walk(value):
        if isinstance(value, str) and value.endswith(".pt"):
            found.add(pathlib.Path(value))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for store in sorted(ratings.glob("store-*.sqlite")):
        connection = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        try:
            for (description,) in connection.execute("select description from agents"):
                try:
                    walk(json.loads(description))
                except TypeError, ValueError:
                    continue
        finally:
            connection.close()
    return found


def pending_jobs(queue: pathlib.Path) -> list[pathlib.Path]:
    return [
        job
        for job in sorted((queue / "jobs").glob("*.sh"))
        if not any(job.with_name(job.name + marker).exists() for marker in (".done", ".failed"))
    ]


def pending_job_folders(queue: pathlib.Path, data: pathlib.Path) -> set:
    """The folders under data/ a pending queue job names (left whole: the job may write them);
    a top-level folder such as data/runs itself does not count."""
    folders = set()
    for job in pending_jobs(queue):
        text = expand_shell(job.read_text(errors="replace"))
        for match in re.findall(re.escape(str(data)) + r"/[\w./-]+", text):
            path = pathlib.Path(match)
            folder = path.parent if path.suffix else path
            if len(folder.relative_to(data).parts) >= 2:  # a run folder or deeper, not data/runs
                folders.add(folder)
    return folders


def references(data: pathlib.Path, trees: list[pathlib.Path]) -> tuple[set, set]:
    """(checkpoints the rating pool holds, checkpoints a document or script names)."""
    pool = {path.resolve() for path in pool_references(data / "ratings")}
    named = set()
    for tree in trees:
        for path in tree_files(tree):
            named |= text_references(path, tree, data)
    for folder in (data / "queue", data / "ratings"):
        for path in folder.glob("*.sh"):
            named |= text_references(path, folder, data)
    for job in pending_jobs(data / "queue"):
        named |= text_references(job, job.parent, data)
    return pool, {path.resolve() for path in named}


# Which checkpoints a resume or a fork needs.


def resume_checkpoint(names: list[str]) -> str | None:
    """The name `lean.train.latest_checkpoint` takes from a checkpoints folder's `.pt` names."""
    names = [name for name in names if name.endswith(".pt")]
    if not names:
        return None
    return max(names, key=lambda name: (name.startswith("rl_"), name))


def latest_kept(folder: pathlib.Path, names: list[str]) -> dict[str, str]:
    """{name: reason} of the `.pt` files in `folder` a resume or fork needs."""
    kept = {}
    if folder.name == "snapshots":
        return {name: "snapshot (a resume reads it)" for name in names if name.endswith(".pt")}
    if folder.name == "checkpoints":
        latest = resume_checkpoint(names)
        return {latest: "latest checkpoint (resume)"} if latest else {}
    if folder.parent.name == "checkpoints" and folder.name.startswith("rank"):
        latest = resume_checkpoint(os.listdir(folder.parent))
        return {latest: "latest checkpoint (resume, rank share)"} if latest in names else {}
    groups: dict[str, list[tuple[int, str]]] = {}
    for name in names:
        match = STEPPED.match(name)
        if match is None:
            if name.endswith(".pt"):
                kept[name] = "final weights"
            continue
        if match["prefix"].startswith("ladder_"):
            kept[name] = "v1 ladder rung"
            continue
        groups.setdefault(match["prefix"], []).append((int(match["step"]), name))
    for prefix, stepped in groups.items():
        kept[max(stepped)[1]] = f"latest {prefix or 'step'} checkpoint"
    return kept


# The plan.


def area_files(area: Area):
    """(path, size, modification time) of every file in the area the backup would upload."""
    for directory, folders, names in os.walk(area.folder):
        relative = pathlib.Path(directory).relative_to(area.folder)
        if area.backup_ignores:
            folders[:] = [folder for folder in folders if not hf_backup.ignored(folder)]
        for name in names:
            path = pathlib.Path(directory) / name
            if path.is_symlink():
                continue
            if area.backup_ignores and hf_backup.ignored(str(relative / name)):
                continue
            try:
                status = path.stat()
            except OSError:
                continue
            yield path, status.st_size, status.st_mtime


def active_runs(area: Area, files: list, now: float) -> set:
    """Top-level run folders of the area with a file changed in the last ACTIVE_SECONDS."""
    active = set()
    for path, _, mtime in files:
        if now - mtime < ACTIVE_SECONDS:
            relative = path.relative_to(area.folder)
            if len(relative.parts) > 1:
                active.add(area.folder / relative.parts[0])
    return active


def plan(
    areas: list[Area],
    pool: set,
    named: set,
    skipped_folders: set,
    skip_names: set,
    now: float,
) -> list[Entry]:
    entries = []
    for area in areas:
        files = sorted(area_files(area))
        active = active_runs(area, files, now)
        by_folder: dict[pathlib.Path, list[str]] = {}
        for path, _, _ in files:
            by_folder.setdefault(path.parent, []).append(path.name)
        needed = {folder: latest_kept(folder, names) for folder, names in by_folder.items()}
        for path, size, _ in files:
            remote = f"{area.prefix}/{path.relative_to(area.folder).as_posix()}"
            resolved = path.resolve()
            parents = set(resolved.parents)
            if skip_names & set(path.relative_to(area.folder).parts):
                keep, reason = True, "skipped run (--skip)"
            elif parents & skipped_folders:
                keep, reason = True, "named by a pending queue job"
            elif parents & active:
                keep, reason = True, "active run (changed in the last 2 h)"
            elif size < SMALL:
                keep, reason = True, "small file"
            elif not path.name.endswith(OFFLOADED_SUFFIXES):
                keep, reason = True, "not a checkpoint"
            elif resolved in pool:
                keep, reason = True, "rating pool"
            elif resolved in named:
                keep, reason = True, "named by the registry, queue or a script"
            elif path.name in needed[path.parent]:
                keep, reason = True, needed[path.parent][path.name]
            else:
                keep, reason = (
                    False,
                    "intermediate checkpoint" if path.suffix == ".pt" else "W&B log",
                )
            entries.append(Entry(path, size, keep, reason, remote))
    return entries


def write_plan(entries: list[Entry], path: pathlib.Path) -> None:
    partial = path.with_suffix(".partial")
    with open(partial, "w") as output:
        output.write("path\tbytes\taction\treason\trepository_path\n")
        for entry in entries:
            action = "keep" if entry.keep else "offload"
            output.write(f"{entry.path}\t{entry.size}\t{action}\t{entry.reason}\t{entry.remote}\n")
    partial.replace(path)


def summary(entries: list[Entry], areas: list[Area]) -> list[str]:
    lines = []
    for area in areas:
        inside = [entry for entry in entries if entry.remote.startswith(area.prefix + "/")]
        kept = sum(entry.size for entry in inside if entry.keep)
        offloaded = [entry for entry in inside if not entry.keep]
        offloaded_size = sum(entry.size for entry in offloaded)
        lines.append(
            f"{area.prefix:16s} kept {kept / 1e9:7.2f} GB  offload {offloaded_size / 1e9:7.2f} GB "
            f"({len(offloaded)} files)  [{area.folder}]"
        )
    return lines


# Hashes, the repository listing, upload and delete.


class Hashes:
    """Local sha256 values by (path, size, modification time), appended to a TSV file."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.known: dict[tuple[str, int, int], str] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                name, size, mtime, digest = line.split("\t")
                self.known[(name, int(size), int(mtime))] = digest

    @staticmethod
    def key(path: pathlib.Path) -> tuple[str, int, int]:
        status = path.stat()
        return str(path), status.st_size, status.st_mtime_ns

    def digest(self, path: pathlib.Path) -> str:
        key = self.key(path)
        if key not in self.known:
            sha = hashlib.sha256()
            with open(path, "rb") as source:
                while block := source.read(16 << 20):
                    sha.update(block)
            self.known[key] = sha.hexdigest()
            with open(self.path, "a") as output:
                output.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{self.known[key]}\n")
        return self.known[key]

    def digests(self, paths: list[pathlib.Path], threads: int = 4) -> dict[pathlib.Path, str]:
        with concurrent.futures.ThreadPoolExecutor(threads) as pool:
            return dict(zip(paths, pool.map(self.digest, paths), strict=True))


def remote_files(api, repository: str, prefix: str) -> dict:
    """{repository path: RepoFile} under `prefix` (with LFS size and sha256 where stored in LFS)."""
    from huggingface_hub.errors import EntryNotFoundError

    found = {}
    try:
        for entry in api.list_repo_tree(repository, path_in_repo=prefix, recursive=True):
            if getattr(entry, "size", None) is not None:
                found[entry.path] = entry
    except EntryNotFoundError:
        pass
    return found


def clock(seconds_from_now: float) -> str:
    return (datetime.datetime.now() + datetime.timedelta(seconds=seconds_from_now)).strftime(
        "%H:%M"
    )


def upload(
    api,
    repository: str,
    areas: list[Area],
    entries: list[Entry],
    record: pathlib.Path,
    deadline: float,
):
    """Upload every planned file the repository lacks at the same size, one commit per chunk of
    an area (the Hub limits commits per hour). Returns (bytes, files) uploaded."""
    from huggingface_hub import CommitOperationAdd

    started = time.monotonic()
    missing = []
    for area in areas:
        remote = remote_files(api, repository, area.prefix)
        for entry in entries:
            if entry.remote.startswith(area.prefix + "/"):
                held = remote.get(entry.remote)
                if held is None or held.size != entry.size:
                    reason = hf_backup.sensitive(entry.path)
                    if reason is not None:
                        print(f"hf_offload: withheld {entry.remote}: {reason}", flush=True)
                        continue
                    missing.append((area, entry))
    total = sum(entry.size for _, entry in missing)
    print(f"hf_offload: {len(missing)} files ({total / 1e9:.2f} GB) to upload", flush=True)
    chunks: list[tuple[str, list[Entry]]] = []
    for area, entry in missing:
        last = chunks[-1] if chunks else None
        if (
            last
            and last[0] == area.prefix
            and len(last[1]) < UPLOAD_FILES
            and sum(item.size for item in last[1]) + entry.size <= UPLOAD_CHUNK
        ):
            last[1].append(entry)
        else:
            chunks.append((area.prefix, [entry]))
    done = 0
    count = 0
    for prefix, chunk in chunks:
        if time.monotonic() > deadline:
            print("hf_offload: time bound reached; stopping the upload", flush=True)
            break
        api.create_commit(
            repo_id=repository,
            operations=[
                CommitOperationAdd(path_in_repo=entry.remote, path_or_fileobj=str(entry.path))
                for entry in chunk
            ],
            commit_message=f"offload {prefix} ({len(chunk)} files)",
        )
        size = sum(entry.size for entry in chunk)
        done += size
        count += len(chunk)
        with open(record, "a") as output:
            stamp = datetime.datetime.now().isoformat(timespec="seconds")
            for entry in chunk:
                output.write(f"{stamp}\t{entry.path}\t{entry.size}\t{entry.remote}\n")
        elapsed = time.monotonic() - started
        rate = done / max(elapsed, 1e-6)
        left = (total - done) / rate if rate else 0
        print(
            f"hf_offload: uploaded {prefix} ({len(chunk)} files, {size / 1e9:.2f} GB); "
            f"{done / 1e9:.1f}/{total / 1e9:.1f} GB at {rate / 1e6:.0f} MB/s, ETA {clock(left)}",
            flush=True,
        )
    return done, count


def delete_verified(
    api, repository: str, areas: list[Area], entries: list[Entry], hashes: Hashes, log: pathlib.Path
):
    """Delete each offload file the repository holds at the same size and LFS sha256."""
    offload = [entry for entry in entries if not entry.keep]
    remote = {}
    for area in areas:
        remote.update(remote_files(api, repository, area.prefix))
    candidates = []
    unverified = []
    for entry in offload:
        held = remote.get(entry.remote)
        if held is None or held.size != entry.size or held.lfs is None:
            unverified.append((entry, "missing" if held is None else "size or no LFS hash"))
        else:
            candidates.append((entry, held.lfs.sha256))
    digests = hashes.digests([entry.path for entry, _ in candidates if entry.path.exists()])
    deleted = 0
    count = 0
    if not log.exists():
        log.write_text("path\tbytes\trepository_path\ttime\n")
    for entry, remote_sha in candidates:
        local = digests.get(entry.path)
        if local is None:
            continue
        if local != remote_sha:
            unverified.append((entry, "sha256 differs"))
            continue
        status = entry.path.stat()
        if status.st_size != entry.size:
            unverified.append((entry, "changed since the plan"))
            continue
        entry.path.unlink()
        deleted += entry.size
        count += 1
        with open(log, "a") as output:
            stamp = datetime.datetime.now().isoformat(timespec="seconds")
            output.write(f"{entry.path}\t{entry.size}\t{entry.remote}\t{stamp}\n")
    for entry, why in unverified:
        print(f"hf_offload: not deleted ({why}): {entry.path}", flush=True)
    return deleted, count, len(unverified)


def parse_area(text: str) -> Area:
    folder, _, prefix = text.partition("=")
    if not prefix:
        raise argparse.ArgumentTypeError(f"--area {text}: FOLDER=PREFIX")
    return Area(pathlib.Path(folder).resolve(), prefix.strip("/"), backup_ignores=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=pathlib.Path, default=hf_backup.DATA)
    parser.add_argument("--repository", default=hf_backup.REPOSITORY)
    parser.add_argument(
        "--area",
        type=parse_area,
        action="append",
        default=[],
        help="FOLDER=PREFIX, more files to offload",
    )
    parser.add_argument(
        "--only", nargs="*", default=None, help="limit to these repository prefixes (e.g. runs)"
    )
    parser.add_argument("--skip", nargs="*", default=[], help="run folder names left whole")
    parser.add_argument(
        "--reference-tree",
        type=pathlib.Path,
        action="append",
        default=[],
        help="another source tree whose text files name checkpoints to keep",
    )
    parser.add_argument("--upload", action="store_true", help="upload what the repository lacks")
    parser.add_argument(
        "--delete", action="store_true", help="delete offload files verified on the repository"
    )
    parser.add_argument("--hours", type=float, default=10.0, help="stop uploading after this long")
    args = parser.parse_args()

    data = args.data.resolve()
    areas = [Area(data / "runs", "runs", True), Area(data / "remote", "remote", True), *args.area]
    areas = [area for area in areas if area.folder.is_dir()]
    if args.only is not None:
        areas = [area for area in areas if area.prefix in args.only]
    cache = data / "cache"
    (cache / "hf-offload").mkdir(parents=True, exist_ok=True)
    now = time.time()
    pool, named = references(data, [REPOSITORY_ROOT, *args.reference_tree])
    skipped = pending_job_folders(data / "queue", data)
    entries = plan(
        areas, pool, named, {folder.resolve() for folder in skipped}, set(args.skip), now
    )
    write_plan(entries, cache / "offload-plan.tsv")
    for line in summary(entries, areas):
        print(f"hf_offload: {line}", flush=True)
    if not (args.upload or args.delete):
        return 0

    lock = open(cache / "hf-backup.lock", "w")  # noqa: SIM115 - held until exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("hf_offload: a backup holds the lock; try again when it ends", flush=True)
        return 1
    if not os.environ.get("HF_TOKEN"):
        print(
            "hf_offload: HF_TOKEN is not set (run under with-secrets huggingface)", file=sys.stderr
        )
        return 2
    from huggingface_hub import HfApi

    api = HfApi()
    deadline = time.monotonic() + args.hours * 3600
    if args.upload:
        size, count = upload(
            api, args.repository, areas, entries, cache / "hf-offload" / "uploaded.tsv", deadline
        )
        print(f"hf_offload: upload done: {count} files, {size / 1e9:.2f} GB", flush=True)
    if args.delete:
        size, count, unverified = delete_verified(
            api,
            args.repository,
            areas,
            entries,
            Hashes(cache / "hf-offload" / "hashes.tsv"),
            cache / "offload-deleted.tsv",
        )
        print(
            f"hf_offload: deleted {count} files, {size / 1e9:.2f} GB; "
            f"{unverified} offload files not verified",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
