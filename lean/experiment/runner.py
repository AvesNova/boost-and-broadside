"""The experiment's plan (its jobs: BC per seed, shared or per arm, then RL per arm and seed,
then the rating), the manifest of what ran, and the sequential runner.

Run folders under the spec's root: `shared-bc-seed<S>/bc` (a shared BC), `<arm>-seed<S>/bc`
(an arm's own BC) and `<arm>-seed<S>/rl`; each holds settings.json (lean.train --settings),
experiment.json (the job: spec, seed, settings hash) and train.log. The manifest
(<root>/manifest.json) holds every job's folder, settings hash, status and every attempt's
commit, command, start, end and exit code, and the experiment's seeds, baseline, primary
comparison and (a confirm) the number of arms its screen specs screened. A run refuses a
started experiment whose spec now differs from the manifest (settings hashes, baseline, seeds:
a started confirm takes no added seeds) and a commit other than the experiment's earlier ones
(unless allowed: `allow_mixed_commits`).

The rating plays in the spec's game (the base's game section, written to
<rating store's folder>/settings.json, with the standard spawn: lean.eval --settings).

Jobs run one at a time in the order seed by seed (every arm of a seed before the next seed),
so a stopped matrix holds whole seeds. A job whose final checkpoint (bc.pt / rl.pt) exists is
skipped; one with checkpoints resumes (lean.train --resume). Each GPU job holds the GPU lock
(flock on the spec's lock file, data/gpu.lock by default) and runs in its own scope in
bnb.slice. SIGTERM / SIGINT to the runner goes on to the job in progress (lean.train stops
after its update with a checkpoint); the runner then exits and a later `run` resumes it.
"""

import contextlib
import csv
import dataclasses
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from lean.experiment.spec import (
    Spec,
    record_seeds,
    screened_arms,
    settings_hash,
    write_json,
)

MANIFEST = "manifest.json"
REPOSITORY = Path(__file__).resolve().parents[2]
SLICE = ("systemd-run", "--user", "--scope", "--slice=bnb.slice", "--quiet")


@dataclasses.dataclass(frozen=True)
class Job:
    """One lean.train run of the plan."""

    label: str  # "shared-bc/seed7", "<arm>/seed7/bc", "<arm>/seed7"
    kind: str  # "bc" or "rl"
    arm: str | None  # None: a shared BC
    seed: int
    directory: Path
    settings: dict
    updates: int
    start: Path | None  # RL: the BC checkpoint it starts from

    @property
    def final(self) -> Path:
        return self.directory / f"{self.kind}.pt"

    @property
    def identity(self) -> dict:
        """What the run is: everything that sets its result (the settings hash's input)."""
        return dict(
            kind=self.kind,
            seed=self.seed,
            settings=self.settings,
            updates=self.updates,
            start=None if self.start is None else str(self.start),
        )

    @property
    def hash(self) -> str:
        return settings_hash(self.identity)


def run_directory(spec: Spec, arm: str | None, seed: int) -> Path:
    return spec.root / (f"shared-bc-seed{seed}" if arm is None else f"{arm}-seed{seed}")


def rl_settings(settings: dict) -> dict:
    """An RL job's --settings: `settings` with an empty model section (the BC checkpoint it
    starts from carries the model)."""
    return {**settings, "model": {}}


def plan(spec: Spec) -> list[Job]:
    """The training jobs in running order: per seed its shared BC (when an arm shares it),
    then per arm its own BC (bc = "own") and its RL."""
    jobs = []
    for seed in spec.seeds:
        shared = None
        if any(arm.bc == "shared" for arm in spec.arms):
            directory = run_directory(spec, None, seed) / "bc"
            shared = Job(
                f"shared-bc/seed{seed}",
                "bc",
                None,
                seed,
                directory,
                spec.settings(None),
                spec.bc_updates,
                None,
            )
            jobs.append(shared)
        for arm in spec.arms:
            settings = spec.settings(arm)
            folder = run_directory(spec, arm.name, seed)
            if arm.bc == "own":
                bc = Job(
                    f"{arm.name}/seed{seed}/bc",
                    "bc",
                    arm.name,
                    seed,
                    folder / "bc",
                    settings,
                    spec.bc_updates,
                    None,
                )
                jobs.append(bc)
            else:
                bc = shared
            jobs.append(
                Job(
                    f"{arm.name}/seed{seed}",
                    "rl",
                    arm.name,
                    seed,
                    folder / "rl",
                    rl_settings(settings),
                    spec.rl_updates,
                    bc.final,
                )
            )
    return jobs


def has_checkpoints(directory: Path) -> bool:
    return any((directory / "checkpoints").glob("*.pt"))


def status_of(job: Job) -> str:
    """ "finished" (its final checkpoint exists), "partial" (checkpoints, no final) or
    "pending"."""
    if job.final.exists():
        return "finished"
    if has_checkpoints(job.directory):
        return "partial"
    return "pending"


def train_command(spec: Spec, job: Job) -> list[str]:
    """lean.train's arguments for the job: a resume when it has checkpoints, else a fresh run
    with its settings file, seed and budget."""
    if status_of(job) == "partial":
        command = ["--resume", str(job.directory)]
        if job.kind == "rl":
            command += ["--updates", str(job.updates)]
    else:
        command = [
            "--stage",
            job.kind,
            "--seed",
            str(job.seed),
            "--out",
            str(job.directory),
            "--settings",
            str(job.directory / "settings.json"),
        ]
        command += (
            ["--bc-updates", str(job.updates)]
            if job.kind == "bc"
            else ["--start", str(job.start), "--updates", str(job.updates)]
        )
        if spec.envs is not None:
            command += ["--envs", str(spec.envs)]
    return ["-m", "lean.train", *command, "--wandb", spec.wandb]


def rating_agents(spec: Spec, jobs: list[Job]) -> list[tuple[str, str]]:
    """(label, lean.eval agent) of the rating: the anchor, then every RL run (and every BC
    when include_bc)."""
    agents = [(spec.rating.anchor, spec.rating.anchor)]
    for job in jobs:
        if job.kind == "rl" or spec.rating.include_bc:
            agents.append((job.label, f"net:{job.final}:{spec.rating.weights}"))
    return agents


def rating_settings_path(spec: Spec) -> Path:
    """The rating's --settings file: the spec's game (its base's game section)."""
    return spec.rating.store.parent / "settings.json"


def rating_game(spec: Spec):
    """The rating's game config: the spec's game section with the standard spawn (as lean.eval
    --settings reads it)."""
    from lean import game
    from lean.train import with_settings

    configured = with_settings(game.GameConfig(), spec.settings(None)["game"])
    return dataclasses.replace(configured, training_spawn=False)


def rating_commands(spec: Spec, jobs: list[Job]) -> list[list[str]]:
    """lean.eval's ladder per rating size (n against n), in the spec's game: games chosen by
    expected information until every member's standard error is within target_elo or the
    size's budget is spent; its tables go beside the store (ladder-NvN.csv)."""
    agents = [agent for _, agent in rating_agents(spec, jobs)]
    return [
        [
            "-m",
            "lean.eval",
            "ladder",
            str(spec.rating.store),
            *agents,
            "--sizes",
            str(entry.size),
            "--target-elo",
            str(spec.rating.target_elo),
            "--budget",
            str(entry.budget),
            "--anchor",
            spec.rating.anchor,
            "--settings",
            str(rating_settings_path(spec)),
            "--out",
            str(spec.rating.store.parent),
        ]
        for entry in spec.rating.sizes
    ]


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def commit() -> str:
    """The repository's HEAD commit."""
    return subprocess.run(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def traceability_problems(spec: Spec) -> list[str]:
    """Why the runs would not trace to one committed spec: the spec outside the repository or
    not committed as it is, or tracked files changed."""
    problems = []
    try:
        relative = spec.path.relative_to(REPOSITORY)
    except ValueError:
        return [f"the spec {spec.path} is not in the repository {REPOSITORY}"]
    tracked = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-files", "--error-unmatch", str(relative)],
        capture_output=True,
        text=True,
    )
    if tracked.returncode != 0:
        problems.append(f"the spec {relative} is not committed")
    changed = subprocess.run(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if changed:
        problems.append("tracked files have uncommitted changes:\n" + changed)
    return problems


class Manifest:
    """<root>/manifest.json: the experiment's spec and commit, and every job's record."""

    def __init__(self, spec: Spec):
        self.path = spec.root / MANIFEST
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.data.setdefault("experiment", spec.name)
        self.data.setdefault("jobs", {})
        self.data["spec"] = str(spec.path)
        self.data["spec_sha256"] = spec.sha256
        self.data["stage"] = spec.stage
        self.spec = spec

    def started(self) -> bool:
        """Whether any job has left "pending"."""
        return any(record["status"] != "pending" for record in self.data["jobs"].values())

    def record_experiment(self) -> None:
        """Record the experiment's seeds, baseline, primary comparison and screened arms."""
        spec = self.spec
        self.data["seeds"] = list(spec.seeds)
        self.data["baseline"] = spec.baseline
        self.data["primary"] = dataclasses.asdict(spec.primary)
        self.data["screened"] = [str(path) for path in spec.screened]
        self.data["screened_arms"] = screened_arms(spec)

    def spec_problems(self, jobs: list[Job]) -> list[str]:
        """Where the spec differs from what the manifest recorded of a started experiment:
        settings hashes, baseline, seeds (a started confirm takes no added seeds)."""
        problems = self.conflicts(jobs)
        if not self.started():
            return problems
        recorded_baseline = self.data.get("baseline")
        if recorded_baseline is not None and recorded_baseline != self.spec.baseline:
            problems.append(
                f"baseline: recorded {recorded_baseline!r}, the spec's now {self.spec.baseline!r}"
            )
        recorded_seeds = self.data.get("seeds")
        if recorded_seeds is not None and recorded_seeds != list(self.spec.seeds):
            added = sorted(set(self.spec.seeds) - set(recorded_seeds))
            if self.spec.stage == "confirm":
                problems.append(
                    f"seeds: recorded {recorded_seeds}, the spec's now {list(self.spec.seeds)}"
                    + (f" (added {added}: a started confirm takes no added seeds)" if added else "")
                )
            elif set(recorded_seeds) - set(self.spec.seeds):
                problems.append(
                    f"seeds: recorded {recorded_seeds}, the spec's now {list(self.spec.seeds)} "
                    "(seeds removed from a started experiment)"
                )
        return problems

    def job(self, job: Job) -> dict:
        return self.data["jobs"].setdefault(
            job.label,
            dict(
                kind=job.kind,
                arm=job.arm,
                seed=job.seed,
                directory=str(job.directory),
                settings_hash=job.hash,
                status="pending",
                attempts=[],
            ),
        )

    def conflicts(self, jobs: list[Job]) -> list[str]:
        """Jobs whose recorded settings hash differs from the spec's now (the spec changed
        under a run that has started)."""
        problems = []
        for job in jobs:
            record = self.data["jobs"].get(job.label)
            started = record is not None and record["status"] != "pending"
            if started and record["settings_hash"] != job.hash:
                problems.append(
                    f"{job.label}: recorded settings hash {record['settings_hash']}, the spec's "
                    f"now {job.hash} (start a new experiment instead of changing a started one)"
                )
        return problems

    def save(self) -> None:
        write_json(self.path, self.data)


@contextlib.contextmanager
def gpu_lock(path: Path):
    """flock on `path` (the lock `flock data/gpu.lock CMD` takes); yields its descriptor, which
    the job inherits so the lock is held while either lives."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        print(f"{now()} waiting for the GPU lock {path}", flush=True)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield descriptor
    finally:
        os.close(descriptor)


class Stop:
    """SIGTERM / SIGINT: passed on to the job in progress, and no further job starts."""

    def __init__(self):
        self.requested = False
        self.process = None
        self.previous = {
            number: signal.signal(number, self.handle) for number in (signal.SIGTERM, signal.SIGINT)
        }

    def handle(self, number, frame) -> None:
        self.requested = True
        print(f"{signal.Signals(number).name}: stopping the job in progress", flush=True)
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)

    def restore(self) -> None:
        for number, handler in self.previous.items():
            signal.signal(number, handler)


def launch(arguments: list[str], log: Path, lock: Path, stop: Stop) -> int:
    """`python ARGUMENTS` in its own scope in bnb.slice under the GPU lock, its output appended
    to `log`; its exit code."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock(lock) as descriptor, open(log, "a") as output:
        if stop.requested:
            return -signal.SIGTERM
        command = [*SLICE, sys.executable, *arguments]
        output.write(f"# {now()} {' '.join(command)}\n")
        output.flush()
        stop.process = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=REPOSITORY,
            pass_fds=(descriptor,),
        )
        code = stop.process.wait()
        stop.process = None
        return code


def manifest_problems(spec: Spec) -> list[str]:
    """Why the spec does not match its experiment's manifest (analyse refuses then): no
    manifest, another experiment or stage, settings hashes, baseline or seeds changed."""
    path = spec.root / MANIFEST
    if not path.exists():
        return [f"no manifest at {path} (the experiment has not run)"]
    recorded = json.loads(path.read_text())
    problems = []
    for key, now_value in (("experiment", spec.name), ("stage", spec.stage)):
        if recorded.get(key) != now_value:
            problems.append(f"{key}: recorded {recorded.get(key)!r}, the spec's {now_value!r}")
    problems += Manifest(spec).spec_problems(plan(spec))
    for key in ("baseline", "seeds"):
        if key not in recorded:
            problems.append(f"{key}: not recorded in the manifest")
    return problems


def describe(spec: Spec, jobs: list[Job]) -> str:
    """The plan as text: each job's status, folder and command, then the rating."""
    lines = [
        f"experiment {spec.name} ({spec.stage}), spec {spec.path} (sha256 {spec.sha256[:12]})",
        f"root {spec.root}; seeds {list(spec.seeds)}; arms "
        + ", ".join(f"{arm.name} (bc {arm.bc})" for arm in spec.arms),
        f"GPU lock {spec.lock}; seed ledger {spec.ledger}",
    ]
    for job in jobs:
        lines.append(f"  [{status_of(job):8}] {job.label}  settings {job.hash}  {job.directory}")
        lines.append(f"             python {' '.join(train_command(spec, job))}")
    lines.append(f"  rating: store {spec.rating.store}, csv {spec.rating.csv}")
    for command in rating_commands(spec, jobs):
        lines.append(f"             python {' '.join(command)}")
    return "\n".join(lines)


def run(
    spec: Spec,
    *,
    dry_run: bool = False,
    train: bool = True,
    rate: bool = True,
    launcher=launch,
    traced: bool = True,
    allow_mixed_commits: bool = False,
) -> int:
    """Run the plan's unfinished training jobs in order (`train`), then the rating (`rate`);
    0 when everything finished. `dry_run` prints the plan only. `launcher(arguments, log,
    lock, stop)` runs one job; `traced` refuses a spec or tree that is not committed and
    records the commit (tests pass their own launcher and traced=False). A commit other than
    the experiment's earlier ones is refused unless `allow_mixed_commits`."""
    jobs = plan(spec)
    if dry_run:
        print(describe(spec, jobs))
        return 0
    problems = traceability_problems(spec) if traced else []
    manifest = Manifest(spec)
    problems += manifest.spec_problems(jobs)
    head = commit() if traced else "untraced"
    earlier = manifest.data.get("commits", [])
    if earlier and head not in earlier and not allow_mixed_commits:
        problems.append(
            f"commit {head} differs from the experiment's earlier runs ({', '.join(earlier)}): "
            "one experiment's runs trace to one commit (allow_mixed_commits / "
            "--allow-mixed-commits to continue anyway)"
        )
    if problems:
        print("refusing to run:\n" + "\n".join(f"  {problem}" for problem in problems))
        return 2
    spec.root.mkdir(parents=True, exist_ok=True)
    record_seeds(spec, now())
    manifest.data.setdefault("commits", [])
    if head not in manifest.data["commits"]:
        manifest.data["commits"].append(head)
    manifest.record_experiment()
    manifest.save()
    stop = Stop()
    try:
        for job in jobs if train else []:
            record = manifest.job(job)
            state = status_of(job)
            if state == "finished":
                record["status"] = "finished"
                manifest.save()
                continue
            if job.start is not None and not job.start.exists():
                print(f"{job.label}: its BC {job.start} is missing; stopping")
                record["status"] = "blocked"
                manifest.save()
                return 1
            if stop.requested:
                break
            if state == "pending":
                job.directory.mkdir(parents=True, exist_ok=True)
                write_json(job.directory / "settings.json", job.settings)
                write_json(
                    job.directory / "experiment.json",
                    dict(
                        experiment=spec.name,
                        stage=spec.stage,
                        spec=str(spec.path),
                        spec_sha256=spec.sha256,
                        label=job.label,
                        settings_hash=job.hash,
                        **job.identity,
                    ),
                )
            arguments = train_command(spec, job)
            attempt = dict(
                commit=head, command=["python", *arguments], started=now(), resumed=state
            )
            record["attempts"].append(attempt)
            record["status"] = "running"
            manifest.save()
            print(f"{now()} {job.label}: {state}, running ({job.directory})", flush=True)
            code = launcher(arguments, job.directory / "train.log", spec.lock, stop)
            attempt.update(finished=now(), exit_code=code)
            if status_of(job) == "finished":
                record["status"] = "finished"
            elif stop.requested:
                record["status"] = "stopped"
            else:
                record["status"] = "failed"
            manifest.save()
            print(f"{now()} {job.label}: {record['status']} (exit {code})", flush=True)
            if record["status"] != "finished":
                return 1
        if stop.requested:
            return 1
        if rate:
            unfinished = [job.label for job in jobs if status_of(job) != "finished"]
            if unfinished:
                print(f"rating waits for every run; unfinished: {', '.join(unfinished)}")
                return 1
            return rate_jobs(spec, jobs, manifest, stop, launcher, traced)
        return 0
    finally:
        stop.restore()


def rate_jobs(
    spec: Spec, jobs: list[Job], manifest: Manifest, stop: Stop, launcher, traced: bool
) -> int:
    """The rating's ladders (GPU jobs), then the ratings CSV from the store."""
    record = manifest.data.setdefault("rating", dict(attempts=[]))
    write_json(rating_settings_path(spec), {"game": spec.settings(None)["game"]})
    for arguments in rating_commands(spec, jobs):
        attempt = dict(command=["python", *arguments], started=now())
        record["attempts"].append(attempt)
        manifest.save()
        code = launcher(arguments, spec.rating.store.parent / "rating.log", spec.lock, stop)
        attempt.update(finished=now(), exit_code=code)
        manifest.save()
        if code != 0:
            record["status"] = "stopped" if stop.requested else "failed"
            manifest.save()
            return 1
    if traced:
        write_ratings(spec, jobs)
    record["status"] = "finished"
    record["csv"] = str(spec.rating.csv)
    manifest.save()
    return 0


def write_ratings(spec: Spec, jobs: list[Job]) -> None:
    """The ratings CSV (agent, size, rating, se): per rating size a Bradley-Terry fit over the
    store's games among the experiment's agents (lean.eval's Elo, the anchor at 1000)."""
    import torch

    from lean.eval import Evaluator, Store
    from lean.eval.__main__ import parse_agent

    store = Store(str(spec.rating.store))
    evaluator = Evaluator(store, rating_game(spec), device=torch.device("cpu"))
    agents, labelled = [], {}
    for label, text in rating_agents(spec, jobs):
        agent = parse_agent(text, store)
        agents.append(agent)
        labelled[agent.id] = label
    anchor = parse_agent(spec.rating.anchor, store)
    rows = []
    for entry in spec.rating.sizes:
        sizes = (entry.size, entry.size)
        for identity, rating, error in evaluator.elo(sizes, anchor, agents):
            rows.append((labelled[identity], entry.size, rating, error))
    spec.rating.csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.rating.csv.with_name(spec.rating.csv.name + ".tmp")
    with open(temporary, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("agent", "size", "rating", "se"))
        writer.writerows(rows)
    temporary.replace(spec.rating.csv)
    print(f"{now()} ratings: {spec.rating.csv} ({len(rows)} rows)", flush=True)
