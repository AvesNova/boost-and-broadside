"""The arms results page: every configuration rated against its control, pooled over seeds,
written from the rating pool, the run manifest and the state registry (never by hand).

    python -m lean.eval arms [--pool DIR] [--out FILE]

A rated run is an RL checkpoint's averaged (ema) weights in the pool (`sd_elo.Pool.read`),
placed in its run by the manifest's directory (docs/rewrite/runs.md). A pair is an arm and
its control at one step each:

- explicit: the decision agents of every arm test report (`POOL/*/report.json` of
  `lean.eval rate --arm ... --control ...`);
- derived, for an arm with no report: the rated run with the same BC and RL seeds, at the
  same step, with an earlier state (a smaller highest state number), and the fewest settings
  different (ties: the earliest state). A repeat (B4AR4A.2) is neither arm nor control, and a
  run with the same settings is a replicate, not a control.

A configuration is the arm's settings (each stage's state without the budget settings
run.bc_updates and run.rl_updates, and its start: from BC, or a fork of a parent
configuration at a step) against its control's, at the two steps. Each seed gives one gap
arm - control per size from the pool's plain fit at that size (lean.eval.leaderboard).

Seed noise: configurations with two or more seeds estimate the training spread of a single
seed's gap per size, sigma^2 = sum over configurations of (sum (d - mean)^2 - (k - 1)/k sum
SE^2) / sum (k - 1), for k seeds with gaps d and rating errors SE (for two seeds,
((d1 - d2)^2 - SE1^2 - SE2^2) / 2). A configuration's gap is the mean over its n seeds, with
error sqrt(sigma^2 / n + sum SE^2 / n^2), and a 99% t interval with the pooled degrees of
freedom; its verdict is the arm test's (lean.eval.rate.arm_verdict) on those intervals.

Runs whose checkpoints sit (same file hash) in a `data/runs-invalid-*` directory are left
out, and so are their games' agents.

Each rated run's speed, machine, shared GPU time, training health, FLOPs and standing come from
lean.eval.arms_metrics: the main table shows speed and FLOPs per agent step, a short section
per configuration the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from scipy import stats

from lean.eval import arms_metrics
from lean.eval.arms_metrics import RunMeasures
from lean.eval.leaderboard import SIZES, fit_size, game_config, write_atomic
from lean.eval.planner import Z99
from lean.eval.rate import arm_verdict
from lean.eval.sd_elo import ANCHOR, Pool
from lean.eval.store import file_hash
from lean.runcodes import manifest
from lean.runcodes.codes import RunCode, parse, seed_letter
from lean.runcodes.names import format_value, names, stage_terms, tag_text
from lean.runcodes.registry import Registry
from lean.runcodes.settings import stage_keys

REPOSITORY = Path(__file__).resolve().parents[2]
BASE = REPOSITORY.parent
DEFAULT_POOL = BASE / "data" / "ratings"
QUEUE_JOBS = BASE / "data" / "queue" / "jobs"
PAGE_PATH = REPOSITORY / "docs" / "rewrite" / "arms-results.md"
# Budget settings: a longer or shorter run of the same configuration.
BUDGET_KEYS = ("run.bc_updates", "run.rl_updates")
BUDGET_TAGS = ("+bc_updates=", "+rl_updates=")
CHECKPOINT_STEPS = re.compile(r"^rl_(\d+)\.pt$")
CODE_IN_TEXT = re.compile(r"B\d+[A-Z](?:R\d+[A-Z])?")


# ------------------------------------------------------------------ statistics


def pooled_sigma(groups: list[list[tuple[float, float]]]) -> tuple[float | None, int]:
    """(sigma, degrees of freedom): the training spread of one seed's gap from groups of
    replicate gaps (gap, rating error), each group one configuration's seeds. Groups of one
    add nothing; sigma is None without any replicate, and 0 when the rating errors explain
    the whole spread."""
    numerator, freedom = 0.0, 0
    for group in groups:
        count = len(group)
        if count < 2:
            continue
        mean = sum(gap for gap, _ in group) / count
        spread = sum((gap - mean) ** 2 for gap, _ in group)
        rating = sum(error**2 for _, error in group)
        numerator += spread - (count - 1) / count * rating
        freedom += count - 1
    if freedom == 0:
        return None, 0
    return math.sqrt(max(0.0, numerator / freedom)), freedom


def critical(freedom: int) -> float:
    """The two-sided 99% critical value: Student's t with `freedom` degrees of freedom, the
    normal's without any."""
    return float(stats.t.ppf(0.995, freedom)) if freedom > 0 else Z99


def size_verdict(value: float, error: float, factor: float) -> str:
    """win, loss or level (the interval value +- factor x error covers 0)."""
    if value - factor * error > 0:
        return "win"
    if value + factor * error < 0:
        return "loss"
    return "level"


@dataclass(frozen=True)
class Average:
    """The seed average of one size: gap, error (training and rating noise), the seeds it
    averages and the verdict."""

    gap: float
    error: float
    seeds: int
    verdict: str


def seed_average(
    gaps: list[tuple[float, float]], sigma: float | None, freedom: int
) -> Average | None:
    """The mean gap over seeds with the error sqrt(sigma^2 / n + sum SE^2 / n^2) and the
    verdict at 99% (t with `freedom`; rating noise alone when sigma is unknown)."""
    if not gaps:
        return None
    count = len(gaps)
    mean = sum(gap for gap, _ in gaps) / count
    variance = sum(error**2 for _, error in gaps) / count**2
    if sigma is not None:
        variance += sigma**2 / count
    error = math.sqrt(variance)
    return Average(mean, error, count, size_verdict(mean, error, critical(freedom)))


# ------------------------------------------------------------------ runs and settings


@dataclass(frozen=True)
class Run:
    """An RL run of the manifest: its code, absolute directory, manifest status, resolved
    config file (may be empty) and whether the manifest marks it invalid."""

    code: RunCode
    directory: Path
    status: str
    config: str
    invalid: bool

    @property
    def text(self) -> str:
        return str(self.code)

    @property
    def newest_state(self) -> int:
        return max(self.code.bc_number, self.code.rl_number)


def manifest_runs(rows: list[manifest.Row], base: Path = BASE) -> list[Run]:
    """The manifest's RL runs."""
    runs = []
    for row in rows:
        code = parse(row.code)
        if not code.is_rl or not row.directory:
            continue
        directory = Path(row.directory)
        runs.append(
            Run(
                code=code,
                directory=directory if directory.is_absolute() else base / directory,
                status=row.status,
                config=row.config,
                invalid="INVALID" in row.status,
            )
        )
    return runs


def stage_settings(registry: Registry, code: RunCode) -> dict[str, object]:
    """The settings of a run that define its configuration: "bc:" + each BC-stage setting
    of its BC state and "rl:" + each RL-stage setting of its RL state, budget left out."""
    settings = {}
    for stage, number in (("bc", code.bc_number), ("rl", code.rl_number)):
        state = registry.full(number)
        for key in stage_keys(state, stage, registry.mapping):
            if key not in BUDGET_KEYS:
                settings[f"{stage}:{key}"] = state[key]
    return settings


def differing(arm: dict, control: dict) -> dict[str, dict[str, tuple]]:
    """Per setting (without its stage) the stages where arm and control differ, each with
    (arm value, control value); a value a side lacks is None."""
    result: dict[str, dict[str, tuple]] = defaultdict(dict)
    for key in sorted(set(arm) | set(control)):
        if arm.get(key) != control.get(key):
            stage, name = key.split(":", 1)
            result[name][stage] = (arm.get(key), control.get(key))
    return dict(result)


def difference_words(arm: dict, control: dict) -> list[str]:
    """The settings the arm changes from its control in words: "game token cross (control
    default)", with "BC" or "RL" first when only one stage's value differs or the stages
    differ in different ways."""
    phrases = []
    for key, stages in differing(arm, control).items():
        name = key.split(".", 1)[1].replace("_", " ")
        values = {json.dumps(value, default=str): value for value in stages.values()}
        if set(stages) == {"bc", "rl"} and len(values) == 1:
            ((arm_value, control_value),) = values.values()
            phrases.append(
                f"{name} {format_value(arm_value)} (control {format_value(control_value)})"
            )
            continue
        for stage, (arm_value, control_value) in sorted(stages.items()):
            phrases.append(
                f"{stage.upper()} {name} {format_value(arm_value)} "
                f"(control {format_value(control_value)})"
            )
    return phrases


def configuration_name(registry: Registry, code: RunCode) -> str:
    """The tags of a run's stages against the baseline (lean.runcodes.names), budget left
    out: one tag text when the stages agree, else bc:... -> rl:..."""
    texts = []
    for stage, number in (("bc", code.bc_number), ("rl", code.rl_number)):
        terms = [
            term
            for term in stage_terms(registry, number, stage)
            if not term.tag.startswith(BUDGET_TAGS)
        ]
        texts.append(tag_text(terms))
    if texts[0] == texts[1]:
        return texts[0]
    return f"bc:{texts[0]} → rl:{texts[1]}"


def steps_text(steps: int) -> str:
    return f"{steps / 1e6:.1f}M"


def seeds_text(code: RunCode) -> str:
    """A run's seed letters: one letter when BC and RL share the seed, else BC→RL."""
    bc, rl = seed_letter(code.bc_seed), seed_letter(code.rl_seed)
    return bc if bc == rl else f"{bc}→{rl}"


# ------------------------------------------------------------------ rated runs and pairs


@dataclass(frozen=True)
class Rated:
    """A run's averaged weights at one step, rated in the pool as `agent`."""

    run: Run
    steps: int
    agent: str

    @property
    def key(self) -> tuple[str, int]:
        return self.run.text, self.steps


@dataclass
class Pair:
    arm: Rated
    control: Rated
    source: str  # the report's directory name, or "derived"


def owning_run(runs: list[Run], checkpoint: Path) -> Run | None:
    """The run whose directory holds `checkpoint` (the deepest such directory)."""
    best = None
    for run in runs:
        if checkpoint.is_relative_to(run.directory) and (
            best is None or len(run.directory.parts) > len(best.directory.parts)
        ):
            best = run
    return best


def invalid_copies(base: Path = BASE) -> list[Path]:
    """The `data/runs-invalid-*` directories (runs moved there are left out)."""
    return sorted((base / "data").glob("runs-invalid-*"))


def is_invalid_file(checkpoint: Path, digest: str, copies: list[Path], base: Path) -> bool:
    """Whether the checkpoint file with this hash was moved to an invalid-runs directory."""
    runs = base / "data" / "runs"
    if not checkpoint.is_relative_to(runs):
        return False
    relative = checkpoint.relative_to(runs)
    for directory in copies:
        moved = directory / relative
        if moved.is_file() and file_hash(str(moved)) == digest:
            return True
    return False


def checkpoint_steps(checkpoint: Path, digest: str) -> int | None:
    """The environment steps of an RL checkpoint: from an rl_<steps>.pt name, else read
    from the file when it is still the one rated (same hash); None for a BC checkpoint or a
    file that is gone or replaced."""
    match = CHECKPOINT_STEPS.match(checkpoint.name)
    if match:
        return int(match.group(1))
    if not checkpoint.is_file() or file_hash(str(checkpoint)) != digest:
        return None
    from lean.learn.weights import load_checkpoint

    content = load_checkpoint(checkpoint, device="cpu")
    if content.get("stage") != "rl":
        return None
    return int(content["steps"])


@dataclass
class Collected:
    """The rated runs (one agent per run and step), the agents left out and why."""

    rated: dict[tuple[str, int], Rated] = field(default_factory=dict)
    by_agent: dict[str, tuple[str, int]] = field(default_factory=dict)
    invalid_agents: int = 0
    unplaced_agents: int = 0


def collect_rated(
    pool: Pool, runs: list[Run], games: dict[str, int], base: Path = BASE
) -> Collected:
    """Every averaged-weights RL agent of the pool, placed in its run and step; one agent
    per run and step (the one with the most games)."""
    copies = invalid_copies(base)
    collected = Collected()
    candidates: dict[tuple[str, int], list[tuple[int, str, Run]]] = defaultdict(list)
    for identity, specs in pool.agents.items():
        for spec in specs:
            if spec.get("weights") != "ema":
                continue
            checkpoint = Path(spec["checkpoint"])
            if not checkpoint.is_absolute():
                checkpoint = base / checkpoint
            if checkpoint.name.startswith("bc"):
                continue
            digest = spec.get("file_hash", "")
            if is_invalid_file(checkpoint, digest, copies, base):
                collected.invalid_agents += 1
                continue
            run = owning_run(runs, checkpoint)
            steps = checkpoint_steps(checkpoint, digest) if run is not None else None
            if run is None or steps is None:
                collected.unplaced_agents += 1
                continue
            candidates[run.text, steps].append((games.get(identity, 0), identity, run))
    for key, options in candidates.items():
        options.sort(key=lambda option: (-option[0], option[1]))
        _, identity, run = options[0]
        collected.rated[key] = Rated(run, key[1], identity)
        for _, other, _ in options:
            collected.by_agent[other] = key
    return collected


def report_pairs(pool_directory: Path, collected: Collected) -> list[Pair]:
    """The arm tests' decision pairs from `POOL/*/report.json`, for agents placed in runs;
    a pair rated again (a second report, e.g. more games at some sizes) counts once."""
    pairs = []
    seen = set()
    for path in sorted(pool_directory.glob("*/report.json")):
        report = json.loads(path.read_text())
        decision = report.get("decision")
        if not decision or report.get("dry_run"):
            continue
        keys = [collected.by_agent.get(agent) for agent in decision]
        if None in keys or tuple(keys) in seen:
            continue
        seen.add(tuple(keys))
        arm, control = (collected.rated[key] for key in keys)
        pairs.append(Pair(arm, control, path.parent.name))
    return pairs


def settings_distance(arm: dict, control: dict) -> int:
    """The number of settings (stage aside) whose values differ."""
    return len(differing(arm, control))


def derived_control(arm: Rated, rated: list[Rated], settings: dict[str, dict]) -> Rated | None:
    """The control of an arm without a report: same seeds and step, an earlier state, the
    fewest settings different and at least one (ties: the earliest state); None if none."""
    code = arm.run.code
    if code.repeat > 1:
        return None
    best, best_rank = None, None
    for candidate in rated:
        other = candidate.run.code
        if (
            candidate.steps != arm.steps
            or other.repeat > 1
            or (other.bc_seed, other.rl_seed) != (code.bc_seed, code.rl_seed)
            or candidate.run.newest_state >= arm.run.newest_state
        ):
            continue
        distance = settings_distance(settings[arm.run.text], settings[candidate.run.text])
        if distance == 0:
            continue
        rank = (distance, candidate.run.newest_state, other.rl_number, other.bc_number)
        if best_rank is None or rank < best_rank:
            best, best_rank = candidate, rank
    return best


def all_pairs(pool_directory: Path, collected: Collected, settings: dict[str, dict]) -> list[Pair]:
    """Explicit pairs first; then a derived pair for each rated arm step without one."""
    pairs = report_pairs(pool_directory, collected)
    explicit = {pair.arm.key for pair in pairs}
    seen = {(pair.arm.key, pair.control.key) for pair in pairs}
    rated = sorted(collected.rated.values(), key=lambda item: item.key)
    for arm in rated:
        if arm.key in explicit:
            continue
        control = derived_control(arm, rated, settings)
        if control is not None and (arm.key, control.key) not in seen:
            pairs.append(Pair(arm, control, "derived"))
            seen.add((arm.key, control.key))
    return pairs


# ------------------------------------------------------------------ configurations


def start_of(run: Run, runs: list[Run], repository: Path = REPOSITORY) -> tuple[Run, int] | None:
    """(parent run, step) when the run's RL stage starts from another run's RL checkpoint
    (a fork, from the resolved config's meta.start); None when it starts from BC."""
    if not run.config:
        return None
    path = Path(run.config)
    path = path if path.is_absolute() else repository / path
    if not path.is_file():
        return None
    start = json.loads(path.read_text()).get("meta", {}).get("start")
    if not start:
        return None
    match = CHECKPOINT_STEPS.match(Path(start).name)
    if not match:
        return None
    start_path = Path(start)
    start_path = start_path if start_path.is_absolute() else BASE / start_path
    parent = owning_run(runs, start_path)
    return None if parent is None else (parent, int(match.group(1)))


def recipe(run: Run, runs: list[Run], settings: dict[str, dict], depth: int = 0) -> str:
    """A configuration's identity: its settings and its start (a fork's parent recipe and
    step), as JSON."""
    start = start_of(run, runs) if depth < 8 else None
    parent = None
    if start is not None:
        parent_run, steps = start
        if parent_run.text in settings:
            parent = [recipe(parent_run, runs, settings, depth + 1), steps]
    return json.dumps([sorted(settings[run.text].items()), parent], default=str)


@dataclass
class Configuration:
    """An arm configuration against its control at the two steps, with its seeds' pairs."""

    arm_recipe: str
    control_recipe: str
    arm_steps: int
    control_steps: int
    pairs: list[Pair] = field(default_factory=list)
    gaps: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    averages: dict[int, Average | None] = field(default_factory=dict)
    verdict: dict = field(default_factory=dict)
    seed_verdicts: list[tuple[str, str]] = field(default_factory=list)


def group_pairs(pairs: list[Pair], runs: list[Run], settings: dict[str, dict]):
    """The configurations of the pairs, in the order of the arm's newest state and step."""
    groups: dict[tuple, Configuration] = {}
    for pair in pairs:
        key = (
            recipe(pair.arm.run, runs, settings),
            recipe(pair.control.run, runs, settings),
            pair.arm.steps,
            pair.control.steps,
        )
        if key not in groups:
            groups[key] = Configuration(*key)
        groups[key].pairs.append(pair)
    configurations = list(groups.values())
    for configuration in configurations:
        configuration.pairs.sort(key=lambda pair: pair.arm.run.text)
    configurations.sort(
        key=lambda item: (
            min(pair.arm.run.newest_state for pair in item.pairs),
            item.pairs[0].arm.run.text,
            item.arm_steps,
        )
    )
    return configurations


# ------------------------------------------------------------------ the whole report


@dataclass
class Results:
    generated_at: str
    pool: Path
    stores: dict
    fit_ids: dict[int, str]
    sigma: dict[int, tuple[float | None, int]]
    configurations: list[Configuration]
    baselines: list[Rated]
    ratings: dict[tuple[str, int], dict[int, tuple[float, float]]]
    unrated: list[Run]
    invalid_runs: list[Run]
    invalid_agents: int
    unplaced_agents: int
    jobs: list[tuple[str, str]]
    runs: list[Run]
    registry: Registry
    pair_sources: dict[str, int]
    measures: dict[tuple[str, int], RunMeasures] = field(default_factory=dict)


def open_jobs(directory: Path = QUEUE_JOBS) -> list[tuple[str, str]]:
    """(job name, running|pending) of the queue's open jobs: a script without a .done or
    .failed marker, running while it has a .running marker."""
    jobs = []
    if not directory.is_dir():
        return jobs
    for script in sorted(directory.glob("*.sh")):
        if any(script.with_name(script.name + end).exists() for end in (".done", ".failed")):
            continue
        running = script.with_name(script.name + ".running").exists()
        jobs.append((script.stem, "running" if running else "pending"))
    return jobs


def jobs_of(codes: set[str], jobs: list[tuple[str, str]]) -> list[str]:
    """The open jobs naming one of `codes`, as "name (state)"."""
    return [f"{name} ({state})" for name, state in jobs if set(CODE_IN_TEXT.findall(name)) & codes]


def build(
    pool_directory: Path = DEFAULT_POOL,
    manifest_path: Path = manifest.MANIFEST_PATH,
    registry: Registry | None = None,
    base: Path = BASE,
    jobs_directory: Path = QUEUE_JOBS,
    measure: bool = True,
) -> Results:
    """Everything the page shows, read from the pool, the manifest and the registry; with
    `measure` each rated run's speed, health, FLOPs and standing (lean.eval.arms_metrics)."""
    registry = registry or Registry.load()
    runs = manifest_runs(manifest.read_rows(manifest_path), base)
    settings = {run.text: stage_settings(registry, run.code) for run in runs}
    pool = Pool.read(pool_directory, game_config())
    fits = {size: fit_size(pool, size) for size in SIZES}
    games: dict[str, int] = defaultdict(int)
    for result in fits.values():
        for member, count in result.member_games().items():
            games[member] += count
    collected = collect_rated(pool, runs, games, base)
    pairs = all_pairs(pool_directory, collected, settings)
    configurations = group_pairs(pairs, runs, settings)

    def gap(pair: Pair, size: int) -> tuple[float, float] | None:
        try:
            return fits[size].gap(pair.arm.agent, pair.control.agent)
        except ValueError:
            return None

    for configuration in configurations:
        for size in SIZES:
            configuration.gaps[size] = [
                value for value in (gap(pair, size) for pair in configuration.pairs) if value
            ]
        for pair in configuration.pairs:
            single = {}
            for size in SIZES:
                value = gap(pair, size)
                single[size] = (
                    (None, None)
                    if value is None
                    else (size_verdict(value[0], value[1], Z99), value[0])
                )
            mark = "" if pair.source == "derived" else " [report]"
            configuration.seed_verdicts.append(
                (seeds_text(pair.arm.run.code), arm_verdict(single)["verdict"] + mark)
            )
    configurations = [item for item in configurations if any(item.gaps.values())]
    sigma = {size: pooled_sigma([item.gaps[size] for item in configurations]) for size in SIZES}
    for configuration in configurations:
        results = {}
        for size in SIZES:
            average = seed_average(configuration.gaps[size], *sigma[size])
            configuration.averages[size] = average
            results[size] = (None, None) if average is None else (average.verdict, average.gap)
        configuration.verdict = arm_verdict(results)
    in_pairs = {pair.arm.key for pair in pairs} | {pair.control.key for pair in pairs}
    baselines = sorted(
        (item for item in collected.rated.values() if item.key not in in_pairs),
        key=lambda item: (item.run.newest_state, item.run.text, item.steps),
    )
    ratings = {}
    for item in collected.rated.values():
        ratings[item.key] = {
            size: fits[size].rating(item.agent) for size in SIZES if fits[size].rated(item.agent)
        }
    rated_runs = {item.run.text for item in collected.rated.values()}
    unrated = [run for run in runs if run.text not in rated_runs and not run.invalid]
    sources: dict[str, int] = defaultdict(int)
    for pair in (pair for item in configurations for pair in item.pairs):
        sources["derived" if pair.source == "derived" else "report"] += 1
    measures = {}
    if measure:
        measures = arms_metrics.measure_runs(
            sorted(collected.rated.values(), key=lambda item: item.key),
            pool,
            fits,
            ANCHOR,
            base,
            base / "data" / "queue" / "runner.log",
        )
    return Results(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        pool=pool_directory,
        stores=pool.stores,
        fit_ids={size: fits[size].id for size in SIZES},
        sigma=sigma,
        configurations=configurations,
        baselines=baselines,
        ratings=ratings,
        unrated=unrated,
        invalid_runs=[run for run in runs if run.invalid],
        invalid_agents=collected.invalid_agents,
        unplaced_agents=collected.unplaced_agents,
        jobs=open_jobs(jobs_directory),
        runs=runs,
        registry=registry,
        pair_sources=dict(sources),
        measures=measures,
    )


# ------------------------------------------------------------------ the page


def cell(text: str) -> str:
    """A table cell: pipes escaped, no newlines."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def gap_cell(average: Average | None) -> str:
    if average is None:
        return "not rated"
    return f"{average.gap:+.0f} ±{average.error:.0f} {average.verdict}"


def rating_cell(rating: tuple[float, float] | None) -> str:
    return "" if rating is None else f"{rating[0]:.0f} ±{rating[1]:.0f}"


def agent_steps_text(agent_steps: float) -> str:
    return f"{agent_steps / 1e9:.1f}B" if agent_steps >= 1e9 else f"{agent_steps / 1e6:.0f}M"


def budget_text(items: list[Rated], runs: list[Run], measures: dict | None = None) -> str:
    """The RL environment steps rated (with the RL agent steps when the first run's log has
    them) and, for forks, the parent runs and the step they fork at."""
    text = f"RL {steps_text(items[0].steps)}"
    run = (measures or {}).get(items[0].key)
    if run is not None and run.agent_steps:
        text += f" ({agent_steps_text(run.agent_steps)} agent steps)"
    starts = [start_of(item.run, runs) for item in items]
    if starts[0] is not None:
        parents = "/".join(parent.text for parent, _ in starts if parent is not None)
        text += f", fork of {parents} at {steps_text(starts[0][1])}"
    return text


def verdict_text(verdict: dict) -> str:
    text = verdict["verdict"]
    if verdict.get("missing"):
        text += " (no " + ", ".join(f"{size}v{size}" for size in verdict["missing"]) + ")"
    elif verdict.get("close"):
        text += " (close)"
    return text


# ------------------------------------------------------------------ measures on the page

MACHINE_SHORT = {"laptop": "laptop", "box": "box", "server": "server", "box5090": "5090 box"}


def machine_short(measures: RunMeasures | None) -> str | None:
    """A run's main machine in one word or the recorded GPU; None without a speed."""
    if measures is None or measures.speed is None:
        return None
    machine = measures.speed.machine
    return MACHINE_SHORT.get(machine.key, machine.label)


def thousands(value: float) -> str:
    return f"{value / 1000:.1f}k"


def flops_text(value: float) -> str:
    """FLOPs with an SI prefix: 8.3M, 2.1P."""
    for factor, prefix in ((1e18, "E"), (1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M")):
        if value >= factor:
            return f"{value / factor:.1f}{prefix}"
    return f"{value:.0f}"


def side_speeds(items: list[Rated], measures: dict, agent: bool) -> dict[str, float]:
    """Per machine (one word) the mean of the runs' median agent steps per second (`agent`)
    or environment steps per second."""
    found: dict[str, list[float]] = defaultdict(list)
    for item in items:
        run = measures.get(item.key)
        machine = machine_short(run)
        if machine is not None:
            found[machine].append(run.speed.agent_median if agent else run.speed.median)
    return {machine: sum(values) / len(values) for machine, values in found.items()}


def speed_cell(configuration: Configuration, measures: dict) -> str:
    """Arm against control, agent steps per second (median over the RL updates, mean over
    seeds; environment steps per second, marked "env", when a log lacks agent steps), with
    the machine; the ratio when both ran on the same single machine; "shared" when a run
    overlapped another GPU job."""
    items = [pair.arm for pair in configuration.pairs] + [
        pair.control for pair in configuration.pairs
    ]
    logged = [measures.get(item.key) for item in items]
    agent = all(run is None or run.speed is None or run.speed.agent_median for run in logged)
    arm = side_speeds([pair.arm for pair in configuration.pairs], measures, agent)
    control = side_speeds([pair.control for pair in configuration.pairs], measures, agent)
    if not arm and not control:
        return "no log"

    def side(speeds: dict[str, float]) -> str:
        return ", ".join(f"{thousands(value)} {machine}" for machine, value in speeds.items())

    if len(arm) == 1 and arm.keys() == control.keys():
        ((machine, arm_value),) = arm.items()
        text = (
            f"{thousands(arm_value)} vs {thousands(control[machine])} {machine} "
            f"(×{arm_value / control[machine]:.2f})"
        )
    else:
        text = f"{side(arm) or 'no log'} vs {side(control) or 'no log'}"
    if not agent:
        text += " env"
    if any((run := measures.get(item.key)) and run.shared for item in items):
        text += " shared"
    return text


def baseline_speed(run: RunMeasures, machine: str) -> str:
    """A run's median agent steps per second (environment steps per second, marked "env",
    for a log without agent steps) with its machine."""
    if run.speed.agent_median:
        return f"{thousands(run.speed.agent_median)} {machine}"
    return f"{thousands(run.speed.median)} {machine} env"


def flops_cell(configuration: Configuration, measures: dict) -> str:
    """Inference FLOPs per agent step, arm against control (the first seed's of each)."""
    arm = measures.get(configuration.pairs[0].arm.key)
    control = measures.get(configuration.pairs[0].control.key)
    arm_value = None if arm is None else arm.inference_flops
    control_value = None if control is None else control.inference_flops
    if arm_value is None:
        return "not measured"
    if control_value is None:
        return f"{flops_text(arm_value)} (control not measured)"
    if abs(arm_value - control_value) < 0.5:
        return f"{flops_text(arm_value)} (same)"
    return (
        f"{flops_text(arm_value)} vs {flops_text(control_value)} (×{arm_value / control_value:.2f})"
    )


def run_label(item: Rated, measures: dict) -> str:
    """The run code, with "(suspect)" when its training health is out of range."""
    run = measures.get(item.key)
    suspect = run is not None and run.health is not None and run.health.suspect
    return item.run.text + (" (suspect)" if suspect else "")


def health_text(run: RunMeasures | None) -> str:
    if run is None or run.health is None:
        return "no log"
    health = run.health
    if health.suspect:
        return "suspect: " + ", ".join(health.reasons)
    parts = []
    if health.kl_first is not None:
        parts.append(f"kl_first {health.kl_first:.1e}")
    if health.outcome_explained_variance is not None:
        parts.append(f"EV {health.outcome_explained_variance:.3f}")
    if health.entropy is not None:
        parts.append(f"entropy {health.entropy:.2f}")
    return "ok (" + ", ".join(parts) + ")"


def standing_text(entry: dict | None) -> str:
    """Elo ±error #rank/members and the win rate against the scripted yardstick."""
    if not entry:
        return ""
    parts = []
    if "rating" in entry:
        parts.append(
            f"{entry['rating']:.0f} ±{entry['error']:.0f} #{entry['rank']}/{entry['members']}"
        )
    if "scripted_win_rate" in entry:
        parts.append(f"{100 * entry['scripted_win_rate']:.0f}% vs scripted")
    return ", ".join(parts)


def run_row(role: str, item: Rated, measures: dict) -> list[str]:
    """One run's row of a configuration's table."""
    run = measures.get(item.key)
    speed = None if run is None else run.speed
    if speed is None:
        speed_parts = ["no log", "", "", "", ""]
    else:
        machine = speed.machine.label + (f" (also {', '.join(speed.mixed)})" if speed.mixed else "")
        rate = (
            f"{speed.agent_median:,.0f} agent ({speed.median:,.0f} env)"
            if speed.agent_median
            else f"{speed.median:,.0f} env"
        )
        hours = (
            f"{speed.hours_per_1b_agent_steps:.2f} (agent), {speed.hours_per_100m:.2f} (env, 100M)"
            if speed.agent_median
            else f"{speed.hours_per_100m:.2f} (env, 100M)"
        )
        speed_parts = [
            f"{rate} on {machine}",
            hours,
            "" if speed.peak_gib is None else f"{speed.peak_gib:.2f}",
            "/".join(speed.power_profiles),
        ]
        speed_parts.append("unknown" if run.shared is None else ("; ".join(run.shared) or "no"))
    if run is None or run.inference_flops is None:
        flops = ["", "", "", "" if run is None else run.flops_note]
    else:
        flops = [
            f"{run.parameters:,}",
            flops_text(run.inference_flops),
            "" if run.training_flops is None else flops_text(run.training_flops),
            run.flops_note,
        ]
    standing = {} if run is None else run.standing
    return [
        f"{role} {item.run.text} at {steps_text(item.steps)}",
        *speed_parts,
        health_text(run),
        *flops,
        *(standing_text(standing.get(size)) for size in SIZES),
    ]


RUN_TABLE_HEADER = (
    "| Run | Steps/s (median, machine) | Hours per 1B agent steps (100M env) | Peak GiB | "
    "Power profile | Shared | "
    "Health | Parameters | FLOPs per agent step | Training FLOPs | Note | 1v1 | 4v4 | 16v16 | "
    "64v64 |"
)


def configuration_section(number: int, configuration: Configuration, results: Results) -> list[str]:
    """A configuration's short section: per seed verdicts, open jobs and a row per run."""
    pairs = configuration.pairs
    arms_text = ", ".join(pair.arm.run.text for pair in pairs)
    controls_text = ", ".join(pair.control.run.text for pair in pairs)
    codes = {pair.arm.run.text for pair in pairs} | {pair.control.run.text for pair in pairs}
    jobs = ", ".join(jobs_of(codes, results.jobs)) or "none"
    per_seed = "; ".join(f"{seeds}: {verdict}" for seeds, verdict in configuration.seed_verdicts)
    lines = [
        f"### {number}. {arms_text} against {controls_text} "
        f"(RL {steps_text(configuration.arm_steps)})",
        "",
        f"Per seed: {per_seed}. Open jobs: {jobs}.",
        "",
        RUN_TABLE_HEADER,
        "|" + "---|" * RUN_TABLE_HEADER.count(" | ") + "---|",
    ]
    seen = set()
    for role, item in [("arm", pair.arm) for pair in pairs] + [
        ("control", pair.control) for pair in pairs
    ]:
        if item.key in seen:
            continue
        seen.add(item.key)
        row = run_row(role, item, results.measures)
        lines.append("| " + " | ".join(cell(text) for text in row) + " |")
    return lines + [""]


def render(results: Results) -> str:
    registry, runs = results.registry, results.runs
    stores = ", ".join(
        f"{name} ({counts['eligible']} games)" for name, counts in sorted(results.stores.items())
    )
    fits = ", ".join(f"{size}v{size} {fit}" for size, fit in results.fit_ids.items())
    lines = [
        "# Arms results",
        "",
        "<!-- Generated by `python -m lean.eval arms`; edits here are overwritten. -->",
        "",
        f"Generated at {results.generated_at} from the pool `{results.pool}`: {stores}; "
        f"fits {fits}.",
        "",
        "What has been tried and how it did: one row per configuration (an arm against its "
        "control), pooled over seeds. Regenerate with `.venv/bin/python -m lean.eval arms` "
        "(CPU, a few seconds); `lean.eval rate` regenerates it after every rating into the "
        "default pool. To add a run, register it in [runs.md](runs.md) (`python -m "
        "lean.runcodes register`) and rate it; nothing here is typed by hand.",
        "",
        "How to read it:",
        "",
        "- Gaps are Elo, arm minus control, of the averaged (ema) weights, from the pool's "
        "plain fit at each size (`lean.eval gap`). Each seed pairs an arm run with the control "
        "run of the same seeds; a cell is the mean over seeds ± one standard error that "
        "includes seed-to-seed training noise (below), and the word is the 99% verdict "
        "(Student's t with the pooled degrees of freedom).",
        "- Verdict: the arm test's rule (`lean.eval.rate`): a winner wins at 64v64 and loses "
        'at none of 1v1, 4v4, 16v16; "close" rests on a level result. Per seed: the same '
        "rule on rating noise alone (how `lean.eval rate` decides), on today's fit; [report] marks "
        "a pair taken from an arm test's report.",
        "- Pairs come from the arm tests' reports (`data/ratings/*/report.json`) or, for runs "
        "rated before those, are derived: the rated run with the same seeds and step, an "
        "earlier state and the fewest settings different. Changes are the arm's settings "
        "against that control (budget settings aside; the budget column has the steps rated, "
        "environment and agent, and the fork start).",
        "- Seeds are run-code letters (A is seed 0); B→C is BC seed B, RL seed C.",
        "- Speed: each run's median agent steps per second (`agent_steps_per_second` in "
        "train.log; a game with more ships per side costs more agent steps per environment step, "
        "so agent steps compare runs at different game sizes) over its RL updates up to the "
        "rated step (the median ignores compile warm-up and slow updates), the mean "
        'over seeds, arm vs control, with the machine ("env": a log without agent steps, '
        "environment steps per second); the ratio when both ran on one machine. "
        "**Speeds compare only within one machine**: the laptop (RTX 4070 Laptop GPU), the "
        "rented box (2x RTX 5070, one run per GPU, two runs at once sharing its CPU), the rented "
        '4-GPU server (RTX 5060 Ti). "shared": a run overlapped another GPU job on its GPU '
        "(run.log intervals and the laptop queue's runner.log).",
        "- FLOPs per agent step: one tick of the network for one team's view at 4v4 (8 ship "
        "slots, the map's field slots), divided by its 4 ships, counted by "
        "`torch.utils.flop_counter` on the CPU with the run's ModelConfig. Network matrix work "
        "only (no simulation, no memory-bound operations such as the recurrent scan); attention "
        "grows with the ship count, so larger games cost more per ship. Training FLOPs: the "
        "learner's forward and backward per view and tick x (BC + RL steps up to the rated "
        "step) x views per environment (1 + self-play share) x epochs.",
        "- (suspect): a run whose training log has nan/inf, skipped steps, or ends with "
        "kl_first above 1e-3, outcome explained variance below 0.9 or entropy outside 0.1 to "
        "2.5 (healthy runs: kl_first 5e-5 to 1.6e-4, EV 0.96 to 0.99, entropy 0.5 to 1.2).",
        "- Below the table, a short section per configuration: per seed verdicts, open jobs "
        "and per run the speed, hours per 1B agent steps, peak GPU memory, power profile (recorded "
        "since the trainer writes machine.json; earlier runs unknown), shared GPU, health, "
        "parameters and FLOPs, and the absolute standing per size: Elo of the averaged weights "
        "± error, its rank in that size's leaderboard (#rank/rated members) and the win rate "
        "against the scripted yardstick in the pool's games.",
        "",
        "## Seed noise",
        "",
        "Training spread of one seed's gap (sigma), pooled over configurations rated on two or "
        "more seeds: sigma² = Σ(Σ(d − mean)² − (k − 1)/k ΣSE²) / Σ(k − 1).",
        "",
        "| Size | sigma (Elo) | Degrees of freedom |",
        "|---|---|---|",
    ]
    for size, (sigma, freedom) in results.sigma.items():
        value = "no replicates" if sigma is None else f"{sigma:.0f}"
        lines.append(f"| {size}v{size} | {value} | {freedom} |")
    lines += [
        "",
        "## Configurations against their controls",
        "",
        "| # | Arm runs | Control runs | Configuration | Change against the control | Budget | "
        "Seeds | 1v1 | 4v4 | 16v16 | 64v64 | Verdict | Speed (agent steps/s) | "
        "FLOPs per agent step |",
        "|" + "---|" * 14,
    ]
    sections: list[str] = []
    for number, configuration in enumerate(results.configurations, 1):
        pairs = configuration.pairs
        arm = pairs[0].arm
        control = pairs[0].control
        settings_arm = stage_settings(registry, arm.run.code)
        settings_control = stage_settings(registry, control.run.code)
        change = "; ".join(difference_words(settings_arm, settings_control)) or "none"
        budget = budget_text([pair.arm for pair in pairs], runs, results.measures)
        if control.steps != arm.steps or start_of(control.run, runs) is not None:
            budget += (
                f"; control {budget_text([pair.control for pair in pairs], runs, results.measures)}"
            )
        measures = results.measures
        row = [
            str(number),
            ", ".join(run_label(pair.arm, measures) for pair in pairs),
            ", ".join(run_label(pair.control, measures) for pair in pairs),
            f"`{configuration_name(registry, arm.run.code)}`",
            change,
            budget,
            f"{len(pairs)} ({', '.join(seeds_text(pair.arm.run.code) for pair in pairs)})",
            *(gap_cell(configuration.averages.get(size)) for size in SIZES),
            verdict_text(configuration.verdict),
            speed_cell(configuration, measures),
            flops_cell(configuration, measures),
        ]
        lines.append("| " + " | ".join(cell(text) for text in row) + " |")
        sections += configuration_section(number, configuration, results)
    sources = results.pair_sources
    lines += [
        "",
        f"{sources.get('report', 0)} pairs from arm-test reports (marked [report]), "
        f"{sources.get('derived', 0)} derived. Pairs with no gap at any size (rated only in "
        "unequal-size games) are not shown. Speeds compare only within one machine; FLOPs are "
        "network matrix work at 4v4 (see How to read it).",
        "",
        "## Per configuration",
        "",
        "Numbered as in the table above. Steps/s is the run's median over its RL updates up to "
        "the rated step, in agent steps and environment steps; hours per 1B agent steps at "
        "that rate (per 100M environment steps for a log without agent steps). A standing "
        "cell is Elo ± error, #rank/rated members at that size, and the win rate against the "
        "scripted yardstick.",
        "",
        *sections,
        "## Rated runs without a control",
        "",
        "Rated in the pool but neither arm nor control of a pair: baselines, the first run of a "
        "seed, repeats, extensions. Elo of the averaged weights (the yardstick at 1000).",
        "",
        "| Run | Configuration | Budget | 1v1 | 4v4 | 16v16 | 64v64 | Agent steps/s | Health | "
        "Manifest status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in results.baselines:
        rating = results.ratings.get(item.key, {})
        run = results.measures.get(item.key)
        machine = machine_short(run)
        row = [
            item.run.text,
            f"`{configuration_name(registry, item.run.code)}`",
            budget_text([item], runs, results.measures),
            *(rating_cell(rating.get(size)) for size in SIZES),
            "no log" if machine is None else baseline_speed(run, machine),
            health_text(run),
            item.run.status,
        ]
        lines.append("| " + " | ".join(cell(text) for text in row) + " |")
    lines += [
        "",
        "## Tried but not rated",
        "",
        "RL runs in the manifest with no rated checkpoint in the pool (dropped, cancelled, "
        "running or queued).",
        "",
        "| Run | Name | Manifest status | Open jobs |",
        "|---|---|---|---|",
    ]
    for run in results.unrated:
        row = [
            run.text,
            names(run.code, registry).medium,
            run.status,
            ", ".join(jobs_of({run.text}, results.jobs)),
        ]
        lines.append("| " + " | ".join(cell(text) for text in row) + " |")
    lines += [
        "",
        "## Decisions",
        "",
        "The decisions taken on these results, with their reasons, are in the "
        "[queue log](queue.md#log) and [arms-todo.md](arms-todo.md) (dated decisions and open "
        "items); every run's row, verdict and rating output is in [runs.md](runs.md).",
        "",
        "## Left out",
        "",
    ]
    invalid = (
        ", ".join(
            run.text
            + (
                f" (open jobs: {', '.join(found)})"
                if (found := jobs_of({run.text}, results.jobs))
                else ""
            )
            for run in results.invalid_runs
        )
        or "none"
    )
    copies = ", ".join(f"`data/{path.name}`" for path in invalid_copies()) or "none"
    lines.append(
        f"Invalid runs (manifest status INVALID): {invalid}. Their checkpoints moved to "
        f"{copies}; {results.invalid_agents} pool agents with those files' hashes are left out "
        "of every table. A retrain at the same directory is rated as a new agent and counts."
    )
    lines.append("")
    lines.append(
        f"{results.unplaced_agents} averaged-weights RL agents of the pool are in no manifest "
        "run or have no readable step (a file replaced since it was rated), and are left out."
    )
    return "\n".join(lines) + "\n"


def write_page(pool_directory: Path = DEFAULT_POOL, output: Path = PAGE_PATH, **options) -> Results:
    results = build(pool_directory, **options)
    write_atomic(output, render(results))
    return results


def refresh_after_rating(pool_directory: Path, log=print) -> None:
    """Regenerates the page after a rating into the default pool; a failure is logged and
    never stops the rating."""
    if Path(pool_directory).resolve() != DEFAULT_POOL.resolve():
        return
    try:
        write_page(pool_directory)
        log(f"arms results page written: {PAGE_PATH}")
    except Exception as error:  # the page must never fail a rating
        log(f"arms results page not written: {type(error).__name__}: {error}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lean.eval arms",
        description="Write the arms results page from the pool, the manifest and the registry.",
    )
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--out", type=Path, default=PAGE_PATH)
    arguments = parser.parse_args(argv)
    results = write_page(arguments.pool, arguments.out)
    sigma = ", ".join(
        f"{size}v{size} {'n/a' if value is None else f'{value:.0f}'} (df {freedom})"
        for size, (value, freedom) in results.sigma.items()
    )
    print(
        f"{arguments.out}: {len(results.configurations)} configurations, "
        f"{len(results.baselines)} without a control, {len(results.unrated)} not rated; "
        f"sigma {sigma}"
    )
