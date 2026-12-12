"""Per-run measurements for the arms results page (lean.eval.arms): speed, machine, training
health, network FLOPs and absolute standing, read from the run directories, the queue's logs,
the run configs and the rating pool. Nothing here touches a GPU or writes a rating store.

Speed: the median `steps_per_second` over a run's RL updates up to the rated step (from its
train.log update lines; the median ignores compile warm-up and occasional slow updates), and
the hours per 100M environment steps at that rate. A process start in the log (a `model:` line,
or a `resume:` line before it) begins a segment; a repeated update (a resume from an earlier
checkpoint) keeps its last line.

Machine: per segment, from DIR/machine.json when the trainer recorded the start
(lean.learn.machine), else from the paths in the log: /workspace/ is the rented box (2x RTX
5070, one run per GPU), /home/ the laptop (RTX 4070 Laptop GPU); a run under
data/remote/server4 ran on the rented 4-GPU server (4x RTX 5060 Ti), under data/remote/gpu5090
on the rented RTX 5090 box. The power profile is known only from machine.json.

Shared: a run overlapped another GPU job on the same GPU: on the laptop another run's
run.log interval or a queue job (data/queue/runner.log: jobs and the filler); on the box
another run.log interval on the same box GPU. Only from run.log intervals on the run's
machine (each machine's own clock); None when the run has none.

Health: over the RL updates up to the rated step, any nan or inf in the update and detail
lines, the skipped steps, and the last update's policy/kl_first, critic/explained_variance/
outcome and policy entropy; suspect outside HEALTH_LIMITS.

FLOPs (torch.utils.flop_counter on the CPU, the configuration's ModelConfig from the rated
checkpoint, 4v4: 8 ship slots and the game's field slots): parameters; inference per agent
step (one team's view, one tick, `Policy.step`, divided by its 4 ships); training per sample
tick (`Policy.sequence` forward and backward, per view and tick). Network matrix work only.
A run's training FLOPs = per sample tick x environment steps (BC and RL up to the rated step) x
learner views per environment (1 + self_play_share) x epochs. Cached by the model settings'
hash in data/cache/arms-flops.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
BASE = REPOSITORY.parent
FLOPS_CACHE = BASE / "data" / "cache" / "arms-flops.json"
RUNNER_LOG = BASE / "data" / "queue" / "runner.log"
# Bumped when the measurement changes, so a cached entry is measured again.
FLOPS_VERSION = 1
TEAM_SIZE = 4

# Training health: a run is suspect when any is out of its range. Healthy runs (B4AR4A,
# B16CR16C, B22CR22C, ...) end with kl_first 5e-5 to 1.6e-4, outcome explained variance 0.96 to
# 0.99, entropy 0.48 to 1.21 and no skipped step; the invalid runs of 2026-12-10 (B16BR16B,
# B22BR22B) end with kl_first 0.33 and 0.48, explained variance -0.20 and 0.29, entropy 0.002
# and 3.46, over 11,000 skipped steps and nan in their lines.
HEALTH_LIMITS = dict(kl_first_maximum=1e-3, outcome_minimum=0.9, entropy_range=(0.1, 2.5))

MACHINES = {
    "laptop": "laptop (RTX 4070 Laptop GPU)",
    "box": "rented box (RTX 5070)",
    "server": "rented 4-GPU server (RTX 5060 Ti)",
    "box5090": "rented RTX 5090 box",
}
UPDATE_LINE = re.compile(r"^(bc|rl) update (\d+) steps (\d+) ")
DETAIL_LINE = re.compile(r"^(bc|rl) update (\d+) detail (.*)$")
NOT_FINITE = re.compile(r"(?<![\w/])-?(nan|inf)\b", re.IGNORECASE)
RUN_LOG_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (.*)$")
RUNNER_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) ([^:]+): (\S+)")
BOX_GPU = re.compile(r"\bon (?:box )?gpu (\d+)\b")
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


# ------------------------------------------------------------------ the training log


def field_value(line: str, name: str) -> str | None:
    """The value after `name=` or `name ` in an update line, None when absent."""
    match = re.search(r"(?:^| )" + re.escape(name) + r"[ =](\S+)", line)
    return None if match is None else match.group(1)


def number(text: str | None) -> float | None:
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


@dataclass
class Update:
    """One logged update: its stage, index, environment steps after it, rate, peak memory,
    the update and detail lines, and the log segment (process start) it came from."""

    stage: str
    index: int
    steps: int
    steps_per_second: float | None
    peak_gib: float | None
    line: str
    segment: int
    detail: str = ""
    agent_steps: int | None = None
    agent_steps_per_second: float | None = None


@dataclass
class TrainingLog:
    """A run's train.log: its updates by (stage, index) (the last line of each) and per
    segment its machine key from the log's paths (None when no path says)."""

    path: Path
    updates: dict[tuple[str, int], Update] = field(default_factory=dict)
    segment_machines: list[str | None] = field(default_factory=list)
    segment_first_steps: list[tuple[str, int] | None] = field(default_factory=list)


def path_machine(line: str) -> str | None:
    """The machine a path in a log line names: /workspace/ the rented box, /home/ the laptop."""
    if "/workspace/" in line:
        return "box"
    if "/home/" in line:
        return "laptop"
    return None


def read_training_log(path: Path) -> TrainingLog:
    log = TrainingLog(path)
    segment = -1
    previous_resume = False
    for line in path.read_text(errors="replace").splitlines():
        starts = line.startswith("resume:") or (line.startswith("model:") and not previous_resume)
        previous_resume = line.startswith("resume:")
        if starts or segment < 0:
            segment += 1
            log.segment_machines.append(None)
            log.segment_first_steps.append(None)
        if log.segment_machines[segment] is None and (
            ".venv/" in line or ": checkpoint /" in line or ": saved /" in line
        ):
            log.segment_machines[segment] = path_machine(line)
        match = UPDATE_LINE.match(line)
        if match:
            stage, index, steps = match.group(1), int(match.group(2)), int(match.group(3))
            logged_agent_steps = number(field_value(line, "agent_steps"))
            agent_steps = None if logged_agent_steps is None else int(logged_agent_steps)
            log.updates[stage, index] = Update(
                stage,
                index,
                steps,
                number(field_value(line, "steps_per_second")),
                number(field_value(line, "peak_allocated_gib")),
                line,
                segment,
                agent_steps=agent_steps,
                agent_steps_per_second=number(field_value(line, "agent_steps_per_second")),
            )
            if log.segment_first_steps[segment] is None:
                log.segment_first_steps[segment] = (stage, steps)
            continue
        match = DETAIL_LINE.match(line)
        if match:
            update = log.updates.get((match.group(1), int(match.group(2))))
            if update is not None and update.segment == segment:
                update.detail = match.group(3)
    return log


def training_log_path(directory: Path, code: str = "", base: Path = BASE) -> Path | None:
    """The run's training log: DIR/train.log; else DIR.log beside it (the rented servers'
    layout); else the parent's train.log when it names this directory (a chain's log); else
    the box's copy data/queue/box-logs/CODE.log."""
    own = directory / "train.log"
    if own.is_file():
        return own
    beside = directory.parent / f"{directory.name}.log"
    if beside.is_file():
        return beside
    parent = directory.parent / "train.log"
    if parent.is_file() and str(directory) in parent.read_text(errors="replace"):
        return parent
    box = base / "data" / "queue" / "box-logs" / f"{code}.log"
    if code and box.is_file():
        return box
    return None


def rl_updates(log: TrainingLog, steps: int) -> list[Update]:
    """The RL updates up to `steps` environment steps, in order."""
    found = [item for (stage, _), item in log.updates.items() if stage == "rl"]
    return sorted((item for item in found if item.steps <= steps), key=lambda item: item.index)


# ------------------------------------------------------------------ machines


def read_machine_starts(directory: Path) -> list[dict]:
    from lean.learn.machine import read_starts

    return read_starts(directory)


def directory_machine(directory: Path, base: Path = BASE) -> str | None:
    """The machine of a run directory under data/remote: the 4-GPU server or the 5090 box."""
    remote = base / "data" / "remote"
    if directory.is_relative_to(remote / "server4"):
        return "server"
    if directory.is_relative_to(remote / "gpu5090"):
        return "box5090"
    return None


def start_for_segment(starts: list[dict], first: tuple[str, int] | None) -> dict | None:
    """The machine.json start of a log segment: the latest start of the same stage whose
    steps precede the segment's first update."""
    if first is None:
        return None
    stage, steps = first
    best = None
    for entry in starts:
        if entry.get("stage") == stage and int(entry.get("steps", -1)) < steps:
            if best is None or int(entry["steps"]) >= int(best["steps"]):
                best = entry
    return best


@dataclass
class SegmentMachine:
    key: str  # laptop, box, server, box5090, or a recorded GPU name
    label: str
    power_profile: str
    hostname: str = ""


def segment_machine(
    log: TrainingLog, segment: int, starts: list[dict], fixed: str | None
) -> SegmentMachine:
    """The machine of one log segment: machine.json's record, else the run directory's
    (data/remote), else the log's paths; "unknown" when nothing says."""
    entry = start_for_segment(starts, log.segment_first_steps[segment])
    if entry is not None and entry.get("gpu"):
        hostname = entry.get("hostname", "")
        return SegmentMachine(
            f"{hostname}:{entry['gpu']}",
            f"{hostname} ({entry['gpu']})" if hostname else entry["gpu"],
            entry.get("power_profile") or "unknown",
            hostname,
        )
    key = fixed or log.segment_machines[segment] or "unknown"
    return SegmentMachine(key, MACHINES.get(key, "unknown machine"), "unknown")


# ------------------------------------------------------------------ shared GPU time


@dataclass(frozen=True)
class Interval:
    """A GPU job's time on one machine and GPU (`gpu` "" on the laptop), its name."""

    start: datetime
    end: datetime
    machine: str
    gpu: str
    name: str


def run_log_intervals(directory: Path, name: str, now: datetime) -> list[Interval]:
    """The run.log's start-to-end intervals: "on box gpu N" / "on gpu N" lines are on the box
    (its own clock), the others on the laptop. A start ("start", "extend", "resume") without an
    end ends at the next start; the last one, on the laptop, at the training log's last write
    (`now` while it is being written), on the box at `now`. Other lines ("rated") are not GPU
    time of the run, nor are its ratings ("rating start", "rated")."""
    path = directory / "run.log"
    if not path.is_file():
        return []
    intervals, open_start = [], None
    for line in path.read_text(errors="replace").splitlines():
        match = RUN_LOG_LINE.match(line)
        if not match:
            continue
        when, text = datetime.strptime(match.group(1), TIME_FORMAT), match.group(2)
        if not re.search(r"\b(start|extend|resume|end)\b", text) or "rat" in text:
            continue
        if re.search(r"\bend\b", text):
            if open_start is not None:
                start, machine, gpu = open_start
                intervals.append(Interval(start, when, machine, gpu, name))
                open_start = None
            continue
        if open_start is not None:  # a start without an end: it ended at the next start
            start, machine, gpu = open_start
            intervals.append(Interval(start, when, machine, gpu, name))
        gpu_match = BOX_GPU.search(text)
        open_start = (when, "box", gpu_match.group(1)) if gpu_match else (when, "laptop", "")
    if open_start is not None:
        start, machine, gpu = open_start
        end = now
        log = training_log_path(directory)
        if machine == "laptop" and log is not None:
            end = max(start, min(now, datetime.fromtimestamp(log.stat().st_mtime)))
        intervals.append(Interval(start, end, machine, gpu, name))
    return intervals


def runner_intervals(path: Path, now: datetime) -> list[Interval]:
    """The laptop queue's GPU jobs from runner.log: each job from its start to its done or
    FAILED line (or the runner's next start), the filler from started to stopping."""
    if not path.is_file():
        return []
    intervals: list[Interval] = []
    open_jobs: dict[str, datetime] = {}
    for line in path.read_text(errors="replace").splitlines():
        match = RUNNER_LINE.match(line)
        if not match:
            continue
        when = datetime.strptime(match.group(1), TIME_FORMAT)
        job, word = match.group(2).strip(), match.group(3)
        if job == "runner" and word == "start":
            for name, start in open_jobs.items():
                intervals.append(Interval(start, when, "laptop", "", name))
            open_jobs.clear()
        elif word in ("start", "started"):
            open_jobs[job] = when
        elif job in open_jobs and word in ("done", "FAILED", "stopping"):
            intervals.append(Interval(open_jobs.pop(job), when, "laptop", "", job))
    for name, start in open_jobs.items():
        intervals.append(Interval(start, now, "laptop", "", name))
    return intervals


def overlap_minutes(first: Interval, second: Interval) -> float:
    seconds = (min(first.end, second.end) - max(first.start, second.start)).total_seconds()
    return max(0.0, seconds / 60)


def shared_with(
    own: list[Interval], others: list[Interval], code: str, minimum_minutes: float = 5.0
) -> list[str] | None:
    """The names of other GPU jobs on the same machine and GPU that overlap the run's own
    intervals by more than `minimum_minutes`; None when the run has no interval. A queue job
    named for the run (its own training job) is not another job."""
    if not own:
        return None
    found = []
    for mine in own:
        for other in others:
            if other.name == code or code in other.name:
                continue
            if (other.machine, other.gpu) != (mine.machine, mine.gpu):
                continue
            if overlap_minutes(mine, other) > minimum_minutes and other.name not in found:
                found.append(other.name)
    return found


# ------------------------------------------------------------------ one run's measures


@dataclass
class Health:
    updates: int
    not_finite: bool
    skipped_steps: int
    kl_first: float | None
    outcome_explained_variance: float | None
    entropy: float | None
    reasons: list[str]

    @property
    def suspect(self) -> bool:
        return bool(self.reasons)


def health_of(updates: list[Update], limits: dict = HEALTH_LIMITS) -> Health | None:
    """The training health of these updates (the module's docstring); None without any."""
    if not updates:
        return None
    last = updates[-1]
    not_finite = any(NOT_FINITE.search(item.line + " " + item.detail) for item in updates)
    skipped = sum(int(number(field_value(item.line, "skipped_steps")) or 0) for item in updates)
    kl_first = number(field_value(last.detail, "policy/kl_first"))
    outcome = number(field_value(last.detail, "critic/explained_variance/outcome"))
    entropy = number(field_value(last.line, "entropy"))
    reasons = []
    if not_finite:
        reasons.append("nan/inf")
    if skipped:
        reasons.append(f"{skipped} skipped steps")
    if kl_first is not None and not kl_first <= limits["kl_first_maximum"]:
        reasons.append(f"kl_first {kl_first:.3g}")
    if outcome is not None and not outcome >= limits["outcome_minimum"]:
        reasons.append(f"outcome EV {outcome:.2f}")
    low, high = limits["entropy_range"]
    if entropy is not None and not low <= entropy <= high:
        reasons.append(f"entropy {entropy:.3g}")
    return Health(len(updates), not_finite, skipped, kl_first, outcome, entropy, reasons)


@dataclass
class Speed:
    """A run's median RL environment steps per second on its main machine (the one most of the
    updates up to the rated step ran on), the hours per 100M environment steps at that rate,
    the same median in agent steps per second (None for logs without the field), the machines,
    power profiles and peak memory."""

    median: float
    updates: int
    machine: SegmentMachine
    mixed: list[str]
    power_profiles: list[str]
    peak_gib: float | None
    agent_median: float | None = None

    @property
    def hours_per_100m(self) -> float:
        return 1e8 / self.median / 3600

    @property
    def hours_per_1b_agent_steps(self) -> float | None:
        if not self.agent_median:
            return None
        return 1e9 / self.agent_median / 3600


def speed_of(
    log: TrainingLog, updates: list[Update], starts: list[dict], fixed: str | None
) -> Speed | None:
    rated = [item for item in updates if item.steps_per_second]
    if not rated:
        return None
    by_machine: dict[str, list[Update]] = {}
    machines: dict[str, SegmentMachine] = {}
    for item in rated:
        machine = segment_machine(log, item.segment, starts, fixed)
        by_machine.setdefault(machine.key, []).append(item)
        machines[machine.key] = machine
    main = max(by_machine, key=lambda key: len(by_machine[key]))
    peaks = [item.peak_gib for item in updates if item.peak_gib is not None]
    agent_rates = [
        item.agent_steps_per_second for item in by_machine[main] if item.agent_steps_per_second
    ]
    return Speed(
        median=statistics.median(item.steps_per_second for item in by_machine[main]),
        updates=len(by_machine[main]),
        machine=machines[main],
        mixed=sorted(machines[key].label for key in by_machine if key != main),
        power_profiles=sorted({machine.power_profile for machine in machines.values()}),
        peak_gib=max(peaks) if peaks else None,
        agent_median=statistics.median(agent_rates)
        if len(agent_rates) == len(by_machine[main])
        else None,
    )


@dataclass
class RunMeasures:
    """Everything measured for one run at one rated step; None where it is not derivable."""

    log: Path | None = None
    agent_steps: int | None = None  # RL agent steps at the rated step (None: old log)
    speed: Speed | None = None
    health: Health | None = None
    shared: list[str] | None = None
    parameters: int | None = None
    inference_flops: float | None = None
    training_flops: float | None = None
    flops_note: str = ""
    standing: dict[int, dict] = field(default_factory=dict)


# ------------------------------------------------------------------ FLOPs


def run_config(path_text: str, repository: Path = REPOSITORY) -> dict | None:
    """A run's resolved config (docs/rewrite/run-configs/*.json), None when missing."""
    if not path_text:
        return None
    path = Path(path_text)
    path = path if path.is_absolute() else repository / path
    try:
        return json.loads(path.read_text())
    except OSError, ValueError:
        return None


def settings_key(model_settings: dict) -> str:
    text = json.dumps([FLOPS_VERSION, TEAM_SIZE, model_settings], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def measure_flops(model_config) -> dict:
    """Parameters and FLOPs of a ModelConfig on the CPU at 4v4 (the module's docstring)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from lean.contract import FIELD_FEATURES, GLOBAL_FEATURES, JOINT, SHIP_FEATURES
    from lean.eval.leaderboard import game_config
    from lean.game.core import field_slots
    from lean.model import Policy
    from lean.model.privileged import PRIVILEGED_COLUMNS
    from lean.model.state_critic import STATE_COLUMNS

    slots, fields = 2 * TEAM_SIZE, field_slots(game_config())
    envs, ticks = 4, 8
    generator = torch.Generator().manual_seed(0)

    def observation(lead: tuple[int, ...]):
        from types import SimpleNamespace

        mask = torch.ones(*lead, slots, dtype=torch.bool)
        return SimpleNamespace(
            ship=torch.randn(*lead, slots, SHIP_FEATURES, generator=generator),
            pos=(torch.rand(*lead, slots, 2, generator=generator) - 0.5) * 6000.0,
            heading=(torch.rand(*lead, slots, generator=generator) - 0.5) * 6.28,
            key_mask=mask,
            own=torch.arange(slots).expand(*lead, slots) < TEAM_SIZE,
            globals=torch.randn(*lead, GLOBAL_FEATURES, generator=generator),
            field=torch.randn(*lead, fields, FIELD_FEATURES, generator=generator),
            field_pos=(torch.rand(*lead, fields, 2, generator=generator) - 0.5) * 6000.0,
            visible=torch.ones(*lead, slots, dtype=torch.bool),
            since_seen=torch.zeros(*lead, slots),
            pending=torch.randint(0, JOINT, (*lead, slots), generator=generator),
            field_mask=torch.ones(*lead, fields, dtype=torch.bool),
        )

    torch.manual_seed(0)
    policy = Policy(model_config)
    carry = policy.initial_carry(envs, slots, "cpu")
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        policy.step(observation((envs,)), carry, acting_only=True)
    inference = counter.get_total_flops() / (envs * TEAM_SIZE)
    extra = {}
    record = model_config.critic_record
    if record is not None:
        columns = len(STATE_COLUMNS if record == "state" else PRIVILEGED_COLUMNS)
        extra["privileged"] = torch.rand(ticks, envs, slots, columns, generator=generator)
    if model_config.opponent_win_rate_critic:
        extra["opponent_win_rate"] = torch.rand(ticks, envs, generator=generator)
    with FlopCounterMode(display=False) as counter:
        outputs = policy.sequence(
            observation((ticks, envs)),
            carry,
            torch.zeros(ticks, envs, dtype=torch.bool),
            **extra,
        )
        loss = sum(
            output.float().sum()
            for output in outputs
            if isinstance(output, torch.Tensor) and output.requires_grad
        )
        loss.backward()
    training = counter.get_total_flops() / (ticks * envs)
    return dict(
        parameters=sum(parameter.numel() for parameter in policy.parameters()),
        inference_flops_per_agent_step=inference,
        training_flops_per_sample_tick=training,
    )


class FlopsCache:
    """data/cache/arms-flops.json: measurements by model settings hash; written back when a
    new configuration was measured."""

    def __init__(self, path: Path = FLOPS_CACHE) -> None:
        self.path = path
        try:
            self.entries = json.loads(path.read_text())
        except OSError, ValueError:
            self.entries = {}
        self.changed = False

    def get(self, key: str, measure) -> dict | None:
        if key not in self.entries:
            try:
                self.entries[key] = measure()
            except Exception as error:  # an old checkpoint the current model cannot build
                self.entries[key] = dict(error=f"{type(error).__name__}: {error}")
            self.changed = True
        entry = self.entries[key]
        return None if "error" in entry else entry

    def save(self) -> None:
        if not self.changed:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.entries, indent=1, sort_keys=True) + "\n")
        temporary.replace(self.path)
        self.changed = False


def checkpoint_model_config(checkpoint: Path):
    from lean.learn.weights import load_checkpoint

    return load_checkpoint(checkpoint, device="cpu")["model_config"]


def size_mixed(learn: dict) -> bool:
    """Whether the run's games are not all 4v4 (a size mix, team sizes below the maximum,
    unequal teams or packed games)."""
    minimum = learn.get("team_size_minimum") or TEAM_SIZE
    maximum = learn.get("team_size_maximum") or TEAM_SIZE
    return bool(
        learn.get("size_mix")
        or minimum != maximum
        or learn.get("equal_teams") is False
        or learn.get("packing") not in (None, "off")
    )


def training_samples(config: dict, rl_steps: int) -> float:
    """The learner's sample ticks behind weights at `rl_steps` RL environment steps: (BC
    steps + RL steps) x views per environment (1 + self_play_share) x epochs."""
    learn, budget = config.get("learn", {}), config.get("run", {})
    per_update = (
        (learn.get("environments") or budget.get("environments") or 2048)
        * (learn.get("segments_per_update") or 1)
        * (learn.get("segment_ticks") or 512)
    )
    bc_steps = (budget.get("bc_updates") or 0) * per_update
    views = 1 + (learn.get("self_play_share") if learn.get("self_play_share") is not None else 0.5)
    return (bc_steps + rl_steps) * views * (learn.get("epochs") or 4)


def flops_of(
    measures: RunMeasures, config: dict | None, checkpoint: Path, steps: int, cache: FlopsCache
) -> None:
    """Fills the FLOPs fields of `measures` (cached by the model settings' hash)."""
    model_settings = (config or {}).get("model")
    if model_settings:
        key = settings_key(model_settings)
    elif checkpoint.is_file():
        import dataclasses

        key = settings_key(dataclasses.asdict(checkpoint_model_config(checkpoint)))
    else:
        measures.flops_note = "no config or checkpoint"
        return
    if not checkpoint.is_file() and key not in cache.entries:
        measures.flops_note = "checkpoint gone"
        return
    entry = cache.get(key, lambda: measure_flops(checkpoint_model_config(checkpoint)))
    if entry is None:
        measures.flops_note = cache.entries[key].get("error", "not measured")
        return
    measures.parameters = int(entry["parameters"])
    measures.inference_flops = float(entry["inference_flops_per_agent_step"])
    if config is not None:
        measures.training_flops = entry["training_flops_per_sample_tick"] * training_samples(
            config, steps
        )
        if size_mixed(config.get("learn", {})):
            measures.flops_note = "size-mixed games: quoted at 4v4"


# ------------------------------------------------------------------ standing


def ranked_ratings(fits: dict) -> dict[int, list[float]]:
    """Per size the Elo of every rated member of the fit, highest first."""
    return {
        size: sorted((fit.rating(member)[0] for member in fit.members), reverse=True)
        for size, fit in fits.items()
    }


def standing_of(
    agent: str, fits: dict, ranked: dict[int, list[float]], counts: dict, anchor: str
) -> dict[int, dict]:
    """Per size: Elo and error, rank among the fit's rated members (1 the best) and their
    number, and the win rate against the scripted yardstick (a draw half) with its games."""
    result = {}
    for size, fit in fits.items():
        entry: dict = {}
        if fit.rated(agent):
            ratings = ranked[size]
            rating, error = fit.rating(agent)
            entry.update(
                rating=rating,
                error=error,
                rank=1 + sum(value > rating + 1e-9 for value in ratings),
                members=len(ratings),
            )
        wins = losses = draws = 0
        for (first, second, first_size, second_size), value in counts.items():
            if first_size != size or second_size != size or {first, second} != {agent, anchor}:
                continue
            first_wins, second_wins, drawn = value
            if first == agent:
                wins, losses = wins + first_wins, losses + second_wins
            else:
                wins, losses = wins + second_wins, losses + first_wins
            draws += drawn
        games = wins + losses + draws
        if games:
            entry.update(scripted_win_rate=(wins + draws / 2) / games, scripted_games=games)
        if entry:
            result[size] = entry
    return result


# ------------------------------------------------------------------ all runs


def measure_runs(
    items: list,
    pool,
    fits: dict,
    anchor: str,
    base: Path = BASE,
    runner_log: Path = RUNNER_LOG,
    cache: FlopsCache | None = None,
) -> dict[tuple[str, int], RunMeasures]:
    """RunMeasures of every rated item (lean.eval.arms.Rated: run, steps, agent)."""
    cache = cache or FlopsCache(base / "data" / "cache" / "arms-flops.json")
    now = datetime.now()
    runs = {item.run.text: item.run for item in items}
    intervals = runner_intervals(runner_log, now)
    for code, run in runs.items():
        intervals += run_log_intervals(run.directory, code, now)
    logs: dict[Path, TrainingLog] = {}
    ranked = ranked_ratings(fits)
    result = {}
    for item in items:
        if item.key in result:
            continue
        run = item.run
        measures = RunMeasures()
        path = training_log_path(run.directory, run.text, base)
        starts = read_machine_starts(run.directory)
        fixed = directory_machine(run.directory, base)
        if path is not None:
            if path not in logs:
                logs[path] = read_training_log(path)
            log = logs[path]
            updates = rl_updates(log, item.steps)
            measures.log = path
            measures.speed = speed_of(log, updates, starts, fixed)
            measures.agent_steps = updates[-1].agent_steps if updates else None
            measures.health = health_of(updates)
        own = [entry for entry in intervals if entry.name == run.text]
        if measures.speed is not None and measures.speed.machine.key in ("laptop", "box"):
            own = [entry for entry in own if entry.machine == measures.speed.machine.key]
        measures.shared = shared_with(own, intervals, run.text)
        specs = pool.agents.get(item.agent, [])
        checkpoint = Path(specs[0]["checkpoint"]) if specs else Path()
        if not checkpoint.is_absolute():
            checkpoint = base / checkpoint
        flops_of(measures, run_config(run.config), checkpoint, item.steps, cache)
        measures.standing = standing_of(item.agent, fits, ranked, pool.counts, anchor)
        result[item.key] = measures
    cache.save()
    return result
