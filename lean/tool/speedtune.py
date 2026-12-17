"""Speed sweep of the speed-only settings on this GPU, for one run's settings.

    python -m lean.tool.speedtune --settings RUN_SETTINGS.json --out DIR
        [--updates 4] [--warmup 2] [--micro-batch-views 2,4,8,16,32] [--policy-step-chunks 1,6]
        [--stream-rollout true,false] [--envs N] [--memory-margin 0.85] [--tie-tolerance 0.03]
        [--time-limit 60] [-- TRAINER ARGUMENTS...]

micro_batch_views, policy_step_chunks and stream_rollout change speed and memory only, not the
training (to rounding); their best values depend on the GPU. Each candidate is a short BC run
of the real trainer (python -m lean.train --stage bc --bc-updates N --settings F --wandb off,
the candidate's three flags, in a fresh process with the on-disk inductor cache, into a
temporary directory deleted afterwards), timed from its own update lines
(perf/collect_seconds + perf/learn_seconds of the updates after the warm-up ones) with its
peak GPU memory (peak_allocated_gib). An out-of-memory trial is a failed candidate.

The search is staged: first micro_batch_views at the run's chunks and streaming (sizes that do
not divide the minibatch's views are skipped, and sizes above one that ran out of memory or
past the margin), then every chunks x streaming combination at the best size. The choice is the
fastest trial whose peak is within the margin of the card's memory; trials within the tie
tolerance of the fastest are ties, won by the run's own values, then by the lower peak.

DIR gets trials.jsonl (one line per trial as it ends), trial-<name>.log (each trial's output)
and profile.json; the profile is also written where lean.train finds it
(lean.learn.speed_profile.profile_path: the GPU model and the run's shape key, the key read
from the trials' machine.json), so later runs of this shape on this GPU model use it. The
whole sweep stops at the time limit (the trial in progress is stopped; the choice is made from
the trials done).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from lean.learn import speed_profile
from lean.learn.config import LearnConfig
from lean.learn.machine import command_output, read_starts

TRIALS_FILE = "trials.jsonl"
PROFILE_FILE = "profile.json"
UPDATE_LINE = re.compile(
    r"^bc update (?P<index>\d+) steps .*?perf/collect_seconds=(?P<collect>\S+) "
    r"perf/learn_seconds=(?P<learn>\S+)"
)
PEAK = re.compile(r"peak_allocated_gib (?P<peak>[0-9.]+)")
OUT_OF_MEMORY = ("OutOfMemoryError", "CUDA out of memory", "out of memory")
STOP_GRACE_SECONDS = 30
STATUSES_RUN = ("ok", "oom", "error", "timeout")


@dataclass(frozen=True)
class Candidate:
    micro_batch_views: int
    policy_step_chunks: int
    stream_rollout: bool

    @property
    def name(self) -> str:
        storage = "stream" if self.stream_rollout else "device"
        return f"m{self.micro_batch_views}-c{self.policy_step_chunks}-{storage}"

    def values(self) -> dict:
        return {
            "micro_batch_views": self.micro_batch_views,
            "policy_step_chunks": self.policy_step_chunks,
            "stream_rollout": self.stream_rollout,
        }

    def flags(self) -> list[str]:
        return [
            "--micro-batch-views",
            str(self.micro_batch_views),
            "--policy-step-chunks",
            str(self.policy_step_chunks),
            "--stream-rollout" if self.stream_rollout else "--no-stream-rollout",
        ]


def minibatch_sizes(views: int, minibatches: int) -> set[int]:
    """The minibatches' view counts: `views` split into `minibatches` near-equal parts (as
    lean.learn.store.RolloutStore.batch_index splits them)."""
    parts = min(minibatches, views)
    whole, extra = divmod(views, parts)
    return {whole + 1, whole} if extra else {whole}


def valid_micro_batch(size: int, views: int, minibatches: int) -> bool:
    """True when `size` views a micro-batch divide every minibatch (no padded micro-batch)."""
    return size >= 1 and all(
        part >= size and part % size == 0 for part in minibatch_sizes(views, minibatches)
    )


def valid_chunks(chunks: int, seats: int) -> bool:
    """True when the rollout's `seats` split into `chunks` equal chunks."""
    return 1 <= chunks <= seats and seats % chunks == 0


def first_stage(
    sizes, default: Candidate, views: int, minibatches: int, seats: int
) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """(the micro-batch sizes' candidates at the default chunks and streaming, ascending;
    the invalid ones with the reason)."""
    candidates, invalid = [], []
    for size in sorted(set(sizes)):
        candidate = Candidate(size, default.policy_step_chunks, default.stream_rollout)
        if not valid_micro_batch(size, views, minibatches):
            invalid.append(
                (
                    candidate,
                    f"{size} does not divide the minibatch views "
                    f"{sorted(minibatch_sizes(views, minibatches))}",
                )
            )
        elif not valid_chunks(candidate.policy_step_chunks, seats):
            invalid.append(
                (candidate, f"{candidate.policy_step_chunks} chunks do not divide {seats} seats")
            )
        else:
            candidates.append(candidate)
    return candidates, invalid


def second_stage(
    micro_batch_views: int, chunks, streams, measured, seats: int
) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """(the chunks x streaming candidates at `micro_batch_views` not in `measured`; the invalid
    ones with the reason)."""
    candidates, invalid = [], []
    done = set(measured)
    for chunk, stream in itertools.product(sorted(set(chunks)), list(dict.fromkeys(streams))):
        candidate = Candidate(micro_batch_views, chunk, stream)
        if candidate in done:
            continue
        if not valid_chunks(chunk, seats):
            invalid.append((candidate, f"{chunk} chunks do not divide {seats} seats"))
        else:
            candidates.append(candidate)
    return candidates, invalid


def fits(trial: dict, card_gib: float | None, margin: float) -> bool:
    """True when the trial ran and its peak is within `margin` of the card (an unknown peak
    or card fits)."""
    if trial.get("status") != "ok" or trial.get("update_seconds") is None:
        return False
    peak = trial.get("peak_allocated_gib")
    return peak is None or card_gib is None or peak <= margin * card_gib


def choose(
    trials: list[dict], default: dict, card_gib: float | None, margin: float, tolerance: float
) -> dict | None:
    """The fastest trial that fits (`fits`); trials within `tolerance` of its time are ties,
    won by the one with the `default` values, then by the lowest peak, then the fastest. None
    when none fits."""
    usable = [trial for trial in trials if fits(trial, card_gib, margin)]
    if not usable:
        return None
    fastest = min(trial["update_seconds"] for trial in usable)
    ties = [trial for trial in usable if trial["update_seconds"] <= fastest * (1.0 + tolerance)]
    for trial in ties:
        if all(trial[name] == value for name, value in default.items()):
            return trial
    return min(
        ties,
        key=lambda trial: (
            float("inf")
            if trial.get("peak_allocated_gib") is None
            else trial["peak_allocated_gib"],
            trial["update_seconds"],
        ),
    )


def parse_output(text: str, warmup: int) -> dict:
    """Timings and peak from a trial's output: the steady updates' (index >= warmup) mean
    collect, learn and update seconds, their count, and the last peak_allocated_gib shown."""
    collect, learn = [], []
    peak = None
    for line in text.splitlines():
        match = UPDATE_LINE.match(line)
        if match is None:
            continue
        found = PEAK.search(line)
        if found is not None:
            peak = float(found["peak"])
        if int(match["index"]) >= warmup:
            collect.append(float(match["collect"]))
            learn.append(float(match["learn"]))
    steady = len(collect)
    return dict(
        steady_updates=steady,
        collect_seconds=sum(collect) / steady if steady else None,
        learn_seconds=sum(learn) / steady if steady else None,
        update_seconds=(sum(collect) + sum(learn)) / steady if steady else None,
        peak_allocated_gib=peak,
    )


def out_of_memory(text: str) -> bool:
    return any(marker in text for marker in OUT_OF_MEMORY)


def stop_process(process: subprocess.Popen) -> None:
    """SIGTERM to the trial's process group (the trainer stops at an update boundary), then
    SIGKILL after STOP_GRACE_SECONDS."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def run_trial(candidate: Candidate, arguments, out: Path, timeout: float) -> dict:
    """One candidate's trial (the module's docstring): its record."""
    log_path = out / f"trial-{candidate.name}.log"
    directory = Path(tempfile.mkdtemp(prefix=f"speedtune-{candidate.name}-"))
    command = [
        sys.executable,
        "-m",
        "lean.train",
        "--stage",
        "bc",
        "--bc-updates",
        str(arguments.updates),
        "--settings",
        str(arguments.settings),
        "--out",
        str(directory / "run"),
        "--wandb",
        "off",
        "--no-speed-profile",
        *candidate.flags(),
        *([] if arguments.envs is None else ["--envs", str(arguments.envs)]),
        *arguments.trainer_arguments,
    ]
    began = time.monotonic()
    status = "ok"
    try:
        with log_path.open("w") as log:
            log.write(" ".join(command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = process.wait(timeout=max(timeout, 1.0))
            except subprocess.TimeoutExpired:
                stop_process(process)
                code, status = process.returncode, "timeout"
        text = log_path.read_text(errors="replace")
        starts = read_starts(directory / "run")
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    measured = parse_output(text, arguments.warmup)
    if status == "ok" and code != 0:
        status = "oom" if out_of_memory(text) else "error"
    if status == "ok" and measured["update_seconds"] is None:
        status = "error"
    speed = starts[0].get("speed", {}) if starts else {}
    return dict(
        name=candidate.name,
        **candidate.values(),
        status=status,
        return_code=code,
        wall_seconds=round(time.monotonic() - began, 1),
        **measured,
        gpu=starts[0].get("gpu") if starts else None,
        shape_key=speed.get("shape_key"),
        log=log_path.name,
    )


def skipped(candidate: Candidate, stage: int, status: str, reason: str) -> dict:
    return dict(
        name=candidate.name, **candidate.values(), stage=stage, status=status, reason=reason
    )


def card_memory_gib() -> tuple[str | None, float | None]:
    """(name, total memory in GiB) of the first visible GPU from nvidia-smi; (None, None)
    without one."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    index = visible if visible.isdigit() else "0"
    line = command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            index,
        ]
    )
    if not line or "," not in line:
        return None, None
    name, total = (part.strip() for part in line.split(",", 1))
    try:
        return name, float(total) / 1024.0
    except ValueError:
        return name, None


def run_layout(settings_path: Path, envs: int | None) -> tuple[LearnConfig, int, int, int]:
    """(the run's LearnConfig from its settings, environments, seats, views)."""
    from lean.train import read_settings, with_settings

    config = with_settings(LearnConfig(), read_settings(settings_path)["learn"])
    environments = config.environments if envs is None else envs
    seats, views = speed_profile.update_views(config, environments)
    return config, environments, seats, views


def integers(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def booleans(text: str) -> list[bool]:
    values = []
    for item in text.split(","):
        item = item.strip().lower()
        if item in ("true", "1", "yes", "on", "stream"):
            values.append(True)
        elif item in ("false", "0", "no", "off", "device"):
            values.append(False)
        elif item:
            raise argparse.ArgumentTypeError(f"not a boolean: {item}")
    return values


def clock(seconds_ahead: float) -> str:
    return (datetime.now() + timedelta(seconds=seconds_ahead)).strftime("%H:%M")


class Sweep:
    """The sweep's state: the trials so far (written to DIR/trials.jsonl as they end), the
    time limit, and the progress lines."""

    def __init__(self, arguments, out: Path) -> None:
        self.arguments = arguments
        self.out = out
        self.trials: list[dict] = []
        self.deadline = time.monotonic() + arguments.time_limit * 60.0
        self.planned = 0
        self.stopped = False

    def record(self, trial: dict) -> None:
        self.trials.append(trial)
        with (self.out / TRIALS_FILE).open("a") as file:
            file.write(json.dumps(trial) + "\n")

    def run(self, candidate: Candidate, stage: int) -> dict:
        remaining = self.deadline - time.monotonic()
        if self.stopped or remaining <= 0:
            self.stopped = True
            trial = skipped(candidate, stage, "skipped", "time limit")
            self.record(trial)
            return trial
        done = sum(1 for trial in self.trials if trial["status"] in STATUSES_RUN)
        print(
            f"speedtune: trial {done + 1}/{self.planned} {candidate.name} (stage {stage}) "
            f"started {clock(0)}",
            flush=True,
        )
        trial = {**run_trial(candidate, self.arguments, self.out, remaining), "stage": stage}
        self.record(trial)
        if trial["status"] == "timeout":
            self.stopped = True
        ran = [item for item in self.trials if item["status"] in STATUSES_RUN]
        mean = sum(item["wall_seconds"] for item in ran) / len(ran)
        left = max(self.planned - len(ran), 0)
        bound = max(self.deadline - time.monotonic(), 0.0)
        shown = (
            f"{trial['update_seconds']:.2f} s an update (collect {trial['collect_seconds']:.2f}, "
            f"learn {trial['learn_seconds']:.2f}), peak {trial['peak_allocated_gib']} GiB"
            if trial["status"] == "ok"
            else f"{trial['status']} (code {trial['return_code']}; {trial['log']})"
        )
        print(
            f"speedtune: {candidate.name}: {shown}, {trial['wall_seconds']:.0f} s; "
            f"{left} left, ETA {clock(min(mean * left, bound))} (limit {clock(bound)})",
            flush=True,
        )
        return trial


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--settings", type=Path, required=True, help="the run's settings file")
    parser.add_argument("--out", type=Path, required=True, help="directory for the results")
    parser.add_argument("--updates", type=int, default=4, help="BC updates a trial")
    parser.add_argument("--warmup", type=int, default=2, help="first updates not timed")
    parser.add_argument("--micro-batch-views", type=integers, default=[2, 4, 8, 16, 32])
    parser.add_argument("--policy-step-chunks", type=integers, default=[1, 6])
    parser.add_argument("--stream-rollout", type=booleans, default=[True, False])
    parser.add_argument("--envs", type=int, default=None, help="as lean.train's --envs")
    parser.add_argument(
        "--memory-margin", type=float, default=0.85, help="the peak's largest share of the card"
    )
    parser.add_argument(
        "--tie-tolerance", type=float, default=0.03, help="relative time difference that ties"
    )
    parser.add_argument("--time-limit", type=float, default=60.0, help="minutes for the sweep")
    parser.add_argument(
        "trainer_arguments",
        nargs=argparse.REMAINDER,
        help="after --: more lean.train arguments of the run (its shape: e.g. --team-size)",
    )
    arguments = parser.parse_args(argv)
    if arguments.trainer_arguments[:1] == ["--"]:
        arguments.trainer_arguments = arguments.trainer_arguments[1:]
    if arguments.updates <= arguments.warmup:
        parser.error("--updates must exceed --warmup (some updates are timed)")
    card_name, card_gib = card_memory_gib()
    if card_name is None:
        parser.error("no GPU (nvidia-smi): the sweep measures a GPU")
    out = arguments.out
    out.mkdir(parents=True, exist_ok=True)
    (out / TRIALS_FILE).unlink(missing_ok=True)
    config, environments, seats, views = run_layout(arguments.settings, arguments.envs)
    default = Candidate(config.micro_batch_views, config.policy_step_chunks, config.stream_rollout)
    from lean.train import read_settings

    named = set(read_settings(arguments.settings)["learn"]) & set(speed_profile.SPEED_FIELDS)
    if named:
        print(
            f"speedtune: WARNING: the settings name {sorted(named)}: a run of them keeps those "
            "(explicit settings win over a profile)",
            flush=True,
        )
    print(
        f"speedtune: {card_name} ({card_gib:.1f} GiB), {environments} environments, {seats} "
        f"seats, {views} views in {config.minibatches} minibatches; run values {default.name}",
        flush=True,
    )
    sweep = Sweep(arguments, out)
    first, invalid = first_stage(
        arguments.micro_batch_views, default, views, config.minibatches, seats
    )
    for candidate, reason in invalid:
        sweep.record(skipped(candidate, 1, "invalid", reason))
    sweep.planned = len(first) + max(
        len(arguments.policy_step_chunks) * len(set(arguments.stream_rollout)) - 1, 0
    )
    blocked = None
    for candidate in first:
        if blocked is not None:
            sweep.record(skipped(candidate, 1, "skipped", f"larger than {blocked}"))
            sweep.planned -= 1
            continue
        trial = sweep.run(candidate, 1)
        if trial["status"] == "oom" or (
            trial["status"] == "ok" and not fits(trial, card_gib, arguments.memory_margin)
        ):
            blocked = (
                f"{candidate.name} ({trial['status']}, peak {trial.get('peak_allocated_gib')})"
            )
    best = choose(
        [trial for trial in sweep.trials if trial["stage"] == 1],
        {"micro_batch_views": default.micro_batch_views},
        card_gib,
        arguments.memory_margin,
        arguments.tie_tolerance,
    )
    if best is not None:
        measured = [
            Candidate(
                trial["micro_batch_views"], trial["policy_step_chunks"], trial["stream_rollout"]
            )
            for trial in sweep.trials
            if trial["status"] in STATUSES_RUN
        ]
        second, invalid = second_stage(
            best["micro_batch_views"],
            arguments.policy_step_chunks,
            arguments.stream_rollout,
            measured,
            seats,
        )
        for candidate, reason in invalid:
            sweep.record(skipped(candidate, 2, "invalid", reason))
        sweep.planned = sum(1 for trial in sweep.trials if trial["status"] in STATUSES_RUN) + len(
            second
        )
        for candidate in second:
            sweep.run(candidate, 2)
    chosen = choose(
        sweep.trials, default.values(), card_gib, arguments.memory_margin, arguments.tie_tolerance
    )
    profile = build_profile(sweep.trials, chosen, default, card_name, card_gib, arguments)
    speed_profile.write_profile(out / PROFILE_FILE, profile)
    if chosen is None:
        print(f"speedtune: no trial fits; nothing chosen ({out / TRIALS_FILE})", flush=True)
        return
    print(
        f"speedtune: chosen {chosen['name']} {chosen['update_seconds']:.2f} s an update "
        f"(run values {default.name}: {profile['default_update_seconds']})",
        flush=True,
    )
    if profile["shape_key"] is None or profile["gpu"] is None:
        print(
            "speedtune: the trials reported no shape key or GPU (machine.json): profile only in "
            f"{out / PROFILE_FILE}",
            flush=True,
        )
        return
    path = speed_profile.profile_path(profile["gpu"], profile["shape_key"])
    speed_profile.write_profile(path, profile)
    print(f"speedtune: profile {path}", flush=True)


def build_profile(
    trials: list[dict], chosen: dict | None, default: Candidate, card_name, card_gib, arguments
) -> dict:
    """The profile (lean.learn.speed_profile's docstring) of a finished sweep."""
    from lean.wandb_log import commit

    keys = {trial["shape_key"] for trial in trials if trial.get("shape_key")}
    if len(keys) > 1:
        raise RuntimeError(f"the trials report different shape keys {sorted(keys)}")
    gpus = {trial["gpu"] for trial in trials if trial.get("gpu")}
    default_trial = next(
        (
            trial
            for trial in trials
            if trial.get("status") == "ok"
            and all(trial[name] == value for name, value in default.values().items())
        ),
        None,
    )
    return dict(
        gpu=next(iter(gpus)) if gpus else card_name,
        gpu_memory_gib=None if card_gib is None else round(card_gib, 2),
        shape_key=next(iter(keys)) if keys else None,
        commit=commit(),
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
        settings=str(arguments.settings),
        trainer_arguments=list(arguments.trainer_arguments),
        chosen=None
        if chosen is None
        else {name: chosen[name] for name in speed_profile.SPEED_FIELDS},
        chosen_update_seconds=None if chosen is None else chosen["update_seconds"],
        default=default.values(),
        default_update_seconds=None if default_trial is None else default_trial["update_seconds"],
        memory_margin=arguments.memory_margin,
        tie_tolerance=arguments.tie_tolerance,
        updates=arguments.updates,
        warmup=arguments.warmup,
        trials=trials,
    )


if __name__ == "__main__":
    main()
