"""The machine a run trains on, recorded in the run directory at every (re)start of a stage.

`OUT/machine.json` holds {"starts": [...]}, one entry per stage start (a fresh stage or a
resume), appended in order:

    stage, steps (the stage's environment steps at the start), started (local time with its
    UTC offset), ended and end_steps (when the stage returned), hostname, device, gpu, driver,
    power_profile (`powerprofilesctl get`, else "unknown"), torch, cuda, cuda_visible_devices,
    peak_allocated_gib (the stage's peak GPU memory since this start, at its end; None on CPU),
    speed (on a GPU: the speed-only settings in effect, each one's source, the run's shape key
    and the speed profile applied, lean.learn.speed_profile.speed_entry; absent on the CPU).

The GPU queries run once per start, outside the update loop; the peak memory is the one the
update line already reads at the update boundary (lean.train.run_stage).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
from datetime import datetime
from pathlib import Path

import torch

MACHINE_FILE = "machine.json"
UNKNOWN = "unknown"


def command_output(arguments: list[str]) -> str | None:
    """A command's stripped standard output, None when it is missing, fails or times out."""
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=5, check=True)
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip() or None


def power_profile() -> str:
    """The power profile (`powerprofilesctl get`: power-saver, balanced, performance), or
    "unknown" where the tool is missing or fails."""
    return command_output(["powerprofilesctl", "get"]) or UNKNOWN


def gpu_description(device: torch.device) -> tuple[str, str]:
    """(GPU name, driver version) of a CUDA device from nvidia-smi, the name from torch when
    nvidia-smi fails; ("cpu", "") on the CPU."""
    if device.type != "cuda":
        return "cpu", ""
    index = device.index if device.index is not None else torch.cuda.current_device()
    line = command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
            "-i",
            str(index),
        ]
    )
    if line and "," in line:
        name, driver = (part.strip() for part in line.split(",", 1))
        return name, driver
    return torch.cuda.get_device_name(index), UNKNOWN


def describe(device: torch.device) -> dict:
    """The machine fields of one start (the module's docstring), without stage and steps."""
    gpu, driver = gpu_description(device)
    return dict(
        started=datetime.now().astimezone().isoformat(timespec="seconds"),
        hostname=socket.gethostname(),
        device=str(device),
        gpu=gpu,
        driver=driver,
        power_profile=power_profile(),
        torch=torch.__version__,
        cuda=torch.version.cuda or "",
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )


def read_starts(directory: Path) -> list[dict]:
    """The starts recorded in DIRECTORY/machine.json; [] when there is none or it is
    unreadable."""
    path = Path(directory) / MACHINE_FILE
    try:
        return list(json.loads(path.read_text()).get("starts", []))
    except OSError, ValueError, AttributeError:
        return []


def write_starts(directory: Path, starts: list[dict]) -> None:
    """DIRECTORY/machine.json with these starts, replaced whole (a temporary file renamed)."""
    path = Path(directory) / MACHINE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"starts": starts}, indent=1) + "\n")
    temporary.replace(path)


class MachineRecord:
    """One stage start's entry in OUT/machine.json: written when made, completed by `finish`.
    With `out` None (no run directory) nothing is written."""

    def __init__(
        self,
        out: Path | None,
        device: torch.device,
        stage: str,
        steps: int,
        speed: dict | None = None,
    ) -> None:
        self.out = None if out is None else Path(out)
        self.device = device
        self.peak_gib: float | None = None
        self.entry = dict(stage=stage, steps=int(steps), **describe(device))
        if speed is not None:
            self.entry["speed"] = dict(speed)
        if self.out is not None:
            starts = read_starts(self.out)
            self.index = len(starts)
            write_starts(self.out, [*starts, self.entry])

    def peak(self, gib: float) -> None:
        """The stage's peak GPU memory so far (GiB), as the update line reads it."""
        self.peak_gib = gib if self.peak_gib is None else max(self.peak_gib, gib)

    def finish(self, steps: int) -> None:
        """Completes the entry: end time, the stage's steps and the peak memory."""
        if self.out is None:
            return
        self.entry.update(
            ended=datetime.now().astimezone().isoformat(timespec="seconds"),
            end_steps=int(steps),
            peak_allocated_gib=None if self.peak_gib is None else round(self.peak_gib, 3),
        )
        starts = read_starts(self.out)
        if self.index < len(starts):
            starts[self.index] = self.entry
        else:
            starts.append(self.entry)
        write_starts(self.out, starts)
