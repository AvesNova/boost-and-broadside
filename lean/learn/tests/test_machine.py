"""lean.learn.machine: the per-start machine record of a run directory."""

import json

import torch

from lean.learn import machine
from lean.learn.machine import MachineRecord, read_starts


def test_each_start_appends_an_entry_and_finish_completes_it(monkeypatch, tmp_path):
    monkeypatch.setattr(machine, "power_profile", lambda: "balanced")
    first = MachineRecord(tmp_path, torch.device("cpu"), "bc", 0)
    first.finish(4096)
    second = MachineRecord(tmp_path, torch.device("cpu"), "rl", 0)
    second.peak(1.5)
    second.peak(1.25)
    starts = read_starts(tmp_path)
    assert [entry["stage"] for entry in starts] == ["bc", "rl"]
    assert "ended" not in starts[1]  # written at the start, before the stage ends
    second.finish(8192)
    starts = json.loads((tmp_path / machine.MACHINE_FILE).read_text())["starts"]
    assert starts[0]["end_steps"] == 4096 and starts[0]["peak_allocated_gib"] is None
    assert starts[1]["end_steps"] == 8192 and starts[1]["peak_allocated_gib"] == 1.5
    assert starts[1]["gpu"] == "cpu" and starts[1]["power_profile"] == "balanced"
    assert starts[1]["hostname"] and starts[1]["started"]


def test_no_directory_writes_nothing_and_a_missing_tool_is_unknown(monkeypatch, tmp_path):
    record = MachineRecord(None, torch.device("cpu"), "rl", 0)
    record.finish(1)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(machine, "command_output", lambda arguments: None)
    assert machine.power_profile() == "unknown"
    assert read_starts(tmp_path) == []


def test_a_speed_entry_is_recorded_with_the_start(monkeypatch, tmp_path):
    monkeypatch.setattr(machine, "power_profile", lambda: "balanced")
    speed = dict(micro_batch_views=8, shape_key="abc", profile="/cache/p.json")
    MachineRecord(tmp_path, torch.device("cpu"), "bc", 0, speed=speed).finish(64)
    MachineRecord(tmp_path, torch.device("cpu"), "rl", 64).finish(128)
    starts = read_starts(tmp_path)
    assert starts[0]["speed"] == speed and "speed" not in starts[1]
