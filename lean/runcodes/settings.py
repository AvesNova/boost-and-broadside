"""The per-setting map and the flat settings of a resolved config.

A resolved config (lean.runcodes.resolve) is {"meta": ..., "run": ..., "learn": ..., "model": ...,
"game": ...}. Its settings are flattened to "section.name" keys, each with a class from
settings_map.json: "bc" (affects the BC stage only), "rl" (the RL stage only), "both", or
"none" (speed, logging and checkpoint cadence: the trained agent is the same to rounding).
"""

import json
from pathlib import Path

MAP_PATH = Path(__file__).with_name("settings_map.json")
STATE_SECTIONS = ("run", "learn", "model", "game")
CLASSES = ("bc", "rl", "both", "none")
# Settings read only while another is set (not empty): left out of the state while it is not,
# so they take the baseline's value and change no number of a run without the feature.
GATES = {"learn.lopsided_spread": "learn.lopsided_splits"}
STAGE_CLASSES = {"bc": ("bc", "both"), "rl": ("rl", "both")}


class UnmappedSettingError(ValueError):
    """A setting with no entry in the settings map: no number is assigned until it has one."""

    def __init__(self, key: str):
        super().__init__(
            f"setting {key!r} has no entry in {MAP_PATH.name}: add it as bc, rl, both or none"
        )
        self.key = key


def load_map(path: Path = MAP_PATH) -> dict[str, str]:
    mapping = json.loads(Path(path).read_text())
    bad = {key: value for key, value in mapping.items() if value not in CLASSES}
    if bad:
        raise ValueError(f"{path}: classes must be one of {CLASSES}: {bad}")
    return mapping


def flatten(resolved: dict, mapping: dict[str, str]) -> dict:
    """The state of a resolved config: every setting of the state sections whose class is not
    "none" (nor gated off, GATES), under its "section.name" key. Raises UnmappedSettingError
    for a setting the map does not list."""
    flat = {}
    for section in STATE_SECTIONS:
        for name, value in resolved[section].items():
            key = f"{section}.{name}"
            if key not in mapping:
                raise UnmappedSettingError(key)
            if mapping[key] != "none":
                flat[key] = value
    for key, gate in GATES.items():
        section, name = gate.split(".", 1)
        if not resolved[section].get(name):
            flat.pop(key, None)
    return flat


def stage_keys(flat: dict, stage: str, mapping: dict[str, str]) -> list[str]:
    """The keys of `flat` that matter to `stage` ("bc" or "rl"), sorted."""
    return sorted(key for key in flat if mapping[key] in STAGE_CLASSES[stage])
