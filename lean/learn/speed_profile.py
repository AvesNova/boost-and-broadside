"""Speed profiles: the measured best of the speed-only LearnConfig settings for one GPU model
and one run shape (python -m lean.tool.speedtune measures them; lean.train applies them).

The speed-only settings (SPEED_FIELDS: micro_batch_views, policy_step_chunks,
stream_rollout) change speed and memory, not the training (to rounding), and their best
values depend on the GPU. A profile is a JSON file in the profile directory
(`profile_directory`: speed-profiles next to the inductor cache), named
`<gpu>-<shape key>.json`:

    gpu, gpu_memory_gib, shape_key, commit (the tree it was measured on), created,
    chosen {micro_batch_views, policy_step_chunks, stream_rollout}, chosen_update_seconds,
    default_update_seconds, memory_margin, tie_tolerance, trials [...]

The shape key (`shape_key`) is a hash of everything in the resolved configs that can change
the compiled shapes or the work of an update: every LearnConfig, ModelConfig and GameConfig
field that is not a float (team sizes, environments, segment_ticks, minibatches, epochs, the
model's kind, width and blocks, packing, the size mix's sizes, the league's slots, switches),
with floats reduced to their place (a tuple of floats keeps its length), plus the update's
seats and views (self_play_share is a float, the seats it gives are not). Left out: the
speed-only settings themselves and the bookkeeping fields (NOT_SHAPE_FIELDS: run lengths,
schedules, checkpoint and diagnostic cadences), so a fork with another learning rate or
length finds the same profile.

`resolve` picks the values a run uses: a setting the run's settings name explicitly wins, then
the profile's, then the value the config already holds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from pathlib import Path

from lean.learn.config import LearnConfig

SPEED_FIELDS = ("micro_batch_views", "policy_step_chunks", "stream_rollout")
# LearnConfig fields that change neither a compiled shape nor an update's steady work.
NOT_SHAPE_FIELDS = (
    "warmup_steps",
    "bc_warmup_steps",
    "learning_rate_decay",
    "learning_rate_cooldown",
    "bc_updates",
    "rl_updates",
    "teacher_gate_games",
    "checkpoint_every",
    "league_snapshot_steps",
    "league_snapshot_period",
    "snapshot_history_from",
    "handoff",
    "live_snapshots",
    "gradient_diagnostics_every",
    "diagnostics_every",
    "diagnostics_views",
)
PROFILE_DIRECTORY = "speed-profiles"
DEFAULT_INDUCTOR_CACHE = "~/.cache/bnb-inductor"
KEY_LENGTH = 16


def signature(value):
    """`value` reduced to what can change a shape: floats to "float", tuples and lists to
    lists of their items' signatures, dataclasses to {field: signature}, the rest as is."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return "float"
    if isinstance(value, (tuple, list)):
        return [signature(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: signature(getattr(value, field.name)) for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): signature(item) for key, item in sorted(value.items())}
    return type(value).__name__


def update_views(config: LearnConfig, environments: int) -> tuple[int, int]:
    """(seats, views) of an update at `environments` (one process's): every environment's
    learner seat plus the self-play environments' other one, or with packing the packed rows;
    views are seats x segments_per_update."""
    if config.packing != "off":
        from lean.learn.packing import packed_layout

        seats = packed_layout(config, environments).rows
    else:
        from lean.learn.rollout import self_play_count

        seats = environments + self_play_count(config, environments)
    return seats, seats * config.segments_per_update


def shape_record(config: LearnConfig, model_config, game_config, environments: int) -> dict:
    """What the shape key hashes (the module's docstring)."""
    learn = {
        field.name: signature(getattr(config, field.name))
        for field in dataclasses.fields(config)
        if field.name not in SPEED_FIELDS and field.name not in NOT_SHAPE_FIELDS
    }
    seats, views = update_views(config, environments)
    return dict(
        learn=learn,
        model=signature(model_config),
        game=signature(game_config),
        environments=int(environments),
        seats=seats,
        views=views,
    )


def shape_key(config: LearnConfig, model_config, game_config, environments: int) -> str:
    """The run shape's key: a hash of `shape_record`, KEY_LENGTH hex digits."""
    text = json.dumps(
        shape_record(config, model_config, game_config, environments),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode()).hexdigest()[:KEY_LENGTH]


def gpu_slug(name: str) -> str:
    """A GPU name as a file-name part: "NVIDIA GeForce RTX 5080" -> "nvidia-geforce-rtx-5080"."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "gpu"


def profile_directory() -> Path:
    """speed-profiles next to the inductor cache (TORCHINDUCTOR_CACHE_DIR, else
    ~/.cache/bnb-inductor, lean.contract's default)."""
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or DEFAULT_INDUCTOR_CACHE
    return Path(cache).expanduser().resolve().parent / PROFILE_DIRECTORY


def profile_path(gpu: str, key: str, directory: Path | None = None) -> Path:
    """The profile file of GPU model `gpu` and shape key `key`."""
    directory = profile_directory() if directory is None else Path(directory)
    return directory / f"{gpu_slug(gpu)}-{key}.json"


def read_profile(path: Path) -> dict | None:
    """The profile at `path`, None when it is missing, unreadable or has no valid choice."""
    try:
        profile = json.loads(Path(path).read_text())
        chosen = profile["chosen"]
    except OSError, ValueError, KeyError, TypeError:
        return None
    if not isinstance(chosen, dict) or set(chosen) != set(SPEED_FIELDS):
        return None
    if not all(isinstance(chosen[name], int) and chosen[name] >= 1 for name in SPEED_FIELDS[:2]):
        return None
    if not isinstance(chosen["stream_rollout"], bool):
        return None
    return profile


def write_profile(path: Path, profile: dict) -> None:
    """`profile` to `path` (a temporary file renamed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(profile, indent=1) + "\n")
    temporary.replace(path)


def resolve(
    config: LearnConfig, explicit: set[str] | frozenset[str], profile: dict | None
) -> tuple[LearnConfig, dict[str, str]]:
    """(config with the profile's values on the speed fields not in `explicit`, each speed
    field's source: "settings" (explicit), "profile" or "config" (the value it already held))."""
    sources = {}
    changes = {}
    for name in SPEED_FIELDS:
        if name in explicit:
            sources[name] = "settings"
        elif profile is not None:
            sources[name] = "profile"
            changes[name] = profile["chosen"][name]
        else:
            sources[name] = "config"
    return dataclasses.replace(config, **changes), sources


def speed_entry(config: LearnConfig, key: str, path: Path | None, sources: dict[str, str]) -> dict:
    """The machine record's `speed` field: the values in effect, where each came from, the
    shape key and the profile applied (None when none)."""
    return dict(
        **{name: getattr(config, name) for name in SPEED_FIELDS},
        sources=dict(sources),
        shape_key=key,
        profile=None if path is None else str(path),
    )
