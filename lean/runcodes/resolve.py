"""Resolved configs: the settings a run trained with, from what the run left behind.

A resolved config is {"meta": {stage, seed, commit, start, exploit, source}, "run": {environments,
bc_updates, rl_updates}, "learn": ..., "model": ..., "game": ...}: JSON of LearnConfig,
ModelConfig and GameConfig with every field present. Sources, best first: a W&B run file
(has the commit and the game settings), a checkpoint (its LearnConfig and ModelConfig, the
plan's settings over the game defaults of the tree it is read with), or a settings file
over the defaults of the tree it is read with (a run not started yet). `start` is lean.train's
--start (`CHECKPOINT[:ema|live|uniform]`), `exploit` its --exploit target
(`CHECKPOINT:weights`) or None.
"""

import dataclasses
import json
import re
from pathlib import Path

DECODER = json.JSONDecoder()
WANDB_SECTIONS = ("plan", "learn", "model", "game")


def jsonable(value):
    """`value` through JSON, so tuples are lists and every source compares equal."""
    return json.loads(json.dumps(value))


def read_wandb_record(path: Path) -> dict:
    """The plan, learn, model and game configs and the commit in a W&B run's local record
    (run-<id>.wandb), read from the first config entry of its binary log."""
    data = Path(path).read_bytes()
    text = data.decode("latin-1")
    found = {}
    for section in WANDB_SECTIONS:
        match = re.search(rf"\n[\x04-\x06]{section}\x82\x01[\x00-\xff]{{1,3}}?(?=\{{)", text)
        if match is None:
            raise ValueError(f"{path}: no {section} config entry")
        value, _ = DECODER.raw_decode(text, match.end())
        found[section] = value
    commit = re.search(r"\n\x06commit\x82\x01.\"([0-9a-f]+(?:-dirty)?)\"", text)
    found["commit"] = None if commit is None else commit.group(1)
    return found


def exploit_target(plan: dict) -> str | None:
    """The plan's exploit target as `CHECKPOINT:weights`, or None."""
    exploiting = plan.get("exploit")
    if not exploiting:
        return None
    if isinstance(exploiting, str):
        return exploiting
    return f"{exploiting['target']}:{exploiting['weights']}"


def assemble(
    plan: dict,
    learn: dict,
    model: dict,
    game: dict,
    *,
    source: str,
    commit: str | None,
    seed: int | None = None,
    bc_updates: int | None = None,
    rl_updates: int | None = None,
) -> dict:
    """A resolved config from a plan (lean.train's) and the three configs as dicts."""
    return {
        "meta": {
            "stage": plan["stage"],
            "seed": plan["seed"] if seed is None else seed,
            "commit": commit,
            "start": plan.get("start"),
            "exploit": exploit_target(plan),
            "source": source,
        },
        "run": {
            "environments": plan["envs"],
            "bc_updates": plan["bc_updates"] if bc_updates is None else bc_updates,
            "rl_updates": plan["updates"] if rl_updates is None else rl_updates,
        },
        "learn": jsonable(learn),
        "model": jsonable(model),
        "game": jsonable(game),
    }


def from_wandb(path: Path, **overrides) -> dict:
    record = read_wandb_record(path)
    return assemble(
        record["plan"],
        record["learn"],
        record["model"],
        record["game"],
        source=f"wandb:{path}",
        commit=record["commit"],
        **overrides,
    )


def game_defaults(plan_game_settings: dict) -> dict:
    from lean import game
    from lean.train import with_settings

    config = with_settings(game.GameConfig(training_spawn=True), plan_game_settings)
    return dataclasses.asdict(config)


def from_checkpoint(
    path: Path, commit: str | None = None, wandb: Path | None = None, **overrides
) -> dict:
    """From a checkpoint written in a run's checkpoints/ directory (it holds the plan); the
    game and the commit are the W&B record's when `wandb` is given, else the plan's game
    settings over this tree's GameConfig defaults and `commit`."""
    from lean.learn import LearnConfig
    from lean.learn.weights import load_checkpoint

    checkpoint = load_checkpoint(path, "cpu")
    plan = checkpoint.get("plan")
    if not plan:
        raise ValueError(f"{path} has no plan: use a checkpoint from the run's checkpoints/")
    learn = {**dataclasses.asdict(LearnConfig()), **checkpoint["learn_config"]}
    model = dataclasses.asdict(checkpoint["model_config"])
    game = game_defaults(plan["settings"]["game"])
    if wandb is not None:
        record = read_wandb_record(wandb)
        game, commit = record["game"], record["commit"]
    return assemble(
        plan, learn, model, game, source=f"checkpoint:{path}", commit=commit, **overrides
    )


def from_settings(
    settings_path: Path | None,
    *,
    stage: str,
    seed: int,
    start: str | None = None,
    exploit: str | None = None,
    environments: int | None = None,
    bc_updates: int | None = None,
    rl_updates: int | None = None,
    commit: str | None = None,
) -> dict:
    """For a run not started: --settings FILE's changes (none: the defaults) over this tree's
    defaults (an exploit run's with lean.exploit.exploit_config over them), and for an RL run
    from `start` that checkpoint's model with the START_MODEL_FIELDS changes."""
    from lean import exploit as exploiting
    from lean import game, model
    from lean.learn import LearnConfig
    from lean.learn.weights import load_checkpoint
    from lean.train import (
        START_MODEL_FIELDS,
        read_settings,
        start_source,
        with_settings,
    )

    settings = (
        {"learn": {}, "game": {}, "model": {}}
        if settings_path is None
        else read_settings(settings_path)
    )
    learn = with_settings(LearnConfig(), settings["learn"])
    if exploit is not None:
        learn = exploiting.exploit_config(learn)
    game_config = with_settings(game.GameConfig(training_spawn=True), settings["game"])
    if start is None:
        base = model.ModelConfig.for_arena(
            game_config.arena_radius,
            value_level_names=learn.level_names,
            **learn.aggression_model_fields,
        )
        model_config = with_settings(base, settings["model"])
    else:
        start_model = load_checkpoint(start_source(str(start))[0], "cpu")["model_config"]
        changes = {k: v for k, v in settings["model"].items() if k in START_MODEL_FIELDS}
        changes.update(learn.aggression_model_fields)  # as lean.train.start_model_config
        model_config = with_settings(start_model, changes)
    plan = {
        "stage": stage,
        "envs": learn.environments if environments is None else environments,
        "bc_updates": learn.bc_updates if bc_updates is None else bc_updates,
        "updates": learn.rl_updates if rl_updates is None else rl_updates,
        "seed": seed,
        "start": None if start is None else str(start),
        "exploit": exploit,
    }
    return assemble(
        plan,
        dataclasses.asdict(learn),
        dataclasses.asdict(model_config),
        dataclasses.asdict(game_config),
        source=f"settings:{settings_path}",
        commit=commit,
    )
