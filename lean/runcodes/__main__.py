"""Run codes from the command line.

python -m lean.runcodes resolve --wandb RUN.wandb --out CONFIG.json
python -m lean.runcodes resolve --checkpoint DIR/checkpoints/rl_N.pt [--wandb RUN.wandb]
python -m lean.runcodes resolve --settings FILE --stage rl --seed 2 --start BC.pt
python -m lean.runcodes resolve --settings FILE --stage rl --seed 2 --start RUN/rl.pt:ema \
    --exploit RUN/rl.pt:ema                               # an exploit run (lean.exploit)
python -m lean.runcodes lookup CONFIG.json [--bc B7A]     # the codes, nothing written
python -m lean.runcodes register CONFIG.json [--bc B7A] --directory DIR ...
python -m lean.runcodes names 'B 7 A, R 8 a'              # canonical code and the name forms
python -m lean.runcodes render | check | verify | extend-baseline
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from lean.runcodes import manifest, resolve
from lean.runcodes.codes import parse
from lean.runcodes.names import names
from lean.runcodes.register import plan_codes, verify
from lean.runcodes.registry import Registry
from lean.runcodes.settings import UnmappedSettingError

CONFIG_DIRECTORY = manifest.MANIFEST_PATH.parent / "run-configs"
ROW_OPTIONS = ("commit", "updates", "start", "end", "rating", "verdict", "status", "state")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    resolving = commands.add_parser("resolve", help="write a run's resolved config")
    resolving.add_argument("--wandb", type=Path)
    resolving.add_argument("--checkpoint", type=Path)
    resolving.add_argument("--settings", type=Path)
    resolving.add_argument("--stage", choices=("bc", "rl", "all"), help="default: the plan's")
    resolving.add_argument("--seed", type=int, default=0)
    resolving.add_argument("--start", help="lean.train's --start: CHECKPOINT[:ema|live|uniform]")
    resolving.add_argument("--exploit", help="lean.train's --exploit target (a run not started)")
    resolving.add_argument("--commit")
    resolving.add_argument("--bc-updates", type=int)
    resolving.add_argument("--rl-updates", type=int, help="the length of the rated artifact")
    resolving.add_argument("--out", type=Path)

    for name, help_text in (
        ("lookup", "the codes a resolved config gets, without writing"),
        ("register", "assign the codes, save the registry and add the manifest rows"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("config", type=Path)
        command.add_argument("--bc", help="the BC run an RL-only run starts from")
        command.add_argument(
            "--repeat",
            type=int,
            default=1,
            help="2, 3, ...: a repeat of a run (same state and seed)",
        )
        command.add_argument("--epoch", type=int, help="code epoch (default: the current one)")
        if name == "register":
            command.add_argument("--directory", required=True)
            command.add_argument("--slug")
            for option in ROW_OPTIONS:
                command.add_argument(f"--{option}", default="verified" if option == "state" else "")

    for name in ("names", "parse"):
        command = commands.add_parser(name, help="canonical code and name forms")
        command.add_argument("text", nargs="+")
    for name in ("render", "check", "verify", "extend-baseline"):
        commands.add_parser(name)
    bump = commands.add_parser("bump-epoch", help="start a new code epoch")
    bump.add_argument("--commit", required=True)
    bump.add_argument("--reason", required=True)
    return parser


def resolve_command(arguments) -> int:
    overrides = {"bc_updates": arguments.bc_updates, "rl_updates": arguments.rl_updates}
    if arguments.checkpoint is not None:
        resolved = resolve.from_checkpoint(
            arguments.checkpoint, commit=arguments.commit, wandb=arguments.wandb, **overrides
        )
    elif arguments.wandb is not None:
        resolved = resolve.from_wandb(arguments.wandb, **overrides)
    else:
        resolved = resolve.from_settings(
            arguments.settings,
            stage=arguments.stage or "all",
            seed=arguments.seed,
            start=arguments.start,
            exploit=arguments.exploit,
            commit=arguments.commit,
            bc_updates=arguments.bc_updates,
            rl_updates=arguments.rl_updates,
        )
    for name in ("stage", "commit", "start"):
        if getattr(arguments, name) is not None:
            resolved["meta"][name] = str(getattr(arguments, name))
    text = json.dumps(resolved, indent=1) + "\n"
    if arguments.out is None:
        sys.stdout.write(text)
    else:
        arguments.out.write_text(text)
    return 0


def describe(code, registry) -> str:
    generated = names(code, registry)
    return (
        f"{generated.code}\n  {generated.medium}\n  {generated.words}\n"
        f"  directory {generated.directory}  unit {generated.unit}  rating {generated.rating}"
    )


def lookup_or_register(arguments, registering: bool) -> int:
    resolved = json.loads(arguments.config.read_text())
    registry = Registry.load()
    rows = manifest.read_rows()
    plan = plan_codes(resolved, registry, rows, arguments.bc, arguments.repeat, arguments.epoch)
    codes = [code for code in (plan.bc, plan.rl) if code is not None]
    if registering:
        taken = {row.code for row in rows}
        for code in codes:
            if str(code) in taken:
                raise ValueError(
                    f"{code} is already in the manifest: use another seed, or --repeat N for a "
                    "repeat of the same state and seed"
                )
    for code in codes:
        print(describe(code, registry))
    if plan.numbers_new:
        print("new state: " + ("allocated" if registering else "a number would be allocated"))
    if not registering:
        return 0
    stage = resolved["meta"]["stage"]
    CONFIG_DIRECTORY.mkdir(exist_ok=True)
    primary = plan.rl or plan.bc
    config_path = CONFIG_DIRECTORY / f"{primary}.json"
    shutil.copyfile(arguments.config, config_path)
    reference = str(config_path.relative_to(manifest.MANIFEST_PATH.parents[2]))
    options = {option: getattr(arguments, option) for option in ROW_OPTIONS}
    new_rows = []
    if stage in ("bc", "all"):
        bc_options = dict(options)
        if stage == "all":
            bc_options.update(rating="", verdict=f"rated as {plan.rl}")
        new_rows.append(
            manifest.Row(
                code=str(plan.bc), directory=arguments.directory, config=reference, **bc_options
            )
        )
    if plan.rl is not None:
        if stage == "all":
            source = "same run"
        elif plan.rl.is_scratch:
            source = "none (fresh weights)"
        else:
            source = f"{plan.rl.bc_code} {resolved['meta']['start']}"
        new_rows.append(
            manifest.Row(
                code=str(plan.rl),
                directory=arguments.directory,
                config=reference,
                bc_source=source,
                **options,
            )
        )
    registry.save()
    manifest.write_rows(rows + new_rows, registry)
    return 0


def names_command(arguments, canonical_only: bool) -> int:
    registry = Registry.load()
    rows = manifest.read_rows()
    text = " ".join(arguments.text)
    code = manifest.find_row(rows, text).code
    print(code if canonical_only else describe(parse(code), registry))
    return 0


def render_command() -> int:
    registry = Registry.load()
    manifest.write_rows(manifest.read_rows(), registry)
    return 0


def check_command() -> int:
    registry = Registry.load()
    problems = manifest.check(manifest.read_rows(), registry)
    defaults = resolve.from_settings(None, stage="all", seed=0)
    try:
        registry.flat(defaults)
    except UnmappedSettingError as error:
        problems.append(str(error))
    print("\n".join(problems) if problems else "ok")
    return 1 if problems else 0


def verify_command() -> int:
    registry = Registry.load()
    problems = []
    for row in manifest.read_rows():
        path = manifest.MANIFEST_PATH.parents[2] / row.config
        if row.config and path.exists():
            problems += verify(row, json.loads(path.read_text()), registry)
    print("\n".join(problems) if problems else "ok")
    return 1 if problems else 0


def bump_epoch_command(arguments) -> int:
    registry = Registry.load()
    epoch = registry.bump_epoch(arguments.commit, arguments.reason)
    registry.save()
    print(f"code epoch {epoch}: new states from here")
    return 0


def extend_baseline_command() -> int:
    registry = Registry.load()
    added = registry.extend_baseline(
        registry.flat(resolve.from_settings(None, stage="all", seed=0))
    )
    registry.save()
    print(f"added {added}" if added else "baseline has every setting")
    return 0


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        match arguments.command:
            case "resolve":
                return resolve_command(arguments)
            case "lookup" | "register":
                return lookup_or_register(arguments, arguments.command == "register")
            case "names":
                return names_command(arguments, canonical_only=False)
            case "parse":
                return names_command(arguments, canonical_only=True)
            case "render":
                return render_command()
            case "check":
                return check_command()
            case "verify":
                return verify_command()
            case "bump-epoch":
                return bump_epoch_command(arguments)
            case "extend-baseline":
                return extend_baseline_command()
    except (ValueError, KeyError, LookupError) as error:
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
