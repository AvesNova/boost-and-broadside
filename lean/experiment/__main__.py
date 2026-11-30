"""Paired-seed experiments from a committed spec (lean.experiment.spec's docstring).

    python -m lean.experiment run SPEC [--dry-run]   # every (arm, seed) run, then the rating
    python -m lean.experiment train SPEC             # the runs only
    python -m lean.experiment rate SPEC              # the rating only (every run finished)
    python -m lean.experiment analyse SPEC [--ratings CSV] [--json FILE]

`run` and `train` skip finished runs and resume partial ones (lean.experiment.runner); they
refuse a spec that is not committed as it is, tracked files with uncommitted changes, a
started run whose settings the spec has since changed, and (a confirm spec) seeds the screen
stage used. `--dry-run` prints the plan: every job's status, folder, settings hash and
command. `analyse` reads the spec's ratings CSV (rating.csv, written by `rate`) or `--ratings`
(any CSV of agent, size, rating, se whose agents are run labels such as `entropy/seed7` or
the runs' checkpoints) and prints the analysis (lean.experiment.analysis); `--json` also
writes it as JSON.
"""

import argparse
import json
import sys
from pathlib import Path

from lean.experiment import runner
from lean.experiment.spec import SpecError, parse


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("run", "train", "rate", "analyse"))
    parser.add_argument("spec", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument("--ratings", type=Path, default=None, help="analyse: a ratings CSV")
    parser.add_argument("--json", type=Path, default=None, help="analyse: write the JSON here")
    arguments = parser.parse_args()
    try:
        spec = parse(arguments.spec)
    except SpecError as error:
        raise SystemExit(f"spec: {error}") from error

    if arguments.command == "analyse":
        from lean.experiment import analysis

        ratings = arguments.ratings or spec.rating.csv
        if not ratings.exists():
            raise SystemExit(f"no ratings CSV at {ratings} (lean.experiment rate, or --ratings)")
        result = analysis.analyse(spec, analysis.read_ratings(ratings))
        print(analysis.report(spec, result))
        if arguments.json is not None:
            arguments.json.write_text(json.dumps(result, indent=2) + "\n")
        return
    sys.exit(
        runner.run(
            spec,
            dry_run=arguments.dry_run,
            train=arguments.command in ("run", "train"),
            rate=arguments.command in ("run", "rate"),
        )
    )


if __name__ == "__main__":
    main()
