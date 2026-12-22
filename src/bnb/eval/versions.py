"""The evaluator's compatibility numbers: how stored games are told apart.

INFERENCE_VERSION is part of a network agent's id (with its checkpoint file hash and weights);
GAME_VERSION is part of every conditions id. Games stored under one number are never mixed with
games under another. Each number is raised by hand, with `python -m bnb.eval versions`, when
the behaviour it names changes; VERSIONS.md lists every change and its reason.

The recorded hashes are the source hashes at the last acknowledged change. The guard test fails
when the current hash differs from the recorded one; `versions --bump KIND --reason TEXT`
(behaviour changed: new number, new recorded hash) or `versions --acknowledge --reason TEXT`
(no behaviour change: new recorded hash only) clears it and appends the VERSIONS.md line.
The lines between the markers are rewritten by that command.
"""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
KINDS = ("inference", "game")

# BEGIN RECORDED
INFERENCE_VERSION = 1
GAME_VERSION = 1
RECORDED_INFERENCE_HASH = "72473346943a"
RECORDED_GAME_HASH = "590d47499df6"
# END RECORDED


def game_files() -> list[Path]:
    """The source that decides a game: src/bnb/game (with tuning.py, which derives the card),
    src/bnb/scripted (not their tests) and src/bnb/contract.py."""
    return sorted(
        [
            *(PACKAGE / "game").glob("*.py"),
            *(PACKAGE / "scripted").glob("*.py"),
            PACKAGE / "contract.py",
        ]
    )


def inference_files() -> list[Path]:
    """The source a network agent acts through besides the game: src/bnb/model (not its tests)
    and the runner."""
    return sorted([*(PACKAGE / "model").glob("*.py"), PACKAGE / "eval" / "runner.py"])


def source_hash(files) -> str:
    """12 hex digits of the SHA-256 of the files' relative names and bytes."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(PACKAGE)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def current_hashes() -> dict[str, str]:
    return {"inference": source_hash(inference_files()), "game": source_hash(game_files())}


def recorded_hashes() -> dict[str, str]:
    return {"inference": RECORDED_INFERENCE_HASH, "game": RECORDED_GAME_HASH}


def numbers() -> dict[str, int]:
    return {"inference": INFERENCE_VERSION, "game": GAME_VERSION}


def stale_kinds() -> list[str]:
    """The kinds whose current source hash differs from the recorded one."""
    current, recorded = current_hashes(), recorded_hashes()
    return [kind for kind in KINDS if current[kind] != recorded[kind]]


def record(
    kind: str,
    reason: str,
    *,
    bump: bool,
    commit: str,
    versions_path: Path | None = None,
    changelog_path: Path | None = None,
) -> int:
    """Records the current source hash of `kind` (and raises its number when `bump`) in the
    versions file and appends the changelog line. Returns the kind's number."""
    versions_path = versions_path or Path(__file__)
    changelog_path = changelog_path or Path(__file__).with_name("VERSIONS.md")
    text = versions_path.read_text()
    number = int(re.search(rf"^{kind.upper()}_VERSION = (\d+)$", text, re.M).group(1))
    if bump:
        number += 1
        text = re.sub(
            rf"^{kind.upper()}_VERSION = \d+$",
            f"{kind.upper()}_VERSION = {number}",
            text,
            flags=re.M,
        )
    text = re.sub(
        rf'^RECORDED_{kind.upper()}_HASH = "\w*"$',
        f'RECORDED_{kind.upper()}_HASH = "{current_hashes()[kind]}"',
        text,
        flags=re.M,
    )
    versions_path.write_text(text)
    label = reason if bump else f"no behaviour change: {reason}"
    with changelog_path.open("a") as file:
        file.write(f"| {kind} | {number} | {commit} | {label} |\n")
    return number


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=PACKAGE, capture_output=True, text=True
    ).stdout.strip()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m bnb.eval versions",
        description="Show the evaluator's version numbers, or record a change to them.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--bump",
        choices=KINDS,
        help="behaviour changed: raise this kind's number and record its hash",
    )
    action.add_argument(
        "--acknowledge",
        action="store_true",
        help="no behaviour change: record the current hash of every changed kind",
    )
    parser.add_argument("--reason", help="one line for VERSIONS.md (required with an action)")
    parser.add_argument("--commit", default=None, help="the commit to name (default HEAD)")
    arguments = parser.parse_args(argv)
    if arguments.bump or arguments.acknowledge:
        if not arguments.reason:
            parser.error("--reason is required")
        commit = arguments.commit or head_commit()
        kinds = [arguments.bump] if arguments.bump else stale_kinds()
        for kind in kinds:
            number = record(kind, arguments.reason, bump=bool(arguments.bump), commit=commit)
            print(f"{kind}: version {number}, hash recorded")
        if not kinds:
            print("nothing changed")
        return
    current, recorded = current_hashes(), recorded_hashes()
    for kind in KINDS:
        state = (
            "recorded"
            if current[kind] == recorded[kind]
            else f"CHANGED (recorded {recorded[kind]})"
        )
        print(f"{kind}: version {numbers()[kind]}, hash {current[kind]} {state}")
