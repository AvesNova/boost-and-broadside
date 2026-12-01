"""Markdown tables for batch 0's lean.eval results.

    python docs/rewrite/sections/batch0/tables.py handoff LADDER.csv REPORT.txt
    python docs/rewrite/sections/batch0/tables.py dilution PLAY_LOG [PLAY_LOG ...] -- ATTENTION.json ...

handoff: per BC checkpoint (steps) the live and EMA ratings (Elo, the yardstick 1000) and
their gap, and each one's score against the yardstick from the store (report). dilution: the
`play` scores per size and pairing, and the attention mass on the game token and the fields
per layer and head (as run, and for the corrected network the same queries without the
correction).
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

NET = re.compile(r"net (\S+) \((live|ema|uniform)\)")
SCORE = re.compile(
    r"([\d.]+) \+- ([\d.]+) \((\d+)-(\d+)-(\d+) of (\d+)\)\s+(.*?)\s+vs\s+(.*)$"
)


def steps_of(path: str) -> int:
    return int(re.search(r"_(\d+)\.pt", path).group(1))


def handoff(ladder_path: str, report_path: str) -> None:
    ratings = {}
    with open(ladder_path) as file:
        for row in csv.DictReader(file):
            match = NET.search(row["name"])
            if match:
                ratings[(steps_of(match.group(1)), match.group(2))] = (
                    float(row["rating"]), float(row["error"]), int(row["games"] or 0)
                )
    scores = {}
    for line in Path(report_path).read_text().splitlines():
        match = SCORE.search(line)
        if not match:
            continue
        net = NET.search(match.group(8)) or NET.search(match.group(7))
        if net is None:
            continue
        score, error, games = float(match.group(1)), float(match.group(2)), int(match.group(6))
        if NET.search(match.group(7)):  # the network was seat A: its own score
            pass
        else:  # the yardstick was seat A: the network's score is 1 - score
            score = 1.0 - score
        scores[(steps_of(net.group(1)), net.group(2))] = (score, error, games)
    print("| BC steps (M) | live Elo | EMA Elo | live - EMA | live score vs yardstick | EMA score vs yardstick |")
    print("|---|---|---|---|---|---|")
    for steps in sorted({key[0] for key in ratings}):
        live, ema = ratings.get((steps, "live")), ratings.get((steps, "ema"))
        gap = (
            f"{live[0] - ema[0]:+.0f} +- {math.hypot(live[1], ema[1]):.0f}"
            if live and ema
            else "-"
        )

        def rating(entry):
            return f"{entry[0]:.0f} +- {entry[1]:.0f} ({entry[2]})" if entry else "-"

        def score(key):
            entry = scores.get(key)
            return f"{entry[0]:.3f} +- {entry[1]:.3f} ({entry[2]})" if entry else "-"

        print(
            f"| {steps / 1e6:.1f} | {rating(live)} | {rating(ema)} | {gap} | "
            f"{score((steps, 'live'))} | {score((steps, 'ema'))} |"
        )


def short(name: str) -> str:
    if "yardstick" in name:
        return "yardstick"
    if "corrected" in name:
        return "corrected"
    if "net " in name:
        return "plain"
    return name


def dilution(logs: list[str], attention: list[str]) -> None:
    print("| size | A | B | A's score | games |")
    print("|---|---|---|---|---|")
    for path in logs:
        size = re.search(r"play_(\d+v\d+)", path).group(1)
        for line in Path(path).read_text().splitlines():
            match = SCORE.search(line)
            if match:
                print(
                    f"| {size} | {short(match.group(7))} | {short(match.group(8))} | "
                    f"{float(match.group(1)):.3f} +- {float(match.group(2)):.3f} "
                    f"({match.group(3)}-{match.group(4)}-{match.group(5)}) | {match.group(6)} |"
                )
    print()
    print(
        "| run | layer | mean ship keys | correction | game mass h0 / h1 | field mass h0 / h1 | "
        "game mass without correction h0 / h1 | field mass without correction h0 / h1 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for path in attention:
        data = json.loads(Path(path).read_text())
        name = Path(path).stem.removeprefix("attention_")
        for layer, queries in enumerate(data["queries"]):
            def pair(key):
                return " / ".join(f"{value:.3f}" for value in data[key][layer])

            print(
                f"| {name} | {layer} | {data['mean_ship_keys'][layer]:.1f} | "
                f"{data['mean_correction'][layer]:.2f} | {pair('game_mass')} | {pair('field_mass')} | "
                f"{pair('game_mass_without_correction')} | {pair('field_mass_without_correction')} |"
            )


def main() -> None:
    if sys.argv[1] == "handoff":
        handoff(sys.argv[2], sys.argv[3])
    else:
        split = sys.argv.index("--")
        dilution(sys.argv[2:split], sys.argv[split + 1 :])


if __name__ == "__main__":
    main()
