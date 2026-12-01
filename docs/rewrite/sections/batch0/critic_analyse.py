"""Tables from critic.py's files: the value head against the realised discounted returns and
the win probability against the realised result, per file (checkpoint, opponent, size), by
time to the game's end and by fog.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/batch0/critic_analyse.py \
        OUT_DIR NAME=FILE.pt [NAME=FILE.pt ...]

Writes OUT_DIR/critic.csv (one row per file, split, level) and OUT_DIR/calibration.csv
(win-probability deciles), and prints markdown tables.

Per level: explained variance 1 - Var(G - V) / Var(G) (v2's and the learner's critic/
metric), r2 = 1 - mean((G - V)^2) / Var(G) (the bias counts against it), the correlation,
the bias mean(V - G). Win probability: Brier score, the base-rate Brier (the realised win
share's own variance), Brier skill 1 - Brier / base, and by decile of the prediction the
mean prediction against the realised share (a win 1, a draw 0.5).
"""

import csv
import sys
from pathlib import Path

import torch

TIME_BINS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 30.0), (30.0, float("inf")))


def prepare(path: str) -> dict:
    record = torch.load(path, weights_only=False)
    games = record["final_game"].long()
    order = torch.argsort(games)
    games = games[order]
    final = record["final_final"][order]
    length = record["final_length"][order].long()
    result = record["final_result"][order].long()
    sample_game = record["game"].long()
    position = torch.searchsorted(games, sample_game)
    position = position.clamp(max=len(games) - 1)
    known = games[position] == sample_game  # samples of games that ended in the file
    position = position[known]
    slot = record["slot"].long()[known]
    tick = record["tick"].long()[known]
    start = record["start"][known]
    end = final[position, slot]
    discount = torch.tensor(record["discount"], dtype=torch.float64)
    realised = (end - start) / discount ** tick[:, None].double()
    seat = record["seat"].long()[known]
    outcome = result[position]
    win = torch.where(outcome == 2, 0.5, (outcome == seat).double())
    remaining = (length[position] - tick).double() * record["tick_length"]
    return {
        "levels": record["levels"],
        "value": record["value"][known].double(),
        "realised": realised,
        "win_probability": record["win_probability"][known].double(),
        "win": win,
        "remaining": remaining,
        "hidden": record["hidden"][known].bool(),
        "game": sample_game[known],
        "games": len(games),
        "draws": int((result == 2).sum()),
        "length_mean": float(length.double().mean()) * record["tick_length"],
        "partial": record["partial"],
    }


def level_metrics(value: torch.Tensor, realised: torch.Tensor) -> dict:
    n = value.shape[0]
    if n < 2:
        return {"n": n}
    error = realised - value
    variance = realised.var()
    return {
        "n": n,
        "mean_value": float(value.mean()),
        "mean_return": float(realised.mean()),
        "bias": float(-error.mean()),
        "explained_variance": float(1 - error.var() / variance),
        "r2": float(1 - (error**2).mean() / variance),
        "correlation": float(torch.corrcoef(torch.stack([value, realised]))[0, 1]),
        "std_return": float(realised.std()),
    }


def win_metrics(probability: torch.Tensor, win: torch.Tensor) -> dict:
    n = probability.shape[0]
    if n < 2:
        return {"n": n}
    brier = float(((probability - win) ** 2).mean())
    base = float(((win.mean() - win) ** 2).mean())
    return {
        "n": n,
        "mean_probability": float(probability.mean()),
        "win_share": float(win.mean()),
        "brier": brier,
        "brier_base": base,
        "brier_skill": 1 - brier / base if base > 0 else float("nan"),
    }


def deciles(probability: torch.Tensor, win: torch.Tensor) -> list[tuple]:
    edges = torch.linspace(0, 1, 11, dtype=torch.float64)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        chosen = (probability >= low) & ((probability < high) | (high == 1))
        count = int(chosen.sum())
        rows.append(
            (
                float(low),
                float(high),
                count,
                float(probability[chosen].mean()) if count else float("nan"),
                float(win[chosen].mean()) if count else float("nan"),
            )
        )
    return rows


def splits(data: dict):
    everything = torch.ones_like(data["hidden"])
    yield "all", "all", everything
    for fog, mask in (("no enemy hidden", ~data["hidden"]), ("some enemy hidden", data["hidden"])):
        yield "all", fog, mask
    for low, high in TIME_BINS:
        in_bin = (data["remaining"] >= low) & (data["remaining"] < high)
        label = f"{low:g}-{high:g} s" if high != float("inf") else f"{low:g}+ s"
        yield label, "all", in_bin
        for fog, mask in (("no enemy hidden", ~data["hidden"]), ("some enemy hidden", data["hidden"])):
            yield label, fog, in_bin & mask


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, calibration_rows = [], []
    for argument in sys.argv[2:]:
        name, _, path = argument.partition("=")
        data = prepare(path)
        levels = data["levels"]
        print(
            f"\n### {name}: {data['games']} games ({data['draws']} draws), mean length "
            f"{data['length_mean']:.1f} s, {data['value'].shape[0]} ship-ticks"
            f"{' PARTIAL' if data['partial'] else ''}\n"
        )
        header = "| time left | fog | n | " + " | ".join(
            f"{level} EV / r2 / bias" for level in levels
        ) + " | win Brier (base) skill | mean p / realised |"
        print(header)
        print("|" + "---|" * (header.count("|") - 1))
        for time_label, fog, mask in splits(data):
            win = win_metrics(data["win_probability"][mask], data["win"][mask])
            cells = []
            for index, level in enumerate(levels):
                metrics = level_metrics(data["value"][mask, index], data["realised"][mask, index])
                rows.append({"name": name, "time_left": time_label, "fog": fog, "level": level,
                             "games": data["games"], **metrics})  # fmt: skip
                cells.append(
                    f"{metrics['explained_variance']:.3f} / {metrics['r2']:.3f} / {metrics['bias']:+.2f}"
                    if metrics["n"] >= 2
                    else "-"
                )
            rows.append({"name": name, "time_left": time_label, "fog": fog, "level": "win_probability",
                         "games": data["games"], **win})  # fmt: skip
            win_cell = (
                f"{win['brier']:.3f} ({win['brier_base']:.3f}) {win['brier_skill']:.3f} | "
                f"{win['mean_probability']:.3f} / {win['win_share']:.3f}"
                if win["n"] >= 2
                else "- | -"
            )
            print(f"| {time_label} | {fog} | {int(mask.sum())} | " + " | ".join(cells) + f" | {win_cell} |")
        print("\nWin-probability deciles (all ticks): predicted range, n, mean predicted, realised")
        for low, high, count, predicted, realised in deciles(data["win_probability"], data["win"]):
            calibration_rows.append({"name": name, "low": low, "high": high, "n": count,
                                     "predicted": predicted, "realised": realised})  # fmt: skip
            print(f"  {low:.1f}-{high:.1f}: n {count}, {predicted:.3f} -> {realised:.3f}")
    keys = sorted({key for row in rows for key in row}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "critic.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "calibration.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(calibration_rows[0]))
        writer.writeheader()
        writer.writerows(calibration_rows)


if __name__ == "__main__":
    main()
