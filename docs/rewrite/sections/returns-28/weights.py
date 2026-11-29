"""Queue item 28: advantage shares for candidate reward weights from analyse.py's unit-weight
covariances (the share of level l: w_l Cov(A_l, A w) / Var(A w), advantage_shares' rule),
and the weights that would give every level an equal share (outcome weight fixed at 10).

    uv run --no-sync python docs/rewrite/sections/returns-28/weights.py OUT.json
"""

import json
import sys

import numpy as np


def shares(covariance, weights):
    total = covariance @ weights
    return weights * total / float(weights @ total)


def equal_shares(covariance, outcome=10.0):
    weights = np.array([1.0, 1.0, outcome])
    for _ in range(500):
        s = shares(covariance, weights)
        weights[:2] *= (1 / 3 / np.maximum(s[:2], 1e-9)) ** 0.25
    return weights


def main():
    report = json.load(open(sys.argv[1]))
    candidates = {"current (2.74, 2.83, 10)": (2.74, 2.83, 10.0)}
    price = report["price_4v4"]
    candidates["priced (4v4)"] = (price["damage_price_per_100"], price["kill_price"], 10.0)
    for size in ("4v4", "1v1", "16v16"):
        if size not in report:
            continue
        for scheme in ("old", "new"):
            for critic in ("zero", "material"):
                c = np.array(report[size][f"advantage_{scheme}_{critic}"]["covariance"])
                line = []
                for name, w in candidates.items():
                    s = shares(c, np.array(w))
                    line.append(f"{name}: " + " / ".join(f"{x:.3f}" for x in s))
                eq = equal_shares(c)
                line.append("equal at " + ", ".join(f"{x:.3g}" for x in eq))
                print(f"{size} {scheme} {critic}: " + "; ".join(line))


if __name__ == "__main__":
    main()
