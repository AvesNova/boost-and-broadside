"""Queue item 28: value supports for given reward weights from analyse.py's saved Monte Carlo
returns (unit weight, gamma 0.9997), with calibrate-15/analyse.py's occupancy rules.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/returns-28/supports.py \
        OUT.returns.pt W_DAMAGE W_KILL W_OUTCOME [KNEE_FACTOR ...]

Range: symmetric, +-the largest |0.1st| or |99.9th| percentile over the three team sizes,
rounded out to 2 significant figures (the rest lies in the buffer columns; the clamped share
is reported). Knee: the event rule, one event's size (a hit: 8 points / 100 x W_DAMAGE; a
kill or a death: W_KILL) times each KNEE_FACTOR (default e^-3, the current rule); the
outcome linear. 63 bins.
"""

import importlib.util
import math
import sys
from pathlib import Path

import torch

from lean.model.geometry import GeometryColumn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "calibrate15", HERE.parent / "calibrate-15" / "analyse.py"
)
calibrate15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibrate15)

LEVELS = ("damage", "kill_death", "outcome")
HIT_POINTS = 8.0


def round_out(x: float) -> float:
    exponent = math.floor(math.log10(x)) - 1
    step = 10.0**exponent
    return round(math.ceil(x / step) * step, 10)


def main() -> None:
    returns = torch.load(sys.argv[1])
    weights = [float(w) for w in sys.argv[2:5]]
    factors = [float(f) for f in sys.argv[5:]] or [math.exp(-3)]
    events = (HIT_POINTS / 100.0 * weights[0], weights[1], None)
    for level, name in enumerate(LEVELS):
        values = {n: returns[n][:, level] * weights[level] for n in sorted(returns)}
        edges = []
        for n, v in values.items():
            ordered = torch.sort(v).values
            last = ordered.numel() - 1
            low, high = float(ordered[round(0.001 * last)]), float(ordered[round(0.999 * last)])
            edges.append(max(abs(low), abs(high)))
            print(
                f"{name} {n}v{n}: min {float(ordered[0]):.3g}, 0.1% {low:.3g}, "
                f"99.9% {high:.3g}, max {float(ordered[-1]):.3g}"
            )
        bound = round_out(max(edges))
        knees = [0.0] if events[level] is None else [events[level] * f for f in factors]
        for knee in knees:
            column = GeometryColumn(name, 63, round(knee, 4) if knee else 0.0, -bound, bound)
            for n, v in values.items():
                line = calibrate15.occupancy_line(calibrate15.occupancy(v.numpy(), column))
                print(f"  +-{bound} knee {column.knee} {n}v{n}: {line}")


if __name__ == "__main__":
    main()
