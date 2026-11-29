"""Queue item 29: the linear scan (lean.model.scan) forward and backward at the micro-batch's
shapes: T ticks x (views x 9 tokens x 128 channels). CUDA events, median of 50.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/scan_bench.py
"""

import json
import statistics

import torch

from lean.model import scan


def time_it(function, repeats: int = 50) -> float:
    for _ in range(5):
        function()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main() -> None:
    device = torch.device("cuda")
    for ticks, views in ((512, 2), (128, 8), (512, 8)):
        shape = (ticks, views, 9, 128)
        decay = torch.rand(shape, device=device) * 0.5 + 0.5
        update = torch.randn(shape, device=device)
        initial = torch.randn(shape[1:], device=device)
        grad = torch.randn(shape, device=device)
        states = scan._scan(decay, update, initial)
        forward = time_it(lambda: scan._scan(decay, update, initial))
        backward = time_it(lambda: scan._scan_backward(decay, states, initial, grad))
        print(
            json.dumps(
                {
                    "ticks": ticks,
                    "views": views,
                    "channels": views * 9 * 128,
                    "forward_ms": round(forward, 4),
                    "backward_ms": round(backward, 4),
                    "block": scan.BLOCK,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
