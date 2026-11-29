"""Queue item 29 prototype: the linear scan with CHUNK ticks loaded as one tile and combined by
tl.associative_scan (the affine maps h -> a h + b compose associatively), the state carried
between tiles. Checked against lean.model.scan and timed at the micro-batch's shapes.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/scan_chunked.py
"""

import json
import statistics
import sys

import torch
import triton
import triton.language as tl

from lean.model import scan


@triton.jit
def _compose(a_first, b_first, a_second, b_second):
    # h -> a_second (a_first h + b_first) + b_second
    return a_first * a_second, a_second * b_first + b_second


@triton.jit
def _forward_chunked(
    decay, update, initial, states, ticks, channels, BLOCK: tl.constexpr, CHUNK: tl.constexpr
):
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < channels
    rows = tl.arange(0, CHUNK)
    state = tl.load(initial + columns, mask=valid, other=0.0)
    for start in range(0, ticks, CHUNK):
        tick = start + rows[:, None]
        offset = tick * channels + columns[None, :]
        mask = (tick < ticks) & valid[None, :]
        a = tl.load(decay + offset, mask=mask, other=1.0)
        b = tl.load(update + offset, mask=mask, other=0.0)
        product, total = tl.associative_scan((a, b), 0, _compose)
        h = product * state[None, :] + total
        tl.store(states + offset, h, mask=mask)
        state = tl.sum(tl.where(rows[:, None] == CHUNK - 1, h, 0.0), 0)


@triton.jit
def _backward_chunked(
    decay,
    states,
    initial,
    grad,
    decay_grad,
    update_grad,
    initial_grad,
    ticks,
    channels,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < channels
    rows = tl.arange(0, CHUNK)
    carried = tl.zeros([BLOCK], dtype=tl.float32)  # g at the first tick of the later tile
    chunks = tl.cdiv(ticks, CHUNK)
    for step in range(chunks):
        start = (chunks - 1 - step) * CHUNK
        tick = start + rows[:, None]
        offset = tick * channels + columns[None, :]
        mask = (tick < ticks) & valid[None, :]
        # g_t = decay_(t+1) g_(t+1) + grad_t; decay_T is taken as 0.
        following = tl.load(
            decay + offset + channels, mask=(tick + 1 < ticks) & valid[None, :], other=0.0
        )
        g_in = tl.load(grad + offset, mask=mask, other=0.0)
        product, total = tl.associative_scan((following, g_in), 0, _compose, reverse=True)
        g = product * carried[None, :] + total
        previous = (
            tl.load(states + offset - channels, mask=(tick > 0) & mask, other=0.0)
            + tl.where(tick == 0, 1.0, 0.0)
            * tl.load(initial + columns, mask=valid, other=0.0)[None, :]
        )
        tl.store(decay_grad + offset, g * previous, mask=mask)
        tl.store(update_grad + offset, g, mask=mask)
        carried = tl.sum(tl.where(rows[:, None] == 0, g, 0.0), 0)
    first = tl.load(decay + columns, mask=valid, other=0.0)
    tl.store(initial_grad + columns, first * carried, mask=valid)


def forward(decay, update, initial, block, chunk):
    states = torch.empty_like(update)
    channels = initial.numel()
    _forward_chunked[(triton.cdiv(channels, block),)](
        decay, update, initial, states, update.shape[0], channels, block, chunk
    )
    return states


def backward(decay, states, initial, grad, block, chunk):
    decay_grad, update_grad = torch.empty_like(states), torch.empty_like(states)
    initial_grad = torch.empty_like(initial)
    channels = initial.numel()
    _backward_chunked[(triton.cdiv(channels, block),)](
        decay,
        states,
        initial,
        grad,
        decay_grad,
        update_grad,
        initial_grad,
        states.shape[0],
        channels,
        block,
        chunk,
    )
    return decay_grad, update_grad, initial_grad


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
    configs = [(int(b), int(c)) for b, c in (item.split("x") for item in sys.argv[1:])] or [
        (64, 16),
        (32, 16),
        (64, 32),
        (32, 32),
        (128, 16),
        (64, 8),
    ]
    for ticks, views in ((512, 2), (128, 8), (513, 2)):
        shape = (ticks, views, 9, 128)
        torch.manual_seed(0)
        decay = torch.rand(shape, device=device) * 0.5 + 0.5
        update = torch.randn(shape, device=device)
        initial = torch.randn(shape[1:], device=device)
        grad = torch.randn(shape, device=device)
        reference = scan._scan(decay, update, initial)
        reference_grads = scan._scan_backward(decay, reference, initial, grad)
        base_forward = time_it(lambda: scan._scan(decay, update, initial))
        base_backward = time_it(lambda: scan._scan_backward(decay, reference, initial, grad))
        print(
            json.dumps(
                {
                    "ticks": ticks,
                    "views": views,
                    "base_forward_ms": round(base_forward, 4),
                    "base_backward_ms": round(base_backward, 4),
                }
            ),
            flush=True,
        )
        for block, chunk in configs:
            states = forward(decay, update, initial, block, chunk)
            grads = backward(decay, reference, initial, grad, block, chunk)
            error = (states - reference).abs().max().item()
            grad_errors = [
                ((mine - theirs).abs().max() / theirs.abs().max()).item()
                for mine, theirs in zip(grads, reference_grads, strict=True)
            ]
            f = time_it(lambda: forward(decay, update, initial, block, chunk))
            b = time_it(lambda: backward(decay, reference, initial, grad, block, chunk))
            print(
                json.dumps(
                    {
                        "block": block,
                        "chunk": chunk,
                        "forward_ms": round(f, 4),
                        "backward_ms": round(b, 4),
                        "forward_error": error,
                        "grad_relative_errors": grad_errors,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
