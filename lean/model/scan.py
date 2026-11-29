"""The linear recurrence h_t = decay_t h_(t-1) + update_t over the leading (time) axis in one
pass: a Triton kernel on a GPU (one thread per channel; tiles of CHUNK ticks combined by an
associative scan of the ticks' affine maps, the state carried from tile to tile; forward and
backward), a loop over T on the CPU. A custom operator (torch.library), so a compiled graph
calls it as one opaque node at any shape, static or dynamic.

The state is float32 (decided 2026-11-23): the inputs are cast to float32 and the states
returned in float32. Backward (with g_t = dL/dh_t from the output and the later states):
g_t = grad_t + decay_(t+1) g_(t+1); d decay_t = g_t h_(t-1); d update_t = g_t;
d initial = decay_0 g_0.
"""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # a CPU-only install: the loop below
    triton = None

# Channels per Triton program and ticks per tile (queue item 29, measured on the laptop's 4070
# at the micro-batch's 512 ticks x 2,304 channels: forward 0.097 -> 0.034 ms, backward 0.188 ->
# 0.044 ms; at 128 x 9,216 0.040 -> 0.031 and 0.068 -> 0.041). Small programs spread the few
# channels over the SMs; a tile of CHUNK ticks is loaded at once and combined in registers.
BLOCK = 32
CHUNK = 32


if triton is not None:

    @triton.jit
    def _compose(a_first, b_first, a_second, b_second):
        # The affine maps h -> a h + b of two consecutive ticks, the first applied first:
        # h -> a_second (a_first h + b_first) + b_second (associative).
        return a_first * a_second, a_second * b_first + b_second

    @triton.jit
    def _forward_kernel(
        decay, update, initial, states, ticks, channels, BLOCK: tl.constexpr, CHUNK: tl.constexpr
    ):
        # Per tile of CHUNK ticks: the prefix maps by tl.associative_scan, applied to the state
        # carried in from the tile before (padding ticks past T are the identity map).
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
    def _backward_kernel(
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
        # g_t = decay_(t+1) g_(t+1) + grad_t (decay_T taken as 0): the same maps scanned in
        # reverse per tile, from the last tile back, g carried from the tile after.
        columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = columns < channels
        rows = tl.arange(0, CHUNK)
        carried = tl.zeros([BLOCK], dtype=tl.float32)  # g at the first tick of the tile after
        start_values = tl.load(initial + columns, mask=valid, other=0.0)
        tiles = tl.cdiv(ticks, CHUNK)
        for step in range(tiles):
            tick = (tiles - 1 - step) * CHUNK + rows[:, None]
            offset = tick * channels + columns[None, :]
            mask = (tick < ticks) & valid[None, :]
            following = tl.load(
                decay + offset + channels, mask=(tick + 1 < ticks) & valid[None, :], other=0.0
            )
            g_in = tl.load(grad + offset, mask=mask, other=0.0)
            product, total = tl.associative_scan((following, g_in), 0, _compose, reverse=True)
            g = product * carried[None, :] + total
            previous = tl.load(states + offset - channels, mask=(tick > 0) & mask, other=0.0)
            previous = tl.where(tick == 0, start_values[None, :], previous)
            tl.store(decay_grad + offset, g * previous, mask=mask)
            tl.store(update_grad + offset, g, mask=mask)
            carried = tl.sum(tl.where(rows[:, None] == 0, g, 0.0), 0)
        first = tl.load(decay + columns, mask=valid, other=0.0)
        tl.store(initial_grad + columns, first * carried, mask=valid)


def _grid(channels: int):
    return (triton.cdiv(channels, BLOCK),)


@torch.library.custom_op("lean::linear_scan", mutates_args=())
def _scan(decay: Tensor, update: Tensor, initial: Tensor) -> Tensor:
    ticks = update.shape[0]
    if update.is_cuda and triton is not None:
        states = torch.empty_like(update)
        channels = initial.numel()
        _forward_kernel[_grid(channels)](
            decay, update, initial, states, ticks, channels, BLOCK, CHUNK
        )
        return states
    rows, state = [], initial
    for tick in range(ticks):
        state = decay[tick] * state + update[tick]
        rows.append(state)
    return torch.stack(rows)


@_scan.register_fake
def _(decay, update, initial):
    return torch.empty_like(update)


@torch.library.custom_op("lean::linear_scan_backward", mutates_args=())
def _scan_backward(
    decay: Tensor, states: Tensor, initial: Tensor, grad: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    ticks = states.shape[0]
    if states.is_cuda and triton is not None:
        decay_grad, update_grad = torch.empty_like(states), torch.empty_like(states)
        initial_grad = torch.empty_like(initial)
        channels = initial.numel()
        _backward_kernel[_grid(channels)](
            decay,
            states,
            initial,
            grad,
            decay_grad,
            update_grad,
            initial_grad,
            ticks,
            channels,
            BLOCK,
            CHUNK,
        )
        return decay_grad, update_grad, initial_grad
    carried = torch.zeros_like(initial)
    following = torch.zeros_like(initial)
    decay_rows, update_rows = [], []
    for tick in reversed(range(ticks)):
        g = grad[tick] + following * carried
        previous = states[tick - 1] if tick > 0 else initial
        decay_rows.append(g * previous)
        update_rows.append(g)
        carried, following = g, decay[tick]
    return (
        torch.stack(decay_rows[::-1]),
        torch.stack(update_rows[::-1]),
        following * carried,
    )


@_scan_backward.register_fake
def _(decay, states, initial, grad):
    return torch.empty_like(states), torch.empty_like(states), torch.empty_like(initial)


def _setup(ctx, inputs, output):
    decay, _, initial = inputs
    ctx.save_for_backward(decay, output, initial)


def _backward(ctx, grad):
    decay, states, initial = ctx.saved_tensors
    return _scan_backward(decay, states, initial, grad.contiguous())


_scan.register_autograd(_backward, setup_context=_setup)


def linear_scan(decay: Tensor, update: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
    """h_t = decay_t h_(t-1) + update_t over the leading axis from h_(-1) = initial, in one
    pass, float32. decay, update (T, ...) broadcasting to update's shape; initial (...).
    Returns every h (T, ...) float32 and the last. One tick (the rollout's step) is the plain
    product and sum, which a compiled graph fuses with its neighbours."""
    if update.shape[0] == 1:
        states = decay.float() * initial.float() + update.float()
        return states, states[-1]
    update = update.float().contiguous()
    decay = decay.float().expand_as(update).contiguous()
    initial = initial.float().expand_as(update[0]).contiguous()
    states = _scan(decay, update, initial)
    return states, states[-1]
