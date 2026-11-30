"""A gated recurrent unit (torch.nn.GRU's cell) over the leading (time) axis, with the carry
zeroed before a tick whose `fresh` is 0 and after a tick whose `keep` is 0:

    previous = fresh_t h_(t-1)
    hidden = previous W^T + b                      (reset, update, new rows)
    reset_t = sigmoid(input_reset + hidden_reset)
    update_t = sigmoid(input_update + hidden_update)
    candidate_t = tanh(input_new + reset_t hidden_new)
    h_t = keep_t (candidate_t + update_t (previous - candidate_t))

`input` is the caller's input projection (T, ..., 3 width). Every step runs in float32 with
autocast off. One tick (the rollout's step) is plain tensor operations, which a compiled graph
fuses and torch.func.vmap batches; T ticks are one custom operator (torch.library), a loop
over the ticks with its own backward loop, so a compiled graph calls it as one opaque node at
any T (an unrolled loop would compile in time growing with T).
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def _tick(projection: Tensor, previous: Tensor, weight: Tensor, bias: Tensor):
    """One tick from the masked previous state: the new state before `keep`, and the reset
    gate, update gate, candidate and hidden new rows (backward's saved values)."""
    hidden = F.linear(previous, weight, bias)
    width = previous.shape[-1]
    gates = torch.sigmoid(projection[..., : 2 * width] + hidden[..., : 2 * width])
    reset, update = gates[..., :width], gates[..., width:]
    hidden_new = hidden[..., 2 * width :]
    candidate = torch.tanh(torch.addcmul(projection[..., 2 * width :], reset, hidden_new))
    return torch.lerp(candidate, previous, update), reset, update, candidate, hidden_new


@torch.library.custom_op("lean::gru_sequence", mutates_args=())
def _sequence(
    projection: Tensor, weight: Tensor, bias: Tensor, initial: Tensor, fresh: Tensor, keep: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    states, resets, updates, candidates, hidden_news = [], [], [], [], []
    state = initial
    with torch.autocast(projection.device.type, enabled=False):
        for tick in range(projection.shape[0]):
            new, reset, update, candidate, hidden_new = _tick(
                projection[tick], fresh[tick] * state, weight, bias
            )
            state = keep[tick] * new
            for rows, value in zip(
                (states, resets, updates, candidates, hidden_news),
                (state, reset, update, candidate, hidden_new),
                strict=True,
            ):
                rows.append(value)
    return tuple(torch.stack(rows) for rows in (states, resets, updates, candidates, hidden_news))


@_sequence.register_fake
def _(projection, weight, bias, initial, fresh, keep):
    shape = projection.shape[:-1] + initial.shape[-1:]
    return tuple(projection.new_empty(shape) for _ in range(5))


@torch.library.custom_op("lean::gru_sequence_backward", mutates_args=())
def _sequence_backward(
    weight: Tensor,
    initial: Tensor,
    fresh: Tensor,
    keep: Tensor,
    states: Tensor,
    resets: Tensor,
    updates: Tensor,
    candidates: Tensor,
    hidden_news: Tensor,
    grad: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    with torch.autocast(grad.device.type, enabled=False):
        previous = fresh * torch.cat([initial[None], states[:-1]])  # (T, R, width)
        # Every gate's gradient is the state's gradient times a factor of the saved forward
        # values, computed for all ticks at once: (T, R, 3, width) in the reset, update, new
        # order, for the input rows and for the hidden rows.
        new_factor = (1.0 - updates) * (1.0 - candidates * candidates)
        reset_factor = new_factor * hidden_news * resets * (1.0 - resets)
        update_factor = (previous - candidates) * updates * (1.0 - updates)
        input_factor = torch.stack([reset_factor, update_factor, new_factor], -2)
        hidden_factor = torch.stack([reset_factor, update_factor, new_factor * resets], -2)
        hidden_factor = hidden_factor.flatten(-2)  # (T, R, 3 width)
        carried = torch.zeros_like(initial)
        state_grads = []
        for tick in reversed(range(grad.shape[0])):
            state_grad = keep[tick] * (grad[tick] + carried)
            hidden_grad = state_grad.repeat(1, 3) * hidden_factor[tick]
            carried = fresh[tick] * torch.addmm(state_grad * updates[tick], hidden_grad, weight)
            state_grads.append(state_grad)
        state_grads = torch.stack(state_grads[::-1])[..., None, :]  # (T, R, 1, width)
        hidden_grads = (state_grads * hidden_factor.unflatten(-1, (3, -1))).flatten(-2)
        weight_grad = hidden_grads.flatten(0, 1).t() @ previous.flatten(0, 1)
        return (
            (state_grads * input_factor).flatten(-2),
            weight_grad,
            hidden_grads.sum((0, 1)),
            carried,
        )


@_sequence_backward.register_fake
def _(weight, initial, fresh, keep, states, resets, updates, candidates, hidden_news, grad):
    return (
        grad.new_empty(grad.shape[:-1] + (weight.shape[0],)),
        torch.empty_like(weight),
        weight.new_empty(weight.shape[:1]),
        torch.empty_like(initial),
    )


def _setup(ctx, inputs, output):
    _, weight, _, initial, fresh, keep = inputs
    ctx.save_for_backward(weight, initial, fresh, keep, *output)


def _backward(ctx, grad, *unused):
    weight, initial, fresh, keep, *saved = ctx.saved_tensors
    input_grad, weight_grad, bias_grad, initial_grad = _sequence_backward(
        weight, initial, fresh, keep, *saved, grad.contiguous()
    )
    return input_grad, weight_grad, bias_grad, initial_grad, None, None


_sequence.register_autograd(_backward, setup_context=_setup)


def gru(
    projection: Tensor, weight: Tensor, bias: Tensor, initial: Tensor, fresh: Tensor, keep: Tensor
) -> tuple[Tensor, Tensor]:
    """The GRU over the leading axis from h_(-1) = initial, float32. projection (T, ...,
    3 width): the input rows (reset, update, new); weight (3 width, width) and bias
    (3 width): the hidden projection; initial (..., width); fresh and keep (T, ...)
    broadcasting to (T, ..., 1). Returns every h (T, ..., width) and the last."""
    projection, initial = projection.float(), initial.float()
    weight, bias = weight.float(), bias.float()
    if projection.shape[0] == 1:
        with torch.autocast(projection.device.type, enabled=False):
            new = _tick(projection[0], fresh[0] * initial, weight, bias)[0]
        state = keep[0] * new
        return state[None], state
    ticks, shape = projection.shape[0], initial.shape
    width = shape[-1]
    rows = initial.numel() // width
    masks = [
        mask.float().expand(ticks, *shape[:-1], 1).reshape(ticks, rows, 1).contiguous()
        for mask in (fresh, keep)
    ]
    states = _sequence(
        projection.reshape(ticks, rows, 3 * width).contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        initial.reshape(rows, width).contiguous(),
        *masks,
    )[0]
    states = states.view(ticks, *shape)
    return states, states[-1]
