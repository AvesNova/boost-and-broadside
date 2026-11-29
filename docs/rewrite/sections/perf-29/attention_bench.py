"""Queue item 29: the trunk's attention at the micro-batch's shapes (1,024 frames x 2 heads, 9
queries, 19 keys, head width 64, bf16, an additive key mask per frame), forward and backward:
memory-efficient SDPA (the model's) against FlexAttention with the frames packed along one
sequence (a static block-diagonal block mask, the key mask in score_mod) and a compiled math
form. CUDA events, median of 30.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/attention_bench.py
"""

import json
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

FRAMES, HEADS, QUERIES, KEYS, WIDTH = 1024, 2, 9, 19, 64


def time_it(function, repeats: int = 30) -> float:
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
    torch.manual_seed(0)
    query = torch.randn(FRAMES, HEADS, QUERIES, WIDTH, device=device, dtype=torch.bfloat16)
    key = torch.randn(FRAMES, HEADS, KEYS, WIDTH, device=device, dtype=torch.bfloat16)
    value = torch.randn(FRAMES, HEADS, KEYS, WIDTH, device=device, dtype=torch.bfloat16)
    valid = torch.rand(FRAMES, KEYS, device=device) < 0.8
    valid[:, 0] = True
    additive = torch.zeros(FRAMES, 1, 1, KEYS, device=device).masked_fill(
        ~valid[:, None, None], -float("inf")
    )
    grad = torch.randn(FRAMES, HEADS, QUERIES, WIDTH, device=device, dtype=torch.bfloat16)
    tensors = [t.clone().requires_grad_() for t in (query, key, value)]

    def sdpa():
        q, k, v = tensors
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive.to(torch.bfloat16))
        out.backward(grad)
        return out

    reference = sdpa().detach().float()
    for tensor in tensors:
        tensor.grad = None

    flat_valid = valid.flatten()

    def frame_mask(b, h, q_index, k_index):
        return (q_index // QUERIES) == (k_index // KEYS)

    def key_score(score, b, h, q_index, k_index):
        return torch.where(flat_valid[k_index], score, -float("inf"))

    block = create_block_mask(frame_mask, 1, 1, FRAMES * QUERIES, FRAMES * KEYS, device=device)
    flex = torch.compile(flex_attention, dynamic=False)

    def packed():
        q, k, v = tensors
        out = flex(
            q.permute(1, 0, 2, 3).reshape(1, HEADS, FRAMES * QUERIES, WIDTH),
            k.permute(1, 0, 2, 3).reshape(1, HEADS, FRAMES * KEYS, WIDTH),
            v.permute(1, 0, 2, 3).reshape(1, HEADS, FRAMES * KEYS, WIDTH),
            score_mod=key_score,
            block_mask=block,
        )
        out = out.reshape(HEADS, FRAMES, QUERIES, WIDTH).permute(1, 0, 2, 3)
        out.backward(grad)
        return out

    @torch.compile(dynamic=False)
    def math_form(q, k, v, mask):
        scores = (q.float() @ k.float().transpose(-1, -2)) * WIDTH**-0.5 + mask
        return (scores.softmax(-1).to(q.dtype)) @ v

    def math():
        q, k, v = tensors
        out = math_form(q, k, v, additive)
        out.backward(grad)
        return out

    results = {}
    for name, function in (("sdpa", sdpa), ("flex_packed", packed), ("math_compiled", math)):
        try:
            out = function().detach().float()
            error = (out - reference).abs().max().item()
            results[name] = {"ms": round(time_it(function), 4), "max_error": error}
        except Exception as exception:  # a variant that does not run is reported, not fatal
            results[name] = {"error": repr(exception)[:300]}
        for tensor in tensors:
            tensor.grad = None
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
