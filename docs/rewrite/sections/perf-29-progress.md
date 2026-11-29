# Queue item 29: hot-path performance review, progress

Worktree v2-perf29, branch perf-29 (from core 35f0425f). Laptop 4070, machine to myself
23:45-02:45 2026-11-29/30. Bench: docs/rewrite/sections/perf-29/bench.py (the real trainer's
run_stage at LearnConfig defaults, 2,048 x 1 x 512, micro-batch 2, diagnostics off;
`--fill` the league at its cap), run.sh (systemd unit in bnb.slice under the GPU lock).
Rows in data/perf29/rows.jsonl.

- 23:42 start; power `performance`, load 0.55. Read the prior work: the vmap league call
  (reverted 33e3769b, no gain at fixed K and W, Nov 27) and the per-table CUDA graph
  (reverted 7b9d9e7a, no gain at parity, Nov 23) were both measured before; re-measured here
  at today's shapes.
- 23:45 baseline BC bench launched (3 updates).
