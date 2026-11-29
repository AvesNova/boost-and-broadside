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
- 23:51 baseline BC (3 updates, update 0 the compile): steady collect 10.45 s, target pass
  1.83 s, loss loop 104.9 s, 8,948 steps/s, peak 1.13 GiB (trainer's line). Power
  performance, load 1.0-1.2.
- 23:56 BC profile (torch.profiler): a learn micro-batch (2 views x 512 ticks) 16.97 ms wall,
  16.41 ms of kernels: the learner is GPU-bound (97% busy), 6,144 micro-batches an update
  (3,072 views: one segment). Biggest kernels: matmuls 4.3 ms, the MLPs' gelu backward 1.2 ms,
  memory-efficient attention backward 1.0 ms, the linear scan 0.67 ms (backward 0.52 ms: one
  thread per channel, 9 programs at 2,304 channels, 512 serial ticks). A collect tick: 19.9 ms
  of kernels (BC), GPU-bound too.
- 23:55 scan micro-bench: 512 x 2,304 forward 0.097 ms, backward 0.188 ms. Prototype
  (tiles of 32 ticks combined by tl.associative_scan, 32 channels per program): 0.034 /
  0.044 ms, errors 1e-6 (rounding).
- 23:58 league tick at cap (12 snapshots, 16 slot calls of W 72): tick 38.6 ms of which the
  league 18.7 ms; network_actions alone 17.2 ms, its host enqueue alone 16.6 ms: host-bound,
  1.04 ms of host time per slot call (the GPU work of a 72-row step is far less).
- 23:59 base RL bench at cap launched (base tree, 3 updates). Stacked league call written
  (rollout.league_networks: vmap over the S stacked slots, one graph; pool.prepare stacks the
  slot weights once per segment); CPU league tests pass (29).
- 00:05 base RL at cap (12 snapshots, 16 slot calls): steady collect 18.1 s (19.4 / 16.8),
  loss loop 104.6 s, 8,434 steps/s. Load 1.2-1.6.
- 00:06 stacked league call (vmap): league 18.7 -> 12.5 ms a tick, host enqueue 16.6 ->
  5.4 ms; now GPU-bound at 12.5 ms for 18 x 72 rows. Profile: the attention ran in float32
  (fmha f32: autocast does not cast the attention's inputs under vmap, contracts.md's known
  v2 note), 1.7 ms a call, plus casts.
- 00:12 scan change, BC: loss loop 104.9 -> 100.4 s, 8,948 -> 9,325 steps/s (+4.2%);
  committed 8f3147c0.
- 00:14 attention inputs cast explicitly under autocast (policy.autocast_inputs; outside vmap
  the values autocast passes); league tick re-measured.
- 00:16 bf16-stacked Linear weights: league 10.8 -> 9.8 ms (host 2.4 ms). 00:18 GPU check
  (league_check.py): carries against each slot's own eager step within 0.035, the bf16
  reference's own error from float32 0.033.
- 00:25 RL at cap, scan + batched league: collect 18.1 -> 14.0 s, loss loop 104.6 -> 100.6 s,
  8,434 -> 9,008 steps/s; committed a929883e.
- 00:29 cold compile check: 5 graphs (league_networks replaces slot_actions + merge_league),
  no break, no recompile, cold 149.3 s (budget 175); fails only on the new function's name
  (baseline to update at the end).
- 00:34 / 00:39 micro-batch 4 / 1 (BC, update 1): loss loop 108.1 / 100.7 s against 100.4 at
  2: 2 stays.
- 00:45 stored target pass in chunks of 128 views: 1.74 -> 0.19 s an update; committed.
  (Update 2 of that run was disturbed by a CPU test I ran alongside: load 6.6; update 1 used.)
- 00:46 gradients summed per micro-batch with one multi-tensor add (training.accumulate) in
  place of backward's per-parameter accumulation; measuring.
- 00:52 accumulate (BC): loss loop 100.8 -> 99.6 s, 9,427 -> 9,528 steps/s; losses equal to
  the printed digits; committed 931df6e6.
- 01:00 final RL at cap: collect 14.05 s, target pass 0.19 s, loss loop 99.6 s, 9,211
  steps/s (8,434 before, +9.2%); run peak 1.42 GiB (1.32 before).
- 01:02 cold compile check, baseline reset: 5 graphs, no break or recompile, cold 150.9 s
  (budget 175); 8c17a32d.
- 01:05 after-profile: a learn micro-batch 15.80 ms of kernels (16.41 before), 662 kernels
  (778). 01:06 attention forms: SDPA 0.656 ms, packed FlexAttention 0.606, compiled math
  0.616 a call: not worth a change.
- 01:08 GPU pinned-store test (the target pass's new staging size) passes; slow CPU tests of
  test_compiled and test_league running.
- 01:17 slow tests: test_compiled + test_league in full on the CPU, 34 passed (10 min).
- 01:20 seat chunks (RL at cap, act): 4 17.2 ms, 6 15.5, 8 15.7, 12 16.7: 6 stays. Done;
  write-up in perf-29.md.
