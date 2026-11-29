# Queue item 29: the training loop's hot path, profiled and cut

Branch `perf-29` (from core 35f0425f), laptop RTX 4070 (8 GB, 36 SMs, 32 MB L2), power profile
`performance` for every measurement, load average 1.0-1.9 (one disturbed update is marked),
nothing else running. Progress with clock times: `perf-29-progress.md`. Scripts in
`perf-29/`: `bench.py` (the real trainer's `run_stage` at LearnConfig's defaults, 2,048
environments x 1 segment x 512 ticks, micro-batch 2, diagnostics off, each part timed after a
synchronise; `--fill` puts the league at its cap: 12 snapshots, the EMA and the uniform
average, 16 of the 18 network slots running), `league_tick.py` (a collect tick's parts),
`scan_bench.py` / `scan_chunked.py`, `league_check.py`, `run.sh` (a systemd unit in bnb.slice
under the GPU lock, WANDB_MODE=disabled). Rows: `data/perf29/rows.jsonl` and
`league_tick.jsonl`. Numbers are steady updates (1 and 2 of 0-2; update 0 compiles), the
training's numbers unchanged throughout.

## Result

| | before (core 35f0425f) | after (perf-29) | |
|---|---|---|---|
| BC, steps/s | 8,948 | 9,528 | +6.5% |
| BC, seconds per update: collect / target pass / loss loop | 10.45 / 1.83 / 104.9 | 10.22 / 0.18 / 99.6 | 117.2 -> 110.0 s |
| RL, league at the cap, steps/s | 8,434 | 9,211 | +9.2% |
| RL at the cap, seconds: collect / target pass / loss loop | 18.1 / 1.65 / 104.6 | 14.05 / 0.19 / 99.6 | 124.3 -> 113.8 s |
| league tick at the cap (network moves) | 18.7 ms | 9.8 ms | |
| peak allocated, the run's (BC / RL at the cap) | 1.13 / 1.32 GiB | 1.16 / 1.42 GiB | the stacked slot weights and the batched call |
| cold compile (compile_check.py) | 149.9 s, 6 graphs | 150.9 s, 5 graphs | budget 175 s kept |

## Where an update's time goes (before)

BC, 117.2 s an update: the loss loop 104.9 s (90%), collect 10.45 s (9%), the target pass
1.83 s. An update is 3,072 views (2,048 environments plus the 1,024 self-play environments'
second seats), so 1,536 micro-batches of 2 views x 512 ticks an epoch and 6,144 an update.

- **Learning is GPU-bound.** torch.profiler over 40 micro-batches inside a real update: 16.97
  ms wall, 16.41 ms of kernels (97% busy), 778 kernels a micro-batch. Per micro-batch:
  matmuls 4.3 ms; the MLPs' fused gelu-backward kernels 1.2 ms (6 x 194 us, at the 4070's
  memory bandwidth for 9,216 tokens x 1,024 bf16 channels); memory-efficient attention
  backward 1.0 ms and forward 0.34 ms (9 queries x 19 keys padded into 64 x 64 tiles); RMSNorm
  backward ~0.9 ms; **the linear scan 0.67 ms** (backward 0.52 ms); 119 small adds 0.24 ms
  (97 of them backward's per-parameter gradient accumulation). The host is not the limit
  (the gaps are the 3% left).
- **Collect (BC) is GPU-bound too:** 19.9 ms of kernels a tick (512 ticks: 10.2 s). The
  largest single items: the live policy's matmuls 3.2 ms, the game's pair kernel 1.35 ms,
  attention 1.1 ms, and a 1.0 ms `cat` (the six seat chunks' carries joined, 113 MB a tick,
  rollout.py:731).
- **RL's collect at the cap is host-bound in the league.** A tick 38.6 ms: act 15.6, the
  scripted call 2.6, **the league's network moves 18.7**, advance 0.9, the store's write 0.6.
  network_actions alone: 17.2 ms, of which the host's enqueue alone took 16.6 ms: 16 slot
  calls of 1.04 ms host time each (Dynamo's guards and the call of a compiled graph with ~100
  weight inputs), against 9.4 ms of GPU work for all of them.
- **The target pass** (stored values): 1.7-1.9 s, host round trips of 1,536 two-view chunks.

## After

The same profile on 931df6e6 (01:05): a learn micro-batch 16.97 -> 16.29 ms wall, 16.41 ->
15.80 ms of kernels, 778 -> 662 kernels; a BC collect tick unchanged (19.9 ms of kernels).
RL at the cap: the league's moves 18.7 -> 9.8 ms a tick.

## Changes, each measured on its own

1. **The linear scan in tiles** (lean/model/scan.py:26-97, 8f3147c0). At 2 views x 512 ticks
   the scan has 2,304 channels: the old kernel ran 9 programs of 256 threads, each serial
   over 512 ticks. Now 32 channels per program (72 programs) and tiles of 32 ticks loaded at
   once and combined with `tl.associative_scan` (the ticks' affine maps compose
   associatively), the state carried between tiles; the backward is the same reversed.
   Forward 0.097 -> 0.034 ms, backward 0.188 -> 0.044 ms (scan_chunked.py; errors 1e-6).
   BC: loss loop 104.9 -> 100.4 s, **8,948 -> 9,325 steps/s (+4.2%)**. The GPU scan test
   runs T = 77 too (lean/model/tests/test_model.py:365).
2. **The league's network slots in one batched call** (lean/learn/rollout.py:447-543
   `league_networks`, lean/learn/pool.py:695 stacking in `prepare`; a929883e). All S = 18
   slots run in one compiled graph (torch.func.vmap over their weights, stacked once per
   segment; a free slot runs a filler no row reads; routing and merge in the same graph,
   replacing slot_actions and merge_league). Two fixes it needed: under vmap autocast does
   not cast the attention's inputs, so the attention ran in float32 (1.7 ms a call):
   `policy.autocast_inputs` (lean/model/policy.py:530) makes autocast's cast explicit
   (outside vmap the same values); and the nn.Linear weights are stacked in bf16 on a GPU
   under bf16 (`pool.linear_weights`, the values autocast casts them to at every call).
   League tick 18.7 -> 12.5 (vmap) -> 10.8 (cast) -> **9.8 ms**, host 16.6 -> 2.4 ms; the
   tick 38.6 -> 29.1 ms. Carries against each slot's own eager step (league_check.py, 167
   rows): within 0.035, where the bf16 reference itself is 0.033 from float32. RL at the cap
   (with change 1): collect 18.1 -> 14.0 s, **8,434 -> 9,008 steps/s (+6.8%)**.
3. **The stored target pass in chunks of 128 views** (lean/learn/training.py:84,
   `STORED_TARGET_VIEWS`; 83b1e609). It runs no network; GAE is per view. 1.74 -> **0.19 s**
   an update (BC 9,325 -> 9,427 steps/s). New test: chunks of 1, 5 and 64 give the same
   advantages, targets and tallies (test_learn.py).
4. **One multi-tensor add for a micro-batch's gradients** (training.py `accumulate`;
   931df6e6): torch.autograd.grad and one `_foreach_add_` per micro-batch in place of 97
   per-parameter accumulation kernels (the same additions in the same order), the measures'
   sums likewise. Loss loop 100.8 -> 99.6 s, **9,427 -> 9,528 steps/s (+1.1%)**; the losses
   equal the earlier runs' to the printed digits.

## The league stacking against the earlier attempts

The vmap form was tried on Nov 27 (4d206cc3, reverted 33e3769b: "no gain at fixed K and W")
and a per-table CUDA graph on Nov 23 (992bb7ef, reverted). Today's per-slot path is
host-bound (1.04 ms of host time a slot call, 16 calls at the cap); the batched call's own
GPU work equals the per-slot calls' (9.4 ms) once its attention runs in bf16; before the
cast fix it was 12.5 ms, which may be why the earlier vmap showed no gain. A CUDA graph over
the batched call would save little: it is GPU-bound now (host 2.4 of 9.8 ms).

## Tried, not kept

- Micro-batch views (BC, update 1): 4 -> loss loop 108.1 s, 1 -> 100.7 s, against 100.4 s at
  2 (after the scan change). 2 stays.
- Seat chunks of the live policy's step (LearnConfig.policy_step_chunks; league_tick.py, RL
  at the cap, act alone): 4 -> 17.2 ms, 6 -> 15.5 ms, 8 -> 15.7 ms, 12 -> 16.7 ms. 6 stays.
- Other attention forms (attention_bench.py, one call forward and backward at the
  micro-batch's 1,024 frames x 2 heads x 9 queries x 19 keys): memory-efficient SDPA 0.656 ms,
  FlexAttention with the frames packed along one sequence and a block-diagonal block mask
  0.606 ms, a compiled math form 0.616 ms. At most ~0.2 ms of a 15.8 ms micro-batch (1.3%):
  not worth a model change.

## Bugs found

- None in the training's numbers. In the new path: vmap skipping autocast's attention cast
  (fixed before it shipped, above); it would have run the league's attention in float32.
- Bench harness only: a compiled tick called outside `torch.no_grad` recompiles (grad mode
  guard); collect runs under no_grad, so the trainer is unaffected.

## Remaining opportunities, by expected gain against cost

1. **The learner is the update** (90% of BC, ~85% of RL at the cap) **and runs at the GPU's
   memory bandwidth**: the elementwise kernels of the MLPs, norms and gates move ~9,216
   tokens x 512-1,024 channels each. What would cut it is the model (mlp_ratio 4, width 128,
   2 x (1 + 2) sublayers) or fewer tokens per update: design decisions, not speed fixes.
2. **Attention for 9 queries x 19 keys** (1.3 ms of 15.8 ms a micro-batch): the
   memory-efficient kernel pads both to 64, but the packed FlexAttention and math forms gain
   only ~8% of it (above); a hand-written Triton kernel for tiny heads might do better.
   Expected gain 2-4%, a custom kernel's cost: not recommended now.
3. **The seat chunks' carry `cat` in act** (rollout.py:731, 1.0 ms a tick, ~0.5 s an update,
   0.4%): keeping the carry as per-chunk tensors would remove it, but the carry is read by
   the store, checkpoints and resets. Low gain, moderate cost.
4. **RL collect at the cap** is now 14.0 s: act 15.5 ms a tick (3,072 seats), the league
   9.8 ms, the scripted call 2.4 ms. The league's remaining cost is real GPU work on 1,296
   rows for ~1,024 league games (18 slots x 72 rows; the spares and 1.25 capacity factor),
   of which the scripted members' and free slots' rows are padding.
5. Optimiser and clipping: 128 steps an update, negligible.

## Compile check

Cold, own empty cache, on 931df6e6 (01:02): 5 graphs (6 before: league_networks replaces
slot_actions and merge_league), no graph break, no recompile, 11,397 traced operations (act
585, scripted_actions 5,249, advance 3,489, minibatch_loss 1,175, league_networks 899 against
720 + 27 in two graphs), cold 150.9 s (149.3 s in a first run at a929883e; core's check run
149.9 s) against the 175 s budget. The baseline is reset (8c17a32d): the old one named the
two removed functions and predated items 27-28.

## Tests

Quick tier (`-m "not slow"`) on the touched and related files, CPU (the scan's GPU test
included): test_learn, test_recipe, test_train (47 passed), test_gradients,
test_diagnostics, test_store, test_league, test_model (103 passed). Slow: test_compiled and test_league in full on the CPU (34 passed, 10 min: the batched league
call compiles fullgraph under dynamic shapes and stays static through loads, unloads,
duplicates and drains), and the GPU's pinned-store test (the target pass's new staging size). Ruff
clean.
