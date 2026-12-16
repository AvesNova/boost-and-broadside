# FFN baseline progress

Milestone notes for the feed-forward baselines (FFN 2x256, SimBa), 2026-12-16.

## 1. Model (2026-12-16)

- Tried: `ModelConfig.kind` ("attention" default, "ffn", "simba") with `slot_enemies` 8,
  `slot_friends` 7, `slot_fields` 4; `lean/model/feedforward.py` builds each ship row's
  ego-centric input (838 wide at the defaults) from the same Obs and runs one MLP per ship.
  The attention trunk moved into `Policy._attention_trunk` unchanged; the heads are shared.
- Worked: default model still 2,216,585 parameters; FFN 2x256 893,257; SimBa width 286 x 2
  blocks 2,219,707 (+0.14%; 384 x 2 would be 3,529,673). No carry blocks (as temporal False).
  CPU tests: shapes at 1v1 to 20v20 and with no fields, step = sequence, slot order and
  masks, rotation/translation invariance on a real fogged view, no flow from a ship outside
  the slots, packed games, the league's vmap call, a training step.
- Didn't: no running observation normalisation for SimBa (inputs are fixed-scaled; a
  running-statistics buffer would be mutable state in static compiled graphs and in league
  weights).
- Next: CPU BC+RL smoke per kind, eval loading, settings map, run codes, queue.

## 2. Slots 4 / 3 / 5, smoke runs, registration (2026-12-16)

- Tried: the author's slot counts (4 enemies, 3 friends, 5 fields; input 445); SimBa
  re-matched (296 x 2: 2,222,969, +0.29%; 384 x 2 would be 3,378,761). FFN 2x256 792,649.
- Worked: CPU BC+RL smoke per kind (lean.train --smoke), the evaluator's mixed-architecture
  call, the compiled collect/update and the fullgraph league tick (CPU, slow tier); BC with the
  scripted teacher at 1, 2, 8, 16, 32, 64 per team (one smoke BC update each).
- Didn't: 64v64 at 2,048 environments: the store needs ~33 GiB host memory (22 KB per
  view-tick; 4v4 1.5 KB). 32v32 and 64v64 run at 1,024 and 512 environments instead.
- Memory (CPU float32 eager, one micro-batch forward + backward of 2 views x 512 ticks,
  over the model): 4v4 attention 1.57 GiB (its GPU run peaks at 2.11 GiB), FFN 0.40, SimBa
  0.50; 64v64 FFN ~6.4, SimBa ~7.8 (scaled from 64 ticks), so micro_batch_views 1 there
  (~3.2 GiB). Store: 4v4 FFN 2.1 GiB host; 64v64 at 512 environments ~8.2 GiB host.
- Next: the real runs are the test (jobs 104-117).
