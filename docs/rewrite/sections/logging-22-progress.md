# Item 22 progress (logging review), branch `logging-22`

Started 2026-11-29 10:23. CPU only (an RL run holds the GPU). Expected end ~13:30 (worst 14:50).

- 10:23 read lean's logging (train.py, wandb_log.py, learn/training.py, rollout.py, pool.py,
  gradients.py) and the dry-run write-up; v2's logging inventoried (metrics.py, dashboards.py,
  sinks.py, gradients.py, ppo.py, diagnostics docs).
- Phase 1 (docs/rewrite/sections/logging-22.md): ETA 11:05 (worst 11:25).
- Phase 2 (build, tests, W&B views script): ETA 13:30 (worst 14:50).
- 10:31 phase 1 committed (logging-22.md). Tried: an independent list, then v2's inventory
  (a read-only agent). Worked: most of v2's useful series map to free or small reductions in
  lean. Next: build.
- 10:45 phase 2 built: lean/learn/diagnostics.py (new), minibatch_loss / target_pass /
  update, rollout.advance (game sums), League.metrics, lean/train.py (detail line, perf,
  nvidia-smi, EV warning, --diagnostics-every), lean/wandb_views.py; tests
  test_diagnostics.py (12) and test_wandb_views.py (4) pass on the CPU. Running:
  test_compiled.py on the CPU (static compile, fullgraph, loss equal to eager), then a CPU
  count of traced operations against core, then the quick tier. ETA 12:00 (worst 13:00).
