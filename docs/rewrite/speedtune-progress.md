# Speed sweep (speedtune) progress

## 2026-12-17

- Tried: an automatic sweep of the speed-only settings (micro_batch_views, policy_step_chunks,
  stream_rollout) per GPU model and run shape: `python -m lean.tool.speedtune` runs short BC
  trials of the real trainer, writes a profile; lean.train applies it on any start
  (lean.learn.speed_profile; lean/tool/NOTES.md "Speed sweep for a GPU").
- Worked (CPU only): candidate generation and validity, the staged search, the choice (margin,
  ties), the output parse, a whole sweep with fake trials, the shape key, profile precedence
  and the machine.json record; the trainer's existing tests at smoke size.
- Didn't / not yet: no GPU run. Unverified: the real trial timings and peaks on a GPU, the
  out-of-memory detection on a real OOM, the 20-40 min cost, and that the BC trial's best
  carries over to RL.
- Next: run it on the next rented box before the arms; check the chosen profile against the
  run's first RL updates (the `speed:` line and perf/update_seconds).
