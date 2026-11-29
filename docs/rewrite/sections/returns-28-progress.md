# Item 28 progress (one discount and one lambda for every level)

Branch returns-28 (worktree v2-returns28), CPU only.

- 21:15 started, phase 1 (measurement and design; lean/ untouched until item 27 merges).
- 21:19 collect.py written (per-tick learner rewards of ScriptedConfig() mirrors, training
  game). CPU speed: 4v4 256 envs 0.27 s/tick (8 threads). Timing 1v1 / 16v16 / 4v4 512.
- 21:25 timings (8 threads, CPU shared with item 27's tests): 1v1 1,024 envs 0.29 s/tick,
  16v16 64 envs 0.32, 4v4 512 envs 0.82 (contended). analyse.py written and smoke-tested on
  a 1v1 32 x 1,500 collection (14 episodes): the old discounts with V = 0 give shares
  0.015 / 0.11 / 0.87, close to arm 3's logged 0.01 / 0.13 / 0.86.
- 21:26 collections started (collect.sh): 4v4 256 x 7,000, then 1v1 512 x 6,000, then 16v16
  48 x 6,000; log data/returns-28/collect.log. ETA 22:40 (worst 23:10).
