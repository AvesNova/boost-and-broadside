# Queue item 25 (heads) progress

Branch heads-25 (from core e71df993), worktree v2-heads25. CPU only (the GPU holds
bnb-22-rl-resume until ~15:00).

- 13:43 started: read geometry.py, policy.py, value.py, learn/geometry.py, training.py,
  diagnostics.py, calibrate-15. Plan: the damage collection (CPU, background) first, then the
  bin review, then the heads.
- 13:45 /tmp (tmpfs, user quota) is full: 15 GB inductor cache + 2 GB pytest + 2 GB of
  session files, none mine. Not deleted (the running unit may use the cache). Worked
  around: TMPDIR and outputs in ~/avesnova/boost-and-broadside/data/heads-25/. Tell the
  coordinator.
- 13:47 core's traced-operation counts (CPU miniature, counting backend, a `git archive` of
  e71df993 in data/heads-25/core-tree, run in the background): minibatch_loss 1,779, advance
  3,360, act 577, scripted_actions 7,036, slot_actions 720, merge_league 27 (cold 332 s CPU).
- 13:50 the bin review (review.py over item 15's subsamples): widths at typical values and
  occupancy at 15 / 31 / 63 / 127. Rule chosen: about 4 bins across the finest game scale
  (the HL-Gauss target is about 3 bins wide). Pairs 127 (gun error), field and map edge 63,
  value and next-state 63. Worked.
- 13:52 the author's update (gates off by default; RMSNorm only after the product) folded in.
- 13:55-14:05 built: stacked SupportTable targets (linear, symlog and circular in one pass),
  the fused pair Linear, product combine, priors.py + priors.json, the incoming-hit and
  damage heads off the next-state record (no new rollout record), diagnostics with RATIO
  measures, wandb panels, tests updated. Waiting on the damage collection (CPU, 256 x 4,000
  ticks 4v4, ETA 14:13) for the class shares and the damage support.
