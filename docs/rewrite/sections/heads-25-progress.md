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
- 14:10 the damage collection done (6.17M ship steps, 46,039 hit steps): none / bullet /
  collision 99.254 / 0.703 / 0.043%; damage median 7.1, 99.9th 51. Damage support 0-60,
  knee 8, 31 bins. priors.json written (make_priors.py).
- 14:12 tried: the bf16 test failed (value logits 0.082 > 0.08). Measured 8 seeds: 0.074-0.090
  with the priors, 0.047-0.085 without (the priors' size, rounded by bf16). Tolerance 0.12.
- 14:14 the quick tier on the touched files: 136 passed, 2 failed (test_wandb_views' offline
  build: `wandb_workspaces` missing from the v2-run22b venv; passes with v2-logging22's).
  The panel check needed every possible split name (a smoke run has no near pairs or hits):
  `diagnostics.head_error_names`. Committed and pushed (06624a7c, 3e28bcc3).
- 14:16 found: masked pair rows' NaN targets would reach the diagnostics' sums (0 x NaN);
  fixed (rows without weight zeroed in split_errors), committed 80208447.
- 14:17 compile check (CPU, counting backend): minibatch_loss 1,779 -> 1,656, advance 3,360
  -> 3,357, the rest unchanged; one graph each, no break.
- 14:20 flag found: the outcome prior decodes +0.97 (survivorship in the living rows), not 0.
  Built as decided; written up in heads-25.md section 4.
- 14:35 test_compiled.py (slow, CPU): 5 passed (17 min). Docs, NOTES done. Next (the
  coordinator, GPU): cold compile against 175 s, steps/s and peak memory against core.
