# League 32 progress

- 09:49 started; worktree league-32 made
- 09:52 arm 4 is envs 2048 (L 1024, C 72), 512-tick segments, ~300 games dealt an update; W&B history parsed (league-32/history.py): dealt flips 0 <-> large on the top members update to update; suspect slot close/reopen every segment + rows-vs-games (game length per opponent)
- 09:54 checkpoints.py: per 10-update window TV 0.23-0.45 over ~3,000 games (systematic, not noise). EMA/snap1/snap9 at capacity (rows = capacity), games against them long (EMA 3,124 ticks vs 1,745 mean); floor members dealt 4-6x target. Now: item 29's routing in rollout.py
- 09:56 no routing/dealing change in item 29 (pool diff c265458e..HEAD: stacking only). league-32/simulate.py replays arm 4's logged targets at arm 4's shape: equal lengths 0.23 (10-update windows), opponent-coupled lengths 0.38 (arm 4 0.45). Running the options grid (spares, capacity factor, length-aware rule)
- 10:02 grid done (48 runs); trying a hysteresis variant
- 10:04 hysteresis variant: at most -0.03, not a lever. Findings written (league-32.md). Verdict: design (slot granularity + concentrated PFSP + long games vs hard members), no bug; best simulated 8 spares + cf 2.0 (0.08 windows). Done.
