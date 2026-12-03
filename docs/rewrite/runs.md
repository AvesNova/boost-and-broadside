# Run manifest

One row per run, between the markers below. The Name and Full words columns are written
from the code and the state registry (`python -m lean.runcodes render`); never edit them by
hand. How the codes work and how to add a run: [run-codes.md](run-codes.md). Directories are
relative to `~/avesnova/boost-and-broadside`; a full run (BC then RL in one directory) has a BC
row and an RL row that share the directory and the resolved config. Elo columns are
1v1/4v4/16v16/64v64 on the rung set of the named rating output (different outputs are different
scales).

<!-- runs:begin -->
| Code | Name | Full words | Directory | Branch @ commit | Resolved config | BC source | Updates | Start | End | Rating output | Verdict | Status | State |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1A | bc:ns002+bc_updates=48-s0 | Next state 002, bc updates 48, seed 0 | data/runs/arm7-newgame-2026-11-30 | core@a36138c9 | docs/rewrite/run-configs/B1A.json |  | BC 5 of 48 | 2026-11-30 22:16 | 2026-11-30 22:28 |  | stopped at BC update 5 for the new defaults; superseded by arm7b | aborted | unverified: no checkpoint; W&B config lacks count_encoding, next_state_horizon_coefficient and the loss graphs setting (the tree at a36138c9 predates them: counts were logs, bc_updates 48), so the missing settings are not the defaults of the state |
| B2A | bc:ns002-s0 | Next state 002, seed 0 | data/runs/arm7b-newgame-2026-11-30 | core@09721705 | docs/rewrite/run-configs/B2AR2A.json |  | BC 96, RL 96 rated (planned 1000, stopped at 98) | 2026-11-30 22:58 | 2026-12-01 05:13 |  | rated as B2AR2A | done | verified |
| B2AR2A | ns002 · bc s0 → rl s0 | Next state 002, seed 0 | data/runs/arm7b-newgame-2026-11-30 | core@09721705 | docs/rewrite/run-configs/B2AR2A.json | same run | BC 96, RL 96 rated (planned 1000, stopped at 98) | 2026-11-30 22:58 | 2026-12-01 05:13 | data/runs/bc01-rl002-2026-12-01/ladder; data/ladder-runs61-64 | ladder 12-01: 1620/1813/2045/1460 (1v1/4v4/16v16/64v64); its checkpoints are the rungs of data/ratings/rate.sh | done | verified |
| B3A | bc:ns000-s0 | Next state 000, seed 0 | data/remote/server4/runs61/ns000-s0 | core@09721705 (queue log) | docs/rewrite/run-configs/B3AR3A.json |  | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:51 |  | rated as B3AR3A | done | verified |
| B3AR3A | ns000 · bc s0 → rl s0 | Next state 000, seed 0 | data/remote/server4/runs61/ns000-s0 | core@09721705 (queue log) | docs/rewrite/run-configs/B3AR3A.json | same run | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:51 | data/runs/bc01-rl002-2026-12-01/ladder; data/ladder-runs61-64 | ladder 12-01: 1594/1784/2000/1290 (1v1/4v4/16v16/64v64); 64v64 100M ladder 1271 | done | verified |
| B2B | bc:ns002-s1 | Next state 002, seed 1 | data/remote/server4/runs61/ns002-s1 | core@09721705 (queue log) | docs/rewrite/run-configs/B2BR2B.json |  | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:52 |  | rated as B2BR2B | done | verified |
| B2BR2B | ns002 · bc s1 → rl s1 | Next state 002, seed 1 | data/remote/server4/runs61/ns002-s1 | core@09721705 (queue log) | docs/rewrite/run-configs/B2BR2B.json | same run | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:52 | data/ladder-runs61-64 | 100M ladder: 1v1 1615, 64v64 1557 | done | verified |
| B4A | bc:ns010-s0 | Next state 010, seed 0 | data/remote/server4/runs61/ns010-s0 | core@09721705 (queue log) | docs/rewrite/run-configs/B4AR4A.json |  | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:53 |  | rated as B4AR4A | done | verified |
| B4AR4A | ns010 · bc s0 → rl s0 | Next state 010, seed 0 | data/remote/server4/runs61/ns010-s0 | core@09721705 (queue log) | docs/rewrite/run-configs/B4AR4A.json | same run | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:53 | data/runs/bc01-rl002-2026-12-01/ladder; data/ratings/out-oppcritic | ladder 12-01: 1621/1835/2178/2062; out-oppcritic: 1728/1926/2195/2205 (different rungs) | done | verified |
| B4B | bc:ns010-s1 | Next state 010, seed 1 | data/remote/server4/runs61/ns010-s1 | core@09721705 (queue log) | docs/rewrite/run-configs/B4BR4B.json |  | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:53 |  | rated as B4BR4B | done | verified |
| B4BR4B | ns010 · bc s1 → rl s1 | Next state 010, seed 1 | data/remote/server4/runs61/ns010-s1 | core@09721705 (queue log) | docs/rewrite/run-configs/B4BR4B.json | same run | BC 96, RL 96 rated (planned 1000, stopped at 116) | 2026-11-30 ~23:10 (queue log) | 2026-12-01 03:53 | data/ladder-runs61-64 | 100M ladder: 1v1 1651, 64v64 2177 (best of the five) | done | verified |
| B4AR5A | bc:ns010-s0 → rl:ns010+e4m8-s0 | BC: Next state 010, seed 0 · RL: 4 epochs, 8 minibatches, seed 0 | data/runs/epochs-ns010-2026-12-01/e4m8 | core@35024567 | docs/rewrite/run-configs/B4AR5A.json | B4A data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 | 2026-12-01 13:43 | 2026-12-01 16:56 | data/runs/bc01-rl002-2026-12-01/ladder | ladder 12-01: 1566/1799/2169/2076 (1v1/4v4/16v16/64v64); author dropped e4m8 | done | verified |
| B4AR2A | bc:ns010-s0 → rl:ns002-s0 | BC: Next state 010, seed 0 · RL: Next state 002, seed 0 | data/runs/bc01-rl002-2026-12-01/rl | core@0ee12150 | docs/rewrite/run-configs/B4AR2A.json | B4A data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 | 2026-12-01 16:56 | 2026-12-01 20:04 | data/runs/bc01-rl002-2026-12-01/ladder | ladder 12-01: 1620/1816/2078/1705; RL 0.02 from the 0.1 BC is below the 0.1 recipe at 16v16 and 64v64 | done | verified |
| B4AR6A | bc:ns010-s0 → rl:ns010+opp-s0 | BC: Next state 010, seed 0 · RL: win-rate critic, seed 0 | data/runs/oppcritic-s0-2026-12-02 | core@be1afc78 | docs/rewrite/run-configs/B4AR6A.json | B4A data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 | 2026-12-02 13:45 | 2026-12-02 16:55 | data/ratings/out-oppcritic | out-oppcritic: 1712/1916/2201/2287 vs ns010-s0 1728/1926/2195/2205: within error to 16v16, +82 at 64v64 (single seed) | done | verified |
| B7A | bc:ns030-s0 | Next state 030, seed 0 | data/runs/ns030-s0-2026-12-02 | core@cedb877a | docs/rewrite/run-configs/B7AR7A.json |  | BC 96, RL 96 | 2026-12-01 23:36 | 2026-12-02 05:47 |  | rated as B7AR7A | done | verified |
| B7AR7A | ns030 · bc s0 → rl s0 | Next state 030, seed 0 | data/runs/ns030-s0-2026-12-02 | core@cedb877a | docs/rewrite/run-configs/B7AR7A.json | same run | BC 96, RL 96 | 2026-12-01 23:36 | 2026-12-02 05:47 | data/ratings/out-ns030 | out-ns030: 1616/1732/1934/1820 (1v1/4v4/16v16/64v64): worse than 0.1 and 0.02 from 4v4 up; next-state peaks near 0.1 | done | verified |
| B8A | bc:ns010+v16+environments=512-s0 | Next state 010, 16v16 specialist, environments 512, seed 0 | data/runs/spec16-s0-2026-12-02 | core@e807b6d9 | docs/rewrite/run-configs/B8AR8A.json |  | BC 96, RL 96 (512 envs) | 2026-12-02 07:47 | 2026-12-02 13:44 |  | rated as B8AR8A | done | verified |
| B8AR8A | ns010+v16+environments=512 · bc s0 → rl s0 | Next state 010, 16v16 specialist, environments 512, seed 0 | data/runs/spec16-s0-2026-12-02 | core@e807b6d9 | docs/rewrite/run-configs/B8AR8A.json | same run | BC 96, RL 96 (512 envs) | 2026-12-02 07:47 | 2026-12-02 13:44 | data/ratings/out-oppcritic | out-oppcritic: 1366/1734/2138/2853: 16v16 specialist, far ahead at 64v64, weak at 1v1 | done | verified |
| B4C | bc:ns010-s2 | Next state 010, seed 2 | data/runs/ns010-s2-2026-12-02 | core@c170eea4 | docs/rewrite/run-configs/B4CR4C.json |  | BC 96, RL 96 | 2026-12-02 19:14 |  |  | rated as B4CR4C | running (RL started 22:18; ETA 01:34, worst 02:00) | verified |
| B4CR4C | ns010 · bc s2 → rl s2 | Next state 010, seed 2 | data/runs/ns010-s2-2026-12-02 | core@c170eea4 | docs/rewrite/run-configs/B4CR4C.json | same run | BC 96, RL 96 | 2026-12-02 19:14 |  | data/ratings/out-ns010s2 (queued, bnb-rate-ns010s2) |  | running (RL started 22:18; ETA 01:34, worst 02:00) | verified |
| B9A | bc:ns010+ego-s0 | Next state 010, state critic, seed 0 | data/runs/sc-full-s0-2026-12-02 | state-critic@fd414a2d (pulled at launch) | docs/rewrite/run-configs/B9AR9A.json |  | BC 96, RL 96 |  |  |  | rated as B9AR9A | queued (bnb-scfull, after ns010-s2 and its rating) | unverified: not started; state from settings-input.json over the state-critic branch defaults (fd414a2d), re-check with verify after the run writes its W&B config |
| B9AR9A | ns010+ego · bc s0 → rl s0 | Next state 010, state critic, seed 0 | data/runs/sc-full-s0-2026-12-02 | state-critic@fd414a2d (pulled at launch) | docs/rewrite/run-configs/B9AR9A.json | same run | BC 96, RL 96 |  |  |  |  | queued (bnb-scfull, after ns010-s2 and its rating) | unverified: not started; state from settings-input.json over the state-critic branch defaults (fd414a2d), re-check with verify after the run writes its W&B config |
| B4AR6C | bc:ns010-s0 → rl:ns010+opp-s2 | BC: Next state 010, seed 0 · RL: win-rate critic, seed 2 | data/runs/oppcritic-s2-2026-12-02 | core (at launch) | docs/rewrite/run-configs/B4AR6C.json | B4A data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 |  |  |  |  | queued (bnb-oppcritic2, after bnb-scfull) | unverified: not started; state from settings-input.json over the core defaults at 5db1b249, re-check with verify after the run writes its W&B config |
| B4AR4A.2 | ns010 · bc s0 → rl s0 (repeat 2) | Next state 010, seed 0, repeat 2 | data/runs/epochs-ns010-2026-12-01/e4m32 | core@d291e458 | docs/rewrite/run-configs/B4AR4A.2.json | B4A data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 | 2026-12-01 10:35 | 2026-12-01 13:43 | data/runs/bc01-rl002-2026-12-01/ladder; data/ratings/out-oppcritic | repeat of B4AR4A (same BC, state, seed); ladder 12-01: 1625/1863/2182/1934; out-oppcritic: 1758/1957/2129/2085 (vs ns010-s0 1621/1835/2178/2062 and 1728/1926/2195/2205) | done | verified |
| B4AR4C | ns010 · bc s0 → rl s2 | Next state 010, BC seed 0, RL seed 2 | data/runs/B4AR4C_ns010 |  | docs/rewrite/run-configs/B4AR4C.json | B4A /home/vizia/avesnova/boost-and-broadside/data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 |  |  |  |  | queued (bnb-B4AR4C, after bnb-oppcritic2) | verified |
| B4AR6B | bc:ns010-s0 → rl:ns010+opp-s1 | BC: Next state 010, seed 0 · RL: win-rate critic, seed 1 | data/runs/B4AR6B_ns010-opp |  | docs/rewrite/run-configs/B4AR6B.json | B4A /home/vizia/avesnova/boost-and-broadside/data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 |  |  |  |  | queued (bnb-B4AR6B) | verified |
| B4AR4B | ns010 · bc s0 → rl s1 | Next state 010, BC seed 0, RL seed 1 | data/runs/B4AR4B_ns010 |  | docs/rewrite/run-configs/B4AR4B.json | B4A /home/vizia/avesnova/boost-and-broadside/data/remote/server4/runs61/ns010-s0/bc.pt | RL 96 |  |  |  |  | queued (bnb-B4AR4B) | verified |
| B4D | bc:ns010-s3 | Next state 010, seed 3 | data/runs/B4D_ns010 |  | docs/rewrite/run-configs/B4DR10D.json |  | BC 96 |  |  |  |  | queued (bnb-B4DR10D) | verified |
| B4DR10D | bc:ns010-s3 → rl:ns010+rl_updates=382-s3 | BC: Next state 010, seed 3 · RL: rl updates 382, seed 3 | data/runs/B4DR10D_ns010-u382 |  | docs/rewrite/run-configs/B4DR10D.json | same run | BC 96 + RL 382 |  |  |  |  | queued (bnb-B4DR10D) | verified |
<!-- runs:end -->

## Checks (no code)

`data/runs/next-2026-12-02`: oppcheck-on/off, sccheck, ns100 and chain files are 3 to 6 update
GPU checks and settings files, not runs to rate.

## Legacy (pre-bump, not comparable)

Before the game and observation version bump (core bb46d18f, 2026-11-30 22:00); no codes.
Names are the directories under `data/runs`.

| Name | What it was | Result |
|---|---|---|
| `dry-2026-11-28` (bc, rl) | BC and RL dry runs of the lean core | RL win rate vs the scripted teacher 0.89-0.90 at update 75 |
| `arm1-tol10-2026-11-29` (bc, rl) | BC with the tolerance-10 teacher; RL is arm 1b | arm 1b ~1,560 Elo on the new teacher's scale |
| `arm2-wide-2026-11-29` (rl) | arm 2 RL (worktree v2-run22 at a5355b37) | see queue.md 2026-11-29 |
| `arm3-2026-11-29` (bc, rl) | one 512-tick segment instead of 4 x 128 | see queue.md 2026-11-29 |
| `arm4-2026-11-30` (bc, rl) | new teacher, BC and RL | ~1,650 Elo, the best pre-bump arm |
| `arm5-nextstate-2026-11-30` (rl) | RL from arm 4's BC, next-state 0.1 -> 0.02 | level with arm 4 against scripted; 0.572 vs arm 4 at 4v4 |
| `arm6-entropy-2026-11-30` (rl) | RL from arm 4's BC, entropy 0.01, league spare slots 8, capacity factor 2.0 | 4v4 0.963 (EMA) vs the yardstick |
| `check-44e15837` (bc, rl) | check run named for core 44e15837 | not rated |
