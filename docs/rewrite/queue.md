# Work queue (from 2026-11-27 evening)

Work the author wants done that needs no input from them, run by the coordinator one item after
another (author 2026-11-27 ~21:45: "it'll be done when it's done", within reason). The author
reviews what happened afterwards. Each item has a budget; an agent that goes past it, or into
a rabbit hole (days of searching, a 2% gain for a large change, thousands of lines of new
kernel code), is pulled back and the item is reported as it stands.

Rules: timing, profiling and speed work run one at a time on a quiet machine (the GPU lock
alone is not enough; CPU load moves timings). Read-only work (reviews, docs) and game
statistics (rates, Elo) may run alongside one non-timing job. Every item ends with its results
on its branch, a progress note, tests once at the end, and a line in the Log below. Merges into
core when sensible (author 2026-11-27).

## Running

- 16 BC dry run (`bnb-16-bc`, run worktree v2-run16 pinned at core).

## Done

R1 persona round 2, R2 two-level league, R3 persona round 3, 8a correctness fixes, 8b scripted delay, 8c heads, items 4 (second training review), 5 (speed wins), 6 (teacher), 9 (eval counters), 10 (morning fixes), 11 (gradient tools), 12 (game rules), 13 (zone), 15 (calibration), 1 (merge + compile baselines), 2 (hit-range
port), 3 (docs cleanup), 7 (correctness review): see the Log.

## Queue (in order)

8a. Correctness fixes (from item 7; fix and report; all on one branch, tests once at the end):
   - Dead ships (author 2026-11-28 ~04:00, option C): after a ship dies, its value for the
     return is the mean value of its living team-mates (it has no observation of its own;
     a perfect critic on every team-mate predicts the same match outcome), so the outcome
     reaches its earlier ticks at gamma, not (gamma lambda)^k; the death penalty stays. When
     the whole team is dead the game has ended and the outcome arrives directly. Test with a
     perfect critic (the review's check: dying 30 / 100 / 300 ticks before the end).
   - The hit-class prior from today's measured rates (enemy 0.0070, team-mate 0.0015 per
     bullet), and the stale "four hits of about 21" comment; check value_knee's effect
     (review: negligible).
   - Team-shared payments split over living ships only (not dead ones).
   - Separate seeds for the explicit generator and torch's default generators.
   - Not a fix (author ~04:00): EMA / uniform slots taking new weights mid-game is fine (the
     live policy changes mid-game too, and the averages move more slowly).
8b. After R3: the scripted agent's one-tick action delay (its trigger and candidate paths act
   as if the action applied now; 22% of fire decisions move more than the target's half
   width before the shot leaves). Then a quick re-check of the persona centre (Elo of the
   fixed agent vs the unfixed one at 1v1 / 4v4 / 16v16, loose).
8c. Heads (author 2026-11-28 ~04:05), one branch:
   - next-state and hit losses on all visible ships (own and visible enemies); hidden masked.
   - A pairwise relative-geometry head (representation shaping, current state, exact targets
     from what the team sees). Per-ship projections (a shared ship-side projection, a
     type-specific other-side projection: ships, fields, zones later), pairs combined after
     the projections (u_i + v_j or u_i x v_j, GELU, linear per target); gating only in the
     per-ship stage. Targets (categorical bins, nats; 32 bins, 16 where coarse enough):
     ship-ship range, range rate, line-of-sight rate, energy difference (symmetric /
     antisymmetric: upper triangle only, antisymmetric negated), antenna train angle and gun
     solution error (both orders; aspect angle and heading crossing angle follow from ATA in
     both orders, so not predicted). Angles on a circle of bins (HL-Gauss smoothing wraps; no
     seam); gun error with bins concentrated near zero. Ship-field: signed distance to each
     field's edge (negative inside), symlog bins. Map edge: signed distance per ship on the
     per-ship heads. Pairs with a hidden or dead ship masked.
   - Cost control: a fixed number K of valid pairs sampled per environment-tick (fixed shapes:
     static compile and CUDA graphs unaffected; the draw is an input), sampled before the
     pair layers so cost scales with K; unbiased (mean over sampled valid pairs). Measure the
     logits and step cost at K = 4 / 8 / all.
   - Tests: targets from the game's own functions; circular bins wrap; symmetry; sampling
     unbiased; masks.
4. Second training hot-path review (measurements, report), on the tree with 8a-8c:
   - every head's rows match the decisions above;
   - activation checkpointing (per block) and selective recompute of cheap element-wise
     results, with a micro-batch size vs memory vs speed curve;
   - compiler-mode grid per graph (default, max-autotune, max-autotune-no-cudagraphs,
     reduce-overhead): cold and warm compile, steady speed;
   - the CUDA-graph rewrite plan (league tallies out of the graph, outputs into the store,
     random draws as inputs);
   - the remaining host copy per micro-batch; anything new the profile shows.
   Budget 3-4 h.
5. Implement the review's measured wins that keep results within rounding (no recipe
   change), including the CUDA-graph rewrite if the grid shows it pays. Budget by item.
6. The scripted teacher only where it is used once the teacher term is off (its league
   lane), and a compact teacher record (own rows, factored flight x fire) while it is on.
   Budget 2 h.
9. Eval counters the persona study lacked: bullet hits and collision hits counted
   separately, a tail-chase share of hits. Small.

10. Fixes (author 2026-11-28 ~13:30), one branch:
   - Option C on the global levels only: the outcome (and the objective levels when they are on).
     Damage and kill_death are each ship's own: a dead ship's value there stays 0 (as before 8a).
   - The objective levels (objective_progress, objective) optional, off by default (unused in
     today's training): no value bins, value loss, returns or store rows for them when off;
     kept in the code for zones later. This also settles the value loss over placeholder levels.
   - Hit-label bias: mask the hit loss on bullets that cannot report a miss, i.e. those fired in
     the last bullet life (12 ticks) before an episode end or before the update's end.
   - Cold-compile budget raised to 175 s (author ~14:00).

11. (author 2026-11-28 ~15:30) One branch:
   - Entropy bonus 0.003 in BC too (the 2026-11-24 decision "on for the whole run").
   - Port v2's gradient decomposition (src/bnb/learn/gradients.py) to lean: per-term gradient
     norm and share of the step, trunk cosines, group agreement, coherent fraction (two
     halves), actor/critic share; value by level, next-state by column, geometry by head/target.
     On a cadence, off by default (speed).
   - Then the diagnostic: a few BC updates (and early RL) with it on, at fresh weights and after
     a few BC updates; report per-term trunk shares and cosines with the policy.

12. Game rules (author 2026-11-28 ~16:30, after the replays showed duels degenerate into nose-to-nose
   fire and mutual collisions), one branch:
   - Nose-cone armour back on for bullets: no damage within 30 deg of the target's nose, a taper
     to full at 45 deg (as before). Visuals (an "absorbed" flash) later.
   - The shared aspect function on the sine of the angle off the nose (|cross(nose, n)|, no
     trig; contacts behind the beam count as beyond the cone), same smootherstep, two angle
     pairs: bullet armour 30-45 deg; collision blame 0-45 deg (full blame dead-on, half by 45).
   - The deflector a circle (radius 24 m, the egg's side and rear) instead of the egg, same
     early-hump turn; scripted gun model, hit-range tool and tests follow.
   - Vision an egg with three settings, ahead / side / behind: defaults 1,500 / 850 / 850 m
     (replaces the ellipse's eccentricity).
   - Then: scripted Elo new rules vs today's (1v1 / 4v4 / 16v16), collision-death share,
     mutual-kill share, tail-chase share; new replays. A persona re-run is proposed separately.

13. Shrinking zone (author 2026-11-28 ~17:30), after item 12 (same game core):
   - The arena radius per game shrinks linearly from spawn, 4,200 m at 35 m/s: 0 at 120 s, and on
     past 0 to minus the ramp (-300 m at ~129 s) so everyone takes full boundary damage. No clock
     end: every game ends by elimination (one team or both). The longest possible game is derived
     (full damage from ~129 s, max shield / net boundary damage rate after recharge and any
     boundary healing) and asserted, not set by hand.
   - Observation laid out for staged zones later: the super token reads the current circle
     (centre, radius), the next circle (centre, radius) and the time to the stage's end (here:
     the same centre, the radius at the end of the stage); per-ship signed distance to the
     current edge. Check the map-centre reference and position codes with a moving centre.
   - Spawns clear of the shrinking band; the scripted agent's boundary term reads the current
     zone; tests; replays.
   - Later (not now): battle-royale stages (hold, then shrink to a random circle inside the
     current one, repeat until gone).
14. Later: a more resilient scripted agent: a sensitivity study that also varies the game's own
   settings (field strengths, ship parameters), so small rule changes don't need hours of
   re-tuning.

15. Calibration under the new rules and the zone (after 13): re-measure the value supports, the
   next-state column ranges, the geometry heads' ranges (pair, field, map edge) and their bin
   balance, the hit-class prior, and check the feature scales. Units stay physical (1 m is 1 m,
   1 m/s is 1 m/s, whatever the map size); only the super token's zone features carry the map's
   size. Ranges are re-measured, never rescaled by the arena.
16. BC dry run (author authorised 2026-11-28 ~18:00, overnight, coordinator's judgement): one
   teacher and one scripted persona, the default ScriptedConfig() (also the league's only
   scripted member and the yardstick); 4v4 training game as the recipe; 96 updates (~100M
   ticks); gradient diagnostics every 16 updates; checkpoints as configured. Loss weights by the
   literature (literature-loss-balance.md): value 0.25 (author confirmed ~18:15; categorical
   critic on a shared trunk, MuZero family), auxiliaries unchanged (small fixed, nats), entropy 0.003 (decided), BC 1.0.
   Watch: no NaN / recompile, bc_kl and the losses falling, gradient shares sensible (no term
   near 99%). Then rate the live and averaged students against the yardstick (4v4, plus a
   small 1v1 / 16v16 check). Success (author): a 0.4 win rate against the teacher within the
   first 100M ticks.
17. RL dry run from the BC checkpoint if BC trains and the student plays (no crash, losses
   sane, the student wins games against the teacher): ~96 updates (~100M ticks), defaults
   (two-level league K 12 / R 4, teacher term with decay and gate), diagnostics every 16;
   rate the result against the yardstick and the BC student.
   Rules overnight: fix bugs found on the way, note every change and choice in the Log and in
   docs/rewrite/sections/dry-run-2026-11-28.md; no major redesign without the author.

18. After 17, until the author is back (no hard deadline; author ~18:30): keep the GPU busy
   with long, low-token experiments chosen by the coordinator from what 16-17 show, one at a
   time, each rated and written up. Candidates, in order: extend RL (`--resume --updates`) while
   it is still improving; a second seed of BC -> RL (run-to-run spread); one-arm ablations
   (geometry heads off; value 0.05 vs 0.25); power modes' steady speed. No redesign; every run
   traced to committed settings.

19. (author 2026-11-28 ~19:55) Before RL: a graceful stop (on SIGTERM/SIGINT finish the current
   update, write a checkpoint, exit cleanly; pause = stop + --resume) and W&B logging in
   lean.train (v2's project, resumable run id kept in the run dir, per-update metrics with the
   environment step, gradient diagnostics, config); the BC dry run backfilled from its log.
   Built on a branch during BC (CPU only), merged after BC ends, RL starts with it.

20. Scripted trigger redesign (author go-ahead 2026-11-29 ~00:00; after the RL dry run for any
   GPU measurement): one rule, expected value against cost. Sideways uncertainty sigma (spread,
   lead error, the target's possible turn, over the flight time) gives the hit chance; the fire
   window is centred on the lead point with width (half-width + k sigma) x fire_tolerance; soft
   gates: "worth it" = sigmoid of log(expected damage / cost) (cost = fire_worth ticks of
   recharge), "team-mate in line" soft by the mate's clearance; range soft as now; "gun ready"
   stays hard. Then measure (step 1): today's trigger at fire_tolerance 1 / 3 / 6 / 10 and the new
   one at a few k: shots, hits, hits per shot per ship-minute, tail-chase share, loose Elo. The
   winner is the teacher for the first overnight BC arm (step 2, vs tonight's BC, same seed and
   budget); RL from it if BC improves (step 3). Then the environment-count arm and a second seed.

22. Logging review and implementation (author 2026-11-29 ~10:20): an independent list of what to
   log (need / want / nice to have: critic explained variance and calibration, etc.), cross-
   checked against v2 (src/bnb/runtime/metrics.py, dashboards.py, src/bnb/learn/gradients.py,
   docs/rewrite/diagnostics.md), a final list with each item's cost (step time; most should be
   free), then built in lean, with W&B dashboard views as v2 had. On for the next runs.

## Waiting on the author (not in the queue)

- After R3: the five persona decisions (yardstick = robust centre with crowd rows on?, persona
  sampler / box, BC spread, league personas, clocks: 60 s ends only 40/72/68% of games by
  elimination at 1v1 / 4v4 / 16v16).
- Whether the personas share one member's PFSP share (K 12 / R 4 decided ~14:00).
- Optional: a literature check on team critics / a super-token critic (MAPPO's death masking).
- Loss balance (policy, value, BC/teacher, auxiliary heads): literature-loss-balance.md done; the gradient diagnostic (item 11) next, then a proposal; 8c's coefficients and K stay provisional until then.
- Muon (tabled); Liger-style kernels (tabled); the BC dry run itself (proposed first).
- 8c's provisional geometry coefficients (pair 0.1, field 0.05, edge 0.05) and K = 8.
- micro_batch_views (8) and policy_step_chunks (6) are per GPU: re-measure on the 5090.

Decided 2026-11-27 ~22:00: hidden enemies masked in the per-enemy losses (visible only, to
start); residual stream stays float32; compile baselines reset after item 1.
Decided 2026-11-28 ~13:30: option C on the global levels only (outcome; objective levels when on); objective levels optional and off by default; mask hit labels of bullets fired in the last 12 ticks before an episode or update end.
Decided 2026-11-28 ~04:05: dead ships option C; EMA/uniform mid-game reloads fine; the
scripted delay is a bug; next-state and hit on all visible ships; the pairwise head as in 8c.

## Log

- 2026-11-27 ~21:45 queue written; R1 and R2 running.
- ~22:00 author: hidden enemies masked, float32 residual, baseline reset after item 1.
- ~00:20 R2 two-level league done (`league-pool` 10f9ae2b, unmerged). Agent's numbers: share-tracking total variation over 100 updates 0.010 (core's capacity rule 0.246); RL tick 28.65 ms at 1 snapshot (core 26.37), 33.06 at 12 (32.51); BC 25.51 (24.19, per-row scripted parameters); smoke run RL 10 updates + resume, 8,100 steps/s, no recompile; fixed a core bug in train.set_random_states (GPU resume). Open for the author: K/R, personas sharing one member's share (scripted members took 88% early from random weights), real personas from R1. Item 2 (hit-range port, `hit-range-2`, CPU only) started beside R1.
- Item 2 done: hit-range tool ported (`hit-range-2` d93bf0ae, unmerged; to merge with R1/R2 in item 1). Agent's check at 200 m astern with the new defaults: DPS 186.7, 287/300 hits, implied TTK 0.536 s, actual ~0.58 s, 2-sigma 2.39 m straight / 12.7 m after the egg (287 lines within 12 m = the 287 hits), half-width 2.375 m; no-store verified. Porting bug (old egg_entry arguments) caught in review and fixed.
- 00:35 author: stop R1's CMA search (gen 1 already good enough; over-optimising risks a brittle agent tuned to the yardstick and eval conditions; no re-centred yardstick from it). R1 redirected to the study's goals, roughly and cheaply: which parameters matter for behaviour and for skill per size (Sobol), couplings and trade-offs, working ranges, iso-Elo diverse personas (league personas, BC good region). Budget ~1.5 h GPU.
- 00:55 author: R1 revised — re-centring the yardstick IS wanted (correction: the 00:35 line's 'no re-centred yardstick' was the coordinator's overreach); fit a skill surface from all games, robust centre (plateau, not peak), uncertainty-directed games, loose ladder over the top candidates + anchors with a small round-robin to test the ladder. Budget ~2 h GPU.
- ~02:20 R1 done (`personas-2` fc7de8f7; results-2.md). Agent's numbers: robust centre (centroid within 50 Elo of the fitted peak; Bradley-Terry quadratic on 627k games, 82.7% of explainable deviance) rates 1278 / 1482 / 2335 at 1v1 / 4v4 / 16v16 vs the old yardstick (1000), within 38 / 11 / 28 of the best tested; 7 rows' best region at the explored edge; ladder test vs round robin: Kendall tau 1.00, all within 0.8 combined SE, no cycles; today's 60 s clock ends 40/72/68% of games by elimination. Proposals for the author: robust centre as yardstick, proposal-2.json persona box, BC good region, league1/2/3/5/6, clocks. Item 1 started: merge league-pool + personas-2 + hit-range-2 (defaults unchanged), compile baselines reset.
- ~02:45 item 1 done: core fast-forwarded to ce27fe64 (league-pool, personas-2, hit-range-2; no defaults changed; two-level league entry left PROPOSAL). Merge agent's checks: quick tier 362 passed, slow learn 6 passed, ruff lean clean; compile baselines reset (act 4,535, advance 3,194, minibatch_loss 861, slot_actions 720, merge_league 28; cold 120.9 s, budget 150 s), check passes. Item 3 (docs cleanup, `docs-cleanup`) started.
- ~03:00 author: extend the persona study to capture the whole summit (box edges were arbitrary) and draw personas from a Gaussian with covariance proportional to the inverse curvature of the Elo surface. R3 started (`personas-3`, game statistics beside the docs cleanup; budget ~1.5 h GPU). The five persona decisions wait for R3.
- ~03:00 item 3 done: core fast-forwarded to 5b54fccb (docs cleanup: duplicate questions file folded into docs/questions.md; 65 closed briefs/notes and ~80 dead scripts deleted, all still on the v2 branch or a named commit; docs ruff 2,424 -> 0 with a per-file E501 ignore for docs/**/*.py in pyproject.toml; package notes checked against the code; sections/INDEX.md). For the author: value_knee (lean/learn/config.py:166) still derives from a 21-point hit while hit damage is 8. Item 7 (correctness review, read-only, no GPU) started beside R3; item 4 waits for R3 (timing work runs alone).
- ~04:00 item 7 done (`correctness-review` 2319245f, report docs/rewrite/sections/correctness-review-2026-11-28.md). Findings: (1) a dead ship's outcome target decays by (gamma lambda)^k after death (horizon 33 ticks instead of 3,333): dying early on a losing team avoids the -10 — design call for the author; (2) the enemy-head decision (visible enemies trained, hidden masked) is not built: heads train on own ships only, no pairwise head; (3) EMA/uniform league slots reload weights mid-game; (4) the scripted trigger and paths ignore the one-tick action delay (22% of fire decisions move more than the target's half width); (5) hit-class prior 8x off (0.0547 vs 0.0070 measured), stale "hits of about 21" comment; (6-8) low: dead ships' shares of team payments, value loss averaged over 2 zero-target levels (effective 0.03 vs 0.05), the same seed in two generators. Item 8 (fixes) waits: (4) after R3 (it changes the scripted agent R3 measures); (1) and (7) to the author.
- ~04:05 author decisions recorded and queue reordered: 8a correctness fixes (dead ships option C, hit prior, team shares, seeds), 8b scripted delay after R3, 8c heads (visible ships, pairwise relative-geometry head with sampled pairs, field and map-edge signed distances), then 4 (training review on that tree), 5, 6, 9.
- ~04:08 item 8a started (`fixes-8a`, lean/learn only, beside R3).
- ~04:12 author: the two-level league is the default and the only league (the old capacity rule is already gone from the code; core-decisions entry marked decided). Clock times in the 04:xx lines corrected (were estimates).
- ~04:30 R3 done (`personas-3` 5018e6da, merged into core; results-3.md, proposal-3.json). Agent's numbers: round 2's centre was not the top (69% of 96 Sobol points over the enlarged top region beat it); steep rows bounded, plateau rows (collision, threat, power rows, fire tolerance upward, temperature downward) flat to the hard end; robust-centre-3 vs round 2's centre -8 / +102 / +194 (surface predicted +453 / +334 / +533: over-extrapolates at the edge); with the old yardstick at 1000 it rates 1140 / 1587 / 2407. Gaussian sampler as briefed dropped 104 / 79 / 103 Elo for targets 25 / 50 / 100; the cause is temperature (a cliff on the warm side); the same personas with temperature reflected colder dropped 23. League personas league3-1..5 within about 70 of the centre, wider team-style spread than round 2. The five persona decisions go to the author. 8b started (`scripted-delay`).
- ~04:45 8a done (`fixes-8a` 409b7be1, merged into core). Agent's numbers: perfect-critic target at the ship's last living tick, dying 30 / 100 / 300 ticks before the end: 3.974 / 0.462 / 0.001 before, 9.910 / 9.704 / 9.139 after (ideal 10 gamma^k), survivor unchanged; hit prior re-measured over 1.6M bullets (scripted 4v4, 4,200 ticks): miss 0.9865 / enemy 0.0110 / team-mate 0.0025 (the review's 0.0070 / 0.0015 came from mostly approach ticks); damage value_knee 0.0286 -> 0.0109; team payments over living ships; generator seed + 1,000,003. Quick tier lean/learn, model, eval 169 passed; slow learn 6 passed; ruff clean. For the author: on the damage and kill_death levels a team-mate's value also holds that team-mate's own future damage and kills, so option C credits a dying ship's last ticks with most of it; exact only on the outcome level (could restrict C to the outcome level). 8c started (`heads-8c`, lean/learn + lean/model, beside 8b; its timing waits for a quiet GPU).
- ~05:00 8b done (`scripted-delay` b991d706, merged into core). Agent's numbers: fire decisions more than the target's half width off at the shot 20.9% -> 0.4% (yardstick), 15.4% -> 0.2% (centre 3), 1v1 CPU 128 x 1800 ticks; the fixed agent fires 20-28% more and lands 20-29% more hits; Elo fixed vs unfixed (both robust-centre-3) +34 ± 8 / +18 ± 5 / +30 ± 8 at 1v1 / 4v4 / 16v16; scripted act 6.95 -> 7.13 ms (+2.6%), first call 33 -> 40 s; quick tier lean/scripted 31 passed, ruff clean. The centre still holds (gain uniform; not re-tuned; fire_tolerance 4.89 was tuned against the late aim). Item 4 waits for 8c.
- ~05:20 8c done (`heads-8c` 619fd59c, merged into core; merged tree: quick tier lean/scripted + lean/game 158 passed, ruff clean). Agent's numbers: geometry targets from new game functions (core.py "relative geometry"); next-state and hit on own living + visible enemies; pairwise head (gated per-ship projections, GELU(u_i + v_j), a linear per target), field edge and map edge; ranges from 0.70M visible pairs (99.9% intervals); bullet along the gun solution passes its target within 3 cm. Cost per micro-batch (quiet GPU): off 150.2 ms, K=4 162.1, K=8 165.4 (+10.1%, +0.35 GiB), all 193.1 (+28.6%); most of K=8's cost is fixed (projections, targets, unrolled per-column loss). Cold compile 141.6 s (budget 150 s); loss graph 861 -> 1,627 ops, baseline reset on the branch. Provisional for the author: pair 0.1 / field 0.05 / edge 0.05 coefficients, K=8; pre-8c checkpoints load only with geometry_heads=False. Item 4 started (`review-4`).
- ~06:50 item 4 done (`review-4` 25e2aeec, merged into core; report training-review-2.md). Agent's numbers (laptop 4070, quiet): update 165.6 ms per micro-batch (heads off 150.2), GPU busy 98%, host floor 6.0 ms; BC tick 25.34 ms, RL tick 27.70 ms. Loss rows match the decisions; one bias found: bullets still in flight in the last ~11 ticks before an episode or update end never report, so hits are labelled there and misses are not (est. +2-4% relative hit share) — mask those windows or label them missed: for the author. Smaller micro-batches are faster per view (ms per 64 views: 8 140.9, 16 147.8, 64 165.0; peak 4.6 -> 1.2 GiB at 16). Checkpointing +15-20%: not proposed. max-autotune-no-cudagraphs -1.3% / -1.2% with 300-500 s cold compile; reduce-overhead fails on both graphs as written; CUDA graphs worth at most ~2-3% here (GPU-bound). Live-policy step in 6 seat chunks: BC tick -12.1%, RL -10.8%. Item 5 started (`speed-5`): micro-batch size, seat chunks, critic support on device.
- ~08:34 item 5 done (`speed-5`, merged into core). Agent's numbers (laptop 4070, quiet): micro_batch_views 64 -> 8 (losses equal to 7 digits, gradient within bf16 rounding; BC update alone 124.8 -> 107.4 s, peak 5.13 -> 1.32 GiB); live-policy step in 6 seat chunks via nested_compile_region (static compile only; equal to one call to 4e-8): BC tick 25.34 -> 20.87 ms, RL 27.70 -> 23.22 ms; critic support cached (bitwise). Smoke on the real trainer, 3 updates, no recompile: BC 7,605 -> 8,933 / 8,747 steps/s, RL 7,545 -> 8,678 / 8,786. Quick tier 179 passed, slow learn 6 passed, ruff clean. Cold compile over the 150 s budget already on core before item 5 (160.3 s, after the 8b + 8c merges; not bisected), 164.3 s now; baseline counts reset, budget not raised: for the author. Both new settings are per GPU: re-measure on the 5090. Item 6 started (`teacher-6`).
- ~09:49 item 6 done (`teacher-6` 3f8c379b, merged into core). Agent's numbers: bisect of the cold compile: 8b alone 139.2 s, 8c alone 151.5 s (recorded 141.6 s: ~10 s run-to-run), both 163.9 s (8b +1,630 ops / +9.5 s in act; 8c +766 ops / +13.6 s in the loss). Scripted agent moved to its own graph, run on league environments always and on self-play only while the teacher is used (switching off compiles nothing; covered by the static test); teacher record own rows only, float16 flight 21 + fire 1: store 3,345.5 -> 2,601.5 MiB (teacher on), 2,337.4 MiB (off); teacher off saves 2.8 ms a tick, 1.4 s an update (inside the ~1.5 s spread); BC losses equal core to the printed digits; old vs new record cross-entropy within 1.2e-7. Cold compile 164.7 s, budget 150 s kept: for the author. Quick tier 212 passed, slow learn 6 passed, ruff clean. Item 9 started (`counters-9`).
- ~10:11 item 9 done (`counters-9` 9c3a589e, merged into core; merged tree quick tier lean/learn + scripted + model 179 passed). The old `hits` lumped bullets and collisions (StepOut.hit_damage is their sum); StepOut now also gives bullet_damage and collision_damage; eval style gains bullet_hits, collision_hits, tail_hits (shooter in the target's rear cone, |train angle| > TAIL_CHASE_ANGLE 120°, new core.train_angle) and the styles view a tail_share. Agent's CPU sanity run (yardstick mirror 4v4, 192 games, mean 44.8 s): bullet hits 20.1 per ship-minute, collision hits 1.03, tail share 0.434. Game version hash changed (new eval conditions). The queue is empty; the rest waits on the author.
- ~13:35 author: option C on the global levels only; objective levels optional, off by default; hit-label bias masked; worktrees merged into core pruned (76; two agent worktrees under main/.claude kept: uncommitted files). Item 10 started (`fixes-10`).
- ~14:00 author: compile budget 175 s (item 10 sets it); league K 12 / R 4 kept; fire_tolerance / lead_error re-check not needed now; loss-balance literature check running.
- ~15:00 item 10 done (`fixes-10` 7c2703d2, merged into core). Option C on the outcome only (dead ships' damage / kill_death values 0 again); objective levels off by default (LearnConfig.objective_levels; value head 3 levels; pre-item-10 checkpoints need value_levels=5 + objective_levels=True); hit labels of the last 11 rows before an episode or update end masked (exact rule; core's RL hit share was +2.3 / +8.5 / +5.4% high, the branch's equal near and away from the ends); compile budget 175 s. Back-to-back BC (both at load ~4.5-6, the author's browser open): core 108.7 / 110.9 s per update (8,756 / 8,612 steps/s), branch 106.4 / 106.5 s (8,967 / 8,946); store 2,601.5 -> 2,409.4 MiB; peak 1.16 -> 1.06 GiB; end_segment +0.1 ms. An earlier +8-11% branch slowdown was the busy machine. Cold compile 189.6 s at load 7.0 (fails 175 s; core 170.3 s at load 6.8): to re-measure quiet. Quick tier 222 passed, slow learn 6 passed, ruff clean.
- ~15:06 item 10 follow-up (`fixes-10` 9ccd4e7a merged: notes): cold compile on the branch 164.8 s at load 2.9 (passes 175 s), 189.6 s at load 7.0; core 170.3 / 174.7 s at load 6.8 / 7.0. Little headroom on a loaded machine.
- ~15:30 author: entropy 0.003 in BC too; port v2's gradient tools to lean and run the gradient diagnostic. Item 11 started (`gradients-11`).
- ~16:09 item 11 done (`gradients-11` 51320307, merged into core). Entropy 0.003 in BC; lean.learn.gradients (v2's decomposition: norms, shares, trunk cosines, agreement, coherent fraction, actor share; --gradient-diagnostics-every N, off by default; ~30 s per measured update); fixed geometry.draw_keys treating cuda / cuda:0 as different devices (GPU pair keys came from the default generator). Diagnostic, fresh weights, 6 BC + 3 RL updates, first minibatch, raw gradients: BC trunk shares bc 0.93, value 0.008, next_state 0.010, pair 0.004, field 0.054, edge -0.003, entropy -0.002; RL teacher 0.82, next_state 0.08, value 0.05, pair 0.03, edge 0.03, field 0.01, surrogate -0.02 (40x smaller norm than the teacher, coherent fraction ~0: noise this early). No auxiliary over 50% in any update; in BC pair and field point against bc (cosine negative in 6/6 and 5/6 updates). Quick tier 199 passed, slow learn 6 passed, ruff clean, compile 168.6 s at load 6.6 (budget 175), graphs unchanged.
- ~16:10 author (replays): the round-3 centre and league personas are degenerate in duels: nose to nose, firing, colliding (often both die; inside-egg shots get through). Discussing front armour by hit angle with an "absorbed" visual and collision damage; nothing built yet.
- ~16:30 author: nose-cone armour back; shared aspect function on the sine (armour 30-45, collision blame 0-45); circle deflector 24 m; egg vision 1,500 / 850 / 850 m. Item 12 started (`rules-12`).
- ~17:30 author: shrinking zone as item 13 (linear 35 m/s from spawn, past 0, no clock; stages later; observation laid out for stages); a resilient scripted agent as a later item 14. Item 12's behaviour check trimmed (new rules with the default yardstick at 1v1 / 4v4; old rules with the centre at 1v1 as the baseline).
- ~17:50 item 12 done (`rules-12` 0c07a97b, merged into core). Nose armour on; aspect function on the sine (armour 0 / 0 / 0 / 0 / 0.547 / 1 at 0 / 10 / 22.5 / 30 / 37.5 / 45 deg; blame 1 / 0.951 / 0.712 / 0.577 / 0.511 / 0.5); circle deflector 24 m (hit width 4.75 m from every aspect); sight egg 1,500 / 850 / 850 m. GPU tick 0.738 -> 0.735 ms (noise); compile 11,439 ops, cold 166.4 s (budget 175). Behaviour (mirror games, fields + fog): centre under core rules 1v1: tail-chase share 4.9%, collision deaths 4.0%, mutual 6.6% of fatal collisions, 1.00 kills/min; yardstick under the new rules: 1v1 tail-chase 75.7%, collision deaths 0.7%, 0.43 kills/min, 37.0% end by elimination; 4v4 tail-chase 53.4%, collision deaths 3.1%, 5.68 kills/min. The round-3 centre breaks under the new rules (collision deaths 21.0% at 1v1, 41.5% of fatal collisions mutual). The degeneracy shows in the tail-chase share. Replays data/replays-2026-11-28-rules12/. Quick tier 408 passed + the fixed style test (merged tree: eval + game + scripted 197 passed); slow learn 6; ruff clean. Stale under the new rules: the hit-class prior, feature scales. Item 13 started (`zone-13`).
- ~18:00 author (leaving until ~10:00 tomorrow): after 13, calibrate (15), then BC dry run (16) and RL from its checkpoint (17); one teacher / one persona; loss weights by the literature, watched with the gradient diagnostics; coordinator's judgement for loose ends, every change noted.
- ~18:15 author: value 0.25; BC success = 0.4 win rate vs the teacher within 100M ticks; the scripted agent must see the actual (current) edge; compile 166 s fine; the coordinator may close the author's browser and other programs; if thermals are high, try the power modes (performance / balanced / power-saver) or power limits and measure steady speed in each, at the coordinator's judgement.
- ~18:30 author: no hard deadline; after the RL dry run keep the GPU busy with long low-token experiments by the coordinator's judgement until the author returns (item 18).
- ~18:35 author: the coordinator may change code overnight when something is clearly wrong with evidence (a bug, a mistake, an assumption shown false): engineering judgement on whether and how to fix it, every change noted for review.
- ~18:48 item 13 done (`zone-13` cca271af, merged into core). Zone = function of the tick: 4,200 - 35 t m, held at -300 m from 128.57 s (the stage's end); no clock (a wipe ends every game; both wiped = draw); longest game derived and asserted 3,934 ticks (131.1 s: full depth at tick 3,858 + 75 ticks to empty a full shield at 40/s, no recharge while damaged, nothing heals); game token 3 -> 9 columns (current and next circle /1,000 m, time to the stage's end /60 s, alive fractions; the clock fraction gone); old checkpoints don't load; spawns >= 630 m inside; scripted boundary term reads the zone at each look-ahead time. Yardstick mirrors: 100% end by elimination (1v1 median 59.8 s, p90 111.3, max 121.6; 4v4 52.3 / 76.2 / 118.4), draws 0.1-0.2%, boundary deaths 15.0% (1v1) / 3.6% (4v4), tail-chase share unchanged (75.9% / 54.2%). Fixed a Dynamo graph break (math.isfinite in observe, dynamic path). Quick tier 410 passed, slow learn 6, ruff clean, compile 11,477 ops, cold 161.3 s quiet. League drains now up to ~8 updates (R 4 may want a look). Item 15 started (`calibrate-15`).
- ~19:39 item 15 done (`calibrate-15` 21f11369, merged into core). Re-measured under items 12-13 with ScriptedConfig() mirrors (4v4 5,439 episodes, 1v1 8,758, 16v16 1,278; perfect-critic Monte Carlo returns): value supports damage ±5.4 -> ±5.6, kill_death ±7.5 -> ±8.2, outcome ±10; value_coefficient 0.05 -> 0.25; next-state ranges to the 0.1/99.9% percentiles (along ±1.89 -> ±0.53, across ±1.82 -> ±0.60, heading ±0.100 -> ±0.039, speed ±5.39 -> ±3.6, energy ±976 -> ±460 knee 0.18, shield -100..0); field edge -1,500..6,200 m knee 200; map edge 16 -> 32 bins, -3,900..300 m knee 1,000 (old layout had 38-46% of the mass in one bin); pair columns unchanged; hit prior 0.9863 / 0.0109 / 0.0028 (65.0M bullets); feature scales unchanged; old scoreboard scripts fixed. Quick tier 362 passed, slow learn 6, ruff clean, compile 160.6 s; smoke clean (narrow_outcome only on an untrained critic's first update). Item 16 (BC dry run) next.
- ~19:55 author: a graceful stop and W&B logging before RL (item 19, `ops-19`).
- ~20:35 item 19 done (`ops-19` 6bd5c5c3, merged into core; the running BC is pinned at 0a310a3c, unaffected). SIGTERM/SIGINT: finish the update, checkpoint, exit 0 (second signal: immediate); units need `-p TimeoutStopSec=300 -p KillMode=mixed`. W&B in lean.train: project boost-and-broadside-v2, run `<dir>-<stage>` grouped by the run, id in DIR/wandb.json (resume continues it), x = environment_steps, every update metric + gradient diagnostics + config (commit, Learn/Model/GameConfig), host/user/code capture off; online by default, offline fallback, errors never stop training. Backfill script for the BC dry run (docs/rewrite/sections/ops-19/backfill.py), run after BC ends. Quick tier lean/learn 120 passed (CPU), ruff clean.
- ~23:10 item 16 done: BC 100.7M ticks, exit 0, bc_kl 0.33; student score vs the teacher: 4v4 0.100 (EMA) / 0.116 (live), 1v1 0.379, 16v16 0.000 (bar 0.4: met only at 1v1); gap is gunnery (hits per minute half the teacher's). RL dry run (item 17) started from bc.pt anyway (coordinator's judgement; written up in dry-run-2026-11-28.md).
- ~00:00 author: go-ahead for the trigger redesign (item 20), at a sensible time (RL runs to completion first); signing off.
- ~00:46 RL dry run at update 45: win rate vs the scripted teacher 0.51-0.55 in its league games (BC end: 0.10-0.12), teacher term off, 8,500-8,620 steps/s. Item 20: trigger built (CPU), its measurements wait for the GPU (watcher launches bnb-20-step1 when RL ends).
- ~01:46 RL dry run at update 75: win rate vs the scripted teacher 0.89-0.90 in league games, 8,520-8,650 steps/s.
- ~02:45 item 17 done: RL 100.7M ticks, exit 0; RL EMA score vs the teacher 0.914 (4v4, ~1,410 Elo), 0.908 (1v1), 0.352 (16v16); vs the BC student 0.990; sprays (175 shots per ship-minute vs the teacher's 56, hits per shot 0.08) at close range. Item 20 step 1 running (bnb-20-step1).
- ~04:05 item 20 measured: wider fire windows are stronger (old trigger tolerance 6 / 3 / 10: 1105 / 1099 / 1086 at 4v4 vs the old default 1055; the new rule's best 1084); teacher = old trigger at tolerance 10 (coordinator's choice, both rules kept as fire_rule 0/1); the yardstick moves +32 Elo. Finishing on trigger-20; the BC arm with that teacher next.
- ~04:11 item 20 done (`trigger-20` adaef516, merged into core): ScriptedConfig() = gated rule at fire_tolerance 10 (fire_rule 0; the expected-value rule stays as fire_rule 1, fire_uncertainty 4, fire_gate_scale 0.25); only the selected rule is computed when it is uniform (act step 7.51 ms vs core 7.47 / 7.81; with per-row rules +0.6 ms); kernel-vs-twin passed; merged tree quick tier scripted + game + eval + learn 322 passed + the 2 train tests re-run after freeing /tmp (it had filled: a full tmpfs, not the code); ruff clean. League placeholder personas still at fire_tolerance ~1. BC arm with the new teacher next.
- ~04:12 arm 1 started: BC with the tolerance-10 teacher (bnb-21-bc, data/runs/arm1-tol10-2026-11-29/bc, W&B arm1-tol10-2026-11-29-bc). Freed /tmp (pytest temp + old compile dirs; the tmpfs had filled).
- ~04:46 arm 1 BC at update 16: win rate vs its teacher 0.088-0.092 (the dry run's BC at the same update: 0.003-0.008), bc_kl 0.47 (dry run 0.55), 8,940 steps/s.
- ~07:45 arm 1 BC rated: score vs its (tolerance-10) teacher 0.250 at 4v4 (dry run 0.084 vs the same teacher), 0.362 at 1v1, 0.008 at 16v16; vs the old teacher 0.293 (dry run 0.10); bullet hits per ship-minute 14.6 vs the teacher's 16.8. New teacher vs old: 0.551. Dry-run RL vs the new teacher: 0.852. Arm 1b (RL from arm 1's BC) started (bnb-21-rl).
- ~08:46 arm 1b RL at update 29: win rate vs its teacher 0.78-0.79 in league games (the dry run's RL at update 31: 0.33), teacher term already off (gate), 8,560-8,600 steps/s.
- ~09:49 coordinator: lean.train gains --segments-per-update and --league-spare-slots (for the environment-count arm; stored in the checkpoint's LearnConfig so resumes keep them); smoke RL + train tests pass.
- ~10:20 author: logging review and implementation (item 22, `logging-22`); diagnostics enabled for the next runs.
- ~10:30 author: option (a): start the next arm when arm 1b ends, with today's logging; the new logging lands for the arm after.
- ~11:10 arm 1b ended 11:04:46, exit 0, 100.7M ticks (league win rate vs teacher 0.986 at update 86). Rating it (bnb-21-rleval, data/runs/arm1-tol10-2026-11-29/eval/rl-eval.sh), ETA ~11:30 (worst 11:45). Arm 2 queued behind it on the GPU lock (bnb-22-rl, worktree v2-run22 at a5355b37, data/runs/arm2-wide-2026-11-29/rl): RL from arm 1's bc.pt, --envs 8192 --segments-per-update 1 --league-spare-slots 8 (R 8 is a second difference from arm 1b). ETA ~14:50 (worst ~15:40). /tmp quota full again: deleted /tmp/pytest-of-vizia (2.6 GB).
- ~11:15 item 22 agent done on logging-22 (daee4ed2, not merged): review in docs/rewrite/sections/logging-22.md; metrics (critic EV/calibration, policy factors, teacher agreement, heads in game units every 16 updates, representation, optimiser update ratios, training-game statistics, league per member, time split) and W&B views (lean.wandb_views, not saved online). CPU quick tier 216 passed; one earlier run had 12 lean/eval failures that did not recur (likely the /tmp quota filling at that time). Traced ops: loss +8.1%, advance +3.1%. GPU checks (compile within 175 s, steps/s within 1% of core) after arm 2; merge after those.
- ~11:25 arm 1b rated (EMA score): vs new teacher 0.962 at 4v4 (live 0.946), 0.909 at 1v1, 0.961 at 16v16; vs old teacher 0.969; vs dry-run RL 0.789; vs its BC 0.990. ~1,560 Elo on the new teacher's scale (dry-run RL ~1,300). 16v16 now carries over. Sprays 320 shots/ship-min. Arm 2 started 11:22.
- ~11:35 arm 2 steady: 8,680-8,730 steps/s (arm 1b 8,770-8,940 on the same updates, ~2% slower), peak 3.23 GiB (1b 1.89), GPU 78 C, 2,430 MHz. ETA ~14:40 (worst ~15:10).
- ~11:55 author: pause arm 2 to test pause/resume, run the logging-22 GPU checks, merge, resume arm 2 with the new logging (replaces option (a)'s 'logging for the arm after').
- ~12:08 pause/resume test: SIGTERM to the trainer 11:52 -> stopped after update 14 with a checkpoint (rl_000015728640.pt), unit exited clean. logging-22 compile check 168.0 s cold (budget 175, load avg 4 at start), 0 graph breaks, within the operations baseline. logging-22 merged into core (5a907cb6, ff). Arm 2 resumed 11:58 on worktree v2-run22b at 5a907cb6 (bnb-22-rl-resume): same W&B run, update 15 onward, league (10 members, 3 snapshots) carried over; old checkpoint loads under the new LearnConfig. Updates 0-14 ran on a5355b37, 15+ on 5a907cb6. Steady speed 8,615 at update 17 vs 8,573-8,691 before the pause; overhead measurement pending (updates 17-22).
- ~12:15 author: W&B views online. Saved: lean bc https://forge.coreweave.com/vizia128/boost-and-broadside-v2?nw=k2u2hdnst80 , lean rl https://forge.coreweave.com/vizia128/boost-and-broadside-v2?nw=8hrdhjoz92e (update with --url).
- ~12:20 logging-22 overhead on arm 2: updates 9-14 (before) mean 8,624 steps/s, 17-22 (after) mean 8,567 = -0.7% (within the 1% target; 21-22 at 8,509/8,455 with the GPU at 82 C, so part may be thermal). Metrics review (update 16/21): EV 0.83/0.81/0.96; clip binds 97-99% of steps; value 0.38 of the trunk gradient, surrogate coherent -0.09; next-state heads beat persistence 2-7x except shield (worse, dead column); field-edge head error 1,053 m with ~0 gradient share (suspect a target/feature problem); pair errors are means over all pairs (needs conditioning on close visible pairs).
- ~12:30 author: add a knee to the train-angle column (next arm); a deeper metrics pass after update 32's diagnostics.
- ~12:35 item 23 (next-arm changes) started: train-angle knee 0 -> 0.2 rad merged (8914098d; 39 mrad bins at the nose, 132 at 30 deg, 528 astern; largest bin 8.4% on a uniform target). CPU quick tier lean/model + diagnostics 54 passed. Arm 2 unaffected (pinned worktree v2-run22b).
- ~12:45 metrics at update 32 (teacher off since 18): value 0.78 of the trunk gradient (actor share 0.23), surrogate 0.08; pair errors falling (range 245 -> 130 m, train angle 203 -> 139 mrad, gun error 216 -> 162 mrad), field edge flat ~1,070 m, shield still worse than zero-change; critic calibration bins match on all levels; hit head matches the base rates (0.010 / 0.003). League: slots lag the PFSP targets (yardstick 0 slots, snapshots 3-5 target 0.11 each with 0 games; snapshot0/1 dealt 0.24/0.25 vs targets 0.03-0.04): with one 128-tick segment per update a 41 s game spans ~10 updates, so reassignment through draining is ~4x slower than arm 1b's. Friendly damage 7.3% (opponents 4.0%). Diagnostics pass 0.21 s.
- ~12:54 two measurement findings: (1) the league pool assumes a game lasts at most ~4 updates (pool.py docstring); with the zone a game can last 3,934 ticks = 7.7 updates at 4x128 and 31 at arm 2's 1x128, and a draining slot frees only after its last game, so arm 2 has all 8 spare slots draining and new snapshots wait for games. (2) The shield column's 'worse than baseline' is the metric: mean |expectation - target| favours the median (0) on a rare-event target, so a calibrated head scores worse than zero-change; the shield column needs a log-loss vs base-rate measure (or a hit / damage-given-hit split, author's idea).
- ~13:12 author: uniform bins for train angle (knee reverted); a holistic review of every head's bins to follow; near/far error split wanted in the diagnostics.
- ~13:21 author: bin counts from a fixed set of powers of 2 (16/32/64/128 max), not fitted to the data; fields stay map memory (not full tokens); hit head: P(hit next tick) + damage given a hit, replacing the shield column (horizons later); league option 3 (every member resident, each game draws its opponent at its start by the target shares) go. Item 24 (league option 3) started: agent on branch league-24, CPU only.
- ~13:34 author: bin counts 2^n - 1 (15/31/63/127), keeping a centre at 0; product combine for every pair head, with a principled (literature-backed) answer to its scale at initialisation; re-examine how the heads are initialised.
- ~13:42 author: heads branch items agreed (one bin count per head from 2^n - 1, leaning to more bins; fused heads; product + RMSNorm for every pair head; prior-bias init for value/aux heads, policy head unchanged; 1-tick P(hit) + damage given a hit replacing shield; near/far error splits + baselines). Item 25 (heads) started: agent on branch heads-25, CPU only, bin review as its phase 1.
- ~13:52 author: pair head without per-side gates (default; setting to restore), RMSNorm only where standard (after the product); arm 3: value coefficient 0.05 (not 0.1), clip 3, map-edge 0.02, profile 8,192 x 1; spraying is fine (no explicit penalty); 16v16 carries over (closed). Item 25 agent told.
- ~14:19 item 24 built on league-24 (c265458e, not merged): 18 network slots (2 + snapshot_members + spares), C = ceil(1.25 L / S), scripted members unslotted; each game draws its member by PFSP share at its start; spares to the most-short member (a 0.19 share takes 3 slots). Simulated dealt-vs-target total variation at 8,192 x 1: core 0.70 -> 0.06 (4 spares; 0.04 with 8). Tests: test_league 29 passed, exact resume, compiled 5/5 on CPU; unrelated failures (wandb_workspaces missing in run22b venv, docs references). Traced ops: advance +1.0%, others unchanged. Old checkpoints don't load (clear error). GPU checks (compile, steps/s within ~3%) after arm 2.
- ~14:31 author: 4 spare slots for arm 3; cleanup of merged worktrees/branches, stale compile caches and temp files allowed.
- ~14:32 cleanup: removed 13 worktrees merged into core (calibrate15, fixes10, gradients11, knee23, logging22, ops19, rules12, run16/17/21/22, trigger20, zone13) and their local branches (remote branches kept), 2 clean pushed v1 agent worktrees, stale /tmp compile-check dirs and temp files. Kept: unmerged v2-collide (never pushed), fightplan, hitrange, merge-turn, view; 2 dirty v1 agent worktrees; one with unpushed commits. /tmp/torchinductor_vizia (15 GB) and pytest temp wait until arm 2 and the heads agent stop compiling.
- ~14:36 item 25 built on heads-25 (a4ca4a8c, not merged): fused supports per head; pairs 127 bins, field/map edge 63, damage 31, value/next-state 63 kept; product combine GELU(RMSNorm(u*v)) without side gates; prior-bias init from measured marginals (item 15 data + a 6.17M-step damage collection); shield column replaced by incoming none/bullet/collision (0.99254/0.00703/0.00043) + damage given a hit; near/far splits and baselines in diagnostics. Quick tier 136 passed (2 known wandb_workspaces failures), test_compiled 5/5 CPU, traced ops minibatch_loss -6.9%. One value-logit test tolerance 0.08 -> 0.12 (bf16 rounding of prior biases). Open for the author: the outcome prior decodes +0.97 (living-ship rows lean to winners). GPU checks (compile, steps/s, peak memory, first-update losses) after arm 2.
- ~14:40 author: outcome prior +0.97 accepted (a natural bias). Resources: our jobs may use all but ~4 GB RAM and one core: ~/.config/systemd/user/bnb.slice (MemoryHigh 37G, MemoryMax 39G, CPUQuota 1400%, CPUWeight 50); every GPU unit and agent test runs in it. torch.compile cache moves to disk (data/cache/inductor; environment.d, .bashrc, user manager env); the 15 GB /tmp cache moves there when arm 2 exits. Swap is 7.7 of 8 GB used.
- ~14:44 swap 8 -> 16 GB (author ran it); bnb.slice MemorySwapMax=0 (our jobs never swap; swap is for idle desktop pages).
- ~14:55 author: arm 3 profile 2,048 environments x 1 segment x 512 ticks (replaces 8,192 x 1 x 128), with every other arm 3 change (value 0.05, clip 3, map-edge 0.02, 4 spares, items 24 + 25, fresh BC).
- ~15:05 arm 2 ended 15:02, exit 0, 100.7M ticks (league win rate vs the teacher frozen at 0.672 from update 48: no yardstick slot). Compile cache moved to data/cache/inductor (15 GB; /tmp 78% -> 9%, RAM available 36 GB). Arm 2 rated from 15:04 (bnb-22-rleval, data/runs/arm2-wide-2026-11-29/eval, same store as arm 1b, plus a head-to-head with arm 1b). Branch arm3 (worktree v2-arm3): league-24 + heads-25 merged (one test conflict resolved) + arm 3 defaults in LearnConfig (2,048 x 1 x 512, micro-batch 2, clip 3, value 0.05, map edge 0.02); CPU quick tier 221 passed (2 known wandb_workspaces failures). Its cold-compile check is queued behind the eval (bnb-arm3-compile).
- ~15:25 arm 2 rated (EMA): vs new teacher 0.919 at 4v4 (live 0.843), 0.867 1v1, 0.836 16v16; vs old teacher 0.955; vs arm 1b 0.266 -> ~1,420 Elo vs arm 1b's ~1,560 (league lag, 128-tick window, R 8 confounded). Arm 3 cold compile 162.9 s, 0 graph breaks, within the baseline. arm3 merged into core (71c3c5ba). Arm 3 BC started 15:23 (bnb-25-bc, v2-run25, data/runs/arm3-2026-11-29/bc); ETA after its steady speed is known.
- ~15:40 arm 3 BC steady: 8,180 steps/s (arm 1 BC ~8,900: -8%, the 512 profile + 127-bin pairs together), peak 2.03 GiB (micro-batch 2), GPU 82 C. ETA ~18:50 (worst ~19:15), then RL ~3.5 h. Starting losses below ln(bins) for next-state 3.72 / 4.14, pair 4.57 / 4.84, field 3.43 / 4.14, edge 4.02 / 4.14; NOT for the outcome value level: 8.58 nats at update 0 (uniform would be 4.14), 7.56, 5.12, 2.68 by update 3. Cause: the outcome prior is the marginal of finished-game returns (mass near +-10, little near its mean 0.97), but the first updates' targets are bootstrapped from that mean (games outlast 512 ticks; return std 0.40), so they land where the prior has ~floor mass. Transient (3 updates, value coefficient 0.05); a fix (a wider prior floor, or uniform for the outcome level) is a question for the author.
- ~15:52 author: critic levels start uniform (observed-target heads keep measured priors). On core: value priors and keep_value_priors removed, value records dropped from priors.json; CPU tests lean/model + test_train + test_learn 71 passed. Arm 3's BC (pinned v2-run25) unaffected; lands in the next BC.
- ~17:42 item 26 (field-edge investigation) started: agent on branch fields-26, CPU only. Evidence: arm 3 BC update 48 field-edge error 1,112 m vs baseline 1,187; near fields (<500 m) 1,768 vs 2,167 (worse than far: 1,017 vs 1,046); arm 2 flat ~1,070 m; the product combine did not change it.
- ~18:15 item 26 done (fields-26 merged: diagnostics fix + write-up docs/rewrite/sections/fields-26.md). Cause: a frame mismatch in the field path of PairHead. The field side is the raw map memory, its position only code(field_pos + offset) (random +-10 km); the ship side is the trunk token, which keeps |pos| and rotary-relative information but no world or offset-frame position (probe R2 ~0). So u*v cannot form the ship-field relation and the head sits near a constant (corr 0.41; +1,554 m predicted inside fields, true -450). Fresh heads on the frozen arm-3 trunk: product 909 m vs a rotary combine (both sides rotated by their rotary angles, conjugate product, as attention does) 267 m (|d|<500: 191 m). Targets, field indices, sign and the diagnostic itself verified. Bug fixed: the near split was d < 500 (all inside rows) -> |d| < 500, plus an inside group (test added). Also found: the band feature is constant (4.0, carries nothing); 15% of field pairs overlap; ~1% of radii at the 1,938 m clamp. Recommendation (author's call): rotary combine for field pairs; test it for ship pairs.
- ~18:16 arm 3 BC at update 72, ETA ~19:07 (worst ~19:20). Arm 3 RL queued behind it on the lock (bnb-25-rl, v2-run25 at 71c3c5ba, --start data/runs/arm3-2026-11-29/bc/bc.pt, 96 updates; it exits if bc.pt is missing). RL ETA ~22:40 (worst ~23:15).
- ~19:08 arm 3 BC ended ~19:05, 100.7M ticks. Training-log win rate vs the teacher 0.15 / 0.20 / 0.29 / 0.28 / 0.30 / 0.23 at updates 15 / 31 / 47 / 63 / 79 / 95 (arm 1 BC ended 0.27-0.32); bc_kl 0.43 -> 0.26 (arm 1 0.28). Approximate-KL warning at update 95 (0.020-0.024). Arm 3 RL started on the lock ~19:06 (W&B arm3-2026-11-29-rl); BC rating after the RL (GPU busy).
- ~19:46 arm 3 RL at update 17: 7,993 steps/s (arm 1b ~8,800), win rate vs the teacher 0.644 (arm 1b 0.46 at 16, arm 2 0.38), no errors. ETA ~22:40 (worst ~23:10).
- ~20:28 author (heads round 2, for the run after arm 3): remove the ship-field pair head; ship-pair head off as a shaping loss, replaced by a detached pair probe refit to convergence on held-out data every diagnostics pass (if fast and robust); new per-ship target 'am I seen by the enemy' (sighted_by_enemy, egg vision); new ship inputs ln n and grad ln n at the ship; the zone-distance input unclipped as one signed symlog scalar (was clipped to +-1 km); drop the map-edge head (the zone SDF; the input now carries it). Item 27 started: agent on branch heads-27, CPU only.
- ~20:43 author: field row = radius (linear, /1,000 m), level as ln n, Fourier position code; drop the constant band feature (added to item 27). Overlapping fields are intended.
- ~20:46 arm 3 RL at update 43 (win rate vs the teacher 0.84; arm 1b 0.78 at 40). Found: (1) BUG, the teacher term was never on: at update 0 the win rate read 1.000 from the few league games that ended inside the first 512 ticks (mean 15.9 s: short decisive games), which tripped teacher_gate 0.45 for good (TeacherTerm, training.py:136); 128-tick arms had no games end in update 0. Fix: a minimum game count (or a confidence bound) before the gate; to item 27. (2) Collection time grows with league snapshots (option 3: one network call per slot): 11 s at update 8, 17 at 32, 32 at 40; steps/s 8,160 -> 6,700 (the predicted 1-3% was wrong; ~15-20% of the update). Fix candidate: batch slots with stacked weights. ETA now ~23:05 (worst ~23:40). (3) next-state takes 0.45 of the RL trunk gradient (value 0.07); collisions 24% of deaths (zone 6.5%).
- ~21:05 author: remove the RL teacher term (v2 had none and did not collapse; arm 3 ran without it); gradient clip 2.0 (my call at the author's request: about the measured spikes, 2.6 at most in BC, ~1 in RL); a proper speed test of the league options (current per-slot calls, stacked network members, the scripted agent outside any slot) before choosing. Both code changes sent to the item 27 agent. Open: value coefficient 0.1, and one discount for every reward level (author's reframing of the value).
- ~21:14 author: the next full run (arm 4, fresh BC then RL) = item 27 (heads round 2, inputs, teacher term removed, clip 2.0) + item 28 (one discount for every level: gamma 0.9997, lambda 0.97; value supports and reward weights recalibrated; value coefficient 0.1) + the league change the speed test picks. Item 28 started: agent on branch returns-28, phase 1 (measurement, CPU) now; phase 2 (code) after item 27 merges.
- ~21:27 author: item 29, an independent hot-path performance and bug review, after items 27 + 28 merge and before arm 4: soft 3-hour box, the whole machine to itself (no other GPU or CPU jobs during it), profile-first; custom kernels (C++/CUDA/Triton) allowed only as a last resort for a specific measured need and only where the maintenance cost is small. Arm 4 starts after it.
- ~21:44 item 27 built and merged into core (heads-27 2ff72276): pair/field/map-edge heads removed (minibatch_loss traced ops -30%), detached pair probe (32,768 pairs, held-out quarter, plateau rule; 2-4% seed spread; CPU 25 s cold / 7.5 s warm, GPU est. 1-2 s), seen head (base rate 0.588, prior log-loss 0.678; label one tick ahead, as incoming), ship inputs ln n + grad ln n (/0.004 per m) and zone distance symlog(d/300 m) unclipped, field row radius + ln n, RL teacher term removed, clip 2.0. CPU quick tier 220 passed (2 known wandb_workspaces), test_compiled 5/5. Old checkpoints don't load. A probe bug (its init drew from the default generator and shifted training) was caught and fixed. GPU checks before arm 4.
- ~21:47 arm 3 RL at update 65 (win rate vs the teacher 0.88): steps/s down to ~6,030 since update 58 (collect 17 -> 40 s, learn 117 -> 161 s), coinciding with CPU load 10-12 from item 27's compiled tests and item 28's CPU collections (until ~22:40): arm 3's speed numbers from update 58 are contaminated by CPU contention (results are not). ETA ~23:20 (worst ~23:50).
- ~22:57 item 28 built and merged (returns-28 8f57d7e6): one discount 0.9997 and lambda 0.97 for every level (per-level tuples removed); value coefficient 0.1; supports damage +-5.1 (knee 0.067), kill_death +-10 (knee 0.82), outcome +-10; reward weights (2.74, 2.67, 20, 20, 10) by the rule 'pay each event its worth to the outcome' (logistic P(win) on alive and shield difference at 4v4; a kill 2.67, 100 damage 2.74; one win = 3.7 kills = 46 hits). Expected advantage shares at 4v4 ~0.06 / 0.20 / 0.74 (was 0.01 / 0.13 / 0.86). CPU tests 108 passed, test_compiled 5/5; traced ops unchanged vs item 27. Measurement: 4v4 256 x 7,000, 1v1 512 x 6,000, 16v16 48 x 6,000 (scripted).
- ~23:42 arm 3 rated: RL EMA vs new teacher 0.912 at 4v4 (live 0.919), 0.854 1v1, 0.664 16v16; vs old teacher 0.940; vs its BC 0.973; BC vs new teacher 0.311 (arm 1 BC 0.250). Arm 3 RL ~1,400 Elo: below arm 1b (~1,560) and level with arm 2; 16v16 fell back (0.66 vs 0.96). Confounded (no teacher term, 1 x 512, value 0.05, item 25 heads, item 24 league). Core 44e15837 checks pass: compile 149.9 s, ~9,100 steps/s (+11%), peak 1.7 GiB, probe 0.4-0.6 s. Write-up in dry-run-2026-11-28.md.
- ~23:41 item 29 (hot-path performance and bug review) started: agent on branch perf-29 (worktree v2-perf29), the machine to itself, soft 3-hour box (~02:45). Arm 4 after it.
- ~00:57 author: the RL teacher term returns for arm 4, with the gate fixed (a minimum number of finished games against the scripted agent before it can trip). Built after item 29 merges (both touch training.py).
- ~01:21 item 29 done and merged (perf-29 6bab9cdc): BC 8,948 -> 9,528 steps/s (+6.5%), RL with the league at its cap 8,434 -> 9,211 (+9.2%); numerics unchanged (BC losses equal to the printed digits). Changes: tiled linear scan (Triton, tl.associative_scan; fwd 0.097 -> 0.034 ms, bwd 0.188 -> 0.044), all league network slots in one vmap call over bf16-stacked weights (league tick 18.7 -> 9.8 ms; fixed autocast not casting attention under vmap), stored-value target pass in chunks of 128 views (1.74 -> 0.19 s), one multi-tensor gradient-accumulation add. Cold compile 150.9 s, 5 graphs (baseline reset for the renamed graph). Remaining: the learner is ~85-90% of an update at memory bandwidth (only design changes cut it).
- ~01:22 item 30 (RL teacher term restored with the minimum-games gate) started: agent on branch teacher-30, CPU only.
- ~01:40 item 30 merged (teacher-30: RL teacher term back, gate needs teacher_gate_games 100 ended scripted games; only +1 traced op in advance; CPU tests pass). Arm 4 started: BC (bnb-31-bc) then RL queued behind it (bnb-31-rl), worktree v2-run31 at 805114da, data/runs/arm4-2026-11-30. Arm 4 = core defaults: 2,048 x 1 x 512, items 24-30 (league option 3 + batched call, heads 25 + 27, seen head, medium inputs, unclipped zone distance, one discount 0.9997 / lambda 0.97, value 0.1, clip 2.0, teacher term with the fixed gate). ETA BC ~05:20, RL ~08:40 (worst ~09:30).
- ~01:50 arm 4 BC steady: 9,540 steps/s (arm 3 BC 8,180), peak 1.64 GiB; starting losses value 4.08 (uniform ln 63 = 4.14) falling, seen 0.75 -> 0.62; early approximate-KL warnings at updates 1-3 match arm 3's BC (0.075 / 0.039 at updates 1 / 2 in both). ETA BC ~04:40 (worst ~05:00), RL ~07:50 (worst ~08:40).
- ~04:46 arm 4 BC ended (~04:38, 100.7M ticks). Training-log win rate vs the teacher / bc_kl at updates 15-95: scripted_win_rate 0.097 bc_kl=0.4096 scripted_win_rate 0.240 bc_kl=0.2836 scripted_win_rate 0.298 bc_kl=0.2444. RL started (bnb-31-rl): update 3 at 9,165 steps/s, teacher term on (weight 0.43; the gate did not trip), win rate 0.35. RL ETA ~07:45 (worst ~08:30).
- ~05:46 arm 4 RL at update 34: win rate vs the teacher 0.82 (arm 1b 0.81, arm 3 0.76 at 32), 9,233 steps/s steady with the league filling (batched call holds speed; arm 3 fell to ~6,700). Teacher term ran updates 0-7 (0.5 -> 0.35) and the gate tripped at update 8 on 0.503 with >= 100 games (arm 1b's tripped ~update 47 on its 128-tick schedule).
- ~06:48 arm 4 RL at update 65: win rate vs the teacher 0.956, 9,218 steps/s, no errors. Its rating is queued behind it (bnb-31-eval: the arm 3 script on arm 4's checkpoints, same store).
- ~07:46 arm 4 RL ended (~07:40, 100.7M ticks; training-log win rate vs the teacher 0.995 at update 95). Rating running (bnb-31-eval), ETA ~08:10.
- ~08:47 arm 4 rated: RL EMA vs new teacher 0.977 at 4v4 (live 0.982), 0.914 1v1, 1.000 16v16 (256-0-0); vs old teacher 0.984; vs its BC 0.992; BC vs new teacher 0.317. ~1,650 Elo: the best arm (arm 1b ~1,560). Write-up in dry-run-2026-11-28.md. GPU idle.
