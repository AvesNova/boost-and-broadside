# Questions for the author

Open questions from the rewrite on branch `core`. Each has the date it was raised and what
it blocks. Answered questions move to the bottom with the answer and its date.

## Open

13. **The egg's frame (2026-11-27, branch `deflector-lookahead`).** The egg is placed with the
   ship's heading after the tick's move, as the hit angle is. Kept meanwhile. Blocks: nothing.

14. **The agent's lead error (2026-11-27).** `lead_error` 0.25 (of the target's sustained turn
   acceleration, over the flight time) is a reasoned choice, not tuned. Measured since: 0, 0.25
   and 1 give the same kill rate and hit chance (docs/rewrite/sections/bullet-deflector/
   egg-experiments.md, "Repeat and the agent's lead error"); the aim gate dominates. Keep as is?

15. **Hit widths under `deflector="off"` (2026-11-27).** The tick skips the egg's code, but the
   scripted agent's hit-width column follows the "off" preset's rows (turn 0: 24 m). A slider
   that sets a turn under "off" would make the agent's table disagree with the tick. Blocks:
   nothing unless that slider is used.

16. **Two-level league sizes (2026-11-28, branch `league-pool`, merged ce27fe64).** K = 12
   loaded slots and R = 4 spare are the builder's choice; more spare slots track the PFSP
   shares faster but cost RL tick time. Also: personas sharing one member's share, and early RL
   where scripted members took 88% of the shares against random weights (core-decisions.md
   "The two-level league").

17. **From the persona study round 2 (2026-11-28, docs/rewrite/sections/lookahead-personas/
   results-2.md).** Adopt the robust centre as the re-centred yardstick; the persona box
   (proposal-2.json); the BC persona spread and good region; which league personas; the clocks
   per team size. Blocks: the BC dry run's settings.

18. **The brief's points to confirm (2026-11-24, docs/rewrite/core-brief.md).** Training
   targets and size generalisation were answered 2026-11-25. Still open as written: (a) a
   speed requirement beyond the training targets; (b) parallel work: one GPU job at a time
   with CPU and read-only work alongside (practised since 2026-11-27, docs/rewrite/queue.md
   rules); (c) rented GPUs: may the coordinator restart and choose the next job on its own
   judgement; (d) tests: the quick tier once at the end of a branch on the touched tests
   (practised since 2026-11-26); (e) one place for open items: this file; (f) records: keep a
   provenance row for every model and learner component, drop the other planned records;
   (g) whether core-brief.md becomes the root CLAUDE.md.

## Answered

19. **Questions from the overnight branches, 2026-11-27** (`scripted-lookahead`,
   `bullet-deflector`, `deflector-lookahead`; first kept in a branch questions.md).
   - Scripted cold compile over the 260 s budget: **answered 2026-11-27 ~05:40**, budget
     provisionally raised; after the hot-path fixes the cold compile is about 121 s and the
     baselines were reset to a 150 s budget (~22:00).
   - `store_weight`: **answered 2026-11-27 ~16:30**, `store_crowd` is the scripted default.
     The weaker preferred-speed term was measured and rejected (`speed_weight` stays 0.3).
   - The bullet deflector's bend angle, reach, dead-centre bullets, side push and default preset
     (`bullet-deflector` questions 1 to 5): **moot 2026-11-27 ~05:20**, the egg deflector
     replaced that mechanism (core-decisions.md "The egg deflector").
   - Collision blame with the deflector: **answered 2026-11-27 ~05:40**, unchanged (the
     aggressor is punished more).
   - The turned bullet's velocity: **answered 2026-11-27 ~17:15**, as it is (turn in the
     relative frame).
   - One egg per bullet per tick: **answered 2026-11-27 ~16:30**, locked.
   - Time-to-kill band, spread, hit damage (egg-experiments.md questions 1, 2, 4):
     **answered 2026-11-27 ~16:30**, hit damage 8, spread 5 mrad, `store_crowd` default.
   - Egg tick cost: **answered 2026-11-27 ~15:20**, the `egg-speed` cuts were kept.

9. **Boundary ramp (2026-11-23).** The boundary ramp is the distance beyond the arena edge
   over which boundary damage rises from zero to its maximum. v2 scales it with the map
   (100 m times the map scale: 161.5 m at a 4,200 m arena); the game fixes it at 300 m (a
   builder's assumption). Proposal: v2's rule. Blocks: nothing urgent.
   **Answered 2026-11-27:** fixed at 300 m regardless of map size (as decision 2.1).

10. **Core flight numbers to fly and tune (2026-11-23).** Measured in
   docs/rewrite/core-flight-measurements.md. (a) The two-loop store is crossed in about 1.5 s
   per half at the full exchange rate (38.6 m/s^2, about 1 g) and is worth about +-45 m/s
   around cruise: thin? Options: a larger store, a slower exchange, or as is. (b) Firing with
   the engine fully cut costs 6 to 7 m/s per second of firing: enough? (`fire_thrust_fraction`).
   (c) Engine power is the card's full-store power (Vizia 2.04 kW/kg; top speed 325 m/s
   unchanged). (d) Full stick while coasting now settles at 111 m/s and 25 deg/s (v2: 139,
   38.6) because coast holds 1 g. Fly it in the web tool (`python -m bnb.tool`, Sandbox tab).
   **Answered 2026-11-27:** signed off as they are ("I like how they fly"); firing keeps the full engine cut.

11. **Scripted tripwire (2026-11-23).** The team-mate line-of-fire check you asked for costs
   21 operations; the scripted call is now 193 against the 170 tripwire. What it buys: the
   yardstick never shoots its own team. Sign off, or ask for savings elsewhere (agreed fix 6,
   one call for both teams, removes a whole second call per tick).
   Update (2026-11-23): fix 6 is made. One call for both teams is 188 operations (one team
   190; at this tree one team was 196 before), so the teacher costs 188 per tick instead of
   392; the 170 tripwire per call is still exceeded by 18.
   **Answered 2026-11-27:** moot; the look-ahead agent replaced this scripted agent.

12. **Training speed against the 5,000 steps/s floor (2026-11-23).** Compiled, bf16, laptop
   RTX 4070, league full (8 snapshots): v2 game 5,160 (256 envs) and 5,057 (1,024); core game
   4,640 and 4,589, below the floor. Table in docs/rewrite/scoreboard.md, "Training on the
   GPU". Decisions: (a) bf16 autocast is now on by default (GPU only, losses float32); fp32
   compiled runs at 2,992. v2 trained in bf16; earlier runs here were fp32. (b) Value targets
   once per update (v2's rule, `targets_every_epoch=False`) gives 6,457 on the v2 game; the
   default is still every epoch. Proposal: v2's rule. (c) Minibatches default 8 (4 runs out of
   memory on 8 GB); v2 used 32; the update size is yours. (d) Compiling costs 199 s cold, 72 s
   warm before the first update ends (eager 17 s); it pays back after about 20 updates cold.
   Blocks: the first real training run's settings.
   **Answered 2026-11-27:** already in the code per docs/rewrite/literature-ppo-targets-minibatches.md: targets once per update (`targets_every_epoch=False`), 32 minibatches, 1,048,576 ticks per update (2,048 x 4 x 128), streamed store with micro-batches on the laptop. Speed re-measured after the audits.


1. **Fields in `src/bnb/game` (2026-11-22).** The author says fields are the default, but
   `GameConfig.fields` defaults to none and no field map is defined yet. The game also
   supports only one fixed set of fields for the whole run (a constant of the run), where
   v1 drew from 512 generated field maps per episode. Which should stage 1 use: (a) v2's
   elimination map's fields, fixed; (b) fields drawn per episode, as v1 did; (c) none for
   stage 1, fields with the other modes? (b) needs per-environment fields in the state
   (E, F, 5) and makes the medium a per-environment evaluation. Blocks: the default
   `GameConfig`, the step-4 comparison of fields against v2, and the field-path
   operation count.

   **Answered 2026-11-22:** fields are randomised for every new environment, as (b). How
   to do it efficiently is in `src/bnb/game/NOTES.md`, agreed fix 11.

2. **Fog: when is a ship visible to the enemy? (author, 2026-11-22)** A ship is visible to
   the other team when it is in an enemy's sight, on every tick it fires, on every tick
   it is hit, and when it dies. Every ship is always visible to its own team. The
   observation should be built towards fog from the start, not as full information to be
   replaced later. The scripted opponent reads its team's view, never the full state.

3. **Field tokens (author, 2026-11-22).** Fields must be tokens in the observation; their
   absence from the rewrite is a bug. v2 has them (checked: `v2-final:src/bnb/models/yemong/network.py`,
   and `inventory.md` rows 2.3 and 3.2) and so did v1. The layout to keep is v2's: ships
   and the game token are query tokens (full self-attention, updated, with recurrent
   state); fields and zones are memory tokens (keys and values only, never queries, not
   updated), in the same softmax of the same attention operation. Each kind has its own
   first encoder layer and all share the second. Bullets are not tokens.

4. **Tell, do not infer (author, 2026-11-22).** The mode, the ship type and anything else
   known at reset are given as inputs and stored, not inferred. An environment's mode is
   fixed for the whole run.

5. **Fog: what else reveals a ship, and for how long (2026-11-22).** Does boundary damage
   reveal a ship? Is a reveal for that tick only?
   **Answered 2026-11-22:** boundary damage does not reveal a ship. A reveal lasts only
   for the tick the ship fires or is hit by a bullet. A dead ship that will respawn is
   visible; a ship dead for good (elimination) is masked out.

6. **Both sides training in snapshot games (2026-11-22).** Withdrawn: PPO trains on the
   current policy's actions only, so a snapshot's side never trains. The real gap was the
   missing self-play; see 8.

7. **Reward scaling with team size (2026-11-22).** **Answered 2026-11-22:** keep the
   current scaling; not a concern for now.

8. **The league (author, 2026-11-22).** Half the environments are self-play (the current
   policy on both sides, both sides train) and half are league games (the current policy
   against an opponent from the league, the live side trains). The scripted agent is one
   member of the league, not a fixed half. `src/bnb/learn` today has a fixed half against
   the scripted agent, a half against snapshots, and no self-play: a departure to fix.

