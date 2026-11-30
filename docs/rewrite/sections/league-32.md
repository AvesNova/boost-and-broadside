# Item 32: why arm 4's dealt opponent mix is so far from its target

Branch `league-32` (from core 8e198bc5), CPU only, 2026-11-30. Scripts in `league-32/`:
`history.py` (reads arm 4's per-update league metrics from the run's local W&B file),
`checkpoints.py` (the league state and the games in progress in arm 4's ten checkpoints),
`simulate.py` (item 24's simulator, replaying arm 4's logged targets at arm 4's shape).
Nothing in `lean/` was changed.

## Verdict

The cause is the design. I found no bug in dealing, routing, closing and draining, or the
metric. The capacity cap binds because of slot granularity. Total demand does not exceed
S·C. Three things make the cap far tighter in arm 4 than in item 24's simulation:

1. **Arm 4's shape.** `--envs 2048` gives L = 1,024 league games, S = 18 slots of
   C = 72 rows (pool.py:253, :675). Item 24 simulated 8,192 environments.
2. **Targets concentrated on three members.** At the end the EMA wants 0.315, snapshot1
   0.288 and snapshot9 0.172. Each of the other nine network members still takes one
   whole slot (pool.py:534-548) for about 8 rows of demand. With the reserve (pool.py:255)
   that leaves 5 spares, so the three hard members can hold 8 slots between them. They
   need 13.
3. **Long games against the hard members.** Capacity counts rows, and rows equal games
   times game length. Games against the EMA last 3,124 ticks on average (all league games:
   1,745), and games against snapshot9 last 4,618. A capped member's dealt share is
   therefore its capacity divided by its game length. It is not its capacity over L.
   Level 1 sizes slots by q L (pool.py:528), which assumes every game lasts the same time.

When a member is at capacity, `member_draws` (pool.py:922-945) skips it and spreads its
excess over the others by their targets, as the docstring says it should. Those others
are the 13 floor members: each target is about 0.008, and each is dealt 0.04 to 0.07.

## 1. Per member, end of run (checkpoints.py, window updates 86 to 96, 2,980 games)

| member | win | target | dealt | rows held | capacity | slots | mean game length (ticks) |
|---|---|---|---|---|---|---|---|
| ema | 0.53 | 0.315 | 0.119 | 216 | 216 | 3 | 3,124 |
| snapshot1 (90M) | 0.55 | 0.288 | 0.140 | 218 | 216 | 3 + 1 closing | (joined in the window) |
| snapshot9 (75M) | 0.66 | 0.172 | 0.067 | 72 | 72 | 1 | 4,618 |
| uniform | 0.80 | 0.061 | 0.068 | 72 | 72 | 1 | 1,812 |
| snapshot8 | 0.80 | 0.064 | 0.062 | 71 | 72 | 1 | 1,965 |
| 7 older snapshots | 0.93-0.99 | 0.007-0.014 each | 0.039-0.069 each | 23-66 | 72 | 1 each | 850-1,600 |
| yardstick + 4 personas | 0.99-1.00 | 0.007-0.008 each | 0.039-0.041 each | 18-32 | 1,024 | - | 940-1,310 |

The TV between dealt and target over each 10-update window, from the checkpoints:

| updates | 10..20 | 20..29 | 29..39 | 39..48 | 48..58 | 58..67 | 67..77 | 77..86 | 86..96 |
|---|---|---|---|---|---|---|---|---|---|
| games dealt | 4,053 | 3,674 | 4,071 | 3,700 | 4,062 | 3,259 | 3,307 | 2,686 | 2,980 |
| TV (dealt over the window, target at its end) | 0.30 | 0.24 | 0.20 | 0.20 | 0.32 | 0.23 | 0.39 | 0.45 | 0.45 |
| mean league game (ticks) | 1,294 | 1,284 | 1,288 | 1,275 | 1,291 | 1,448 | 1,585 | 1,742 | 1,745 |

These windows compare the games dealt against the target at the window's end, so they
overstate the gap while the targets are moving. The early windows' 0.2 to 0.3 is partly
that. Each window holds about 3,000 games, so its sampling noise is about 0.02. The 0.45 is
systematic: it is not the noise of one update's 288 games. The per-update W&B series shows
dealt shares on the top members jumping between 0 and large values. For example, update 95
dealt snapshot1 0.00 against a target of 0.29, and update 92 dealt it 0.07 against 0.43.
These are the updates when a member's slot has just closed. The member holds more rows
than its new capacity, so it takes no new games until they drain, and against long games
that takes 1 to 2 updates.

## 2. Is it the capacity cap? Demand against capacity at the end

| | q L rule (level 1 today) | rows by length (q L T_m / sum q T) |
|---|---|---|
| ema | 323 rows, 5 slots | 340, 5 |
| snapshot1 | 295, 5 | 288, 5 |
| snapshot9 | 176, 3 | 274, 4 |
| the other 9 network members | 1 slot each | 1 each |
| **slots wanted** | **22** | **23** |
| slots available (S - reserve) | 17 | 17 |

Total row demand is L = 1,024, below S·C = 1,296. The members that need a slot ask for
22 to 23 slots, and only 17 exist. The one-slot minimum costs 9 × 72 = 648 rows of
capacity for about 70 rows of floor-member demand. Level 1 gives the 5 spares to the most
short members (pool.py:534-548), so the EMA and snapshot1 get 3 to 4 slots each and
snapshot9 gets 1 or 2.

Checked and found correct:
- **Dealing** (`member_draws`, pool.py:922-945): it draws over members with a free row,
  accepts within free rows, draws a second time, and sends the remainder to scripted
  members.
- **Routing** (`member_routes`, pool.py:948; `league_networks`, rollout.py:447-543): item 29
  changed only how weights are stacked and called. The diff of pool.py from c265458e
  (item 24's simulation) to HEAD changes no dealing, level 1 or routing logic. prepare's
  guard (no slot holds more than W rows) never fired in arm 4.
- **share_distance** (pool.py:779): the checkpoint windows reproduce it independently.
- `unhoused` stayed at 0 and no rows were orphaned.

## 3. Item 24's simulator with arm 4's targets (simulate.py)

The replay uses arm 4's logged per-update targets and win rates, at 2,048 envs and
512-tick segments, with the run's snapshot schedule and retention. I report the last 40
updates, which is when the targets are concentrated.

| game lengths | TV per update | 10-update windows | sampling noise alone |
|---|---|---|---|
| equal (item 24's: 300 to 2,160 ticks, 5% tail to 3,934) | 0.27 | 0.23 | 0.06 |
| tied to the opponent: T(p) = 1,100 + 4,000 (1 - p), uniform on [0.3 T, 1.7 T] | 0.42 | 0.38 | 0.07 |
| arm 4 (logged, checkpoint windows) | 0.45 (last update) | 0.45 | - |

With seeds 0 and 1 the results agree to within 0.01. The simulator reproduces most of the
0.45. My length model is rough: it gives snapshot9 about 2,460 ticks, where the
checkpoints measured 4,618, which plausibly accounts for the remaining 0.07. Item 24's 0.06
came from its own targets: synthetic win rates, snapshots at 0.5 to 0.9 and an EMA at 0.5,
with no member above about 0.2 and no tie between game length and opponent.

## 4. What would bring it down (simulated, opponent lengths, mean of seeds 0 and 1, 10-update windows / per update)

| spares | capacity factor 1.25 | 1.5 | 2.0 |
|---|---|---|---|
| 4 (today) | 0.38 / 0.42 | 0.28 / 0.34 | 0.12 / 0.20 |
| 8 | 0.27 / 0.34 | 0.17 / 0.25 | **0.08 / 0.16** |
| 16 | 0.17 / 0.25 | 0.10 / 0.22 | 0.09 / 0.21 |
| 32 | 0.11 / 0.24 | 0.11 / 0.25 | 0.10 / 0.23 |

- **More spares at the same capacity factor.** These no longer cost extra network calls.
  Since item 29 all S slots run in one batched call of S × C rows (rollout.py:476), and
  S × C stays at about 1.25 L whatever S is (pool.py:675). C shrinks instead: 59, 43 and
  28 rows at 8, 16 and 32 spares. Each floor member's slot then wastes less, and the top
  members get finer steps. The cost is S stacked weight copies per segment, plus a vmap
  over more, smaller slots, which I have not measured on a GPU. At 32 spares the windows
  reach 0.11, but the per-update TV stays at 0.24 because the allocation churns more as C
  shrinks.
- **A larger capacity factor.** This costs rows: the league's network call runs on cf × L
  rows. Item 29 measured the league's network moves at 9.8 ms of a 29 ms RL tick at the
  cap (laptop 4070, perf-29.md). Going from 1.25 to 2.0 is +60% league rows, about +6 ms a
  tick or about +3 s an update on that GPU. Against arm 4's update (14 s collect + 99 s
  learn on its box) that is roughly +2 to 3% wall time. This is an estimate, not a
  measurement.
- **Best simulated point: 8 spares with capacity factor 2.0.** It gives 0.08 over windows
  and 0.16 per update, with C = 94 and 2.02 L rows.
- **Length-aware level 1**, which sizes slots by q L T_m / sum q T. This would need
  per-member game-length tallies. It makes no difference while the spares bind (4 or 8
  spares, within ±0.02), and helps a little only with slack (16 to 32 spares, or cf 1.5 to
  2: about -0.01 to -0.02 over windows, up to -0.04 per update). It is not worth adding on
  its own.
- **Hysteresis**: keep a slot while the member would still fill more than half of it.
  This gives at most -0.03 (at 4 spares 0.35 against 0.38; at 8 spares with cf 2.0, 0.076
  against 0.078). It is not a lever.
- **The PFSP floor and sharpness** I did not simulate; they change the target, not the
  delivery. A flatter target (a higher floor, or (1 - p) in place of (1 - p)^2) asks
  less of the hard members, so the same slots come closer to it. Whether that is wanted
  is a training question, not a delivery one.
- **Per-update share_distance has a floor of about 0.15 to 0.2** in every configuration,
  against 0.07 of sampling noise. Targets move between updates (decayed tallies of about
  100 games, and a new snapshot joining at an unplayed 0.5), and slots follow them a
  segment at a time. A 10-update window is the better health reading.

The defaults are unchanged (config.py:327-328), as asked.
