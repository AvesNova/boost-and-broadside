---
covers: [src/bnb/learn/pool.py, src/bnb/learn/rollout.py, src/bnb/learn/weights.py]
reviewed: 2026-12-23 01:17
---

# The league

In reinforcement learning the live policy does not only play itself. The share of its
games that is not self-play (`LearnConfig.self_play_share`) is against a league: a pool of
fixed and slowly moving opponents, sampled so that the ones it loses to come up more often.
The pool is `bnb.learn.League` in `src/bnb/learn/pool.py`; the rollout's side of it is in
`src/bnb/learn/rollout.py`.
[Learning](learning.md) has the rest of the trainer.

## The members

Members have fixed indices in the pool.

| Member | What plays | Present |
|---|---|---|
| the yardstick | the scripted opponent at its defaults | always |
| the EMA | the moving average of the live weights | from the start of RL |
| the uniform average | the plain mean of the live weights | once it holds an update |
| snapshots | the live weights frozen at a step | from that step until retention drops them |
| personas | the scripted opponent at named parameter points (`LearnConfig.league_personas`) | from the start of RL |

Scripted members and networks are sampled alike. The two averages are moving players:
after every update each slot that holds an average takes its new weights
(`League.after_update`).

## Who is drawn

The league keeps the live policy's record against each member as decaying tallies of
games, wins and draws (`League.record`). Each finished game first decays its member's
tallies by `LearnConfig.league_decay`, then adds itself. The win rate counts a draw as
half a win, and a member not yet played reads as one half (`League.win_rates`).

The target shares are prioritised fictitious self-play (`bnb.learn.pool.pfsp`). With `p`
the win rate against a member, its weight is `(1 - p)` squared, normalised over the
members present. A share `LearnConfig.league_floor` of the draws is uniform over the
members instead, so a member the policy always beats is still met.

Each game draws its member when it starts, inside the tick, with no read back to the host
(`League.draw`). So the shares follow the tallies game by game.

<!-- generated: league-settings -->

## Snapshots

After an update the live weights join the pool as a snapshot when the schedule has one due
(`bnb.learn.pool.SnapshotSchedule`): at each step of `LearnConfig.league_snapshot_steps`,
then at a fixed period. Retention (`bnb.learn.pool.retained`) keeps the newest
`LearnConfig.recent_snapshots`, and of the older ones the snapshot nearest each age of a
power of two snapshots back, up to `LearnConfig.snapshot_members` in all. The pool
therefore holds a dense recent history and a thinning older one.

A game in progress against a member that retention drops finishes without being tallied
(`bnb.learn.pool.RETIRED`).

## Slots: every member resident

A scripted member needs no network. All scripted members play through the one scripted
call over the league environments, each row with its member's parameters
(`League.persona_table`).

Network members live in a fixed number of network slots. A slot holds a copy of one
member's weights on the device and plays a fixed number of rows. Both numbers are set for
the run, so the shapes never change and the league's graph compiles once. Loading a member
into a slot is a copy of weights, which are graph inputs, and never a compile.

Two levels keep the slots matched to the draws.

- **Level 1, on the host** (`League.allocate`): at the start of RL, after every update and
  at every segment's start. Every present network member holds at least one slot. The
  other slots go to the members whose target share needs more rows than they hold. A
  member with more slots than it needs closes the surplus; a closing slot takes no new
  games and is freed once empty.
- **Level 2, in the tick** (`bnb.learn.pool.member_draws`,
  `bnb.learn.pool.member_routes`): a game draws its member by the target shares among the
  members with a free row. A member at its capacity is skipped, and the excess spreads
  over the others. Scripted members never fill. Then each member's games are packed into
  its slots in order.

The recurrent carry belongs to the environment, not the slot, so a game that moves between
two slots of one member is unchanged.

## One batched call

On each tick every network slot runs on its own rows in one call
(`bnb.learn.rollout.league_networks`). The slots' weights are stacked once per segment
(`League.prepare`), and `torch.func.vmap` maps the weightless template over the stack.
Each league environment that plays a network takes one row of its slot and reads its
action and carry back. The others keep the scripted call's action.

## What the league feeds back

- **The teacher gate.** `League.yardstick_win_rate` is the live policy's share of wins in
  its decided games against the yardstick. Together with the count of such games it
  decides when the teacher term switches off ([Learning](learning.md#the-loss)).
- **Checkpoints.** A checkpoint holds the league's state. A snapshot's weights are written
  to the run's directory once and the checkpoint names them.

## Variations

`League.fix` replaces the pool with one frozen network, for training an exploiter against
a target (`bnb.exploit`). `LearnConfig.lopsided_splits` adds games with unequal team
sizes whose handicap follows the win rate. Both are off by default.
[Lessons: the league](../lessons/model-and-training.md#the-league) records what the
league replaced.
