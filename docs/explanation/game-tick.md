---
covers: [lean/game/core.py, lean/contract.py]
reviewed: 2026-12-21
---

# The game: state and tick

Two teams of ships fight until one team has no ship left. The whole game is pure
functions of tensors in `lean/game/core.py`: a deal (`lean.game.deal`), one tick
(`lean.game.step`) and one team's observation (`lean.game.observe`). There is no Python
loop over ships or bullets, so one call advances every environment of a batch.
[Flight, guns and sight](flight-guns-sight.md) covers the physics the tick calls.

## The state

`lean.contract.State` packs every quantity that changes in an episode into blocks.
Each block is one tensor with the columns on the second axis, and every column reads by
name as a view: `state.x`{.plain} is `(E, N)` and `state.bullet_x`{.plain} is
`(E, N, K)`. The packing is for the operations that touch every column of a block at
once, such as holding a dead ship's row or swapping in a fresh deal: each is one select
per block.

<!-- generated: state-columns -->

Beside the blocks the state holds:

<!-- generated: state-fields -->

A ship has one `energy` number, the store. The tick spends it on dives and on shots fired
near stall speed, and fills it on climbs. Damage never comes out of it: damage goes to the
`shield`. The column's note in the table above calls the store health as well; the tick
does not use it that way.

## The one-tick action delay

The tick does not apply the action it is given. It applies `State.pending`, the action
chosen on the tick before, and stores the new action as the next pending one. A fresh deal
starts every ship with the neutral action: straight, coast, no fire. The delay holds for
every agent, scripted or network. An agent can see its own pending action
(`Obs.pending`), never an enemy's.

## What one tick does

The order below is the body of `lean.game.step`, top to bottom.

1. **Fire** (`lean.game.core._fire`{.nolink}). A living ship with the trigger held and the
   gun ready fires a real bullet. Every ship slot, alive or dead, writes one bullet into its
   ring: real if it fired, a ghost if not.
2. **Flight** (`lean.game.core._fly`{.nolink}). Every slot is flown by
   `lean.game.core.flight_tick` with its pending stick and power. A firing ship pays for
   the shot on this tick: its thrust is cut, or near stall speed its store is charged.
3. **Bullet motion** (`lean.game.core._move_bullets`{.nolink}). Every bullet moves, whatever
   its state.
4. **The hit test** (`lean.game.core._hit_test`{.nolink}). A swept test between each
   bullet's move and each ship's move over the tick finds each bullet's first contact.
   The deflector's turn is found here too.
5. **Bullet damage** (`lean.game.core._damage`{.nolink}), then the deflected bullets take
   their turned direction (`lean.game.core._deflect`{.nolink}).
6. **Boundary damage** (`lean.game.core._boundary_damage`{.nolink}) from the ships' new
   positions and the zone at the tick's end.
7. **Collisions** (`lean.game.core.collisions`) between every pair of living ships.
8. **Shields** (`lean.game.core._shields`{.nolink}). Bullet, boundary and collision damage
   are summed and taken from the shield. This is where ships die.
9. **The end check** (`lean.game.core._end_check`{.nolink}).
10. **Bullet bookkeeping** (`lean.game.core._bullet_ends`{.nolink}). A bullet that touched
    a ship becomes `CONTACTED`, and each bullet reports its outcome once.
11. **One select** keeps the whole ship row of every slot that was not alive at the tick's
    start, so a dead ship's row never changes.
12. **Sight** (`lean.game.core.perceive`), with fog on, records which ships each team
    sees after the tick.

A ship that dies on a tick was alive at its start, so it still flew and could fire on it.

## The bullet ring

Each ship owns a ring of `lean.contract.BULLET_SLOTS` bullet slots. On tick `t` it writes
slot `t` modulo the ring's size, which overwrites the bullet written one ring earlier. So
every bullet lives exactly that many ticks, and the ring is the bullets' clock: no bullet
carries an age. The ship card's `bullet_life` must round to the ring's length, and
`lean.game.core.ship_card` refuses a card where it does not.

A bullet is a ghost, real or contacted (`State.bullet_state`). A ghost is written on every
tick a ship does not fire. It flies and is tested for contact like a real bullet, and it
does no damage. Ghosts exist to label the model's hit head: every tick of every ship
gets an answer to "would a shot now have hit?". A bullet that touches a ship becomes
contacted and flies on with no further contact. `StepOut.shot_outcome` reports each
bullet once, at its first contact or on its last tick as a miss. The slots of a fresh deal
start contacted, so they never report.
[Lessons: the game and its physics](../lessons/game-and-scripted.md#the-game-and-its-physics)
has the history of this choice.

## Shields and death

`lean.game.core._shields`{.nolink} takes the tick's damage from the shield and clamps it
at zero. A ship that is hurt while its shield is already at zero dies. So the hit that
empties a shield does not kill; the next one does.

A shield recharges only on a tick with no damage while the ship is quiet: stick straight,
power on coast, trigger released. Being hurt or not quiet restarts a wait, and the recharge
starts when the wait has run out.

## The zone and the end

The zone is a circle centred on the map whose radius is a function of the tick alone
(`lean.game.core.zone_circle`). It shrinks linearly from `GameConfig.arena_radius` at
`GameConfig.zone_shrink_speed` and stops at minus `GameConfig.boundary_ramp_width`.
Outside the zone a ship takes boundary damage that rises over the ramp width to
`lean.game.card.BOUNDARY_MAX_DAMAGE` per second. Once the radius reaches its floor, every
point of the map is at full depth.

A game ends only by a wipe: the team with ships left wins, and both teams wiped on one
tick is a draw. There is no clock in play. The zone guarantees an end instead, because a
ship under full boundary damage never recharges. `lean.game.core.longest_game_ticks`
derives the bound from the config and the card. `GameConfig.clock_ticks` ends games as
draws at a tick count; it is for short test games.

## What a tick reports

`lean.game.step` returns the next state and a `lean.contract.StepOut`, the record of what
happened on the tick.

<!-- generated: step-outputs -->

## Deals

`lean.game.deal` builds fresh states: team 0 in the first slots, team 1 after it, the
rest not existing. `GameConfig.spawn` picks the spawn rule. Under `"mixed"` every ship is
uniform over a disc with a uniform heading. Under `"sides"` each team is on its own half
of a random axis, noses toward the other side.

With `GameConfig.training_spawn` each ship starts at a random speed, store and shield,
except in a share of environments that take the standard spawn. The trainer turns it on;
evaluation and the viewer use the standard spawn.

The settings and their defaults:

<!-- generated: game-config -->
