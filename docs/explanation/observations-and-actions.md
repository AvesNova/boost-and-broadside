---
covers: [lean/contract.py, lean/game/core.py]
reviewed: 2026-12-21
---

# Observations and actions

What an agent can do and what it can see. Both are fixed in `lean/contract.py`, so the
scripted opponent, the model, the trainer and the evaluation agree on them. The
observation is built by `lean.game.observe` in `lean/game/core.py`.

## Actions

Each ship chooses three things on every tick: a stick index, a power index and whether to
fire.

<!-- generated: action-layout -->

The stick index picks a turn level and a side
([Flight, guns and sight](flight-guns-sight.md#flight)). Power is coast, dive or climb.
The game takes the three indices as one `(E, N, 3)` tensor. A network chooses one joint
index per ship from a single categorical, and `lean.contract.split_joint` turns it into the
three indices.

<!-- runnable -->
```python
import torch

from lean.contract import JOINT, join_action, split_joint

joint = torch.arange(JOINT)
action = split_joint(joint)
assert torch.equal(join_action(action), joint)
print(action[:4].tolist())
```

An action takes effect one tick late: the game applies the pending action and stores the
new one ([The game: state and tick](game-tick.md#the-one-tick-action-delay)). The
observation carries the pending action of the viewer's own living ships as a joint index,
and `lean.contract.NO_PENDING` for every other row. An enemy's pending action is not
observable.

## One team's view

`lean.game.observe` takes a state and a team and returns that team's `lean.contract.Obs`.
Both teams are observed by the same function, and every slot has a row whoever owns it.

<!-- generated: observation-fields -->

Three masks say what a row is for.

- `key_mask`: the row exists and is alive in this view, so the model may attend to it.
- `own`: the row is one of the viewer's living ships. These are the rows the agent
  controls, and the rows the trainer values and trains.
- `visible`: the row is seen on this tick. Own rows always are.

## A ship's row

`Obs.ship` has `lean.contract.SHIP_SCALARS` scaled scalars, then
`lean.contract.SHIP_FLAGS` flags, then a one-hot of the ship type. The docstring of
`lean.game.observe` lists every column. In groups:

- motion: velocity and speed over the map, the nose rate, the angle of attack;
- condition: the store and the shield as fractions of their full values, the shield's
  recharge wait, the gun's cooldown, the share of the ship's bullet slots that hold a real
  bullet in flight;
- place: the signed distance inside the zone's edge and the outward direction from the
  zone's centre, the heading, the medium at the ship and its gradient;
- company: how many allies and enemies are within each radius of
  `lean.game.core.LOCAL_RADII` (`lean.game.core.local_counts`);
- flags: same team as the viewer, alive, exists, fired on the last tick.

Three choices shape the row.

**Position is not a feature.** `Obs.pos` and `Obs.heading` carry it apart from the row,
because the model uses them for its position code and its rotary angles
([The model](model.md)).

**Motion is over the map.** The state holds proper speeds. The observation divides by the
refractive index, so a field that slows a ship shows as a slower ship.

**Each scalar has a fixed scale**, the same for every ship type. A quantity with a wide
range goes through `lean.contract.symlog`; one with a narrow range is divided by its scale.
The scales are module constants beside `lean.game.observe`, such as
`lean.game.core.SPEED_SCALE`.

A slot that does not exist has a row of zeros.

## Under fog

With `GameConfig.fog` the observation is built from `lean.game.core.team_view` only: the
viewer's ships as they are, every enemy as the team last saw it
([Flight, guns and sight](flight-guns-sight.md#fog-and-sight)). So:

- an enemy row holds its values at its last sighting, and its position is the last-seen
  position;
- `visible` is false for an enemy not seen on this tick, and `since_seen` holds the
  symlog of the seconds since it was;
- an enemy counts as alive until it is seen dead. `key_mask` leaves out an enemy that was
  never seen or was seen dead, and a never-seen row is zeros;
- the local counts count only the rows the team sees now.

With fog off every row is current and visible.

## The game token's row

`Obs.globals` is one row per environment: the facts that belong to no ship.

<!-- generated: global-columns -->

The zone appears twice, as it is now and as it will be at the end of its one stage
(`lean.game.core.zone_stage_end`), with the time left until then.

The two alive counts are fractions of each team's size under the default
`GameConfig.count_encoding`, which keeps them in range at every team size. The enemy
count is the enemies not seen dead. The last column is the log of the ratio of the two
counts and is the same under both encodings.

## Fields

`Obs.field` has one row per field slot: the field's radius and its level as the log of
the index. `Obs.field_pos` is its centre. `Obs.field_mask` marks the slots in use in this
episode; the others are zero and the model does not attend to them.

The field entries never change within an episode
(`lean.contract.EPISODE_CONSTANT`), so the trainer's rollout store keeps them once per
deal instead of once per tick.
