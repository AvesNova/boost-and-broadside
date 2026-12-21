---
covers: [lean/game/core.py, lean/game/card.py, lean/game/tuning.py]
reviewed: 2026-12-21
---

# Flight, guns and sight

The physics that one tick calls: how a ship flies, what the fields do, how a bullet hits
and what a team can see. The order of the calls is in
[The game: state and tick](game-tick.md).

## The ship card

A ship type is one row of the card: lift, drag, engine, shield, gun and sight reaches. The
card is not stored. `lean.game.card.CARD`{.nolink} is derived on first use by
`lean.game.tuning.load_card` from a reference aircraft and a table of design inputs
(`lean.game.tuning.DESIGN_INPUTS`), and cached on disk under a hash of those inputs and of
the flight model's source. A change to the physics therefore re-solves the row by itself.
Units are metres, seconds and radians at the game's time, which runs at
`lean.game.tuning.TIME_FACTOR` times real time.

<!-- generated: ship-card -->

`lean.game.core.ship_card` turns the card into the run's `Constants`, adding what the
game solves from it with its own flight functions: the stall, corner and cruise speeds, the
best sustained turn, the store's size, the gun range. The scripted opponent reads these, so
it is told the ship's characteristics and does not guess them.

## Flight

A ship is a point mass in the plane with a nose direction, a speed, an angle of attack, a
nose rate and an energy store. `lean.game.core.flight_tick` advances it by half a kick, a
drift and half a kick: the kick changes speed, angle of attack, nose rate and store at a
fixed position, the drift moves the ship.

The pilot's flight controls are the stick and the power. The stick picks a turn level and
a side:

<!-- generated: stick-levels -->

Power is coast, dive or climb. The rules, from `lean.game.core._setting`{.nolink}:

- **Weight is always on the wing.** The lift budget is the wing's maximum lift against the
  g limit. It goes first to holding the ship up, then to the turn, and a climb gets what is
  left.
- **A stick level is a share of that budget.** Max asks for all of it. Sustain asks for the
  share that holds energy at the current speed, read from a table over speed. Snap is Max
  at and above corner speed; below it, Snap pulls the angle of attack past the stall.
- **The engine drives speed only.** It never feeds the store.
- **Dive and climb trade store for speed.** Dive spends store to gain speed, climb puts
  speed into the store, at equal and opposite rates. The store holds
  `GameConfig.store_loops` vertical loops at corner speed, and the trade fades out
  smoothly near an empty or a full store.
- **Past the stall** (`GameConfig.post_stall`) the lift falls and a post-stall drag is
  added.

The nose lags the stick. The angle of attack follows a damped spring toward the commanded
angle, softer for the lower stick levels on the way out and at full strength on the way
back (`lean.game.card.NOSE_STIFFNESS`).

[Lessons: the game and its physics](../lessons/game-and-scripted.md#the-game-and-its-physics)
records why the flight model has this shape.

## Fields

Each environment has circular fields that act as a refractive medium.
`lean.game.core.medium` returns the log of the index `n` and its gradient at any point.
Speeds in the state are proper speeds, and the speed over the map is the proper speed
divided by `n` (`lean.game.core.world_velocity`). So a field with a high index slows ships
and bullets, one with a low index speeds them up, and both bend a path toward the higher
index.

`lean.game.core.draw_fields` draws the fields at every deal: a count between
`GameConfig.field_count_minimum` and `GameConfig.field_count`, in point-symmetric pairs
with one at the centre for an odd count.

## Guns and hits

A bullet starts at its ship with the ship's velocity plus the muzzle speed along the nose
and a random spread (`lean.game.core.launch_velocity`, `lean.game.draw_noise`). It
slows by a drag law as it flies and bends in a field as a ship does
(`lean.game.core.bullet_motion`).

The hit test is swept: in the frame of the bullet relative to the ship, both moves are
straight lines over the tick, and a contact is a closest approach inside the hit radius.
A bullet can touch any living ship but its owner, a team-mate included. When there are
more ship slots than `GameConfig.near_targets`, each bullet is tested only against the
ships it passes closest to.

Around every ship is an invisible deflector circle (`GameConfig.deflector`). A bullet whose
path crosses it inward is turned away from the ship's centre and keeps its speed
(`lean.game.core.circle_entry`, `lean.game.core.circle_turn`).

`lean.game.core.hit_damage` is the hit model. A real bullet's damage is a product: the
shooter's hit damage; a kinetic factor that falls as the bullet slows;
closeness (`lean.game.core.graze`), full inside the core radius and zero at the hit
radius; and the nose armour (`lean.game.core.aspect_factor`), which is zero for a bullet
that arrives from ahead inside the inner nose angle and one beyond the outer angle. The
scripted opponent calls the same function, so a change to the hit model reaches its gun
too.

Ships also collide. `lean.game.core.collisions` scores a pair once, on the tick they first
touch. Each ship takes damage that grows with the closing speed and with its own blame,
which is highest when it flew nose-first into the other.

## Fog and sight

With `GameConfig.fog` a team sees an enemy only while one of its living ships has it in
sight (`lean.game.core.sight_pairs`).

- **The sight egg.** An observer sees inside an egg in its own frame: an ellipse reaching
  `vision_ahead` along the nose and `vision_side` across, with `vision_behind` for the
  rear half.
- **Tracking.** With `GameConfig.fog_tracking`, an enemy that was visible on the tick
  before stays visible while it is inside a circle of the observer's longest reach.
- **Cover.** The core of a field blocks a line of sight
  (`lean.game.core.field_blocks`).
- **Reveals.** A ship that fires, is hit by a real bullet or collides is visible to the
  enemy for that tick.

`lean.game.core.perceive` runs at the end of each tick. For a visible ship it records the
ship's row as it is now in `State.seen`; for a hidden one it keeps the last record and
counts the ticks since. `lean.game.core.team_view` then gives a team its own ships as they
are and every enemy as last seen. The observation is built from that view alone, so
nothing in it depends on what the team cannot see. Bullets are never perceived.

## The shared rule constants

The numbers every ship type shares:

<!-- generated: rule-constants -->
