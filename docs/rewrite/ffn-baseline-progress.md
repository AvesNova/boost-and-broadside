# FFN baseline progress

Milestone notes for the feed-forward baselines (FFN 2x256, SimBa), 2026-12-16.

## 1. Model (2026-12-16)

- Tried: `ModelConfig.kind` ("attention" default, "ffn", "simba") with `slot_enemies` 8,
  `slot_friends` 7, `slot_fields` 4; `lean/model/feedforward.py` builds each ship row's
  ego-centric input (838 wide at the defaults) from the same Obs and runs one MLP per ship.
  The attention trunk moved into `Policy._attention_trunk` unchanged; the heads are shared.
- Worked: default model still 2,216,585 parameters; FFN 2x256 893,257; SimBa width 286 x 2
  blocks 2,219,707 (+0.14%; 384 x 2 would be 3,529,673). No carry blocks (as temporal False).
  CPU tests: shapes at 1v1 to 20v20 and with no fields, step = sequence, slot order and
  masks, rotation/translation invariance on a real fogged view, no flow from a ship outside
  the slots, packed games, the league's vmap call, a training step.
- Didn't: no running observation normalisation for SimBa (inputs are fixed-scaled; a
  running-statistics buffer would be mutable state in static compiled graphs and in league
  weights).
- Next: CPU BC+RL smoke per kind, eval loading, settings map, run codes, queue.
