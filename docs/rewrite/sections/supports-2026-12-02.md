# Value supports re-measured, 2026-12-02

CPU only, branch supports-remeasure. Nothing in core changed.

## Method

The supports (`LearnConfig.value_low`, `value_high`, `value_knee`) were measured in queue item 28
(docs/rewrite/sections/returns-28.md). This re-measure reuses that collection script
(`returns-28/collect.py`) on the current core (8e2504eb, after bump 41: deal reveal, hit test
along the bullet path): the default `ScriptedConfig()` on both teams, the training game
(`GameConfig(training_spawn=True)`), the learner's rewards at `LearnConfig()`'s weights.
`supports-2026-12-02/analyse.py` turns them into discounted Monte Carlo returns (value 0,
lambda 1, discount 0.9997, `generalised_advantages`) of every ship alive at a tick's start in
episodes that ended inside the run (the perfect critic's target). Symlog applies only through
the bins, so percentiles are in return units; "outside" counts returns beyond the measured range
(`value_low` / `value_high`) and beyond the outermost bin centres (range plus 3 buffer columns).

| size | environments x ticks | episodes | ship-tick rows |
|---|---|---|---|
| 1v1 | 256 x 6,000 | 1,104 | 2.63M |
| 4v4 | 128 x 7,000 | 703 | 4.60M |
| 16v16 | 24 x 6,000 | 96 | 2.08M |
| 64v64 | 6 x 5,000 | 15 | 1.09M |

Not measured: a trained net (CPU rollout of the checkpoint was not run; the scripted agent is the
same source as item 28's), and bootstrapped lambda-returns (a converged critic stays inside the
Monte Carlo range). 16v16 and 64v64 have few episodes, so their tails are rough (rows within an
episode are correlated).

## Results

Current support: damage +-5.1 (knee 0.067), kill_death +-10 (knee 0.82), outcome +-10 (linear).
Outermost centres: +-8.16, +-13.44, +-11.07.

| head | size | min | 0.1% | 1% | 99% | 99.9% | max | outside range | outside centres |
|---|---|---|---|---|---|---|---|---|---|
| damage | 1v1 | -2.73 | -2.65 | -2.46 | 2.46 | 2.65 | 2.73 | 0 | 0 |
| damage | 4v4 | -4.80 | -2.69 | -2.40 | 3.03 | 4.70 | 5.83 | 0.04% | 0 |
| damage | 16v16 | -4.09 | -2.72 | -2.33 | 3.46 | 5.22 | 7.29 | 0.12% | 0 |
| damage | 64v64 | -3.47 | -2.96 | -2.35 | 3.16 | 5.86 | 6.71 | 0.24% | 0 |
| kill_death | 1v1 | -2.67 | -2.67 | -2.65 | 2.65 | 2.67 | 2.67 | 0 | 0 |
| kill_death | 4v4 | -5.54 | -3.84 | -2.69 | 5.58 | 7.38 | 13.31 | 0.014% | 0 |
| kill_death | 16v16 | -5.48 | -3.99 | -2.93 | 6.42 | 8.63 | 13.02 | 0.05% | 0 |
| kill_death | 64v64 | -5.11 | -4.28 | -3.30 | 6.85 | 9.15 | 11.40 | 0.015% | 0 |
| outcome | 1v1 | -10.00 | -9.99 | -9.93 | 9.93 | 9.99 | 10.00 | 0 | 0 |
| outcome | 4v4 | -10.00 | -9.98 | -9.82 | 9.93 | 9.99 | 10.00 | 0 | 0 |
| outcome | 16v16 | -10.00 | -9.94 | -9.55 | 9.87 | 9.99 | 10.00 | 0 | 0 |
| outcome | 64v64 | -10.00 | -9.80 | -9.12 | 9.81 | 9.98 | 10.00 | 0 | 0 |

Full percentiles: `supports-2026-12-02/out.json`.

## Reading

- No return falls beyond the outermost bin centres at any size; the share beyond the measured
  range is at most 0.24% (damage, 64v64), under the 1% `range_clamped_warning`.
- Against item 28's numbers the 4v4 and 16v16 tails agree (damage 0.1% / 99.9%: -2.67 / 4.99 and
  -2.73 / 5.00 then; -2.69 / 4.70 and -2.72 / 5.22 now; kill_death -3.69 / 7.79 and -3.98 / 9.93
  then; -3.84 / 7.38 and -3.99 / 8.63 now). The game version bump did not move the supports.
- Damage's 99.9% grows with team size (2.65, 4.70, 5.22, 5.86), staying inside 5.1 except at
  16v16 and 64v64 by 0.1 to 0.2% of rows; kill_death's grows (2.67, 7.38, 8.63, 9.15), inside 10.
- A range warning in the 16v16 run can therefore come from the training targets (bootstrapped
  returns of a net that is not the scripted agent, or a trained net that finishes fights faster
  and stacks more events) and not from the scripted agent's returns.

## Proposal (the author decides)

The supports are fine for the scripted agent at 1v1 to 64v64. If the 16v16 and 64v64 warnings
persist, the only head near its bound is damage: a range of +-6.0 (knee unchanged) would put 99.9%
of all four sizes inside. kill_death +-10 and outcome +-10 stay. Changing a range changes the
bins, so the recorded prior (lean/model/priors) would need re-measuring with it, and old
checkpoints would not load.
