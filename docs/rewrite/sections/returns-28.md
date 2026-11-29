# Item 28: one discount and one GAE lambda for every reward level

Queue item 28, 2026-11-29. Branch `returns-28`. Phase 1 (this page up to "Phase 2") is
measurement and design, on the CPU; phase 2 builds it after item 27 merges.

## The decision (author, 2026-11-29)

Every reward level gets the same discount, gamma = 0.9997, and the same GAE lambda = 0.97.
Until now `LearnConfig` had per-level discounts (0.982, 0.990, 0.995, 0.999, 0.9997) and
lambdas (0.81, 0.90, 0.95, 0.97, 0.97) for damage, kill_death, objective_progress, objective
and outcome (v2's, `v2 src/bnb/learn/ppo.py:172-173`). The value coefficient goes from 0.05
to 0.1 (author, same day).

The author's reasoning:

- gamma defines the objective. A 1.9 s horizon on damage (1 / (1 - 0.982) = 56 ticks) made
  the damage term myopic: it asked "how much damage in the next two seconds", not "how much
  in the rest of the game".
- The value is the long-run expected return, and the advantage is how much an action changed
  it, so every level should ask the same long-run question.
- lambda remains the bias-variance lever.
- The separate value heads per level stay, as in the Hybrid Reward Architecture (van Seijen
  et al. 2017, "Hybrid Reward Architecture for Reinforcement Learning", NeurIPS), where every
  head shares the one discount of the task.

A supporting point (mine): potential-based shaping leaves the optimal policy unchanged only
when the shaping term uses the objective's own discount, F = gamma Phi(s') - Phi(s) (Ng,
Harada and Russell 1999). Damage and kills are, approximately, shaping of the outcome by the
material balance (section 2). Under a shorter discount they are a different objective; under
the outcome's discount they are close to a re-expression of it.

The effective GAE horizons, 1 / (1 - gamma lambda):

| Level | Old gamma, lambda | Old gamma lambda horizon | New gamma lambda horizon |
|---|---|---|---|
| damage | 0.982, 0.81 | 4.9 ticks (0.16 s) | 33 ticks (1.1 s) |
| kill_death | 0.990, 0.90 | 9.2 ticks (0.31 s) | 33 ticks |
| outcome | 0.9997, 0.97 | 33 ticks | 33 ticks |

The discount horizon goes from 56 / 100 ticks to 3,333 ticks (111 s) on damage and
kill_death; the longest game is 3,934 ticks (item 13), so every level now sees nearly the
whole game (an event at the longest game's distance keeps 0.9997^3,934 = 0.31 of its size).
