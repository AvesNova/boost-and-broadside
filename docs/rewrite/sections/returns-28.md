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

## 1. How it was measured

`returns-28/collect.py`: the default scripted agent `ScriptedConfig()` on both teams (persona
spread 0, `lean.learn.rollout.scripted_actions`), the training game
(`GameConfig(training_spawn=True)`: drawn fields, fog, the zone), finished games re-dealt, as
item 15 (`calibrate-15/calibrate.py`) but on the CPU (the GPU ran arm 3), so smaller. Per tick
it records the learner's own rewards (`reward_step` with `LearnConfig()`'s weights and
`damage_unit`) and the ships' alive, team and shield. `returns-28/analyse.py` does the rest
with the learner's code: a Monte Carlo return is `generalised_advantages` with value 0 and
lambda 1; advantages are `generalised_advantages` at the old per-level or the new discount
and lambda, with `fallen_team_values` for dead ships; the shares are `advantage_sums` /
`advantage_shares`. Rows: every ship alive at the tick's start (the rows that train), on
ticks of episodes that ended inside the run. Data: `data/returns-28/` (out of git; the
analysis numbers are in `returns-28/out.json`, the occupancy lines in `supports.txt`).

| Lineup | Environments x ticks | Episodes | Valued rows | CPU time |
|---|---|---|---|---|
| 4v4 (the recipe) | 256 x 7,000 | 1,235 | 9.39M | 31.5 min |
| 1v1 | 512 x 6,000 | 1,595 | 5.03M | 15 min |
| 16v16 | 48 x 6,000 | 186 | 4.08M | 22 min |

Check against item 15 (its GPU collection, the old discounts): this collection's 4v4 extremes
at the old discounts and current weights, damage -3.05 / 4.44 and kill_death -4.25 / 7.05,
against item 15's -2.97 / 4.15 and -4.80 / 8.19 (4.7x more rows there). The same picture.

## 2. Value supports

Monte Carlo returns, unit weight (damage per 100 points, kill_death per kill, outcome per
win), 0.1% / 1% / median / 99% / 99.9% (min, max):

| Level | Discount | 4v4 | 1v1 | 16v16 |
|---|---|---|---|---|
| damage | 0.982 (old) | -0.58 / -0.31 / 0 / 0.31 / 0.59 (-1.11, 1.62) | -0.52 / -0.23 / 0 / 0.23 / 0.52 | -0.61 / -0.35 / 0 / 0.34 / 0.60 (-1.02, 1.17) |
| damage | 0.9997 | -0.98 / -0.87 / 0 / 1.15 / 1.82 (-1.43, 3.05) | -0.96 / -0.88 / 0 / 0.88 / 0.96 (+-1.00) | -1.00 / -0.84 / 0 / 1.16 / 1.83 (-1.43, 3.03) |
| kill_death | 0.990 (old) | -0.99 / -0.87 / 0 / 0.80 / 1.12 (-1.50, 2.49) | -0.97 / -0.73 / 0 / 0.73 / 0.97 | -1.00 / -0.91 / 0.01 / 0.85 / 1.25 (-1.71, 3.11) |
| kill_death | 0.9997 | -1.38 / -1.00 / 0 / 2.17 / 2.92 (-1.89, 3.96) | -1.00 / -0.99 / 0 / 0.99 / 1.00 | -1.49 / -1.13 / -0.08 / 2.45 / 3.72 (-1.97, 5.00) |
| outcome | 0.9997 (both) | -1.00 / -0.98 / 0.64 / 0.99 / 1.00 | -1.00 / -0.99 / 0 / 0.99 / 1.00 | -0.99 / -0.95 / 0.64 / 0.99 / 1.00 |

Standard deviations, unit weight, 4v4: damage 0.088 -> 0.41, kill_death 0.25 -> 0.84, outcome
0.79. Under one discount a ship's damage and kill returns become its whole remaining game's
net damage and kills: in 1v1 the kill_death return is the outcome's (the only kill ends the
game) and the damage return is about +-1 (100 points: the loser's shield). The outcome's
median is +0.64 at 4v4 and 16v16 because the valued rows are living ships, and survivors are
more often on the winning side.

**Monte Carlo, not lambda-returns.** The training targets are bootstrapped lambda-returns
(G^lambda = A + V). For a converged critic V is the expected Monte Carlo return, and the
lambda-return is a weighted mix of n-step returns built from the same rewards and those
values, so it stays inside the Monte Carlo returns' range (an expectation of returns cannot
leave their range). An untrained critic's targets sit near its own mean (0 on a symmetric
support), inside it too. So the Monte Carlo range is the support's range.

**Rule.** As item 15's next-state columns: symmetric (an untrained, uniform critic reads 0),
+-the largest |0.1st| or |99.9th| percentile over the three team sizes, rounded out to two
significant figures; at most 0.1% per side lies beyond it, in the 3 buffer columns. 63 bins.

**Knees.** Item 15's event rule (one event's size x e^-3, "three discount horizons ahead")
assumed a horizon much shorter than a game. At 3,333 ticks the game bounds the discount
first: the least one event can weigh in any return is its size x 0.9997^3,934 = 0.307 (the
event at the longest game's distance). New rule: knee = one event's size x 0.307, so the bins
resolve one event's smallest contribution. Hit 8 points x 2.74 / 100 = 0.219 -> 0.067; kill
2.67 -> 0.82.

At the proposed weights (section 3; the supports scale with the weights):

| Level | Range (0.1% / 99.9%: 4v4; 1v1; 16v16) | Old -> new support | Knee old -> new |
|---|---|---|---|
| damage | -2.67 / 4.99; +-2.64; -2.73 / 5.00 | +-5.6 -> **+-5.1** | 0.0109 -> **0.067** |
| kill_death | -3.69 / 7.79; +-2.67; -3.98 / 9.93 | +-8.2 -> **+-10** | 0.141 -> **0.82** |
| outcome | -9.98 / 9.99; +-9.99; -9.94 / 9.99 | +-10 (unchanged) | linear |

Occupancy (analyse.py's rules from calibrate-15: each target to its nearest centre in bin
space; "99% in" = bins holding 99% of the mass; perplexity = effective bins; clamped =
beyond the outermost centres; `supports.txt` has every line):

| Level, knee | 4v4 | 1v1 | 16v16 |
|---|---|---|---|
| damage, 0.0109 (e^-3 rule) | 48 bins, largest 6.4%, perplexity 36.9 | 42, 5.5%, 32.6 | 49, 6.7%, 38.5 |
| **damage, 0.067** | **50, 6.8%, 43.5** | **46, 4.0%, 40.1** | **50, 7.2%, 44.4** |
| damage, 0.219 (one event) | 47, 7.4%, 44.6 | 45, 3.2%, 42.8 | 48, 7.9%, 44.4 |
| kill_death, 0.133 (e^-3 rule) | 46, 18.3%, 28.1 | 14, 16.2%, 10.7 | 47, 13.7%, 33.3 |
| **kill_death, 0.82** | **41, 15.3%, 29.5** | **16, 12.5%, 13.1** | **44, 11.8%, 34.4** |
| kill_death, 2.67 (one event) | 36, 15.8%, 25.6 | 14, 11.5%, 12.1 | 39, 13.9%, 29.7 |
| outcome, linear | 31, 6.2%, 26.1 | 36, 4.0%, 33.2 | 29, 7.0%, 25.1 |

Nothing is clamped (0.00-0.01%). The bin at 0 held 35-36% of damage and kill_death under the
old discounts (quiet ticks, every discounted event far off); now 6.8% and 15.3%. kill_death
at 1v1 sits in few bins because it is two-valued there (+-2.67 x the discount), like the
outcome. The new knee is best or tied on perplexity at every size for damage and best for
kill_death; the e^-3 knees leave the largest kill_death bin at 18%.

## 3. Reward weights and advantage shares

### 3.1 How the current weights were set

`reward_weights` (2.74, 2.83, 20, 20, 10) are v2's (`v2 src/bnb/learn/rewards.py:74-79`, v1's
times 10), carried over unmeasured (departure audit D4: the damage unit was set to v2's). No
derivation is recorded; literature-recipe-1.md section 4.2 noted that which level dominates
the summed advantage was unmeasured. What still holds: the outcome at 10 as the anchor (the
supports, the outcome knee and the critic's outcome bins are in its units), the zero-sum
levels, and damage per 100 points.

### 3.2 Shares under one discount

Each level's share of the summed advantage's variance (`advantage_shares`: Cov(A_l, A) /
Var(A)), GAE at the old per-level discounts and lambdas, then at 0.9997 / 0.97, current
weights (2.74, 2.83, 10). No critic exists for this game under one discount, so two crude
ones:

- **zero**: V = 0, the untrained critic (a uniform softmax on a symmetric support reads 0).
  The advantage is then the (gamma lambda)-discounted reward sum.
- **material**: V = the mean Monte Carlo return of the row's level in its cell of a table
  over (own team alive, enemy alive, own shield in 20-point bins, team shield difference in
  100-point bins), fitted in-sample; fallen ships by `fallen_team_values`. A critic that
  knows the material balance and nothing else.

Damage / kill_death / outcome:

| Lineup | Critic | Old discounts | One discount |
|---|---|---|---|
| 4v4 | zero | 0.012 / 0.113 / 0.875 | 0.060 / 0.244 / 0.696 |
| 4v4 | material | 0.010 / 0.061 / 0.929 | 0.056 / 0.199 / 0.744 |
| 1v1 | zero | 0.015 / 0.114 / 0.871 | 0.051 / 0.209 / 0.740 |
| 1v1 | material | 0.017 / 0.114 / 0.869 | 0.066 / 0.206 / 0.728 |
| 16v16 | zero | 0.017 / 0.163 / 0.820 | 0.091 / 0.354 / 0.555 |
| 16v16 | material | 0.005 / 0.030 / 0.965 | 0.048 / 0.165 / 0.787 |

The old-discount rows reproduce arm 3's logged shares (about 0.01 / 0.13 / 0.86 with a
trained critic), so the crude critics are a fair stand-in. Under one discount damage's share
rises about 5x and kill_death's about 2x (their gamma lambda horizon goes from 4.9 and 9.2
ticks to 33); the outcome still carries about three quarters.

### 3.3 The rule: price material at its worth to the outcome

A principled scale for the dense levels must say what a hit and a kill are worth in the
units of the objective, the win. Rule: **pay each dense event what it is worth to the
outcome**, measured on the default scripted agent's 4v4 games (the training size):

1. Fit P(win) = sigmoid(a x alive difference + b x shield difference / 100) over team-ticks
   of decided games (both teams' views, no intercept by symmetry). 4v4: a = 1.155, b = 1.101;
   log-loss 0.468 against 0.693 at chance.
2. The outcome's value at a row is 10 (2P - 1) x 0.9997^(ticks to the end) (its discounted
   expectation). A kill's price is the mean, over valued rows, of that value's change when the
   enemy count drops by one; 100 damage points' the mean derivative in the shield difference.

| Lineup | a (alive) | b (per 100 shield) | Kill price | 100 points' price |
|---|---|---|---|---|
| **4v4** | 1.155 | 1.101 | **2.67** | **2.74** |
| 16v16 | 0.560 | 0.816 | 1.05 | 1.57 |
| 1v1 | (a kill is the win) | 0.854 | - | 3.15 |

So: **damage 2.74 per 100 points (unchanged), kill_death 2.67 (from 2.83), outcome 10.** v2's
damage weight is what the rule gives to three figures; the kill's moves -6%.

Why this rule: under the one discount, damage and kill rewards priced this way are close to
potential-based shaping F = gamma Phi(s') - Phi(s) with Phi the outcome's value of the
material balance, which leaves the optimal policy unchanged (Ng, Harada and Russell 1999)
and only at the objective's discount. In expectation a hit or a kill then pays what it
already adds to the win chance; the dense levels speed credit assignment without adding a
priority the win does not have. It is approximate: the kill is paid to the killer (shared by
assists), while the material change helps every team-mate's outcome; the material at the
end does not telescope away (a decisive win carries its surviving margin as a bonus); the
price is the scripted agent's, at 4v4 (at 16v16 one kill is worth less to the outcome, 1.05;
at 1v1 the kill is the win).

What it means for priorities, over the long horizon (every event nearly undiscounted within a
game):

| Event | Reward | In wins | In kills |
|---|---|---|---|
| one hit (8 points) | 0.219 | 0.022 | 0.082 |
| a full shield (100 points) | 2.74 | 0.27 | 1.03 |
| a kill (or a death) | 2.67 | 0.27 | 1 |
| a win (or a loss) | 10 | 1 | 3.7 |

One win = 3.7 kills = 46 hits. Taking a full shield of damage costs about what a kill pays.
At these weights the shares stay those of section 3.2 (4v4 material critic 0.056 / 0.188 /
0.755).

### 3.4 Not chosen: equal shares

The GDPO-style alternative (literature-recipe-1.md 4.2): weights that give every level a
third of the advantage variance, the outcome fixed at 10. Under one discount: damage 13-17
per 100 points and kill_death 5.4-6.8 at 4v4 (zero / material critic; 1v1 24-26 and 10;
16v16 8-17 and 3.4-7). A win would then be worth 1.5-1.9 kills and 7-9 hits: the dense
levels would set the agent's priorities, not the win; and the weights would follow the
critic's quality (the shares move as the critic learns). Not recommended.

## 4. Value priors

Confirmed: `PolicyNetwork.initialise_priors` (lean/model/policy.py) leaves the critic's level
biases at 0 (uniform, author 2026-11-29); nothing in item 28 touches it. Uniform on a
symmetric support reads 0, which every new range keeps.

## Phase 2: built (after item 27 merged, core 0cbc6783)

- `LearnConfig.discount = 0.9997` and `gae_lambda = 0.97` (floats) replace the per-level
  `discounts` and `gae_lambdas` tuples; nothing needed them per level (their only use was
  `target_pass`). `generalised_advantages` takes two floats. Old run configs or checkpoints
  that carry `discounts` no longer load into LearnConfig (no shim; item 27's removals broke
  them already).
- Supports `value_low` / `value_high` damage +-5.1, kill_death +-10; `value_knee` 0.067,
  0.82; `reward_weights` kill_death 2.83 -> 2.67; `value_coefficient` 0.05 -> 0.1.
- Comments: config.py (returns, supports, knees, weights, value coefficient), the VALUE_BINS
  comment in lean/model/policy.py, `target_pass`'s docstring; lean/learn/NOTES.md (Returns,
  Rewards, loss coefficients).
- Tests: test_learn.py and test_store.py use the floats.

Checks (CPU, OMP 8, the resource slice): quick tier on test_learn, test_store, test_rewards,
test_train, test_recipe, test_model: 108 passed, 2 skipped; test_compiled.py (slow): 5
passed; ruff check and format clean. Traced operations (heads-27/count_operations.py,
compile_check's miniature with a counting backend, no Inductor; `count_operations.json`):
act 585, scripted_actions 7,036, advance 3,489, minibatch_loss 1,159 (AOT 1,453 / 1,546),
slot_actions 720, merge_league 27; one graph each, no graph break. Against heads-27's
counts: unchanged except advance 3,490 -> 3,489 (advance does not read the discount; not
traced to this change). The discount and lambda are Python floats in `target_pass`, outside
the compiled graphs; the value coefficient is a constant in the loss graph.
