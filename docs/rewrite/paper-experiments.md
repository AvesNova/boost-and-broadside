# Candidate experiments for the paper

A working list (2026-11-30), drafted for the author to prune. It collects the experiments the
author asked to be noted (docs/rewrite/core-decisions.md, ideas.md) and the questions raised
while building the recipe (docs/rewrite/queue.md, sections/dry-run-2026-11-28.md). The focus is
questions we raised ourselves that the literature does not settle, above all ideas tested in
language models but little or not at all in reinforcement learning.

"Untested in RL" below is our belief, not yet a literature check; each candidate needs one
before it goes in the paper.

## A. Ideas from language-model training, little tested in RL

1. **Weight averaging in place of a learning-rate decay.** At a constant learning rate, does a
   uniform average from the end of warm-up (or an EMA) give the benefit of a decay, as shown
   for LLM pre-training (Kaddour 2022; Sanyal et al. 2023, LAWA; schedule-free optimisers,
   Defazio et al. 2024)? We already keep live, EMA and uniform weights; arms 1b-4 show the
   averaged agent ahead in some runs and level in others. Arms: constant LR + averaging vs a
   decay schedule vs schedule-free Adam. (Author's note, core-decisions 7.2.)
2. **Griffin recurrence for memory in RL.** The RG-LRU plus local attention (De et al. 2024) is
   an LLM architecture; RL memory still mostly uses LSTMs, GRUs or transformers. Arms: Griffin
   vs GRU at equal cost, scored on the bullet-awareness heads and on play.
3. **Gated attention** (Qiu et al. 2025, the output gate we use): an LLM result; on vs off.
4. **Rotary attention in 2D with rotated values.** Our spatial attention rotates queries, keys
   and values by position and heading phases, so each message arrives in the receiver's
   relative frame. RoPE on values is an LLM-side idea; 2D rotary in multi-agent RL seems
   untested. Arms: rotary (as now) vs rotary without value rotation vs absolute codes only.
5. **Fourier vs grid-cell position codes.** No paper compares them (author's note,
   core-decisions). One arm.
6. **The critical batch size of PPO in self-play.** Measure the gradient noise scale
   (McCandlish et al. 2018) over a run, per loss term, from the two-halves gradient
   diagnostic we already have. Then scale batch and learning rate (sqrt rule for Adam,
   Malladi et al. 2022) and check the prediction. Little studied for on-policy team self-play.
7. **Multi-step self-prediction** (as in multi-token prediction, Gloeckle et al. 2024): the
   next-state and incoming-hit heads at horizons 1, 4, 16, 32 ticks against one tick.
8. **Scaling curves for a continuous team self-play game:** Elo against steps, compute and
   width (cf. Neumann & Gros 2022 for board games; Hilton et al. 2023 for single-agent RL).

## B. Questions raised by this recipe

9. **Auxiliary-loss dominance on a shared trunk.** In arm 4's RL, next-state took 0.7-1.0 of
   the trunk gradient after the teacher term ended, the surrogate 0.03-0.09, at errors far
   below what play needs. Arm 5 (next-state 0.1 -> 0.02) is the first test. A sweep with the
   gradient shares as the measured variable could be a clean result: how much trunk gradient
   should self-prediction take?
10. **The BC teacher term in RL.** Arm 3 lost it by a gate bug and rated ~160 Elo below arm 1b,
    with 16v16 falling from 0.96 to 0.66; arm 4 (term back, fixed gate) is the best arm and
    wins 16v16 1.000. A proper on/off (and gate threshold) ablation from one BC checkpoint.
11. **Team-size generalisation.** Trained at 4v4 only; rated at 1v1, 4v4, 16v16 (and 32v32).
    Which recipe parts carry it: the teacher term, one discount, the league, the heads?
12. **One discount for every reward level** (item 28) vs per-level horizons, with separate
    value heads (van Seijen et al. 2017's decomposition). Per-level discounts in the optimised
    objective seem rare. Arms 3 -> 4 changed it alongside other things; a clean ablation.
13. **Pricing rewards by their worth to the outcome** (item 28's rule: fit P(win), pay each
    event its marginal value; near potential-based shaping, Ng et al. 1999) vs equal advantage
    shares vs outcome only.
14. **The rollout profile for a recurrent learner:** 2,048 x 512 vs 8,192 x 128 vs 2,048 x 4 x
    128 (truncated backprop length vs environment diversity), with the league held fixed.
15. **Entropy and determinism in league self-play.** Arm 6 (entropy 0.003 -> 0.01); then an
    adaptive target-entropy coefficient (SAC-style) for a discrete PPO policy.
16. **Hidden-information auxiliary targets.** "Am I seen by the enemy" and incoming hits (bullets
    are invisible): do they improve play or only the representation? On/off arms, plus the
    multi-horizon version (7).
17. **Relational auxiliary heads and positional forcing.** The pair heads (removed in item 27):
    whether relational shaping helps, and the attention feedback loop of relevance-weighted
    pair losses. Needs a working probe first (item 31 showed today's probe cannot tell a
    trained trunk from a random one).
18. **The value coefficient on a shared trunk** (0.05 / 0.1 / 0.25) read through the gradient
    shares; and a separate critic as the reference (ideas 26).
19. **Gradient clipping under Adam:** a clip that always binds (a normaliser) vs one that cuts
    only spikes (arms 1b and 3 vs 4).
20. **League design.** Per-game dealing (item 24) vs slot draining; PFSP concentration and the
    capacity cap (item 32); league vs pure self-play (ideas 49); the scripted share (ideas 52).
21. **Teacher quality vs student quality.** The wider-window teacher (tolerance 10) gave a
    better BC student and a better RL agent than tolerance 1 (arm 1 vs the dry run): how
    student strength tracks teacher strength and style.
22. **A persona population as BC teacher or league members** vs one teacher (author's note,
    core-decisions: "the persona population is an experiment arm").
23. **Normalising each reward level's advantages before summing** (author's note,
    core-decisions 7.4).

## C. Needed for any claim

24. **Seeds:** two or three per arm that goes in the paper; the run-to-run spread sets which
    differences are real (ideas 68-69).
25. **A stronger yardstick.** Arm 4 scores 0.977 against the scripted teacher, near
    saturation: a round robin of the arms' finals (ideas 73), and an exploiter against the
    final model (ideas 59).
26. **Equal steps and equal compute** for any capacity arm (ideas 70).
27. **Matched random streams across arms** (ideas 72), so arms differ only by their change.

## Cost

An RL-only arm from a shared BC checkpoint is ~3 h on the laptop (100M ticks); a BC + RL arm
~6 h. With 2-3 seeds per paper claim, each claim is roughly 6-18 GPU hours on the laptop.
