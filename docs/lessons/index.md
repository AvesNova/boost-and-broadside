---
covers: [docs/rewrite/]
reviewed: 2026-12-21
---

# Lessons learned

What two months of work (2026-10 to 2026-12) taught that the code does not show: decisions
that were reversed, approaches that were dropped, and the measurement behind each.

Every source named on these pages is a file under docs/rewrite/ as it stood at commit
e8b19fd. To read one after that folder is gone:

    git show e8b19fd:docs/rewrite/FILE

A source is given as the file, the heading in quotes and the date the notes give. "v2" is the
previous codebase (the bnb package), in git history at commit d360a367; "v1" is the one
before it. Commit hashes appear only where this repository's history holds them. "Today"
means the code at e8b19fd. v2's own notes, on the v2 branch, are listed by subject in
v2-notes-index.md.

- [Game and scripted opponent](game-and-scripted.md)
- [Model and training](model-and-training.md)
- [Evaluation and experiments](evaluation.md)
- [Performance and compilation](performance.md)
- [Process](process.md)

## The rewrite: why it was done and what it cost

**Set cost budgets as tests before the code grows, because cost that nothing measures
against a target accumulates unseen.** The audit of v2 found no target for operations per
tick, traced operations per graph or compile time; the notes recorded how fast each piece
was, not whether it should exist. One rollout step had grown to 27,019 dispatched operations
against 7,574 in v1. Today a compile tripwire (`toolbox/benchmarks/compile_check.py`) fails
on a new graph, a recompile, or a function whose traced operations grow by more than 10%.
*Source: simplification.md, "The root problems" and "One rollout step" (2026-11-21).*

**Count dispatched operations in eager mode to find bloat; the count does not depend on
batch size or device.** A dispatch-mode counter on a CPU attributed every operation to a
named region. It showed that about 92% of v2's policy forward was input encoding and forecast
decoding, and that the attention trunk was the one part that had shrunk.
*Source: simplification.md, "Method" and "One policy forward".*

**When a loop is bound by the number of small operations, remove operations; do not make
each launch cheaper.** v2 answered slow eager code with custom kernels, CUDA-graph capture
and ahead-of-time builds, and each brought a twin to keep equal, capture rules or build
logistics. The kernels were dropped on 2026-11-21 with the rule that one returns only when
a profile of the simple version shows it pays. Two returned that way: the scan in
`lean/model/scan.py` and the pair stage in `lean/scripted/kernels.py`.
*Source: simplification.md, "R1" and finding 14; core-decisions.md, "The training-path
fixes" (2026-11-27).*

**Re-measure a rule when its reason changes.** Fixed shapes everywhere were decided on
2026-10-16 for JAX, where they are mandatory, and stayed after the switch to PyTorch with
no measurement, so every new shape cost a cold compile. The rewrite first made shapes
dynamic, then measured, and on 2026-11-27 made the training graphs static again: the game
step took 0.766 ms static against 1.777 ms dynamic. Evaluation keeps dynamic sizes; the
setting is `compile_shapes`.
*Source: simplification.md, finding 10; core-decisions.md, "Static training graphs and the
hot-path fixes".*

**A feature that is on by default must have won a comparison; a planned experiment is not
evidence.** v2's hand-built belief about hidden enemies was about 70% of the model's
operations, and the experiments meant to test it and the auxiliary heads never ran. The one
figure quoted for it, +27 Elo, came from a tournament on a wrong base that compared a bundle
of changes, and three documents repeated it. Its removal was a decision on cost; belief
against no belief was never measured.
*Source: simplification.md, findings 1 and 5; model-audit.md, "Corrections to earlier
documents" (2026-11-21).*

**Do not feed a decoded prediction back in as an input without a gradient: its error
compounds, and every guard against that adds machinery.** v2 fed its forecasts back into the
observation. A velocity error reached 1,039 m/s, and caps, decays, fades and alerts followed,
one per runaway. Today a hidden enemy is its last-seen row plus the time since it was seen,
and memory is the recurrent block.
*Source: model-audit.md, "Lessons to carry into the rewrite", 1; simplification.md, "R5".*

**Do not pay for bit-exact repeatability unless something needs it.** v2 keyed every random
draw by purpose (173 call sites), kept exact resume and held about 64 bitwise or last-bit
assertions in tests. The rewrite uses ordinary generators and checks results within rounding;
a seed still fixes the weights, the deals and the data order.
*Source: simplification.md, "R4" and finding 9; core-brief.md, "Standards".*

**Run each row only through the code that owns it.** v2 ran every kind of opponent on every
opponent row and then selected one result, and rebuilt per-environment rules every tick. The
pattern came back in the rewrite's first league, where every snapshot ran on every league
environment: collection ran at 19,736 steps/s, against about 50,000 once each member ran on
its own rows (`route_rows`).
*Source: simplification.md, "R3"; scoreboard.md, "Why collect was 2.5x" (2026-11-25).*

**Audit a rewrite's first skeleton against the original for departures nobody decided.**
A read-only audit on 2026-11-22 found ten that mattered, among them no self-play, a training
batch about 30 times smaller, and a damage reward priced per shield point, which put returns
far outside the critic's support. The same pricing mistake had been found and fixed once
already in the code before v2 (2026-10-30). The rule since: a difference from v2 that is not
in the decision record is a departure to fix or to raise.
*Source: departure-audit.md, "The 10 departures that matter most"; decisions.md, "Findings
from feat/resim-shot-labels"; core-decisions.md, opening paragraph.*

**Expect a rewrite to regrow the old habits within days, and review for them early.** A
review one day into the new code, by a reader who had not worked on it, found v2's pattern
in small form: switches kept side by side after a decision, test stand-ins that bent the
production code, duplicated helpers, and notes that contradicted the code. The standards
that followed: no shims or dead options, comparison tests against the old code deleted once
a part is ported, tests against the real packages at tiny sizes.
*Source: lean-review-2026-11-23.md, "Verdict"; core-brief.md, "Standards".*

**Look at where the time goes before optimising.** v2's speed work went into the rollout,
about 10% of an update, and into kernels. The model's arithmetic per sample was within about
a quarter of v1's. The waste was around it: the rollout played 75% more than it trained on,
through rating environments and a lookahead that was never trained on.
*Source: simplification.md, "GPU hours" and "The root problems", 5.*

**When an alert fires for a cause that can be named, fix the cause and delete the alert.**
v2 kept monitors in place of decisions. Non-finite steps were skipped and counted, though
the one real NaN came from the game (a 0/0) and never from the learner. A rating alert
watched a runaway that was a bug in the fit. An alert on runs that stopped fighting watched
the effect of one discount shared by every reward level.
*Source: simplification.md, "R10" and "R11".*
