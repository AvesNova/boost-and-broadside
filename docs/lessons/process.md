---
covers: [docs/rewrite/]
reviewed: 2026-12-21
---

# Process

Sources and conventions: see the [index](index.md).

## Decisions and notes

**Write a decision down the day it is made, with its date, and mark a proposal as a
proposal.** The rule was that a decision counts only when the author states it, and that a
question from the author asks for an answer, not a change. One day into the rewrite the
author's review still found decisions the code did not follow: a temperature decided per
environment was drawn per ship, a switch decided on did not exist, and three decided
defaults differed in the code.
*Source: core-brief.md, "Process"; author-review.md, "Contradictions found" (2026-11-23).*

**Keep one short current note per package and move history out of it.** Within a day the
new code carried 1,746 lines of Markdown, with superseded sections that contradicted the
code. The rule adopted: each package's note says what is and what is open, history goes to a
work log, closed one-off prompts are deleted. The reason given is that stale text misleads
the agents that read it as context.
*Source: lean-review-2026-11-23.md, finding 11; core-decisions.md, "Answers from the author
review, sections 7 to 10" (2026-11-23).*

**Check a quoted number at its source before repeating it.** The figure most quoted for v2's
belief had been misread and then copied into three documents, and a padding rule described
in the notes as 10% padded up to about 2x in the code. The audits that found these marked a
statement "checked" only when the reviewer had read the source line.
*Source: model-audit.md, "How it was made" and "Corrections to earlier documents";
simplification.md, "Suspected defects found on the way" (2026-11-21).*

**Review code once without the design notes.** The model audit ran blind passes, which saw
the code and the goals but not the notes, beside passes that read the history, and then
reconciled the two. The defects the audit lists were confirmed in code by a blind pass.
*Source: model-audit.md, "How it was made, and how far to trust it" and "Defects found".*

**Treat old documents as ideas and old code as ground truth only where it can be tested.**
The first rewrite plan set this down after finding many of the old documents stale: the old
code was kept as a reference for physics behaviour in differential tests, and the training
and evaluation stacks were not ported.
*Source: decisions.md, "Old code and docs".*

**Give an agent its authority in writing and have it list its own judgement calls.** On
2026-11-28 the author allowed code changes overnight where something was clearly wrong with
evidence, every change noted for review. The reviews prepared for the author carry a
section of judgement calls made on the author's behalf, and the decision record marks which
choices an agent made.
*Source: queue.md, "Log", entry "~18:35 author" (2026-11-28 by position); author-review-2.md,
"Judgement calls made for you"; core-decisions.md, "Scripted look-ahead".*

## Tests and measurement

**A test reads the code's values and checks a rule, not today's data.** A test that asserted
the P-51D's own g limit against a bound was rewritten to move a design's limit a tenth above
and below the bound, which it reads from the code. The standard, with the four kinds of
number a test may hold, is in `lean/README.md`.
*Source: core-decisions.md, "Landed 2026-11-25".*

**A test names the assumption or bug it guards; a recorded value needs a reason.** v2 held
about 64 bitwise or last-bit assertions and recorded outputs that broke on changes of layout
alone. In one sweep of failing v2 tests the first four causes were three stale tests and a
stale recording; the code was right each time.
*Source: simplification.md, finding 9; sections/bug-sweep/progress.md; core-decisions.md,
"Tests" under "Deliberate changes to v2".*

**Measure in proportion to the decision.** Every merge runs the quick tests. Only a change
to the hot path runs the compile tripwire and one rough speed run. A careful measurement on
a quiet machine is kept for when a decision depends on the number.
*Source: core-decisions.md, "How much to measure" (2026-11-24).*

## Runs

**A run must trace to one committed set of settings.** In v2 one reward level's discount
lived only in a launch command, was lost, and cost a day of runs on the wrong base. Today
every run has a code and a resolved settings file generated from one manifest
(`lean/runcodes`).
*Source: model-audit.md, "Lessons to carry into the rewrite", 11; run-codes.md.*

**Record the machine with the run.** The trainer writes the host, GPU, driver and power
profile at every stage start (`lean/learn/machine.py`). For the runs before that the power
profile is unknown and cannot be recovered.
*Source: core-worklog.md, "arms-metrics" (2026-12-10).*

**Before a long run, write what it will produce, what stops it and which number will be
reported.** A review of the rewrite plan found no time box and no stop rule. The targets
set afterwards give each stage a step budget, and a run that misses its target at the cap
stops so that the cause is investigated.
*Source: review.md, objection 7; core-brief.md, "Goals" and "Process" (targets dated
2026-11-25).*

**Record a failed experiment as "implementation failed" or as "idea refuted", not just as
lost.** The plan's review singled this out, and the later audit of the experiments that lost
by far more than expected followed it: it looked for implementation bugs first, found none,
and then recorded the design reasons.
*Source: review.md, "What I agree with"; queue.md, "Log", 2026-12-18 10:55.*

## Machines and data

**Rent a machine by its host's history, not by its price.** Three rentals failed in one
night. The cheapest listing is often cheap because it does not work, and broken hosts stay
listed. One host lists many machines, so hosts are tracked and blocked by host id. A
machine's stated location can be wrong: code hosting failing while the package index works
was the sign.
*Source: queue.md, "Log", 2026-12-18 03:55.*

**Verify a backup by content, not by size.** The backup tool skipped any file the remote
already held at the same size, even when it had changed, so two checkpoints had stale
copies. It now compares hashes (commit 823010e; `lean/tool/hf_backup.py`), and local files
are deleted only after size and hash are verified.
*Source: queue.md, "Log", 2026-12-19 20:50 and 21:10.*
