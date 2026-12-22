---
covers: [src/bnb/runcodes/manifest.py, src/bnb/eval/arms.py]
reviewed: 2026-12-23
---

# Results

Two tables. The code writes the arms' page whole, and the names in the runs' table. A run's
verdict and status are typed.

| Page | What it holds | Written by |
|---|---|---|
| [Runs](runs.md) | one row per training run: its code and name, its settings file, its dates, its rating output and what became of it | `python -m bnb.runcodes register`, then `render` for the names |
| [Arms](arms-results.md) | one row per configuration against its control, pooled over seeds, from the pool of rated games | `python -m bnb.eval arms` |

[Run codes](../explanation/run-codes.md) says what a code such as B16CR16C means, and
[Evaluation](../explanation/evaluation.md) how the ratings are made. The resolved settings of
every run are in `docs/results/run-configs/`.
