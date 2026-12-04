# Rating rounds

A rating round rates a few new networks against a sampled reference set, so every evaluation call
stays at about 12 members. The helper is `scripts/rating_round.py`; the fixed anchors are listed in
`scripts/rating_anchors.txt`.

## Why

A ladder call stacks every member network on the GPU, so its memory grows with members times
environments. At 64v64 (512 environments) a call with more than about 12 members runs out of GPU
memory. Rating the whole roster in one call therefore stops working as the roster grows; a round
bounds the call size instead.

## What a round is

Per team size, one `data/ratings/rate.sh` call with these members:

1. the new networks under test;
2. the fixed anchors (`scripts/rating_anchors.txt`: weak, middle and upper-middle, all with low
   error and thousands of games at 1v1, 4v4, 16v16 and 64v64);
3. K (default 5) networks of the latest full table at that size, chosen once when the
   round starts: the strongest network of the table (the best) and, below it, nets nearest to
   evenly spaced ratings down to the yardstick rating, so the set spans the whole range
   (`--top-mode strongest` takes the K strongest instead). A network already in the set, or one
   of the rungs, is never picked twice.

The best of the table and the scripted yardstick (the worst, 1000 Elo, added by `rate.sh`) are
always in the set, with the rungs, anchors and picks between them.

`rate.sh` adds the yardstick (1000 Elo) and the four arm7b rungs itself. The cap (default 12) counts
the new networks, anchors and top-K, not the rungs; the top-K shrinks to fit, and new networks plus
anchors above the cap is an error.

## Comparability

All calls at one size share the pooled store `data/ratings/store-NvN.sqlite`, and every round
contains the same rungs, the yardstick and the same anchors. The games between those fixed members
are reused, so every round fits the same reference ladder and ratings from different rounds stay on
one scale. Changing the anchors file breaks that link: change it only together with a full-roster fit.

## Running a round

```
uv run --no-sync python scripts/rating_round.py --new PATH... --sizes "1 4 16 64" --dry-run
```

The dry run prints, per size, the member list (role, path), the table file it used and the
`rate.sh` command line. Without `--dry-run` the script appends the sets to the round log
(`data/ratings/rounds.jsonl`) and runs the calls one after another with `OUT` set to the round name
(`rate.sh` writes `OUT/size<N>`). Run it under the GPU lock in `bnb.slice` like `rate.sh` itself
(`laptop_job.sh`). Options: `--top`, `--cap`, `--anchors`, `--tables-dir` (a directory holding
`size<N>/ladder-<N>v<N>.csv`), `--round-name`, `--log`. For 64v64 the roster table
`out-roster-2026-12-04-64` is used when it exists, else `out-B4AR4C`, then `out-seed1-pair`.

## When to run a full-roster fit

Run all networks together (several calls, or a larger machine) when the anchors change, when the
reference table is more than a few rounds old, or before a result goes into the docs: the top-K of a
stale table may miss newer strong networks, and round ratings carry the errors of their fewer
games.
