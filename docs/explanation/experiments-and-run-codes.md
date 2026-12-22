---
covers: [src/bnb/runcodes/codes.py, src/bnb/runcodes/settings.py, src/bnb/runcodes/registry.py, src/bnb/runcodes/names.py, src/bnb/runcodes/manifest.py, src/bnb/runcodes/resolve.py, src/bnb/experiment/spec.py, src/bnb/experiment/runner.py, src/bnb/experiment/analysis.py]
reviewed: 2026-12-22
---

# Experiments and run codes

Two tools answer the question "what exactly was this run?". A run code names a training
run by its settings and its seed. An experiment
is a committed plan of arms and seeds that is run, rated and analysed as a whole. They are
separate packages, `src/bnb/runcodes/` and `src/bnb/experiment/`, and neither imports the other.

## Run codes

A run code (`bnb.runcodes.codes.RunCode`) has one part per stage.

- A behaviour-cloning run is `B`{.plain}, a number and a seed letter.
- A reinforcement-learning run adds `R`{.plain}, a number and a seed letter after the code
  of the BC run it started from.
- A reinforcement-learning run that started from freshly initialised weights has no BC run:
  its BC number is `SCRATCH_BC_NUMBER`, 0, and it has no BC row in the manifest.
- A repeat of a run with the same state and seed takes a numbered suffix.

The seed letter is the seed. The number is a configuration state.
`bnb.runcodes.codes.parse` accepts loose input, and `bnb.runcodes.names.names` derives
every other name from the code, so no name is typed by hand.

<!-- runnable -->
```python
from bnb.runcodes.codes import parse
from bnb.runcodes.names import names
from bnb.runcodes.registry import Registry

code = parse("b 1 a, r 1 b")
found = names(code, Registry.load())
print(code, code.bc_code)
print(found.medium)
print(found.directory, found.unit, found.rating)
```

### What a number means

A state is the flat list of a run's settings (`bnb.runcodes.settings.flatten`). It starts
from a resolved config: the learner's, the model's and the game's configs with every field
present, read from what the run left behind (`src/bnb/runcodes/resolve.py`).

Each setting has a class in `settings_map.json`.

| Class | The setting affects |
|---|---|
| `bc` | the BC stage only |
| `rl` | the RL stage only |
| `both` | both stages |
| `none` | speed, logging or checkpoint cadence: the trained agent is the same to rounding |

A `none` setting is left out of the state, so a setting that only changes speed, such as
`micro_batch_views`, does not change a run's number. A setting the map does not list raises
`bnb.runcodes.settings.UnmappedSettingError`: a new setting gets no number until someone
has said which stage it affects.

The registry (`bnb.runcodes.registry.Registry`) is one append-only counter of states,
shared by both stages. These rules make a number stable.

- **A number, once used, means that state forever.**
- **A stage takes the lowest number that agrees with it on the settings that matter to
  the stage.** Two runs that differ only in an RL setting therefore share their BC number.
- **The baseline fills in what an old state predates.** When a setting is added, old
  states read its baseline value and keep their numbers.

A change to the code that alters results without changing a setting is not visible in the
settings. For that the registry has a code epoch, raised by hand
(`Registry.bump_epoch`). A state belongs to one epoch, so the same settings under a new
epoch are a new state.

### Names and the manifest

`bnb.runcodes.names.stage_terms` turns a state into tags by comparing it with the
baseline: the next-state coefficient always, then only the settings that differ. From the
tags come a medium form, a
full-word form, and the run's directory, unit and rating names.

The run manifest is one Markdown table with a row per run
(`bnb.runcodes.manifest.Row`). A row keeps what no code derives, such as the commit, the
dates and the verdict. Its name columns are rewritten from the code and the registry, so
a hand edit of them does not survive.

## Experiments

An experiment compares settings fairly: every arm runs every seed, and one rating covers
all the runs.

### The spec

A spec is a TOML file (`bnb.experiment.spec.parse`; the module's docstring has the
format). It names the seeds, the budgets, the base settings, the arms and the rating. An
arm is a set of changes to the learner's, the game's or the model's config over the base.
Every field is checked against its config when the spec is read.

An arm shares one BC run per seed with the other arms, or has its own. An arm that changes
the model, the game, a BC setting or the critic's levels must have its own, because a
shared BC would silently keep the base's.

A spec also names its one primary comparison: an arm against the baseline at one team
size. The analysis reports it first and labels everything else secondary.

### Screen and confirm

A spec's stage is `screen` or `confirm`. A screen is exploratory. A confirm is what gets
reported, and it must run on seeds the screen never used: it names its screen specs, and
`bnb.experiment.spec.fresh_seed_conflicts` refuses a seed that those specs or the seed
ledger's screen entries hold. The runner adds every spec's seeds to the ledger when it
starts.

### The plan and the manifest

`bnb.experiment.runner.plan` orders the training jobs seed by seed: the shared BC, then
each arm's own BC and its RL. A stopped matrix therefore holds whole seeds. A job whose
final checkpoint exists is skipped, and one with checkpoints resumes.

The runner keeps a manifest of what ran: per job its folder, a hash of its settings, its
status, and for every attempt the commit, the command, the times and the exit code. It
refuses to start when the runs would not trace to one committed spec
(`bnb.experiment.runner.traceability_problems`): a spec outside the repository or not
committed, or tracked files with uncommitted changes. It also refuses a started experiment
whose spec has since changed, and a commit other than the one the earlier runs used unless
told to allow it.

### Matched seeds

The trainer deals from a generator of its own ([Learning](learning.md#seeds)). Every arm
of a seed therefore starts the same games and is dealt the same pool of deals each
segment. Arms that share a BC also start RL from the same weights. The sampled actions are
not matched in any useful sense: the games diverge from the first different action.

### Rating and analysis

When the runs are done, every RL run's final weights and the anchor are rated together in
one store, one team size at a time, in the spec's game with the standard spawn
([Evaluation](evaluation.md)).

`bnb.experiment.analysis.analyse` reads the ratings as a two-way table of arms by seeds.
Its model is: rating = mean + arm + seed + interaction + measurement, where the
measurement's variance is the rating's squared standard error. From it come each arm's
mean and seed spread, the paired differences against the baseline with an interval over
the seeds, the variance of the seed offset that every arm shares, and a test for an
arm-by-seed interaction. With one seed there is no seed spread, and only the ratings'
standard errors give an interval.

[Lessons: experiments](../lessons/evaluation.md#experiments) and
[Lessons: runs](../lessons/process.md#runs) record why runs are named and planned this
way.
