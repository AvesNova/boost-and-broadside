---
covers: [src/bnb/runcodes/codes.py, src/bnb/runcodes/settings.py, src/bnb/runcodes/registry.py, src/bnb/runcodes/names.py, src/bnb/runcodes/manifest.py, src/bnb/runcodes/resolve.py]
reviewed: 2026-12-23 01:17
---

# Run codes

A run code names a training run by its settings and its seed, so the name answers the
question "what exactly was this run?". The code is in `src/bnb/runcodes/`.

## A code's parts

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

[Lessons: runs](../lessons/process.md#runs) records why runs are named this way.
