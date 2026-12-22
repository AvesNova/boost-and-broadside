# src/bnb/runcodes

Run codes, name forms and the run manifest (`docs/results/runs.md`). What a code means:
`docs/explanation/run-codes.md`; the commands: `python -m bnb.runcodes --help`.

- `codes.py`: `RunCode`, seed letters, the tolerant parser; BC number 0 (`is_scratch`) is an RL run
  from freshly initialised weights: no BC state, no BC row, `scratch (no BC)` name forms.
- `settings.py`, `settings_map.json`: the class of every setting (`bc`, `rl`, `both`, `none`) and
  the flattening of a resolved config; an unlisted setting raises `UnmappedSettingError`.
- `registry.py`, `states.json`: the append-only numbered states, the baseline, stage lookup and
  allocation.
- `names.py`: tags and the medium and full-word forms, directory, unit and rating names.
- `manifest.py`: the markdown table (between markers) read and written.
- `resolve.py`: a resolved config from a W&B record, a checkpoint or a settings file.
- `register.py`: the codes of a run and the row check; `__main__.py`: the command line.
