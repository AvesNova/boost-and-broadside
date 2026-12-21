# Run codes

Every BC and RL run has a code, three name forms and fixed directory, unit and rating names, all
generated from one manifest row ([runs.md](runs.md)) and the state registry
(`lean/runcodes/states.json`). Nothing is typed by hand.

## Codes

- A BC run is `B<n><seed>`, an RL run `B<n><seed>R<m><seed>`: `B7A`, `B7AR7A`, `B7AR7B` (same
  states, RL seed 1), `B7AR8A` (RL settings of state 8 from BC state 7). The seed letter is
  the seed integer: A is 0, B is 1, ... Z is 25.
- The BC part of an RL code is the BC run the RL stage started from; the RL number and seed are
  the RL run's own.
- A number is one configuration state from one append-only counter shared by BC and RL. Once
  used it means that state forever; the same state with a new seed has the same number.
- The state of a stage is the resolved settings that matter to the stage. A stage's number is
  the lowest whose state agrees with the run's on those settings, so a BC whose BC-relevant
  settings equal state 7's is `B7A` even when the whole run is state 8, which differs in an
  RL-only setting. A stage with no such number gets the next unused one (a full run new to
  both stages gets one number for both). The same number is in both stages of a code (B7A R7A)
  only when the stage-relevant settings are identical.
- A repeat of a run with the same state and seed has the suffix `.2`, `.3`: `B4AR4A.2`
  (directory `B4AR4A.2_<slug>`, unit `bnb-B4AR4A.2`, rating `out-B4AR4A.2`; names end with
  "(repeat 2)"). `register ... --repeat 2` adds it; the first run's row must exist.
- Code epoch: a change that is not a setting but alters results (a training rule at the same
  defaults) is recorded by hand with `bump-epoch --commit HASH --reason TEXT`. The epoch is part
  of a state (`run.code_epoch`), so the same settings under a new epoch get a new number; new runs
  take the current epoch (`--epoch N` overrides). `states.json` lists each epoch with its
  commit and reason. Every state so far is epoch 0.

## The settings map

`lean/runcodes/settings_map.json` gives every setting a class: `bc`, `rl`, `both`, or `none`
(speed, logging and checkpoint cadence: the trained agent is the same to rounding). Keys are
`learn.<field>`, `model.<field>`, `game.<field>` (the dataclass fields) and `run.environments`,
`run.bc_updates`, `run.rl_updates` (the plan's: the length is that of the rated artifact, 96
updates for the runs rated at 100M steps). A setting with no entry is refused by name, not
guessed: add it to the map (a test fails until every field of LearnConfig, ModelConfig and
GameConfig has an entry). `states.json` also holds a baseline (the defaults of the first
registration), which gives the value of a setting a state predates and is what the tags are
measured against; after a new setting lands, run `python -m lean.runcodes extend-baseline` with
the tree that has it (new defaults are taken to be the setting's off value). The state-critic settings are in the map and the baseline.
A setting read only while another is set is gated (`GATES` in `lean/runcodes/settings.py`): it
is left out of a state while that one is empty, so its default changes no number of a run
without the feature. `learn.lopsided_spread` (default 0.25) is gated on
`learn.lopsided_splits`; its baseline is 0.0, entered by hand (extend-baseline reads the
defaults, where the gate leaves it out), so the lopsided runs before it (B16DR24D, B16CR24C)
keep their meaning: no spread.

## Name forms

For `B4AR6C` (RL only, opponent win-rate critic, next-state 0.1, RL seed 2):

| Form | Value |
|---|---|
| code | `B4AR6C` |
| medium | `bc:ns010-s0 → rl:ns010+opp-s2` |
| full words | `BC: Next state 010, seed 0 · RL: win-rate critic, seed 2` |

Both stages with the same terms collapse: `ns010 · bc s0 → rl s0` (`bc s0 → rl s1` for another
RL seed), `Next state 010, seed 0` (`Next state 010, BC seed 0, RL seed 1`). A BC run is
`bc:ns010-s0`. Tags come from the settings against the baseline: `ns<next-state coefficient x
100, three digits>` always, `+opp` opponent win-rate critic, `+ego` state critic,
`+e<epochs>m<minibatches>` (it takes the learning rate and warm-up that scale with the
minibatch count), `+lop<rungs>` the lopsided league (`+lop3v4-3v5-2v4`), `+v<N>` N v N
specialist, and any other changed setting as `+<name>=<value>`.
Names for directories: BC `B7A_<slug>`, RL `B7AR8A_<slug>` (slug: the tags), systemd unit
`bnb-<code>`, rating output `out-<code>`. Existing runs are not renamed.

## Usage

Run from the repository root with `uv run --no-sync python -m lean.runcodes`:

    # 1. The resolved config of a run: from its W&B record (has commit and game), a checkpoint
    #    in its checkpoints/ directory, or, for a run not started, its settings file.
    resolve --wandb DIR/wandb/run-*/run-ID.wandb --out CONFIG.json
    resolve --checkpoint DIR/checkpoints/rl_N.pt --commit HASH --out CONFIG.json
    resolve --settings FILE --stage rl --seed 2 --start BC.pt --rl-updates 96 --out CONFIG.json
    #    An RL stage from an RL checkpoint's weights: --start RUN/rl.pt:ema; an exploit run
    #    (lean.exploit) adds --exploit TARGET.pt:ema (its exploit settings and the target in meta).
    resolve --settings FILE --stage rl --seed 2 --start RUN/rl.pt:ema --exploit RUN/rl.pt:ema ...

    # 2. What codes it would get (nothing written), then add the rows.
    lookup CONFIG.json [--bc B7A]
    register CONFIG.json [--bc B7A] --directory data/runs/NAME --commit core@HASH \
        --updates "RL 96" --start ... --end ... --rating ... --verdict ... --status ...

    # 3. Look up a code in any form; an unknown code is an error.
    names 'B 7 A, R 8 a'
    parse b7ar7b

    render    # rewrite the name columns from the registry
    check     # manifest consistent with the registry; the map covers the defaults
    verify    # each row's code against its resolved config

`--bc` names the BC run an RL-only run starts from (it must be in the manifest). An RL-only run
with neither `--bc` nor a start checkpoint starts from freshly initialised weights: its BC number
is 0 (`B0<seed>R<m><seed>`, e.g. B0CR59C), it has no BC row, its BC source reads
"none (fresh weights)", and its name forms say "scratch (no BC)". A stage-`all`
run (BC then RL in one process) gets a BC row and an RL row. `register` refuses a code that is
already in the manifest unless `--repeat N` is given (the same state and seed is a repeat). A resolved config is `{meta, run, learn, model,
game}`; the generator drops the seed, paths and `none` settings. It is copied to
`docs/rewrite/run-configs/<code>.json` and referenced from the row. A row's State is
`verified` (resolved from the run's own checkpoint or W&B record) or `unverified: <reason>`
(not started, or the settings could not be established).
