# lean/experiment

Paired-seed experiments: a committed spec of arms and seeds, every (arm, seed) run trained in
turn, one rating, and an analysis of the seed spread, paired arm differences and the
arm-by-seed interaction. Two uses: a seed x arm matrix of the final recipe (the seed spread and
whether a seed's offset is shared across arms), and paper arms in two stages, a single-seed
screen and a confirmation on fresh seeds (only confirmation data is reported).

## Entry points

    python -m lean.experiment run experiments/NAME.toml --dry-run   # the plan, nothing runs
    python -m lean.experiment run experiments/NAME.toml             # train every run, then rate
    python -m lean.experiment train experiments/NAME.toml           # the runs only
    python -m lean.experiment rate experiments/NAME.toml            # the rating only
    python -m lean.experiment analyse experiments/NAME.toml [--ratings CSV] [--json FILE]

Launch the runner itself in the slice: `systemd-run --user --scope --slice=bnb.slice uv run
--no-sync python -m lean.experiment run SPEC`. Each GPU job (a lean.train run, a lean.eval
ladder) takes the GPU lock (flock on data/gpu.lock, the lock `flock data/gpu.lock CMD`
takes; the job inherits it) and runs in its own scope in bnb.slice. SIGTERM to the runner is
passed on to the job (lean.train stops after its update with a checkpoint); `run` again
resumes it. Examples: `experiments/example-screen.toml`, `experiments/example-confirm.toml`.

## Files

- `spec.py`: the TOML spec (format in its docstring): name, stage (screen / confirm), root,
  seeds, budgets, base settings, arms (each a set of LearnConfig / GameConfig / ModelConfig
  changes over the base, with a shared or own BC), rating sizes and budgets, and the primary
  comparison (`[primary]` arm, size, measure: required). Every field is checked against its
  config. Rating sizes must include 4, 16 and 64. A shared-BC arm may not change model, game,
  BC (`BC_FIELDS`) or critic-level (`CRITIC_LEVEL_FIELDS`: objective_levels, single_critic)
  settings: the shared BC would silently keep the base's.
  A confirm spec must name its screen specs (`screened`) and refuses seeds that the screen specs it names
  (`screened`) or the seed ledger's screen entries used; the runner adds every spec's seeds to
  the ledger (`<root>/../seed-ledger.json` by default) when it starts.
- `runner.py`: the plan (seed by seed: the shared BC, then per arm its own BC and its RL, so
  a stopped matrix holds whole seeds), run folders `<root>/shared-bc-seed<S>/bc`,
  `<root>/<arm>-seed<S>/{bc,rl}` (settings.json, experiment.json, train.log), the manifest
  `<root>/manifest.json` (per job: folder, settings hash, status, every attempt's commit,
  command, times, exit code). Finished runs (bc.pt / rl.pt) are skipped, partial ones resumed.
  `run` refuses a spec outside the repository or not committed as it is, uncommitted tracked
  changes, a started run whose settings hash, baseline or seeds the spec has since changed (a
  started confirm takes no added seeds), and a commit other than the experiment's earlier
  runs' (`--allow-mixed-commits` overrides). The manifest also records the seeds, baseline,
  primary comparison and (a confirm) the number of arms its screen specs screened. The rating:
  per size a ladder (lean.eval ladder --target-elo --budget --anchor --settings: games chosen
  by expected information, networks of any architectures) of the anchor and every RL run's
  final weights in one store, in the spec's game (the base's game
  section, standard spawn; `<root>/ratings/settings.json`), then `<root>/ratings/ratings.csv` (agent, size, rating,
  se; agents by run label) from lean.eval's Bradley-Terry fit over those agents.
- `analysis.py`: from any CSV of agent, size, rating, se (agents by run label or checkpoint;
  e.g. another rating ladder's output), per size: the arm x seed table, per-arm mean with
  interval, seed sd (and less the measurement se), paired differences against the baseline
  (t over seeds; with one seed the ratings' se, marked), the unpaired se beside it, and a
  two-way decomposition on the complete seeds: arm and seed F tests, the shared seed offset's
  variance (method of moments), the interaction's variance (residual less the mean se^2) with a
  chi^2 test, and the share of seed variance shared across arms. The primary comparison is
  reported first; everything else is labelled secondary (unadjusted for multiplicity). A
  confirm's report gives the number of screened arms. `analyse` refuses a spec that does not
  match the manifest. A screen's report is headed as not for reporting.

## Matched random streams

lean.train draws from three generators. Same seed across arms:
- Deals (team sizes, spawns and map, learner team, personas, position offset): their own
  generator (`--seed` + DEAL_SEED_OFFSET), so every arm of a seed starts the same games and
  gets the same pool of deals each segment, taken in the same order (the k-th game to start
  takes deal k). Matched while the environment count, segment length, team-size range,
  persona spread and the game's deal settings match; an arm that changes one of those has its
  own deal stream. Which environment a deal lands in, and how many of a segment's deals are
  used, follow the games' lengths, so they differ once the policies do.
- Initial weights: torch's default generator seeded `--seed`; RL arms sharing a BC start from
  the same weights; arms with their own BC match while the model's settings do.
- Action sampling, the game's noise, the scripted agent's draws, league member draws (default
  generator when compiled, the explicit one when eager) and the update's data order (explicit
  generator): the same stream positions while the shapes match, but what each draw does
  depends on the policy and the league, so these games diverge from the first different
  action. Not matched in any useful sense.
