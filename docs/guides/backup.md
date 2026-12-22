---
covers: [src/bnb/tool/hf_backup.py, src/bnb/tool/hf_offload.py]
reviewed: 2026-12-23 01:17
---

# Back up and offload checkpoints

Two commands copy the data directory to a Hugging Face repository. `bnb.tool.hf_backup`
uploads run folders and rating data and removes nothing locally. `bnb.tool.hf_offload`
decides which checkpoints stay on the local disk, uploads the rest and can then remove the
local copies that the repository holds. The data directory is `data/`{.plain} beside the
checkout unless `--data` names another.

## Print the plan first

Both commands print a plan without a token and without contacting the repository:

<!-- runnable -->
```bash
data="$(mktemp -d)"
mkdir -p "$data/runs/demo/checkpoints"
head -c 2048 /dev/zero > "$data/runs/demo/rl.pt"
head -c 2048 /dev/zero > "$data/runs/demo/checkpoints/rl_000000000128.pt"
uv run --no-sync python -m bnb.tool.hf_backup --data "$data" --dry-run
uv run --no-sync python -m bnb.tool.hf_offload --data "$data"
cat "$data/cache/offload-plan.tsv"
```

What to check:

- The backup's dry run prints one line per source (each folder under `runs/`{.plain} is
  one) with its file count and size, then the total. A file changed in the last
  `bnb.tool.hf_backup.SETTLE_SECONDS` seconds is left for the next backup, so the two files just made are not
  counted. A text file that the scan for secrets and personal data flags is listed as
  `withheld`.
- The offload's plan prints one line per area with the sizes kept and offloaded, and
  writes `cache/offload-plan.tsv`{.plain} under the data directory: one row per file with
  its size, `keep` or `offload`, the reason and its path in the repository.

## Upload

<!-- not-runnable: needs a Hugging Face token and uploads to the repository; run here with --dry-run and --help only -->
```bash
uv run --no-sync python -m bnb.tool.hf_backup
uv run --no-sync python -m bnb.tool.hf_offload --upload
```

Both read the token from the environment variable `HF_TOKEN` and print one line per
source or area. The backup exits with status 1 when a source failed and 2 without a
token. `src/bnb/tool/systemd/` holds the timer and service units that run the backup.

`--delete` is the offload's last step and the only one that removes local files; the
module's docstring gives the rule it applies and the files it never removes
(`bnb.tool.hf_offload`). Read the plan file before you add it.

## Every flag

The backup:

<!-- generated: backup-flags -->

The offload:

<!-- generated: offload-flags -->
