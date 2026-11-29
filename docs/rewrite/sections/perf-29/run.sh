#!/bin/bash
# One GPU job as a systemd user unit in bnb.slice under the GPU lock, output to DATA/perf29/logs/UNIT.log.
#   docs/rewrite/sections/perf-29/run.sh NAME script.py [args...]   (run from the worktree)
set -e
unit="bnb-29-$1"; shift
data=/home/vizia/avesnova/boost-and-broadside/data
systemctl --user reset-failed "$unit" 2>/dev/null || true
log="$data/perf29/logs/$unit.log"
mkdir -p "$data/perf29/logs"
systemd-run --user --slice=bnb.slice --unit "$unit" -p WorkingDirectory="$PWD" -p RuntimeMaxSec=3600 \
  --setenv=PYTHONPATH=. --setenv=PATH="$PATH" --setenv=WANDB_MODE=disabled \
  -p StandardOutput=append:"$log" -p StandardError=append:"$log" \
  /usr/bin/flock "$data/gpu.lock" bash -c "${PYTHON:-uv run --no-sync python} $*"
echo "$log"
