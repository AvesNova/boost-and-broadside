#!/usr/bin/env bash
# Set up a fresh GPU node (a 5090 box, an HPC node) to train the lean core, and install a
# service that resumes the run after a restart.
#
#   bash node_setup.sh                      # clone, uv sync, cache, smoke test, service files
#   TEAM_SIZE=64 START=1 bash node_setup.sh # ... and start (or queue) the 64v64 run
#
# Settings (environment variables, all optional):
#   REPO_URL   git@github.com:AvesNova/boost-and-broadside.git
#   BRANCH     core
#   WORK       $HOME/bnb: the checkout ($WORK/repo), the runs ($WORK/runs), the caches
#   CACHE      $WORK/cache/inductor: TORCHINDUCTOR_CACHE_DIR (must be on a disk, not tmpfs:
#              a warm cache skips most of the ~2 minute compile, and /tmp is wiped at reboot)
#   TEAM_SIZE  16: ships per team of the run the service trains (16v16; 64 for 64v64)
#   RUN        $WORK/runs/specialist-${TEAM_SIZE}v${TEAM_SIZE}: the run's directory
#   TRAIN_ARGS extra arguments of a fresh run's `python -m lean.train` (e.g. "--wandb offline")
#   STOP_SECONDS 3600: how long a stop may take (the trainer finishes its update, then
#              writes a checkpoint; a 64v64 update is long)
#   START      0: 1 starts the service (systemd) or submits the job (Slurm) at the end
#   SKIP_SMOKE 0: 1 skips the smoke test; SKIP_SYNC 0: 1 keeps the checkout's .venv as it is
#
# What it leaves in $WORK: env.sh (the run's environment), run.sh (start, or resume from the
# run's latest checkpoint), and, where the node has them, a systemd user unit `bnb-train`
# (restarts on failure and at boot) and a Slurm batch file train.sbatch (requeues itself when
# preempted or timed out). All three run run.sh, so a restart always resumes.
set -euo pipefail

REPO_URL=${REPO_URL:-git@github.com:AvesNova/boost-and-broadside.git}
BRANCH=${BRANCH:-core}
WORK=${WORK:-$HOME/bnb}
CACHE=${CACHE:-$WORK/cache/inductor}
TEAM_SIZE=${TEAM_SIZE:-16}
RUN=${RUN:-$WORK/runs/specialist-${TEAM_SIZE}v${TEAM_SIZE}}
TRAIN_ARGS=${TRAIN_ARGS:-}
STOP_SECONDS=${STOP_SECONDS:-3600}
START=${START:-0}
SKIP_SMOKE=${SKIP_SMOKE:-0}
SKIP_SYNC=${SKIP_SYNC:-0}
REPO=$WORK/repo

say() { printf '\n== %s\n' "$*"; }

say "directories under $WORK"
mkdir -p "$WORK/runs" "$CACHE" "$WORK/logs"

# The compile cache must survive a reboot: refuse a memory-backed file system.
cache_type=$(df --output=fstype "$CACHE" | tail -1)
case "$cache_type" in
tmpfs | ramfs | devtmpfs)
    echo "CACHE=$CACHE is on $cache_type (memory, lost at reboot): set CACHE to a disk path" >&2
    exit 1
    ;;
esac
echo "compile cache: $CACHE ($cache_type, $(df -h --output=avail "$CACHE" | tail -1 | tr -d ' ') free)"

say "uv"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

say "repository $REPO_URL ($BRANCH)"
if [ -d "$REPO/.git" ]; then
    git -C "$REPO" fetch origin "$BRANCH"
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" merge --ff-only FETCH_HEAD
else
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
git -C "$REPO" log --oneline -1

say "environment (uv sync: Python 3.14, torch 2.15 cu132 from the lock)"
cd "$REPO"
if [ "$SKIP_SYNC" != 1 ]; then
    uv sync --frozen
fi

cat >"$WORK/env.sh" <<ENV
# The lean core's environment on this node (written by lean/tool/node_setup.sh).
export PATH="\$HOME/.local/bin:\$PATH"
export PYTHONPATH="$REPO:$REPO/src"
export TORCHINDUCTOR_CACHE_DIR="$CACHE"
export TRITON_CACHE_DIR="$CACHE/triton"
export BNB_REPO="$REPO"
export BNB_RUN="$RUN"
export BNB_TEAM_SIZE="$TEAM_SIZE"
export BNB_TRAIN_ARGS="$TRAIN_ARGS"
ENV
# shellcheck disable=SC1091
. "$WORK/env.sh"

cat >"$WORK/run.sh" <<'RUNNER'
#!/usr/bin/env bash
# Start the run, or resume it from its latest checkpoint (written by node_setup.sh).
# SIGTERM is the trainer's graceful stop: it finishes the update, writes a checkpoint, exits 0.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$BNB_REPO"
if compgen -G "$BNB_RUN/checkpoints/*.pt" >/dev/null; then
    echo "run.sh: resuming $BNB_RUN"
    exec uv run --no-sync python -m lean.train --resume "$BNB_RUN"
fi
echo "run.sh: starting $BNB_RUN at ${BNB_TEAM_SIZE}v${BNB_TEAM_SIZE}"
# shellcheck disable=SC2086
exec uv run --no-sync python -m lean.train --team-size "$BNB_TEAM_SIZE" --auto-size \
    --out "$BNB_RUN" $BNB_TRAIN_ARGS
RUNNER
chmod +x "$WORK/run.sh"

say "GPU"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "no nvidia-smi on this node"
fi
uv run --no-sync python - <<'PY'
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(0), f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
PY

if [ "$SKIP_SMOKE" != 1 ]; then
    say "smoke test: BC then RL, a few tiny eager updates on the CPU"
    OMP_NUM_THREADS=4 uv run --no-sync python -m lean.train --smoke --device cpu --wandb off |
        grep -E "^(bc|rl) update [0-9]+ steps" | cut -c1-100
    if uv run --no-sync python -c "import torch, sys; sys.exit(not torch.cuda.is_available())"; then
        say "smoke test: the same on the GPU at ${TEAM_SIZE}v${TEAM_SIZE}"
        uv run --no-sync python -m lean.train --smoke --team-size "$TEAM_SIZE" --wandb off |
            grep -E "^(bc|rl) update [0-9]+ steps" | cut -c1-100
        say "memory probe at ${TEAM_SIZE}v${TEAM_SIZE} (the layout a fresh run will take)"
        uv run --no-sync python -m lean.learn.autosize --team-size "$TEAM_SIZE"
    else
        echo "no GPU visible: skipped the GPU smoke test and the memory probe"
    fi
    echo "smoke test passed"
fi

say "service"
unit_directory=$HOME/.config/systemd/user
if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
    mkdir -p "$unit_directory"
    cat >"$unit_directory/bnb-train.service" <<UNIT
[Unit]
Description=boost-and-broadside lean training (${TEAM_SIZE}v${TEAM_SIZE}), resumed on restart
After=network-online.target

[Service]
ExecStart=$WORK/run.sh
WorkingDirectory=$REPO
# A crash (a non-zero exit, a kill) restarts and resumes; a graceful stop (exit 0) does not.
Restart=on-failure
RestartSec=30
# SIGTERM to the trainer only; it finishes its update and writes a checkpoint first.
KillMode=mixed
TimeoutStopSec=$STOP_SECONDS
StandardOutput=append:$WORK/logs/train.log
StandardError=append:$WORK/logs/train.log

[Install]
WantedBy=default.target
UNIT
    systemctl --user daemon-reload
    systemctl --user enable bnb-train.service
    # The user's services start at boot, without a login.
    loginctl enable-linger "$USER" 2>/dev/null ||
        echo "could not enable linger: the service starts at boot only after 'sudo loginctl enable-linger $USER'"
    echo "systemd user unit bnb-train installed and enabled (log: $WORK/logs/train.log)"
    echo "  start: systemctl --user start bnb-train    stop (checkpoint): systemctl --user stop bnb-train"
    if [ "$START" = 1 ]; then
        systemctl --user start bnb-train.service
        echo "started"
    fi
else
    echo "no systemd user session here (an HPC login node?): no unit installed"
fi

if command -v sbatch >/dev/null; then
    cat >"$WORK/train.sbatch" <<SBATCH
#!/usr/bin/env bash
#SBATCH --job-name=bnb-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=$WORK/logs/train.log
# SIGTERM to this script $STOP_SECONDS s before the time limit (and at a preemption): it is
# passed to the trainer, which checkpoints and exits 0; the job then requeues itself and
# run.sh resumes. A finished run exits 0 without a signal and is not requeued.
#SBATCH --signal=B:TERM@$STOP_SECONDS
stopped=0
trap 'stopped=1; kill -TERM "\$trainer" 2>/dev/null' TERM
"$WORK/run.sh" &
trainer=\$!
status=0
wait "\$trainer" || status=\$?
if [ "\$stopped" = 1 ]; then
    wait "\$trainer" || status=\$?
    scontrol requeue "\$SLURM_JOB_ID"
fi
exit "\$status"
SBATCH
    echo "Slurm batch file $WORK/train.sbatch (edit its #SBATCH lines for this cluster)"
    echo "  submit: sbatch $WORK/train.sbatch"
    if [ "$START" = 1 ]; then
        sbatch "$WORK/train.sbatch"
    fi
fi

say "done"
echo "by hand: $WORK/run.sh    (starts, or resumes $RUN)"
