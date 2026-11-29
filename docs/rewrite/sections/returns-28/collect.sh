#!/bin/bash
# The three collections, one after another (CPU, the resource slice). Bounded: TICKS each.
set -e
cd "$(dirname "$0")/../../../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. TMPDIR=/home/vizia/avesnova/boost-and-broadside/data/cache/tmp
D=/home/vizia/avesnova/boost-and-broadside/data/returns-28
for spec in "4 256 7000" "1 512 6000" "16 48 6000"; do
  set -- $spec
  systemd-run --user --scope --slice=bnb.slice -q .venv/bin/python \
    docs/rewrite/sections/returns-28/collect.py $1 $2 $3 $D/team$1.pt
done
