#!/bin/bash
# Item 20 step 1, second part: the best k (4) at fire_tolerance 2, 4 and 8 (step one's Elo rose
# with the window): mirrors as step1.sh, then each new variant against every other agent
# (adaptive, --against-first), the Elo and styles of all. Same store as step1.sh.
set -u
cd /home/vizia/avesnova/boost-and-broadside/v2-trigger20
HERE=docs/rewrite/sections/trigger-20
OUT=/home/vizia/avesnova/boost-and-broadside/data/trigger-20
export PYTHONPATH=.
NEW="new-k4-t2 new-k4-t4 new-k4-t8"
ALL="old-t1 old-t3 old-t6 old-t10 new-k0 new-k1 new-k2 new-k4 $NEW"
echo "$(date +%H:%M:%S) start; power $(powerprofilesctl get); load $(cut -d' ' -f1-3 /proc/loadavg)"
for v in $NEW; do
  for size in 4 1; do
    target="$OUT/mirror/${v}_${size}v${size}.json"
    [ -f "$target" ] && continue
    envs=2048; [ "$size" = 1 ] && envs=4096
    echo "$(date +%H:%M:%S) mirror $v ${size}v${size} ($envs games)"
    uv run --no-sync python $HERE/behaviour.py --agent $HERE/variants/$v.json --size $size \
      --envs $envs --device cuda --out "$OUT/mirror" | tail -1 || echo "FAILED mirror $v $size"
  done
done
agents_of() { for v in "$@"; do echo -n " scripted:$HERE/variants/$v.json"; done; }
for size in 4 1; do
  for v in $NEW; do
    others=$(for o in $ALL; do [ "$o" != "$v" ] && echo -n "$o "; done)
    echo "$(date +%H:%M:%S) $v against all ${size}v${size}"
    uv run --no-sync python -m lean.eval play "$OUT/elo.sqlite" $(agents_of $v $others) \
      --against-first --sizes $size $size --target-error 0.03 --budget 12000 --envs 2048 \
      || echo "FAILED $v $size"
  done
  uv run --no-sync python -m lean.eval elo "$OUT/elo.sqlite" --sizes $size $size \
    > "$OUT/elo2_${size}v${size}.txt"
  uv run --no-sync python -m lean.eval styles "$OUT/elo.sqlite" $(agents_of $ALL) --sizes $size $size \
    > "$OUT/styles2_${size}v${size}.txt"
  cat "$OUT/elo2_${size}v${size}.txt"
done
echo "$(date +%H:%M:%S) done; load $(cut -d' ' -f1-3 /proc/loadavg)"
