# Evaluator versions

Numbers in `lean/eval/versions.py`; change them only with `python -m lean.eval versions`.
`inference`: how a network agent acts (lean/model, lean/eval/runner.py). `game`: what decides a
game (lean/game, lean/scripted, lean/contract.py). Lines of "no behaviour change" keep the number
and record the new source hash.

| kind | version | commit | reason |
| --- | --- | --- | --- |
| inference | 1 | bbdb02f7 | the merged tree of origin/core defines version 1 |
| game | 1 | bbdb02f7 | the merged tree of origin/core defines version 1 |
