"""Arm 4's per-update league metrics from the run's local W&B file (league item 32).

    uv run --no-sync python docs/rewrite/sections/league-32/history.py RUN.wandb OUT.json

Writes [{step, key: value}] of every league/* and game/length key, one row per history record.
"""

import json
import sys

from wandb.proto import wandb_internal_pb2

BLOCK, HEADER = 32768, 7


def records(path):
    """The W&B transaction log's records (a LevelDB-style log after a 7-byte file header:
    32 KiB blocks of chunks, each a crc32c (4), length (2), type (1: full, 2 first, 3
    middle, 4 last))."""
    data = open(path, "rb").read()
    position, pending = HEADER, b""
    while position + HEADER <= len(data):
        left = BLOCK - position % BLOCK
        if left < HEADER:
            position += left
            continue
        length = int.from_bytes(data[position + 4 : position + 6], "little")
        kind = data[position + 6]
        chunk = data[position + HEADER : position + HEADER + length]
        position += HEADER + length
        if kind == 0 and length == 0:
            position += BLOCK - position % BLOCK if position % BLOCK else 0
            continue
        if kind == 1:
            yield chunk
        elif kind == 2:
            pending = chunk
        elif kind == 3:
            pending += chunk
        elif kind == 4:
            yield pending + chunk


rows = []
for data in records(sys.argv[1]):
    record = wandb_internal_pb2.Record()
    record.ParseFromString(data)
    if record.WhichOneof("record_type") != "history":
        continue
    row = {}
    for item in record.history.item:
        key = item.key or "/".join(item.nested_key)
        if key.startswith(("league", "game/length", "_step", "global")):
            row[key] = json.loads(item.value_json)
    rows.append(row)
json.dump(rows, open(sys.argv[2], "w"))
print(len(rows), "rows")
