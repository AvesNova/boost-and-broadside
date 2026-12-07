"""Durable SD-Elo batches on the existing rolling evaluation runner."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median

import torch
from scipy.special import expit
from torch._dynamo.utils import counters

from lean.eval import Evaluator, NetworkAgent, Store, runner, style
from lean.eval.sd_elo import Fit, Pairing
from lean.eval.store import INSERT_GAME

SEGMENT = 32
DEFAULT_BUCKETS = {
    2: (512, 1536),
    4: (512, 1536),
    8: (512, 2304),
    16: (512, 2304),
    32: (256, 2304),
    64: (128, 3072),
    128: (64, 3072),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sd_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    bucket INTEGER NOT NULL,
    roster TEXT NOT NULL,
    envs INTEGER NOT NULL,
    tick_cutoff INTEGER,
    seed INTEGER,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    metrics TEXT
);
CREATE TABLE IF NOT EXISTS sd_games (
    batch_id INTEGER NOT NULL,
    game_index INTEGER NOT NULL,
    expected_score REAL,
    result INTEGER NOT NULL,
    agent_a TEXT,
    agent_b TEXT,
    conditions TEXT,
    side INTEGER,
    purpose TEXT,
    PRIMARY KEY (batch_id, game_index),
    FOREIGN KEY (batch_id) REFERENCES sd_batches(id)
);
"""


@dataclass(frozen=True)
class Game:
    cell: Pairing
    side: int
    purpose: str | None = None


class Archive:
    """A single writer holds the worker lock for this archive; outcomes and IDs commit together."""

    def __init__(self, store: Store):
        self.store = store
        self.db = store.connection
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        # Early SD-Elo test batches stored only forecast and outcome metadata.
        columns = {column[1] for column in self.db.execute("PRAGMA table_info(sd_games)")}
        with self.db:
            for name, datatype in (
                ("agent_a", "TEXT"),
                ("agent_b", "TEXT"),
                ("conditions", "TEXT"),
                ("side", "INTEGER"),
                ("purpose", "TEXT"),
            ):
                if name not in columns:
                    self.db.execute(f"ALTER TABLE sd_games ADD COLUMN {name} {datatype}")

    def interrupt_incomplete(self) -> int:
        with self.db:
            return self.db.execute(
                "UPDATE sd_batches SET status='interrupted' WHERE status='running'"
            ).rowcount

    def start(self, kind, bucket, roster, envs, cutoff, seed_base) -> tuple[int, int]:
        with self.db:
            cursor = self.db.execute(
                """INSERT INTO sd_batches (kind,bucket,roster,envs,tick_cutoff,status,created)
                   VALUES (?,?,?,?,?,'running',?)""",
                (kind, bucket, json.dumps(roster), envs, cutoff, time.time()),
            )
            batch = int(cursor.lastrowid)
            seed = int(seed_base) + batch
            self.db.execute("UPDATE sd_batches SET seed=? WHERE id=?", (seed, batch))
        return batch, seed

    def finish(self, batch: int, metrics: dict) -> None:
        with self.db:
            self.db.execute(
                "UPDATE sd_batches SET status='completed', metrics=? WHERE id=?",
                (json.dumps(metrics), batch),
            )

    def save(self, batch: int, games, records: runner.Records, conditions, forecast, tick) -> int:
        saved = 0
        with self.db:
            rows = zip(
                records.index.tolist(),
                records.result.tolist(),
                records.length.tolist(),
                records.margin.tolist(),
                style.measures(records.style, tick),
                strict=True,
            )
            for index, result, length, margin, measures in rows:
                game = games[index]
                a, b, n, m = game.cell
                written = self.db.execute(
                    """INSERT INTO sd_games
                       (batch_id,game_index,expected_score,result,agent_a,agent_b,conditions,side,
                        purpose)
                       VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(batch_id, game_index) DO NOTHING""",
                    (
                        batch,
                        index,
                        forecast.get(game.cell),
                        result,
                        a,
                        b,
                        conditions[n, m],
                        game.side,
                        game.purpose,
                    ),
                )
                if written.rowcount:
                    self.db.execute(
                        INSERT_GAME,
                        (a, b, game.side, conditions[n, m], result, length, margin, *measures),
                    )
                    saved += 1
        return saved

    def history(self) -> list[dict]:
        """Completed collection batches. Validation and interrupted runs earn no floor credit."""
        return [
            dict(bucket=bucket, roster=json.loads(roster), **json.loads(metrics))
            for bucket, roster, metrics in self.db.execute(
                """SELECT bucket,roster,metrics FROM sd_batches
                   WHERE kind='collect' AND status='completed' ORDER BY id"""
            )
        ]

    def costs(self) -> dict[int, float]:
        by_bucket = {}
        for batch in self.history():
            by_bucket.setdefault(batch["bucket"], []).append(batch["seconds"] / batch["games"])
        return {bucket: median(seconds[-5:]) for bucket, seconds in by_bucket.items()}


def checkpoints(pool, extra, exclude=()) -> dict[str, NetworkAgent]:
    """Resolve every compatible stored identity with a readable checkpoint, plus explicit ones:
    `extra` holds paths (the EMA weights) or (path, weights) pairs (weights "ema", "live" or
    "uniform"; sd_cli's `--checkpoint PATH[:WEIGHTS]`). `exclude`, in the same form, removes
    those policies from the catalog (they stay in the fit; sd_cli's `--exclude`)."""
    from pathlib import Path

    agents = {}
    for identity, specs in pool.agents.items():
        for spec in specs:
            if not Path(spec["checkpoint"]).is_file():
                continue
            agent = NetworkAgent(spec["checkpoint"], spec["weights"])
            if agent.id == identity:
                agents[identity] = agent
                break
    for item in extra:
        path, weights = item if isinstance(item, tuple) else (item, "ema")
        agent = NetworkAgent(str(Path(path).resolve()), weights)
        agents[agent.id] = agent
    for item in exclude:
        path, weights = item if isinstance(item, tuple) else (item, "ema")
        agents.pop(NetworkAgent(str(Path(path).resolve()), weights).id, None)
    return agents


class Worker:
    def __init__(self, archive: Archive, game, device: str, report: Callable):
        self.archive = archive
        self.eval = Evaluator(archive.store, game, device=device)
        self.report = report

    def play(
        self,
        *,
        kind: str,
        bucket: int,
        envs: int,
        cutoff: int | None,
        roster,
        agents: dict[str, NetworkAgent],
        fit: Fit,
        seed_base: int,
        draw: Callable[[int], list[Game]] | None = None,
        fixed: list[Game] | None = None,
    ) -> tuple[int, dict]:
        started = time.monotonic()
        graph_start = counters["stats"]["unique_graphs"]
        hit_start = counters["inductor"]["fxgraph_cache_hit"]
        miss_start = counters["inductor"]["fxgraph_cache_miss"]
        batch, seed = self.archive.start(kind, bucket, roster, envs, cutoff, seed_base)
        self.report(
            "batch_started", batch=batch, kind=kind, bucket=bucket, roster=roster, seed=seed
        )
        index = {identity: i for i, identity in enumerate(roster)}
        self.eval.policies = {a: p for a, p in self.eval.policies.items() if a in index}
        loaded = []
        for identity in roster:
            agent = agents[identity]
            loaded.append(self.eval.policy(agent))
            self.archive.store.add_agent(agent)
        if self.eval.device.type == "cuda":
            torch.cuda.synchronize(self.eval.device)
        loaded_s = time.monotonic() - started
        table = self.eval.scripted_table({})
        games, conditions, forecast = [], {}, {}
        sampled_counts: Counter = Counter()
        allocation: Counter = Counter()
        sampling_s = 0.0
        deal_rows = math.ceil(0.125 * envs)

        def queue(entries: list[Game]) -> runner.Queue:
            rows = []
            for game in entries:
                a, b, n, m = game.cell
                if not bucket // 2 < n + m <= bucket:
                    raise ValueError(f"game {game.cell} is outside the {bucket}-ship bucket")
                if (n, m) not in conditions:
                    conditions[n, m] = self.archive.store.add_conditions(
                        self.eval.game_config, (n, m)
                    )
                if game.cell not in forecast:
                    known = a in fit.design.low_slopes and b in fit.design.low_slopes
                    if fit.usable and known:
                        forecast[game.cell] = float(expit(fit.design.row(a, b, n, m) @ fit.beta))
                    else:
                        forecast[game.cell] = None
                rows.append((0, 0, game.side, n, m, index[a], index[b]))
            games.extend(entries)
            columns = torch.tensor(rows, dtype=torch.long).reshape(-1, 7)
            return runner.Queue(*columns.unbind(-1))

        def sample(count: int) -> runner.Queue:
            nonlocal sampling_s
            before = time.monotonic()
            selected = draw(count)
            if len(selected) != count:
                raise ValueError("the sampler did not supply the requested games")
            sampling_s += time.monotonic() - before
            return queue(selected)

        ticks = first = busy = saved = 0
        cutoff_s = first_segment_s = first_game_s = None
        play_started = last_report = time.monotonic()

        def progress(taken, active, _elapsed):
            nonlocal ticks, first, busy, cutoff_s, first_segment_s, last_report
            now = time.monotonic()
            ticks += SEGMENT
            first, busy = taken, active
            if ticks == SEGMENT:
                first_segment_s = now - play_started
            if cutoff is not None and ticks == cutoff:
                cutoff_s = now - play_started
            if now - last_report >= 30:
                self.report(
                    "batch_progress",
                    batch=batch,
                    ticks=ticks,
                    started=first,
                    busy=busy,
                    saved=saved,
                    phase="drain" if cutoff_s is not None else "play",
                )
                last_report = now

        def commit(records):
            nonlocal saved, first_game_s
            saved += self.archive.save(
                batch, games, records, conditions, forecast, self.eval.game_config.tick_length
            )
            for index in records.index.tolist():
                game = games[index]
                sampled_counts[game.cell] += 1
                allocation[game.purpose or ("information" if kind == "collect" else kind)] += 1
            if first_game_s is None:
                first_game_s = time.monotonic() - play_started

        def refill(_records):
            remaining = len(games) - first
            return sample(2 * deal_rows - remaining) if remaining < deal_rows else queue([])

        if (draw is None) == (fixed is None):
            raise ValueError("supply either a sampler or a fixed list of games")
        opening = queue(fixed) if fixed is not None else sample(envs + 2 * deal_rows)
        play_started = time.monotonic()
        outcome = runner.play(
            self.eval.game_config,
            opening,
            table,
            [policy for policy, _ in loaded],
            bf16=[precision for _, precision in loaded],
            envs=envs,
            minimum_envs=envs,
            segment=SEGMENT,
            compiled=self.eval.compiled,
            seed=seed,
            batched=False,
            progress=progress,
            refill=refill if draw is not None else None,
            ship_capacity=bucket,
            tick_cutoff=cutoff,
            on_records=commit,
            scripted_seats=False,
        )
        if saved != int((outcome.result >= 0).sum()) or saved != first or busy:
            raise RuntimeError(f"batch {batch} failed outcome reconciliation: {saved=}, {first=}")
        if fixed is not None and saved != len(fixed):
            raise RuntimeError(f"fixed batch {batch} ended before all games finished")
        seconds = time.monotonic() - started
        equal = sum(count for (*_, n, m), count in sampled_counts.items() if n == m)
        policy_games = Counter()
        for (a, b, _, _), count in sampled_counts.items():
            for member in {a, b}:
                policy_games[member] += count
        metrics = dict(
            games=saved,
            seconds=seconds,
            games_s=saved / seconds,
            ticks=ticks,
            occupied_ticks=int(outcome.length.sum()),
            occupancy=int(outcome.length.sum()) / (envs * ticks),
            distinct_cells=len(sampled_counts),
            policy_games=dict(policy_games),
            equal=equal,
            unequal=saved - equal,
            allocation=dict(allocation),
            load_s=loaded_s,
            first_segment_s=first_segment_s,
            first_game_s=first_game_s,
            sampling_s=sampling_s,
            drain_s=time.monotonic() - play_started - cutoff_s if cutoff_s is not None else None,
            graphs=counters["stats"]["unique_graphs"] - graph_start,
            compile_hits=counters["inductor"]["fxgraph_cache_hit"] - hit_start,
            compile_misses=counters["inductor"]["fxgraph_cache_miss"] - miss_start,
        )
        self.archive.finish(batch, metrics)
        self.report("batch_completed", batch=batch, kind=kind, bucket=bucket, **metrics)
        return batch, metrics
