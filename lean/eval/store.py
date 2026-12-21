"""The result store: one SQLite file of agents, match conditions and games, and the Sobol
streams of the scripted search.

- agents: id (a short hash of the agent's identity: a scripted agent's full parameter vector
  with the rows' names; a network's checkpoint file hash, which weights and INFERENCE_VERSION),
  kind, and the vector or the path as JSON.
- conditions: id (a short hash of the game config, the seats' team sizes and GAME_VERSION), the
  version (that number) and the conditions as JSON.
  INFERENCE_VERSION and GAME_VERSION are integers in lean/eval/versions.py, raised by hand: the
  first when how a network acts changes (lean/model, lean/eval/runner.py), the second when what
  decides a game changes (lean/game, lean/scripted, lean/contract.py). Games under another
  number are kept but not mixed in. A quick test compares the current source hashes with the
  ones recorded next to the numbers and fails on a difference: `python -m lean.eval versions
  --bump inference|game --reason TEXT` (behaviour changed) or `versions --acknowledge --reason
  TEXT` (no behaviour change) records the hash and appends the line to lean/eval/VERSIONS.md.
  lean.eval.migrate rewrites a store made under the earlier hash-derived ids to these numbers.
- games: agent A, agent B, the team A played, conditions, result (0 A won, 1 B won, 2 a
  draw), length in ticks, the margin (seat A's surviving-ship fraction minus seat B's at the
  end; NULL for games stored before it), and each seat's style (lean.eval.style.MEASURES,
  columns `a_...` and `b_...`; NULL for games stored before the style counters or where
  undefined). Counts are a view (`counts`); a pairing is read in both orientations.
  `styles` is a view of each agent's style per conditions over all its games (either
  seat): means weighted by ship-minutes, two_circle by turning-fight time, hit_range by
  hits; the hit counts (hits, bullet_hits, collision_hits, tail_hits) are sums, tail_share =
  tail_hits / bullet_hits.
- sobol: a scrambled Sobol sequence per name: dimension, seed, points used.
"""

import dataclasses
import functools
import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import torch

from lean.eval.style import MEASURES
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION
from lean.scripted import PARAMETERS, ScriptedConfig
from lean.scripted.parameters import from_vector, vector

LEAN = Path(__file__).resolve().parent.parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (id TEXT PRIMARY KEY, kind TEXT NOT NULL, description TEXT NOT
NULL);
CREATE TABLE IF NOT EXISTS conditions (id TEXT PRIMARY KEY, version TEXT NOT NULL, description TEXT
NOT NULL);
CREATE TABLE IF NOT EXISTS games (
    agent_a TEXT NOT NULL, agent_b TEXT NOT NULL, side INTEGER NOT NULL, conditions TEXT NOT NULL,
    result INTEGER NOT NULL, length INTEGER NOT NULL, margin REAL, {style_columns}
);
CREATE INDEX IF NOT EXISTS games_by_pairing ON games (conditions, agent_a, agent_b);
CREATE VIEW IF NOT EXISTS counts AS
    SELECT conditions, agent_a, agent_b, COUNT(*) AS games, SUM(result = 0) AS wins, SUM(result = 2)
    AS draws,
           SUM(result = 1) AS losses, SUM(side = 0) AS as_team_zero, AVG(length) AS mean_length
    FROM games GROUP BY conditions, agent_a, agent_b;
{style_view}
CREATE TABLE IF NOT EXISTS sobol (name TEXT PRIMARY KEY, dimension INTEGER NOT NULL, seed INTEGER
NOT NULL,
                                  used INTEGER NOT NULL);
"""

STYLE_COLUMNS = tuple(f"{seat}_{name}" for seat in "ab" for name in MEASURES)
GAME_COLUMNS = (
    "agent_a",
    "agent_b",
    "side",
    "conditions",
    "result",
    "length",
    "margin",
    *STYLE_COLUMNS,
)
INSERT_GAME = (
    f"INSERT INTO games ({', '.join(GAME_COLUMNS)}) VALUES ({', '.join('?' * len(GAME_COLUMNS))})"
)


def _style_select(where: tuple[str, str] = ("", "")) -> str:
    """Per conditions and agent, the agent's style over its games from both seats; `where`
    an extra condition on seat A's and seat B's rows (such as "AND conditions = ?")."""
    seats = " UNION ALL ".join(
        f"SELECT conditions, agent_{seat} AS agent, "
        + ", ".join(f"{seat}_{name} AS {name}" for name in MEASURES)
        + f" FROM games WHERE {seat}_minutes IS NOT NULL {extra}"
        for seat, extra in zip("ab", where, strict=True)
    )
    weighted = ", ".join(
        f"SUM({name} * minutes) / SUM(minutes) AS {name}"
        for name in MEASURES
        if name
        not in (
            "minutes",
            "two_circle",
            "hits",
            "bullet_hits",
            "collision_hits",
            "tail_hits",
            "hit_range",
        )
    )
    return (
        "SELECT conditions, agent, COUNT(*) AS games, "
        "SUM(minutes) AS minutes, " + weighted + ", "
        "SUM(two_circle * turning * minutes) / SUM(CASE WHEN two_circle IS NOT NULL THEN turning * "
        "minutes END) "
        "AS two_circle, SUM(hits) AS hits, SUM(bullet_hits) AS bullet_hits, "
        "SUM(collision_hits) AS collision_hits, SUM(tail_hits) AS tail_hits, "
        "SUM(tail_hits) * 1.0 / NULLIF(SUM(bullet_hits), 0) AS tail_share, "
        "SUM(hit_range * hits) / SUM(CASE WHEN hit_range IS NOT NULL THEN hits END) "
        f"AS hit_range FROM ({seats}) GROUP BY {'agent' if where[0] else 'conditions, agent'}"
    )


def _style_view() -> str:
    """The `styles` view: per conditions and agent, the agent's games from both seats."""
    return "CREATE VIEW IF NOT EXISTS styles AS " + _style_select() + ";"


SCHEMA = SCHEMA.format(
    style_columns=", ".join(f"{column} REAL" for column in STYLE_COLUMNS), style_view=_style_view()
)


def short_hash(*parts) -> str:
    """12 hex digits of the SHA-256 of the parts' JSON."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class ScriptedAgent:
    """A scripted agent by its full parameter vector (lean.scripted.parameters.vector)."""

    values: tuple[float, ...]

    @classmethod
    def of(cls, config: ScriptedConfig | None = None) -> ScriptedAgent:
        return cls(vector(config or ScriptedConfig()))

    @property
    def id(self) -> str:
        return short_hash("scripted", dict(zip(PARAMETERS, self.values, strict=True)))

    def config(self) -> ScriptedConfig:
        return from_vector(self.values)

    def description(self) -> dict:
        return dict(zip(PARAMETERS, self.values, strict=True))


@dataclass(frozen=True)
class RandomAgent:
    """The random agent: a uniform joint action per ship and tick (lean.eval.runner.RANDOM)."""

    @property
    def id(self) -> str:
        return short_hash("random")

    def description(self) -> dict:
        return {"random": True}


@dataclass(frozen=True)
class NetworkAgent:
    """A network: a checkpoint (lean.learn.save_checkpoint) and which weights ("live", "ema",
    "uniform"); `ship_attention_nearest` (allies, enemies) runs it with that
    lean.model.ModelConfig setting in place of the checkpoint's (a different agent, with its
    own id; None, the default, keeps the checkpoint's config and the id it always had);
    `aggression` the aggression dial every ship of its team plays at (a network trained with
    the dial, ModelConfig.aggression_input; another network takes only 1): 1, the default,
    keeps the id the agent has without it, any other value is a different agent; `levels`
    the weight per varied level (LearnConfig.aggression_varied_levels order) every ship of
    its team plays at, for a network trained with weights per level
    (ModelConfig.aggression_level_inputs): None, the default, plays every weight at 1 with
    the id the agent has without it."""

    checkpoint: str
    weights: str = "ema"
    ship_attention_nearest: tuple[int, int] | None = None
    aggression: float = 1.0
    levels: tuple[float, ...] | None = None

    @property
    def id(self) -> str:
        parts = ["network", file_hash(self.checkpoint), self.weights, INFERENCE_VERSION]
        if self.ship_attention_nearest is not None:
            parts.append({"ship_attention_nearest": list(self.ship_attention_nearest)})
        if self.aggression != 1.0:
            parts.append({"aggression": self.aggression})
        if self.levels is not None:
            parts.append({"levels": list(self.levels)})
        return short_hash(*parts)

    def description(self) -> dict:
        description = {
            "checkpoint": str(self.checkpoint),
            "weights": self.weights,
            "file_hash": file_hash(self.checkpoint),
            "inference_version": INFERENCE_VERSION,
        }
        if self.ship_attention_nearest is not None:
            description["ship_attention_nearest"] = list(self.ship_attention_nearest)
        if self.aggression != 1.0:
            description["aggression"] = self.aggression
        if self.levels is not None:
            description["levels"] = list(self.levels)
        return description

    @classmethod
    def of(cls, description: dict) -> NetworkAgent:
        """The agent of a stored description (`description`'s dict)."""
        nearest = description.get("ship_attention_nearest")
        levels = description.get("levels")
        return cls(
            description["checkpoint"],
            description["weights"],
            None if nearest is None else (int(nearest[0]), int(nearest[1])),
            float(description.get("aggression", 1.0)),
            None if levels is None else tuple(float(weight) for weight in levels),
        )

    @property
    def label(self) -> str:
        """The weights, with the nearest-ship setting, the aggression dial and the level
        weights when set: "ema", "ema nearest=3,4", "ema aggression=2", "ema levels=2/1/1/1/0.5"."""
        parts = [self.weights]
        if self.ship_attention_nearest is not None:
            allies, enemies = self.ship_attention_nearest
            parts.append(f"nearest={allies},{enemies}")
        if self.aggression != 1.0:
            parts.append(f"aggression={self.aggression:g}")
        if self.levels is not None:
            parts.append("levels=" + "/".join(f"{weight:g}" for weight in self.levels))
        return " ".join(parts)


def network_agents(text: str, absolute: bool = False) -> list[NetworkAgent]:
    """The agents of
    `net:CHECKPOINT[:WEIGHTS[,WEIGHTS ...]][:nearest=ALLIES,ENEMIES][:aggression=A]
    [:levels=W1/W2/...]`: one per weights ("live", "ema", "uniform"; ema when none is given),
    each with the nearest-ship attention setting when given (NetworkAgent
    .ship_attention_nearest), the aggression dial A > 0 (NetworkAgent.aggression; 1 when not
    given) or the weights per level W > 0 (NetworkAgent.levels; all 1 when not given; levels=
    with every W 1 is the agent without it). `absolute`: the checkpoint path made absolute."""
    path, *options = text.removeprefix("net:").split(":")
    weights, nearest, aggression, levels = "ema", None, 1.0, None
    for index, option in enumerate(options):
        if option.startswith("nearest="):
            counts = option.removeprefix("nearest=").split(",")
            if len(counts) != 2:
                raise ValueError(f"nearest= takes ALLIES,ENEMIES, not {option!r} in {text!r}")
            nearest = (int(counts[0]), int(counts[1]))
        elif option.startswith("aggression="):
            aggression = float(option.removeprefix("aggression="))
            if not aggression > 0.0 or not math.isfinite(aggression):
                raise ValueError(f"aggression= takes a finite A > 0, not {option!r} in {text!r}")
        elif option.startswith("levels="):
            levels = tuple(float(weight) for weight in option.removeprefix("levels=").split("/"))
            if not all(weight > 0.0 and math.isfinite(weight) for weight in levels):
                raise ValueError(f"levels= takes finite W > 0, not {option!r} in {text!r}")
            if all(weight == 1.0 for weight in levels):
                levels = None
        elif index == 0 and option:
            weights = option
        elif option:
            raise ValueError(f"unknown network option {option!r} in {text!r}")
    if levels is not None and aggression != 1.0:
        raise ValueError(f"aggression= and levels= exclude each other, in {text!r}")
    if absolute:
        path = str(Path(path).absolute())
    return [NetworkAgent(path, name, nearest, aggression, levels) for name in weights.split(",")]


@functools.cache
def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def conditions_of(game_config, sizes: tuple[int, int]) -> tuple[str, dict]:
    """(id, description) of the match conditions: the game config, the team sizes of seats A
    and B, and GAME_VERSION."""
    description = {"game": dataclasses.asdict(game_config), "sizes": [int(sizes[0]), int(sizes[1])]}
    return short_hash(description, GAME_VERSION), description


class Store:
    """The SQLite file (created when missing)."""

    def __init__(self, path):
        self.connection = sqlite3.connect(str(path))
        # A job commits once per pairing (tens of thousands per call): write-ahead logging
        # with normal sync does not wait on the disk per commit (laptop NVMe: 3.5 ms against
        # 0.03 ms a commit). A power cut may lose the last commits, never the file.
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        # Stores from before the style counters: their games take the style columns as NULL.
        # Or from before a counter was added: any missing style column is added (NULL), and the
        # `styles` view is made again to read them.
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(games)")}
        if columns:
            with self.connection:
                if "margin" not in columns:
                    self.connection.execute("ALTER TABLE games ADD COLUMN margin REAL")
                for column in STYLE_COLUMNS:
                    if column not in columns:
                        self.connection.execute(f"ALTER TABLE games ADD COLUMN {column} REAL")
                self.connection.execute("DROP VIEW IF EXISTS styles")
        self.connection.executescript(SCHEMA)

    def add_agent(self, agent) -> str:
        kind = {ScriptedAgent: "scripted", RandomAgent: "random"}.get(type(agent), "network")
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO agents VALUES (?, ?, ?)",
                (agent.id, kind, json.dumps(agent.description())),
            )
        return agent.id

    def agent(self, agent_id: str):
        """The agent of an id (a ScriptedAgent or NetworkAgent), or None."""
        row = self.connection.execute(
            "SELECT kind, description FROM agents WHERE id = ?", (agent_id,)
        ).fetchone()
        if row is None:
            return None
        description = json.loads(row[1])
        if row[0] == "scripted":
            return ScriptedAgent(tuple(description[name] for name in PARAMETERS))
        if row[0] == "random":
            return RandomAgent()
        return NetworkAgent.of(description)

    def add_conditions(self, game_config, sizes) -> str:
        identity, description = conditions_of(game_config, sizes)
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO conditions VALUES (?, ?, ?)",
                (identity, GAME_VERSION, json.dumps(description)),
            )
        return identity

    def add_games(
        self,
        agent_a: str,
        agent_b: str,
        conditions: str,
        sides,
        results,
        lengths,
        styles=None,
        margins=None,
    ) -> None:
        """`styles`: per game a tuple of STYLE_COLUMNS' values (lean.eval.style.measures), or
        None (NULL style); `margins` per game seat A's margin, or None (NULL)."""
        styles = styles if styles is not None else [(None,) * len(STYLE_COLUMNS)] * len(sides)
        margins = margins if margins is not None else [None] * len(sides)
        rows = [
            (
                agent_a,
                agent_b,
                int(side),
                conditions,
                int(result),
                int(length),
                None if margin is None else float(margin),
                *style,
            )
            for side, result, length, style, margin in zip(
                sides, results, lengths, styles, margins, strict=True
            )
        ]
        with self.connection:
            self.connection.executemany(INSERT_GAME, rows)

    def styles(self, conditions: str, agents=None, mirrored: str | None = None) -> list[dict]:
        """The `styles` view's rows under the conditions (of `agents`' ids only, if given), as
        dicts: agent, games, minutes and lean.eval.style.MEASURES. With `mirrored` (the seats'
        team sizes swapped, for unequal sizes): each agent's games with seat A's ships only,
        from seat A under the conditions and seat B under the mirrored ones."""
        if mirrored is None or mirrored == conditions:
            cursor = self.connection.execute(
                "SELECT * FROM styles WHERE conditions = ?", (conditions,)
            )
        else:
            cursor = self.connection.execute(
                _style_select(("AND conditions = ?", "AND conditions = ?")), (conditions, mirrored)
            )
        names = [column[0] for column in cursor.description]
        rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
        return [row for row in rows if agents is None or row["agent"] in set(agents)]

    def counts(
        self, agent_a: str, agent_b: str, conditions: str, mirrored: str | None = None
    ) -> dict[str, int]:
        """A's games against B under the conditions, from both orientations: games, wins,
        draws, losses (A's) and A's games as team 0. `mirrored`: the conditions with the seats'
        team sizes swapped, where B-against-A games are stored (default `conditions`: equal
        sizes)."""
        mirrored = mirrored or conditions
        total = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "as_team_zero": 0}
        query = (
            "SELECT games, wins, draws, losses, as_team_zero FROM counts "
            "WHERE conditions = ? AND agent_a = ? AND agent_b = ?"
        )
        row = self.connection.execute(query, (conditions, agent_a, agent_b)).fetchone()
        if row is not None:
            for key, value in zip(total, row, strict=True):
                total[key] += value
        if agent_a != agent_b or mirrored != conditions:
            row = self.connection.execute(query, (mirrored, agent_b, agent_a)).fetchone()
            if row is not None:
                games, wins, draws, losses, as_team_zero = row
                total["games"] += games
                total["wins"] += losses
                total["draws"] += draws
                total["losses"] += wins
                total["as_team_zero"] += games - as_team_zero
        return total

    def pairing_totals(
        self, conditions: str, mirrored: str | None = None
    ) -> list[tuple[str, str, int, float]]:
        """(agent A, agent B, games, A's score: wins plus half the draws) of every stored
        orientation under the conditions, and the games under `mirrored` (the seats' team
        sizes swapped) turned round, so that agent A is always the side with seat A's ships."""
        query = (
            "SELECT agent_a, agent_b, games, wins + 0.5 * draws FROM counts WHERE conditions = ?"
        )
        rows = self.connection.execute(query, (conditions,)).fetchall()
        if mirrored is not None and mirrored != conditions:
            rows += [
                (b, a, games, games - score)
                for a, b, games, score in self.connection.execute(query, (mirrored,)).fetchall()
            ]
        return rows

    def sizes_played(self, game_config) -> list[tuple[int, int]]:
        """The seats' team sizes of every stored conditions of the game config under
        GAME_VERSION."""
        game_description = json.loads(json.dumps(dataclasses.asdict(game_config)))
        sizes = []
        for (description,) in self.connection.execute(
            "SELECT description FROM conditions WHERE version = ?", (GAME_VERSION,)
        ):
            description = json.loads(description)
            if description["game"] == game_description:
                sizes.append(tuple(description["sizes"]))
        return sorted(set(sizes))

    def total_games(self) -> int:
        return self.connection.execute("SELECT COUNT(*) FROM games").fetchone()[0]


class SobolStream:
    """A scrambled Sobol sequence that resumes: its seed and the points used are stored under
    its name, and `next(n)` continues where the last call stopped (the first points never
    change when the stream is extended)."""

    def __init__(self, store: Store, name: str, dimension: int, seed: int = 0):
        connection = store.connection
        row = connection.execute(
            "SELECT dimension, seed FROM sobol WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            with connection:
                connection.execute("INSERT INTO sobol VALUES (?, ?, ?, 0)", (name, dimension, seed))
        elif row[0] != dimension:
            raise ValueError(f"Sobol stream {name!r} has dimension {row[0]}, not {dimension}")
        else:
            seed = row[1]
        self.store, self.name, self.dimension, self.seed = store, name, dimension, seed

    @property
    def used(self) -> int:
        return self.store.connection.execute(
            "SELECT used FROM sobol WHERE name = ?", (self.name,)
        ).fetchone()[0]

    def next(self, count: int) -> torch.Tensor:
        """The next `count` points, (count, dimension) float64 in [0, 1)."""
        used = self.used
        engine = torch.quasirandom.SobolEngine(self.dimension, scramble=True, seed=self.seed)
        engine.fast_forward(used)
        points = engine.draw(count, dtype=torch.float64)
        with self.store.connection:
            self.store.connection.execute(
                "UPDATE sobol SET used = ? WHERE name = ?", (used + count, self.name)
            )
        return points
