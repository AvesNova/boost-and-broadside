import json
import math

import pytest

from lean.eval import leaderboard
from lean.eval.leaderboard import YARDSTICK, agent_id, fit_size, publish
from lean.eval.rating import ELO_PER_NAT
from lean.eval.sd_elo import Pool
from lean.eval.store import NetworkAgent, Store
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION
from lean.game import GameConfig

# True Elo of the synthetic members; the yardstick is the anchor at 1000.
TRUE_ELO = {YARDSTICK: 1000.0, "strong": 1300.0, "middle": 1150.0, "weak": 850.0}
GAMES = 4000


def network(store: Store, identity: str, version: int = INFERENCE_VERSION) -> None:
    description = dict(checkpoint=f"/runs/{identity}.pt", weights="ema", inference_version=version)
    with store.connection:
        store.connection.execute(
            "INSERT INTO agents VALUES (?, 'network', ?)", (identity, json.dumps(description))
        )


def scripted(store: Store) -> None:
    with store.connection:
        store.connection.execute("INSERT INTO agents VALUES (?, 'scripted', '{}')", (YARDSTICK,))


def play(store: Store, a: str, b: str, conditions: str, wins: int, losses: int, draws=0):
    """Stores the games of A against B: `wins`, then `losses`, then `draws`, sides alternating."""
    results = [0] * wins + [1] * losses + [2] * draws
    store.add_games(a, b, conditions, [i % 2 for i in range(len(results))], results, results)


def expected_wins(a: str, b: str, games: int = GAMES) -> int:
    gap = (TRUE_ELO[a] - TRUE_ELO[b]) / ELO_PER_NAT
    return round(games / (1 + math.exp(-gap)))


def synthetic_pool(directory, size: int = 4) -> None:
    """Two store files: the size's round robin at the true ratings split across them, and
    games the size fit must leave out (another size, an old game version, an old network)."""
    game = GameConfig()
    members = list(TRUE_ELO)
    for index, name in enumerate(("store-4v4.sqlite", "store-sd-elo.sqlite")):
        store = Store(directory / name)
        scripted(store)
        for member in members[1:]:
            network(store, member)
        network(store, "old", INFERENCE_VERSION - 1)
        equal = store.add_conditions(game, (size, size))
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if (i + members.index(b)) % 2 == index:
                    wins = expected_wins(a, b)
                    play(store, a, b, equal, wins, GAMES - wins)
        other = store.add_conditions(game, (size * 2, size * 2))
        play(store, "weak", "strong", other, 50, 0)
        play(store, "old", YARDSTICK, equal, 50, 0)
        store.connection.execute(
            "INSERT INTO conditions SELECT 'old_game', ?, description FROM conditions WHERE id = ?",
            (GAME_VERSION - 1, equal),
        )
        play(store, "weak", YARDSTICK, "old_game", 50, 0)
        store.connection.commit()
        store.connection.close()


def test_pool_reads_scripted_agents_and_filters_versions(tmp_path):
    synthetic_pool(tmp_path)
    pool = Pool.read(tmp_path, GameConfig())
    assert pool.kinds[YARDSTICK] == "scripted"
    assert "old" not in pool.kinds and "old" not in pool.agents
    assert YARDSTICK not in pool.agents  # agents holds the networks' descriptions
    sizes = {(n, m) for _, _, n, m in pool.counts}
    assert sizes == {(4, 4), (8, 8)}
    assert any(YARDSTICK in key[:2] for key in pool.counts)
    # Old-version games (old network, old game version) are not counted.
    equal = leaderboard.size_counts(pool, 4)
    assert sum(map(sum, equal.values())) == 6 * GAMES


def test_size_fit_anchors_the_yardstick_and_recovers_the_gaps(tmp_path):
    synthetic_pool(tmp_path)
    pool = Pool.read(tmp_path, GameConfig())
    result = fit_size(pool, 4)
    assert result.usable and not result.unratable
    assert result.games == 6 * GAMES
    assert result.rating(YARDSTICK) == (1000.0, 0.0)
    for member, elo in TRUE_ELO.items():
        assert result.rating(member)[0] == pytest.approx(elo, abs=2.0)
    gap, error = result.gap("strong", "middle")
    assert gap == pytest.approx(150.0, abs=2.0)
    # The gap's error comes from the joint covariance: below the independent sum.
    errors = [result.rating(member)[1] for member in ("strong", "middle")]
    assert 0 < error < math.hypot(*errors)
    # A gap to the anchor has the member's own error.
    assert result.gap("weak", YARDSTICK)[1] == pytest.approx(result.rating("weak")[1])
    assert result.member_games()[YARDSTICK] == 3 * GAMES


def test_size_fit_counts_a_draw_as_half_a_win(tmp_path):
    store = Store(tmp_path / "store-1v1.sqlite")
    scripted(store)
    network(store, "even")
    network(store, "other")
    conditions = store.add_conditions(GameConfig(), (1, 1))
    play(store, "even", YARDSTICK, conditions, 30, 30, draws=40)
    play(store, "other", YARDSTICK, conditions, 70, 30)
    play(store, "other", "even", conditions, 60, 40)
    store.connection.close()
    result = fit_size(Pool.read(tmp_path, GameConfig()), 1)
    assert result.rating("even")[0] == pytest.approx(1000.0, abs=25.0)
    assert result.rating("other")[0] > result.rating("even")[0]


def test_size_fit_lists_unratable_members_with_their_games(tmp_path):
    store = Store(tmp_path / "store-4v4.sqlite")
    scripted(store)
    for member in ("a", "b", "sweeper", "island", "partner"):
        network(store, member)
    conditions = store.add_conditions(GameConfig(), (4, 4))
    play(store, "a", YARDSTICK, conditions, 60, 40)
    play(store, "b", YARDSTICK, conditions, 45, 55)
    play(store, "a", "b", conditions, 55, 45)
    play(store, "sweeper", "a", conditions, 24, 0)  # won every game: no finite estimate
    play(store, "island", "partner", conditions, 30, 20)  # no path to the anchor
    store.connection.close()
    result = fit_size(Pool.read(tmp_path, GameConfig()), 4)
    assert result.usable
    assert result.unratable == dict(sweeper=24, island=50, partner=50)
    assert set(result.fit.design.members) == {YARDSTICK, "a", "b"}
    rows = leaderboard.table(Pool.read(tmp_path, GameConfig()), result)
    assert [row["agent"] for row in rows if row["unratable"]] == ["island", "partner", "sweeper"]
    with pytest.raises(ValueError, match="unratable"):
        result.gap("sweeper", "a")


def test_publish_writes_tables_with_the_fit_stamp(tmp_path):
    pool_directory = tmp_path / "pool"
    pool_directory.mkdir()
    synthetic_pool(pool_directory)
    output = tmp_path / "board"
    first = publish(pool_directory, [4, 8], output)
    assert first["game_version"] == GAME_VERSION
    assert first["inference_version"] == INFERENCE_VERSION
    assert first["anchor"] == YARDSTICK
    assert first["sizes"]["4"]["games"] == 6 * GAMES
    # At 8v8 the anchor has no games: every member is listed unratable, none rated.
    assert first["sizes"]["8"]["games"] == 100
    assert first["sizes"]["8"]["status"] == "anchor_without_games"
    assert (first["sizes"]["8"]["rated"], first["sizes"]["8"]["unratable"]) == (0, 2)
    assert json.loads((output / "stamp.json").read_text())["fit_id"] == first["fit_id"]
    table = json.loads((output / "leaderboard-4v4.json").read_text())
    assert table["stamp"]["fit_id"] == first["sizes"]["4"]["fit_id"]
    assert table["rows"][0]["agent"] == "strong"
    assert table["rows"][0]["name"] == "/runs/strong.pt (ema)"
    text = (output / "leaderboard-4v4.csv").read_text()
    assert f"# fit_id: {first['sizes']['4']['fit_id']}" in text
    assert "scripted (yardstick)" in text
    # The same pool gives the same fit id; a new game gives another.
    assert publish(pool_directory, [4, 8], output)["fit_id"] == first["fit_id"]
    store = Store(pool_directory / "store-4v4.sqlite")
    play(store, "weak", "strong", store.add_conditions(GameConfig(), (4, 4)), 1, 0)
    store.connection.close()
    second = publish(pool_directory, [4, 8], output)
    assert second["sizes"]["4"]["fit_id"] != first["sizes"]["4"]["fit_id"]
    assert second["sizes"]["8"]["fit_id"] == first["sizes"]["8"]["fit_id"]


def test_gap_command_reads_one_fit(tmp_path, capsys):
    synthetic_pool(tmp_path)
    leaderboard.main(["gap", str(tmp_path), "strong", "yardstick", "--size", "4", "--json"])
    report = json.loads(capsys.readouterr().out)
    result = fit_size(Pool.read(tmp_path, GameConfig()), 4)
    assert report["fit_id"] == result.id
    assert report["gap"] == pytest.approx(result.gap("strong", YARDSTICK)[0])
    assert report["gap"] == pytest.approx(300.0, abs=2.0)
    assert report["b"]["agent"] == YARDSTICK and report["b"]["error"] == 0.0
    low, high = report["ci95"]
    assert low < report["gap"] < high


def test_agent_ids_from_checkpoints(tmp_path):
    checkpoint = tmp_path / "rl.pt"
    checkpoint.write_bytes(b"weights")
    assert agent_id(f"net:{checkpoint}") == NetworkAgent(str(checkpoint), "ema").id
    assert agent_id(f"net:{checkpoint}:live") == NetworkAgent(str(checkpoint), "live").id
    assert agent_id("yardstick") == YARDSTICK
    assert agent_id("0123456789ab") == "0123456789ab"
