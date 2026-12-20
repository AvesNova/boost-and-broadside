import json
import math

import pytest

from lean import game, scripted
from lean.eval import Evaluator, ScriptedAgent, Store
from lean.eval.planner import (
    ARM_TARGET_ELO,
    PAIR_GAMES,
    TARGET_ELO,
    UNPLACED_GAMES,
    Z99,
    Agents,
    ArmTest,
    Leaderboard,
    SizePlanner,
    run_size,
    size_allowed,
    store_name,
)
from lean.eval.rate import arm_verdict, decision_agent, main, member_name
from lean.eval.rating import ELO_PER_NAT
from lean.eval.sd_elo import ANCHOR, Pool, canonical
from lean.eval.store import NetworkAgent

SIZE = 4


class Everyone(Agents):
    """Every agent of the pool is playable (planning tests play nothing)."""

    def __init__(self, pool):
        super().__init__(None, pool)

    def available(self, identity):
        return identity in self.pool.kinds

    def agent(self, identity):
        return identity if identity in self.pool.kinds else None


def pool_of(ratings: dict[str, float], games: dict[tuple[str, str], int]) -> Pool:
    """A pool of SIZE-vs-SIZE games: per pair the games at the expected score of the true
    ratings (Elo); the anchor is scripted, the rest networks."""
    counts = {}
    for (a, b), played in games.items():
        p = 1.0 / (1.0 + math.exp(-(ratings[a] - ratings[b]) / ELO_PER_NAT))
        wins = round(played * p)
        key, flipped = canonical(a, b, SIZE, SIZE)
        counts[key] = (played - wins, wins, 0) if flipped else (wins, played - wins, 0)
    kinds = {member: "network" for member in ratings}
    kinds[ANCHOR] = "scripted"
    return Pool({}, counts, {}, kinds)


def ladder_pool(arm_elo: float, control_elo: float, head_to_head: int, link: int = 4000):
    """The anchor and a chain of pool agents 1200..2200 (well linked), and the arm and the
    control each with `head_to_head` games against the chain's nearest members and each
    other."""
    ratings = {ANCHOR: 1000.0, "arm": arm_elo, "control": control_elo}
    chain = [ANCHOR]
    for level in range(1200, 2400, 200):
        ratings[f"pool{level}"] = float(level)
        chain.append(f"pool{level}")
    games = {(a, b): link for a, b in zip(chain, chain[1:], strict=False)}
    for target in ("arm", "control"):
        near = sorted(chain[1:], key=lambda member: abs(ratings[member] - ratings[target]))[:2]
        for member in near:
            games[target, member] = head_to_head
    games["arm", "control"] = head_to_head
    return pool_of(ratings, games), ratings


def planner_for(pool, objective, **options) -> SizePlanner:
    return SizePlanner(pool, SIZE, objective, Everyone(pool), **options)


def test_a_decisive_win_stops_before_the_error_target():
    """Decisive: the 99% interval excludes 0 (by less than the coarsest target: no margin
    beyond it is asked), the error still above the size's target and the coarsest one."""
    pool, _ = ladder_pool(1600.0 + 240.0, 1600.0, head_to_head=12)
    planner = planner_for(pool, ArmTest(["arm"], ["control"]))
    value, error = planner.objective.gap(planner.state)
    assert error > max(TARGET_ELO, planner.objective.target_elo)
    assert Z99 * error < value < Z99 * error + TARGET_ELO
    assert planner.stop_reason() == "decisive"
    assert ArmTest.verdict(value, error) == "win"
    assert ArmTest.verdict(-value, error) == "loss"


def test_the_averaged_weights_decide_and_only_their_gap_is_planned():
    pool, _ = ladder_pool(1700.0, 1500.0, head_to_head=24)
    pool.kinds["arm_live"] = pool.kinds["control_live"] = "network"
    test = ArmTest(["arm_live", "arm"], ["control_live", "control"], decision=("arm", "control"))
    planner = planner_for(pool, test)
    assert planner.objective.gap(planner.state) == planner.state.result.gap("arm", "control")
    contrasts, target = test.terms(planner.state)
    assert contrasts.shape[0] == 1 == len(target)  # the decision gap only, no link terms
    _, ranking = planner.roster()
    # The decision pair's opponents, and the seeding of the (unplaced) live agents.
    assert set(ranking) == {"arm", "control", "arm_live", "control_live"}
    assert all(o.gain is None for target in ("arm_live", "control_live") for o in ranking[target])
    ids = ["id-live", "id-ema"]
    objects = [_Named("id-live", "live"), _Named("id-ema", "ema")]
    assert decision_agent(ids, objects) == "id-ema"
    assert decision_agent(["id-live"], objects[:1]) == "id-live"


class _Named(NetworkAgent):
    """A network agent with a given id (no checkpoint file)."""

    def __init__(self, identity, weights):
        super().__init__("none", weights)
        object.__setattr__(self, "given", identity)

    @property
    def id(self):
        return self.given


def test_a_level_gap_runs_to_the_error_target():
    pool, _ = ladder_pool(1600.0, 1600.0, head_to_head=12)
    planner = planner_for(pool, ArmTest(["arm"], ["control"]))
    value, error = planner.objective.gap(planner.state)
    assert error > planner.objective.target_elo and planner.stop_reason() is None
    # The plan puts the games on the gap: its expected error falls.
    roster, _ = planner.roster()
    plan = planner.plan(2048, roster)
    assert plan.games and all(a != b for a, b, _ in plan.games)
    assert {pair for pair in plan.pairings} & {("arm", "control"), ("control", "arm")}
    planner.take(plan)
    contrasts, _ = planner.objective.terms(planner.state)
    covariance = planner.state.with_pending(planner.pending)
    after = float(contrasts[0] @ covariance @ contrasts[0]) ** 0.5 * ELO_PER_NAT
    assert after < error
    # Enough head-to-head games bring the error within a given target with the gap level.
    target = TARGET_ELO
    pool, _ = ladder_pool(1600.0, 1600.0, head_to_head=4000)
    planner = planner_for(pool, ArmTest(["arm"], ["control"], target_elo=target))
    value, error = planner.objective.gap(planner.state)
    assert error <= target and planner.stop_reason() == "precision"
    assert ArmTest.verdict(value, error) == "level"


def test_the_arm_test_target_is_by_size_unless_one_is_given():
    """A size takes ARM_TARGET_ELO's target of the largest listed size at or below it, scaled
    by target_scale; a given target stands at every size."""
    test = ArmTest(["arm"], ["control"])
    listed = sorted(ARM_TARGET_ELO)
    for size, larger in zip(listed, [*listed[1:], None], strict=True):
        # The listed size, and the unlisted sizes next above it and next below the one after
        # (twice the largest: no listed size is above it).
        unlisted = {2 * size} if larger is None else {size + 1, larger - 1} - {size, larger}
        for at in (size, *sorted(unlisted)):
            assert test.at(at).target_elo == ARM_TARGET_ELO[size], at
    assert test.at(1).decision == test.decision
    assert ArmTest(["arm"], ["control"], target_elo=20.0).at(1).target_elo == 20.0
    coarse = ArmTest(["arm"], ["control"], target_scale=2.0)
    assert {size: coarse.at(size).target_elo for size in listed} == {
        size: 2.0 * target for size, target in ARM_TARGET_ELO.items()
    }
    assert ArmTest(["arm"], ["control"], target_elo=20.0, target_scale=2.0).at(4).target_elo == 20.0
    assert Leaderboard(target_elo=40.0).at(1).target_elo == 40.0
    # The planner sets its size's target: a level gap is measured to SIZE's target, not to
    # the test's own without a size (the largest listed size's, a coarser one), which this
    # gap's error is already within.
    pool, _ = ladder_pool(1600.0, 1600.0, head_to_head=100)
    planner = planner_for(pool, test)
    value, error = planner.objective.gap(planner.state)
    assert planner.objective.target_elo == ARM_TARGET_ELO[SIZE] < error <= test.target_elo
    assert planner.stop_reason() is None


def test_a_new_agent_is_named_by_its_checkpoint_before_the_pool_holds_its_row(tmp_path):
    checkpoint = tmp_path / "rl.pt"
    checkpoint.write_bytes(b"weights")
    network = NetworkAgent(str(checkpoint), "live")
    pool, _ = ladder_pool(1600.0, 1600.0, head_to_head=12)
    planner = SizePlanner(pool, SIZE, ArmTest(["arm"], ["control"]), Agents(None, pool, [network]))
    assert member_name(planner, network.id) == f"{checkpoint} (live)"
    assert member_name(planner, "nobody") == "unknown"


def test_the_cap_stops_a_size_whose_objective_is_not_met():
    pool, _ = ladder_pool(1600.0, 1600.0, head_to_head=12)
    planner = planner_for(pool, ArmTest(["arm"], ["control"]), budget=64)
    roster, _ = planner.roster()
    plan = planner.plan(4096, roster)
    assert len(plan.games) == 64  # never past the cap
    planner.take(plan)
    assert planner.stop_reason() == "cap"
    assert planner.plan(4096, roster).games == []


def test_opponents_are_the_nearest_rated_and_the_anchor_stays_in_the_roster():
    pool, ratings = ladder_pool(1700.0, 1500.0, head_to_head=24)
    planner = planner_for(pool, Leaderboard(["arm"]), roster_limit=3)
    ranked = planner.opponents("arm")
    own = planner.state.elo("arm")
    best = [opponent.agent for opponent in ranked[:2]]
    nearest = sorted(
        (member for member in planner.state.placed if member != "arm"),
        key=lambda member: abs(planner.state.elo(member) - own),
    )[:3]
    assert set(best) <= set(nearest)
    assert all(opponent.gain >= ranked[-1].gain for opponent in ranked)
    roster, _ = planner.roster()
    assert ANCHOR in roster and "arm" in roster
    assert sum(planner.agents.network(member) for member in roster) <= 3
    # The anchor is a candidate like any member (it ranks by its information).
    assert ANCHOR in [opponent.agent for opponent in ranked]


def test_an_unplaced_agent_is_seeded_against_the_anchor_and_a_spread_of_levels():
    pool, _ = ladder_pool(1700.0, 1500.0, head_to_head=24)
    pool.kinds["new"] = "network"
    planner = planner_for(pool, ArmTest(["new"], ["control"]))
    assert "new" not in planner.state.placed and planner.objective.gap(planner.state) is None
    seeds = [opponent.agent for opponent in planner.opponents("new")]
    # Its partner (the control) first, then the anchor and a spread of levels.
    assert seeds[:2] == ["control", ANCHOR] and len(seeds) >= 4
    elos = [planner.state.elo(member) for member in seeds[2:]]
    assert max(elos) - min(elos) > 500.0  # a spread, not one level
    roster, _ = planner.roster()
    plan = planner.plan(512, roster)
    seeded = {(a, b) for (a, b), cell in plan.pairings.items() if cell["purpose"] == "seeding"}
    assert ("new", ANCHOR) in seeded
    assert ("new", "control") in plan.pairings  # the decision pair plays from the start
    assert all(size_allowed(SIZE, SIZE, placed=False) for _ in seeded)


def sweeping_arm_pool():
    """The ladder pool with the control placed near 2000 and a new arm (ema and live) whose
    only games are wins over the weakest agents (the anchor and pool1200): perfectly
    separated, so unplaced."""
    pool, _ = ladder_pool(1700.0, 2000.0, head_to_head=200)
    for key in [key for key in pool.counts if "arm" in key[:2]]:
        del pool.counts[key]  # ladder_pool's own arm: replaced by the sweeping one
    for arm in ("arm", "arm_live"):
        for weak in (ANCHOR, "pool1200"):
            key, flipped = canonical(arm, weak, SIZE, SIZE)
            pool.counts[key] = (0, 400, 0) if flipped else (400, 0, 0)
        pool.kinds[arm] = "network"
    pool.kinds["control_live"] = "network"
    return pool


def test_an_arm_that_won_every_game_is_paired_with_the_control_and_upward():
    """Job 030 at 16v16 and 64v64: the arm had only wins over weak agents, stayed unplaced,
    and the planner kept seeding it against the same weak agents (never the control) until
    the cap."""
    pool = sweeping_arm_pool()
    test = ArmTest(["arm", "arm_live"], ["control", "control_live"])
    planner = planner_for(pool, test)
    state = planner.state
    assert "arm" not in state.placed and "control" in state.placed
    seeds = planner.seeding("arm")
    assert seeds[0] == ("control", "partner")
    upward = [member for member, reason in seeds if reason == "upward"]
    beaten = max(state.elo(ANCHOR), state.elo("pool1200"))
    assert upward and all(state.elo(member) > beaten for member in upward)
    assert ANCHOR not in upward and "pool1200" not in upward
    # Strongest first.
    assert [state.elo(m) for m in upward] == sorted((state.elo(m) for m in upward), reverse=True)
    roster, _ = planner.roster()
    assert {"control", *upward} <= set(roster)
    plan = planner.plan(2048, roster)
    assert ("arm", "control") in plan.pairings
    assert ("arm_live", "control_live") in plan.pairings  # live - live gets games too
    opponents = {b for (a, b) in plan.pairings if a == "arm"}
    assert not opponents & {ANCHOR, "pool1200"}  # never again the agents it swept


def test_a_size_stops_when_the_arm_stays_unplaced():
    pool = sweeping_arm_pool()
    planner = planner_for(pool, ArmTest(["arm"], ["control"]))
    assert planner.stop_reason() is None
    planner.played_by["arm"] = planner.scheduled_by["arm"] = UNPLACED_GAMES
    assert planner.stop_reason().startswith("unplaced (arm after")
    assert "won every game" in planner.stop_reason()
    roster, _ = planner.roster()
    assert not any(
        cell["purpose"] == "seeding" for cell in planner.plan(512, roster).pairings.values()
    )


def losing_pair_pool(losses: dict[str, int]):
    """Job 041: the ladder pool and an arm and a control (ema and live) that lose every game
    against placed agents (`losses` games each against those members) and only win against
    each other: their record over all games is mixed, against the pool it is all losses."""
    pool, _ = ladder_pool(1700.0, 1500.0, head_to_head=0)
    for key in [key for key in pool.counts if {"arm", "control"} & set(key[:2])]:
        del pool.counts[key]
    named = ("arm", "arm_live", "control", "control_live")
    for agent in named:
        pool.kinds[agent] = "network"
        for member, played in losses.items():
            key, flipped = canonical(agent, member, SIZE, SIZE)
            pool.counts[key] = (played, 0, 0) if flipped else (0, played, 0)
    for a, b in (("arm", "control"), ("arm_live", "control_live")):
        pool.counts[canonical(a, b, SIZE, SIZE)[0]] = (20, 76, 0)
    return pool, ArmTest(["arm", "arm_live"], ["control", "control_live"])


def test_an_agent_that_lost_every_game_against_the_pool_is_seeded_downward():
    """Games against its unplaced partners do not make the record mixed (job 041 seeded at
    the anchor and a spread of levels instead of below the agents it lost to)."""
    pool, test = losing_pair_pool({"pool2200": 64, "pool2000": 64})
    planner = planner_for(pool, test)
    state = planner.state
    assert not set(test.named) & state.placed
    assert planner.placed_record("arm") == (0.0, 128)
    seeds = planner.seeding("arm")
    assert seeds[0] == ("control", "partner")
    downward = [member for member, reason in seeds[1:]]
    assert downward and all(reason == "downward" for _, reason in seeds[1:])
    assert all(state.elo(member) < state.elo("pool2000") for member in downward)
    assert planner.stop_reason() is None


def test_an_agent_below_the_pool_stops_the_size_without_spending_the_unplaced_games():
    """Lost every game against placed agents, PAIR_GAMES of them against the weakest (the
    anchor): nothing at this size can place it, so the size stops at once."""
    pool, test = losing_pair_pool({"pool2000": 64, "pool1200": 64, ANCHOR: PAIR_GAMES - 8})
    planner = planner_for(pool, test)
    # Short of PAIR_GAMES against the weakest: it is seeded against the weakest itself.
    assert dict(planner.seeding("arm")).get(ANCHOR) == "downward"
    assert planner.stop_reason() is None
    key, flipped = canonical("arm", ANCHOR, SIZE, SIZE)
    pool.counts[key] = (PAIR_GAMES, 0, 0) if flipped else (0, PAIR_GAMES, 0)
    planner.stale = True
    reason = planner.stop_reason()
    assert reason.startswith("unplaced (arm after 0 new games: below the pool")
    assert f"{PAIR_GAMES} against the weakest" in reason
    assert planner.seeding("arm") == [("control", "partner")]


def test_the_arm_verdict():
    assert arm_verdict(
        {64: ("win", 120.0), 1: ("level", 5.0), 4: ("win", 50.0), 16: ("level", 9.0)}
    ) == dict(
        verdict="winner",
        missing=[],
        close=False,
        sizes={64: "win", 1: "level", 4: "win", 16: "level"},
    )
    lost_small = arm_verdict(
        {64: ("win", 120.0), 1: ("loss", -80.0), 4: ("win", 1.0), 16: ("win", 9.0)}
    )
    assert lost_small["verdict"] == "not a winner"
    level = arm_verdict({64: ("level", 20.0), 1: ("win", 9.0), 4: ("win", 1.0), 16: ("win", 9.0)})
    assert level["verdict"] == "not a winner" and level["close"]
    behind = arm_verdict(
        {64: ("win", 90.0), 1: ("level", -30.0), 4: ("win", 1.0), 16: ("win", 9.0)}
    )
    assert behind["verdict"] == "winner" and behind["close"]
    missing = arm_verdict({64: ("win", 90.0), 1: ("level", -30.0)})
    assert missing["verdict"] == "incomplete" and missing["missing"] == [4, 16]


def test_store_rule():
    assert store_name(4, 4) == "store-4v4.sqlite"
    assert store_name(64, 64) == "store-64v64.sqlite"
    assert store_name(4, 8) == "store-sd-elo.sqlite"
    assert size_allowed(8, 7, placed=False) and not size_allowed(8, 6, placed=False)
    assert size_allowed(8, 2, placed=True)


GAME = game.GameConfig(clock_ticks=20)  # short games


@pytest.mark.slow
def test_a_size_plays_into_its_store_and_the_pool_sees_every_game(tmp_path):
    """End to end on the CPU with scripted agents: the control is new to the pool (seeded;
    no row in the store), the games go to store-1v1.sqlite, the in-memory pool matches a
    fresh read (the control's agent row is written, so its games stay in the pool)."""
    yardstick = ScriptedAgent.of()
    arm = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    control = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.3))
    store = Store(tmp_path / "store-1v1.sqlite")
    for agent in (yardstick, arm):
        store.add_agent(agent)
    conditions = store.add_conditions(GAME, (1, 1))
    store.add_games(arm.id, yardstick.id, conditions, [0, 1] * 8, [0, 1] * 8, [10] * 16)
    store.connection.close()
    pool = Pool.read(tmp_path, GAME)
    planner = SizePlanner(
        pool, 1, ArmTest([arm.id], [control.id], target_elo=50.0),
        Agents(tmp_path, pool, [control]), lot=4, budget=48,
    )  # fmt: skip
    assert control.id not in planner.state.placed
    store = Store(tmp_path / store_name(1, 1))
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    run = run_size(planner, evaluator, envs=8, log=lambda line: None)
    assert run.played > 0 and planner.spent <= 48
    assert run.reason in ("cap", "decisive", "precision", "nothing_to_plan")
    assert store.total_games() == 16 + run.played
    store.connection.close()
    assert Pool.read(tmp_path, GAME).counts == planner.pool.counts
    assert any(control.id in key[:2] for key in planner.pool.counts)
    assert not planner.pending


@pytest.mark.slow
def test_a_size_the_pool_never_played_rates_from_its_first_games(tmp_path):
    """A pool without a game at the size: the first fits (the anchor's only games may be all
    won or all lost, so separated and left out) are no fit rather than an error, the anchor
    and the control are seeded, and the size plays into its store and fits."""
    from lean.eval import runner
    from lean.eval.leaderboard import fit_size

    yardstick = ScriptedAgent.of()
    arm = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.1))
    control = ScriptedAgent.of(scripted.ScriptedConfig().replace(preferred_speed=1.3))
    other = Store(tmp_path / store_name(2, 2))  # the pool has games at 2v2 only
    for agent in (yardstick, arm):
        other.add_agent(agent)
    conditions = other.add_conditions(GAME, (2, 2))
    other.add_games(arm.id, yardstick.id, conditions, [0, 1] * 8, [0, 1] * 8, [10] * 16)
    other.connection.close()
    pool = Pool.read(tmp_path, GAME)
    objective = ArmTest([arm.id], [control.id], target_elo=50.0)
    agents = Agents(tmp_path, pool, [yardstick, arm, control])
    planner = SizePlanner(pool, 1, objective, agents, lot=4, budget=48)
    assert planner.state.result.status == "anchor_without_games"
    roster, _ = planner.roster()
    assert {ANCHOR, arm.id, control.id} <= set(roster)
    # One game the arm won against the anchor: its cell is separated.
    planner.pool.counts[canonical(arm.id, ANCHOR, 1, 1)[0]] = (1, 0, 0)
    assert fit_size(planner.pool, 1).status == "anchor_without_games"
    planner.pending[arm.id, ANCHOR] += 1
    planner.record(arm.id, ANCHOR, runner.A_WON)
    assert planner.stop_reason() is None
    planner = SizePlanner(Pool.read(tmp_path, GAME), 1, objective, agents, lot=4, budget=48)
    store = Store(tmp_path / store_name(1, 1))
    evaluator = Evaluator(store, GAME, device="cpu", envs=8, segment=8)
    run = run_size(planner, evaluator, envs=8, log=lambda line: None)
    assert run.played > 0
    assert store.total_games() == run.played
    store.connection.close()
    assert Pool.read(tmp_path, GAME).counts == planner.pool.counts


def test_dry_run_plans_and_writes_nothing(tmp_path, capsys):
    from lean import model
    from lean.game import GameConfig
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    paths = []
    for index in range(3):
        policy = model.Policy(model.ModelConfig())
        path = tmp_path / f"net{index}.pt"
        save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
        paths.append(str(path))
    arm, control, other = (NetworkAgent(path, "ema") for path in paths)
    store = Store(tmp_path / "store-4v4.sqlite")
    for agent in (ScriptedAgent.of(), arm, control, other):
        store.add_agent(agent)
    conditions = store.add_conditions(GameConfig(), (SIZE, SIZE))
    for a, b, wins in ((other, ScriptedAgent.of(), 30), (arm, other, 20), (control, other, 16)):
        results = [0] * wins + [1] * (40 - wins)
        store.add_games(a.id, b.id, conditions, [i % 2 for i in range(40)], results, results)
    store.connection.close()
    before = (tmp_path / "store-4v4.sqlite").read_bytes()
    out = tmp_path / "report"
    main([
        str(tmp_path), "--arm", f"net:{paths[0]}", "--control", f"net:{paths[1]}",
        "--sizes", "4", "--dry-run", "--out", str(out),
    ])  # fmt: skip
    printed = capsys.readouterr().out
    assert "roster:" in printed and "first call:" in printed and "opponents of" in printed
    assert (tmp_path / "store-4v4.sqlite").read_bytes() == before
    assert not (tmp_path / "leaderboard").exists()
    report = json.loads((out / "report.json").read_text())
    assert report["dry_run"] and report["sizes"][0]["played"] == 0
    assert report["arm"]["verdict"] == "incomplete"


def test_rate_needs_an_arm_and_a_control_together(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--arm", "yardstick"])


def test_seeding_opponents_outside_a_roster_full_of_named_agents_still_get_a_place():
    """Named agents filling the roster must not lock out an unplaced agent's upward seeding
    opponents (job 044: two agents won 16 of 16 against the anchor at 1v1, the pool's
    strongest never joined, and they stayed unplaced until the cap)."""
    pool, ratings = ladder_pool(1700.0, 1500.0, head_to_head=24)
    for new in ("new", "new_live"):
        key, flipped = canonical(new, ANCHOR, SIZE, SIZE)
        pool.counts[key] = (0, 16, 0) if flipped else (16, 0, 0)
        pool.kinds[new] = "network"
    named = ["arm", "control", "new", "new_live"]
    planner = planner_for(pool, Leaderboard(named), roster_limit=4)
    assert {"new", "new_live"}.isdisjoint(planner.state.placed)
    upward = [
        member
        for member, reason in planner.seeding("new")
        if reason == "upward" and member not in named
    ]
    assert upward
    roster, _ = planner.roster()
    assert "new" in roster and set(upward) & set(roster)
    assert sum(planner.agents.network(member) for member in roster) <= 4
    plan = planner.plan(512, roster)
    seeded = {b for (a, b), cell in plan.pairings.items() if cell["purpose"] == "seeding"}
    assert seeded & set(upward)
    # Every game is inside the roster (a target left out waits for a later call).
    assert all({a, b} <= set(roster) for a, b, _ in plan.games)
    # Many unplaced targets: each joins only with room for an opponent.
    many = [f"new{number}" for number in range(6)]
    for new in many:
        key, flipped = canonical(new, ANCHOR, SIZE, SIZE)
        pool.counts[key] = (0, 16, 0) if flipped else (16, 0, 0)
        pool.kinds[new] = "network"
    planner = planner_for(pool, Leaderboard(many), roster_limit=4)
    roster, _ = planner.roster()
    assert set(roster) - set(many) - {ANCHOR}  # an upward opponent has a place
    plan = planner.plan(512, roster)
    assert plan.games and all({a, b} <= set(roster) for a, b, _ in plan.games)
    assert planner.seeding_outside(roster) is False


def test_every_member_mode_plans_within_its_roster():
    pool, _ = ladder_pool(1700.0, 1500.0, head_to_head=24)
    planner = planner_for(pool, Leaderboard(target_elo=10.0), roster_limit=4)
    roster, _ = planner.roster()
    assert ANCHOR in roster and sum(planner.agents.network(m) for m in roster) <= 4
    plan = planner.plan(256, roster)
    assert plan.games and all({a, b} <= set(roster) for a, b, _ in plan.games)
