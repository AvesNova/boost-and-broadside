"""Where a game tick's time goes at a team size: the step's stages timed one by one.

    PYTHONPATH=. uv run --no-sync python -m lean.tool.stepprofile [--team-sizes 4 16 64]
        [--ship-budget 4096] [--ticks 20] [--device cpu|cuda]

For each team size, E = ship-budget / (2 x team size) environments (the same ships a tick at
every size, so the rows compare), dealt by the training spawn, warmed for `--warm` ticks of
random actions (so bullets are in flight), then `--ticks` ticks with the stages of
lean.game.core.step wrapped in timers (eager; on a GPU each stage is synchronised, so the
numbers are per-stage wall time, not a compiled graph's): the bullet-against-ship hit test, the
damage, the deflection, the ship collisions, fog (sight), the flight, the bullets' move, the
rest of the step, and one team's observation. Prints, per size: the tick's milliseconds, the
environment ticks per second, each stage's share, and the hit test's pairs per environment
(bullets x ships with the dense test, bullets x `near_targets` with the pruned one).

`--dense` runs the hit test against every ship (GameConfig.near_targets 0) for comparison.
"""

import argparse
import dataclasses
import time

import torch

from lean import game
from lean.contract import BULLET_SLOTS, FIRES, POWERS, STICKS
from lean.game import core

STAGES = (
    "_fire",
    "_fly",
    "_move_bullets",
    "_hit_test",
    "_damage",
    "_deflect",
    "collisions",
    "perceive",
    "_boundary_damage",
    "_shields",
)


class Timers:
    """Wraps lean.game.core's stage functions with wall-clock timers (restored on exit)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.seconds: dict[str, float] = {}
        self.originals: dict[str, object] = {}

    def wait(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def timed(self, name: str, function):
        def call(*arguments, **keywords):
            self.wait()
            began = time.perf_counter()
            result = function(*arguments, **keywords)
            self.wait()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - began
            return result

        return call

    def __enter__(self) -> Timers:
        for name in STAGES:
            self.originals[name] = getattr(core, name)
            setattr(core, name, self.timed(name, self.originals[name]))
        return self

    def __exit__(self, *exception) -> None:
        for name, function in self.originals.items():
            setattr(core, name, function)


def random_actions(envs: int, slots: int, generator, device) -> torch.Tensor:
    """(E, N, 3) long: uniform stick and power, every ship firing every tick (the bullet ring
    as full as the gun allows: the hit test's worst case)."""
    stick = torch.randint(STICKS, (envs, slots), generator=generator, device=device)
    power = torch.randint(POWERS, (envs, slots), generator=generator, device=device)
    fire = torch.full((envs, slots), FIRES - 1, device=device)
    return torch.stack([stick, power, fire], -1)


def profile(config, team_size: int, envs: int, warm: int, ticks: int, device, seed: int) -> dict:
    """One size's row: milliseconds a tick by stage (module docstring)."""
    generator = torch.Generator(device=device).manual_seed(seed)
    sizes = torch.full((envs, 2), team_size, dtype=torch.long)
    state = game.reset(config, envs, sizes, generator, device)
    slots = 2 * team_size
    with torch.no_grad():
        for _ in range(warm):
            action = random_actions(envs, slots, generator, device)
            state, _ = game.tick(config, state, action, generator)
        with Timers(device) as timers:
            step_seconds = observe_seconds = 0.0
            for _ in range(ticks):
                action = random_actions(envs, slots, generator, device)
                timers.wait()
                began = time.perf_counter()
                state, _ = game.tick(config, state, action, generator)
                timers.wait()
                middle = time.perf_counter()
                game.observe(config, state, 0)
                timers.wait()
                step_seconds += middle - began
                observe_seconds += time.perf_counter() - middle
    row = {name: 1e3 * seconds / ticks for name, seconds in timers.seconds.items()}
    row["step"] = 1e3 * step_seconds / ticks
    row["observe"] = 1e3 * observe_seconds / ticks
    row["other"] = row["step"] - sum(row.get(name, 0.0) for name in STAGES)
    row["alive"] = float(state.alive.float().mean())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--team-sizes", type=int, nargs="+", default=[4, 16, 64])
    parser.add_argument("--ship-budget", type=int, default=4096, help="environments x ships")
    parser.add_argument("--warm", type=int, default=2 * BULLET_SLOTS)
    parser.add_argument("--ticks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dense", action="store_true", help="the hit test against every ship")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    config = game.GameConfig(training_spawn=True)
    if arguments.dense:
        config = dataclasses.replace(config, near_targets=0)
    shown = ("_hit_test", "_damage", "_deflect", "collisions", "perceive", "_fly")
    print(
        f"{'size':>7} {'envs':>6} {'pairs/env':>10} {'step ms':>9} {'env ticks/s':>12} "
        + " ".join(f"{name.strip('_'):>10}" for name in shown)
        + f" {'rest':>7} {'observe ms':>11} {'alive':>6}"
    )
    for team_size in arguments.team_sizes:
        slots = 2 * team_size
        envs = max(1, arguments.ship_budget // slots)
        row = profile(
            config, team_size, envs, arguments.warm, arguments.ticks, device, arguments.seed
        )
        targets = core.hit_targets(config, slots)
        rest = row["step"] - sum(row.get(name, 0.0) for name in shown)
        print(
            f"{team_size:>3}v{team_size:<3} {envs:>6} {slots * BULLET_SLOTS * targets:>10} "
            f"{row['step']:>9.2f} {1e3 * envs / row['step']:>12.0f} "
            + " ".join(f"{row.get(name, 0.0) / row['step']:>10.1%}" for name in shown)
            + f" {rest / row['step']:>7.1%} {row['observe']:>11.2f} {row['alive']:>6.2f}"
        )


if __name__ == "__main__":
    main()
