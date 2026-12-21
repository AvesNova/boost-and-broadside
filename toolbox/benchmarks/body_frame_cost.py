"""Body-frame attention (ModelConfig.body_frame) against the rotary attention: parameters and
buffers, the time of the rollout step and of the learner's forward and backward, and the change
of a spatial sublayer's output when the scene turns between ring angles.

Timing: a 4v4 view (8 ship slots, 10 fields) and a 16v16 view (32 ship slots, 10 fields);
`Policy.step` on `envs` environments without gradients, and `Policy.sequence` on `ticks` x
`learn_envs` with a loss on every output and `backward`; eager and compiled, float32, on the
device given. Each case runs `warmup` times, then `repeats` times; the median is printed.

Turning: random scenes (a game token, 8 ships, 10 fields) of several extents (the side of the
square the ships and fields are drawn in, metres), freshly initialised float64 sublayers. The
whole scene turns about its centre by a fraction of one ring step; the number printed is the
root mean square of the output's change over the root mean square of the sublayer's update
(output minus input) on the unturned scene, the mean over `scenes` scenes.

Prints one JSON line last.

Usage: `PYTHONPATH=. python toolbox/benchmarks/body_frame_cost.py [device=cpu] [repeats=20]
[warmup=3] [scenes=20]`
"""

import json
import math
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from lean.contract import FIELD_FEATURES, GLOBAL_FEATURES, JOINT, SHIP_FEATURES
from lean.model import ModelConfig, Policy
from lean.model.policy import Spatial, field_heading
from lean.model.position import BodyFrame, Rotary

FIELDS = 10
SIZES = {"4v4": 8, "16v16": 32}
EXTENTS = (8000.0, 2000.0, 500.0, 125.0)
FRACTIONS = (0.0, 1 / 12, 1 / 4, 1 / 2, 3 / 4, 11 / 12, 1.0)


def make_obs(lead: tuple[int, ...], slots: int, device, generator):
    def uniform(*shape):
        return torch.rand(*lead, *shape, generator=generator).to(device)

    return SimpleNamespace(
        ship=torch.randn(*lead, slots, SHIP_FEATURES, generator=generator).to(device),
        pos=(uniform(slots, 2) - 0.5) * 6000.0,
        heading=(uniform(slots) - 0.5) * 2.0 * math.pi,
        key_mask=torch.ones(*lead, slots, dtype=torch.bool, device=device),
        globals=torch.randn(*lead, GLOBAL_FEATURES, generator=generator).to(device),
        field=torch.randn(*lead, FIELDS, FIELD_FEATURES, generator=generator).to(device),
        field_pos=(uniform(FIELDS, 2) - 0.5) * 6000.0,
        visible=torch.ones(*lead, slots, dtype=torch.bool, device=device),
        since_seen=torch.zeros(*lead, slots, device=device),
        pending=torch.randint(0, JOINT, (*lead, slots), generator=generator).to(device),
        field_mask=torch.ones(*lead, FIELDS, dtype=torch.bool, device=device),
    )


def median_seconds(function, repeats: int, warmup: int, device) -> float:
    times = []
    for index in range(warmup + repeats):
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if index >= warmup:
            times.append(time.perf_counter() - start)
    return statistics.median(times)


def timings(device, repeats: int, warmup: int, envs: int, ticks: int, learn_envs: int) -> dict:
    results = {}
    for size, slots in SIZES.items():
        generator = torch.Generator().manual_seed(0)
        obs = make_obs((envs,), slots, device, generator)
        batch = make_obs((ticks, learn_envs), slots, device, generator)
        reset = torch.zeros(ticks, learn_envs, dtype=torch.bool, device=device)
        for body_frame in (False, True):
            torch.manual_seed(0)
            policy = Policy(ModelConfig(body_frame=body_frame)).to(device)
            carry = policy.initial_carry(envs, slots, device)
            learn_carry = policy.initial_carry(learn_envs, slots, device)

            def step(policy=policy, carry=carry):
                with torch.no_grad():
                    return policy.step(obs, carry)

            def learn(policy=policy, learn_carry=learn_carry):
                policy.zero_grad(set_to_none=True)
                outputs = policy.sequence(batch, learn_carry, reset)
                loss = sum(part.float().square().mean() for part in outputs if part is not None)
                loss.backward()
                return loss

            for mode in ("eager", "compiled"):
                run_step = torch.compile(step) if mode == "compiled" else step
                run_learn = torch.compile(learn) if mode == "compiled" else learn
                name = "body_frame" if body_frame else "rotary"
                results[f"{size}/step/{mode}/{name}"] = median_seconds(
                    run_step, repeats, warmup, device
                )
                results[f"{size}/learn/{mode}/{name}"] = median_seconds(
                    run_learn, repeats, warmup, device
                )
    return results


def turning(scenes: int) -> dict:
    results = {}
    ships = 8
    game = torch.arange(1 + ships)[None] == 0
    mask = torch.zeros(1, 1, 1, 1 + ships + FIELDS, dtype=torch.float64)
    for body_frame in (True, False):
        config = ModelConfig(body_frame=body_frame)
        frames = BodyFrame(config).double() if body_frame else Rotary(config)
        step = 2.0 * math.pi / config.ring_directions
        for extent in EXTENTS:
            totals = [0.0] * len(FRACTIONS)
            for scene in range(scenes):
                torch.manual_seed(scene)
                spatial = Spatial(config, residual_layers=6).double().eval()
                tokens = torch.randn(1, 1 + ships, config.width, dtype=torch.float64)
                memory = torch.randn(1, FIELDS, config.map_width, dtype=torch.float64)
                ship_pos = (torch.rand(1, ships, 2, dtype=torch.float64) - 0.5) * extent
                field_pos = (torch.rand(1, FIELDS, 2, dtype=torch.float64) - 0.5) * extent
                heading = (torch.rand(1, ships, dtype=torch.float64) - 0.5) * 2.0 * math.pi

                def output(angle):
                    cos, sin = math.cos(angle), math.sin(angle)
                    turn = torch.tensor([[cos, sin], [-sin, cos]], dtype=torch.float64)
                    positions = torch.cat([torch.zeros(1, 1, 2, dtype=torch.float64), ship_pos], 1)
                    positions, fields = positions @ turn, field_pos @ turn
                    headings = torch.cat(
                        [torch.zeros(1, 1, dtype=torch.float64), heading + angle], 1
                    )
                    if body_frame:
                        rotary = (
                            frames.frame(positions, headings, game),
                            frames.frame(fields, field_heading(fields)),
                        )
                    else:
                        angles = frames.angles(positions.float(), headings).double()
                        angles = torch.where(game[..., None], 0.0, angles)
                        field_angles = frames.angles(fields.float(), field_heading(fields))
                        parts = (angles.cos(), angles.sin(), field_angles.cos(), field_angles.sin())
                        rotary = tuple(part.double()[:, :, None, None, :] for part in parts)
                    with torch.no_grad():
                        return spatial(tokens, memory, mask, rotary)

                base = output(0.0)
                update = (base - tokens).square().mean().sqrt()
                for index, fraction in enumerate(FRACTIONS):
                    change = (output(fraction * step) - base).square().mean().sqrt()
                    totals[index] += float(change / update) / scenes
            name = "body_frame" if body_frame else "rotary"
            results[f"{name}/{extent:.0f}m"] = [round(total, 4) for total in totals]
    return results


def main() -> None:
    arguments = dict(argument.split("=", 1) for argument in sys.argv[1:])
    device = torch.device(arguments.get("device", "cpu"))
    repeats, warmup = int(arguments.get("repeats", 20)), int(arguments.get("warmup", 3))
    scenes = int(arguments.get("scenes", 20))
    counts = {}
    for body_frame in (False, True):
        policy = Policy(ModelConfig(body_frame=body_frame))
        name = "body_frame" if body_frame else "rotary"
        counts[name] = {
            "parameters": sum(parameter.numel() for parameter in policy.parameters()),
            "rotary_buffer_elements": sum(buffer.numel() for buffer in policy.rotary.buffers()),
            "rotated_pairs_per_head": policy.config.rotary_pairs,
            "head_width": policy.config.width // policy.config.heads,
        }
    times = timings(device, repeats, warmup, envs=256, ticks=16, learn_envs=32)
    for key in sorted(times):
        if key.endswith("/rotary"):
            other = times[key.replace("/rotary", "/body_frame")]
            print(
                f"{key[:-7]:24s} rotary {1e3 * times[key]:8.2f} ms  body frame "
                f"{1e3 * other:8.2f} ms  ratio {other / times[key]:.3f}"
            )
    turned = turning(scenes)
    print("turn fractions of one ring step:", [round(fraction, 3) for fraction in FRACTIONS])
    for key, values in turned.items():
        print(f"{key:20s}", values)
    print(
        json.dumps(
            {
                "device": str(device),
                "threads": torch.get_num_threads(),
                "torch": torch.__version__,
                "counts": counts,
                "seconds": times,
                "turn_fractions": FRACTIONS,
                "turning": turned,
            }
        )
    )


if __name__ == "__main__":
    main()
