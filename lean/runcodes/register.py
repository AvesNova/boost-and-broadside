"""Assigning codes to runs: the lookup of a resolved config's numbers, and its manifest rows."""

from dataclasses import dataclass

from lean.runcodes.codes import SCRATCH_BC_NUMBER, RunCode, parse
from lean.runcodes.manifest import Row
from lean.runcodes.registry import EPOCH_KEY, Registry


@dataclass
class Plan:
    """The codes of a run: the BC code (a stage the run trains) and/or the RL code, and whether
    a number was allocated."""

    bc: RunCode | None
    rl: RunCode | None
    numbers_new: bool


def stage_states(
    resolved: dict, registry: Registry, epoch: int | None = None
) -> tuple[dict | None, dict | None]:
    """The BC and RL states of a run (None for the stage it does not train)."""
    flat = registry.flat(resolved, epoch)
    stage = resolved["meta"]["stage"]
    return (flat if stage in ("bc", "all") else None, flat if stage in ("rl", "all") else None)


def plan_codes(
    resolved: dict,
    registry: Registry,
    rows: list[Row],
    bc_code: str | None,
    repeat: int = 1,
    epoch: int | None = None,
) -> Plan:
    """The codes of a run, allocating a number in `registry` for a stage whose state has none
    (the caller saves it, or works on a copy to look only). An RL-only run names the BC run it
    starts from (`bc_code`, in the manifest), or none when it starts from freshly initialised
    weights (BC number SCRATCH_BC_NUMBER). Never gives a used number to a different state:
    a number comes from the registry's match or is new. `repeat` is the suffix of a repeat of an
    earlier run; `epoch` the code epoch of the run (default: the registry's current one)."""
    meta = resolved["meta"]
    seed = meta["seed"]
    bc_flat, rl_flat = stage_states(resolved, registry, epoch)
    before = len(registry.states)
    bc_number, rl_number = registry.assign(bc_flat, rl_flat)
    bc = None if bc_flat is None else RunCode(bc_number, seed, repeat=repeat)
    rl = None
    if rl_flat is not None:
        source = bc
        if source is None and bc_code is None and meta.get("start") is None:
            # RL from freshly initialised weights: BC number 0, no BC stage.
            source = RunCode(SCRATCH_BC_NUMBER, seed)
        if source is None:
            if bc_code is None:
                raise ValueError("an RL-only run needs the BC run it starts from (--bc)")
            source = parse(bc_code).bc_code
            if str(source) not in {row.code for row in rows}:
                raise KeyError(f"{source} is not in the manifest")
        rl = RunCode(source.bc_number, source.bc_seed, rl_number, seed, repeat)
    return Plan(bc, rl, len(registry.states) > before)


def verify(row: Row, resolved: dict, registry: Registry) -> list[str]:
    """Problems of a row against its resolved config: a stage whose registry state does not
    match the config on the stage's settings."""
    code = parse(row.code)
    problems = []
    for stage, number in (("bc", None if code.is_rl else code.bc_number), ("rl", code.rl_number)):
        if number is None:
            continue
        epoch = registry.full(number)[EPOCH_KEY]
        states = stage_states(resolved, registry, epoch)
        flat = states[0 if stage == "bc" else 1]
        if flat is None:
            continue
        found = registry.find(flat, stage)
        if found != number:
            problems.append(
                f"{row.code}: {stage} state gives number {found}, the code has {number}"
            )
    return problems
