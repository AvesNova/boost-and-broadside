"""An experiment's spec (a TOML file): its arms, seeds, stage, budgets and rating, and the
seed bookkeeping between the screen and confirm stages.

    name = "recipe-seeds"
    stage = "confirm"                 # "screen" (exploratory) or "confirm" (reported)
    root = "/path/to/data/experiments/recipe-seeds"   # run folders (relative: to this file)
    seeds = [7101, 7102, 7103]        # every arm runs every seed
    screened = ["recipe-screen.toml"] # confirm (required): the screen specs it confirms
    baseline = "control"              # paired differences against it (default: the first arm)
    wandb = "online"

    [primary]                         # the one comparison the experiment is for (required)
    arm = "entropy"                   # against the baseline
    size = 4                          # one of the rating sizes
    measure = "rating_difference"     # the paired rating difference (arm - baseline)

    [budget]
    bc_updates = 60
    rl_updates = 120
    envs = 2048                       # optional (default LearnConfig.environments)

    [base.learn]                      # every run's changes (lean.train --settings sections)
    league_spare_slots = 8

    [[arms]]
    name = "control"

    [[arms]]
    name = "entropy"
    bc = "shared"                     # "shared" (default): one BC per seed on the base settings
    learn = { entropy_coefficient = 0.01 }

    [rating]
    weights = "ema"
    anchor = "yardstick"
    target_elo = 30.0                 # the ladder's target standard error per run, Elo
    sizes = [{ size = 4, budget = 6000 }, { size = 16, budget = 2500 }, { size = 64, budget = 600 }]

An arm's settings are the base's with its own sections' fields on top. A shared-BC arm's BC
stage is the base's; its RL stage runs the arm's settings from that BC. An arm with model,
game, BC (BC_FIELDS) or critic-level (CRITIC_LEVEL_FIELDS) changes needs its own BC
(`bc = "own"`): a shared BC would silently keep the base's. An RL job's settings file has no
model fields: it takes the model of the BC checkpoint it starts from.

The rating sizes must include REQUIRED_SIZES (4, 16 and 64 a side); the rating's games are the
spec's game (the base's game section) with the standard spawn. The primary comparison is
reported first by the analysis; everything else is secondary (unadjusted for multiplicity).
A confirm spec names its screen specs; the number of arms they screened is recorded in the
manifest and printed by the analysis.
"""

import copy
import dataclasses
import hashlib
import json
import tomllib
from pathlib import Path

SECTIONS = ("learn", "game", "model")
STAGES = ("screen", "confirm")
BC_MODES = ("shared", "own")
WANDB_MODES = ("online", "offline", "off")
WEIGHTS = ("ema", "uniform", "live")
TOP_LEVEL = {
    "name",
    "stage",
    "root",
    "seeds",
    "screened",
    "baseline",
    "wandb",
    "budget",
    "base",
    "arms",
    "rating",
    "ledger",
    "lock",
    "primary",
}
ARM_KEYS = {"name", "bc", *SECTIONS}
BUDGET_KEYS = {"bc_updates", "rl_updates", "envs"}
RATING_KEYS = {"weights", "anchor", "target_elo", "sizes", "store", "csv", "include_bc"}
LEDGER_NAME = "seed-ledger.json"
REQUIRED_SIZES = (4, 16, 64)
DEFAULT_SIZES = (
    {"size": 4, "budget": 6000},
    {"size": 16, "budget": 2500},
    {"size": 64, "budget": 600},
)
MEASURES = ("rating_difference",)
PRIMARY_KEYS = {"arm", "size", "measure"}
# The LearnConfig fields the BC stage reads: an arm changing one needs its own BC.
BC_FIELDS = ("bc_warmup_steps", "bc_updates", "bc_coefficient")
# Learn fields that set the critic's levels (the value head's shape): a BC checkpoint's critic
# has the base's.
CRITIC_LEVEL_FIELDS = ("objective_levels", "single_critic")


class SpecError(ValueError):
    """A spec that cannot run as written."""


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    bc: str  # "shared" or "own"
    changes: dict  # {section: {field: value}}, the arm's own changes


@dataclasses.dataclass(frozen=True)
class RatingSize:
    size: int
    budget: int


@dataclasses.dataclass(frozen=True)
class Rating:
    weights: str
    anchor: str
    target_elo: float
    sizes: tuple[RatingSize, ...]
    store: Path
    csv: Path
    include_bc: bool


@dataclasses.dataclass(frozen=True)
class Primary:
    arm: str  # compared with the baseline
    size: int  # a rating size
    measure: str  # one of MEASURES


@dataclasses.dataclass(frozen=True)
class Spec:
    path: Path
    name: str
    stage: str
    root: Path
    seeds: tuple[int, ...]
    screened: tuple[Path, ...]
    baseline: str
    wandb: str
    bc_updates: int
    rl_updates: int
    envs: int | None
    base: dict  # {section: {field: value}}
    arms: tuple[Arm, ...]
    rating: Rating
    primary: Primary
    ledger: Path
    lock: Path
    text: str  # the file's text, for its hash

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def arm(self, name: str) -> Arm:
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise KeyError(name)

    def settings(self, arm: Arm | None) -> dict:
        """The run's --settings: the base's sections with the arm's fields on top (`None`: the
        base alone, a shared BC's)."""
        merged = {section: dict(self.base.get(section, {})) for section in SECTIONS}
        if arm is not None:
            for section in SECTIONS:
                merged[section].update(arm.changes.get(section, {}))
        return merged


def default_lock() -> Path:
    """The GPU lock beside the repository: <repository's parent>/data/gpu.lock."""
    return Path(__file__).resolve().parents[2].parent / "data" / "gpu.lock"


def resolve(base: Path, text: str) -> Path:
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def check_keys(where: str, table: dict, allowed: set) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)} (known: {sorted(allowed)})")


def check_sections(where: str, table: dict) -> dict:
    """{section: {field: value}} of a base or arm table, each field checked against its
    config's fields."""
    from lean.game import GameConfig
    from lean.learn import LearnConfig
    from lean.model import ModelConfig

    configs = {"learn": LearnConfig, "game": GameConfig, "model": ModelConfig}
    sections = {}
    for section in SECTIONS:
        changes = table.get(section, {}) or {}
        if not isinstance(changes, dict):
            raise SpecError(f"{where}.{section}: a table of fields")
        fields = {field.name for field in dataclasses.fields(configs[section])}
        unknown = set(changes) - fields
        if unknown:
            raise SpecError(
                f"{where}.{section}: {configs[section].__name__} has no fields {sorted(unknown)}"
            )
        sections[section] = dict(changes)
    return sections


def positive_integer(where: str, value, allow_none: bool = False) -> int | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SpecError(f"{where}: a positive integer (got {value!r})")
    return value


def parse(path: Path, text: str | None = None, check_seeds: bool = True) -> Spec:
    """The spec at `path` (or `text` as if read from it), checked; a confirm spec's seeds
    checked fresh against the screen stage's (`check_seeds`; fresh_seed_conflicts)."""
    path = Path(path).resolve()
    text = path.read_text() if text is None else text
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise SpecError(f"{path}: {error}") from error
    check_keys(str(path), data, TOP_LEVEL)
    here = path.parent
    for key in ("name", "stage", "root", "seeds", "budget", "arms"):
        if key not in data:
            raise SpecError(f"{path}: `{key}` is required")
    name = data["name"]
    if not isinstance(name, str) or not name or "/" in name:
        raise SpecError(f"name: a non-empty string without '/' (got {name!r})")
    stage = data["stage"]
    if stage not in STAGES:
        raise SpecError(f"stage: one of {STAGES} (got {stage!r})")
    seeds = data["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds)
    ):
        raise SpecError(f"seeds: a non-empty list of non-negative integers (got {seeds!r})")
    if len(set(seeds)) != len(seeds):
        raise SpecError(f"seeds: repeated seeds in {seeds}")
    budget = data["budget"]
    check_keys("budget", budget, BUDGET_KEYS)
    bc_updates = positive_integer("budget.bc_updates", budget.get("bc_updates"))
    rl_updates = positive_integer("budget.rl_updates", budget.get("rl_updates"))
    envs = positive_integer("budget.envs", budget.get("envs"), allow_none=True)
    base_table = data.get("base", {})
    check_keys("base", base_table, set(SECTIONS))
    base = check_sections("base", base_table)
    from lean.learn import LearnConfig

    base_critic_levels = {
        name: base["learn"].get(name, getattr(LearnConfig, name)) for name in CRITIC_LEVEL_FIELDS
    }

    arms = []
    for index, table in enumerate(data["arms"]):
        check_keys(f"arms[{index}]", table, ARM_KEYS)
        arm_name = table.get("name")
        if not isinstance(arm_name, str) or not arm_name or "/" in arm_name:
            raise SpecError(f"arms[{index}].name: a non-empty string without '/'")
        bc = table.get("bc", "shared")
        if bc not in BC_MODES:
            raise SpecError(f"arms[{index}].bc: one of {BC_MODES} (got {bc!r})")
        changes = check_sections(f"arms[{index}]", table)
        if bc == "shared" and changes["model"]:
            raise SpecError(
                f'arm {arm_name}: model changes need the arm\'s own BC (bc = "own"): RL starts '
                "from the BC checkpoint's model"
            )
        for name, base_value in base_critic_levels.items():
            if bc == "shared" and changes["learn"].get(name, base_value) != base_value:
                raise SpecError(
                    f'arm {arm_name}: {name} changes need the arm\'s own BC (bc = "own"): '
                    "the BC checkpoint's critic has the base's levels"
                )
        if bc == "shared" and changes["game"]:
            raise SpecError(
                f'arm {arm_name}: game changes need the arm\'s own BC (bc = "own"): a shared BC '
                "is trained in the base's game and would silently keep it"
            )
        bc_changes = sorted(set(changes["learn"]) & set(BC_FIELDS))
        if bc == "shared" and bc_changes:
            raise SpecError(
                f'arm {arm_name}: BC settings {bc_changes} need the arm\'s own BC (bc = "own"): '
                "a shared BC runs the base's and would silently keep them"
            )
        arms.append(Arm(arm_name, bc, changes))
    if not arms:
        raise SpecError("arms: at least one arm")
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names) or "shared-bc" in names:
        raise SpecError(f"arms: names must be distinct and not 'shared-bc' (got {names})")
    baseline = data.get("baseline", names[0])
    if baseline not in names:
        raise SpecError(f"baseline: one of the arms {names} (got {baseline!r})")
    wandb = data.get("wandb", "online")
    if wandb not in WANDB_MODES:
        raise SpecError(f"wandb: one of {WANDB_MODES}")

    root = resolve(here, data["root"])
    rating_table = data.get("rating", {})
    check_keys("rating", rating_table, RATING_KEYS)
    weights = rating_table.get("weights", "ema")
    if weights not in WEIGHTS:
        raise SpecError(f"rating.weights: one of {WEIGHTS}")
    sizes = []
    for index, entry in enumerate(rating_table.get("sizes", DEFAULT_SIZES)):
        check_keys(f"rating.sizes[{index}]", entry, {"size", "budget"})
        sizes.append(
            RatingSize(
                positive_integer(f"rating.sizes[{index}].size", entry.get("size")),
                positive_integer(f"rating.sizes[{index}].budget", entry.get("budget")),
            )
        )
    if len({size.size for size in sizes}) != len(sizes):
        raise SpecError("rating.sizes: repeated sizes")
    missing_sizes = sorted(set(REQUIRED_SIZES) - {size.size for size in sizes})
    if missing_sizes:
        raise SpecError(
            f"rating.sizes: must include {list(REQUIRED_SIZES)} a side (the sizes every "
            f"experiment is rated at); missing {missing_sizes}"
        )
    target_elo = rating_table.get("target_elo", 30.0)
    if not isinstance(target_elo, (int, float)) or isinstance(target_elo, bool) or target_elo <= 0:
        raise SpecError("rating.target_elo: a positive number (Elo)")
    rating = Rating(
        weights=weights,
        anchor=rating_table.get("anchor", "yardstick"),
        target_elo=float(target_elo),
        sizes=tuple(sizes),
        store=resolve(root, rating_table.get("store", "ratings/games.sqlite")),
        csv=resolve(root, rating_table.get("csv", "ratings/ratings.csv")),
        include_bc=bool(rating_table.get("include_bc", False)),
    )
    screened = tuple(resolve(here, item) for item in data.get("screened", []))
    if stage == "screen" and screened:
        raise SpecError("screened: only a confirm spec names screen specs")
    if stage == "confirm" and not screened:
        raise SpecError(
            "screened: a confirm spec names the screen spec(s) it confirms (their arms count "
            "towards the comparisons the screen made)"
        )
    if "primary" not in data:
        raise SpecError(
            "primary: required, the one comparison the experiment is for: "
            '[primary] arm = "...", size = 4, measure = "rating_difference"'
        )
    primary_table = data["primary"]
    check_keys("primary", primary_table, PRIMARY_KEYS)
    for key in sorted(PRIMARY_KEYS):
        if key not in primary_table:
            raise SpecError(f"primary.{key}: required")
    primary = Primary(primary_table["arm"], primary_table["size"], primary_table["measure"])
    if primary.arm not in names or primary.arm == baseline:
        raise SpecError(
            f"primary.arm: an arm other than the baseline {baseline!r} (got {primary.arm!r})"
        )
    if primary.size not in {size.size for size in sizes}:
        raise SpecError(f"primary.size: one of the rating sizes (got {primary.size!r})")
    if primary.measure not in MEASURES:
        raise SpecError(f"primary.measure: one of {MEASURES} (got {primary.measure!r})")
    spec = Spec(
        path=path,
        name=name,
        stage=stage,
        root=root,
        seeds=tuple(seeds),
        screened=screened,
        baseline=baseline,
        wandb=wandb,
        bc_updates=bc_updates,
        rl_updates=rl_updates,
        envs=envs,
        base=base,
        arms=tuple(arms),
        rating=rating,
        primary=primary,
        ledger=resolve(here, data["ledger"]) if "ledger" in data else root.parent / LEDGER_NAME,
        lock=resolve(here, data["lock"]) if "lock" in data else default_lock(),
        text=text,
    )
    if check_seeds:
        conflicts = fresh_seed_conflicts(spec)
        if conflicts:
            raise SpecError(
                "confirm stage: seeds already used in screening (confirmation needs fresh "
                "seeds): " + "; ".join(conflicts)
            )
    return spec


def read_ledger(path: Path) -> list[dict]:
    """The seed ledger: one entry per (experiment, stage, seed) a runner has started."""
    if not path.exists():
        return []
    return json.loads(path.read_text())


def screen_seeds(spec: Spec) -> dict[int, list[str]]:
    """Every seed the screen stage has used or plans: {seed: [where]} from the named screen
    specs and the ledger's screen entries."""
    used: dict[int, list[str]] = {}
    for screened_path in spec.screened:
        if not screened_path.exists():
            raise SpecError(f"screened: {screened_path} does not exist")
        screened = parse(screened_path, check_seeds=False)
        if screened.stage != "screen":
            raise SpecError(f"screened: {screened_path} is a {screened.stage} spec, not a screen")
        for seed in screened.seeds:
            used.setdefault(seed, []).append(f"spec {screened_path.name}")
    for entry in read_ledger(spec.ledger):
        if entry["stage"] == "screen":
            used.setdefault(entry["seed"], []).append(f"ledger ({entry['experiment']})")
    return used


def screened_arms(spec: Spec) -> int:
    """The arms the named screen specs screened (0 for a screen spec)."""
    return sum(len(parse(path, check_seeds=False).arms) for path in spec.screened)


def fresh_seed_conflicts(spec: Spec) -> list[str]:
    """A confirm spec's seeds the screen stage used ([] for a screen spec)."""
    if spec.stage != "confirm":
        return []
    used = screen_seeds(spec)
    return [
        f"seed {seed} ({', '.join(sorted(set(used[seed])))})" for seed in spec.seeds if seed in used
    ]


def record_seeds(spec: Spec, when: str) -> None:
    """Add the spec's seeds to its ledger (once per experiment, stage and seed)."""
    entries = read_ledger(spec.ledger)
    known = {(entry["experiment"], entry["stage"], entry["seed"]) for entry in entries}
    added = [
        dict(experiment=spec.name, stage=spec.stage, seed=seed, spec=str(spec.path), recorded=when)
        for seed in spec.seeds
        if (spec.name, spec.stage, seed) not in known
    ]
    if not added:
        return
    spec.ledger.parent.mkdir(parents=True, exist_ok=True)
    write_json(spec.ledger, entries + added)


def write_json(path: Path, value) -> None:
    """`value` as JSON at `path`, through a temporary file (a reader never sees half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def settings_hash(value) -> str:
    """A short hash of a JSON value (keys sorted)."""
    canonical = json.dumps(copy.deepcopy(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
