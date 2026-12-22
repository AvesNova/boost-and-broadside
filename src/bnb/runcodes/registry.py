"""The state registry: one append-only counter of configuration states shared by BC and RL.

states.json holds {"baseline": flat, "states": {"1": differences, ...}}: a flat state is the
settings of bnb.runcodes.settings.flatten, and the file keeps of each state what differs from the
baseline. A number, once used, means exactly that state forever. A stage's number is the lowest
whose state agrees with the run's on the settings that matter to the stage (BC: classes bc and both;
RL: rl and both); a stage with no such number gets the next unused one. The baseline gives the value
of a setting that a state predates. The code epoch (EPOCH_KEY in a state) is an integer bumped by
hand when a change that is not a setting alters results; "epochs" lists each with its commit and
reason. A state belongs to one epoch, so the same settings under a new epoch are a new state.
"""

import json
from pathlib import Path

from bnb.runcodes.settings import flatten, load_map, stage_keys

REGISTRY_PATH = Path(__file__).with_name("states.json")
EPOCH_KEY = "run.code_epoch"


class MissingBaselineError(ValueError):
    """A setting that a state and the baseline both lack a value for."""


class Registry:
    def __init__(
        self,
        baseline: dict,
        states: dict[int, dict],
        mapping: dict[str, str],
        epochs: list[dict] | None = None,
    ):
        self.baseline = baseline
        self.states = states
        self.mapping = mapping
        self.epochs = epochs or [{"epoch": 0, "commit": None, "reason": "first registrations"}]

    @classmethod
    def load(cls, path: Path = REGISTRY_PATH, mapping: dict[str, str] | None = None) -> Registry:
        data = json.loads(Path(path).read_text())
        states = {int(number): state for number, state in data["states"].items()}
        return cls(
            data["baseline"],
            states,
            load_map() if mapping is None else mapping,
            data.get("epochs"),
        )

    def save(self, path: Path = REGISTRY_PATH) -> None:
        missing = object()
        differences = {
            str(number): {
                key: value
                for key, value in self.states[number].items()
                if self.baseline.get(key, missing) != value
            }
            for number in sorted(self.states)
        }
        data = {"baseline": self.baseline, "epochs": self.epochs, "states": differences}
        Path(path).write_text(json.dumps(data, indent=1) + "\n")

    def full(self, number: int) -> dict:
        """State `number` with the baseline's value for each setting the state predates."""
        return {**self.baseline, **self.states[number]}

    @property
    def current_epoch(self) -> int:
        return self.epochs[-1]["epoch"]

    def bump_epoch(self, commit: str, reason: str) -> int:
        """Start the next code epoch (a change that is not a setting alters results)."""
        self.epochs.append({"epoch": self.current_epoch + 1, "commit": commit, "reason": reason})
        return self.current_epoch

    def flat(self, resolved: dict, epoch: int | None = None) -> dict:
        """The state of a resolved config under `epoch` (default: the current code epoch)."""
        flat = flatten(resolved, self.mapping)
        flat[EPOCH_KEY] = self.current_epoch if epoch is None else epoch
        return flat

    def find(self, flat: dict, stage: str) -> int | None:
        """The lowest number whose state matches `flat` on the settings that matter to `stage`."""
        candidate = {**self.baseline, **flat}
        for number in sorted(self.states):
            state = self.full(number)
            keys = set(stage_keys(candidate, stage, self.mapping))
            keys |= set(stage_keys(state, stage, self.mapping))
            missing = sorted(key for key in keys if key not in candidate or key not in state)
            if missing:
                raise MissingBaselineError(
                    f"settings {missing} are in the baseline of no state: run "
                    "`python -m bnb.runcodes extend-baseline` with the tree that has them"
                )
            if all(candidate[key] == state[key] for key in keys):
                return number
        return None

    def allocate(self, flat: dict) -> int:
        number = max(self.states, default=0) + 1
        self.states[number] = dict(flat)
        return number

    def assign(self, bc_flat: dict | None, rl_flat: dict | None) -> tuple[int | None, int | None]:
        """The BC and RL numbers for a run's stage states (None for a stage the run lacks).
        A full run passes the same state twice; a stage without a match shares one new number
        with the other stage when both lack one. Allocates (and the caller saves)."""
        numbers = {"bc": None, "rl": None}
        new = None
        for stage, flat in (("bc", bc_flat), ("rl", rl_flat)):
            if flat is None:
                continue
            numbers[stage] = self.find(flat, stage)
            if numbers[stage] is None:
                if new is None or self.states[new] != flat:
                    new = self.allocate(flat)
                numbers[stage] = new
        return numbers["bc"], numbers["rl"]

    def extend_baseline(self, defaults_flat: dict) -> list[str]:
        """Add the settings of `defaults_flat` the baseline lacks; the added keys."""
        added = sorted(set(defaults_flat) - set(self.baseline))
        for key in added:
            self.baseline[key] = defaults_flat[key]
        return added
