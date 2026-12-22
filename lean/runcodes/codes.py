"""Run codes: B<number><seed letter> for a BC run, B<n><s>R<m><s> for an RL run.

The number is a configuration state (lean.runcodes.registry); the seed letter is the seed
integer (A is 0, B is 1, ... Z is 25). A repeat of a run with the same state and seed has the
suffix .2, .3, ... (B4AR4A.2).
"""

import re
import string
from dataclasses import dataclass

SEED_LETTERS = string.ascii_uppercase
SEPARATORS = re.compile(r"[\s,\-_]+")
REPEAT = re.compile(r"\s*\.\s*(\d+)\s*$")
PATTERN = re.compile(r"^B(\d+)([A-Z])(?:R(\d+)([A-Z]))?$")


def seed_letter(seed: int) -> str:
    """The letter of a seed: 0 -> A. Seeds beyond Z have no letter."""
    if not 0 <= seed < len(SEED_LETTERS):
        raise ValueError(f"seed {seed} has no letter (seeds 0 to {len(SEED_LETTERS) - 1} do)")
    return SEED_LETTERS[seed]


def letter_seed(letter: str) -> int:
    return SEED_LETTERS.index(letter)


# The BC number of an RL run from freshly initialised weights: B0<seed>R<m><seed>.
SCRATCH_BC_NUMBER = 0


@dataclass(frozen=True)
class RunCode:
    """A BC stage (bc_number, bc_seed) and, for an RL run, the RL stage after it."""

    bc_number: int
    bc_seed: int
    rl_number: int | None = None
    rl_seed: int | None = None
    repeat: int = 1

    def __post_init__(self):
        if (self.rl_number is None) != (self.rl_seed is None):
            raise ValueError("an RL stage needs both its number and its seed")
        if self.repeat < 1:
            raise ValueError(f"repeat {self.repeat} must be 1 or more")

    @property
    def is_rl(self) -> bool:
        return self.rl_number is not None

    @property
    def is_scratch(self) -> bool:
        """An RL run from freshly initialised weights: BC number 0, no BC stage, no BC row."""
        return self.bc_number == SCRATCH_BC_NUMBER

    @property
    def bc_code(self) -> RunCode:
        """The BC run this code starts from (itself for a BC run), without a repeat."""
        return RunCode(self.bc_number, self.bc_seed)

    def __str__(self) -> str:
        text = f"B{self.bc_number}{seed_letter(self.bc_seed)}"
        if self.is_rl:
            text += f"R{self.rl_number}{seed_letter(self.rl_seed)}"
        return text if self.repeat == 1 else f"{text}.{self.repeat}"


def parse(text: str) -> RunCode:
    """A run code from tolerant input: case-insensitive, with spaces, hyphens, commas or
    underscores between the parts ('b 7 a, r 7 b' is B7AR7B) and an optional '.N' repeat."""
    repeat = REPEAT.search(text)
    if repeat is not None:
        text = text[: repeat.start()]
    squeezed = SEPARATORS.sub("", text).upper()
    match = PATTERN.match(squeezed)
    if match is None:
        raise ValueError(
            f"{text!r} is not a run code (B<number><seed letter>[R<number><seed letter>])"
        )
    bc_number, bc_letter, rl_number, rl_letter = match.groups()
    return RunCode(
        int(bc_number),
        letter_seed(bc_letter),
        None if rl_number is None else int(rl_number),
        None if rl_letter is None else letter_seed(rl_letter),
        1 if repeat is None else int(repeat.group(1)),
    )
