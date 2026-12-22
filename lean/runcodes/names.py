"""The three name forms of a run and its directory, unit and rating names, all derived from
the run code and the state registry (never typed by hand).

A stage's terms come from its state against the registry's baseline: the next-state
coefficient always (ns<coefficient x 100, three digits>), then +opp (opponent win-rate critic),
+ego (state critic), +e<epochs>m<minibatches> (with the learning rate and warm-up that scale
with the minibatch count), +lop<rungs> (the lopsided league's splits, e.g. +lop3v4-3v5-2v4;
the ratio cap they meet is not shown), +v<N> (N v N specialist), then every other changed
setting as +<name>=<value>.
"""

import json
import re
from dataclasses import dataclass

from lean.runcodes.codes import RunCode
from lean.runcodes.registry import Registry
from lean.runcodes.settings import stage_keys

NEXT_STATE = "learn.next_state_coefficient"
EPOCH_KEYS = ("learn.epochs", "learn.minibatches")
EPOCH_SCALED_KEYS = ("learn.learning_rate", "learn.warmup_steps")
TEAM_KEYS = ("learn.team_size_minimum", "learn.team_size_maximum")
OPPONENT = "model.opponent_win_rate_critic"
STATE_CRITIC = "model.state_critic"
LOPSIDED = "learn.lopsided_splits"
# Only checks the rungs' ratios, which the rungs in the +lop tag show.
LOPSIDED_RATIO_MAXIMUM = "learn.lopsided_ratio_maximum"


@dataclass(frozen=True)
class Term:
    tag: str  # "ns010", "+opp", "+e4m8", "+bc_updates=48"
    words: str  # "Next state 010", "win-rate critic", "4 epochs, 8 minibatches"


def format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def next_state_digits(coefficient: float) -> str:
    scaled = coefficient * 100
    if abs(scaled - round(scaled)) < 1e-6:
        return f"{round(scaled):03d}"
    return f"{scaled:g}"


def stage_terms(registry: Registry, number: int, stage: str) -> list[Term]:
    """The terms of state `number` for `stage` ("bc" or "rl"), next state first."""
    state = registry.full(number)
    baseline = registry.baseline
    relevant = set(stage_keys(state, stage, registry.mapping))
    consumed = set()
    digits = next_state_digits(state[NEXT_STATE])
    terms = [Term(f"ns{digits}", f"Next state {digits}")]
    consumed.add(NEXT_STATE)
    for key, tag, words in (
        (OPPONENT, "+opp", "win-rate critic"),
        (STATE_CRITIC, "+ego", "state critic"),
    ):
        consumed.add(key)
        if key in relevant and state.get(key):
            terms.append(Term(tag, words))
    if any(state.get(key) != baseline.get(key) for key in EPOCH_KEYS if key in relevant):
        epochs, minibatches = (state[key] for key in EPOCH_KEYS)
        terms.append(
            Term(f"+e{epochs}m{minibatches}", f"{epochs} epochs, {minibatches} minibatches")
        )
        consumed.update(EPOCH_KEYS + EPOCH_SCALED_KEYS)
    splits = state.get(LOPSIDED)
    consumed.update((LOPSIDED, LOPSIDED_RATIO_MAXIMUM))
    if LOPSIDED in relevant and splits:
        rungs = [f"{live}v{league}" for live, league in splits]
        terms.append(Term(f"+lop{'-'.join(rungs)}", f"lopsided league {' '.join(rungs)}"))
    sizes = [state.get(key) for key in TEAM_KEYS]
    if all(key in relevant for key in TEAM_KEYS) and sizes[0] == sizes[1] != baseline.get(
        TEAM_KEYS[0]
    ):
        terms.append(Term(f"+v{sizes[0]}", f"{sizes[0]}v{sizes[0]} specialist"))
        consumed.update(TEAM_KEYS)
    for key in sorted(relevant - consumed):
        if state[key] != baseline.get(key):
            name = key.split(".", 1)[1]
            value = format_value(state[key])
            terms.append(Term(f"+{name}={value}", f"{name.replace('_', ' ')} {value}"))
    return terms


def tag_text(terms: list[Term]) -> str:
    return "".join(term.tag for term in terms)


def words_text(terms: list[Term]) -> str:
    return ", ".join(term.words for term in terms)


@dataclass(frozen=True)
class Names:
    code: str
    medium: str
    words: str
    slug: str
    directory: str
    unit: str
    rating: str


def names(code: RunCode, registry: Registry, slug: str | None = None) -> Names:
    """All name forms of `code`. The slug defaults to the run's last stage's tags."""
    if code.is_scratch:
        return scratch_names(code, registry, slug)
    bc_terms = stage_terms(registry, code.bc_number, "bc")
    bc_tags = tag_text(bc_terms)
    if not code.is_rl:
        medium = f"bc:{bc_tags}-s{code.bc_seed}"
        words = f"{words_text(bc_terms)}, seed {code.bc_seed}"
        last_tags = bc_tags
    else:
        rl_terms = stage_terms(registry, code.rl_number, "rl")
        rl_tags = tag_text(rl_terms)
        last_tags = rl_tags
        if rl_terms == bc_terms:
            medium = f"{bc_tags} · bc s{code.bc_seed} → rl s{code.rl_seed}"
            if code.bc_seed == code.rl_seed:
                words = f"{words_text(bc_terms)}, seed {code.bc_seed}"
            else:
                words = f"{words_text(bc_terms)}, BC seed {code.bc_seed}, RL seed {code.rl_seed}"
        else:
            medium = f"bc:{bc_tags}-s{code.bc_seed} → rl:{rl_tags}-s{code.rl_seed}"
            differing = [term for term in rl_terms if term not in bc_terms]
            rl_words = words_text(differing) if differing else "BC settings"
            words = (
                f"BC: {words_text(bc_terms)}, seed {code.bc_seed} · "
                f"RL: {rl_words}, seed {code.rl_seed}"
            )
    return finish_names(code, medium, words, last_tags, slug)


def scratch_names(code: RunCode, registry: Registry, slug: str | None) -> Names:
    """The name forms of an RL run from freshly initialised weights (no BC stage)."""
    if not code.is_rl:
        raise ValueError(f"{code} has no stage: a scratch (B0) code needs its RL stage")
    rl_terms = stage_terms(registry, code.rl_number, "rl")
    rl_tags = tag_text(rl_terms)
    medium = f"scratch (no BC) → rl:{rl_tags}-s{code.rl_seed}"
    words = f"No BC (fresh weights), RL: {words_text(rl_terms)}, seed {code.rl_seed}"
    return finish_names(code, medium, words, rl_tags, slug)


def finish_names(code: RunCode, medium: str, words: str, last_tags: str, slug: str | None) -> Names:
    """The repeat suffix, the slug and the derived names around a run's medium and words."""
    if code.repeat > 1:
        medium = f"{medium} (repeat {code.repeat})"
        words = f"{words}, repeat {code.repeat}"
    if slug is None:
        slug = re.sub(r"[^a-z0-9_.-]", "", last_tags.lower().replace("+", "-"))
    return Names(
        code=str(code),
        medium=medium,
        words=words,
        slug=slug,
        directory=f"{code}_{slug}",
        unit=f"bnb-{code}",
        rating=f"out-{code}",
    )
