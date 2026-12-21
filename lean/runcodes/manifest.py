"""The run manifest: one markdown table row per run, between the markers in runs.md.

A row keeps what no code derives (directory, commit, config file, lengths, dates, rating
output, verdict, status). Its name columns are written from the code and the registry
(lean.runcodes.names), so a hand edit of them does not survive `render`.
"""

import re
from dataclasses import dataclass, fields, replace
from pathlib import Path

from lean.runcodes.codes import RunCode, parse
from lean.runcodes.names import names
from lean.runcodes.registry import Registry

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "docs" / "rewrite" / "runs.md"
BEGIN = "<!-- runs:begin -->"
END = "<!-- runs:end -->"


@dataclass
class Row:
    code: str
    directory: str = ""
    commit: str = ""
    config: str = ""
    bc_source: str = ""
    updates: str = ""
    start: str = ""
    end: str = ""
    rating: str = ""
    verdict: str = ""
    status: str = ""
    state: str = "verified"  # "verified" or "unverified: <reason>"


COLUMNS = (
    ("code", "Code"),
    ("medium", "Name"),
    ("words", "Full words"),
    ("directory", "Directory"),
    ("commit", "Branch @ commit"),
    ("config", "Resolved config"),
    ("bc_source", "BC source"),
    ("updates", "Updates"),
    ("start", "Start"),
    ("end", "End"),
    ("rating", "Rating output"),
    ("verdict", "Verdict"),
    ("status", "Status"),
    ("state", "State"),
)
ROW_FIELDS = tuple(field.name for field in fields(Row))


def row_cells(row: Row, registry: Registry) -> list[str]:
    generated = names(parse(row.code), registry)
    values = {**{name: getattr(row, name) for name in ROW_FIELDS}}
    values["medium"] = generated.medium
    values["words"] = generated.words
    cells = [values[name] for name, _ in COLUMNS]
    for cell in cells:
        if "|" in cell or "\n" in cell:
            raise ValueError(f"manifest cell {cell!r} of {row.code} has a pipe or a newline")
    return cells


def render_table(rows: list[Row], registry: Registry) -> str:
    lines = [
        "| " + " | ".join(title for _, title in COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    lines += ["| " + " | ".join(row_cells(row, registry)) + " |" for row in rows]
    return "\n".join(lines)


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def read_rows(path: Path = MANIFEST_PATH) -> list[Row]:
    text = Path(path).read_text()
    block = text.split(BEGIN, 1)[1].split(END, 1)[0]
    rows = []
    for line in block.strip().splitlines()[2:]:
        cells = dict(zip((name for name, _ in COLUMNS), split_row(line), strict=True))
        rows.append(Row(**{name: cells[name] for name in ROW_FIELDS}))
    return rows


def write_rows(rows: list[Row], registry: Registry, path: Path = MANIFEST_PATH) -> None:
    text = Path(path).read_text()
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    Path(path).write_text(f"{head}{BEGIN}\n{render_table(rows, registry)}\n{END}{tail}")


def find_row(rows: list[Row], text: str) -> Row:
    """The row of a code given in tolerant form; an error for a code not in the manifest."""
    code = str(parse(text))
    for row in rows:
        if row.code == code:
            return row
    raise KeyError(f"{code} is not in the manifest")


def canonical(text: str, rows: list[Row]) -> str:
    """The canonical code of tolerant input, which must be in the manifest."""
    return find_row(rows, text).code


def check(rows: list[Row], registry: Registry) -> list[str]:
    """Problems: duplicate codes, a code whose numbers are not in the registry, an RL row
    without its BC row."""
    problems = []
    seen = set()
    codes = {row.code for row in rows}
    for row in rows:
        code: RunCode = parse(row.code)
        if row.code in seen:
            problems.append(f"{row.code}: twice in the manifest")
        seen.add(row.code)
        for number in (None if code.is_scratch else code.bc_number, code.rl_number):
            if number is not None and number not in registry.states:
                problems.append(f"{row.code}: number {number} is not in the registry")
        if code.repeat > 1 and str(replace(code, repeat=1)) not in codes:
            problems.append(f"{row.code}: the run it repeats has no row")
        if code.is_scratch and not code.is_rl:
            problems.append(f"{row.code}: a scratch (B0) code needs its RL stage")
        elif code.is_rl and not code.is_scratch and str(code.bc_code) not in codes:
            problems.append(f"{row.code}: its BC run {code.bc_code} has no row")
        if not re.fullmatch(r"verified|unverified: .+", row.state):
            problems.append(f"{row.code}: state must be 'verified' or 'unverified: <reason>'")
    return problems
