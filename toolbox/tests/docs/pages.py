"""The documentation pages as the checks read them: front matter, code spans, fenced blocks,
command lines and links.

The pages are the site's (docs/ without what mkdocs.yml's `exclude_docs` leaves out) and
README.md. Every location is a (page, line) pair, with the page relative to the repository
root, so a failure names where to look.
"""

import dataclasses
import functools
import importlib.util
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
CONFIG = ROOT / "mkdocs.yml"
README = ROOT / "README.md"


def _load_hook():
    """The site's hook (docs/hooks/generated.py), loaded as MkDocs loads it: from its file."""
    spec = importlib.util.spec_from_file_location(
        "docs_generated_hook", DOCS / "hooks" / "generated.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOOK = _load_hook()
PREFIXES = HOOK.PREFIXES  # the dotted names the checks import: the code's and the scripts'
RUNNABLE = re.compile(r"^<!-- runnable(?:: needs (?P<needs>[\w ,-]+))? -->$")
NOT_RUNNABLE = re.compile(r"^<!-- not-runnable: .+ -->$")
# Fences in these languages, or whose first word is a command below, must say whether they
# run (docs/contributing/writing-docs.md). Every fence must name its language.
COMMAND_LANGUAGES = ("bash", "sh", "shell", "console")
CHECKED_LANGUAGES = ("python", "text", *COMMAND_LANGUAGES)
COMMAND_WORDS = ("uv", "python", "pytest", "ruff", "torchrun")
# After a code span: {.plain} is not code, so not checked; {.nolink} is a full name the
# reference has no entry for, so checked but not linked.

_NAME = "(?:" + "|".join(re.escape(prefix) for prefix in PREFIXES) + ")"
FENCE = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})\s*(?P<language>[\w+-]*)")
CODE_SPAN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)(?:\{\.(plain|nolink)\})?")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
AUTOREF = re.compile(rf"\]\[({_NAME}(?:\.\w+)+)\]")
DIRECTIVE = re.compile(rf"^:::\s+({_NAME}(?:\.\w+)*)\s*$")
DOTTED = re.compile(rf"^{_NAME}(?:\.\w+)+$")
# A module run as a command: `python -m package.module ARGUMENTS`, up to a comment or the
# end of the line.
MODULE_COMMAND = re.compile(rf"python3? -m ({_NAME}(?:\.\w+)*)((?:[ \t]+[^\s#`]+)*)")
PATH_TAIL = re.compile(r"^[\w./-]+(?:::\w+)?$")


def top_level() -> frozenset[str]:
    """The repository's top-level directories a path in backticks can start with."""
    return frozenset(
        path.name
        for path in ROOT.iterdir()
        if path.is_dir() and (not path.name.startswith(".") or path.name == ".github")
    )


def is_repository_path(span: str) -> bool:
    """`span` reads as a path from the repository root: its first part is a top-level
    directory, the rest path characters (and `::name` for a test or a function)."""
    first, slash, _ = span.partition("/")
    return bool(slash) and first in top_level() and PATH_TAIL.match(span) is not None


@functools.cache
def excluded():
    """mkdocs.yml's `exclude_docs` as MkDocs reads it: gitignore patterns under docs/. Read
    with MkDocs' own loader and matcher, which the docs dependency group installs."""
    import pathspec
    from mkdocs.utils.yaml import yaml_load

    with CONFIG.open("rb") as file:
        patterns = yaml_load(file).get("exclude_docs", "")
    return pathspec.GitIgnoreSpec.from_lines(patterns.splitlines())


@dataclasses.dataclass(frozen=True)
class Fence:
    page: str
    line: int  # the opening fence's line
    language: str
    marker: str  # the line before the fence (stripped), "" if none
    code: str

    @property
    def runnable(self) -> bool:
        return RUNNABLE.match(self.marker) is not None

    @property
    def needs(self) -> tuple[str, ...]:
        """What a runnable block needs beyond the installed project (`<!-- runnable: needs
        EGL -->`): names the examples test knows how to look for."""
        match = RUNNABLE.match(self.marker)
        listed = match.group("needs") if match else None
        return tuple(name.strip() for name in listed.split(",")) if listed else ()

    @property
    def marked(self) -> bool:
        return self.runnable or NOT_RUNNABLE.match(self.marker) is not None

    @property
    def needs_marker(self) -> bool:
        words = self.code.split()
        return self.language in CHECKED_LANGUAGES or bool(words and words[0] in COMMAND_WORDS)

    @property
    def location(self) -> str:
        return f"{self.page}:{self.line}"


@dataclasses.dataclass(frozen=True)
class Page:
    path: pathlib.Path

    @property
    def name(self) -> str:
        return str(self.path.relative_to(ROOT))

    @property
    def on_site(self) -> bool:
        """Built by MkDocs (README.md is read on GitHub, without the hook)."""
        return DOCS in self.path.parents

    @property
    def lines(self) -> list[str]:
        return self.path.read_text().splitlines()

    def front_matter(self) -> dict[str, list[str]]:
        """The page's front matter: each key to its list of values. Supports the forms
        these pages use: `key: [a, b]`, `key: []`, `key: value` and a block list (`key:`
        then `- a`)."""
        lines = self.lines
        if not lines or lines[0].strip() != "---":
            return {}
        out: dict[str, list[str]] = {}
        key = None
        for line in lines[1:]:
            if line.strip() == "---":
                return out
            item = re.match(r"^\s+-\s+(.+?)\s*$", line)
            if item and key is not None:
                out[key].append(item.group(1).strip("'\""))
                continue
            pair = re.match(r"^(\w+):\s*(.*?)\s*$", line)
            if not pair:
                raise ValueError(f"{self.name}: cannot read front matter line {line!r}")
            key, value = pair.groups()
            if value.startswith("[") and value.endswith("]"):
                inner = value[1:-1].strip()
                out[key] = [v.strip().strip("'\"") for v in inner.split(",")] if inner else []
            elif value:
                out[key] = [value.strip("'\"")]
            else:
                out[key] = []
        raise ValueError(f"{self.name}: front matter is not closed")

    def fences(self) -> list[Fence]:
        out = []
        lines = self.lines
        index = 0
        while index < len(lines):
            opening = FENCE.match(lines[index])
            if not opening:
                index += 1
                continue
            fence, indent = opening.group("fence"), len(opening.group("indent"))
            body = []
            end = index + 1
            while end < len(lines) and not lines[end].strip().startswith(fence):
                body.append(lines[end][indent:])
                end += 1
            before = index - 1
            while before >= 0 and not lines[before].strip():
                before -= 1
            marker = lines[before].strip() if before >= 0 else ""
            language = opening.group("language").lower()
            out.append(Fence(self.name, index + 1, language, marker, "\n".join(body) + "\n"))
            index = end + 1
        return out

    def prose(self) -> list[tuple[int, str]]:
        """(line number, text) of every line outside fenced blocks and front matter."""
        lines = self.lines
        inside = set()
        for fence in self.fences():
            end = fence.line + len(fence.code.splitlines())
            inside.update(range(fence.line, end + 2))
        if lines and lines[0].strip() == "---":
            closing = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
            inside.update(range(1, closing + 2))
        return [(number, line) for number, line in enumerate(lines, 1) if number not in inside]

    def code_references(self) -> list[tuple[int, str]]:
        """(line, reference): dotted names (in backticks, mkdocstrings links or `:::`
        directives) and repository paths (in backticks), outside fenced blocks."""
        out = []
        for number, line in self.prose():
            directive = DIRECTIVE.match(line)
            if directive:
                out.append((number, directive.group(1)))
            out.extend((number, name) for name in AUTOREF.findall(line))
            for span, mark in CODE_SPAN.findall(line):
                span = span.strip()
                if mark != "plain" and (DOTTED.match(span) or is_repository_path(span)):
                    out.append((number, span))
        return out

    def code_spans(self) -> list[tuple[int, str]]:
        """(line, span) of every code span outside fenced blocks not marked `{.plain}`."""
        return [
            (number, span.strip())
            for number, line in self.prose()
            for span, mark in CODE_SPAN.findall(line)
            if mark != "plain"
        ]

    def commands(self) -> list[tuple[int, str, str]]:
        """(line, module, arguments) of every `python -m MODULE ...` command of the code's or
        the scripts', in fenced blocks (with backslash continuations joined) and in code
        spans. Comments are dropped."""
        out = []
        for fence in self.fences():
            if fence.language == "python":
                continue
            lines = fence.code.splitlines()
            index = 0
            while index < len(lines):
                start, text = index, lines[index]
                while text.rstrip().endswith("\\") and index + 1 < len(lines):
                    index += 1
                    text = text.rstrip()[:-1] + " " + lines[index]
                found = MODULE_COMMAND.findall(text.split(" #")[0])
                out.extend((fence.line + 1 + start, module, rest) for module, rest in found)
                index += 1
        for number, span in self.code_spans():
            out.extend((number, module, rest) for module, rest in MODULE_COMMAND.findall(span))
        return out

    def links(self) -> list[tuple[int, str]]:
        """(line, target) of every relative Markdown link outside fenced blocks."""
        return [
            (number, target)
            for number, line in self.prose()
            for target in LINK.findall(line)
            if not re.match(r"^[a-z]+:", target) and not target.startswith("#")
        ]


# The run records: tables that the code writes, on the site and not held to the pages' rules.
RECORDS = ("results/runs.md", "results/arms-results.md")


def site_pages() -> list[Page]:
    """Every written Markdown page MkDocs builds: docs/ without `exclude_docs` and RECORDS."""
    spec = excluded()
    return [
        Page(path)
        for path in sorted(DOCS.rglob("*.md"))
        if (name := path.relative_to(DOCS).as_posix()) not in RECORDS and not spec.match_file(name)
    ]


def pages() -> list[Page]:
    """The site's pages, then README.md."""
    return [*site_pages(), Page(README)]


def fences() -> list[Fence]:
    """Every fenced block of every page of the site."""
    return [fence for page in site_pages() for fence in page.fences()]
