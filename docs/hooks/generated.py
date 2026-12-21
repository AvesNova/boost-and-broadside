"""MkDocs hook: content generated from the code and the project file at build time.

A page asks for a block with a line of its own, outside a fenced block:

    <!-- generated: map-settings -->

The hook replaces the line with Markdown built from the code (`CODE`), `pyproject.toml` or
the tree. An unknown name fails the build. `BLOCKS` lists every name; `render(name, page)`
is what the tests call.

It also turns every backticked dotted name in the prose that starts with one of `PREFIXES`
into a link to the reference, so readers can click through and the strict build checks each
one.

The code's package name is written once, in `CODE`: every generator imports through
`_module`, so a rename of the package is one edit here.
"""

import argparse
import ast
import dataclasses
import importlib
import inspect
import io
import pathlib
import posixpath
import re
import sys
import tokenize
import tomllib
from collections.abc import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
CODE = "lean"  # the code's package: the one edit when it is renamed
SCRIPTS = "toolbox"  # the scripts run by hand, a top-level directory beside the package
PREFIXES = (CODE, SCRIPTS)  # a backticked dotted name under one of these is checked and linked
REFERENCE = "reference"  # the reference pages' directory under docs/
_NAME = "(?:" + "|".join(re.escape(prefix) for prefix in PREFIXES) + r")(?:\.\w+)+"
MARKER = re.compile(r"^<!-- generated: ([a-z0-9-]+) -->[ \t]*$", re.MULTILINE)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
# A backticked dotted name not already inside a link: `a.b.c` -> [`a.b.c`][a.b.c]. A span
# followed by an attribute list ({.plain}, {.nolink}) is left as it is.
CODE_NAME = re.compile(rf"(?<![\[`])`({_NAME})`(?![`\]{{])")

# MkDocs restores sys.path after loading a hook, and the scripts are not installed: the
# repository root goes on the path here, and again at each import (`_module`).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ------------------------------------------------------------------ helpers


def _module(name: str = ""):
    """The code's module `name` (dotted, under the package; "": the package itself)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(f"{CODE}.{name}" if name else CODE)


def _table(header: tuple[str, ...], rows: list[tuple]) -> str:
    """A Markdown table; every cell is rendered with str()."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _code(value) -> str:
    return f"`{value}`"


def _text(value) -> str:
    """Text from the code as a table cell: a bar would end the cell."""
    return str(value).replace("|", "\\|")


def _number(value) -> str:
    """Integers as they are; floats to six significant digits; tuples of them, joined."""
    if isinstance(value, tuple | list):
        return ", ".join(_number(item) for item in value)
    if isinstance(value, bool) or not isinstance(value, float):
        return str(value)
    return f"{value:.6g}"


def _comments(source_file: str) -> dict[int, str]:
    """Line number to the text of the comment on that line."""
    text = pathlib.Path(source_file).read_text()
    out = {}
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            out[token.start[0]] = token.string.lstrip("#").strip(" ,;")
    return out


def _link(page: str, target: str, text: str) -> str:
    """A Markdown link from `page` to `target`, both relative to docs/."""
    return f"[{text}]({posixpath.relpath(target, posixpath.dirname(page) or '.')})"


def _field_comments(cls: type) -> dict[str, str]:
    """A dataclass's field name to the comment on its line in the source."""
    source_file = inspect.getsourcefile(cls)
    comments = _comments(source_file)
    tree = ast.parse(pathlib.Path(source_file).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            return {
                statement.target.id: comments.get(statement.lineno, "")
                for statement in node.body
                if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
            }
    raise ValueError(f"no class {cls.__name__} in {source_file}")


def _element_comments(module, name: str) -> dict[str, str]:
    """For `name = ("a", "b", ...)` in a module: each string to the comment on its line."""
    source_file = inspect.getsourcefile(module)
    comments = _comments(source_file)
    for node in ast.parse(pathlib.Path(source_file).read_text()).body:
        targets = [target.id for target in getattr(node, "targets", ()) if hasattr(target, "id")]
        if isinstance(node, ast.Assign) and name in targets:
            return {
                element.value: comments.get(element.lineno, "")
                for element in node.value.elts
                if isinstance(element, ast.Constant)
            }
    raise ValueError(f"no assignment to {name} in {source_file}")


def _default(field: dataclasses.Field) -> str:
    """A dataclass field's default as a cell, or "required"."""
    if field.default is not dataclasses.MISSING:
        return _code(_number(field.default))
    if field.default_factory is not dataclasses.MISSING:
        return _code(_number(field.default_factory()))
    return "required"


def _dataclass_table(cls: type, skip: tuple[str, ...] = ()) -> str:
    """Every field of a dataclass: its default (or "required") and the comment on its line."""
    comments = _field_comments(cls)
    rows = [
        (_code(field.name), _default(field), _text(comments.get(field.name, "")))
        for field in dataclasses.fields(cls)
        if field.name not in skip
    ]
    if not any(row[2] for row in rows):
        return _table(("Field", "Default"), [row[:2] for row in rows])
    return _table(("Field", "Default", "Note in the source"), rows)


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


# ------------------------------------------------------------------ the game


def game_config() -> str:
    """The fields of the game's GameConfig and their defaults."""
    return _dataclass_table(_module("game.core").GameConfig)


def map_settings() -> str:
    """The game settings a map sets (the viewer's MAP_SETTINGS) and the game's own value of
    each (GameConfig's default)."""
    defaults = _module("game.core").GameConfig()
    rows = [
        (_code(name), _code(_number(getattr(defaults, name))))
        for name in _module("view.match").MAP_SETTINGS
    ]
    return _table(("Setting", "The game's own value"), rows)


def ship_card() -> str:
    """The ship card (card.CARD): every field's value for each ship type of the default
    lineup (GameConfig.lineup)."""
    card = _module("game.card")
    lineup = _module("game.core").GameConfig().lineup
    columns = [card.TYPE_NAMES.index(name) for name in lineup]
    rows = [
        (_code(field), *(_number(card.CARD[field][column]) for column in columns))
        for field in card.CARD_FIELDS
    ]
    return _table(("Field", *(_code(name) for name in lineup)), rows)


def design_inputs() -> str:
    """The ship's design inputs (tuning.DESIGN_INPUTS): the card field each sets, whether it
    is solved or closed, and its source."""
    rows = [
        (_code(spec.name), _text(spec.label), spec.group, _code(spec.sets), spec.method,
         _text(spec.source))
        for spec in _module("game.tuning").DESIGN_INPUTS
    ]  # fmt: skip
    return _table(("Input", "Label", "Group", "Sets the card field", "Method", "Source"), rows)


def state_columns() -> str:
    """The packed state's columns by block (contract.BLOCKS), with the comment on each
    column's line."""
    contract = _module("contract")
    names = {"ships": "SHIP_COLUMNS", "flags": "FLAG_COLUMNS", "bullets": "BULLET_COLUMNS"}
    rows = []
    for block, columns in contract.BLOCKS.items():
        comments = _element_comments(contract, names[block]) if block in names else {}
        rows += [(_code(block), _code(name), _text(comments.get(name, ""))) for name in columns]
    return _table(("Block", "Column", "Note in the source"), rows)


def global_columns() -> str:
    """The game token's observation columns (contract.GLOBAL_COLUMNS)."""
    names = _module("contract").GLOBAL_COLUMNS
    return _table(("Index", "Column"), [(index, _code(name)) for index, name in enumerate(names)])


# ------------------------------------------------------------------ actions and rewards


def action_layout() -> str:
    """The action's components and how many choices each has (contract)."""
    contract = _module("contract")
    rows = [
        ("stick", _code("STICKS"), contract.STICKS),
        ("power", _code("POWERS"), contract.POWERS),
        ("fire", _code("FIRES"), contract.FIRES),
        ("joint", _code("JOINT"), contract.JOINT),
    ]
    return _table(("Component", "Constant", "Choices"), rows)


def stick_levels() -> str:
    """The signed level of each stick index (card.STICK_LEVELS) and the level's name
    (card.LEVEL_NAMES)."""
    card = _module("game.card")
    rows = []
    for index, level in enumerate(card.STICK_LEVELS):
        size = abs(round(level))
        rows.append((index, _number(level), card.LEVEL_NAMES[size - 1] if size else "straight"))
    return _table(("Stick index", "Level", "Name"), rows)


def reward_levels() -> str:
    """The reward levels in order (contract.LEVEL_NAMES): whose each is, whether it trains
    by default and its default weight (LearnConfig)."""
    contract = _module("contract")
    config = _module("learn.config").LearnConfig()
    rows = [
        (
            index,
            _code(name),
            "each ship's own" if name in contract.OWN_LEVEL_NAMES else "the team's",
            "yes" if name in config.reward_level_names else "no",
            _number(weight),
        )
        for index, (name, weight) in enumerate(zip(contract.LEVEL_NAMES, config.reward_weights))
    ]
    return _table(("Index", "Level", "Whose", "Trains by default", "Default weight"), rows)


def value_levels() -> str:
    """The value head's levels in order, by default (ModelConfig.value_level_names)."""
    names = _module("model.policy").ModelConfig().value_level_names
    return _table(("Index", "Level"), [(index, _code(name)) for index, name in enumerate(names)])


# ------------------------------------------------------------------ training and agents


def learn_config() -> str:
    """The fields of the learner's LearnConfig and their defaults."""
    return _dataclass_table(_module("learn.config").LearnConfig)


def model_config() -> str:
    """The fields of the policy's ModelConfig and their defaults."""
    return _dataclass_table(_module("model.policy").ModelConfig)


def scripted_parameters() -> str:
    """The scripted agent's parameters (parameters.PARAMETERS): default, reference, the law
    its personas are drawn by, the law's width and the meaning."""
    rows = [
        (_code(name), _number(row.default), row.reference, row.law, _number(row.width),
         _text(row.meaning))
        for name, row in _module("scripted.parameters").PARAMETERS.items()
    ]  # fmt: skip
    return _table(("Parameter", "Default", "Reference", "Law", "Width", "Meaning"), rows)


# ------------------------------------------------------------------ the viewer


def live_options() -> str:
    """The flags of the live window's command (the fields of play.app.Options), with the
    comment on each field's line."""
    options = _module("view.play.app").Options
    comments = _field_comments(options)
    rows = [
        (_code(_flag(field.name)), _default(field), _text(comments.get(field.name, "")))
        for field in dataclasses.fields(options)
    ]
    return _table(("Flag", "Default", "Note in the source"), rows)


def play_keys() -> str:
    """The live window's keys (shortcuts.KEYS)."""
    keys = _module("view.play.interface.shortcuts").KEYS
    return _table(("Key", "Does"), [(_text(key), _text(meaning)) for key, meaning in keys])


def play_themes() -> str:
    """The shipped themes, and the values a theme holds (themes.Theme)."""
    themes = _module("view.play.themes")
    names = ", ".join(
        _code(name) + (" (the default)" if name == themes.DEFAULT else "")
        for name in themes.shipped_names()
    )
    labels = [
        (_code(field.name), _text(field.metadata["label"]))
        for field in dataclasses.fields(themes.Theme)
        if "label" in field.metadata
    ]
    return f"Themes: {names}.\n\n" + _table(("Value", "In the theme editor"), labels)


# ------------------------------------------------------------------ packages and versions


def code_modules() -> list[str]:
    """The code's packages and top-level modules, and the scripts' directory, as dotted
    names: what the reference has one page each for. Read from the tree; test code and
    private names are left out."""
    package = ROOT / CODE
    names = [
        f"{CODE}.{path.name}" for path in package.iterdir() if (path / "__init__.py").is_file()
    ]
    names += [
        f"{CODE}.{path.stem}"
        for path in package.glob("*.py")
        if not path.stem.startswith("_") and path.stem != "conftest"
    ]
    return sorted(names) + [SCRIPTS]


def reference_page(module: str) -> str:
    """The reference page of one of `code_modules()`, relative to docs/."""
    return f"{REFERENCE}/{module.removeprefix(CODE + '.')}.md"


def _summary(module: str) -> str:
    """The first paragraph of a module's docstring, read from the source ("" if none)."""
    path = ROOT.joinpath(*module.split("."))
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    if not source.is_file():  # a directory of scripts without a module of its own
        return ""
    docstring = ast.get_docstring(ast.parse(source.read_text())) or ""
    return " ".join(docstring.split("\n\n")[0].split())


def packages(page: str) -> str:
    """The code's packages and top-level modules: each one's reference page and the first
    paragraph of its docstring."""
    rows = [
        (_link(page, reference_page(module), _code(module)), _text(_summary(module)))
        for module in code_modules()
    ]
    return _table(("Module", "Its docstring's first paragraph"), rows)


def versions() -> str:
    """The Python and dependency requirements, from pyproject.toml."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    uv = project["tool"]["uv"]
    index = {entry["name"]: entry["url"] for entry in uv.get("index", [])}
    sources = uv.get("sources", {})
    pinned = (ROOT / ".python-version").read_text().strip()
    rows = [
        ("Python", _code(project["project"]["requires-python"]),
         f"uv; `.python-version` names {pinned}")
    ]  # fmt: skip
    for requirement in project["project"]["dependencies"]:
        name = re.split(r"[<>=!~ \[]", requirement, maxsplit=1)[0]
        source = sources.get(name, {}).get("index")
        where = f"the `{source}` index, {index[source]}" if source else "PyPI"
        rows.append((name, _code(requirement[len(name) :] or "any"), where))
    extras = ", ".join(_code(extra) for extra in project["project"]["optional-dependencies"])
    groups = ", ".join(_code(group) for group in uv.get("default-groups", ()))
    table = _table(("Requirement", "Version", "From"), rows)
    return f"{table}\n\nExtras: {extras}. Dependency groups installed by default: {groups}."


# Guides


class _Parsed(Exception):
    """Raised in place of a parse: carries the parser a command built."""


def _parser(module: str, function: str = "main") -> argparse.ArgumentParser:
    """The argparse parser the command `module.function` builds, taken at its `parse_args`
    call: the function runs with an empty command line up to the parse and no further."""

    def taken(self, *arguments, **keywords):
        raise _Parsed(self)

    originals = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args
    argv, sys.argv = sys.argv, [module]
    argparse.ArgumentParser.parse_args = argparse.ArgumentParser.parse_known_args = taken
    try:
        getattr(_module(module), function)()
    except _Parsed as parsed:
        return parsed.args[0]
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = originals
        sys.argv = argv
    raise ValueError(f"{module}.{function} parsed no command line")


def _conditional_defaults(module: str, function: str = "main") -> dict[str, str]:
    """Flag to the source of its `default=`, for the `add_argument` calls of a function whose
    default is chosen by a condition (the device: the build machine's is not the reader's)."""
    tree = ast.parse(inspect.getsource(_module(module))).body
    body = next(node for node in tree if getattr(node, "name", None) == function)
    out = {}
    for node in ast.walk(body):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
            flags = [a.value for a in node.args if isinstance(a, ast.Constant)]
            for keyword in node.keywords:
                conditional = any(isinstance(part, ast.IfExp) for part in ast.walk(keyword.value))
                if keyword.arg == "default" and flags and conditional:
                    out[flags[0]] = ast.unparse(keyword.value)
    return out


def _takes(action: argparse.Action) -> str:
    """What an argument takes: its choices, its metavar or its type's name; "" for a switch."""
    if action.nargs == 0:
        return ""
    if action.choices is not None:
        return ", ".join(_code(choice) for choice in action.choices)
    if isinstance(action.metavar, tuple):
        return _code(" ".join(action.metavar))
    name = action.metavar or getattr(action.type, "__name__", "str" if action.type is None else "")
    many = " ..." if action.nargs in ("+", "*") or isinstance(action.nargs, int) else ""
    return _code(f"{name}{many}")


def _parser_default(action: argparse.Action, conditional: dict[str, str]) -> str:
    """An argument's default as a cell: "required", blank for none, a conditional default's
    source, a path relative to the repository root."""
    name = (action.option_strings or [action.dest])[0]
    if action.required or (not action.option_strings and action.nargs is None):
        return "required"
    if name in conditional:
        return _code(conditional[name])
    default = action.default
    if default is None or default in ("", [], ()):
        return ""
    if isinstance(default, pathlib.Path) and default.is_absolute():
        default = posixpath.relpath(default.as_posix(), ROOT.as_posix())
    return _code(_number(default))


def _parser_table(parser: argparse.ArgumentParser, conditional: dict[str, str] | None = None):
    """A parser's arguments and flags: what each takes, its default and its help text."""
    rows = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction | argparse._SubParsersAction):
            continue
        names = ", ".join(_code(name) for name in action.option_strings) or _code(action.dest)
        text = (action.help or "") % {**vars(action), "prog": parser.prog}
        rows.append((
            names,
            _takes(action),
            _parser_default(action, conditional or {}),
            _text(" ".join(text.split())),
        ))  # fmt: skip
    return _table(("Argument or flag", "Takes", "Default", "Help in the source"), rows)


def _subcommand_tables(parser: argparse.ArgumentParser) -> str:
    """One table per subcommand of a parser that has arguments, under the subcommand's name;
    then the subcommands without arguments."""
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    helps = {choice.dest: choice.help for choice in commands._choices_actions}
    blocks, bare = [], []
    for name, sub in commands.choices.items():
        if len(sub._actions) == 1:  # the help flag alone
            bare.append(_code(name))
            continue
        title = f"**{_code(name)}**" + (f": {helps[name]}" if helps.get(name) else "")
        blocks.append(f"{title}\n\n{_parser_table(sub)}")
    if bare:
        blocks.append("Without arguments: " + ", ".join(bare) + ".")
    return "\n\n".join(blocks)


def train_flags() -> str:
    """The trainer's flags (the parser train.main builds): what each takes, its default and
    its help text."""
    return _parser_table(_parser("train"), _conditional_defaults("train"))


def smoke_settings() -> str:
    """The LearnConfig fields the trainer's smoke run changes (train.smoke_config), beside
    their defaults."""
    smoke = _module("train").smoke_config()
    default = _module("learn.config").LearnConfig()
    rows = [
        (
            _code(field.name),
            _code(_number(getattr(smoke, field.name))),
            _code(_number(getattr(default, field.name))),
        )
        for field in dataclasses.fields(smoke)
        if getattr(smoke, field.name) != getattr(default, field.name)
    ]
    return _table(("Field", "Smoke run", "Default"), rows)


def eval_flags() -> str:
    """The flags of the evaluation's store commands (the parser eval.__main__.main builds for
    play, report, elo, styles, crossover, ladder and ratio)."""
    return _parser_table(_parser("eval.__main__"), _conditional_defaults("eval.__main__"))


def rate_flags() -> str:
    """The flags of the evaluation's rate command (the parser eval.rate.main builds)."""
    return _parser_table(_parser("eval.rate"))


def leaderboard_flags() -> str:
    """The arguments of the evaluation's leaderboard and gap commands (the subparsers
    eval.leaderboard.main builds)."""
    return _subcommand_tables(_parser("eval.leaderboard"))


def experiment_flags() -> str:
    """The experiment runner's arguments and flags (the parser experiment.__main__.main
    builds)."""
    return _parser_table(_parser("experiment.__main__"))


def runcodes_flags() -> str:
    """The run-code commands and their arguments (the subparsers of
    runcodes.__main__.build_parser)."""
    return _subcommand_tables(_module("runcodes.__main__").build_parser())


def video_flags() -> str:
    """The flags of the video command (the parser view.video.main builds)."""
    return _parser_table(_parser("view.video"))


def overlay_names() -> str:
    """The live window's prediction overlays (play.overlays.OVERLAYS): name, label and what
    each draws."""
    rows = [
        (_code(name), _text(label), _text(text))
        for name, label, text in _module("view.play.overlays").OVERLAYS
    ]
    return _table(("Name", "Label", "Draws"), rows)


def backup_flags() -> str:
    """The flags of the backup command (the parser tool.hf_backup.main builds)."""
    return _parser_table(_parser("tool.hf_backup"))


def offload_flags() -> str:
    """The flags of the offload command (the parser tool.hf_offload.main builds)."""
    return _parser_table(_parser("tool.hf_offload"))


# ------------------------------------------------------------------ the hook

BLOCKS: dict[str, Callable[..., str]] = {
    "game-config": game_config,
    "map-settings": map_settings,
    "ship-card": ship_card,
    "design-inputs": design_inputs,
    "state-columns": state_columns,
    "global-columns": global_columns,
    "action-layout": action_layout,
    "stick-levels": stick_levels,
    "reward-levels": reward_levels,
    "value-levels": value_levels,
    "learn-config": learn_config,
    "model-config": model_config,
    "scripted-parameters": scripted_parameters,
    "live-options": live_options,
    "play-keys": play_keys,
    "play-themes": play_themes,
    "packages": packages,
    "versions": versions,
    # Guides
    "train-flags": train_flags,
    "smoke-settings": smoke_settings,
    "eval-flags": eval_flags,
    "rate-flags": rate_flags,
    "leaderboard-flags": leaderboard_flags,
    "experiment-flags": experiment_flags,
    "runcodes-flags": runcodes_flags,
    "video-flags": video_flags,
    "overlay-names": overlay_names,
    "backup-flags": backup_flags,
    "offload-flags": offload_flags,
    "block-names": lambda: block_names(),
}


def block_names() -> str:
    """Every block, with the first paragraph of its function's docstring where it has one."""
    lines = []
    for name, function in BLOCKS.items():
        if name == "block-names":
            continue
        summary = " ".join((inspect.getdoc(function) or "").split("\n\n")[0].split()).rstrip(".")
        lines.append(f"- `{name}`" + (f": {summary[0].lower()}{summary[1:]}." if summary else ""))
    return "\n".join(lines)


def render(name: str, page: str = "index.md") -> str:
    """The block `name` as it appears on `page` (relative to docs/; links depend on it)."""
    if name not in BLOCKS:
        raise ValueError(f"unknown generated block {name!r}; known: {sorted(BLOCKS)}")
    function = BLOCKS[name]
    if "page" in inspect.signature(function).parameters:
        return function(page)
    return function()


def expand(markdown: str, page: str = "index.md") -> str:
    """The page with every marker line outside fenced blocks replaced by its block, and every
    backticked dotted name outside fenced blocks linked to the reference."""
    out, fence = [], None
    for line in markdown.split("\n"):
        opening = FENCE.match(line)
        if fence is None and opening:
            fence = opening.group(1)
            out.append(line)
            continue
        if fence is not None:
            if line.strip().startswith(fence):
                fence = None
            out.append(line)
            continue
        marker = MARKER.match(line)
        if marker is None:
            out.append(CODE_NAME.sub(r"[`\1`][\1]", line))
            continue
        try:
            out.append(render(marker.group(1), page))
        except ValueError as error:
            raise ValueError(f"{page}: {error}") from error
    return "\n".join(out)


def on_page_markdown(markdown: str, page, config, files) -> str:
    return expand(markdown, page.file.src_path)
