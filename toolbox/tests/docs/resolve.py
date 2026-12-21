"""Whether a code reference in the docs names something that exists."""

import ast
import builtins
import dataclasses
import functools
import importlib
import importlib.util
import pathlib
import re
import shlex
import sys

from . import names
from .pages import PREFIXES, ROOT

if str(ROOT) not in sys.path:  # the scripts are a top-level directory, not installed
    sys.path.insert(0, str(ROOT))


def _attribute(owner, name: str):
    """owner.name, also for dataclass fields and annotated attributes without a default."""
    if hasattr(owner, name):
        return getattr(owner, name)
    if dataclasses.is_dataclass(owner) and name in {f.name for f in dataclasses.fields(owner)}:
        return None
    if name in getattr(owner, "__annotations__", {}):
        return None
    raise AttributeError(name)


def dotted_name(name: str) -> str | None:
    """None if `name` (a.b.c) imports, else why not: the longest importable module prefix,
    then attributes."""
    parts = name.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for index, attribute in enumerate(parts[split:], split):
            try:
                obj = _attribute(obj, attribute)
            except AttributeError:
                return f"{'.'.join(parts[:index])} has no attribute {attribute!r}"
            if obj is None and index + 1 < len(parts):
                return f"cannot look inside {'.'.join(parts[: index + 1])}"
        return None
    return f"no module {parts[0]!r}"


def repository_path(reference: str) -> str | None:
    """None if the path exists (and, for `path::name`, the file defines `name`)."""
    path, _, test = reference.partition("::")
    target = ROOT / path
    if not target.exists():
        return f"{path} does not exist"
    if test and target.suffix != ".py":
        return f"{path} is not a Python file: it defines no {test!r}"
    if test:
        defined = {
            node.name
            for node in ast.walk(ast.parse(target.read_text()))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        }
        if test not in defined:
            return f"{path} defines no {test!r}"
    return None


def reference(text: str) -> str | None:
    if "/" in text:
        return repository_path(text)
    return dotted_name(text)


def python_imports(code: str) -> list[tuple[int, str]]:
    """(line in the block, dotted name) of every import of the code or the scripts in a
    Python block."""
    out = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] in PREFIXES:
                out.extend((node.lineno, f"{node.module}.{alias.name}") for alias in node.names)
        elif isinstance(node, ast.Import):
            out.extend(
                (node.lineno, alias.name)
                for alias in node.names
                if alias.name.split(".")[0] in PREFIXES
            )
    return out


SHORT = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
FILE_NAME = re.compile(r"^[\w.-]+\.(?:md|toml|yml|yaml|lock|py|json|jsonl|txt|sh|glsl|html)$")


def file_name(span: str) -> str | None:
    """None if a bare file name in backticks exists somewhere in the repository."""
    if (ROOT / span).exists() or any(True for _ in ROOT.glob(f"[!.]*/**/{span}")):
        return None
    return f"no file named `{span}` in the repository; add {{.plain}} if it is generic"


@functools.cache
def _defined_parts() -> frozenset[str]:
    """Names the code defines, which win over a library of the same name."""
    return frozenset(part for name in names.index()[0] for part in name.split("."))


def short_name(span: str) -> str | None:
    """None if a backticked name that is not a full dotted name of the code is fine: a
    lowercase word the code uses, a class, function or constant that names exactly one
    definition (`GameConfig`, `GameConfig.lineup`), a dotted name in an importable library
    (`torch.compile`), or with no definition of that name a builtin or a string the code
    holds. Spans that are not identifier-shaped (shapes, expressions, commands, paths) are
    not checked."""
    parts = span.split(".")
    if FILE_NAME.match(span):
        return file_name(span)
    if not SHORT.match(span) or parts[0] in PREFIXES:
        return None
    if len(parts) == 1 and (span[0].islower() or span[0] == "_" or len(span) == 1):
        if names.is_word(span):
            return None
        return (
            f"`{span}` is not a name in the code; "
            "write it without backticks, or add {.plain} if it is code but not Python"
        )
    if (
        len(parts) > 1
        and parts[0] not in _defined_parts()
        and importlib.util.find_spec(parts[0]) is not None
    ):
        return dotted_name(span)
    found = names.matches(span)
    if len(found) == 1:
        return None
    if found:
        return f"`{span}` is ambiguous; write it in full: {', '.join(found)}"
    # No definition: a builtin (`ValueError`), or a string the code holds, such as an
    # environment variable's name.
    if len(parts) == 1 and (span in dir(builtins) or names.is_string(span)):
        return None
    return f"`{span}` names nothing in {', '.join(PREFIXES)}"


# ------------------------------------------------------------------ command lines


def _sources(module: str) -> list[pathlib.Path] | None:
    """The files that can define the flags of `python -m module`: the module's file, or for
    a package (run through its `__main__`) every module of the package, where its
    subcommands' parsers live. None if there is no such command."""
    path = ROOT.joinpath(*module.split("."))
    if path.with_suffix(".py").is_file():
        return [path.with_suffix(".py")]
    if (path / "__main__.py").is_file():
        return sorted(path.glob("*.py"))
    return None


def _dataclass_flags(cls) -> set[str]:
    """The flags tyro gives a dataclass: `--field-name`, and `--no-field-name` for a bool."""
    flags = set()
    for field in dataclasses.fields(cls):
        flag = field.name.replace("_", "-")
        flags.add(f"--{flag}")
        if field.type in (bool, "bool"):
            flags.add(f"--no-{flag}")
    return flags


@functools.cache
def flags(module: str) -> frozenset[str] | None:
    """The flags `python -m module` can take, read from the source without running it: the
    first string of every `add_argument(...)` call (and its `--no-` form under
    `BooleanOptionalAction`), and the fields of a dataclass passed to `tyro.cli`. None if
    there is no such command."""
    sources = _sources(module)
    if sources is None:
        return None
    found = {"--help", "-h"}
    for source in sources:
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = node.func.attr if isinstance(node.func, ast.Attribute) else None
            if called == "add_argument":
                given = [
                    argument.value
                    for argument in node.args
                    if isinstance(argument, ast.Constant) and str(argument.value).startswith("-")
                ]
                found.update(given)
                if any("BooleanOptionalAction" in ast.unparse(key.value) for key in node.keywords):
                    found.update("--no-" + flag[2:] for flag in given if flag.startswith("--"))
            elif called == "cli" and node.args and isinstance(node.args[0], ast.Name):
                owner = importlib.import_module(names.module_name(source))
                found |= _dataclass_flags(getattr(owner, node.args[0].id))
    return frozenset(found)


def command(module: str, arguments: str) -> str | None:
    """None if `python -m module arguments` names a command that exists and uses only flags
    its source defines (`flags`). Values and positional arguments are not checked."""
    known = flags(module)
    if known is None:
        return f"no command python -m {module}: no such module, or a package without __main__"
    for token in shlex.split(arguments):
        flag = token.partition("=")[0]
        if flag.startswith("-") and not re.match(r"^-\d", flag) and flag not in known:
            return f"python -m {module} has no flag {flag}; its flags are {sorted(known)}"
    return None
