"""The docstring report: public modules, classes, functions and methods of the code and the
scripts whose docstring is missing or one word.

    PYTHONPATH=src uv run --no-sync python -m toolbox.tests.docs.docstrings

Public means no leading underscore in the name or in any enclosing module or class. Methods
of public classes are listed; dunder methods and test code are not. The reference is
generated from these docstrings, so each entry here is a reference entry without a
description. `test_docstrings.py` holds the modules' count at zero.
"""

import ast
import collections

from . import names
from .pages import HOOK, PREFIXES

KINDS = ("module", "class", "function", "method")
FUNCTIONS = ast.FunctionDef | ast.AsyncFunctionDef


def _thin(node) -> bool:
    docstring = ast.get_docstring(node)
    return docstring is None or len(docstring.split()) <= 1


def _public(name: str) -> bool:
    return not name.startswith("_")


def _test_code(module: str) -> bool:
    return any(part in ("tests", "conftest") for part in module.split("."))


def survey() -> tuple[list[tuple[str, str]], dict[str, int]]:
    """((kind, dotted name) of every public object with a missing or one-word docstring,
    the number of public objects of each kind)."""
    missing, total = [], collections.Counter()

    def count(kind: str, name: str, node) -> None:
        total[kind] += 1
        if _thin(node):
            missing.append((kind, name))

    for prefix in PREFIXES:
        for path in sorted(HOOK.source_path(prefix).rglob("*.py")):
            module = names.module_name(path)
            if _test_code(module) or any(not _public(part) for part in module.split(".")):
                continue
            text = path.read_text()
            tree = ast.parse(text)
            if text.strip():  # an empty __init__.py has nothing to describe
                count("module", module, tree)
            for node in tree.body:
                if isinstance(node, FUNCTIONS) and _public(node.name):
                    count("function", f"{module}.{node.name}", node)
                elif isinstance(node, ast.ClassDef) and _public(node.name):
                    count("class", f"{module}.{node.name}", node)
                    for child in node.body:
                        if isinstance(child, FUNCTIONS) and _public(child.name):
                            count("method", f"{module}.{node.name}.{child.name}", child)
    return missing, dict(total)


def missing(kind: str | None = None) -> list[tuple[str, str]]:
    """The objects without a docstring, of one kind or of all."""
    return [entry for entry in survey()[0] if kind in (None, entry[0])]


def main() -> None:
    found, total = survey()
    print(f"docstrings: {len(found)} public object(s) with a missing or one-word docstring")
    for kind in KINDS:
        count = sum(1 for entry in found if entry[0] == kind)
        print(f"  {kind}: {count} of {total.get(kind, 0)}")
    for kind, name in found:
        print(f"  {kind:8} {name}")


if __name__ == "__main__":
    main()
