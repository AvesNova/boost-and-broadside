"""Griffe extension: square brackets in docstrings stay text.

The docstrings are plain prose. Some write two bracket pairs in a row, such as
`net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]` or `plan["settings"]["learn"]`.
Outside a code span Markdown reads `[a][b]` as a link to the reference entry `b`, finds
none, and the strict build fails. This extension escapes the second pair's opening bracket
in every docstring before mkdocstrings renders it, so the text shows as written and nothing
in the code changes.

Code is left alone, where Markdown reads no links and would show the backslash: code spans
(between backticks) and indented blocks (lines that start with four spaces or more).

mkdocs.yml loads it (the python handler's `extensions`). The docstrings therefore cannot
hold cross-reference links of their own; the pages link names (the hook, `generated.py`).
"""

import re

import griffe

CODE_SPAN = re.compile(r"(`+)(?:.|\n)+?\1")
BRACKET_PAIRS = re.compile(r"\]\[")
CODE_BLOCK_INDENT = 4


def _prose(text: str) -> str:
    """A stretch between code spans, escaped on every line that is not an indented block's."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        # The first line continues the line a code span ended on: never a block's line.
        indented = index > 0 and len(line) - len(line.lstrip(" ")) >= CODE_BLOCK_INDENT
        if not indented:
            lines[index] = BRACKET_PAIRS.sub(r"]\\[", line)
    return "\n".join(lines)


def literal(text: str) -> str:
    """`text` with `][` written `]\\[` outside code: no bracket pair is a reference link."""
    out, end = [], 0
    for span in CODE_SPAN.finditer(text):
        out += [_prose(text[end : span.start()]), span.group(0)]
        end = span.end()
    out.append(_prose(text[end:]))
    return "".join(out)


class LiteralBrackets(griffe.Extension):
    """Escapes `][` in the docstring of every object griffe loads."""

    def on_instance(self, *, obj: griffe.Object, **kwargs) -> None:
        if obj.docstring is not None:
            obj.docstring.value = literal(obj.docstring.value)
