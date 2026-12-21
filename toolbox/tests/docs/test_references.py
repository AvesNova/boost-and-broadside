"""Every code reference in the docs resolves, every page says what it covers, and every
fence says what it is and whether it runs. A failure names the page and the line.

The pages are the site's; README.md (which GitHub renders without the hook) is checked for
its names, paths, commands and links.
"""

import datetime
import importlib.util
import re

import pytest

from . import names, pages, resolve

pytest.importorskip("mkdocs", reason="the docs checks need the docs dependency group: uv sync")

HOOK = pages.HOOK
SITE = pages.site_pages()
PAGES = pages.pages()
REVIEWED = ("%Y-%m-%d", "%Y-%m-%d %H:%M")  # the forms of `reviewed:`: a day, or a day and time


def _ids(page) -> str:
    return page.name


@pytest.mark.parametrize("page", PAGES, ids=_ids)
def test_every_full_name_and_path_resolves(page):
    broken = [
        f"{page.name}:{line}: `{text}`: {why}"
        for line, text in page.code_references()
        if (why := resolve.reference(text)) is not None
    ]
    assert not broken, "\n".join(broken)


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_short_name_names_one_thing_in_the_code(page):
    broken = [
        f"{page.name}:{line}: {why}"
        for line, span in page.code_spans()
        if (why := resolve.short_name(span)) is not None
    ]
    assert not broken, "\n".join(broken)


@pytest.mark.parametrize("page", PAGES, ids=_ids)
def test_every_module_command_exists_and_uses_flags_its_source_defines(page):
    broken = [
        f"{page.name}:{line}: python -m {module}{arguments}: {why}"
        for line, module, arguments in page.commands()
        if (why := resolve.command(module, arguments)) is not None
    ]
    assert not broken, "\n".join(broken)


def test_a_short_name_must_name_exactly_one_definition():
    """On names the index holds: one defined once, and one defined in two modules."""
    definitions = names.index()[0]
    last_parts = [name.rsplit(".", 1)[-1] for name in definitions if "." in name]
    capitals = [part for part in last_parts if part[0].isupper()]
    once = next(part for part in capitals if len(names.matches(part)) == 1)
    twice = next(part for part in capitals if len(names.matches(part)) == 2)
    assert resolve.short_name(once) is None
    assert "ambiguous" in resolve.short_name(twice)
    # Joined here: a whole name written in this file would be a string the index holds.
    absent = "_".join(["no", "such", "word", "anywhere"])
    assert "names nothing" in resolve.short_name(absent.title().replace("_", ""))
    assert "not a name in the code" in resolve.short_name(absent)


def test_the_command_check_refuses_a_flag_the_source_does_not_define():
    """On the live window's command, whose flags are the fields of its options."""
    module = f"{HOOK.CODE}.view.live"
    pytest.importorskip("moderngl")  # the options' module imports the renderer
    options = importlib.import_module(f"{HOOK.CODE}.view.play.app").Options
    real = HOOK._flag(next(iter(options.__dataclass_fields__)))
    assert resolve.command(module, f" {real} VALUE positional") is None
    assert "has no flag --no-such-flag" in resolve.command(module, f" {real} 1 --no-such-flag")
    assert "no command" in resolve.command(f"{HOOK.CODE}.no_such_module", "")


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_python_block_parses_and_its_imports_resolve(page):
    broken = []
    for fence in page.fences():
        if fence.language != "python":
            continue
        try:
            imports = resolve.python_imports(fence.code)
        except SyntaxError as error:
            broken.append(f"{fence.location}: does not parse: {error}")
            continue
        broken.extend(
            f"{page.name}:{fence.line + line}: import {name}: {why}"
            for line, name in imports
            if (why := resolve.dotted_name(name)) is not None
        )
    assert not broken, "\n".join(broken)


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_fence_names_its_language(page):
    unnamed = [
        f"{fence.location}: a fence needs a language (bash, python, markdown, text, ...)"
        for fence in page.fences()
        if not fence.language
    ]
    assert not unnamed, "\n".join(unnamed)


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_command_and_python_block_says_whether_it_runs(page):
    unmarked = [
        f"{fence.location}: a {fence.language or 'plain'} block needs `<!-- runnable -->` or "
        "`<!-- not-runnable: reason -->` on the line before it"
        for fence in page.fences()
        if fence.needs_marker and not fence.marked
    ]
    assert not unmarked, "\n".join(unmarked)


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_page_declares_what_it_covers_and_the_paths_exist(page):
    front = page.front_matter()
    assert "covers" in front, f"{page.name}:1: front matter needs `covers: [...]`"
    missing = [
        f"{page.name}:1: covers {path}, which does not exist"
        for path in front["covers"]
        if not (pages.ROOT / path).exists()
    ]
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize("page", SITE, ids=_ids)
def test_every_page_that_covers_code_says_when_it_was_reviewed(page):
    front = page.front_matter()
    if not front.get("covers"):
        return
    assert len(front.get("reviewed", ())) == 1, (
        f"{page.name}:1: a page that covers code needs `reviewed: YYYY-MM-DD` "
        "(or `YYYY-MM-DD HH:MM`)"
    )

    def reads(form: str) -> bool:
        try:
            datetime.datetime.strptime(front["reviewed"][0], form)
        except ValueError:
            return False
        return True

    assert any(reads(form) for form in REVIEWED), (
        f"{page.name}:1: reviewed: {front['reviewed'][0]!r} is not a date ({' or '.join(REVIEWED)})"
    )


@pytest.mark.parametrize("page", PAGES, ids=_ids)
def test_every_generated_block_is_known_and_only_on_the_site(page):
    text = page.path.read_text()
    bad = []
    for match in HOOK.MARKER.finditer(text):
        line = text[: match.start()].count("\n") + 1
        if not page.on_site:
            bad.append(f"{page.name}:{line}: generated blocks render only on the site")
        elif match.group(1) not in HOOK.BLOCKS:
            bad.append(f"{page.name}:{line}: unknown generated block {match.group(1)!r}")
    assert not bad, "\n".join(bad)


def test_every_marker_like_comment_is_a_valid_marker():
    """A misspelt marker would silently render nothing."""
    bad = []
    for page in SITE:
        for number, line in enumerate(page.lines, 1):
            stripped = line.strip()
            if not stripped.startswith("<!--"):
                continue
            if not (
                HOOK.MARKER.match(stripped)
                or pages.RUNNABLE.match(stripped)
                or pages.NOT_RUNNABLE.match(stripped)
            ):
                bad.append(f"{page.name}:{number}: {stripped}")
    assert not bad, "\n".join(bad)


def test_every_readme_link_resolves():
    """The site's links are checked by the strict build; README.md's here."""
    readme = pages.Page(pages.README)
    broken = [
        f"README.md:{line}: {target}"
        for line, target in readme.links()
        if not (pages.ROOT / target.partition("#")[0]).exists()
    ]
    assert not broken, "\n".join(broken)


# ------------------------------------------------------------------ the hook


@pytest.mark.parametrize("name", sorted(HOOK.BLOCKS))
def test_every_generated_block_renders(name):
    if name in ("live-options", "play-keys", "play-themes"):
        pytest.importorskip("moderngl")  # the live window's modules import the renderer
        pytest.importorskip("imgui_bundle")
    assert HOOK.render(name, f"{HOOK.REFERENCE}/index.md").strip()


def test_an_unknown_generated_block_fails_the_build():
    with pytest.raises(ValueError, match="unknown generated block 'no-such-block'"):
        HOOK.expand("<!-- generated: no-such-block -->", "index.md")


def test_a_marker_inside_a_fence_is_left_as_written():
    block = next(name for name in HOOK.BLOCKS if name != "block-names")
    page = f"```markdown\n<!-- generated: {block} -->\n```"
    assert HOOK.expand(page) == page


def test_a_backticked_name_of_the_code_becomes_a_link_to_the_reference():
    name = f"{HOOK.CODE}.contract.JOINT"
    assert HOOK.expand(f"see `{name}` here") == f"see [`{name}`][{name}] here"


def test_a_name_marked_plain_or_nolink_or_already_linked_is_left_as_written():
    name = f"{HOOK.CODE}.contract.JOINT"
    for written in (f"`{name}`{{.plain}}", f"`{name}`{{.nolink}}", f"[`{name}`][{name}]"):
        assert HOOK.expand(written) == written


def test_every_package_of_the_code_has_a_reference_page_and_no_page_is_left_over():
    """One page per package or top-level module (the hook's `code_modules`), each holding
    that module's `:::` directive; the index is the only other page."""
    reference = pages.DOCS / HOOK.REFERENCE
    expected = {HOOK.reference_page(module): module for module in HOOK.code_modules()}
    found = {path.relative_to(pages.DOCS).as_posix() for path in reference.glob("*.md")} - {
        f"{HOOK.REFERENCE}/index.md"
    }
    assert found == set(expected)
    for page, module in expected.items():
        directives = re.findall(r"^::: (\S+)$", (pages.DOCS / page).read_text(), re.MULTILINE)
        assert directives == [module], f"docs/{page}: its one directive is `::: {module}`"


# ------------------------------------------------------------------ the docstring extension


def _literal_brackets():
    pytest.importorskip("griffe", reason="the docs dependency group: uv sync")
    path = pages.DOCS / "hooks" / "literal_brackets.py"
    spec = importlib.util.spec_from_file_location("docs_literal_brackets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_bracket_pair_in_docstring_prose_is_escaped_and_code_is_left_alone():
    literal = _literal_brackets().literal
    assert literal("a spec net:FILE[:ema][:nearest=A]") == r"a spec net:FILE[:ema]\[:nearest=A]"
    assert literal('the `plan["a"]["b"]` entry') == 'the `plan["a"]["b"]` entry'
    assert literal("text\n\n    code[0][1]\n") == "text\n\n    code[0][1]\n"
    assert literal("`code` then x[0][1]") == r"`code` then x[0]\[1]"
