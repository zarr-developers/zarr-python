"""Every public docstring is in numpydoc form, and the public text uses one vocabulary.

The docstrings are read as the reference pages read them, through griffe and its
numpydoc parser. Public means what `tests/test_api_docs.py` says it means.
"""

from __future__ import annotations

import re
from pathlib import Path

import griffe

from tests.test_api_docs import _public_objects

PACKAGE_ROOT = Path(__file__).parent.parent

PUBLIC_OBJECTS = _public_objects()

PROSE_PAGES = [
    PACKAGE_ROOT / "README.md",
    *sorted((PACKAGE_ROOT / "docs").glob("*.md")),
]

# The release notes are a record of past releases, which said "scope".
UNCHECKED_PAGES = {"release-notes.md"}


def _prose(text: str) -> str:
    """Return `text` without its fenced blocks and inline code, which hold identifiers."""
    without_fences = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", without_fences)


def _sections(obj: griffe.Object) -> dict[griffe.DocstringSectionKind, griffe.DocstringSection]:
    """Return the numpydoc sections of the docstring of `obj`, by kind."""
    assert obj.docstring is not None
    return {section.kind: section for section in obj.docstring.parse("numpy")}


def _documented_functions() -> dict[str, griffe.Function]:
    """Return each public function and method, by path.

    A property is not among them: griffe reads one as an attribute.
    """
    return {path: obj for path, obj in PUBLIC_OBJECTS.items() if isinstance(obj, griffe.Function)}


def test_public_docstrings_open_with_a_one_line_summary() -> None:
    """The first paragraph of every public docstring is one line that ends with a period."""
    malformed = []
    for path, obj in PUBLIC_OBJECTS.items():
        assert obj.docstring is not None
        summary = obj.docstring.value.split("\n\n", 1)[0].strip()
        if "\n" in summary or not summary.endswith("."):
            malformed.append(path)
    assert sorted(malformed) == []


def test_public_functions_document_every_parameter() -> None:
    """A public function's `Parameters` section names each of its parameters, in order."""
    wrong = []
    for path, function in _documented_functions().items():
        expected = [
            parameter.name.lstrip("*")
            for parameter in function.parameters
            if parameter.name not in ("self", "cls")
        ]
        section = _sections(function).get(griffe.DocstringSectionKind.parameters)
        documented = [] if section is None else [item.name.lstrip("*") for item in section.value]
        if documented != expected:
            wrong.append(f"{path}: documents {documented}, takes {expected}")
    assert sorted(wrong) == []


def test_public_functions_that_return_a_value_say_what_they_return() -> None:
    """A public function that does not return `None` has a `Returns` or `Yields` section."""
    silent = []
    for path, function in _documented_functions().items():
        if function.returns is None or str(function.returns) == "None":
            continue
        sections = _sections(function)
        if (
            griffe.DocstringSectionKind.returns not in sections
            and griffe.DocstringSectionKind.yields not in sections
        ):
            silent.append(path)
    assert sorted(silent) == []


def test_public_docstrings_use_markdown_code_spans() -> None:
    """No public docstring uses reStructuredText double backticks or roles."""
    marked_up = [
        path
        for path, obj in PUBLIC_OBJECTS.items()
        if obj.docstring is not None
        and re.search(
            r"``[^`]|:(?:class|func|meth|mod|attr|obj|data|exc):`",
            re.sub(r"```.*?```", "", obj.docstring.value, flags=re.DOTALL),
        )
    ]
    assert sorted(marked_up) == []


def test_public_docstrings_say_context_not_scope() -> None:
    """The prose of every public docstring calls a `Context` a context.

    An identifier that holds the old word, such as `ContextConflictError`, is
    written in backticks and is not prose.
    """
    offenders = [
        path
        for path, obj in PUBLIC_OBJECTS.items()
        if obj.docstring is not None
        and re.search(r"\bscop(?:e|es|ed)\b", _prose(obj.docstring.value), flags=re.IGNORECASE)
    ]
    assert sorted(offenders) == []


def test_guide_pages_say_context_not_scope() -> None:
    """The prose of the README and of each guide page calls a `Context` a context."""
    offenders = [
        str(page.relative_to(PACKAGE_ROOT))
        for page in PROSE_PAGES
        if page.name not in UNCHECKED_PAGES
        and re.search(r"\bscop(?:e|es|ed)\b", _prose(page.read_text()), flags=re.IGNORECASE)
    ]
    assert offenders == []
