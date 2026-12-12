"""The default declaration envelope: how a declaration is written as a name or as an object with `name`, `configuration` and `must_understand`, and which names are valid extension names.

This is the envelope Zarr v3 uses. `Definition` uses it by default, and a
kind of another format (the v2 kinds) overrides each method that uses it.
"""

import functools
import re
from collections.abc import Mapping
from typing import Final

from zarr_metadata._common import JSONValue, ZarrV3NamedConfigJSON
from zarr_metadata._json import ValidationProblem, is_object, shown, within
from zarr_metadata._typed_json import Loc, Parsed, Parser, parser, problem

ENVELOPE_KEYS: frozenset[str] = frozenset({"name", "configuration", "must_understand"})
"""The keys a declaration's envelope declares. Any other key is an unknown key."""


_EXTENSION_NAME: Final = re.compile(r"[a-z][a-z0-9_.-]+")
"""A registered extension name: the spec's `^[a-z][a-z0-9-_.]+$`, with the hyphen moved last so no regex engine reads it as a range."""

_URI: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")
"""A URI, to the extent this module checks names. It matches an RFC 3986 scheme, a colon, and one or more characters from the URI unreserved and reserved sets plus the `%` of percent-encoding (https://www.rfc-editor.org/rfc/rfc3986#section-2). Earlier versions of the spec required names of this form.

The characters are listed explicitly instead of written as `\\S`.
Python's `re` and ECMA-262 (the regex dialect of a JSON Schema
`pattern`) disagree on what `\\S` matches: `\\x1c`-`\\x1f` and `\\x85` are
whitespace in one, and `\\ufeff` is whitespace in the other. With `\\S`, a
schema validator could accept a name that this reader rejects, or the
reverse.
"""

EXTENSION_NAME_SCHEMA_PATTERN: Final = rf"^({_EXTENSION_NAME.pattern}|{_URI.pattern})(?![\s\S])"
r"""The names `well_named` accepts, as a JSON Schema `pattern`. It matches either pattern against the whole string. It uses `(?![\s\S])` instead of `$`, because `$` also matches before a final newline. `_RAW_BYTES_SCHEMA_PATTERN` does the same."""


@functools.lru_cache(maxsize=4096)
def well_named(name: str) -> bool:
    """Whether `name` is a valid extension name under the spec. Results are cached per name, because a document uses few names and a reader checks each one many times.

    A registered name "MUST start with one lower case letter a-z and then
    be followed by only lower case letters a-z, numerals 0-9, underscores,
    dots and dashes", regex `^[a-z][a-z0-9-_.]+$`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1603-L1606);
    a URI, which earlier versions of the spec required, is "still
    permitted"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1614-L1618).
    """
    return _EXTENSION_NAME.fullmatch(name) is not None or _URI.fullmatch(name) is not None


def name_problem(name: str, at: tuple[str | int, ...]) -> ValidationProblem | None:
    """The problem to report at `at` when `name` is not a valid extension name under the spec; None when it is valid, as decided by `well_named`."""
    if well_named(name):
        return None
    message = (
        "expected an extension name -- lower-case letters, digits, '-', '_' and '.', "
        f"starting with a letter -- or a URI, got {shown(name)}"
    )
    return ValidationProblem(at, message, "invalid_value")


def _opaque(annotation: object) -> Parser | None:
    """The leaf the envelope's checker uses: the configuration, once found to be an object, is passed on unread. Whoever reads the configuration checks its keys and values (its definition, or the kind's check of an unread one), so the envelope check walks only the envelope and reports nothing twice."""
    if annotation == Mapping[str, JSONValue]:
        return _an_object
    return None


def _an_object(value: object, loc: Loc) -> Parsed:
    if is_object(value):
        return value, ()
    return value, problem(loc, f"expected an object, got {shown(value)}")


_ENVELOPE: Final[Parser] = parser(str | ZarrV3NamedConfigJSON, _opaque)
"""The checker of a v3 declaration's envelope, compiled from its annotation: a name, or an object with `name`, `configuration` and `must_understand`, and nothing else."""


def envelope_problems(
    value: object, loc: Loc = (), *, allow_must_understand_false: bool
) -> tuple[ValidationProblem, ...]:
    """Every reason `value` is not a valid v3 declaration envelope. The contents of the configuration are not checked.

    The envelope's TypedDict, `ZarrV3NamedConfigJSON`, says what it holds:
    a string `name`, an object `configuration`, a boolean
    `must_understand`, and no other keys. What its annotation cannot say
    is checked after it: the name must be a valid extension name under the
    spec, and `must_understand` must not be `false` where a reader must
    understand the declaration. `loc` is where the declaration is, from the
    root, so depth is counted from there; each problem is located in the
    declaration.
    """
    _, found = _ENVELOPE(value, loc)
    problems = list(within(found, loc))
    name, at = (value, ()) if isinstance(value, str) else (None, ("name",))
    if is_object(value):
        name = value.get("name")
    if isinstance(name, str) and (bad := name_problem(name, at)) is not None:
        problems.append(bad)
    if (
        is_object(value)
        and not allow_must_understand_false
        and value.get("must_understand") is False
    ):
        problems.append(
            ValidationProblem(
                ("must_understand",),
                "false is not supported at this extension point",
                "invalid_value",
            )
        )
    return tuple(problems)


__all__ = [
    "ENVELOPE_KEYS",
    "EXTENSION_NAME_SCHEMA_PATTERN",
    "envelope_problems",
    "name_problem",
    "well_named",
]
