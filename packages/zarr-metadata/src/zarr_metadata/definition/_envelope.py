"""The default declaration envelope.

The envelope is how a declaration is written: as a name, or as an object with
`name`, `configuration` and `must_understand`. This module also decides which names
are valid extension names.

Zarr v3 uses this envelope. `Definition` uses it by default. A kind of another
format, such as a v2 kind, overrides each method that uses it.
"""

import functools
import re
from collections.abc import Mapping
from typing import Final

from zarr_metadata._common import JSONValue, ZarrV3NamedConfigJSON
from zarr_metadata._json import ValidationProblem, is_object, shown, within
from zarr_metadata._typed_json import Loc, Parsed, Parser, parser, problem

ENVELOPE_KEYS: frozenset[str] = frozenset({"name", "configuration", "must_understand"})
"""The names of the members of a declaration's envelope.

A member with any other name is unknown.
"""


_EXTENSION_NAME: Final = re.compile(r"[a-z][a-z0-9_.-]+")
"""A registered extension name.

The pattern is the spec's `^[a-z][a-z0-9-_.]+$` with the hyphen moved last. No regex
engine then reads the hyphen as a range.
"""

_URI: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")
"""A URI, to the extent this module checks names.

The pattern matches an RFC 3986 scheme, a colon, and one or more characters from the
URI unreserved and reserved sets plus the `%` of percent-encoding
(https://www.rfc-editor.org/rfc/rfc3986#section-2). Earlier versions of the spec
required names of this form.

The characters are listed explicitly instead of written as `\\S`. Python's `re` and
ECMA-262 (the regex dialect of a JSON Schema `pattern`) disagree on what `\\S`
matches. `\\x1c`-`\\x1f` and `\\x85` are whitespace in one, and `\\ufeff` is
whitespace in the other. With `\\S`, a schema validator could accept a name that
this reader rejects, or the reverse.
"""

EXTENSION_NAME_SCHEMA_PATTERN: Final = rf"^({_EXTENSION_NAME.pattern}|{_URI.pattern})(?![\s\S])"
r"""The names `well_named` accepts, as a JSON Schema `pattern`.

The pattern matches a registered name or a URI against the whole string. It ends
with `(?![\s\S])` instead of `$`, because `$` also matches before a final newline.
"""


@functools.lru_cache(maxsize=4096)
def well_named(name: str) -> bool:
    """Return whether `name` is a valid extension name under the spec.

    A registered name "MUST start with one lower case letter a-z and then be followed
    by only lower case letters a-z, numerals 0-9, underscores, dots and dashes", regex
    `^[a-z][a-z0-9-_.]+$`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1603-L1606).
    A URI, which earlier versions of the spec required, is "still permitted"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1614-L1618).

    Results are cached per name.

    Parameters
    ----------
    name : str
        The name to check.

    Returns
    -------
    bool
        True when `name` is a registered name or a URI.
    """
    return _EXTENSION_NAME.fullmatch(name) is not None or _URI.fullmatch(name) is not None


def name_problem(name: str, at: tuple[str | int, ...]) -> ValidationProblem | None:
    """Return the problem to report when `name` is not a valid extension name.

    Parameters
    ----------
    name : str
        The name to check.
    at : tuple of str or int
        The location to report the problem at.

    Returns
    -------
    ValidationProblem or None
        An `invalid_value` problem at `at`, or None when `well_named` accepts `name`.
    """
    if well_named(name):
        return None
    message = (
        "expected an extension name -- lower-case letters, digits, '-', '_' and '.', "
        f"starting with a letter -- or a URI, got {shown(name)}"
    )
    return ValidationProblem(at, message, "invalid_value")


def _opaque(annotation: object) -> Parser | None:
    """Return the parser the envelope's checker uses for a configuration.

    The parser checks that the configuration is an object and passes it on unread.
    Whoever reads the configuration checks its members: its definition, or the kind's
    check of an unread one. The envelope check walks only the envelope and reports
    nothing twice.

    Parameters
    ----------
    annotation : object
        An annotation found in the envelope's shape.

    Returns
    -------
    Parser or None
        The object check when `annotation` is `Mapping[str, JSONValue]`, otherwise
        None.
    """
    if annotation == Mapping[str, JSONValue]:
        return _an_object
    return None


def _an_object(value: object, loc: Loc) -> Parsed:
    if is_object(value):
        return value, ()
    return value, problem(loc, f"expected an object, got {shown(value)}")


_ENVELOPE: Final[Parser] = parser(str | ZarrV3NamedConfigJSON, _opaque)
"""The checker of a v3 declaration's envelope, compiled from its annotation.

It accepts a name, or an object with `name`, `configuration` and `must_understand`
and no other member.
"""


def envelope_problems(
    value: object, loc: Loc = (), *, allow_must_understand_false: bool
) -> tuple[ValidationProblem, ...]:
    """Return every reason `value` is not a valid v3 declaration envelope.

    An envelope is a name, or an object of the shape `ZarrV3NamedConfigJSON` declares:
    a string `name`, an object `configuration`, a boolean `must_understand`, and no
    other member. Two rules are checked after the shape. The name must be a valid
    extension name under the spec. `must_understand` must not be `false` unless
    `allow_must_understand_false` is true. The contents of the configuration are not
    checked.

    Parameters
    ----------
    value : object
        The declaration as a document writes it.
    loc : tuple of str or int, optional
        Where the declaration is, from the root of the document. Nesting depth is
        counted from there. Defaults to the root.
    allow_must_understand_false : bool
        Whether `"must_understand": false` is allowed at this extension point.

    Returns
    -------
    tuple of ValidationProblem
        The problems, each located relative to the declaration. Empty when the
        envelope is valid.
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
