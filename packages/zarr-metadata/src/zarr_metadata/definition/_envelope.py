"""The default declaration envelope.

The envelope is how a declaration is written: as a name, or as an object with
`name`, `configuration` and `must_understand`. This module also decides which names
are valid extension names.

Zarr v3 uses this envelope. `Definition` uses it by default. A kind of another
format, such as a v2 kind, overrides each method that uses it.

Every check in this module is the checker of a public type. A name is checked against
`ZarrV3ExtensionName`. An envelope is checked against the JSON type of a declaration of
its kind, which is `ZarrV3DeclarationJSON` or `ZarrV3MandatoryDeclarationJSON`.
"""

import functools
from collections.abc import Mapping
from typing import Final

from zarr_metadata._common import JSONValue, ZarrV3ExtensionName
from zarr_metadata._json import ValidationProblem, is_object, shown, within
from zarr_metadata._typed_json import (
    Loc,
    Parsed,
    Parser,
    no_leaf,
    parser,
    problem,
)

_NAME: Final[Parser] = parser(ZarrV3ExtensionName, no_leaf)
"""The checker of an extension name, compiled from `ZarrV3ExtensionName`."""


def well_named(name: str) -> bool:
    """Return whether `name` is a valid extension name under the spec.

    `ZarrV3ExtensionName` defines a valid name: a registered name or a URI.

    The result for a plain `str` is cached. A string of a subclass is checked each time.
    A cached result is found by equality, and a subclass may equal a string that has
    different characters.

    Parameters
    ----------
    name : str
        The name to check.

    Returns
    -------
    bool
        True when `name` is a registered name or a URI.
    """
    return _well_named(name) if type(name) is str else len(_NAME(name, ())[1]) == 0


@functools.lru_cache(maxsize=4096)
def _well_named(name: str) -> bool:
    return len(_NAME(name, ())[1]) == 0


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
        The `ctx` of the problem holds the pattern of `ZarrV3ExtensionName`.
    """
    if well_named(name):
        return None
    return _NAME(name, at)[1][0]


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


@functools.cache
def _checker(declaration: object) -> Parser:
    return parser(declaration, _opaque)


def envelope_problems(
    value: object, loc: Loc = (), *, declaration: object
) -> tuple[ValidationProblem, ...]:
    """Return every reason `value` is not a valid v3 declaration envelope.

    `declaration` says what a valid envelope is. `ZarrV3DeclarationJSON` is an extension
    name, or an object with a `name` that is an extension name, an object
    `configuration`, a boolean `must_understand`, and no other member.
    `ZarrV3MandatoryDeclarationJSON` is the same with a `must_understand` that is only
    `true`. The contents of the configuration are not checked.

    Parameters
    ----------
    value : object
        The declaration as a document writes it.
    loc : tuple of str or int, optional
        Where the declaration is, from the root of the document. Nesting depth is
        counted from there. Defaults to the root.
    declaration : object
        The JSON type of a declaration at this extension point.

    Returns
    -------
    tuple of ValidationProblem
        The problems, each located relative to the declaration. Empty when the
        envelope is valid.
    """
    return within(_checker(declaration)(value, loc)[1], loc)


__all__ = [
    "envelope_problems",
    "name_problem",
    "well_named",
]
