"""The envelope of a Zarr v3 extension point, and the names it accepts.

A declaration at an extension point is written as a name, or as an object with `name`,
`configuration` and `must_understand`. Every check of this envelope is the checker of a
public type. A name is checked against `ZarrV3ExtensionName`. An envelope is checked
against the JSON type of a declaration of its kind, which is `ZarrV3DeclarationJSON` or
`ZarrV3MandatoryDeclarationJSON`.
"""

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

from zarr_metadata._common import (
    JSONValue,
    ZarrV3DeclarationJSON,
    ZarrV3ExtensionName,
    ZarrV3MandatoryDeclarationJSON,
)
from zarr_metadata._json import (
    Problems,
    ValidationProblem,
    is_object,
    refine_json,
    shown,
    within,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import (
    Loc,
    Parsed,
    Parser,
    no_leaf,
    parser,
    problem,
)
from zarr_metadata.definition._envelope import Envelope, placed_in_document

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


@dataclass(frozen=True, slots=True, kw_only=True)
class ZarrV3Envelope(Envelope):
    """The envelope of a Zarr v3 extension point: a name, or a named configuration."""

    may_be_ignored: bool
    """Whether a declaration in this envelope may say `"must_understand": false`."""

    @property
    def declaration(self) -> object:
        """The JSON type of a declaration in this envelope."""
        return ZarrV3DeclarationJSON if self.may_be_ignored else ZarrV3MandatoryDeclarationJSON

    def name_problem(self, name: str, at: Loc) -> ValidationProblem | None:
        # The problem is the one the checker of `ZarrV3ExtensionName` reports.
        return None if well_named(name) else _NAME(name, at)[1][0]

    def named_configuration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        # The name is None when `value` is not a declaration at all. The configuration
        # is None when the bare name was written or `configuration` was left out. The
        # only problem reported is a configuration that is present but not an object.
        if isinstance(value, str):
            return value, None, ()
        if not is_object(value):
            return None, None, ()
        entry = value
        name = entry.get("name")
        if not isinstance(name, str):
            return None, None, ()
        if "configuration" not in entry:
            return name, None, ()
        configuration = entry["configuration"]
        if not isinstance(configuration, Mapping):
            return (
                name,
                None,
                problem(("configuration",), f"expected an object, got {shown(configuration)}"),
            )
        return name, cast("Mapping[str, object]", configuration), ()

    def problems(self, value: object, loc: Loc = ()) -> Problems:
        # The contents of the configuration are not checked. Nesting depth is counted
        # from the root, where `loc` places the declaration.
        return within(_checker(self.declaration)(value, loc)[1], loc)

    def must_understand(self, json: JSONValue | UNSET) -> bool:
        return not (
            self.may_be_ignored and is_object(json) and json.get("must_understand") is False
        )

    def waived(self, written: JSONValue) -> JSONValue:
        # Only a declaration whose `must_understand` is false is waived. Without the
        # member, a reader that does not understand the declaration has to refuse the
        # node, so every spelling keeps it.
        as_object: Mapping[str, JSONValue] = (
            written if isinstance(written, Mapping) else {"name": written}
        )
        return {**as_object, "must_understand": False}

    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        # An object, without `configuration` when the configuration is empty.
        if len(configuration) != 0:
            return {"name": name, "configuration": configuration}
        return {"name": name}

    def refined(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        # Nothing keeps a declaration from being read. What it may hold is decided by
        # the checks that read it: its envelope's check, then its definition's
        # configuration, or `unread` when nothing claims it. Each runs on the
        # declaration as written when it is not JSON, so every problem is reported.
        refined, found = refine_json(data, loc)
        return (UNSET if len(found) != 0 else refined), ()

    def unread(self, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        # The configuration must be JSON. A declaration is also unread when it has no
        # name a definition could claim. Its configuration is still checked.
        if json is not UNSET:
            # The whole declaration is JSON, so its configuration is.
            return ()
        name, given, _ = self.named_configuration(data)
        if name is None and is_object(data) and isinstance(data.get("configuration"), Mapping):
            # Without a name, the envelope is not split. Its configuration is still
            # where this envelope says a configuration is.
            given = cast("Mapping[str, object]", data["configuration"])
        if given is None:
            return ()
        not_json = refine_json(given, self.in_configuration(loc, ()))[1]
        return placed_in_document(self, loc, not_json, written=True)

    def in_configuration(self, loc: Loc, place: Loc) -> Loc:
        return (*loc, "configuration", *place)

    def name_loc(self, loc: Loc) -> Loc:
        return (*loc, "name")


__all__ = ["ZarrV3Envelope", "well_named"]
