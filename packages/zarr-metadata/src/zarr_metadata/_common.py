"""
JSON types that the shared reading code needs.

`JSONValue` is the type of any JSON value. `ZarrV3NamedConfigJSON` is the
`{name, configuration, must_understand}` envelope of a v3 declaration. It is v3's,
but it lives here because the shared declaration reader in
`zarr_metadata.definition` uses the envelope as its default.
`EmptyConfiguration` is the configuration of an extension of either
format that has nothing to configure, so the types of both formats'
extensions import it. Public homes: `zarr_metadata.typed_json` for
`JSONValue`, `zarr_metadata.v3` for the envelope, and
`zarr_metadata.definition` for `EmptyConfiguration`.
"""

from collections.abc import Mapping
from typing import NotRequired

from typing_extensions import ReadOnly, TypeAliasType, TypedDict

JSONValue = TypeAliasType(
    "JSONValue",
    int
    | float
    | bool
    | str
    | list["JSONValue"]
    | tuple["JSONValue", ...]
    | Mapping[str, "JSONValue"]
    | None,
)
"""A recursive type alias for JSON-encodable values.

Defined via `TypeAliasType` (rather than a plain `TypeAlias`) so the
self-reference is a named recursion point that pydantic can resolve when
building a `TypeAdapter`; a bare recursive `TypeAlias` raises
`PydanticUserError`/`RecursionError` at validation time.

A `float` here may be NaN or an infinity, though JSON has no such
number: RFC 8259 does not permit them, and Python's `json` module reads
and writes them as the bare tokens `NaN`, `Infinity` and `-Infinity`
unless told not to. The package does not check that a number is finite.
To refuse such a float, do it where the text is parsed, or where it is
written, with the `allow_nan` setting of a `JSONWriter`.
"""


class ZarrV3NamedConfigJSON(TypedDict, closed=True):
    """
    Externally-tagged union member for a declaration.

    The optional `configuration` mapping holds arbitrary JSON-encodable
    values. `must_understand` is implicitly true when absent.

    `name` and `configuration` are `ReadOnly` (PEP 705) so that concrete
    entity types — `BloscCodecObject`, `RegularChunkGridObject`, and the
    rest — are assignable to this type, and therefore to
    `ZarrV3DeclarationJSON`. Without `ReadOnly` both items are invariant,
    so a concrete `name: Literal["blosc"]` does not satisfy `name: str`, and
    a required `configuration` does not satisfy a `NotRequired` one. That
    made the package's own codec types unusable in the very fields they
    describe (`codecs`, `data_type`, `chunk_grid`, ...), and made
    `TypeIs`-based codec classification impossible to declare, since `TypeIs`
    requires the narrowed type to be assignable to the input type.

    `must_understand` stays writable: nothing needs to narrow it, and
    keeping it mutable lets writers set it on an already-constructed declaration.

    The type is `closed` (PEP 728): the spec's named-configuration envelope
    has exactly these three members, and closing it is also what makes this
    type — and every concrete entity type embedding it, e.g. the
    `sharding_indexed` configuration's inner `codecs` list — assignable to
    `Mapping[str, JSONValue]` (i.e. usable as a `JSONValue`).
    """

    name: ReadOnly[str]
    """The extension's name."""
    configuration: NotRequired[ReadOnly[Mapping[str, JSONValue]]]
    """The extension's parameters. May be absent."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this extension must refuse the document.

    Absent means `true`. The spec does not permit `false` for a data type, chunk
    grid or chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    """


class EmptyConfiguration(TypedDict, closed=True):
    """The configuration of a definition with nothing to configure. Its declaration is written with its name only."""
