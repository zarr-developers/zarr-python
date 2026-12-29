"""JSON types that the shared reading code needs.

- `JSONValue` is the type of any JSON value. Its public home is
  `zarr_metadata.typed_json`.
- `ZarrV3NamedConfigJSON` is the object form of a Zarr v3 declaration. The shared
  declaration reader in `zarr_metadata.definition` uses it as its default. Its public
  home is `zarr_metadata.v3`.
- `EmptyConfiguration` is the configuration of an extension of either format that has
  nothing to configure. Its public home is `zarr_metadata.definition`.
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
"""The type of a JSON value.

An array may be given as a `list` or a `tuple`. Values the package returns hold arrays
as tuples.

A `float` may be NaN or an infinity. RFC 8259 does not permit them, but Python's `json`
module reads and writes them as the bare tokens `NaN`, `Infinity` and `-Infinity` unless
told not to. The package does not check that a number is finite. To refuse such a float,
do it where the text is parsed, or where it is written, with the `allow_nan` setting of
a `JSONWriter`.
"""


class ZarrV3NamedConfigJSON(TypedDict, closed=True):
    """The object form of a Zarr v3 declaration.

    It has a `name`, an optional `configuration` and an optional `must_understand`.
    `ZarrV3DeclarationJSON` is this type or a bare name.

    `name` and `configuration` are `ReadOnly` (PEP 705). The type of one extension's
    declaration, with a `Literal` name and a required `configuration`, is therefore
    assignable to this type. `must_understand` is writable.

    The type is `closed` (PEP 728). A declaration has no other members. Closing the type
    makes it assignable to `Mapping[str, JSONValue]`.
    """

    name: ReadOnly[str]
    """The extension's name."""
    configuration: NotRequired[ReadOnly[Mapping[str, JSONValue]]]
    """The parameters of the extension.

    May be absent.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this extension must refuse the document.

    Absent means `true`. The spec does not permit `false` for a data type, chunk
    grid or chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    """


class EmptyConfiguration(TypedDict, closed=True):
    """The configuration of a definition with nothing to configure.

    A declaration of such a definition is written with its name only.
    """
