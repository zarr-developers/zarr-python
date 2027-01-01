"""JSON types that the shared reading code needs.

- `JSONValue` is the type of any JSON value. Its public home is
  `zarr_metadata.typed_json`.
- `ZarrV3NamedConfigJSON` is the object form of a Zarr v3 declaration, and
  `ZarrV3DeclarationJSON` is that object or a bare name. `ZarrV3ExtensionName` is the
  name. `ZarrV3MandatoryNamedConfigJSON` and `ZarrV3MandatoryDeclarationJSON` are the
  same types for a declaration that a reader must understand. The shared declaration
  reader in `zarr_metadata.definition` uses them as its default. Their public home is
  `zarr_metadata.v3`.
- `EmptyConfiguration` is the configuration of an extension of either format that has
  nothing to configure. Its public home is `zarr_metadata.definition`.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, NotRequired, TypeAlias

from typing_extensions import ReadOnly, TypeAliasType, TypedDict

from zarr_metadata._pattern import Pattern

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

_REGISTERED_NAME: Final = r"[a-z][a-z0-9_.-]+"
"""A registered extension name.

The pattern is the spec's `^[a-z][a-z0-9-_.]+$` with the hyphen moved last. No regex
engine then reads the hyphen as a range.
"""

_URI: Final = r"[A-Za-z][A-Za-z0-9+.-]*:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+"
"""A URI, to the extent the package checks names.

The pattern matches an RFC 3986 scheme, a colon, and one or more characters from the
URI unreserved and reserved sets plus the `%` of percent-encoding
(https://www.rfc-editor.org/rfc/rfc3986#section-2). Earlier versions of the spec
required names of this form.

The characters are listed explicitly instead of written as `\\S`. Python's `re` and
ECMA-262 (the regex dialect of a JSON Schema `pattern`) disagree on what `\\S`
matches. `\\x1c`-`\\x1f` and `\\x85` are whitespace in one, and `\\ufeff` is
whitespace in the other. With `\\S`, a schema validator could accept a name that
the readers reject, or the reverse.
"""

_EXTENSION_NAME_PATTERN: Final = rf"^({_REGISTERED_NAME}|{_URI})(?![\s\S])"
r"""The regular expression that an extension name matches.

It matches a registered name or a URI against the whole string. It ends with
`(?![\s\S])` instead of `$`, because `$` also matches before a final newline.
"""

ZarrV3ExtensionName = Annotated[
    str,
    Pattern(
        _EXTENSION_NAME_PATTERN,
        "an extension name -- lower-case letters, digits, '-', '_' and '.', starting with a "
        "letter -- or a URI",
    ),
]
"""The name of a Zarr v3 extension.

A registered name "MUST start with one lower case letter a-z and then be followed by
only lower case letters a-z, numerals 0-9, underscores, dots and dashes", regex
`^[a-z][a-z0-9-_.]+$`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1603-L1606).
A URI, which earlier versions of the spec required, is "still permitted"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1614-L1618).

A type checker reads this type as `str`. The type carries the pattern as a `Pattern`.
The readers, `check`, the JSON Schemas and pydantic all read the pattern from it.
"""


class ZarrV3NamedConfigJSON(TypedDict, closed=True):
    """The object form of a Zarr v3 declaration.

    It has a `name`, an optional `configuration` and an optional `must_understand`.
    `ZarrV3DeclarationJSON` is this type or a bare name.

    This is the type of a codec declaration and of a storage transformer declaration.
    The readers check the envelope of each against it. A data type, a chunk grid and a
    chunk key encoding have the narrower type `ZarrV3MandatoryNamedConfigJSON`, which is
    assignable to this one.

    Every member is `ReadOnly` (PEP 705). The type of one extension's declaration, with
    a `Literal` name, a required `configuration` or a `must_understand` that is only
    `true`, is therefore assignable to this type.

    The type is `closed` (PEP 728). A declaration has no other members. Closing the type
    makes it assignable to `Mapping[str, JSONValue]`.
    """

    name: ReadOnly[ZarrV3ExtensionName]
    """The extension's name."""
    configuration: NotRequired[ReadOnly[Mapping[str, JSONValue]]]
    """The parameters of the extension.

    May be absent.
    """
    must_understand: NotRequired[ReadOnly[bool]]
    """Whether a reader that does not recognize this extension must refuse the document.

    Absent means `true`. The spec does not permit `false` for a data type, chunk
    grid or chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    """


class ZarrV3MandatoryNamedConfigJSON(ZarrV3NamedConfigJSON, closed=True):
    """The object form of a Zarr v3 declaration that a reader must understand.

    This is the type of a data type declaration, a chunk grid declaration and a chunk
    key encoding declaration. The readers check the envelope of each against it. It is
    `ZarrV3NamedConfigJSON` with a `must_understand` that is only `true`.
    `ZarrV3MandatoryDeclarationJSON` is this type or a bare name.
    """

    must_understand: NotRequired[ReadOnly[Literal[True]]]
    """Whether a reader that does not recognize this extension must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type, chunk grid or chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).

    Pydantic reads a `Literal` by equality. A pydantic `TypeAdapter` over this type
    therefore also accepts `1` and `1.0`, which equal `True`. The readers, `check` and
    the JSON Schemas accept `true` only.
    """


ZarrV3DeclarationJSON: TypeAlias = ZarrV3ExtensionName | ZarrV3NamedConfigJSON
"""The JSON of any v3 declaration: a bare name or a `ZarrV3NamedConfigJSON` object.

The object has the members `name`, `configuration` and `must_understand`. In a v3 array
document, each element of `codecs` and each element of `storage_transformers` has this
type. So does each element of the `codecs` and `index_codecs` of the `sharding_indexed`
codec. `data_type`, `chunk_grid` and `chunk_key_encoding` have the narrower type
`ZarrV3MandatoryDeclarationJSON`.
"""

ZarrV3MandatoryDeclarationJSON: TypeAlias = ZarrV3ExtensionName | ZarrV3MandatoryNamedConfigJSON
"""The JSON of a v3 declaration that a reader must understand.

It is a bare name or a `ZarrV3MandatoryNamedConfigJSON` object. In a v3 array document,
`data_type`, `chunk_grid` and `chunk_key_encoding` have this type.
"""


class EmptyConfiguration(TypedDict, closed=True):
    """The configuration of a definition with nothing to configure.

    A declaration of such a definition is written with its name only.
    """
