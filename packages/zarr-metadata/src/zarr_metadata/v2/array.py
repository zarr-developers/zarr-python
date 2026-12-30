"""Zarr v2 array metadata types.

Two `TypedDict`s describe an array document:

- `ZarrV2ZArrayJSON` is the `.zarray` document as stored.
- `ZarrV2ArrayMetadataJSON` is `.zarray` with the content of `.zattrs` under an
  `attributes` member. `ZarrV2ArrayMetadata` reads this form, and its `to_json`
  returns it.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, NotRequired

from annotated_types import Ge
from typing_extensions import TypedDict, TypeIs

from zarr_metadata._common import JSONValue
from zarr_metadata.v2._declaration_json import ZarrV2CodecDeclaration, ZarrV2DataTypeDeclaration

ZarrV2ArrayOrder = Literal["C", "F"]
"""Literal type of the values of the `order` member of a v2 array document.

The layout of elements within a chunk: `"C"` (row-major) or `"F"` (column-major).

See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
"""

ZARR_V2_ARRAY_ORDER: Final = ("C", "F")
"""Tuple of the values of the `order` member of a v2 array document."""


def is_zarr_v2_array_order(value: object) -> TypeIs[ZarrV2ArrayOrder]:
    """Return whether `value` is one of `ZARR_V2_ARRAY_ORDER`.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True if `value` is `"C"` or `"F"`. A type checker then narrows `value` to
        `ZarrV2ArrayOrder`.
    """
    return value in ZARR_V2_ARRAY_ORDER


ZarrV2ArrayDimensionSeparator = Literal[".", "/"]
"""Literal type of the values of the `dimension_separator` member of a v2 array.

`"."` joins the grid coordinates of a chunk as `0.0`, `0.1`, and so on. `"/"` joins them
as `0/0`, `0/1`, and so on. A file system stores keys of the second form in nested
directories.

See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
"""

ZARR_V2_ARRAY_DIMENSION_SEPARATOR: Final = (".", "/")
"""Tuple of the values of the `dimension_separator` member of a v2 array."""

ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR: Final[ZarrV2ArrayDimensionSeparator] = "."
"""The separator assumed when a v2 array document omits `dimension_separator`.

"If the value is not set, then the default MUST be assumed to be `"."`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L83-L86).
"""


def is_zarr_v2_array_dimension_separator(value: object) -> TypeIs[ZarrV2ArrayDimensionSeparator]:
    """Return whether `value` is one of `ZARR_V2_ARRAY_DIMENSION_SEPARATOR`.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True if `value` is `"."` or `"/"`. A type checker then narrows `value` to
        `ZarrV2ArrayDimensionSeparator`.
    """
    return value in ZARR_V2_ARRAY_DIMENSION_SEPARATOR


class ZarrV2ZArrayJSON(TypedDict):
    """The `.zarray` document of a v2 array, as stored.

    User attributes are stored in a sibling `.zattrs` document, `ZarrV2ZAttrsJSON`, and
    are not part of this type. `ZarrV2ArrayMetadataJSON` is the form that includes them.

    The type lists the members the spec defines and is not closed. A stored document may
    hold other members. The spec says other keys "SHOULD NOT be present ... and SHOULD
    be ignored by implementations"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).

    Each member that holds a declaration is annotated with the declaration alias of
    its kind. `dtype` is a `ZarrV2DataTypeDeclaration`. `compressor` and each entry of
    `filters` are a `ZarrV2CodecDeclaration`.

    See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
    """

    zarr_format: Literal[2]
    """The Zarr format version, `2`."""
    shape: tuple[Annotated[int, Ge(0)], ...]
    """The length of each dimension of the array."""
    chunks: tuple[Annotated[int, Ge(0)], ...]
    """The length of each dimension of a chunk.

    Every chunk of the array has this shape. It has one length per dimension of `shape`.
    Each length is an integer of at least 0. A v3 regular chunk grid requires at least 1.
    """
    dtype: ZarrV2DataTypeDeclaration
    """The data type of the array's elements.

    A typestr such as `"<f8"`, or an array of `[name, dtype]` or
    `[name, dtype, shape]` field records for a structured data type.
    """
    compressor: ZarrV2CodecDeclaration | None
    """The declaration of the codec that compresses each chunk, or `null` for none."""
    fill_value: JSONValue
    """The value of an element in a chunk that was never written, or `null` for none.

    With `null`, the content of such a chunk is undefined. A non-finite float is
    `"NaN"`, `"Infinity"` or `"-Infinity"`. The fill value of a fixed-length byte string
    or structured data type is a Base64 string
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L181-L194).
    """
    order: ZarrV2ArrayOrder
    """The layout of elements within a chunk.

    `"C"` is row-major and `"F"` is column-major.
    """
    filters: tuple[ZarrV2CodecDeclaration, ...] | None
    """The declarations of the codecs applied to each chunk before the compressor.

    The codecs are in the order they are applied. `null` means there are none.
    """
    dimension_separator: NotRequired[ZarrV2ArrayDimensionSeparator]
    """The separator between a chunk's grid coordinates in its store key.

    Absent means `"."`. `"."` gives keys like `0.0`, and `"/"` gives keys like `0/0`.
    """


class ZarrV2ArrayMetadataJSON(TypedDict, extra_items=JSONValue):
    """The `.zarray` document of a v2 array merged with its `.zattrs` document.

    The members are those of `.zarray`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L51-L92)
    and an optional `attributes` member that holds the content of `.zattrs`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330).
    No single stored document has this form. `ZarrV2ArrayMetadata.from_json` reads it
    and `ZarrV2ArrayMetadata.to_json` returns it. The stored documents are
    `ZarrV2ZArrayJSON` and `ZarrV2ZAttrsJSON`.

    Other members are allowed, and each is a JSON value. The spec says other keys
    "SHOULD NOT be present ... and SHOULD be ignored by implementations"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).

    Each member that holds a declaration is annotated with the declaration alias of
    its kind. `dtype` is a `ZarrV2DataTypeDeclaration`. `compressor` and each entry of
    `filters` are a `ZarrV2CodecDeclaration`. The alias describes the JSON of the
    declaration, and it tells a context which kind to read the declaration as.

    See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
    """

    zarr_format: Literal[2]
    """The Zarr format version, `2`."""
    shape: tuple[Annotated[int, Ge(0)], ...]
    """The length of each dimension of the array."""
    chunks: tuple[Annotated[int, Ge(0)], ...]
    """The length of each dimension of a chunk.

    Every chunk of the array has this shape. It has one length per dimension of `shape`.
    Each length is an integer of at least 0. A v3 regular chunk grid requires at least 1.
    """
    dtype: ZarrV2DataTypeDeclaration
    """The data type of the array's elements.

    A typestr such as `"<f8"`, or an array of `[name, dtype]` or
    `[name, dtype, shape]` field records for a structured data type.
    """
    compressor: ZarrV2CodecDeclaration | None
    """The declaration of the codec that compresses each chunk, or `null` for none."""
    fill_value: JSONValue
    """The value of an element in a chunk that was never written, or `null` for none.

    With `null`, the content of such a chunk is undefined. A non-finite float is
    `"NaN"`, `"Infinity"` or `"-Infinity"`. The fill value of a fixed-length byte string
    or structured data type is a Base64 string
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L181-L194).
    """
    order: ZarrV2ArrayOrder
    """The layout of elements within a chunk.

    `"C"` is row-major and `"F"` is column-major.
    """
    filters: tuple[ZarrV2CodecDeclaration, ...] | None
    """The declarations of the codecs applied to each chunk before the compressor.

    The codecs are in the order they are applied. `null` means there are none.
    """
    dimension_separator: NotRequired[ZarrV2ArrayDimensionSeparator]
    """The separator between a chunk's grid coordinates in its store key.

    Absent means `"."`. `"."` gives keys like `0.0`, and `"/"` gives keys like `0/0`.
    """
    attributes: NotRequired[Mapping[str, JSONValue]]
    """The user attributes, from the sibling `.zattrs` document.

    Absent when the node has no `.zattrs`. An empty mapping is an empty `.zattrs`.
    """


ZarrV2ArrayMetadataStoreKey = Literal[".zarray"]
"""Literal type of the store key of a v2 array's `.zarray` document."""

ZARR_V2_ARRAY_METADATA_STORE_KEY: Final[ZarrV2ArrayMetadataStoreKey] = ".zarray"
"""The store key of a v2 array's `.zarray` document, relative to the array's path.

The document at this key is a `ZarrV2ZArrayJSON`. The attributes are stored under
`ZARR_V2_ATTRIBUTES_STORE_KEY`.
"""


__all__ = [
    "ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR",
    "ZARR_V2_ARRAY_DIMENSION_SEPARATOR",
    "ZARR_V2_ARRAY_METADATA_STORE_KEY",
    "ZARR_V2_ARRAY_ORDER",
    "ZarrV2ArrayDimensionSeparator",
    "ZarrV2ArrayMetadataJSON",
    "ZarrV2ArrayMetadataStoreKey",
    "ZarrV2ArrayOrder",
    "ZarrV2ZArrayJSON",
    "is_zarr_v2_array_dimension_separator",
    "is_zarr_v2_array_order",
]
