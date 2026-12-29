"""Types of the Zarr v3 array metadata document."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, NotRequired

from annotated_types import Ge, MinLen
from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata.v3._common import (
    ZarrV3ChunkGridDeclaration,
    ZarrV3ChunkKeyEncodingDeclaration,
    ZarrV3CodecDeclaration,
    ZarrV3DataTypeDeclaration,
    ZarrV3ExtensionField,
    ZarrV3StorageTransformerDeclaration,
)


class ZarrV3ArrayMetadataJSON(TypedDict, extra_items=ZarrV3ExtensionField):
    """The JSON of a Zarr v3 array metadata document, the `zarr.json` of an array.

    Each extension point is annotated with the declaration alias of its kind. For
    example, `data_type` is a `ZarrV3DataTypeDeclaration`, and each element of `codecs`
    is a `ZarrV3CodecDeclaration`. The alias describes the JSON of the declaration. It
    also tells a context which kind to read the declaration as.

    Any other member is an extra field. Its type, `ZarrV3ExtensionField`, is any JSON
    value. That alias explains `must_understand`.

    See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#array-metadata
    """

    zarr_format: Literal[3]
    """The Zarr format version, `3`."""
    node_type: Literal["array"]
    """The kind of node the document describes, `"array"`."""
    data_type: ZarrV3DataTypeDeclaration
    """The data type of the array's elements, e.g. `"float64"`."""
    shape: tuple[Annotated[int, Ge(0)], ...]
    """The length of each dimension of the array."""
    chunk_grid: ZarrV3ChunkGridDeclaration
    """The grid that divides the array into chunks, e.g. a `"regular"` grid."""
    chunk_key_encoding: ZarrV3ChunkKeyEncodingDeclaration
    """The encoding of a chunk's grid coordinates as its key in the store."""
    fill_value: JSONValue
    """The value of an element in a chunk that was never written.

    Which JSON values it may take depends on `data_type`.
    """
    codecs: Annotated[tuple[ZarrV3CodecDeclaration, ...], MinLen(1)]
    """The codecs that encode each chunk, in encoding order.

    Zero or more array -> array codecs come first, then exactly one array -> bytes
    codec, then zero or more bytes -> bytes codecs. The list is never empty
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L974-L983).
    """
    attributes: NotRequired[Mapping[str, JSONValue]]
    """The user attributes, an object whose members hold arbitrary JSON values.

    A float here may also be NaN or an infinity. These are not JSON. Python's `json`
    module writes them by default as the bare tokens `NaN`, `Infinity` and `-Infinity`.
    """
    storage_transformers: NotRequired[tuple[ZarrV3StorageTransformerDeclaration, ...]]
    """The storage transformers between the array and its store.

    Absent means none. An empty list also means none. The spec's figure stacks the
    first transformer next to the array and the last next to the store. Its text does
    not say that the list is in that order.
    """
    dimension_names: NotRequired[tuple[str | None, ...]]
    """A name for each dimension, `null` for an unnamed one.

    It has one entry per dimension of `shape`. Absent means every dimension is unnamed.
    """


ZarrV3ArrayMetadataStoreKey = Literal["zarr.json"]
"""The type of the store key of a v3 array's metadata document, `"zarr.json"`.

The same literal as `ZarrV3GroupMetadataStoreKey`.
"""

ZARR_V3_ARRAY_METADATA_STORE_KEY: Final[ZarrV3ArrayMetadataStoreKey] = "zarr.json"
"""The store key of a v3 array's metadata document, `"zarr.json"`.

A v3 group's metadata document has the same key. The document's `node_type` member
distinguishes an array from a group.
"""


__all__ = [
    "ZARR_V3_ARRAY_METADATA_STORE_KEY",
    "ZarrV3ArrayMetadataJSON",
    "ZarrV3ArrayMetadataStoreKey",
]
