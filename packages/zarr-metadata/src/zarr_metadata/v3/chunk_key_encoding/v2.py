"""The v2-compatibility chunk key encoding, from the Zarr v3 core spec.

It exists to let v2 arrays be converted to v3 without renaming chunks. It is not
recommended for new arrays.

These are Zarr v3 types. The leading `V2` in `V2ChunkKeyEncodingMetadata` and its
siblings is the encoding's name, `"v2"`. It is not a format version. Names that
carry a format version begin `ZarrV2` or `ZarrV3`.

See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-key-encoding
"""

from typing import Final

from zarr_metadata.definition._definition import without_defaults
from zarr_metadata.v3._definition import ChunkKeyEncodingDefinition
from zarr_metadata.v3._types.chunk_key_encoding import (
    V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    V2_CHUNK_KEY_ENCODING_NAME,
    V2_CHUNK_KEY_ENCODING_SEPARATOR,
    V2ChunkKeyEncodingConfiguration,
    V2ChunkKeyEncodingMetadata,
    V2ChunkKeyEncodingName,
    V2ChunkKeyEncodingObject,
    V2ChunkKeyEncodingSeparator,
)

V2_CHUNK_KEY_ENCODING: Final = ChunkKeyEncodingDefinition(
    name=V2_CHUNK_KEY_ENCODING_NAME,
    configuration=V2ChunkKeyEncodingConfiguration,
    canonical=without_defaults(separator=V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR),
)
"""The definition of the `v2` chunk key encoding.

The type of `separator` restricts its values. The definition has no rules of its
own.

Canonical form omits a `separator` of `.`. An absent `separator` describes the same
encoding: "If not specified, `separator` defaults to `.`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/v2/index.rst#L27-L29).
"""


__all__ = [
    "V2_CHUNK_KEY_ENCODING",
    "V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_NAME",
    "V2_CHUNK_KEY_ENCODING_SEPARATOR",
    "V2ChunkKeyEncodingConfiguration",
    "V2ChunkKeyEncodingMetadata",
    "V2ChunkKeyEncodingName",
    "V2ChunkKeyEncodingObject",
    "V2ChunkKeyEncodingSeparator",
]
