"""The default chunk key encoding, from the Zarr v3 core spec.

The chunk key for a chunk with grid index `(k, j, i, ...)` is formed by appending
`c<sep>k<sep>j<sep>i...`, where `<sep>` is `separator`.

See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-key-encoding
"""

from typing import Final

from zarr_metadata.definition._definition import without_defaults
from zarr_metadata.v3._definition import ChunkKeyEncodingDefinition
from zarr_metadata.v3._types.chunk_key_encoding import (
    DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    DEFAULT_CHUNK_KEY_ENCODING_NAME,
    DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR,
    DefaultChunkKeyEncodingConfiguration,
    DefaultChunkKeyEncodingMetadata,
    DefaultChunkKeyEncodingName,
    DefaultChunkKeyEncodingObject,
    DefaultChunkKeyEncodingSeparator,
)

DEFAULT_CHUNK_KEY_ENCODING: Final = ChunkKeyEncodingDefinition(
    name=DEFAULT_CHUNK_KEY_ENCODING_NAME,
    configuration=DefaultChunkKeyEncodingConfiguration,
    canonical=without_defaults(separator=DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR),
)
"""The definition of the `default` chunk key encoding.

The type of `separator` restricts its values. The definition has no rules of its
own.

Canonical form omits a `separator` of `/`. An absent `separator` describes the same
encoding: "If not specified, `separator` defaults to `/`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/default/index.rst#L27-L29).
"""


__all__ = [
    "DEFAULT_CHUNK_KEY_ENCODING",
    "DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "DEFAULT_CHUNK_KEY_ENCODING_NAME",
    "DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR",
    "DefaultChunkKeyEncodingConfiguration",
    "DefaultChunkKeyEncodingMetadata",
    "DefaultChunkKeyEncodingName",
    "DefaultChunkKeyEncodingObject",
    "DefaultChunkKeyEncodingSeparator",
]
