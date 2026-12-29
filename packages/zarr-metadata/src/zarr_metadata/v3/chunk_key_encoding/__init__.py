"""Zarr v3 chunk key encoding metadata types.

Each chunk key encoding has its own submodule:

- `default` is the v3 default encoding. Its default separator is `/`.
- `v2` is the v2-compatibility encoding. Its default separator is `.`.

The v3 core spec defines both:

- https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/default/index.rst
- https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/v2/index.rst

Import an encoding's names from its submodule or from this package. For an
encoding `<X>` they are:

- `<X>_CHUNK_KEY_ENCODING` is the definition.
- `<X>_CHUNK_KEY_ENCODING_NAME` and `<X>ChunkKeyEncodingName` are the encoding's
  name and its literal type.
- `<X>ChunkKeyEncodingConfiguration` is the type of the `configuration` member.
- `<X>ChunkKeyEncodingObject` is the type of the object form, with a `name` member
  and an optional `configuration` member.
- `<X>ChunkKeyEncodingMetadata` is the type of every JSON form the spec permits.
  That is the object form or the bare name.
- `<X>ChunkKeyEncodingSeparator` is the literal type of `separator`.
  `<X>_CHUNK_KEY_ENCODING_SEPARATOR` holds its permitted values, and
  `<X>_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR` is its default.

See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-key-encoding
"""

from zarr_metadata.v3.chunk_key_encoding.default import (
    DEFAULT_CHUNK_KEY_ENCODING,
    DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    DEFAULT_CHUNK_KEY_ENCODING_NAME,
    DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR,
    DefaultChunkKeyEncodingConfiguration,
    DefaultChunkKeyEncodingMetadata,
    DefaultChunkKeyEncodingName,
    DefaultChunkKeyEncodingObject,
    DefaultChunkKeyEncodingSeparator,
)
from zarr_metadata.v3.chunk_key_encoding.v2 import (
    V2_CHUNK_KEY_ENCODING,
    V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    V2_CHUNK_KEY_ENCODING_NAME,
    V2_CHUNK_KEY_ENCODING_SEPARATOR,
    V2ChunkKeyEncodingConfiguration,
    V2ChunkKeyEncodingMetadata,
    V2ChunkKeyEncodingName,
    V2ChunkKeyEncodingObject,
    V2ChunkKeyEncodingSeparator,
)

__all__ = [
    "DEFAULT_CHUNK_KEY_ENCODING",
    "DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "DEFAULT_CHUNK_KEY_ENCODING_NAME",
    "DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING",
    "V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_NAME",
    "V2_CHUNK_KEY_ENCODING_SEPARATOR",
    "DefaultChunkKeyEncodingConfiguration",
    "DefaultChunkKeyEncodingMetadata",
    "DefaultChunkKeyEncodingName",
    "DefaultChunkKeyEncodingObject",
    "DefaultChunkKeyEncodingSeparator",
    "V2ChunkKeyEncodingConfiguration",
    "V2ChunkKeyEncodingMetadata",
    "V2ChunkKeyEncodingName",
    "V2ChunkKeyEncodingObject",
    "V2ChunkKeyEncodingSeparator",
]
