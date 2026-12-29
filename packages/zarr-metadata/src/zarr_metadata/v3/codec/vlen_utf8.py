"""Types and definition of the `vlen-utf8` codec, from zarr-extensions.

The codec has no configuration members. The `configuration` member is optional.
The spec's example leaves it out, and zarr-python writes an empty object,
`"configuration": {}`.

See https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/codecs/vlen-utf8/README.md
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import Nested
from zarr_metadata.v3._definition import ArrayBytesCodecDefinition, Chunk
from zarr_metadata.v3._types.codec import (
    VLEN_UTF8_CODEC_NAME,
    VlenUtf8CodecMetadata,
    VlenUtf8CodecName,
    VlenUtf8CodecObject,
)
from zarr_metadata.v3._types.data_type import STRING_DATA_TYPE_NAME
from zarr_metadata.v3.codec._vlen import vlen_problems

_COMPATIBLE: Final = frozenset({STRING_DATA_TYPE_NAME})


def _chunk_rules(
    configuration: EmptyConfiguration, nested: Nested, chunk: Chunk
) -> Iterator[ValidationProblem]:
    """Check that the data type is `string`.

    The codec "is only compatible with the `"string"` data type"
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/codecs/vlen-utf8/README.md?plain=1#L30).
    """
    yield from vlen_problems(chunk, _COMPATIBLE)


VLEN_UTF8_CODEC: Final = ArrayBytesCodecDefinition(
    name=VLEN_UTF8_CODEC_NAME,
    configuration=EmptyConfiguration,
    size="dynamic",
    chunk_rules=_chunk_rules,
)
"""The definition of the `vlen-utf8` codec for variable-length UTF-8 strings.

The chunk it encodes must be of data type `string`. The spec says the codec is
"only compatible with the `"string"` data type"
(https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/codecs/vlen-utf8/README.md?plain=1#L30).
The size of the codec's output depends on the values, and its size is dynamic.
"""

__all__ = [
    "VLEN_UTF8_CODEC",
    "VLEN_UTF8_CODEC_NAME",
    "VlenUtf8CodecMetadata",
    "VlenUtf8CodecName",
    "VlenUtf8CodecObject",
]
