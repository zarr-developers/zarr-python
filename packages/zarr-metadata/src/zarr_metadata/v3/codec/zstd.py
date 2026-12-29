"""Types and definition of the `zstd` codec.

See https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/zstd/README.md,
the codec's zarr-extensions entry. zarr-specs PR #256 first proposed the codec and
was never merged.
"""

from typing import Final

from zarr_metadata.definition._definition import without_defaults
from zarr_metadata.v3._definition import BytesBytesCodecDefinition
from zarr_metadata.v3._types.codec import (
    ZSTD_CODEC_NAME,
    ZSTD_MAX_LEVEL,
    ZSTD_MIN_LEVEL,
    ZstdCodecConfiguration,
    ZstdCodecMetadata,
    ZstdCodecName,
    ZstdCodecObject,
)

ZSTD_CODEC: Final = BytesBytesCodecDefinition(
    name=ZSTD_CODEC_NAME,
    configuration=ZstdCodecConfiguration,
    canonical=without_defaults(checksum=False),
    size="dynamic",
)
"""The definition of the `zstd` codec, a bytes -> bytes codec of dynamic size.

Canonical form omits a `checksum` of `false`. An absent `checksum` describes the
same codec. The spec says of `checksum` that it "should be omitted if false"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/zstd/README.md?plain=1#L17-L19).
"""


__all__ = [
    "ZSTD_CODEC",
    "ZSTD_CODEC_NAME",
    "ZSTD_MAX_LEVEL",
    "ZSTD_MIN_LEVEL",
    "ZstdCodecConfiguration",
    "ZstdCodecMetadata",
    "ZstdCodecName",
    "ZstdCodecObject",
]
