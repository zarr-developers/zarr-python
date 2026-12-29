"""Types and definition of the `crc32c` codec.

The codec has no configuration members. The `configuration` member is optional.

See https://zarr-specs.readthedocs.io/en/latest/v3/codecs/crc32c/index.html
"""

from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.v3._definition import BytesBytesCodecDefinition
from zarr_metadata.v3._types.codec import (
    CRC32C_CODEC_NAME,
    Crc32cCodecMetadata,
    Crc32cCodecName,
    Crc32cCodecObject,
)

CRC32C_CODEC: Final = BytesBytesCodecDefinition(
    name=CRC32C_CODEC_NAME, configuration=EmptyConfiguration, size="static"
)
"""The definition of the `crc32c` codec, a bytes -> bytes codec of static size.

A checksum has no configuration.
"""

__all__ = [
    "CRC32C_CODEC",
    "CRC32C_CODEC_NAME",
    "Crc32cCodecMetadata",
    "Crc32cCodecName",
    "Crc32cCodecObject",
]
