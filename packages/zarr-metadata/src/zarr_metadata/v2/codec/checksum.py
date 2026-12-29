"""The v2 checksum codec definitions for numcodecs 0.16.

The codecs are `crc32`, `crc32c`, `adler32` and `fletcher32`.
"""

from __future__ import annotations

from typing import Final, Literal

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.v2._definition import ZarrV2CodecDefinition
from zarr_metadata.v2._types.codec import ZarrV2Checksum32Parameters


def _fill_location(
    configuration: ZarrV2Checksum32Parameters, default: Literal["start", "end"]
) -> ZarrV2Checksum32Parameters:
    """Return the parameters with an omitted or null `location` set to `default`."""
    location = configuration.get("location")
    return {"location": default if location is None else location}


def _checksum_canonical(configuration: ZarrV2Checksum32Parameters) -> ZarrV2Checksum32Parameters:
    """Return the parameters with an omitted or null `location` set to `"start"`.

    `"start"` is the default of `numcodecs.CRC32` and `numcodecs.Adler32`.
    """
    return _fill_location(configuration, "start")


def _crc32c_canonical(configuration: ZarrV2Checksum32Parameters) -> ZarrV2Checksum32Parameters:
    """Return the parameters with an omitted or null `location` set to `"end"`.

    `"end"` is the default of `numcodecs.CRC32C`.
    """
    return _fill_location(configuration, "end")


CRC32_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="crc32", configuration=ZarrV2Checksum32Parameters, canonical=_checksum_canonical
)
"""The definition of the `crc32` codec, `numcodecs.CRC32`.

An omitted or null `location` defaults to `"start"`. The canonical form writes it.
"""
CRC32C_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="crc32c", configuration=ZarrV2Checksum32Parameters, canonical=_crc32c_canonical
)
"""The definition of the `crc32c` codec, `numcodecs.CRC32C`.

An omitted or null `location` defaults to `"end"`. The canonical form writes it.
"""
ADLER32_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="adler32", configuration=ZarrV2Checksum32Parameters, canonical=_checksum_canonical
)
"""The definition of the `adler32` codec, `numcodecs.Adler32`.

An omitted or null `location` defaults to `"start"`. The canonical form writes it.
"""
FLETCHER32_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="fletcher32", configuration=EmptyConfiguration
)
"""The definition of the `fletcher32` codec, `numcodecs.Fletcher32`.

It has no parameters.
"""

__all__ = [
    "ADLER32_CODEC_V2",
    "CRC32C_CODEC_V2",
    "CRC32_CODEC_V2",
    "FLETCHER32_CODEC_V2",
    "ZarrV2Checksum32Parameters",
]
