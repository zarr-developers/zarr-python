"""The v2 variable-length filter definitions for numcodecs 0.16.

The codecs are `vlen-utf8`, `vlen-bytes` and `vlen-array`.
"""

from __future__ import annotations

from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.v2._definition import ZarrV2CodecDefinition
from zarr_metadata.v2._types.codec import ZarrV2VLenArrayParameters
from zarr_metadata.v2.codec._dtype import canonical_typestr, dtype_parameter


def _vlen_array_canonical(configuration: ZarrV2VLenArrayParameters) -> ZarrV2VLenArrayParameters:
    """Return the parameters with the `dtype` in NumPy's spelling.

    numcodecs writes the parameter this way.
    """
    return {**configuration, "dtype": canonical_typestr(configuration["dtype"])}


VLEN_UTF8_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="vlen-utf8", configuration=EmptyConfiguration
)
"""The definition of the `vlen-utf8` codec, `numcodecs.VLenUTF8`.

It has no parameters.
"""
VLEN_BYTES_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="vlen-bytes", configuration=EmptyConfiguration
)
"""The definition of the `vlen-bytes` codec, `numcodecs.VLenBytes`.

It has no parameters.
"""
VLEN_ARRAY_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="vlen-array",
    configuration=ZarrV2VLenArrayParameters,
    rules=dtype_parameter("dtype"),
    canonical=_vlen_array_canonical,
)
"""The definition of the `vlen-array` codec, `numcodecs.VLenArray`.

`dtype` is the typestr of the elements of each array. It must be a typestr of a core
v2 data type, except that a time type may omit its unit. The canonical form writes it
in NumPy's spelling.
"""

__all__ = [
    "VLEN_ARRAY_CODEC_V2",
    "VLEN_BYTES_CODEC_V2",
    "VLEN_UTF8_CODEC_V2",
    "ZarrV2VLenArrayParameters",
]
