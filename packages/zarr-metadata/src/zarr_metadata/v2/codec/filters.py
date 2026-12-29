"""The v2 filter definitions for numcodecs 0.16.

The codecs are `shuffle`, `delta`, `fixedscaleoffset`, `quantize`, `bitround`,
`astype` and `packbits`.

A dtype parameter is a NumPy typestr. It must be a typestr of a core v2 data type,
except that a time type may omit its unit. A parameter that numcodecs gives a default
is optional. The canonical form of each codec fills in each omitted default. It
writes each dtype parameter in NumPy's spelling: `<i1` becomes `|i1`.
"""

from __future__ import annotations

from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.definition._definition import with_defaults
from zarr_metadata.v2._definition import ZarrV2CodecDefinition
from zarr_metadata.v2._types.codec import (
    ZarrV2AsTypeParameters,
    ZarrV2BitRoundParameters,
    ZarrV2DeltaParameters,
    ZarrV2FixedScaleOffsetParameters,
    ZarrV2QuantizeParameters,
    ZarrV2ShuffleParameters,
)
from zarr_metadata.v2.codec._dtype import canonical_typestr, dtype_parameter


def _typestrs(dtype: str, astype: str | None) -> tuple[str, str]:
    """Return `dtype` and `astype` in NumPy's spelling.

    An `astype` that is omitted or null is filled in with the `dtype`. numcodecs writes
    both this way.
    """
    canonical = canonical_typestr(dtype)
    return canonical, canonical if astype is None else canonical_typestr(astype)


def _delta_canonical(configuration: ZarrV2DeltaParameters) -> ZarrV2DeltaParameters:
    """Return the parameters with `astype` filled in and each dtype in NumPy's spelling.

    An `astype` that is omitted or null becomes the `dtype`. numcodecs writes the
    parameters this way.
    """
    dtype, astype = _typestrs(configuration["dtype"], configuration.get("astype"))
    return {**configuration, "dtype": dtype, "astype": astype}


def _fixedscaleoffset_canonical(
    configuration: ZarrV2FixedScaleOffsetParameters,
) -> ZarrV2FixedScaleOffsetParameters:
    """Return the parameters with `astype` filled in and each dtype in NumPy's spelling.

    An `astype` that is omitted or null becomes the `dtype`. numcodecs writes the
    parameters this way.

    `offset` and `scale` are kept as written. NumPy computes with an integer and a float
    differently for integer and half-precision dtypes. numcodecs therefore encodes a
    `scale` of 10 and of 10.0 differently.
    """
    dtype, astype = _typestrs(configuration["dtype"], configuration.get("astype"))
    return {**configuration, "dtype": dtype, "astype": astype}


def _quantize_canonical(configuration: ZarrV2QuantizeParameters) -> ZarrV2QuantizeParameters:
    """Return the parameters with `astype` filled in and each dtype in NumPy's spelling.

    An `astype` that is omitted or null becomes the `dtype`. numcodecs writes the
    parameters this way.
    """
    dtype, astype = _typestrs(configuration["dtype"], configuration.get("astype"))
    return {**configuration, "dtype": dtype, "astype": astype}


def _astype_canonical(configuration: ZarrV2AsTypeParameters) -> ZarrV2AsTypeParameters:
    """Return the parameters with each dtype in NumPy's spelling.

    numcodecs writes the parameters this way.
    """
    return {
        **configuration,
        "encode_dtype": canonical_typestr(configuration["encode_dtype"]),
        "decode_dtype": canonical_typestr(configuration["decode_dtype"]),
    }


SHUFFLE_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="shuffle", configuration=ZarrV2ShuffleParameters, canonical=with_defaults(elementsize=4)
)
"""The definition of the `shuffle` codec, `numcodecs.Shuffle`.

`elementsize` defaults to 4.
"""
DELTA_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="delta",
    configuration=ZarrV2DeltaParameters,
    rules=dtype_parameter("dtype", "astype"),
    canonical=_delta_canonical,
)
"""The definition of the `delta` codec, `numcodecs.Delta`.

`dtype` and `astype` are dtype parameters. An omitted or null `astype` defaults to
the `dtype`.
"""
FIXEDSCALEOFFSET_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="fixedscaleoffset",
    configuration=ZarrV2FixedScaleOffsetParameters,
    rules=dtype_parameter("dtype", "astype"),
    canonical=_fixedscaleoffset_canonical,
)
"""The definition of the `fixedscaleoffset` codec, `numcodecs.FixedScaleOffset`.

`dtype` and `astype` are dtype parameters. An omitted or null `astype` defaults to
the `dtype`. The canonical form keeps `offset` and `scale` as written, because a
`scale` of 10 and of 10.0 encode differently.
"""
QUANTIZE_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="quantize",
    configuration=ZarrV2QuantizeParameters,
    rules=dtype_parameter("dtype", "astype", float_only=True),
    canonical=_quantize_canonical,
)
"""The definition of the `quantize` codec, `numcodecs.Quantize`.

`dtype` and `astype` are dtype parameters and must be float typestrs. An omitted or
null `astype` defaults to the `dtype`.
"""
BITROUND_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="bitround", configuration=ZarrV2BitRoundParameters
)
"""The definition of the `bitround` codec, `numcodecs.BitRound`."""
ASTYPE_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="astype",
    configuration=ZarrV2AsTypeParameters,
    rules=dtype_parameter("encode_dtype", "decode_dtype"),
    canonical=_astype_canonical,
)
"""The definition of the `astype` codec, `numcodecs.AsType`.

`encode_dtype` and `decode_dtype` are dtype parameters.
"""
PACKBITS_CODEC_V2: Final = ZarrV2CodecDefinition(name="packbits", configuration=EmptyConfiguration)
"""The definition of the `packbits` codec, `numcodecs.PackBits`.

It has no parameters.
"""

__all__ = [
    "ASTYPE_CODEC_V2",
    "BITROUND_CODEC_V2",
    "DELTA_CODEC_V2",
    "FIXEDSCALEOFFSET_CODEC_V2",
    "PACKBITS_CODEC_V2",
    "QUANTIZE_CODEC_V2",
    "SHUFFLE_CODEC_V2",
    "ZarrV2AsTypeParameters",
    "ZarrV2BitRoundParameters",
    "ZarrV2DeltaParameters",
    "ZarrV2FixedScaleOffsetParameters",
    "ZarrV2QuantizeParameters",
    "ZarrV2ShuffleParameters",
]
