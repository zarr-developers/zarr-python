"""The v2 compressor definitions for numcodecs 0.16.

The codecs are `zlib`, `gzip`, `bz2`, `lzma`, `blosc`, `zstd` and `lz4`.

Each parameter that numcodecs gives a default is optional. numcodecs writes every
parameter with `get_config()`. The canonical form of each codec fills in the omitted
defaults. A declaration that omits a parameter equals one that writes its default.
The docstring of each definition states its defaults. `blosc` also writes a boolean
`shuffle` as 1 or 0, and gives `typesize` no default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import with_defaults
from zarr_metadata.v2._definition import ZarrV2CodecDefinition

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata.definition._definition import Nested
from zarr_metadata.v2._types.codec import (
    ZarrV2BloscCName,
    ZarrV2BloscParameters,
    ZarrV2Bz2Parameters,
    ZarrV2CompressionLevel,
    ZarrV2GzipParameters,
    ZarrV2Lz4Parameters,
    ZarrV2LzmaParameters,
    ZarrV2ZlibParameters,
    ZarrV2ZstdParameters,
)


def _blosc_canonical(configuration: ZarrV2BloscParameters) -> ZarrV2BloscParameters:
    """Return the parameters with defaults filled in and a boolean `shuffle` as 1 or 0.

    The defaults are the ones numcodecs writes. numcodecs reads a `shuffle` of `true` or
    `false` as 1 or 0.

    numcodecs 0.16 reads `typesize` but never writes it. A null `typesize` is the
    default, and is dropped. Any other `typesize` is kept for every `shuffle`. Blosc
    writes it into each chunk's header and splits blocks by it. It changes the encoded
    chunk even when nothing is shuffled.
    """
    shuffle = configuration.get("shuffle", 1)
    filled: ZarrV2BloscParameters = {
        "cname": configuration.get("cname", "lz4"),
        "clevel": configuration.get("clevel", 5),
        "shuffle": (1 if shuffle else 0) if isinstance(shuffle, bool) else shuffle,
        "blocksize": configuration.get("blocksize", 0),
    }
    typesize = configuration.get("typesize")
    if typesize is None:
        return filled
    return {**filled, "typesize": typesize}


ZLIB_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="zlib", configuration=ZarrV2ZlibParameters, canonical=with_defaults(level=1)
)
"""The definition of the `zlib` codec, `numcodecs.Zlib`.

`level` defaults to 1.
"""
GZIP_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="gzip", configuration=ZarrV2GzipParameters, canonical=with_defaults(level=1)
)
"""The definition of the `gzip` codec, `numcodecs.GZip`.

`level` defaults to 1.
"""
BZ2_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="bz2", configuration=ZarrV2Bz2Parameters, canonical=with_defaults(level=1)
)
"""The definition of the `bz2` codec, `numcodecs.BZ2`.

`level` defaults to 1.
"""
_LZMA_VALID_CHECKS: Final[frozenset[int]] = frozenset({-1, 0, 1, 4, 10})
_LZMA_FORMAT_XZ: Final = 1
_LZMA_FORMAT_RAW: Final = 3
_LZMA_PRESET_EXTREME: Final = 1 << 31


def _lzma_rules(configuration: ZarrV2LzmaParameters, nested: Nested) -> Iterator[ValidationProblem]:
    """Validate cross-field and code invariants enforced by Python's `lzma` module."""
    fmt = configuration.get("format", _LZMA_FORMAT_XZ)
    check = configuration.get("check", -1)
    preset = configuration.get("preset")
    filters = configuration.get("filters")
    if check not in _LZMA_VALID_CHECKS:
        yield ValidationProblem(
            ("check",),
            f"expected an lzma integrity check code (-1, 0, 1, 4, or 10), got {check!r}",
            "invalid_value",
        )
    elif fmt != _LZMA_FORMAT_XZ and check not in (-1, 0):
        yield ValidationProblem(
            ("check",),
            f"an integrity check other than -1 or 0 requires FORMAT_XZ (1), got format {fmt!r}",
            "invalid_value",
        )
    if fmt == _LZMA_FORMAT_RAW and filters is None:
        yield ValidationProblem(
            ("filters",),
            "FORMAT_RAW (3) requires a custom filters chain",
            "invalid_value",
        )
    if preset is not None:
        level = preset & ~_LZMA_PRESET_EXTREME
        if level > 9:
            yield ValidationProblem(
                ("preset",),
                f"expected a preset from 0 to 9 (optionally ORed with PRESET_EXTREME), got {preset!r}",
                "invalid_value",
            )
        if filters is not None:
            yield ValidationProblem(
                ("preset",),
                "cannot specify both preset and filters",
                "invalid_value",
            )


LZMA_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="lzma",
    configuration=ZarrV2LzmaParameters,
    rules=_lzma_rules,
    canonical=with_defaults(format=1, check=-1, preset=None, filters=None),
)
"""The definition of the `lzma` codec, `numcodecs.LZMA`.

The defaults are `format` 1 (`lzma.FORMAT_XZ`), `check` -1 (the format's own check),
and null `preset` and `filters`.
"""
BLOSC_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="blosc", configuration=ZarrV2BloscParameters, canonical=_blosc_canonical
)
"""The definition of the `blosc` codec, `numcodecs.Blosc`.

The defaults are `cname` `"lz4"`, `clevel` 5, `shuffle` 1 and `blocksize` 0. The
canonical form writes a `shuffle` of `true` or `false` as 1 or 0. `typesize` has no
default. The canonical form drops a null `typesize` and keeps any other, because
`typesize` changes the encoded chunk.
"""
ZSTD_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="zstd",
    configuration=ZarrV2ZstdParameters,
    canonical=with_defaults(level=0, checksum=False),
)
"""The definition of the `zstd` codec, `numcodecs.Zstd`.

`level` defaults to 0 and `checksum` to false.
"""
LZ4_CODEC_V2: Final = ZarrV2CodecDefinition(
    name="lz4", configuration=ZarrV2Lz4Parameters, canonical=with_defaults(acceleration=1)
)
"""The definition of the `lz4` codec, `numcodecs.LZ4`.

`acceleration` defaults to 1.
"""

__all__ = [
    "BLOSC_CODEC_V2",
    "BZ2_CODEC_V2",
    "GZIP_CODEC_V2",
    "LZ4_CODEC_V2",
    "LZMA_CODEC_V2",
    "ZLIB_CODEC_V2",
    "ZSTD_CODEC_V2",
    "ZarrV2BloscCName",
    "ZarrV2BloscParameters",
    "ZarrV2Bz2Parameters",
    "ZarrV2CompressionLevel",
    "ZarrV2GzipParameters",
    "ZarrV2Lz4Parameters",
    "ZarrV2LzmaParameters",
    "ZarrV2ZlibParameters",
    "ZarrV2ZstdParameters",
]
