"""Types of the Zarr v3 codec declarations.

For each codec, the module holds:

- the value and the `Literal` type of its name
- the type of its configuration
- the object form of its declaration
- every form its declaration may take
- the permitted values of its members, as tuples and as `Literal` types

The module holds types only and imports no definition. A definition of any kind can
import a codec's types at run time. Each submodule of `zarr_metadata.v3.codec`
re-exports the names of its codec and holds the codec's definition and rules.

"The spec" of a codec is the document that defines it, in zarr-specs or in
zarr-extensions.
"""

from typing import Annotated, Final, Literal, NotRequired

from annotated_types import Ge, Interval, MinLen
from typing_extensions import TypedDict

from zarr_metadata._common import EmptyConfiguration, JSONValue
from zarr_metadata.v3._common import (
    ZarrV3CodecDeclaration,
    ZarrV3DataTypeDeclaration,
    ZarrV3StaticCodecDeclaration,
)

# blosc: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/blosc/index.html

BLOSC_CODEC_NAME: Final = "blosc"
"""The `name` member of a `blosc` codec declaration."""

BloscCodecName = Literal["blosc"]
"""Literal type of the `name` member of a `blosc` codec declaration."""

BloscShuffle = Literal["noshuffle", "shuffle", "bitshuffle"]
"""Literal type of `shuffle` in a `blosc` configuration."""

BLOSC_SHUFFLE: Final = ("noshuffle", "shuffle", "bitshuffle")
"""Permitted values of `shuffle` in a `blosc` configuration."""

BloscCName = Literal["lz4", "lz4hc", "blosclz", "snappy", "zlib", "zstd"]
"""Literal type of `cname` in a `blosc` configuration."""

BLOSC_CNAME: Final = ("lz4", "lz4hc", "blosclz", "snappy", "zlib", "zstd")
"""Permitted values of `cname` in a `blosc` configuration."""


class BloscCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `blosc` codec.

    The type accepts a configuration without `typesize`. Validation requires `typesize`
    unless `shuffle` is `"noshuffle"`.
    """

    cname: BloscCName
    """The compressor blosc applies to each block, one of `BLOSC_CNAME`."""
    clevel: Annotated[int, Interval(ge=0, le=9)]
    """The compression level, an integer from 0 to 9.

    0 turns compression off. 1 is the fastest and compresses least. 9 is the slowest
    and compresses most.
    """
    shuffle: BloscShuffle
    """The shuffling applied before compression.

    `"noshuffle"` applies none, `"shuffle"` shuffles bytes and `"bitshuffle"` shuffles
    bits.
    """
    blocksize: Annotated[int, Ge(0)]
    """The size in bytes of the blocks the buffer is divided into before compression.

    At least 0. 0 lets blosc choose the size.
    """
    typesize: NotRequired[int]
    """The stride in bytes over which shuffling is performed.

    Required, and at least 1, unless `shuffle` is `"noshuffle"`. Under `"noshuffle"`
    the spec ignores it and `canonicalize` drops it.
    """


class BloscCodecObject(TypedDict, closed=True):
    """Object form of a `blosc` codec declaration.

    `blosc` is a bytes -> bytes codec that compresses with Blosc.
    """

    name: BloscCodecName
    """The codec's name, `"blosc"`."""
    configuration: BloscCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


BloscCodecMetadata = BloscCodecObject
"""Every permitted form of a `blosc` codec declaration.

The configuration has required members: `cname`, `clevel`, `shuffle` and `blocksize`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/blosc/index.rst#L57-L98).
The spec permits the bare name only "if no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `BloscCodecObject` alone.
"""

BLOSC_NO_SHUFFLE: Final = "noshuffle"
"""The `shuffle` value under which `typesize` carries no information.

The spec requires `typesize` "unless `shuffle` is `"noshuffle"`, in which case the
value is ignored". It is the one value that changes whether another member is required.
"""


# bytes: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/bytes/index.html

BYTES_CODEC_NAME: Final = "bytes"
"""The `name` member of a `bytes` codec declaration."""

BytesCodecName = Literal["bytes"]
"""Literal type of the `name` member of a `bytes` codec declaration."""

Endianness = Literal["little", "big"]
"""Literal type of `endian` in a `bytes` configuration."""

ENDIANNESS: Final = ("little", "big")
"""Permitted values of `endian` in a `bytes` configuration."""


class BytesCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `bytes` codec.

    Validation refuses the codec for a data type whose values vary in size.
    """

    endian: NotRequired[Endianness]
    """The byte order in which each value is written.

    Required when each value of the data type the codec is handed takes more than one
    byte. A single-byte data type such as `uint8` or `bool` does not depend on it. The
    canonical form drops it for a single-byte data type.
    """


class BytesCodecObject(TypedDict, closed=True):
    """Object form of a `bytes` codec declaration.

    `bytes` is an array -> bytes codec that writes each fixed-size value as its bytes.
    An absent `configuration`, an empty one and the bare name `"bytes"` declare the
    same codec.
    """

    name: BytesCodecName
    """The codec's name, `"bytes"`."""
    configuration: NotRequired[BytesCodecConfiguration]
    """The codec's parameters.

    May be absent when no parameter is set.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


BytesCodecMetadata = BytesCodecObject | BytesCodecName
"""Every permitted form of a `bytes` codec declaration.

The type of the configuration requires no member. `endian` is "Required for data types
for which endianness is applicable"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/bytes/index.rst#L64-L69),
and validation checks that against the data type. The spec permits the bare name "if
no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `BytesCodecObject` or `BytesCodecName`.
"""


# cast_value: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md

CAST_VALUE_CODEC_NAME: Final = "cast_value"
"""The `name` member of a `cast_value` codec declaration."""

CastValueCodecName = Literal["cast_value"]
"""Literal type of the `name` member of a `cast_value` codec declaration."""

CastRoundingMode = Literal[
    "nearest-even",
    "towards-zero",
    "towards-positive",
    "towards-negative",
    "nearest-away",
]
"""Literal type of `rounding` in a `cast_value` configuration.

An absent `rounding` means `"nearest-even"`.
"""

CAST_ROUNDING_MODE: Final = (
    "nearest-even",
    "towards-zero",
    "towards-positive",
    "towards-negative",
    "nearest-away",
)
"""Permitted values of `rounding` in a `cast_value` configuration."""

CastOutOfRangeMode = Literal["clamp", "wrap"]
"""Literal type of `out_of_range` in a `cast_value` configuration.

An absent `out_of_range` makes an out-of-range value an encoding or decoding error.
"""

CAST_OUT_OF_RANGE_MODE: Final = ("clamp", "wrap")
"""Permitted values of `out_of_range` in a `cast_value` configuration."""

ScalarMapEntry = tuple[JSONValue, JSONValue]
"""One `[input, output]` pair of `ScalarMap.encode` or `ScalarMap.decode`.

Each scalar is written in the fill value encoding of its data type. The infinities of
a float are `"Infinity"` and `"-Infinity"`. The `"+Infinity"` of the codec's own
example is not a float fill value.
"""


class ScalarMap(TypedDict, closed=True):
    """Scalars the `cast_value` codec maps explicitly, by direction.

    An absent direction holds no pairs.
    """

    encode: NotRequired[tuple[ScalarMapEntry, ...]]
    """The `[input, output]` pairs applied when encoding.

    The input is in the data type of the chunk the codec is handed. The output is in
    `data_type`. Each scalar is written in the fill value encoding of its data type.
    Where an input repeats, the first pair applies.
    """
    decode: NotRequired[tuple[ScalarMapEntry, ...]]
    """The `[input, output]` pairs applied when decoding.

    The input is in `data_type`. The output is in the data type of the chunk the codec
    is handed. Each scalar is written in the fill value encoding of its data type.
    Where an input repeats, the first pair applies.
    """


class CastValueCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `cast_value` codec."""

    data_type: ZarrV3DataTypeDeclaration
    """The data type values are cast to when encoding, and cast from when decoding.

    It is a data type declaration, in any form an array's `data_type` member takes. It
    must model real numbers, and so must the data type of the chunk the codec is
    handed. The integer and floating-point types model real numbers. A boolean,
    raw-bits, string, bytes, struct or complex type is refused in either place.
    """
    rounding: NotRequired[CastRoundingMode]
    """How a value `data_type` cannot represent exactly is rounded.

    Absent means `"nearest-even"`. `canonicalize` drops a written `"nearest-even"`.
    """
    out_of_range: NotRequired[CastOutOfRangeMode]
    """How a value outside the range of `data_type` is brought into it, after rounding.

    `"clamp"` takes the nearest bound. `"wrap"` takes the value congruent modulo 2^N,
    where N is the width in bits of `data_type`. `"wrap"` is permitted only when
    `data_type` is an integral type. Absent means an out-of-range value is an encoding
    or decoding error.
    """
    scalar_map: NotRequired[ScalarMap]
    """Scalars mapped explicitly, in place of `rounding` and `out_of_range`."""


class CastValueCodecObject(TypedDict, closed=True):
    """Object form of a `cast_value` codec declaration.

    `cast_value` is an array -> array codec that casts values to another data type.
    """

    name: CastValueCodecName
    """The codec's name, `"cast_value"`."""
    configuration: CastValueCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


CastValueCodecMetadata = CastValueCodecObject
"""Every permitted form of a `cast_value` codec declaration.

The configuration has a required member, `data_type`
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md#L33-L36
and #L46-L48).
The spec permits the bare name only "if no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `CastValueCodecObject` alone.
"""


# crc32c: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/crc32c/index.html

CRC32C_CODEC_NAME: Final = "crc32c"
"""The `name` member of a `crc32c` codec declaration."""

Crc32cCodecName = Literal["crc32c"]
"""Literal type of the `name` member of a `crc32c` codec declaration."""


class Crc32cCodecObject(TypedDict, closed=True):
    """Object form of a `crc32c` codec declaration.

    `crc32c` is a bytes -> bytes codec that appends a CRC32C checksum. It has no
    parameters
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/crc32c/index.rst#L63-L66).
    """

    name: Crc32cCodecName
    """The codec's name, `"crc32c"`."""
    configuration: NotRequired[EmptyConfiguration]
    """The codec's parameters, of which there are none.

    Absent, or an empty mapping.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


Crc32cCodecMetadata = Crc32cCodecObject | Crc32cCodecName
"""Every permitted form of a `crc32c` codec declaration.

The codec has no configuration. The spec permits the bare name "if no configuration
metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `Crc32cCodecObject` or `Crc32cCodecName`.
"""


# gzip: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/gzip/index.html

GZIP_CODEC_NAME: Final = "gzip"
"""The `name` member of a `gzip` codec declaration."""

GzipCodecName = Literal["gzip"]
"""Literal type of the `name` member of a `gzip` codec declaration."""


class GzipCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `gzip` codec."""

    level: Annotated[int, Interval(ge=0, le=9)]
    """The compression level, an integer from 0 to 9.

    0 turns compression off. 1 is the fastest and compresses least. 9 is the slowest
    and compresses most. The member is required here, although the spec does not mark
    it required
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/gzip/index.rst#L57-L66).
    Without it the document does not determine the stored bytes.
    """


class GzipCodecObject(TypedDict, closed=True):
    """Object form of a `gzip` codec declaration.

    `gzip` is a bytes -> bytes codec that compresses with gzip.
    """

    name: GzipCodecName
    """The codec's name, `"gzip"`."""
    configuration: GzipCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


GzipCodecMetadata = GzipCodecObject
"""Every permitted form of a `gzip` codec declaration.

The configuration has a required member, `GzipCodecConfiguration.level`. The alias is
`GzipCodecObject` alone.
"""


# scale_offset: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/scale_offset/README.md

SCALE_OFFSET_CODEC_NAME: Final = "scale_offset"
"""The `name` member of a `scale_offset` codec declaration."""

ScaleOffsetCodecName = Literal["scale_offset"]
"""Literal type of the `name` member of a `scale_offset` codec declaration."""


class ScaleOffsetCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `scale_offset` codec.

    Each scalar is written in the fill value encoding of the data type of the chunk
    the codec is handed. For an integer type that is an integer. For a float type it
    is a number, `"NaN"`, `"Infinity"`, `"-Infinity"` or a hex string. Validation checks
    each scalar against that data type.
    """

    offset: NotRequired[JSONValue]
    """The quantity subtracted from each value when encoding.

    Absent means the additive identity, such as 0. `null` is refused.
    """
    scale: NotRequired[JSONValue]
    """The factor applied to each value when encoding, after `offset` is subtracted.

    Absent means the multiplicative identity, such as 1. `null` is refused.
    """


class ScaleOffsetCodecObject(TypedDict, closed=True):
    """Object form of a `scale_offset` codec declaration.

    `scale_offset` is an array -> array codec that subtracts an offset from each value
    and multiplies the result by a scale. The spec makes `configuration` optional
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/scale_offset/README.md#L18
    and #L35).
    """

    name: ScaleOffsetCodecName
    """The codec's name, `"scale_offset"`."""
    configuration: NotRequired[ScaleOffsetCodecConfiguration]
    """The codec's parameters.

    May be absent when neither `offset` nor `scale` is set. The codec then changes no
    value.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


ScaleOffsetCodecMetadata = ScaleOffsetCodecObject | ScaleOffsetCodecName
"""Every permitted form of a `scale_offset` codec declaration.

The configuration is optional and has no required member. The alias is
`ScaleOffsetCodecObject` or `ScaleOffsetCodecName`.
"""


# sharding_indexed: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html

SHARDING_INDEXED_CODEC_NAME: Final = "sharding_indexed"
"""The `name` member of a `sharding_indexed` codec declaration."""

ShardingIndexedCodecName = Literal["sharding_indexed"]
"""Literal type of the `name` member of a `sharding_indexed` codec declaration."""

ShardingIndexLocation = Literal["start", "end"]
"""Literal type of `index_location` in a `sharding_indexed` configuration."""

SHARDING_INDEX_LOCATION: Final = ("start", "end")
"""Permitted values of `index_location` in a `sharding_indexed` configuration."""


class ShardingIndexedCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `sharding_indexed` codec."""

    chunk_shape: tuple[Annotated[int, Ge(1)], ...]
    """The shape of the inner chunks a shard is divided into.

    It has one length, at least 1, per axis of the shard the codec is handed. Each
    length divides the shard's length along its axis.
    """
    codecs: Annotated[tuple[ZarrV3CodecDeclaration, ...], MinLen(1)]
    """The codec pipeline that encodes each inner chunk.

    It holds exactly one array -> bytes codec.
    """
    index_codecs: Annotated[tuple[ZarrV3StaticCodecDeclaration, ...], MinLen(1)]
    """The codec pipeline that encodes the shard index.

    It holds exactly one array -> bytes codec. The output size of every codec in it is
    fixed by the size of its input, because a reader locates the index by a size it
    knows before reading it
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L147-L155).
    A compressor is therefore refused. The spec recommends a little-endian `bytes`
    codec followed by `crc32c`.
    """
    index_location: NotRequired[ShardingIndexLocation]
    """The end of the encoded shard the index sits at, `"start"` or `"end"`.

    Absent means `"end"`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L157-L161).
    `canonicalize` drops a written `"end"`.
    """


class ShardingIndexedCodecObject(TypedDict, closed=True):
    """Object form of a `sharding_indexed` codec declaration.

    `sharding_indexed` is an array -> bytes codec that stores the inner chunks of a
    shard, and an index of them, in one value.
    """

    name: ShardingIndexedCodecName
    """The codec's name, `"sharding_indexed"`."""
    configuration: ShardingIndexedCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


ShardingIndexedCodecMetadata = ShardingIndexedCodecObject
"""Every permitted form of a `sharding_indexed` codec declaration.

The configuration has required members: `chunk_shape`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L129-L138),
and `codecs` and `index_codecs`, the two the spec marks required
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L141-L155).
The spec permits the bare name only "if no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `ShardingIndexedCodecObject` alone.
"""


# transpose: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/transpose/index.html

TRANSPOSE_CODEC_NAME: Final = "transpose"
"""The `name` member of a `transpose` codec declaration."""

TransposeCodecName = Literal["transpose"]
"""Literal type of the `name` member of a `transpose` codec declaration."""


class TransposeCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `transpose` codec."""

    order: tuple[int, ...]
    """The reordering of axes applied when encoding.

    Axis `i` of the encoded chunk is axis `order[i]` of the chunk the codec is handed.
    `order` is a permutation of `0, 1, ..., n-1`, where `n` is the number of axes of
    that chunk.
    """


class TransposeCodecObject(TypedDict, closed=True):
    """Object form of a `transpose` codec declaration.

    `transpose` is an array -> array codec that permutes the axes of a chunk.
    """

    name: TransposeCodecName
    """The codec's name, `"transpose"`."""
    configuration: TransposeCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


TransposeCodecMetadata = TransposeCodecObject
"""Every permitted form of a `transpose` codec declaration.

The configuration has a required member, `order`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/transpose/index.rst#L60-L66).
The spec permits the bare name only "if no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `TransposeCodecObject` alone.
"""


# vlen_bytes: https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/codecs/vlen-bytes/README.md

VLEN_BYTES_CODEC_NAME: Final = "vlen-bytes"
"""The `name` member of a `vlen-bytes` codec declaration."""

VlenBytesCodecName = Literal["vlen-bytes"]
"""Literal type of the `name` member of a `vlen-bytes` codec declaration."""


class VlenBytesCodecObject(TypedDict, closed=True):
    """Object form of a `vlen-bytes` codec declaration.

    `vlen-bytes` is an array -> bytes codec that serializes variable-length byte
    strings. It has no parameters.
    """

    name: VlenBytesCodecName
    """The codec's name, `"vlen-bytes"`."""
    configuration: NotRequired[EmptyConfiguration]
    """The codec's parameters, of which there are none.

    Absent, or an empty mapping.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


VlenBytesCodecMetadata = VlenBytesCodecObject | VlenBytesCodecName
"""Every permitted form of a `vlen-bytes` codec declaration.

The codec has no configuration. The alias is `VlenBytesCodecObject` or
`VlenBytesCodecName`.
"""


# vlen_utf8: https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/codecs/vlen-utf8/README.md

VLEN_UTF8_CODEC_NAME: Final = "vlen-utf8"
"""The `name` member of a `vlen-utf8` codec declaration."""

VlenUtf8CodecName = Literal["vlen-utf8"]
"""Literal type of the `name` member of a `vlen-utf8` codec declaration."""


class VlenUtf8CodecObject(TypedDict, closed=True):
    """Object form of a `vlen-utf8` codec declaration.

    `vlen-utf8` is an array -> bytes codec that serializes variable-length UTF-8
    strings. It has no parameters.
    """

    name: VlenUtf8CodecName
    """The codec's name, `"vlen-utf8"`."""
    configuration: NotRequired[EmptyConfiguration]
    """The codec's parameters, of which there are none.

    Absent, or an empty mapping.
    """
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


VlenUtf8CodecMetadata = VlenUtf8CodecObject | VlenUtf8CodecName
"""Every permitted form of a `vlen-utf8` codec declaration.

The codec has no configuration. The alias is `VlenUtf8CodecObject` or
`VlenUtf8CodecName`.
"""


# zstd: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/zstd/README.md

ZSTD_CODEC_NAME: Final = "zstd"
"""The `name` member of a `zstd` codec declaration."""

ZstdCodecName = Literal["zstd"]
"""Literal type of the `name` member of a `zstd` codec declaration."""

ZSTD_MIN_LEVEL: Final = -131072
"""The lowest `level` zstd accepts, the `ZSTD_minCLevel()` of -(1 << 17)."""

ZSTD_MAX_LEVEL: Final = 22
"""The highest `level` zstd accepts, the value of `ZSTD_maxCLevel()`."""


class ZstdCodecConfiguration(TypedDict, closed=True):
    """Configuration of the `zstd` codec.

    The spec defines both members
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/zstd/README.md#L9-L19).
    """

    level: Annotated[int, Interval(ge=ZSTD_MIN_LEVEL, le=ZSTD_MAX_LEVEL)]
    """The compression level, an integer from `ZSTD_MIN_LEVEL` to `ZSTD_MAX_LEVEL`.

    The bounds are -131072 and 22. 0 means zstd's default level. Among the other
    levels, a higher one compresses more and more slowly. The level has no effect on
    decoding.
    """
    checksum: NotRequired[bool]
    """Whether a checksum is stored when writing and verified when reading.

    Absent means `false`. The spec says it "should be omitted if false". `canonicalize`
    drops a written `false`.
    """


class ZstdCodecObject(TypedDict, closed=True):
    """Object form of a `zstd` codec declaration.

    `zstd` is a bytes -> bytes codec that compresses with Zstandard.
    """

    name: ZstdCodecName
    """The codec's name, `"zstd"`."""
    configuration: ZstdCodecConfiguration
    """The codec's parameters."""
    must_understand: NotRequired[bool]
    """Whether a reader that does not recognize this codec must refuse the document.

    Absent means `true`. The spec permits `false` for a codec
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581).
    With `false`, a reader that does not recognize the codec may ignore it.
    """


ZstdCodecMetadata = ZstdCodecObject
"""Every permitted form of a `zstd` codec declaration.

The configuration has a required member, `level`
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/zstd/README.md#L9-L19).
The spec permits the bare name only "if no configuration metadata is required"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
The alias is `ZstdCodecObject` alone.
"""


__all__ = [
    "BLOSC_CNAME",
    "BLOSC_CODEC_NAME",
    "BLOSC_NO_SHUFFLE",
    "BLOSC_SHUFFLE",
    "BYTES_CODEC_NAME",
    "CAST_OUT_OF_RANGE_MODE",
    "CAST_ROUNDING_MODE",
    "CAST_VALUE_CODEC_NAME",
    "CRC32C_CODEC_NAME",
    "ENDIANNESS",
    "GZIP_CODEC_NAME",
    "SCALE_OFFSET_CODEC_NAME",
    "SHARDING_INDEXED_CODEC_NAME",
    "SHARDING_INDEX_LOCATION",
    "TRANSPOSE_CODEC_NAME",
    "VLEN_BYTES_CODEC_NAME",
    "VLEN_UTF8_CODEC_NAME",
    "ZSTD_CODEC_NAME",
    "ZSTD_MAX_LEVEL",
    "ZSTD_MIN_LEVEL",
    "BloscCName",
    "BloscCodecConfiguration",
    "BloscCodecMetadata",
    "BloscCodecName",
    "BloscCodecObject",
    "BloscShuffle",
    "BytesCodecConfiguration",
    "BytesCodecMetadata",
    "BytesCodecName",
    "BytesCodecObject",
    "CastOutOfRangeMode",
    "CastRoundingMode",
    "CastValueCodecConfiguration",
    "CastValueCodecMetadata",
    "CastValueCodecName",
    "CastValueCodecObject",
    "Crc32cCodecMetadata",
    "Crc32cCodecName",
    "Crc32cCodecObject",
    "Endianness",
    "GzipCodecConfiguration",
    "GzipCodecMetadata",
    "GzipCodecName",
    "GzipCodecObject",
    "ScalarMap",
    "ScalarMapEntry",
    "ScaleOffsetCodecConfiguration",
    "ScaleOffsetCodecMetadata",
    "ScaleOffsetCodecName",
    "ScaleOffsetCodecObject",
    "ShardingIndexLocation",
    "ShardingIndexedCodecConfiguration",
    "ShardingIndexedCodecMetadata",
    "ShardingIndexedCodecName",
    "ShardingIndexedCodecObject",
    "TransposeCodecConfiguration",
    "TransposeCodecMetadata",
    "TransposeCodecName",
    "TransposeCodecObject",
    "VlenBytesCodecMetadata",
    "VlenBytesCodecName",
    "VlenBytesCodecObject",
    "VlenUtf8CodecMetadata",
    "VlenUtf8CodecName",
    "VlenUtf8CodecObject",
    "ZstdCodecConfiguration",
    "ZstdCodecMetadata",
    "ZstdCodecName",
    "ZstdCodecObject",
]
