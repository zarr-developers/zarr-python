"""Hypothesis strategies for each codec this package defines.

A codec strategy that receives a chunk draws configurations that fit the chunk. For
example:

- a `bytes` codec draws an `endian` for a data type whose values take several bytes
- a `transpose` codec draws an `order` with one element for each axis
- a `sharding_indexed` codec draws inner chunks that divide the shard

When the strategy receives `Chunk()`, nothing is known of the chunk. It then draws what
the codec's rules accept.

The declarations inside a codec's configuration are drawn from the strategies. They are
the data type a `cast_value` codec casts to, and the two pipelines of a shard. Each
pipeline is drawn for the chunk that the shard's definition says the pipeline receives.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from hypothesis import reject
from hypothesis import strategies as st

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.definition._definition import AcceptedDeclaration
from zarr_metadata.testing._data_type import (
    FLOAT_WIDTHS,
    INTEGER_RANGES,
    float_fill_values,
    is_zero_float,
)
from zarr_metadata.testing._draw import (
    briefly,
    context_of,
    data_type_declarations,
    data_type_names,
    fill_values_of,
    pipelines_for,
    read,
)
from zarr_metadata.testing._strategy import EMPTY_CONFIGURATIONS, MAX_RANK, CodecStrategy
from zarr_metadata.v3._definition import Chunk, DataTypeDefinition, storage_of
from zarr_metadata.v3.codec._arithmetic import NO_REAL_NUMBERS
from zarr_metadata.v3.codec.blosc import (
    BLOSC_CNAME,
    BLOSC_CODEC,
    BLOSC_NO_SHUFFLE,
    BLOSC_SHUFFLE,
    BloscCodecConfiguration,
)
from zarr_metadata.v3.codec.bytes import BYTES_CODEC, ENDIANNESS, BytesCodecConfiguration
from zarr_metadata.v3.codec.cast_value import (
    CAST_OUT_OF_RANGE_MODE,
    CAST_ROUNDING_MODE,
    CAST_VALUE_CODEC,
    CastOutOfRangeMode,
    CastValueCodecConfiguration,
    ScalarMap,
)
from zarr_metadata.v3.codec.crc32c import CRC32C_CODEC
from zarr_metadata.v3.codec.gzip import GZIP_CODEC, GzipCodecConfiguration
from zarr_metadata.v3.codec.scale_offset import SCALE_OFFSET_CODEC, ScaleOffsetCodecConfiguration
from zarr_metadata.v3.codec.sharding_indexed import (
    SHARDING_INDEX_LOCATION,
    SHARDING_INDEXED_CODEC,
    ShardingIndexedCodecConfiguration,
)
from zarr_metadata.v3.codec.transpose import TRANSPOSE_CODEC, TransposeCodecConfiguration
from zarr_metadata.v3.codec.vlen_bytes import VLEN_BYTES_CODEC
from zarr_metadata.v3.codec.vlen_utf8 import VLEN_UTF8_CODEC
from zarr_metadata.v3.codec.zstd import (
    ZSTD_CODEC,
    ZSTD_MAX_LEVEL,
    ZSTD_MIN_LEVEL,
    ZstdCodecConfiguration,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zarr_metadata._common import JSONValue
    from zarr_metadata.definition._definition import ResolvedDeclaration
    from zarr_metadata.testing._strategy import Configurations, Strategies
    from zarr_metadata.v3._definition import (
        ArrayBytesCodecDefinition,
        CodecDefinition,
        CodecSize,
        Lengths,
        NumberClass,
    )

_BLOSC_MAX_TYPESIZE: Final = 255
"""The widest element c-blosc takes, its `BLOSC_MAX_TYPESIZE`."""

_BLOSC_MAX_BLOCKSIZE: Final = 2**31 - 1
"""The largest block size c-blosc takes, the largest signed 32-bit integer.

A block size of 0 lets c-blosc choose.
"""

_MAX_DIVISOR_SEARCH: Final = 2**12
"""The largest divisor of a shard's length that is searched for directly.

A larger divisor is found only as the quotient of the length by a smaller divisor.
"""

_MAX_INNER_LENGTH: Final = 16
"""The longest inner chunk drawn along an axis with unknown or zero shard lengths."""

_MAX_SHARD_DEPTH: Final = 1
"""The depth to which shards are drawn inside a shard.

At 1, a shard can hold a shard, and that inner shard holds none.
"""

_MAX_SCALARS: Final = 3
"""The most pairs drawn for each direction of a `cast_value` `scalar_map`."""

_STATIC: Final[frozenset[CodecSize]] = frozenset({"static"})
"""The codec sizes that a shard's index codecs may have, only `"static"`.

An index of static size lets a reader find the index before reading it.
"""

_ENDIAN: Final = st.sampled_from(ENDIANNESS)

_SMALL_NUMBERS: Final = st.integers(0, 127)
"""A strategy for values that every integer and floating-point data type holds.

It is used for a chunk whose data type is not known.
"""


@st.composite
def _endians(draw: st.DrawFn, *, required: bool) -> BytesCodecConfiguration:
    configuration = BytesCodecConfiguration()
    if required or draw(st.booleans()):
        configuration["endian"] = draw(_ENDIAN)
    return configuration


def _bytes(
    chunk: Chunk, _strategies: Strategies
) -> st.SearchStrategy[BytesCodecConfiguration] | None:
    """Return a strategy for `bytes` codec configurations that fit `chunk`.

    Returns
    -------
    SearchStrategy of BytesCodecConfiguration or None
        None for a data type whose values vary in size. Otherwise a strategy for a
        configuration with an `endian`. The `endian` is always present for a data type
        whose values take several bytes, and optional for any other.
    """
    storage = None if chunk.data_type is None else storage_of(chunk.data_type)
    if storage == "variable_length":
        return None
    return _endians(required=storage == "multi_byte")


@st.composite
def _blosc(draw: st.DrawFn) -> BloscCodecConfiguration:
    """Draw a `blosc` codec configuration.

    It has a compressor, a level, a shuffle and a block size. It always has a `typesize`
    unless the shuffle is `noshuffle`. Under `noshuffle` the spec says `typesize` "is
    ignored", and a `typesize` is drawn in some configurations and left out of others. A
    `noshuffle` configuration with a `typesize` is not the simplest spelling.
    """
    shuffle = draw(st.sampled_from(BLOSC_SHUFFLE))
    configuration = BloscCodecConfiguration(
        cname=draw(st.sampled_from(BLOSC_CNAME)),
        clevel=draw(st.integers(0, 9)),
        shuffle=shuffle,
        blocksize=draw(st.integers(0, _BLOSC_MAX_BLOCKSIZE)),
    )
    if shuffle != BLOSC_NO_SHUFFLE or draw(st.booleans()):
        configuration["typesize"] = draw(st.integers(1, _BLOSC_MAX_TYPESIZE))
    return configuration


def _order(rank: int) -> st.SearchStrategy[TransposeCodecConfiguration]:
    return st.permutations(range(rank)).map(
        lambda order: TransposeCodecConfiguration(order=tuple(order))
    )


def _transpose(
    chunk: Chunk, _strategies: Strategies
) -> st.SearchStrategy[TransposeCodecConfiguration]:
    """Return a strategy for a `transpose` configuration that permutes the chunk's axes.

    When the chunk's rank is unknown, the number of axes is drawn, up to `MAX_RANK`.
    """
    if chunk.rank is not None:
        return _order(chunk.rank)
    return st.integers(0, MAX_RANK).flatmap(_order)


@st.composite
def _offsets_and_scales(
    draw: st.DrawFn, offsets: st.SearchStrategy[JSONValue], scales: st.SearchStrategy[JSONValue]
) -> ScaleOffsetCodecConfiguration:
    configuration = ScaleOffsetCodecConfiguration()
    if draw(st.booleans()):
        configuration["offset"] = draw(offsets)
    if draw(st.booleans()):
        configuration["scale"] = draw(scales)
    return configuration


def _scale_offset(
    chunk: Chunk, _strategies: Strategies
) -> st.SearchStrategy[ScaleOffsetCodecConfiguration] | None:
    """Return a strategy for `scale_offset` codec configurations that fit `chunk`.

    `offset` and `scale` are each optional. Each is a fill value of the chunk's data
    type
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/scale_offset/README.md?plain=1#L39-L43).
    A float's value is drawn in every spelling a fill value takes, including NaN and the
    infinities. The scale is never zero in any spelling, and decoding never divides by
    zero. A scale small enough that decoding overflows is still drawn.

    Returns
    -------
    SearchStrategy of ScaleOffsetCodecConfiguration or None
        What is drawn depends on the chunk's data type:

        - When it is unknown, or no definition accepted it, the offset is an integer in
          `[0, 127]` and the scale an integer in `[1, 127]`. Every integer and float
          data type holds these.
        - When its values are complex or not numbers, the return value is None.
        - When it is an integer or float data type of this package, the values are drawn
          from that data type.
        - For any other data type, only the empty configuration is drawn, which is the
          identity. This package cannot draw values of such a data type.
    """
    data_type = chunk.data_type
    definition = data_type.definition if isinstance(data_type, AcceptedDeclaration) else None
    if definition is None:
        offset: st.SearchStrategy[JSONValue] = _SMALL_NUMBERS
        scale: st.SearchStrategy[JSONValue] = st.integers(1, 127)
    elif definition.number_class in NO_REAL_NUMBERS:
        return None
    elif definition in INTEGER_RANGES:
        low, high = INTEGER_RANGES[definition]
        offset = st.integers(low, high)
        scale = st.integers(low, high).filter(lambda value: value != 0)
    elif definition in FLOAT_WIDTHS:
        offset = float_fill_values(FLOAT_WIDTHS[definition])
        scale = offset.filter(lambda value: not is_zero_float(value))
    else:
        return st.builds(ScaleOffsetCodecConfiguration)
    return _offsets_and_scales(offset, scale)


@st.composite
def _zstd(draw: st.DrawFn) -> ZstdCodecConfiguration:
    """Draw a `zstd` codec configuration with a level and an optional `checksum`.

    A configuration without `checksum` means no checksum.
    """
    configuration = ZstdCodecConfiguration(level=draw(st.integers(ZSTD_MIN_LEVEL, ZSTD_MAX_LEVEL)))
    if draw(st.booleans()):
        configuration["checksum"] = draw(st.booleans())
    return configuration


def _vlen(definition: ArrayBytesCodecDefinition[Any]) -> CodecStrategy:
    """Return the strategy for an unconfigured codec that takes only some data types.

    It draws the empty configuration for a chunk that the chunk rules of `definition`
    accept. It returns None for any other chunk.
    """
    return CodecStrategy(
        configurations=lambda chunk, _strategies: (
            None
            if any(definition.chunk_rules(EmptyConfiguration(), {}, chunk))
            else EMPTY_CONFIGURATIONS
        )
    )


def _unchunked(configurations: Configurations) -> CodecStrategy:
    """Return the strategy for a codec whose configurations ignore the chunk."""
    return CodecStrategy(configurations=lambda _chunk, _strategies: configurations)


def _number_class_read(
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]] | None,
) -> NumberClass | None:
    """Return the number class of the definition that accepted `data_type`.

    Returns
    -------
    NumberClass or None
        None when `data_type` is None, when no definition accepted it, or when the
        definition declares no number class.
    """
    return data_type.definition.number_class if isinstance(data_type, AcceptedDeclaration) else None


def _source_scalars(chunk: Chunk, strategies: Strategies) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for values of the chunk's data type.

    It draws the data type's fill values. It draws `_SMALL_NUMBERS` when the data type
    is unknown, when no definition accepted it, or when `strategies` holds no strategy
    for its definition.
    """
    source = chunk.data_type
    if not isinstance(source, AcceptedDeclaration) or source.definition not in strategies:
        return _SMALL_NUMBERS
    return fill_values_of(source, strategies)


@st.composite
def _scalar_maps(
    draw: st.DrawFn, sources: st.SearchStrategy[JSONValue], targets: st.SearchStrategy[JSONValue]
) -> ScalarMap:
    """Draw a `scalar_map` of value pairs between two data types.

    `encode` and `decode` are each optional, with at most `_MAX_SCALARS` pairs each. An
    `encode` pair is a value of `sources` then a value of `targets`. A `decode` pair is
    a value of `targets` then a value of `sources`.
    """
    scalar_map = ScalarMap()
    if draw(st.booleans()):
        scalar_map["encode"] = tuple(
            draw(st.lists(st.tuples(sources, targets), max_size=_MAX_SCALARS))
        )
    if draw(st.booleans()):
        scalar_map["decode"] = tuple(
            draw(st.lists(st.tuples(targets, sources), max_size=_MAX_SCALARS))
        )
    return scalar_map


@st.composite
def _cast_value_configuration(
    draw: st.DrawFn,
    targets: list[str],
    sources: st.SearchStrategy[JSONValue],
    strategies: Strategies,
) -> CastValueCodecConfiguration:
    """Draw a `cast_value` codec configuration.

    Its `data_type` is a declaration of one of the data types named in `targets`.
    `rounding`, `out_of_range` and `scalar_map` are each optional. `out_of_range` is
    never `wrap` when the target data type is floating-point. `scalar_map` pairs values
    of `sources` with fill values of the target data type. See `_scalar_maps`.
    """
    declaration = draw(data_type_declarations(targets, strategies))
    target: ResolvedDeclaration[DataTypeDefinition[Any]] = read(
        declaration, DataTypeDefinition, strategies
    )
    modes: tuple[CastOutOfRangeMode, ...] = CAST_OUT_OF_RANGE_MODE
    if _number_class_read(target) == "floating_point":
        modes = tuple(mode for mode in modes if mode != "wrap")
    configuration = CastValueCodecConfiguration(data_type=declaration)
    if draw(st.booleans()):
        configuration["rounding"] = draw(st.sampled_from(CAST_ROUNDING_MODE))
    if draw(st.booleans()):
        configuration["out_of_range"] = draw(st.sampled_from(modes))
    if draw(st.booleans()):
        configuration["scalar_map"] = draw(
            _scalar_maps(sources, fill_values_of(target, strategies))
        )
    return configuration


def _cast_value(
    chunk: Chunk, strategies: Strategies
) -> st.SearchStrategy[CastValueCodecConfiguration] | None:
    """Return a strategy for `cast_value` codec configurations that fit `chunk`.

    The codec "is only defined for data types that model real numbers"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L5-L9).
    This holds for the data type cast from and the data type cast to.
    `_cast_value_configuration` describes what is drawn.

    Returns
    -------
    SearchStrategy of CastValueCodecConfiguration or None
        None when the values of the chunk's data type are complex or not numbers, or
        when `strategies` draws no data type that models real numbers.
    """
    if _number_class_read(chunk.data_type) in NO_REAL_NUMBERS:
        return None
    data_types = context_of(strategies).data_types
    targets = [
        name
        for name in data_type_names(strategies)
        if data_types[name].number_class not in NO_REAL_NUMBERS
    ]
    if len(targets) == 0:
        return None
    return _cast_value_configuration(targets, _source_scalars(chunk, strategies), strategies)


def _divisors(lengths: frozenset[int] | None) -> st.SearchStrategy[int]:
    """Return a strategy for an inner chunk length that divides each of `lengths`.

    When `lengths` is None, is empty or holds only 0, any length from 1 to
    `_MAX_INNER_LENGTH` is drawn.
    """
    common = 0 if lengths is None else math.gcd(*lengths)
    if common == 0:
        return st.integers(1, _MAX_INNER_LENGTH)
    # Divisors come in pairs, one of each no greater than the square root.
    small = [
        n for n in range(1, min(math.isqrt(common), _MAX_DIVISOR_SEARCH) + 1) if common % n == 0
    ]
    # 1 and the length itself go last: Hypothesis draws the first of several
    # options far more often when a draw of variable length comes before it.
    return st.sampled_from(
        sorted({*small, *(common // n for n in small)}, key=lambda n: (n in (1, common), n))
    )


def _inner_chunk_shapes(lengths: Lengths | None) -> st.SearchStrategy[tuple[int, ...]]:
    """Return a strategy for an inner chunk shape.

    The shape has one length for each axis of the shard. Each length divides every
    length that shards take along its axis. When `lengths` is None, the number of axes
    is drawn, up to `MAX_RANK`.
    """
    if lengths is None:
        return st.lists(st.integers(1, _MAX_INNER_LENGTH), max_size=MAX_RANK).map(tuple)
    return st.tuples(*(_divisors(axis) for axis in lengths))


@st.composite
def _sharding_configuration(
    draw: st.DrawFn, chunk: Chunk, strategies: Strategies, inner: Strategies
) -> ShardingIndexedCodecConfiguration:
    """Draw a `sharding_indexed` codec configuration for `chunk`.

    The inner chunks divide the shard. Each of the two pipelines is drawn for the chunk
    that the shard's definition says the pipeline receives. The inner codecs are drawn
    from `inner`, which decides whether and how a shard inside this one is drawn. The
    index codecs are drawn from `strategies` and have static size. `index_location` is
    optional. The draw is rejected when no pipeline takes the inner chunks or the index
    at the drawn lengths.
    """
    chunk_shape = draw(_inner_chunk_shapes(chunk.lengths))
    sized: ShardingIndexedCodecConfiguration = {
        "chunk_shape": chunk_shape,
        "codecs": (),
        "index_codecs": (),
    }
    handed = SHARDING_INDEXED_CODEC.pipelines(sized, {}, chunk)
    codecs = pipelines_for(handed["codecs"], inner)
    index_codecs = pipelines_for(handed["index_codecs"], strategies, _STATIC)
    if codecs is None or index_codecs is None:
        reject()  # a codec that takes a chunk of the data type, but not of these lengths
    configuration = ShardingIndexedCodecConfiguration(
        chunk_shape=chunk_shape, codecs=draw(codecs), index_codecs=draw(index_codecs)
    )
    if draw(st.booleans()):
        configuration["index_location"] = draw(st.sampled_from(SHARDING_INDEX_LOCATION))
    return configuration


_NO_SHAPE: Final[ShardingIndexedCodecConfiguration] = {
    "chunk_shape": (),
    "codecs": (),
    "index_codecs": (),
}
"""A shard configuration with an empty `chunk_shape` and no codecs.

It is passed to the definition's `pipelines` to learn the data type each pipeline
receives.
"""


def _sharding(
    chunk: Chunk, strategies: Strategies, *, depth: int
) -> st.SearchStrategy[ShardingIndexedCodecConfiguration] | None:
    """Return a strategy for `sharding_indexed` codec configurations that fit `chunk`.

    Each of the shard's two pipelines needs an array -> bytes codec that holds no
    pipelines and takes the data type the shard's definition gives the pipeline. For the
    inner chunks this is the shard's own data type. For the index, the codec must also
    have static size. The check uses a chunk of that data type with unknown lengths,
    because the inner lengths are drawn later.

    The inner codecs are drawn from `strategies` with the shard strategy replaced. When
    `depth` is greater than 0, the replacement draws shards one level shallower.
    Otherwise shards are not drawn, which ends the nesting. Any other definition named
    as a shard is removed too. It would otherwise claim the name in the context the
    inner codecs are read in.

    Returns
    -------
    SearchStrategy of ShardingIndexedCodecConfiguration or None
        None when no pipeline can be drawn for the inner chunks or for the index.
    """
    handed = SHARDING_INDEXED_CODEC.pipelines(_NO_SHAPE, {}, Chunk(None, chunk.data_type))
    if pipelines_for(Chunk(None, handed["codecs"].data_type), strategies) is None:
        return None
    if pipelines_for(Chunk(None, handed["index_codecs"].data_type), strategies, _STATIC) is None:
        return None
    inner = {d: s for d, s in strategies.items() if d.name != SHARDING_INDEXED_CODEC.name}
    if depth > 0:
        inner[SHARDING_INDEXED_CODEC] = _shards(depth - 1)
    return _sharding_configuration(chunk, strategies, briefly(inner))


def _shards(depth: int) -> CodecStrategy:
    """Return the strategy for shards that hold shards at most `depth` deep."""
    return CodecStrategy(configurations=partial(_sharding, depth=depth))


CODEC_STRATEGIES: Final[Mapping[CodecDefinition[Any], CodecStrategy]] = {
    BLOSC_CODEC: _unchunked(_blosc()),
    BYTES_CODEC: CodecStrategy(configurations=_bytes),
    CAST_VALUE_CODEC: CodecStrategy(configurations=_cast_value),
    CRC32C_CODEC: _unchunked(EMPTY_CONFIGURATIONS),
    GZIP_CODEC: _unchunked(
        st.integers(0, 9).map(lambda level: GzipCodecConfiguration(level=level))
    ),
    SCALE_OFFSET_CODEC: CodecStrategy(configurations=_scale_offset),
    SHARDING_INDEXED_CODEC: _shards(_MAX_SHARD_DEPTH),
    TRANSPOSE_CODEC: CodecStrategy(configurations=_transpose),
    VLEN_BYTES_CODEC: _vlen(VLEN_BYTES_CODEC),
    VLEN_UTF8_CODEC: _vlen(VLEN_UTF8_CODEC),
    ZSTD_CODEC: _unchunked(_zstd()),
}
"""The strategy for each codec this package defines, keyed by its definition."""

__all__ = ["CODEC_STRATEGIES"]
