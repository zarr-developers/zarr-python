"""Types and definition of the `sharding_indexed` codec.

See https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html
"""

from collections.abc import Iterator, Mapping
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    Nested,
    without_defaults,
)
from zarr_metadata.v3._definition import (
    ArrayBytesCodecDefinition,
    Chunk,
    Lengths,
)
from zarr_metadata.v3._types.codec import (
    SHARDING_INDEX_LOCATION,
    SHARDING_INDEXED_CODEC_NAME,
    ShardingIndexedCodecConfiguration,
    ShardingIndexedCodecMetadata,
    ShardingIndexedCodecName,
    ShardingIndexedCodecObject,
    ShardingIndexLocation,
)
from zarr_metadata.v3._types.data_type import UINT64_DATA_TYPE_NAME
from zarr_metadata.v3.data_type.uint64 import UINT64_DATA_TYPE


def _chunk_rules(
    configuration: ShardingIndexedCodecConfiguration, nested: Nested, chunk: Chunk
) -> Iterator[ValidationProblem]:
    """Check `chunk_shape` against the axes and lengths of the input shard.

    `chunk_shape` must have one inner chunk length per axis of the shard. Each inner
    chunk length must divide every length the shard takes along its axis.
    "The length of the chunk_shape array must match the number of
    dimensions of the shard shape to which this sharding codec is applied,
    and the inner chunk shape along each dimension must evenly divide the
    size of the shard shape"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L131-L135).
    The shard is the chunk that the codec receives, after any earlier codecs have been
    applied. For example, a transposed shard is divided along its transposed axes.
    Nothing is checked when the shard's lengths are unknown.
    """
    chunk_shape = configuration["chunk_shape"]
    lengths = chunk.lengths
    if lengths is None:
        return
    if len(chunk_shape) != len(lengths):
        yield ValidationProblem(
            ("chunk_shape",),
            f"expected {len(lengths)} inner chunk lengths, one per axis of the chunk the codec "
            f"is handed, got {len(chunk_shape)}",
            "invalid_value",
        )
        return
    for axis, (inner, shard) in enumerate(zip(chunk_shape, lengths, strict=True)):
        undivided = [] if shard is None else [length for length in shard if length % inner != 0]
        if len(undivided) != 0:
            yield ValidationProblem(
                ("chunk_shape", axis),
                f"expected an inner chunk length that divides each length the shards take "
                f"along this axis, got {inner}, which does not divide {min(undivided)}",
                "invalid_value",
            )


_UINT64: Final = AcceptedDeclaration(
    json=UINT64_DATA_TYPE_NAME,
    name=UINT64_DATA_TYPE_NAME,
    definition=UINT64_DATA_TYPE,
    configuration={},
)
"""The data type of a shard index, `uint64`.

The spec fixes it, regardless of what the context holds.
"""


def _pipelines(
    configuration: ShardingIndexedCodecConfiguration, nested: Nested, chunk: Chunk
) -> Mapping[str, Chunk]:
    """Return the input chunk of each nested pipeline, `codecs` and `index_codecs`.

    The inner codecs receive an inner chunk, and the index codecs receive the shard
    index. An inner chunk is "a chunk within the shard". Its shape is `chunk_shape`,
    and its data type is the data type of the shard
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L168-L170).
    The index is "an array with 64-bit unsigned integers with a shape that
    matches the chunks per shard tuple with an appended dimension of size
    2"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L186-L187),
    where chunks per shard is "the element-wise division of the shard shape
    by the inner chunk shape"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L173-L174).
    The number of chunks per shard is unknown along an axis if the shard lengths there
    are unknown, or if the inner chunk length does not divide them. If the input shard
    has a different number of axes than `chunk_shape`, both pipelines receive chunks
    with unknown lengths. It is not known which of the two is wrong.
    """
    chunk_shape = configuration["chunk_shape"]
    lengths = chunk.lengths
    if lengths is not None and len(lengths) != len(chunk_shape):
        return {"codecs": Chunk(None, chunk.data_type), "index_codecs": Chunk(None, _UINT64)}
    inner = Chunk(tuple(frozenset({length}) for length in chunk_shape), chunk.data_type)
    index = Chunk((*_per_shard(chunk_shape, lengths), frozenset({2})), _UINT64)
    return {"codecs": inner, "index_codecs": index}


def _per_shard(chunk_shape: tuple[int, ...], lengths: Lengths | None) -> Lengths:
    """Return the number of inner chunks a shard holds along each axis.

    An entry is None where that number is unknown.
    """
    if lengths is None:
        return (None,) * len(chunk_shape)
    return tuple(
        None
        if shard is None or any(length % inner != 0 for length in shard)
        else frozenset(length // inner for length in shard)
        for inner, shard in zip(chunk_shape, lengths, strict=True)
    )


SHARDING_INDEXED_CODEC: Final = ArrayBytesCodecDefinition(
    name=SHARDING_INDEXED_CODEC_NAME,
    configuration=ShardingIndexedCodecConfiguration,
    canonical=without_defaults(index_location="end"),
    size="dynamic",
    chunk_rules=_chunk_rules,
    pipelines=_pipelines,
)
"""The definition of the `sharding_indexed` codec, an array -> bytes codec.

Its size is dynamic.

Its two pipelines, `codecs` and `index_codecs`, are nested declarations. Each codec
in them is read in the same context as the shard, and each pipeline is read as a
pipeline. `codecs` receives an inner chunk. `index_codecs` receives the shard
index, a `uint64` array with a trailing axis of length 2.

`chunk_shape` must have one inner chunk length per axis of the shard, the chunk
the codec encodes. Each inner chunk length must divide every length the shard
takes along its axis.

Canonical form omits an `index_location` of `end`. An absent `index_location`
describes the same codec: "If the parameter is not present, the value defaults to
`end`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/codecs/sharding-indexed/index.rst#L157-L161).
"""


__all__ = [
    "SHARDING_INDEXED_CODEC",
    "SHARDING_INDEXED_CODEC_NAME",
    "SHARDING_INDEX_LOCATION",
    "ShardingIndexLocation",
    "ShardingIndexedCodecConfiguration",
    "ShardingIndexedCodecMetadata",
    "ShardingIndexedCodecName",
    "ShardingIndexedCodecObject",
]
