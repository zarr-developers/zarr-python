"""Hypothesis strategies for each chunk grid this package defines.

For an array of a known shape, a grid is drawn to fit the shape. It has a chunk length
for each dimension, and rectilinear edges cover each dimension. A chunk length is never
zero ("Chunk sizes must be greater than zero",
https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-grids/regular-grid/index.rst#L40).
When no shape is known, what is drawn is what the grid's rules accept.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from hypothesis import strategies as st

from zarr_metadata.testing._strategy import MAX_RANK, ChunkGridStrategy
from zarr_metadata.v3.chunk_grid.rectilinear import (
    RECTILINEAR_CHUNK_GRID,
    RectilinearChunkGridConfiguration,
    RectilinearDimSpec,
)
from zarr_metadata.v3.chunk_grid.regular import REGULAR_CHUNK_GRID, RegularChunkGridConfiguration

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zarr_metadata.testing._strategy import Strategies
    from zarr_metadata.v3._definition import ChunkGridDefinition

_MAX_LENGTH: Final = 16
"""The upper bound on a drawn chunk length that the dimension does not bound.

It bounds a bare length along a dimension whose length is unknown or 0. It bounds every
rectilinear edge before the factor its edges share is applied.
"""

_MAX_CHUNK_LENGTH: Final = 2**63 - 1
"""The longest chunk length drawn, the largest value of a signed 64-bit size."""

_MAX_RUNS: Final = 5
"""The most runs of equal lengths drawn for a rectilinear dimension.

One more run is added when the drawn runs do not cover the dimension.
"""

_FEW_CHUNKS: Final = 4
"""The most chunks drawn for a short run."""

_MAX_WRITTEN_OUT: Final = 64
"""The most chunks in a run that is written out as one length for each chunk.

A longer run is always written as a `[size, count]` pair.
"""

_MAX_FACTOR: Final = 16
"""The largest factor drawn for all edges of a dimension to share."""

_MANY_CHUNKS: Final = 2**20
"""The most chunks drawn for a run along a dimension whose length is unknown or 0.

The array can grow into such a run when it is resized.
"""


def _length(extent: int | None) -> st.SearchStrategy[int]:
    """Return a strategy for a chunk length along a dimension of length `extent`.

    The length is at least 1. When `extent` is known and not 0, the length is at most
    twice `extent` and at most `_MAX_CHUNK_LENGTH`. Otherwise it is at most
    `_MAX_LENGTH`.
    """
    if extent is None or extent == 0:
        return st.integers(1, _MAX_LENGTH)
    return st.integers(1, min(2 * extent, _MAX_CHUNK_LENGTH))


def _regular(
    shape: tuple[int, ...] | None, _strategies: Strategies
) -> st.SearchStrategy[RegularChunkGridConfiguration]:
    """Return a strategy for a regular grid configuration.

    It has a chunk length for each dimension. When `shape` is None, the number of
    dimensions is drawn, up to `MAX_RANK`.
    """
    if shape is None:
        lengths = st.lists(_length(None), max_size=MAX_RANK).map(tuple)
    else:
        lengths = st.tuples(*(_length(extent) for extent in shape))
    return lengths.map(lambda chunk_shape: RegularChunkGridConfiguration(chunk_shape=chunk_shape))


def _count(extent: int | None, size: int) -> st.SearchStrategy[int]:
    """Return a strategy for the number of chunks of length `size` in a run.

    The number is at most `_FEW_CHUNKS`, or at most the number of chunks that cover
    `extent`. When `extent` is unknown or 0, the second bound is `_MANY_CHUNKS`.
    """
    many = _MANY_CHUNKS if extent is None or extent == 0 else max(extent // size, _FEW_CHUNKS)
    return st.integers(1, _FEW_CHUNKS) | st.integers(1, many)


def _spelled_run(draw: st.DrawFn, size: int, count: int) -> list[int | tuple[int, int]]:
    """Draw the spelling of a run of `count` chunks of length `size`.

    The run is one `(size, count)` pair, or `size` written `count` times. A run of more
    than `_MAX_WRITTEN_OUT` chunks is always a pair.
    """
    if count > _MAX_WRITTEN_OUT or draw(st.booleans()):
        return [(size, count)]
    return [size] * count


@st.composite
def _edges(draw: st.DrawFn, extent: int | None) -> tuple[int | tuple[int, int], ...]:
    """Draw edge lengths that cover a dimension of length `extent`, in runs.

    Each run is spelled by `_spelled_run`. Runs are drawn independently. Two runs of one
    size can sit side by side, and a pair can count one chunk. The canonical form merges
    such spellings. A run can be long, because a pair costs the same however many chunks
    it counts.

    All edges are multiples of one drawn factor, which is often greater than 1. A shard
    needs a shared factor to divide the edges into inner chunks longer than 1. When the
    drawn runs do not cover `extent`, one more edge is added. It is rounded up to the
    factor and can reach past the dimension.

    There is always at least one edge, even along a dimension of length 0. The spec
    allows no empty list, and a dimension with no chunks is written as a bare length.
    """
    factor = draw(st.just(1) | st.integers(2, _MAX_FACTOR))
    sizes = [
        factor * size
        for size in draw(st.lists(st.integers(1, _MAX_LENGTH), min_size=1, max_size=_MAX_RUNS))
    ]
    runs = [(size, draw(_count(extent, size))) for size in sizes]
    covered = sum(size * count for size, count in runs)
    if extent is not None and covered < extent:
        # Rounded up to the factor, so the last edge shares it, and past the dimension if need be.
        runs.append((-(-(extent - covered) // factor) * factor, 1))
    spelled: list[int | tuple[int, int]] = []
    for size, count in runs:
        spelled.extend(_spelled_run(draw, size, count))
    return tuple(spelled)


def _rectilinear_dimension(extent: int | None) -> st.SearchStrategy[RectilinearDimSpec]:
    """Return a strategy for one dimension of a rectilinear grid.

    It draws a bare length, which repeats until it covers the dimension, or edges that
    cover the dimension.
    """
    return _length(extent) | _edges(extent)


def _rectilinear(
    shape: tuple[int, ...] | None, _strategies: Strategies
) -> st.SearchStrategy[RectilinearChunkGridConfiguration]:
    """Return a strategy for an inline rectilinear grid configuration.

    `chunk_shapes` has one element for each dimension. When `shape` is None, the number
    of dimensions is drawn, up to `MAX_RANK`.
    """
    if shape is None:
        dimensions = st.lists(_rectilinear_dimension(None), max_size=MAX_RANK).map(tuple)
    else:
        dimensions = st.tuples(*(_rectilinear_dimension(extent) for extent in shape))
    return dimensions.map(
        lambda chunk_shapes: RectilinearChunkGridConfiguration(
            kind="inline", chunk_shapes=chunk_shapes
        )
    )


CHUNK_GRID_STRATEGIES: Final[Mapping[ChunkGridDefinition[Any], ChunkGridStrategy]] = {
    REGULAR_CHUNK_GRID: ChunkGridStrategy(configurations=_regular),
    RECTILINEAR_CHUNK_GRID: ChunkGridStrategy(configurations=_rectilinear),
}
"""The strategy for each chunk grid this package defines, keyed by its definition."""

__all__ = ["CHUNK_GRID_STRATEGIES"]
