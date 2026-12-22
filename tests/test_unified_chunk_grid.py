"""
Tests for the unified ChunkGrid design (POC).

Tests the core ChunkGrid with FixedDimension/VaryingDimension internals,
ChunkSpec, serialization round-trips, indexing with rectilinear grids,
and end-to-end array creation + read/write.
"""

from __future__ import annotations

import itertools
import json
import pickle
import re
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import zarr
from tests.test_metadata.conftest import minimal_metadata_dict_v3
from zarr.core.buffer import default_buffer_prototype
from zarr.core.chunk_grids import (
    ChunkGrid,
    ChunkSpec,
    FixedDimension,
    VaryingDimension,
    guess_chunks,
)
from zarr.core.common import RunLengthEdges, parse_rle
from zarr.core.dtype import UInt8
from zarr.core.metadata.v3 import (
    ArrayV3Metadata,
    RectilinearChunkGridMetadata,
    RectilinearChunkGridMetadataJSON,
    RegularChunkGridMetadata,
    parse_chunk_grid,
)
from zarr.errors import BoundsCheckError
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from zarr.core.common import ChunksLike


@pytest.fixture(autouse=True)
def _enable_rectilinear_chunks() -> Generator[None, None, None]:
    """Enable rectilinear chunks for all tests in this module."""
    with zarr.config.set({"array.rectilinear_chunks": True}):
        yield


def _edges(grid: ChunkGrid, dim: int) -> tuple[int, ...]:
    """Extract the per-chunk edge lengths for *dim* from a ChunkGrid."""
    d = grid._dimensions[dim]
    if isinstance(d, FixedDimension):
        return tuple(d.size for _ in range(d.nchunks))
    if isinstance(d, VaryingDimension):
        return tuple(d.edges.expand())
    raise TypeError(f"Unexpected dimension type: {type(d)}")


# ---------------------------------------------------------------------------
# Dimension index_to_chunk bounds tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "index", "match"),
    [
        (VaryingDimension([10, 20, 30], extent=60), 60, "out of bounds"),
        (VaryingDimension([10, 20, 30], extent=60), 100, "out of bounds"),
        (FixedDimension(size=10, extent=95), 95, "out of bounds"),
        (FixedDimension(size=10, extent=95), -1, "out of bounds"),
        (VaryingDimension([10, 20, 30], extent=60), -1, "out of bounds"),
    ],
    ids=[
        "varying-at-extent",
        "varying-past-extent",
        "fixed-at-extent",
        "fixed-negative",
        "varying-negative",
    ],
)
def test_dimension_index_to_chunk_bounds(
    dim: FixedDimension | VaryingDimension, index: int, match: str
) -> None:
    """Out-of-bounds or negative indices raise IndexError for both dimension types"""
    with pytest.raises(IndexError, match=match):
        dim.index_to_chunk(index)


@pytest.mark.parametrize(
    "dim",
    [
        FixedDimension(size=10, extent=95),
        VaryingDimension([10, 10, 20, 30], extent=70),
        VaryingDimension([10, 10, 20, 30], extent=45),
        VaryingDimension([10, 10, 20, 30], extent=15),
    ],
    ids=["fixed", "varying", "varying-clipped", "varying-trailing-edges"],
)
def test_dimension_chunk_span(dim: FixedDimension | VaryingDimension) -> None:
    """chunk_span is the offset and the full size of a chunk, and the grid gives the same
    region, clipped to the array extent, for every chunk that holds data"""
    grid = ChunkGrid(dimensions=(dim,))
    for i in range(dim.nchunks):
        assert dim.chunk_span(i) == (dim.chunk_offset(i), dim.chunk_size(i))
        spec = grid[i]
        assert spec is not None
        start = dim.chunk_offset(i)
        assert spec.slices == (slice(start, start + dim.data_size(i), 1),)
        assert spec.codec_shape == (dim.chunk_size(i),)


@pytest.mark.parametrize(
    "dim",
    [FixedDimension(size=100, extent=350), VaryingDimension([100] * 4, extent=350)],
    ids=["fixed", "varying"],
)
def test_chunk_grid_getitem_numpy_coordinate(dim: FixedDimension | VaryingDimension) -> None:
    """A coordinate of a NumPy integer type gives the chunk that the equal Python integer
    gives, though the region of that chunk does not fit the type"""
    spec = ChunkGrid(dimensions=(dim,))[(np.uint8(3),)]  # type: ignore[index]
    assert spec == ChunkSpec(slices=(slice(300, 350, 1),), codec_shape=(100,))


@pytest.mark.parametrize(
    ("dim", "index", "expected"),
    [
        (VaryingDimension([10, 20, 30], extent=60), 59, 2),
        (FixedDimension(size=10, extent=95), 94, 9),
    ],
    ids=["varying-last-valid", "fixed-last-valid"],
)
def test_dimension_index_to_chunk_last_valid(
    dim: FixedDimension | VaryingDimension, index: int, expected: int
) -> None:
    """Last valid index maps to the correct chunk for both dimension types"""
    assert dim.index_to_chunk(index) == expected


# ---------------------------------------------------------------------------
# Rectilinear feature flag tests
# ---------------------------------------------------------------------------


_RECTILINEAR_DOC = minimal_metadata_dict_v3(
    shape=(30, 50),
    chunk_grid={
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[10, 20], [25, 25]]},
    },
)


@pytest.mark.parametrize(
    "action",
    [
        lambda: ArrayV3Metadata.from_dict(dict(_RECTILINEAR_DOC)),  # type: ignore[arg-type]
        lambda: ArrayV3Metadata(
            shape=(30, 50),
            data_type=UInt8(),
            chunk_grid=RectilinearChunkGridMetadata(chunk_shapes=((10, 20), (25, 25))),
            chunk_key_encoding={"name": "default"},
            fill_value=0,
            codecs=[{"name": "bytes"}],
            attributes=None,
            dimension_names=None,
        ).to_buffer_dict(default_buffer_prototype()),
        lambda: zarr.create_array(MemoryStore(), shape=(30,), chunks=[[10, 20]], dtype="int32"),
    ],
    ids=["read", "store", "create_array"],
)
def test_rectilinear_feature_flag_blocked(action: Any) -> None:
    """Reading or storing an array metadata document that declares a rectilinear chunk
    grid raises ValueError when the feature flag is disabled."""
    with zarr.config.set({"array.rectilinear_chunks": False}):
        with pytest.raises(ValueError, match="experimental and disabled by default"):
            action()


def test_rectilinear_feature_flag_names_stored_array() -> None:
    """Opening a stored array whose document the flag refuses names the array."""
    store = MemoryStore()
    with zarr.config.set({"array.rectilinear_chunks": True}):
        zarr.create_array(store, name="r", shape=(30,), chunks=[[10, 20]], dtype="int32")
    with (
        zarr.config.set({"array.rectilinear_chunks": False}),
        pytest.raises(ValueError, match="experimental and disabled by default") as info,
    ):
        zarr.open_array(store, path="r")
    assert info.value.__notes__ == [f"Array {str(store) + '/r'!r}: nothing was read."]


def test_rectilinear_metadata_classes_not_gated() -> None:
    """The flag gates stored documents, not the chunk grid metadata classes."""
    with zarr.config.set({"array.rectilinear_chunks": False}):
        grid = RectilinearChunkGridMetadata(chunk_shapes=((10, 20), (25, 25)))
        assert grid.ndim == 2


# ---------------------------------------------------------------------------
# FixedDimension tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "size",
        "extent",
        "chunk_ix",
        "expected_nchunks",
        "expected_chunk_size",
        "expected_data_size",
        "expected_offset",
    ),
    [
        (10, 100, 0, 10, 10, 10, 0),
        (10, 100, 1, 10, 10, 10, 10),
        (10, 100, 9, 10, 10, 10, 90),
        (10, 95, 9, 10, 10, 5, 90),  # boundary chunk
        (10, 0, None, 0, None, None, None),  # zero-extent: no chunks, size still >= 1
    ],
    ids=["start", "middle", "end", "boundary", "zero-extent"],
)
def test_fixed_dimension(
    size: int,
    extent: int,
    chunk_ix: int | None,
    expected_nchunks: int,
    expected_chunk_size: int | None,
    expected_data_size: int | None,
    expected_offset: int | None,
) -> None:
    """FixedDimension properties match expected values for various chunk/extent combinations"""
    d = FixedDimension(size=size, extent=extent)
    assert d.nchunks == expected_nchunks
    if chunk_ix is not None:
        assert d.chunk_size(chunk_ix) == expected_chunk_size
        assert d.data_size(chunk_ix) == expected_data_size
        assert d.chunk_offset(chunk_ix) == expected_offset


@pytest.mark.parametrize(
    ("idx", "expected"),
    [(0, 0), (9, 0), (10, 1), (25, 2)],
)
def test_fixed_dimension_index_to_chunk(idx: int, expected: int) -> None:
    """FixedDimension.index_to_chunk maps element indices to correct chunk indices"""
    d = FixedDimension(size=10, extent=100)
    assert d.index_to_chunk(idx) == expected


def test_fixed_dimension_indices_to_chunks() -> None:
    """FixedDimension.indices_to_chunks vectorizes index-to-chunk mapping over an array"""
    d = FixedDimension(size=10, extent=100)
    indices = np.array([0, 5, 10, 15, 99])
    np.testing.assert_array_equal(d.indices_to_chunks(indices), [0, 0, 1, 1, 9])


@pytest.mark.parametrize(
    ("size", "extent", "match"),
    [
        (-1, 100, "size must be >= 1"),
        (0, 100, "size must be >= 1"),
        (0, 0, "size must be >= 1"),
        (10, -1, "extent must be >= 0"),
    ],
    ids=["negative-size", "zero-size", "zero-size-zero-extent", "negative-extent"],
)
def test_fixed_dimension_rejects_invalid(size: int, extent: int, match: str) -> None:
    """FixedDimension raises ValueError for a size below 1 or a negative extent."""
    with pytest.raises(ValueError, match=match):
        FixedDimension(size=size, extent=extent)


# ---------------------------------------------------------------------------
# VaryingDimension tests
# ---------------------------------------------------------------------------


def test_varying_dimension_construction() -> None:
    """VaryingDimension stores edges, nchunks, and extent correctly"""
    d = VaryingDimension([10, 20, 30], extent=60)
    assert tuple(d.edges.expand()) == (10, 20, 30)
    assert d.nchunks == 3
    assert d.extent == 60


@pytest.mark.parametrize(
    (
        "chunk_idx",
        "expected_offset",
        "expected_size",
        "expected_data",
        "expected_chunk_for_first_idx",
    ),
    [
        (0, 0, 10, 10, 0),
        (1, 10, 20, 20, 1),
        (2, 30, 30, 30, 2),
    ],
)
def test_varying_dimension(
    chunk_idx: int,
    expected_offset: int,
    expected_size: int,
    expected_data: int,
    expected_chunk_for_first_idx: int,
) -> None:
    """VaryingDimension chunk_offset, chunk_size, data_size, and index_to_chunk return correct values"""
    d = VaryingDimension([10, 20, 30], extent=60)
    assert d.chunk_offset(chunk_idx) == expected_offset
    assert d.chunk_size(chunk_idx) == expected_size
    assert d.data_size(chunk_idx) == expected_data
    assert d.index_to_chunk(expected_offset) == expected_chunk_for_first_idx


def test_varying_dimension_indices_to_chunks() -> None:
    """VaryingDimension.indices_to_chunks vectorizes index-to-chunk mapping over an array"""
    d = VaryingDimension([10, 20, 30], extent=60)
    indices = np.array([0, 9, 10, 29, 30, 59])
    np.testing.assert_array_equal(d.indices_to_chunks(indices), [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize(
    ("edges", "extent", "match"),
    [
        ([], 0, "must not be empty"),
        ([10, 0, 5], 15, "must be > 0"),
    ],
    ids=["empty", "zero-edge"],
)
def test_varying_dimension_rejects_invalid(edges: list[int], extent: int, match: str) -> None:
    """VaryingDimension raises ValueError for empty edges or zero-length edges"""
    with pytest.raises(ValueError, match=match):
        VaryingDimension(edges, extent=extent)


# ---------------------------------------------------------------------------
# ChunkSpec tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slices", "codec_shape", "expected_shape", "expected_boundary"),
    [
        ((slice(0, 10), slice(0, 20)), (10, 20), (10, 20), False),
        ((slice(90, 95), slice(0, 20)), (10, 20), (5, 20), True),
        ((slice(10, 10),), (0,), (0,), False),
        ((slice(0, 10), slice(0, 5)), (10, 10), (10, 5), True),
    ],
    ids=["basic", "boundary", "empty-slices", "multidim-boundary"],
)
def test_chunk_spec(
    slices: tuple[slice, ...],
    codec_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    expected_boundary: bool,
) -> None:
    """ChunkSpec reports correct shape and boundary status from slices and codec_shape"""
    spec = ChunkSpec(slices=slices, codec_shape=codec_shape)
    assert spec.shape == expected_shape
    assert spec.is_boundary == expected_boundary


# ---------------------------------------------------------------------------
# ChunkGrid construction tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("array_shape", "chunk_sizes", "expected_regular", "expected_ndim", "expected_chunk_shape"),
    [
        ((100, 200), (10, 20), True, 2, (10, 20)),
        ((), (), True, 0, ()),
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], False, 2, None),
        # explicit edge lists stay rectilinear even when uniform (gh-4272), including
        # uniform edges overhanging the extent after a shrinking resize
        ((30, 50), [[10, 10, 10], [25, 25]], False, 2, None),
        ((35,), [[10, 10, 10, 10]], False, 1, None),
    ],
    ids=["regular", "zero-dim", "rectilinear", "uniform-edges", "uniform-edges-overhang"],
)
def test_chunk_grid_construction(
    array_shape: tuple[int, ...],
    chunk_sizes: Any,
    expected_regular: bool,
    expected_ndim: int,
    expected_chunk_shape: tuple[int, ...] | None,
) -> None:
    """ChunkGrid.from_sizes produces grids with correct regularity, ndim, and chunk_shape"""
    g = ChunkGrid.from_sizes(array_shape, chunk_sizes)
    assert g.is_regular == expected_regular
    assert g.ndim == expected_ndim
    if expected_chunk_shape is not None:
        assert g.chunk_shape == expected_chunk_shape
    else:
        with pytest.raises(ValueError, match="only available for regular"):
            _ = g.chunk_shape


# ---------------------------------------------------------------------------
# ChunkGrid query tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "chunks", "expected_grid_shape"),
    [
        ((100, 200), (10, 20), (10, 10)),
        ((95, 200), (10, 20), (10, 10)),
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], (3, 4)),
    ],
    ids=["regular", "regular-boundary", "rectilinear"],
)
def test_chunk_grid_shape(
    shape: tuple[int, ...],
    chunks: Any,
    expected_grid_shape: tuple[int, ...],
) -> None:
    """ChunkGrid.grid_shape returns the expected number of chunks per dimension"""
    g = ChunkGrid.from_sizes(shape, chunks)
    assert g.grid_shape == expected_grid_shape


@pytest.mark.parametrize(
    (
        "array_shape",
        "chunk_sizes",
        "coords",
        "expected_shape",
        "expected_codec_shape",
        "expected_boundary",
    ),
    [
        # regular interior
        ((100, 200), (10, 20), (0, 0), (10, 20), (10, 20), False),
        # regular boundary
        ((95, 200), (10, 20), (9, 0), (5, 20), (10, 20), True),
        # rectilinear
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], (0, 0), (10, 25), (10, 25), False),
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], (1, 0), (20, 25), (20, 25), False),
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], (2, 3), (30, 25), (30, 25), False),
    ],
    ids=["regular", "regular-boundary", "rectilinear-0,0", "rectilinear-1,0", "rectilinear-2,3"],
)
def test_chunk_grid_getitem(
    array_shape: tuple[int, ...],
    chunk_sizes: Any,
    coords: tuple[int, ...],
    expected_shape: tuple[int, ...],
    expected_codec_shape: tuple[int, ...],
    expected_boundary: bool,
) -> None:
    """ChunkGrid.__getitem__ returns a ChunkSpec with correct shape, codec_shape, and boundary flag"""
    g = ChunkGrid.from_sizes(array_shape, chunk_sizes)
    spec = g[coords]
    assert spec is not None
    assert spec.shape == expected_shape
    assert spec.codec_shape == expected_codec_shape
    assert spec.is_boundary == expected_boundary


@pytest.mark.parametrize(
    ("array_shape", "chunk_sizes", "coords"),
    [
        ((100, 200), (10, 20), (99, 0)),
        ((60, 100), [[10, 20, 30], [25, 25, 25, 25]], (3, 0)),
    ],
    ids=["regular-oob", "rectilinear-oob"],
)
def test_chunk_grid_getitem_oob(
    array_shape: tuple[int, ...], chunk_sizes: Any, coords: tuple[int, ...]
) -> None:
    """Out-of-bounds chunk coordinates return None"""
    g = ChunkGrid.from_sizes(array_shape, chunk_sizes)
    assert g[coords] is None


def test_chunk_grid_getitem_slices() -> None:
    """ChunkSpec.slices reflect the correct start/stop for a rectilinear chunk"""
    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [25, 25, 25, 25]])
    spec = g[(1, 2)]
    assert spec is not None
    assert spec.slices == (slice(10, 30, 1), slice(50, 75, 1))


# -- all_chunk_coords tests --


@pytest.mark.parametrize(
    ("array_shape", "chunk_sizes", "origin", "selection_shape", "expected_coords"),
    [
        # rectilinear grid
        (
            (60, 100),
            [[10, 20, 30], [50, 50]],
            None,
            None,
            [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
        ),
        ((60, 100), [[10, 20, 30], [50, 50]], (1, 0), None, [(1, 0), (1, 1), (2, 0), (2, 1)]),
        ((60, 100), [[10, 20, 30], [50, 50]], None, (2, 1), [(0, 0), (1, 0)]),
        ((60, 100), [[10, 20, 30], [50, 50]], (1, 1), (2, 1), [(1, 1), (2, 1)]),
        # regular grid
        ((30, 40), (10, 20), (2, 1), None, [(2, 1)]),
        ((30, 40), (10, 20), None, (0, 0), []),
        ((60, 80), (20, 20), (0, 2), (3, 1), [(0, 2), (1, 2), (2, 2)]),
    ],
    ids=[
        "all",
        "with-origin",
        "with-sel-shape",
        "origin+sel",
        "last-chunk",
        "zero-sel",
        "single-dim",
    ],
)
def test_all_chunk_coords(
    array_shape: tuple[int, ...],
    chunk_sizes: Any,
    origin: tuple[int, ...] | None,
    selection_shape: tuple[int, ...] | None,
    expected_coords: list[tuple[int, ...]],
) -> None:
    """all_chunk_coords yields the expected coordinates with optional origin and selection_shape"""
    g = ChunkGrid.from_sizes(array_shape, chunk_sizes)
    kwargs: dict[str, Any] = {}
    if origin is not None:
        kwargs["origin"] = origin
    if selection_shape is not None:
        kwargs["selection_shape"] = selection_shape
    assert list(g.all_chunk_coords(**kwargs)) == expected_coords


def test_chunk_grid_get_nchunks() -> None:
    """get_nchunks returns the total number of chunks across all dimensions"""
    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    assert g.get_nchunks() == 6


def test_chunk_grid_iter() -> None:
    """Iterating a ChunkGrid yields the correct number of ChunkSpec objects"""
    g = ChunkGrid.from_sizes((30, 40), (10, 20))
    specs = list(g)
    assert len(specs) == 6
    assert all(isinstance(s, ChunkSpec) for s in specs)


# ---------------------------------------------------------------------------
# RLE tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rle_input", "edges", "rle_output"),
    [
        ([5], [5], [5]),
        ([[10, 3]], [10, 10, 10], [[10, 3]]),
        ([[10, 2], [20, 1]], [10, 10, 20], [[10, 2], 20]),
        ([[True, 2], [3, 1]], [1, 1, 3], [[1, 2], 3]),
        ([5, 5, [5, 2], 7], [5, 5, 5, 5, 7], [[5, 4], 7]),
        ([10, 20, 30], [10, 20, 30], [10, 20, 30]),
    ],
)
def test_parse_rle(rle_input: list[Any], edges: list[int], rle_output: list[Any]) -> None:
    """parse_rle reads the edges a mixed array of bare integers and RLE pairs declares, which
    are written back with every run of equal edges as one pair"""
    parsed = parse_rle(rle_input)
    assert list(parsed.expand()) == edges
    assert parsed == RunLengthEdges.from_edges(edges)
    assert repr(parsed.to_rle()) == repr(rle_output)


@pytest.mark.parametrize(
    ("rle_input", "match"),
    [
        ([0], "Chunk edge length must be >= 1"),
        ([-5], "Chunk edge length must be >= 1"),
        ([[0, 3]], "Chunk edge length must be >= 1"),
        ([[-10, 2]], "Chunk edge length must be >= 1"),
        ([[5, 0]], "RLE repeat count must be >= 1"),
        ([[5, -1]], "RLE repeat count must be >= 1"),
        ([[5, 2, 1]], r"RLE entries must be an integer or \[size, count\], got \[5, 2, 1\]"),
    ],
    ids=[
        "zero-edge",
        "negative-edge",
        "zero-rle-size",
        "negative-rle-size",
        "zero-rle-count",
        "negative-rle-count",
        "rle-entry-of-three",
    ],
)
def test_parse_rle_rejects_invalid(rle_input: list[Any], match: str) -> None:
    """parse_rle raises ValueError for zero/negative edge lengths or repeat counts"""
    with pytest.raises(ValueError, match=match):
        parse_rle(rle_input)


@pytest.mark.parametrize(
    ("rle_input", "match"),
    [
        ([10.5], "Chunk edge length must be an int, got 10.5"),
        ([10.0], "Chunk edge length must be an int, got 10.0"),
        ([[10.0, 3]], "Chunk edge length must be an int, got 10.0"),
        (["10"], "Chunk edge length must be an int, got '10'"),
        ([[10, 3.5]], "RLE repeat count must be an int, got 3.5"),
        ([[10, 3.0]], "RLE repeat count must be an int, got 3.0"),
        ([np.int64(10)], "Chunk edge length must be an int, got np.int64(10)"),
        ([[10, np.int64(3)]], "RLE repeat count must be an int, got np.int64(3)"),
    ],
    ids=[
        "fractional-edge",
        "float-edge",
        "float-rle-size",
        "string-edge",
        "fractional-count",
        "float-count",
        "numpy-int-edge",
        "numpy-int-count",
    ],
)
def test_parse_rle_rejects_non_int(rle_input: list[Any], match: str) -> None:
    """parse_rle reads `int`s (and `bool`s) only, not floats or NumPy integers."""
    with pytest.raises(TypeError, match=re.escape(match)):
        parse_rle(rle_input)


@pytest.mark.parametrize(
    ("rle_input", "match"),
    [
        ([0], "chunk edge length must be >= 1"),
        ([10.5], "chunk edge length must be an int,"),
        ([[5, 0]], "RLE repeat count must be >= 1"),
        ([[5, 2, 1]], r"RLE entries must be an integer or \[size, count\]"),
    ],
    ids=["zero-edge", "fractional-edge", "zero-rle-count", "rle-entry-of-three"],
)
def test_parse_rle_names_dimension(rle_input: list[Any], match: str) -> None:
    """Given the dimension `axis` the edges belong to, every error of parse_rle
    names it."""
    with pytest.raises((TypeError, ValueError), match=f"^Dimension 2: {match}"):
        parse_rle(rle_input, axis=2)


# ---------------------------------------------------------------------------
# RunLengthEdges tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "runs",
    [
        [(10, 1)],
        [(10, 3)],
        [(10, 2), (20, 1), (5, 4)],
        [(1, 1), (2, 1), (3, 1)],
        [(4, 2), (4, 3), (1, 1), (4, 1)],
    ],
    ids=["one-edge", "one-run", "mixed-runs", "no-repeats", "adjacent-equal-runs"],
)
def test_run_length_edges(runs: list[tuple[int, int]]) -> None:
    """RunLengthEdges answers for the edges it encodes: the edge count, each edge's size,
    the expansion, prefix sums and position lookups all agree with the expanded edges,
    adjacent runs of one size are merged, and it equals only a RunLengthEdges of the
    same edges, never the tuple of them"""
    expanded = tuple(size for size, count in runs for _ in range(count))
    offsets = (0, *itertools.accumulate(expanded))
    edges = RunLengthEdges(runs)

    assert edges != expanded
    assert edges == RunLengthEdges.from_edges(expanded)
    assert hash(edges) == hash(RunLengthEdges.from_edges(expanded))
    assert edges != RunLengthEdges.from_edges((*expanded, 1))
    assert pickle.loads(pickle.dumps(edges)) == edges
    assert all(a != b for (a, _), (b, _) in itertools.pairwise(edges.runs))
    assert edges.num_edges == len(expanded)
    assert edges.total == sum(expanded)
    assert tuple(edges.expand()) == expanded
    assert [edges.size_of(i) for i in range(len(expanded))] == list(expanded)
    assert tuple(edges.with_edge(7).expand()) == (*expanded, 7)
    assert [edges.offset_of(i) for i in range(len(expanded) + 1)] == list(offsets)
    assert [edges.span(i) for i in range(len(expanded))] == [*zip(offsets, expanded, strict=False)]
    # Positions run on past the end by more than any edge.
    positions = np.arange(-2, edges.total + 50, dtype=np.intp)
    expected_indices = np.searchsorted(offsets[1:], positions, side="right")
    assert [edges.index_at(p) for p in range(edges.total)] == expected_indices[2:-50].tolist()
    np.testing.assert_array_equal(edges.indices_at(positions), expected_indices)


@pytest.mark.parametrize(
    "runs",
    [[(True, 2), (3, True)], [(np.int64(1), np.int64(2)), (np.uint8(3), np.int32(1))]],
    ids=["bool", "numpy"],
)
def test_run_length_edges_holds_plain_ints(runs: list[tuple[int, int]]) -> None:
    """Sizes and counts of any integer type are held as `int`, so metadata built from them
    serializes to the same JSON as metadata built from `int`s"""
    edges = RunLengthEdges(runs)
    assert {type(value) for value in (*edges.sizes, *edges.counts)} == {int}
    grid = RectilinearChunkGridMetadata(chunk_shapes=(edges,)).to_dict()
    assert json.dumps(grid["configuration"]) == '{"kind": "inline", "chunk_shapes": [[[1, 2], 3]]}'


@pytest.mark.parametrize("run", [(5.0, 2), (5, 2.0)], ids=["size", "count"])
def test_run_length_edges_rejects_non_int(run: Any) -> None:
    """RunLengthEdges raises TypeError for a size or a count that is not an integer"""
    with pytest.raises(TypeError, match="'float' object cannot be interpreted as an integer"):
        RunLengthEdges([run])


def test_run_length_edges_rejects_count_below_one() -> None:
    """RunLengthEdges raises ValueError for a run of fewer than one edge"""
    with pytest.raises(ValueError, match="Run counts must be >= 1, got 0"):
        RunLengthEdges([(5, 0)])


def test_run_length_edges_indices_at_past_intp() -> None:
    """indices_at gives the same answers as index_at when edge sizes, the edge count and the
    edge sum are too large for a NumPy integer, if the first edge is not"""
    long_run = RunLengthEdges([(1, 5), (2**62, 1), (3, 2**64), (2**65, 2), (7, 1)])
    long_edge = RunLengthEdges([(1, 5), (2**65, 2)])
    for edges in (long_run, long_edge):
        positions = [0, 4, 5, 2**62 + 4, 2**62 + 5, 2**62 + 8, 2**63 - 1]
        np.testing.assert_array_equal(
            edges.indices_at(np.array(positions, dtype=np.int64)),
            [edges.index_at(position) for position in positions],
        )


@pytest.mark.parametrize("index", [3, -1])
def test_run_length_edges_size_of_out_of_range(index: int) -> None:
    """size_of raises IndexError for an index that is not an edge"""
    with pytest.raises(IndexError, match=f"Edge index {index} is out of range for 3 edges"):
        RunLengthEdges([(5, 3)]).size_of(index)


@pytest.mark.parametrize(
    "use",
    [len, iter, lambda edges: edges[0], lambda edges: 5 in edges],
    ids=["len", "iter", "getitem", "contains"],
)
def test_run_length_edges_is_not_a_sequence(use: Callable[[Any], object]) -> None:
    """RunLengthEdges has no length, iteration, indexing or membership test, so no caller
    visits every edge without asking for `expand`"""
    with pytest.raises(TypeError):
        use(RunLengthEdges([(5, 3)]))


@pytest.mark.parametrize("index", [4, -1])
def test_run_length_edges_offset_of_out_of_range(index: int) -> None:
    """offset_of raises IndexError for an index that is neither an edge nor the end"""
    with pytest.raises(IndexError, match=f"Edge index {index} is out of range for 3 edges"):
        RunLengthEdges([(5, 3)]).offset_of(index)


@pytest.mark.parametrize("index", [3, -1])
def test_run_length_edges_span_out_of_range(index: int) -> None:
    """span raises IndexError for an index that is not an edge"""
    with pytest.raises(IndexError, match=f"Edge index {index} is out of range for 3 edges"):
        RunLengthEdges([(5, 3)]).span(index)


@pytest.mark.parametrize("position", [15, -1])
def test_run_length_edges_index_at_out_of_range(position: int) -> None:
    """index_at raises IndexError for a position no edge covers"""
    with pytest.raises(IndexError, match=f"Position {position} is out of range"):
        RunLengthEdges([(5, 3)]).index_at(position)


# ---------------------------------------------------------------------------
# Grids with very many chunks per run
# ---------------------------------------------------------------------------

HUGE = 2**40
"""A repeat count no test could afford to expand: one entry per chunk would take
terabytes of memory."""


def test_varying_dimension_huge_runs() -> None:
    """A VaryingDimension of runs of 2**40 chunks is built, queried, resized and shown
    from its runs alone, with the values the expanded edges would give"""
    # chunks [0, HUGE) have size 3, chunk HUGE has size 7, chunks (HUGE, 2 * HUGE] size 2
    edge_sum = 3 * HUGE + 7 + 2 * HUGE
    dim = VaryingDimension(RunLengthEdges([(3, HUGE), (7, 1), (2, HUGE)]), extent=edge_sum - 3)

    assert dim.edges.num_edges == 2 * HUGE + 1
    assert dim.nchunks == 2 * HUGE
    assert dim.edges.sizes == (3, 7, 2)
    assert dim._size_repr == f"[[3, {HUGE}], 7, [2, {HUGE}]]"
    lookups = {
        0: 0,
        3 * HUGE - 1: HUGE - 1,
        3 * HUGE: HUGE,
        3 * HUGE + 6: HUGE,
        3 * HUGE + 7: HUGE + 1,
        edge_sum - 4: 2 * HUGE - 1,
    }
    for idx, chunk in lookups.items():
        assert dim.index_to_chunk(idx) == chunk
    np.testing.assert_array_equal(
        dim.indices_to_chunks(np.array(list(lookups), dtype=np.intp)), list(lookups.values())
    )
    assert [dim.chunk_offset(c) for c in (0, HUGE - 1, HUGE, HUGE + 1, 2 * HUGE)] == [
        0,
        3 * HUGE - 3,
        3 * HUGE,
        3 * HUGE + 7,
        edge_sum - 2,
    ]
    assert [dim.chunk_size(c) for c in (0, HUGE, HUGE + 1, 2 * HUGE)] == [3, 7, 2, 2]
    # the extent ends one element into the last chunk that holds data
    assert [dim.data_size(c) for c in (0, 2 * HUGE - 1, 2 * HUGE)] == [3, 1, 0]

    grown = dim.resize(edge_sum + 5)
    assert grown.edges.to_rle() == [[3, HUGE], 7, [2, HUGE], 5]
    assert dim.resize(10).edges == dim.edges
    assert VaryingDimension(dim.edges, extent=edge_sum).nchunks == 2 * HUGE + 1


def _store_rectilinear_array(
    shape: list[int], chunk_shapes: list[Any], codecs: list[dict[str, Any]]
) -> MemoryStore:
    """A store whose array `a` has the stored rectilinear chunk grid `chunk_shapes`."""
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "int8",
        "fill_value": 0,
        "chunk_grid": {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": chunk_shapes},
        },
        "chunk_key_encoding": {"name": "default"},
        "codecs": codecs,
        "attributes": {},
    }
    store = MemoryStore()
    buffer = default_buffer_prototype().buffer.from_bytes(json.dumps(document).encode())
    zarr.core.sync.sync(store.set("a/zarr.json", buffer))
    return store


@pytest.mark.parametrize(
    ("edge", "codecs"),
    [
        (1, [{"name": "bytes"}]),
        (
            4,
            [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2],
                        "codecs": [{"name": "bytes"}],
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"},
                        ],
                    },
                }
            ],
        ),
    ],
    ids=["unsharded", "sharded"],
)
def test_open_rectilinear_huge_repeat_count(edge: int, codecs: list[dict[str, Any]]) -> None:
    """An array whose stored rectilinear grid repeats one edge 2**40 times opens, reads,
    writes, grows and re-serializes at the cost of its run-length encoded metadata:
    expanding the edges would exhaust memory long before this test could pass"""
    extent = edge * HUGE
    store = _store_rectilinear_array([extent], [[[edge, HUGE]]], codecs)

    arr = zarr.open_array(store, path="a", mode="r+")

    assert arr.shape == (extent,)
    assert arr._chunk_grid.grid_shape == (HUGE,)
    assert arr.metadata.to_dict()["chunk_grid"] == {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": ([[edge, HUGE]],)},
    }
    assert f"[[{edge}, {HUGE}]]" in repr(arr._chunk_grid)
    np.testing.assert_array_equal(arr[extent - 3 :], [0, 0, 0])
    np.testing.assert_array_equal(arr[[0, extent // 2, extent - 1]], [0, 0, 0])
    arr[extent // 2 : extent // 2 + 2] = [1, 2]
    np.testing.assert_array_equal(arr[extent // 2 - 1 : extent // 2 + 3], [0, 1, 2, 0])

    arr.resize((extent + 8,))
    assert arr._chunk_grid.grid_shape == (HUGE + 1,)
    stored_buffer = zarr.core.sync.sync(store.get("a/zarr.json", default_buffer_prototype()))
    assert stored_buffer is not None
    stored = json.loads(stored_buffer.to_bytes())
    assert stored["chunk_grid"]["configuration"]["chunk_shapes"] == [[[edge, HUGE], 8]]
    # Shrinking the stored grid keeps the trailing edges. (`Array.resize` to a smaller
    # shape visits every chunk it drops, whatever the chunk grid, so it is not run here.)
    grid = arr.metadata.chunk_grid
    assert isinstance(grid, RectilinearChunkGridMetadata)
    assert grid.update_shape((extent + 8,), (8,)) == grid


@pytest.mark.parametrize("parameter", ["chunks", "shards"])
def test_create_array_from_stored_chunk_shapes(parameter: str) -> None:
    """The `chunk_shapes` of a stored rectilinear grid are a valid `chunks` or `shards`
    argument, and declare the same grid, without expanding the edges"""
    extent = 4 * HUGE + 6
    source = RectilinearChunkGridMetadata(chunk_shapes=(RunLengthEdges([(4, HUGE), (6, 1)]), 2))
    kwargs: dict[str, Any] = {"chunks": (2, 2)} if parameter == "shards" else {}
    kwargs[parameter] = source.chunk_shapes
    arr = zarr.create_array(MemoryStore(), shape=(extent, 4), dtype="int8", **kwargs)
    assert isinstance(arr.metadata, ArrayV3Metadata)
    assert arr.metadata.chunk_grid == source


def test_create_array_from_stored_chunk_shapes_zero_length() -> None:
    """Stored chunk edges are kept on a zero-length axis, as the chunks it grows into"""
    source = RectilinearChunkGridMetadata(chunk_shapes=(RunLengthEdges([(4, HUGE), (6, 1)]),))
    arr = zarr.create_array(MemoryStore(), shape=(0,), chunks=source.chunk_shapes, dtype="int8")
    assert isinstance(arr.metadata, ArrayV3Metadata)
    assert arr.metadata.chunk_grid == source


@pytest.mark.parametrize("extent", [4 * HUGE - 1, 4 * HUGE + 1])
def test_create_array_rejects_stored_chunk_shapes_of_other_extent(extent: int) -> None:
    """Run-length encoded edges that sum to more or less than the array extent raise a
    ValueError that shows them"""
    edges = RunLengthEdges([(4, HUGE)])
    with pytest.raises(ValueError, match=re.escape(f"Chunk sizes [[4, {HUGE}]] do not sum to")):
        zarr.create_array(MemoryStore(), shape=(extent,), chunks=(edges,), dtype="int8")


def test_run_length_edges_scalar_lookups_take_numpy_ints() -> None:
    """offset_of and index_at take a NumPy integer and give the Python integer they give for
    the equal Python integer, though the edges do not fit the NumPy type"""
    edges = RunLengthEdges([(300, 2), (2**62, 4)])
    for lookup in (edges.offset_of, edges.index_at):
        result = lookup(np.uint8(5))  # type: ignore[arg-type]
        assert type(result) is int
        assert result == lookup(5)


def test_rectilinear_metadata_rejects_invalid_run_length_edge() -> None:
    """RectilinearChunkGridMetadata rejects run-length encoded edges whose size is below
    1, naming the dimension"""
    with pytest.raises(ValueError, match="^Dimension 1: chunk edge length must be >= 1, got 0"):
        RectilinearChunkGridMetadata(chunk_shapes=(4, RunLengthEdges([(1, 1), (0, HUGE)])))


def test_rectilinear_metadata_rejects_empty_run_length_edges() -> None:
    """RectilinearChunkGridMetadata rejects run-length encoded edges with no runs"""
    with pytest.raises(ValueError, match="Dimension 0 has no chunk edges"):
        RectilinearChunkGridMetadata(chunk_shapes=(RunLengthEdges(),))


def test_varying_dimension_rejects_invalid_huge_run() -> None:
    """VaryingDimension reports a non-positive edge in a long run without writing out
    every edge"""
    with pytest.raises(ValueError, match=re.escape(f"got [[0, {HUGE}]]")):
        VaryingDimension(RunLengthEdges([(0, HUGE)]), extent=0)


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


def test_serialization_error_non_regular_chunk_shape() -> None:
    """Accessing chunk_shape on a non-regular grid raises ValueError."""
    grid = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [25, 25, 25, 25]])
    with pytest.raises(ValueError, match="only available for regular"):
        grid.chunk_shape  # noqa: B018


def test_serialization_error_zero_extent_rectilinear() -> None:
    """RectilinearChunkGridMetadata rejects empty edge tuples."""
    with pytest.raises(ValueError, match="has no chunk edges"):
        RectilinearChunkGridMetadata(chunk_shapes=((),))


def test_serialization_unknown_name_parse() -> None:
    """Parsing metadata with an unknown chunk grid name raises ValueError"""
    with pytest.raises(ValueError, match="Unknown chunk grid"):
        parse_chunk_grid({"name": "hexagonal", "configuration": {}})


def test_from_metadata_unknown_chunk_grid_type() -> None:
    """ChunkGrid.from_metadata raises TypeError for unrecognised chunk grid metadata."""
    from unittest.mock import MagicMock

    from zarr.core.metadata.v3 import ArrayV3Metadata

    mock_meta = MagicMock(spec=ArrayV3Metadata)
    mock_meta.chunk_grid = MagicMock()  # not Regular or Rectilinear
    with pytest.raises(TypeError, match="Unknown chunk grid metadata type"):
        ChunkGrid.from_metadata(mock_meta)


def test_from_sizes_rejects_empty_edge_list() -> None:
    """ChunkGrid.from_sizes raises ValueError when a dimension has an empty edge list."""
    with pytest.raises(ValueError, match="edges must not be empty"):
        ChunkGrid.from_sizes((10,), ([],))


# ---------------------------------------------------------------------------
# Spec compliance tests
# ---------------------------------------------------------------------------


def test_spec_kind_inline_required_on_deserialize() -> None:
    """Deserialization requires kind: 'inline'."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"chunk_shapes": [[10, 20], [15, 15]]},
    }
    with pytest.raises(ValueError, match="requires a 'kind' field"):
        parse_chunk_grid(data)


def test_spec_kind_unknown_rejected() -> None:
    """Unsupported rectilinear chunk grid kind raises ValueError on parse"""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "reference", "chunk_shapes": [[10, 20], [15, 15]]},
    }
    with pytest.raises(ValueError, match="Unsupported rectilinear chunk grid kind"):
        parse_chunk_grid(data)


def test_spec_integer_shorthand_per_dimension() -> None:
    """A bare integer in chunk_shapes means repeat until >= extent."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [4, [1, 2, 3]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((6, 6), meta.chunk_shapes)
    assert _edges(g, 0) == (4, 4)
    assert _edges(g, 1) == (1, 2, 3)


def test_spec_mixed_rle_and_bare_integers() -> None:
    """An array can mix bare integers and [value, count] RLE pairs."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[[1, 3], 3]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((6,), meta.chunk_shapes)
    assert _edges(g, 0) == (1, 1, 1, 3)


def test_spec_overflow_chunks_allowed() -> None:
    """Edge sum >= extent is valid (overflow chunks permitted)."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[4, 4, 4]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((6,), meta.chunk_shapes)
    assert _edges(g, 0) == (4, 4, 4)


def test_spec_example() -> None:
    """The full example from the spec README."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {
            "kind": "inline",
            "chunk_shapes": [
                4,
                [1, 2, 3],
                [[4, 2]],
                [[1, 3], 3],
                [4, 4, 4],
            ],
        },
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((6, 6, 6, 6, 6), meta.chunk_shapes)
    assert _edges(g, 0) == (4, 4)
    assert _edges(g, 1) == (1, 2, 3)
    assert _edges(g, 2) == (4, 4)
    assert _edges(g, 3) == (1, 1, 1, 3)
    assert _edges(g, 4) == (4, 4, 4)


# ---------------------------------------------------------------------------
# parse_chunk_grid validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chunk_shapes", "array_shape", "match"),
    [
        ([[10, 20, 30], [25, 25]], (100, 50), "extent 100 exceeds sum of edges 60"),
        ([[50, 50], [10, 20]], (100, 50), "extent 50 exceeds sum of edges 30"),
    ],
    ids=["first-dim-mismatch", "second-dim-mismatch"],
)
def test_parse_chunk_grid_rectilinear_extent_mismatch_raises(
    chunk_shapes: list[list[int]], array_shape: tuple[int, ...], match: str
) -> None:
    """Rectilinear grid raises ValueError when array extent exceeds sum of edges"""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": chunk_shapes},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    with pytest.raises(ValueError, match=match):
        ChunkGrid.from_sizes(array_shape, meta.chunk_shapes)


def test_parse_chunk_grid_rectilinear_extent_match_passes() -> None:
    """Rectilinear grid with matching extents parses and builds successfully"""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[10, 20, 30], [25, 25]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((60, 50), meta.chunk_shapes)
    assert g.grid_shape == (3, 2)


def test_parse_chunk_grid_rectilinear_ndim_mismatch_raises() -> None:
    """Mismatched ndim between array shape and chunk_sizes raises ValueError"""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[10, 20], [25, 25]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    with pytest.raises(ValueError, match="3 dimensions but chunk_sizes has 2"):
        ChunkGrid.from_sizes((30, 50, 100), meta.chunk_shapes)


def test_parse_chunk_grid_rectilinear_rle_extent_validated() -> None:
    """RLE-encoded edges are expanded before validation."""
    data: dict[str, Any] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[[10, 5]], [[25, 2]]]},
    }
    meta = parse_chunk_grid(data)
    assert isinstance(meta, RectilinearChunkGridMetadata)
    g = ChunkGrid.from_sizes((50, 50), meta.chunk_shapes)
    assert g.grid_shape == (5, 2)
    with pytest.raises(ValueError, match="extent 100 exceeds sum of edges 50"):
        ChunkGrid.from_sizes((100, 50), meta.chunk_shapes)


# ---------------------------------------------------------------------------
# Rectilinear indexing tests
# ---------------------------------------------------------------------------


def test_basic_indexer_rectilinear() -> None:
    """BasicIndexer produces correct projections for a full-slice rectilinear selection"""
    from zarr.core.indexing import BasicIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = BasicIndexer(
        selection=(slice(None), slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 6

    p0 = projections[0]
    assert p0.chunk_coords == (0, 0)
    assert p0.chunk_selection == (slice(0, 10, 1), slice(0, 50, 1))

    p1 = projections[2]
    assert p1.chunk_coords == (1, 0)
    assert p1.chunk_selection == (slice(0, 20, 1), slice(0, 50, 1))


def test_basic_indexer_int_selection() -> None:
    """BasicIndexer with integer selection maps to the correct chunk and local offset"""
    from zarr.core.indexing import BasicIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = BasicIndexer(
        selection=(15, slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 2
    assert projections[0].chunk_coords == (1, 0)
    assert projections[0].chunk_selection == (5, slice(0, 50, 1))


def test_basic_indexer_slice_subset() -> None:
    """BasicIndexer with partial slices spans the expected chunk dimensions"""
    from zarr.core.indexing import BasicIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = BasicIndexer(
        selection=(slice(5, 35), slice(0, 50)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    chunk_coords_dim0 = sorted({p.chunk_coords[0] for p in projections})
    assert chunk_coords_dim0 == [0, 1, 2]


def test_orthogonal_indexer_rectilinear() -> None:
    """OrthogonalIndexer produces the expected number of projections for a rectilinear grid"""
    from zarr.core.indexing import OrthogonalIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = OrthogonalIndexer(
        selection=(slice(None), slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 6


def test_oob_block_raises_bounds_check_error() -> None:
    """Out-of-bounds block index should raise BoundsCheckError, not IndexError."""
    store = MemoryStore()
    a = zarr.create_array(store, shape=(30,), chunks=[[10, 20]], dtype="int32")
    with pytest.raises(BoundsCheckError):
        a.get_block_selection((2,))


# ---------------------------------------------------------------------------
# End-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "chunks", "expected_regular"),
    [
        ((100, 200), (10, 20), True),
        ((60, 100), [[10, 20, 30], [50, 50]], False),
    ],
    ids=["regular", "rectilinear"],
)
def test_e2e_create_array(
    tmp_path: Path, shape: tuple[int, ...], chunks: Any, expected_regular: bool
) -> None:
    """End-to-end array creation sets correct regularity and ndim on chunk_grid"""
    arr = zarr.create_array(
        store=tmp_path / "arr.zarr",
        shape=shape,
        chunks=chunks,
        dtype="float32",
    )
    assert ChunkGrid.from_metadata(arr.metadata).is_regular == expected_regular
    assert ChunkGrid.from_metadata(arr.metadata).ndim == len(shape)


@pytest.mark.parametrize(
    ("shape", "chunks", "grid_type_name", "grid_name"),
    [
        ((100, 200), (10, 20), "RegularChunkGridMetadata", "regular"),
        ((60, 100), [[10, 20, 30], [50, 50]], "RectilinearChunkGridMetadata", "rectilinear"),
    ],
    ids=["regular", "rectilinear"],
)
def test_e2e_chunk_grid_serializes(
    tmp_path: Path, shape: tuple[int, ...], chunks: Any, grid_type_name: str, grid_name: str
) -> None:
    """Array metadata serializes chunk_grid with the correct type and name"""
    from zarr.core.metadata.v3 import (
        ArrayV3Metadata,
        RectilinearChunkGridMetadata,
        RegularChunkGridMetadata,
    )

    grid_type = (
        RegularChunkGridMetadata
        if grid_type_name == "RegularChunkGridMetadata"
        else RectilinearChunkGridMetadata
    )
    arr = zarr.create_array(
        store=tmp_path / "arr.zarr",
        shape=shape,
        chunks=chunks,
        dtype="float32",
    )
    assert isinstance(arr.metadata, ArrayV3Metadata)
    assert isinstance(arr.metadata.chunk_grid, grid_type)
    d = arr.metadata.to_dict()
    chunk_grid_dict = d["chunk_grid"]
    assert isinstance(chunk_grid_dict, dict)
    assert chunk_grid_dict["name"] == grid_name


def test_e2e_chunk_grid_name_roundtrip_preserves_rectilinear(tmp_path: Path) -> None:
    """A rectilinear grid with uniform edges stays 'rectilinear' through to_dict/from_dict."""
    from zarr.core.metadata.v3 import ArrayV3Metadata, RectilinearChunkGridMetadata

    meta_dict: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "chunk_grid": {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": [[[50, 2]], [[25, 4]]]},
        },
        "chunk_key_encoding": {"name": "default"},
        "data_type": "float32",
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    }
    meta = ArrayV3Metadata.from_dict(meta_dict)
    assert isinstance(meta.chunk_grid, RectilinearChunkGridMetadata)
    d = meta.to_dict()
    chunk_grid_dict = d["chunk_grid"]
    assert isinstance(chunk_grid_dict, dict)
    assert chunk_grid_dict["name"] == "rectilinear"


def test_e2e_chunk_grid_name_regular_from_dict(tmp_path: Path) -> None:
    """A 'regular' chunk grid name is preserved through from_dict."""
    from zarr.core.metadata.v3 import ArrayV3Metadata, RegularChunkGridMetadata

    meta_dict: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [50, 25]},
        },
        "chunk_key_encoding": {"name": "default"},
        "data_type": "float32",
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    }
    meta = ArrayV3Metadata.from_dict(meta_dict)
    assert isinstance(meta.chunk_grid, RegularChunkGridMetadata)
    d = meta.to_dict()
    chunk_grid_dict = d["chunk_grid"]
    assert isinstance(chunk_grid_dict, dict)
    assert chunk_grid_dict["name"] == "regular"


# ---------------------------------------------------------------------------
# Input syntax determines grid kind (gh-4272)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "chunks", "expected_type"),
    [
        # scalar specs (including numpy integers and the -1 sentinel) produce a regular grid
        ((30,), (10,), RegularChunkGridMetadata),
        ((30,), 10, RegularChunkGridMetadata),
        ((30,), (np.int64(10),), RegularChunkGridMetadata),
        ((30,), -1, RegularChunkGridMetadata),
        # explicit per-chunk lists stay rectilinear even when the sizes are uniform
        ((30,), [[10, 10, 10]], RectilinearChunkGridMetadata),
        # ... or uniform with a short tail (the append-oriented time-series layout of gh-4272)
        ((168 * 13 + 24,), [[168] * 13 + [24]], RectilinearChunkGridMetadata),
        # genuinely varying edges are rectilinear too
        ((60,), [[10, 20, 30]], RectilinearChunkGridMetadata),
    ],
    ids=[
        "scalar-tuple",
        "scalar-int",
        "scalar-numpy-int",
        "full-span-sentinel",
        "explicit-uniform",
        "explicit-uniform-short-tail",
        "explicit-varying",
    ],
)
def test_chunk_grid_kind_follows_input_syntax(
    tmp_path: Path, shape: tuple[int, ...], chunks: Any, expected_type: type
) -> None:
    """The stored grid kind is decided by the input syntax, not the chunk sizes:
    scalar specs produce a regular grid, while explicit per-chunk lists produce
    a rectilinear grid even when the sizes happen to describe a regular one
    (gh-4272)."""
    from zarr.core.metadata.v3 import ArrayV3Metadata

    arr = zarr.create_array(store=tmp_path / "arr.zarr", shape=shape, chunks=chunks, dtype="int32")
    assert isinstance(arr.metadata, ArrayV3Metadata)
    assert isinstance(arr.metadata.chunk_grid, expected_type)


def test_mixed_scalar_and_list_dims_keep_shorthand(tmp_path: Path) -> None:
    """In a mixed spec, a scalar dimension serializes as the bare-int step-size
    shorthand while an explicit list keeps its per-chunk edges."""
    from zarr.core.metadata.v3 import ArrayV3Metadata

    arr = zarr.create_array(
        store=tmp_path / "arr.zarr", shape=(30, 100), chunks=(5, [10, 20, 70]), dtype="int32"
    )
    assert isinstance(arr.metadata, ArrayV3Metadata)
    grid = arr.metadata.chunk_grid
    assert isinstance(grid, RectilinearChunkGridMetadata)
    assert grid == RectilinearChunkGridMetadata(chunk_shapes=(5, (10, 20, 70)))


# The chunk/shard spec matrix for `from_array` round-trip tests. Every kind of
# spec `create_array` accepts should appear here, so that any change to how
# specs are normalized or stored is automatically checked against the "keep"
# path of `from_array` as well.
FROM_ARRAY_KEEP_CASES = [
    pytest.param((30, 40), (10, 20), None, None, id="regular"),
    pytest.param((40, 40), (5, 10), (10, 20), None, id="regular-sharded"),
    pytest.param((60, 100), [[10, 20, 30], [50, 50]], None, None, id="rectilinear"),
    pytest.param((9, 30), (3, [10, 20]), None, None, id="rectilinear-mixed-bare-int"),
    pytest.param((3,), [[3]], None, None, id="rectilinear-uniform-list"),
    pytest.param((100,), (10,), [[50, 50]], None, id="rectilinear-sharded"),
    # A shrinking resize legally leaves trailing edges beyond the extent in the
    # stored grid; the "keep" path must preserve them verbatim rather than
    # re-validating the stored grid as if it were a user-supplied spec.
    pytest.param((25,), [[5, 10, 10]], None, (18,), id="rectilinear-shrunk"),
    pytest.param((100,), (10,), [[50, 50]], (80,), id="rectilinear-sharded-shrunk"),
]


@pytest.mark.parametrize("write_data", [True, False])
@pytest.mark.parametrize(("shape", "chunks", "shards", "resize_to"), FROM_ARRAY_KEEP_CASES)
def test_from_array_keep_roundtrips_chunk_grid(
    shape: tuple[int, ...],
    chunks: Any,
    shards: Any,
    resize_to: tuple[int, ...] | None,
    write_data: bool,
) -> None:
    """For every chunk/shard spec accepted by `create_array` — including grids
    later shrunk by `resize`, whose stored edges legally overhang the extent —
    `from_array` with the default "keep" parameters reproduces the source's
    stored chunk grid and codecs exactly: the grid kind is preserved (gh-4272),
    uniform dimensions keep their bare-int shorthand instead of being expanded
    per chunk, and sharding survives — including under a rectilinear shard
    grid. `.info` is defined for every kind of source, and the default data
    copy works for every kind of grid."""
    from zarr.core.metadata.v3 import ArrayV3Metadata

    src = zarr.create_array(
        MemoryStore(), shape=shape, chunks=chunks, shards=shards, dtype="uint16"
    )
    src[:] = np.arange(np.prod(shape), dtype="uint16").reshape(shape)
    assert src.info is not None
    if resize_to is None:
        # The array is fully written, so every chunk is initialized, whatever
        # the grid kind and sharding layout. (After a shrink the count reflects
        # declared chunk sizes, which overhang the extent, so it is only
        # asserted for the unresized cases.)
        assert src.nchunks_initialized == src.nchunks
    else:
        src.resize(resize_to)
    dst = zarr.from_array(MemoryStore(), data=src, name="0", write_data=write_data)
    assert isinstance(src.metadata, ArrayV3Metadata)
    assert isinstance(dst.metadata, ArrayV3Metadata)
    assert dst.metadata.chunk_grid == src.metadata.chunk_grid
    assert dst.metadata.codecs == src.metadata.codecs
    if write_data:
        np.testing.assert_array_equal(dst[:], src[:])


def test_info_reports_variable_shard_shape_for_rectilinear_shard_grid() -> None:
    """A sharded array whose shard grid is rectilinear has no uniform shard
    shape. `.info` must still present it as sharded — shard shape rendered as
    `<variable>`, and the initialized count labeled as shards, not chunks."""
    arr = zarr.create_array(
        MemoryStore(), shape=(100,), chunks=(10,), shards=[[50, 50]], dtype="int32"
    )
    arr[:] = 1
    assert "Shard shape        : <variable>" in repr(arr.info)
    info = arr.info_complete()
    assert "Shards Initialized : 2" in repr(info)
    assert arr.nchunks_initialized == 10


def test_nchunks_initialized_counts_per_shard_for_rectilinear_shard_grid() -> None:
    """With a rectilinear shard grid the chunk count per shard varies, so the
    initialized-chunk count is summed per stored shard rather than derived
    from a uniform multiplier."""
    arr = zarr.create_array(
        MemoryStore(), shape=(90,), chunks=(10,), shards=[[60, 30]], dtype="int32"
    )
    assert arr.nchunks_initialized == 0
    arr[60:90] = 1  # initializes only the second shard, which holds 3 chunks
    assert arr.nchunks_initialized == 3
    arr[0:10] = 1  # initializes the first shard, which holds 6 chunks
    assert arr.nchunks_initialized == 9


def test_nchunks_initialized_regular_sharded_multiply_matches_per_shard_sum() -> None:
    """For a regular shard grid the count comes from an O(1) multiply
    (initialized shards x chunks per shard); it must agree with summing each
    initialized shard's chunk count individually, as done for rectilinear
    shard grids."""
    arr = zarr.create_array(MemoryStore(), shape=(100,), chunks=(5,), shards=(20,), dtype="int32")
    arr[0:20] = 1
    arr[40:60] = 1  # two initialized shards, four chunks each
    assert arr._nshards_initialized == 2
    assert arr.nchunks_initialized == 2 * 4
    arr[:] = 1
    assert arr.nchunks_initialized == arr.nchunks == 20


def test_iter_shard_regions_bounds_check() -> None:
    """An out-of-bounds selection fails loudly and consistently across the two
    sibling shard-iteration APIs — these regions are the safe concurrent-write
    partitions, so a miscomputed selection must not silently shrink."""
    arr = zarr.create_array(MemoryStore(), shape=(30,), chunks=(10,), dtype="uint8")
    with pytest.raises(IndexError, match="Invalid selection shape"):
        list(arr._iter_shard_keys(origin=(1,), selection_shape=(5,)))
    with pytest.raises(IndexError, match="Invalid selection shape"):
        list(arr._iter_shard_regions(origin=(1,), selection_shape=(5,)))


@pytest.mark.parametrize(
    ("shape", "chunks"),
    [
        ((30, 100), (5, [10, 20, 70])),
        ((100, 30), ([10, 20, 70], 5)),
        # uniform edges are still rectilinear, whether given as lists or as
        # stored metadata (gh-4272)
        ((30, 100), ([10, 10, 10], 50)),
        # (metadata is built lazily: constructing it needs the rectilinear flag)
        ((30, 100), partial(RectilinearChunkGridMetadata, chunk_shapes=((10, 10, 10), 50))),
    ],
    ids=["int-first", "list-first", "uniform-list", "uniform-metadata"],
)
def test_rectilinear_chunks_gates(
    shape: tuple[int, ...], chunks: ChunksLike | Callable[[], ChunksLike]
) -> None:
    """The v2 and chunks+shards gates recognize every rectilinear spec as
    rectilinear, regardless of which dimension carries the sequence and
    whether its edges happen to be uniform."""
    chunks = chunks() if callable(chunks) else chunks
    with pytest.raises(ValueError, match="Rectilinear chunks with sharding is not supported"):
        zarr.create_array(MemoryStore(), shape=shape, chunks=chunks, shards=(10, 10), dtype="uint8")
    with pytest.raises(ValueError, match="Zarr format 2 does not support rectilinear chunk grids"):
        zarr.create_array(MemoryStore(), shape=shape, chunks=chunks, zarr_format=2, dtype="uint8")
    with pytest.raises(ValueError, match="Zarr format 2 does not support rectilinear chunk grids"):
        zarr.create(store=MemoryStore(), shape=shape, chunks=chunks, zarr_format=2, dtype="uint8")


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (None, None),
        (0, None),
        ((), None),
        ([], None),
        (False, None),
        (np.int64(0), None),
        (np.False_, None),
        (np.array(0), None),
        (np.array(False), None),
        (np.array([0]), None),
        (np.array([]), None),
        (np.array(7), (7, 7)),
        (np.array([5, 3]), (5, 3)),
    ],
    ids=repr,
)
def test_legacy_create_v2_chunks(
    chunks: ChunksLike | None, expected: tuple[int, ...] | None
) -> None:
    """The legacy `zarr.create` Zarr format 2 path reads a falsy `chunks` as not given
    and chunks automatically (`expected` is `None`). It never tests the truth value of a
    numpy array with more than one element, which has none: that array is the chunk
    shape."""
    shape = (2**12, 2**12)
    arr = zarr.create(store=MemoryStore(), shape=shape, chunks=chunks, dtype="int32", zarr_format=2)
    assert arr.chunks == (expected or guess_chunks(shape, 4).chunk_shape)
    assert all(type(c) is int for c in arr.chunks)


def test_legacy_create_v2_chunks_all_zero_array_raises() -> None:
    """A numpy `chunks` array with more than one element is given even when every element
    is 0, so the legacy Zarr format 2 path rejects its 0 sizes instead of chunking
    automatically."""
    chunks = np.array([0, 0])
    with pytest.raises(ValueError, match="Chunk size must be positive or -1, got 0"):
        zarr.create(
            store=MemoryStore(), shape=(2**12, 2**12), chunks=chunks, dtype="int32", zarr_format=2
        )


def test_from_array_keep_preserves_all_bare_int_rectilinear_grid() -> None:
    """A rectilinear grid using the bare-int shorthand on every dimension can
    only arrive from externally written metadata — `create_array` never
    produces one — and behaves identically to a regular grid. The "keep" path
    stores the source grid verbatim, so even this grid keeps its kind."""
    import json

    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.metadata.v3 import ArrayV3Metadata
    from zarr.core.sync import sync

    meta = ArrayV3Metadata.from_dict(
        {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [90, 40],
            "chunk_grid": {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [30, 20]},
            },
            "chunk_key_encoding": {"name": "default"},
            "data_type": "int32",
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        }
    )
    store = MemoryStore()
    buf = default_buffer_prototype().buffer.from_bytes(json.dumps(meta.to_dict()).encode())
    sync(store.set("a/zarr.json", buf))
    src = zarr.open_array(store, path="a")
    dst = zarr.from_array(MemoryStore(), data=src, name="0", write_data=False)
    assert isinstance(dst.metadata, ArrayV3Metadata)
    assert dst.metadata.chunk_grid == meta.chunk_grid


def test_chunks_raises_for_nonsharded_rectilinear_grid() -> None:
    """`.chunks` has no uniform value for a non-sharded rectilinear grid."""
    arr = zarr.create_array(MemoryStore(), shape=(30,), chunks=[[10, 20]], dtype="int32")
    with pytest.raises(NotImplementedError, match="regular chunk grids"):
        _ = arr.chunks


def test_shards_raises_for_rectilinear_shard_grid() -> None:
    """`.shards` has no uniform value when the shard grid is rectilinear."""
    arr = zarr.create_array(
        MemoryStore(), shape=(100,), chunks=(10,), shards=[[50, 50]], dtype="int32"
    )
    with pytest.raises(NotImplementedError, match="regular chunk grids"):
        _ = arr.shards


def test_from_array_keep_is_o1_in_chunk_count() -> None:
    """`chunks="keep"` passes uniform dimensions through as bare-int shorthand
    rather than expanding one entry per chunk, so copying array metadata is
    O(ndim), not O(nchunks): this completes instantly despite ~2**60 chunks
    along the first dimension (and would hang if the shorthand were expanded)."""
    src = zarr.create_array(MemoryStore(), shape=(2**62, 30), chunks=(3, [10, 20]), dtype="uint8")
    dst = zarr.from_array(MemoryStore(), data=src, name="0", write_data=False)
    grid = dst.metadata.chunk_grid
    assert isinstance(grid, RectilinearChunkGridMetadata)
    assert grid == RectilinearChunkGridMetadata(chunk_shapes=(3, (10, 20)))


@pytest.mark.parametrize(
    "rect_chunks",
    [[[10, 10, 10]], partial(RectilinearChunkGridMetadata, chunk_shapes=((10, 10, 10),))],
    ids=["list", "metadata"],
)
def test_resize_uniform_rectilinear_appends_edge(
    rect_chunks: ChunksLike | Callable[[], ChunksLike],
) -> None:
    """Growing an explicitly rectilinear array whose edges look regular appends
    a new edge chunk, while the same sizes declared as a scalar extend the
    uniform pattern instead (gh-4272), so an append-only workload writing the
    grown region touches exactly one new chunk."""
    from zarr.core.metadata.v3 import ArrayV3Metadata

    rect_chunks = rect_chunks() if callable(rect_chunks) else rect_chunks
    rect_store: dict[str, Any] = {}
    rect = zarr.create_array(store=rect_store, shape=(30,), chunks=rect_chunks, dtype="int32")
    assert isinstance(rect.metadata.chunk_grid, RectilinearChunkGridMetadata)
    rect.resize((45,))
    assert isinstance(rect.metadata, ArrayV3Metadata)
    rect_grid = rect.metadata.chunk_grid
    assert isinstance(rect_grid, RectilinearChunkGridMetadata)
    assert rect_grid == RectilinearChunkGridMetadata(chunk_shapes=((10, 10, 10, 15),))
    assert rect.nchunks == 4
    # the appended region is exactly the new edge chunk
    rect[30:45] = 1
    assert sorted(k for k in rect_store if k.startswith("c/")) == ["c/3"]

    reg_store: dict[str, Any] = {}
    reg = zarr.create_array(store=reg_store, shape=(30,), chunks=(10,), dtype="int32")
    reg.resize((45,))
    assert isinstance(reg.metadata, ArrayV3Metadata)
    reg_grid = reg.metadata.chunk_grid
    assert isinstance(reg_grid, RegularChunkGridMetadata)
    assert reg_grid.chunk_shape == (10,)
    assert reg.nchunks == 5
    # the same write straddles two chunks of the extended uniform pattern
    reg[30:45] = 1
    assert sorted(k for k in reg_store if k.startswith("c/")) == ["c/3", "c/4"]


# ---------------------------------------------------------------------------
# Sharding compatibility tests
# ---------------------------------------------------------------------------


def test_sharding_accepts_rectilinear_outer_grid() -> None:
    """ShardingCodec.validate should not reject rectilinear outer grids."""
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.dtype import Float32
    from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

    codec = ShardingCodec(chunk_shape=(5, 5))
    grid_meta = RectilinearChunkGridMetadata(chunk_shapes=((10, 20, 30), (50, 50)))

    codec.validate(
        shape=(60, 100),
        dtype=Float32(),
        chunk_grid=grid_meta,
    )


def test_sharding_rejects_non_divisible_rectilinear() -> None:
    """Rectilinear shard sizes not divisible by inner chunk_shape should raise."""
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.dtype import Float32
    from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

    codec = ShardingCodec(chunk_shape=(5, 5))
    grid_meta = RectilinearChunkGridMetadata(chunk_shapes=((10, 20, 17), (50, 50)))

    with pytest.raises(ValueError, match="divisible"):
        codec.validate(
            shape=(47, 100),
            dtype=Float32(),
            chunk_grid=grid_meta,
        )


def test_sharding_accepts_divisible_rectilinear() -> None:
    """Rectilinear shard sizes all divisible by inner chunk_shape should pass."""
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.dtype import Float32
    from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

    codec = ShardingCodec(chunk_shape=(5, 5))
    grid_meta = RectilinearChunkGridMetadata(chunk_shapes=((10, 20, 30), (50, 50)))

    codec.validate(
        shape=(60, 100),
        dtype=Float32(),
        chunk_grid=grid_meta,
    )


def test_sharding_rejects_non_divisible_among_repeated_edges() -> None:
    """Shard validation catches a non-divisible edge even among many repeated valid ones."""
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.dtype import Float32
    from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

    # edges (10, 10, 7) — 7 is not divisible by 5
    codec = ShardingCodec(chunk_shape=(5,))
    grid_meta = RectilinearChunkGridMetadata(chunk_shapes=((10, 10, 7),))
    with pytest.raises(ValueError, match="divisible"):
        codec.validate(shape=(27,), dtype=Float32(), chunk_grid=grid_meta)


def test_sharding_accepts_all_repeated_divisible_edges() -> None:
    """Shard validation passes when all distinct edges are divisible by inner chunk size."""
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.dtype import Float32
    from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

    # edges (10, 10, 20, 10) — unique values {10, 20}, both divisible by 5
    codec = ShardingCodec(chunk_shape=(5,))
    grid_meta = RectilinearChunkGridMetadata(chunk_shapes=((10, 10, 20, 10),))
    codec.validate(shape=(50,), dtype=Float32(), chunk_grid=grid_meta)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_edge_case_chunk_grid_boundary_getitem() -> None:
    """ChunkGrid with boundary FixedDimension via direct construction."""
    g = ChunkGrid(dimensions=(FixedDimension(10, 95), FixedDimension(20, 40)))
    spec = g[(9, 1)]
    assert spec is not None
    assert spec.shape == (5, 20)
    assert spec.codec_shape == (10, 20)
    assert spec.is_boundary


def test_edge_case_chunk_grid_boundary_iter() -> None:
    """Iterating a boundary grid yields correct boundary ChunkSpecs."""
    g = ChunkGrid(dimensions=(FixedDimension(10, 25),))
    specs = list(g)
    assert len(specs) == 3
    assert specs[0].shape == (10,)
    assert specs[1].shape == (10,)
    assert specs[2].shape == (5,)
    assert specs[2].is_boundary
    assert not specs[0].is_boundary


def test_edge_case_chunk_grid_boundary_shape() -> None:
    """shape property with boundary extent."""
    g = ChunkGrid(dimensions=(FixedDimension(10, 95),))
    assert g.grid_shape == (10,)


# -- Zero-size and zero-extent --


@pytest.mark.parametrize("size", [1, 10], ids=["size-1", "size-10"])
def test_fixed_dimension_zero_extent(size: int) -> None:
    """A zero-length axis has zero chunks and behaves like an empty grid."""
    d = FixedDimension(size=size, extent=0)
    assert d.nchunks == 0
    assert d.data_size(0) == 0
    assert d.resize(0) == d
    assert d.resize(3) == FixedDimension(size=size, extent=3)
    empty = np.array([], dtype=np.intp)
    np.testing.assert_array_equal(d.indices_to_chunks(empty), empty)
    with pytest.raises(IndexError):
        d.index_to_chunk(0)
    g = ChunkGrid(dimensions=(d,))
    assert g[0] is None
    assert list(g) == []


# -- 0-d grid --


def test_0d_grid_getitem() -> None:
    """0-d grid has exactly one chunk at coords ()."""
    g = ChunkGrid.from_sizes((), ())
    spec = g[()]
    assert spec is not None
    assert spec.shape == ()
    assert spec.codec_shape == ()
    assert not spec.is_boundary


def test_0d_grid_iter() -> None:
    """0-d grid iteration yields a single ChunkSpec."""
    g = ChunkGrid.from_sizes((), ())
    specs = list(g)
    assert len(specs) == 1


def test_0d_grid_all_chunk_coords() -> None:
    """0-d grid has one chunk coord: the empty tuple."""
    g = ChunkGrid.from_sizes((), ())
    coords = list(g.all_chunk_coords())
    assert coords == [()]


def test_0d_grid_nchunks() -> None:
    """0-d grid reports exactly one chunk"""
    g = ChunkGrid.from_sizes((), ())
    assert g.get_nchunks() == 1


# -- parse_chunk_grid edge cases --


def test_parse_chunk_grid_preserves_varying_extent() -> None:
    """parse_chunk_grid does not overwrite VaryingDimension extent."""
    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    assert isinstance(g._dimensions[0], VaryingDimension)
    assert g._dimensions[0].extent == 60

    g2 = ChunkGrid(
        dimensions=tuple(dim.resize(ext) for dim, ext in zip(g._dimensions, (60, 100), strict=True))
    )
    assert isinstance(g2._dimensions[0], VaryingDimension)
    assert g2._dimensions[0].extent == 60


def test_parse_chunk_grid_rebinds_fixed_extent() -> None:
    """parse_chunk_grid updates FixedDimension extent from array shape."""
    g = ChunkGrid.from_sizes((100, 200), (10, 20))
    assert g._dimensions[0].extent == 100

    g2 = ChunkGrid(
        dimensions=tuple(dim.resize(ext) for dim, ext in zip(g._dimensions, (50, 100), strict=True))
    )
    assert isinstance(g2._dimensions[0], FixedDimension)
    assert g2._dimensions[0].extent == 50
    assert g2.grid_shape == (5, 5)


# -- ChunkGrid.__getitem__ validation --


def test_getitem_int_1d_regular() -> None:
    """Integer indexing works for 1-d regular grids."""
    g = ChunkGrid.from_sizes((100,), (10,))
    spec = g[0]
    assert spec is not None
    assert spec.shape == (10,)
    assert spec.slices == (slice(0, 10, 1),)
    spec = g[9]
    assert spec is not None
    assert spec.shape == (10,)


def test_getitem_int_1d_rectilinear() -> None:
    """Integer indexing works for 1-d rectilinear grids."""
    g = ChunkGrid.from_sizes((100,), [[20, 30, 50]])
    spec = g[0]
    assert spec is not None
    assert spec.shape == (20,)
    spec = g[1]
    assert spec is not None
    assert spec.shape == (30,)
    spec = g[2]
    assert spec is not None
    assert spec.shape == (50,)


@pytest.mark.parametrize(
    ("shape", "chunks", "match"),
    [
        ((), (), "Expected 0 coordinate.*got 1"),
        ((100, 200), (10, 20), "Expected 2 coordinate.*got 1"),
    ],
    ids=["0d", "2d"],
)
def test_getitem_int_ndim_mismatch_raises(
    shape: tuple[int, ...], chunks: tuple[int, ...], match: str
) -> None:
    """Integer indexing on a multi-dim or 0-d grid raises ValueError for ndim mismatch"""
    g = ChunkGrid.from_sizes(shape, chunks)
    with pytest.raises(ValueError, match=match):
        g[0]


@pytest.mark.parametrize(
    "index",
    [(10,), (99,), (-1,)],
    ids=["oob-10", "oob-99", "negative"],
)
def test_getitem_oob_returns_none(index: tuple[int, ...]) -> None:
    """Out-of-bounds or negative chunk indices return None"""
    g = ChunkGrid.from_sizes((100,), (10,))
    assert g[index] is None


# -- Rectilinear with zero-nchunks FixedDimension --


def test_zero_nchunks_fixed_dim_in_rectilinear() -> None:
    """A rectilinear grid with a 0-extent FixedDimension still has valid size."""
    g = ChunkGrid(
        dimensions=(
            VaryingDimension([10, 20], extent=30),
            FixedDimension(size=10, extent=0),
        )
    )
    assert g.grid_shape == (2, 0)


# -- VaryingDimension data_size --


def test_varying_dim_data_size_equals_chunk_size() -> None:
    """For VaryingDimension, data_size == chunk_size (no padding)."""
    d = VaryingDimension([10, 20, 5], extent=35)
    for i in range(3):
        assert d.data_size(i) == d.chunk_size(i)


# ---------------------------------------------------------------------------
# OrthogonalIndexer rectilinear tests
# ---------------------------------------------------------------------------


def test_orthogonal_int_array_selection_rectilinear() -> None:
    """Integer array selection with rectilinear grid must produce correct
    chunk-local selections."""
    from zarr.core.indexing import OrthogonalIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = OrthogonalIndexer(
        selection=(np.array([5, 15, 35]), slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    chunk_coords = [p.chunk_coords for p in projections]
    assert chunk_coords == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]


def test_orthogonal_bool_array_selection_rectilinear() -> None:
    """Boolean array selection with rectilinear grid produces correct chunk projections."""
    from zarr.core.indexing import OrthogonalIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    mask = np.zeros(60, dtype=bool)
    mask[5] = True
    mask[15] = True
    mask[35] = True
    indexer = OrthogonalIndexer(
        selection=(mask, slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 6
    chunk_coords = [p.chunk_coords for p in projections]
    assert (0, 0) in chunk_coords
    assert (1, 0) in chunk_coords
    assert (2, 0) in chunk_coords
    assert (0, 1) in chunk_coords
    assert (1, 1) in chunk_coords
    assert (2, 1) in chunk_coords


def test_orthogonal_advanced_indexing_produces_correct_projections() -> None:
    """Verify OrthogonalIndexer produces correct chunk projections
    for advanced indexing with VaryingDimension."""
    from zarr.core.indexing import OrthogonalIndexer

    g = ChunkGrid.from_sizes((60, 100), [[10, 20, 30], [50, 50]])
    indexer = OrthogonalIndexer(
        selection=(np.array([5, 15]), slice(None)),
        shape=(60, 100),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 4
    coords = [p.chunk_coords for p in projections]
    assert (0, 0) in coords
    assert (0, 1) in coords
    assert (1, 0) in coords
    assert (1, 1) in coords


# ---------------------------------------------------------------------------
# Full pipeline rectilinear tests (helpers)
# ---------------------------------------------------------------------------


def _make_1d(tmp_path: Path) -> tuple[zarr.Array[Any], np.ndarray[Any, Any]]:
    a = np.arange(30, dtype="int32")
    z = zarr.create_array(
        store=tmp_path / "arr1d.zarr",
        shape=(30,),
        chunks=[[5, 10, 15]],
        dtype="int32",
    )
    z[:] = a
    return z, a


def _make_2d(tmp_path: Path) -> tuple[zarr.Array[Any], np.ndarray[Any, Any]]:
    a = np.arange(6000, dtype="int32").reshape(60, 100)
    z = zarr.create_array(
        store=tmp_path / "arr2d.zarr",
        shape=(60, 100),
        chunks=[[10, 20, 30], [25, 25, 25, 25]],
        dtype="int32",
    )
    z[:] = a
    return z, a


# --- Basic selection ---


def test_pipeline_basic_selection_1d(tmp_path: Path) -> None:
    """1D rectilinear basic selections match numpy for ints, slices, and full-array reads"""
    z, a = _make_1d(tmp_path)
    sels: list[Any] = [0, 4, 5, 14, 15, 29, -1, slice(None), slice(3, 18), slice(0, 0)]
    for sel in sels:
        np.testing.assert_array_equal(z[sel], a[sel], err_msg=f"sel={sel}")


def test_pipeline_basic_selection_1d_strided(tmp_path: Path) -> None:
    """1D rectilinear strided slice selections match numpy"""
    z, a = _make_1d(tmp_path)
    for sel in [slice(None, None, 2), slice(1, 25, 3), slice(0, 30, 7)]:
        np.testing.assert_array_equal(z[sel], a[sel], err_msg=f"sel={sel}")


def test_pipeline_basic_selection_2d(tmp_path: Path) -> None:
    """2D rectilinear basic selections match numpy across chunk boundaries"""
    z, a = _make_2d(tmp_path)
    selections: list[Any] = [
        42,
        -1,
        (9, 24),
        (10, 25),
        (30, 50),
        (59, 99),
        slice(None),
        (slice(5, 35), slice(20, 80)),
        (slice(0, 10), slice(0, 25)),
        (slice(10, 10), slice(None)),
        (slice(None, None, 3), slice(None, None, 7)),
    ]
    for sel in selections:
        np.testing.assert_array_equal(z[sel], a[sel], err_msg=f"sel={sel}")


# --- Orthogonal selection ---


def test_pipeline_orthogonal_selection_1d_bool(tmp_path: Path) -> None:
    """1D boolean orthogonal indexing on rectilinear arrays matches numpy"""
    z, a = _make_1d(tmp_path)
    ix = np.zeros(30, dtype=bool)
    ix[[0, 4, 5, 14, 15, 29]] = True
    np.testing.assert_array_equal(z.oindex[ix], a[ix])


def test_pipeline_orthogonal_selection_1d_int(tmp_path: Path) -> None:
    """1D integer and negative-index orthogonal selection on rectilinear arrays matches numpy"""
    z, a = _make_1d(tmp_path)
    ix = np.array([0, 4, 5, 14, 15, 29])
    np.testing.assert_array_equal(z.oindex[ix], a[ix])
    ix_neg = np.array([0, -1, -15, -25])
    np.testing.assert_array_equal(z.oindex[ix_neg], a[ix_neg])


def test_pipeline_orthogonal_selection_2d_bool(tmp_path: Path) -> None:
    """2D boolean orthogonal selection on rectilinear arrays matches numpy"""
    z, a = _make_2d(tmp_path)
    ix0 = np.zeros(60, dtype=bool)
    ix0[[0, 9, 10, 29, 30, 59]] = True
    ix1 = np.zeros(100, dtype=bool)
    ix1[[0, 24, 25, 49, 50, 99]] = True
    np.testing.assert_array_equal(z.oindex[ix0, ix1], a[np.ix_(ix0, ix1)])


def test_pipeline_orthogonal_selection_2d_int(tmp_path: Path) -> None:
    """2D integer orthogonal selection on rectilinear arrays matches numpy"""
    z, a = _make_2d(tmp_path)
    ix0 = np.array([0, 9, 10, 29, 30, 59])
    ix1 = np.array([0, 24, 25, 49, 50, 99])
    np.testing.assert_array_equal(z.oindex[ix0, ix1], a[np.ix_(ix0, ix1)])


def test_pipeline_orthogonal_selection_2d_mixed(tmp_path: Path) -> None:
    """2D mixed int-array and slice orthogonal selection on rectilinear arrays matches numpy"""
    z, a = _make_2d(tmp_path)
    ix = np.array([0, 9, 10, 29, 30, 59])
    np.testing.assert_array_equal(z.oindex[ix, slice(25, 75)], a[np.ix_(ix, np.arange(25, 75))])
    np.testing.assert_array_equal(
        z.oindex[slice(10, 30), ix[:4]], a[np.ix_(np.arange(10, 30), ix[:4])]
    )


# --- Coordinate (vindex) selection ---


def test_pipeline_coordinate_selection_1d(tmp_path: Path) -> None:
    """1D coordinate (vindex) selection on rectilinear arrays matches numpy"""
    z, a = _make_1d(tmp_path)
    ix = np.array([0, 4, 5, 14, 15, 29])
    np.testing.assert_array_equal(z.vindex[ix], a[ix])


def test_pipeline_coordinate_selection_2d(tmp_path: Path) -> None:
    """2D coordinate (vindex) selection on rectilinear arrays matches numpy"""
    z, a = _make_2d(tmp_path)
    r = np.array([0, 9, 10, 29, 30, 59])
    c = np.array([0, 24, 25, 49, 50, 99])
    np.testing.assert_array_equal(z.vindex[r, c], a[r, c])


def test_pipeline_coordinate_selection_2d_bool_mask(tmp_path: Path) -> None:
    """2D boolean mask vindex selection on rectilinear arrays matches numpy"""
    z, a = _make_2d(tmp_path)
    mask = a > 3000
    np.testing.assert_array_equal(z.vindex[mask], a[mask])


# --- Block selection ---


def test_pipeline_block_selection_1d(tmp_path: Path) -> None:
    """1D block selection on rectilinear arrays returns correct chunk data"""
    z, a = _make_1d(tmp_path)
    np.testing.assert_array_equal(z.blocks[0], a[0:5])
    np.testing.assert_array_equal(z.blocks[1], a[5:15])
    np.testing.assert_array_equal(z.blocks[2], a[15:30])
    np.testing.assert_array_equal(z.blocks[-1], a[15:30])
    np.testing.assert_array_equal(z.blocks[0:2], a[0:15])
    np.testing.assert_array_equal(z.blocks[1:3], a[5:30])
    np.testing.assert_array_equal(z.blocks[:], a[:])


def test_pipeline_block_selection_2d(tmp_path: Path) -> None:
    """2D block selection on rectilinear arrays returns correct chunk data"""
    z, a = _make_2d(tmp_path)
    np.testing.assert_array_equal(z.blocks[0, 0], a[0:10, 0:25])
    np.testing.assert_array_equal(z.blocks[1, 2], a[10:30, 50:75])
    np.testing.assert_array_equal(z.blocks[2, 3], a[30:60, 75:100])
    np.testing.assert_array_equal(z.blocks[-1, -1], a[30:60, 75:100])
    np.testing.assert_array_equal(z.blocks[0:2, 1:3], a[0:30, 25:75])
    np.testing.assert_array_equal(z.blocks[:, :], a[:, :])


def test_pipeline_set_block_selection_1d(tmp_path: Path) -> None:
    """Writing via 1D block selection on rectilinear arrays persists correctly"""
    z, a = _make_1d(tmp_path)
    val = np.full(10, -1, dtype="int32")
    z.blocks[1] = val
    a[5:15] = val
    np.testing.assert_array_equal(z[:], a)


def test_pipeline_set_block_selection_2d(tmp_path: Path) -> None:
    """Writing via 2D block selection on rectilinear arrays persists correctly"""
    z, a = _make_2d(tmp_path)
    val = np.full((30, 50), -99, dtype="int32")
    z.blocks[0:2, 1:3] = val
    a[0:30, 25:75] = val
    np.testing.assert_array_equal(z[:], a)


def test_pipeline_block_selection_slice_stop_at_nchunks(tmp_path: Path) -> None:
    """Block slice with stop == nchunks exercises the dim_len fallback."""
    z, a = _make_1d(tmp_path)
    np.testing.assert_array_equal(z.blocks[1:3], a[5:30])
    np.testing.assert_array_equal(z.blocks[0:10], a[:])


def test_pipeline_block_selection_slice_stop_at_nchunks_2d(tmp_path: Path) -> None:
    """Same fallback test for 2D rectilinear arrays."""
    z, a = _make_2d(tmp_path)
    np.testing.assert_array_equal(z.blocks[2:3, 3:4], a[30:60, 75:100])
    np.testing.assert_array_equal(z.blocks[0:99, 0:99], a[:, :])


# --- Set coordinate selection ---


def test_pipeline_set_coordinate_selection_1d(tmp_path: Path) -> None:
    """Writing via 1D coordinate selection on rectilinear arrays persists correctly"""
    z, a = _make_1d(tmp_path)
    ix = np.array([0, 4, 5, 14, 15, 29])
    val = np.full(len(ix), -7, dtype="int32")
    z.vindex[ix] = val
    a[ix] = val
    np.testing.assert_array_equal(z[:], a)


def test_pipeline_set_coordinate_selection_2d(tmp_path: Path) -> None:
    """Writing via 2D coordinate selection on rectilinear arrays persists correctly"""
    z, a = _make_2d(tmp_path)
    r = np.array([0, 9, 10, 29, 30, 59])
    c = np.array([0, 24, 25, 49, 50, 99])
    val = np.full(len(r), -42, dtype="int32")
    z.vindex[r, c] = val
    a[r, c] = val
    np.testing.assert_array_equal(z[:], a)


# --- Set selection ---


def test_pipeline_set_basic_selection(tmp_path: Path) -> None:
    """Writing via basic slice selection on rectilinear arrays persists correctly"""
    z, a = _make_2d(tmp_path)
    new_data = np.full((20, 50), -1, dtype="int32")
    z[5:25, 10:60] = new_data
    a[5:25, 10:60] = new_data
    np.testing.assert_array_equal(z[:], a)


def test_pipeline_set_orthogonal_selection(tmp_path: Path) -> None:
    """Writing via orthogonal selection on rectilinear arrays persists correctly"""
    z, a = _make_2d(tmp_path)
    rows = np.array([0, 10, 30])
    cols = np.array([0, 25, 50, 75])
    val = np.full((3, 4), -99, dtype="int32")
    z.oindex[rows, cols] = val
    a[np.ix_(rows, cols)] = val
    np.testing.assert_array_equal(z[:], a)


# --- Higher dimensions ---


def test_pipeline_3d_array(tmp_path: Path) -> None:
    """3D rectilinear array write and read-back match numpy"""
    shape = (12, 20, 15)
    chunk_shapes = [[4, 8], [5, 5, 10], [5, 10]]
    a = np.arange(int(np.prod(shape)), dtype="int32").reshape(shape)
    z = zarr.create_array(
        store=tmp_path / "arr3d.zarr",
        shape=shape,
        chunks=chunk_shapes,
        dtype="int32",
    )
    z[:] = a
    np.testing.assert_array_equal(z[:], a)
    np.testing.assert_array_equal(z[2:10, 3:18, 4:14], a[2:10, 3:18, 4:14])


def test_pipeline_1d_single_chunk(tmp_path: Path) -> None:
    """Single-chunk rectilinear array write and read-back match numpy"""
    a = np.arange(20, dtype="int32")
    z = zarr.create_array(
        store=tmp_path / "arr1c.zarr",
        shape=(20,),
        chunks=[[20]],
        dtype="int32",
    )
    z[:] = a
    np.testing.assert_array_equal(z[:], a)


# --- Persistence roundtrip ---


def test_pipeline_persistence_roundtrip(tmp_path: Path) -> None:
    """Rectilinear array survives close and reopen with correct data"""
    _, a = _make_2d(tmp_path)
    z2 = zarr.open_array(store=tmp_path / "arr2d.zarr", mode="r")
    assert not ChunkGrid.from_metadata(z2.metadata).is_regular
    np.testing.assert_array_equal(z2[:], a)


# --- Highly irregular chunks ---


def test_pipeline_highly_irregular_chunks(tmp_path: Path) -> None:
    """Highly irregular chunk sizes produce correct write and partial-read results"""
    shape = (100, 100)
    chunk_shapes = [[5, 10, 15, 20, 50], [100]]
    a = np.arange(10000, dtype="int32").reshape(shape)
    z = zarr.create_array(
        store=tmp_path / "irreg.zarr",
        shape=shape,
        chunks=chunk_shapes,
        dtype="int32",
    )
    z[:] = a
    np.testing.assert_array_equal(z[:], a)
    np.testing.assert_array_equal(z[3:97, 10:90], a[3:97, 10:90])


# --- API validation ---


def test_pipeline_v2_rejects_rectilinear(tmp_path: Path) -> None:
    """Creating a rectilinear array with zarr_format=2 raises ValueError"""
    with pytest.raises(ValueError, match="Zarr format 2"):
        zarr.create_array(
            store=tmp_path / "v2.zarr",
            shape=(30,),
            chunks=[[10, 20]],
            dtype="int32",
            zarr_format=2,
        )


def test_pipeline_sharding_rejects_rectilinear_chunks_with_shards(tmp_path: Path) -> None:
    """Rectilinear chunks (inner) with sharding is not supported."""
    with pytest.raises(ValueError, match="Rectilinear chunks with sharding"):
        zarr.create_array(
            store=tmp_path / "shard.zarr",
            shape=(60, 100),
            chunks=[[10, 20, 30], [25, 25, 25, 25]],
            shards=(30, 50),
            dtype="int32",
        )


def test_pipeline_rectilinear_shards_roundtrip(tmp_path: Path) -> None:
    """Rectilinear shards with uniform inner chunks: full write/read roundtrip."""
    data = np.arange(120 * 100, dtype="int32").reshape(120, 100)
    arr = zarr.create_array(
        store=tmp_path / "rect_shards.zarr",
        shape=(120, 100),
        chunks=(10, 10),
        shards=[[60, 40, 20], [50, 50]],
        dtype="int32",
    )
    arr[:] = data
    result = arr[:]
    np.testing.assert_array_equal(result, data)


def test_pipeline_rectilinear_shards_partial_read(tmp_path: Path) -> None:
    """Partial reads across rectilinear shard boundaries."""
    data = np.arange(120 * 100, dtype="float64").reshape(120, 100)
    arr = zarr.create_array(
        store=tmp_path / "rect_shards.zarr",
        shape=(120, 100),
        chunks=(10, 10),
        shards=[[60, 40, 20], [50, 50]],
        dtype="float64",
    )
    arr[:] = data
    result = arr[50:70, 40:60]
    np.testing.assert_array_equal(result, data[50:70, 40:60])


def test_pipeline_rectilinear_shards_validates_divisibility(tmp_path: Path) -> None:
    """Inner chunk_shape must divide every shard's dimensions."""
    with pytest.raises(ValueError, match="divisible"):
        zarr.create_array(
            store=tmp_path / "bad.zarr",
            shape=(120, 100),
            chunks=(10, 10),
            shards=[[60, 45, 15], [50, 50]],
            dtype="int32",
        )


def test_pipeline_nchunks(tmp_path: Path) -> None:
    """Rectilinear array reports the correct total number of chunks"""
    z, _ = _make_2d(tmp_path)
    assert ChunkGrid.from_metadata(z.metadata).get_nchunks() == 12


def test_pipeline_parse_chunk_grid_regular_from_dict() -> None:
    """parse_chunk_grid constructs a regular grid from a metadata dict."""
    d: dict[str, Any] = {"name": "regular", "configuration": {"chunk_shape": [10, 20]}}
    meta = parse_chunk_grid(d)
    assert isinstance(meta, RegularChunkGridMetadata)
    g = ChunkGrid.from_sizes((100, 200), tuple(meta.chunk_shape))
    assert g.is_regular
    assert g.chunk_shape == (10, 20)
    assert g.grid_shape == (10, 10)
    assert g.get_nchunks() == 100


# ---------------------------------------------------------------------------
# VaryingDimension boundary tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("edges", "extent", "chunk_idx", "expected_data_size"),
    [
        ([10, 20, 30], 50, 0, 10),
        ([10, 20, 30], 50, 1, 20),
        ([10, 20, 30], 50, 2, 20),
        ([10, 20, 30], 60, 2, 30),
        ([10, 20, 30], 31, 0, 10),
        ([10, 20, 30], 31, 1, 20),
        ([10, 20, 30], 31, 2, 1),
    ],
    ids=[
        "interior-0",
        "interior-1",
        "boundary-clipped",
        "exact-no-clip",
        "single-element-boundary-0",
        "single-element-boundary-1",
        "single-element-boundary-2",
    ],
)
def test_varying_dimension_boundary_data_size(
    edges: list[int], extent: int, chunk_idx: int, expected_data_size: int
) -> None:
    """VaryingDimension.data_size clips correctly at boundary chunks"""
    d = VaryingDimension(edges, extent=extent)
    assert d.data_size(chunk_idx) == expected_data_size


def test_varying_dimension_boundary_extent_parameter() -> None:
    """VaryingDimension preserves extent and full chunk_size even when extent < sum of edges"""
    d = VaryingDimension([10, 20, 30], extent=50)
    assert d.extent == 50
    assert d.chunk_size(2) == 30


def test_varying_dimension_extent_exceeds_sum_rejected() -> None:
    """VaryingDimension rejects extent greater than sum of edges"""
    with pytest.raises(ValueError, match="exceeds sum of edges"):
        VaryingDimension([10, 20], extent=50)


def test_varying_dimension_negative_extent_rejected() -> None:
    """VaryingDimension rejects negative extent"""
    with pytest.raises(ValueError, match="must be >= 0"):
        VaryingDimension([10, 20], extent=-1)


def test_varying_dimension_zero_extent() -> None:
    """VaryingDimension with extent=0 has zero active chunks but retains all grid cells."""
    d = VaryingDimension([10, 20], extent=0)
    assert d.nchunks == 0
    assert d.edges.num_edges == 2
    # No chunks overlap [0, 0), so the grid is structurally non-empty but logically empty
    g = ChunkGrid(dimensions=(d,))
    assert g.grid_shape == (0,)
    assert list(g) == []


def test_varying_dimension_boundary_chunk_spec() -> None:
    """ChunkGrid with a boundary VaryingDimension produces correct ChunkSpec."""
    g = ChunkGrid(dimensions=(VaryingDimension([10, 20, 30], extent=50),))
    spec = g[(2,)]
    assert spec is not None
    assert spec.codec_shape == (30,)
    assert spec.shape == (20,)
    assert spec.is_boundary is True


def test_varying_dimension_interior_chunk_spec() -> None:
    """Interior VaryingDimension chunk has matching codec_shape and shape with no boundary"""
    g = ChunkGrid(dimensions=(VaryingDimension([10, 20, 30], extent=50),))
    spec = g[(0,)]
    assert spec is not None
    assert spec.codec_shape == (10,)
    assert spec.shape == (10,)
    assert spec.is_boundary is False


# ---------------------------------------------------------------------------
# Multiple overflow chunks tests
# ---------------------------------------------------------------------------


def test_overflow_multiple_chunks_past_extent() -> None:
    """Edges past extent are structural; nchunks counts active only."""
    g = ChunkGrid.from_sizes((50,), [[10, 20, 30, 40]])
    d = g._dimensions[0]
    assert isinstance(d, VaryingDimension)
    assert d.edges.num_edges == 4
    assert d.nchunks == 3
    assert d.data_size(0) == 10
    assert d.data_size(1) == 20
    assert d.data_size(2) == 20
    assert d.chunk_size(2) == 30


def test_overflow_chunk_spec_past_extent_is_oob() -> None:
    """Chunk entirely past the extent is out of bounds (not active)."""
    g = ChunkGrid.from_sizes((50,), [[10, 20, 30, 40]])
    spec = g[(3,)]
    assert spec is None


def test_overflow_chunk_spec_partial() -> None:
    """ChunkSpec for a partially-overflowing chunk clips correctly."""
    g = ChunkGrid.from_sizes((50,), [[10, 20, 30, 40]])
    spec = g[(2,)]
    assert spec is not None
    assert spec.shape == (20,)
    assert spec.codec_shape == (30,)
    assert spec.is_boundary is True
    assert spec.slices == (slice(30, 50, 1),)


def test_overflow_chunk_sizes() -> None:
    """chunk_sizes only includes active chunks."""
    g = ChunkGrid.from_sizes((50,), [[10, 20, 30, 40]])
    assert g.chunk_sizes == ((10, 20, 20),)


def test_overflow_multidim() -> None:
    """Overflow in multiple dimensions simultaneously."""
    g = ChunkGrid.from_sizes((45, 100), [[10, 20, 30], [40, 40, 40]])
    assert g.chunk_sizes == ((10, 20, 15), (40, 40, 20))
    spec = g[(2, 2)]
    assert spec is not None
    assert spec.shape == (15, 20)
    assert spec.codec_shape == (30, 40)


def test_overflow_index_to_chunk_near_extent() -> None:
    """Index lookup near and at the extent boundary."""
    d = VaryingDimension([10, 20, 30, 40], extent=50)
    assert d.index_to_chunk(29) == 1
    assert d.index_to_chunk(30) == 2
    assert d.index_to_chunk(49) == 2


# ---------------------------------------------------------------------------
# Boundary indexing tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "dim",
        "mask",
        "dim_len",
        "expected_chunk_ix",
        "expected_sel_len",
        "expected_first_two",
        "expected_third",
    ),
    [
        (
            FixedDimension(size=5, extent=7),
            np.array([False, False, False, False, False, True, True]),
            7,
            1,
            5,
            (np.True_, np.True_),
            np.False_,
        ),
        (
            VaryingDimension([5, 10], extent=7),
            np.array([False, False, False, False, False, True, True]),
            7,
            1,
            10,
            (np.True_, np.True_),
            np.False_,
        ),
    ],
    ids=["fixed-boundary", "varying-boundary"],
)
def test_bool_indexer_boundary(
    dim: FixedDimension | VaryingDimension,
    mask: np.ndarray[Any, Any],
    dim_len: int,
    expected_chunk_ix: int,
    expected_sel_len: int,
    expected_first_two: tuple[Any, Any],
    expected_third: Any,
) -> None:
    """BoolArrayDimIndexer pads to codec size for boundary chunks."""
    from zarr.core.indexing import BoolArrayDimIndexer

    indexer = BoolArrayDimIndexer(mask, dim_len, dim)
    projections = list(indexer)
    assert len(projections) == 1
    p = projections[0]
    assert p.dim_chunk_ix == expected_chunk_ix
    sel = p.dim_chunk_sel
    assert isinstance(sel, np.ndarray)
    assert sel.shape[0] == expected_sel_len
    assert sel[0] is expected_first_two[0]
    assert sel[1] is expected_first_two[1]
    assert sel[2] is expected_third


def test_bool_indexer_no_padding_interior() -> None:
    """No padding needed for interior chunks."""
    from zarr.core.indexing import BoolArrayDimIndexer

    dim = FixedDimension(size=5, extent=10)
    mask = np.array([True, False, False, False, False, False, False, False, False, False])
    indexer = BoolArrayDimIndexer(mask, 10, dim)
    projections = list(indexer)
    assert len(projections) == 1
    p = projections[0]
    assert p.dim_chunk_ix == 0
    sel = p.dim_chunk_sel
    assert isinstance(sel, np.ndarray)
    assert sel.shape[0] == 5


def test_slice_indexer_varying_boundary() -> None:
    """SliceDimIndexer clips to data_size at boundary for VaryingDimension."""
    from zarr.core.indexing import SliceDimIndexer

    dim = VaryingDimension([5, 10], extent=7)
    indexer = SliceDimIndexer(slice(None), 7, dim)
    projections = list(indexer)
    assert len(projections) == 2
    assert projections[0].dim_chunk_sel == slice(0, 5, 1)
    assert projections[1].dim_chunk_sel == slice(0, 2, 1)


def test_int_array_indexer_varying_boundary() -> None:
    """IntArrayDimIndexer handles indices near boundary correctly."""
    from zarr.core.indexing import IntArrayDimIndexer

    dim = VaryingDimension([5, 10], extent=7)
    indices = np.array([6])
    indexer = IntArrayDimIndexer(indices, 7, dim)
    projections = list(indexer)
    assert len(projections) == 1
    assert projections[0].dim_chunk_ix == 1
    sel = projections[0].dim_chunk_sel
    assert isinstance(sel, np.ndarray)
    np.testing.assert_array_equal(sel, [1])


@pytest.mark.parametrize(
    "dim",
    [FixedDimension(size=2, extent=10), VaryingDimension([5, 5], extent=10)],
    ids=["fixed", "varying"],
)
def test_slice_indexer_empty_slice_at_boundary(dim: FixedDimension | VaryingDimension) -> None:
    """SliceDimIndexer yields no projections for an empty slice at the dimension boundary."""
    from zarr.core.indexing import SliceDimIndexer

    indexer = SliceDimIndexer(slice(10, 10), 10, dim)
    projections = list(indexer)
    assert len(projections) == 0


def test_orthogonal_indexer_varying_boundary_advanced() -> None:
    """OrthogonalIndexer with advanced indexing uses per-chunk chunk_size."""
    from zarr.core.indexing import OrthogonalIndexer

    g = ChunkGrid(
        dimensions=(
            VaryingDimension([5, 10], extent=7),
            FixedDimension(size=4, extent=8),
        )
    )
    indexer = OrthogonalIndexer(
        selection=(np.array([0, 6]), slice(None)),
        shape=(7, 8),
        chunk_grid=g,
    )
    projections = list(indexer)
    assert len(projections) == 4
    coords = {p.chunk_coords for p in projections}
    assert coords == {(0, 0), (0, 1), (1, 0), (1, 1)}


# ---------------------------------------------------------------------------
# update_shape tests
# ---------------------------------------------------------------------------


def test_update_shape_no_change() -> None:
    """update_shape with the same shape preserves edges unchanged"""
    grid = ChunkGrid.from_sizes((60, 50), [[10, 20, 30], [25, 25]])
    new_grid = grid.update_shape((60, 50))
    assert _edges(new_grid, 0) == (10, 20, 30)
    assert _edges(new_grid, 1) == (25, 25)


def test_update_shape_grow_single_dim() -> None:
    """Growing a single dimension appends a new edge chunk"""
    grid = ChunkGrid.from_sizes((60, 50), [[10, 20, 30], [25, 25]])
    new_grid = grid.update_shape((80, 50))
    assert _edges(new_grid, 0) == (10, 20, 30, 20)
    assert _edges(new_grid, 1) == (25, 25)


def test_update_shape_grow_multiple_dims() -> None:
    """Growing multiple dimensions appends correctly sized edge chunks"""
    grid = ChunkGrid.from_sizes((30, 50), [[10, 20], [20, 30]])
    new_grid = grid.update_shape((45, 65))
    assert _edges(new_grid, 0) == (10, 20, 15)
    assert _edges(new_grid, 1) == (20, 30, 15)


def test_update_shape_shrink_single_dim() -> None:
    """Shrinking a single dimension reduces nchunks while preserving edges"""
    grid = ChunkGrid.from_sizes((100, 50), [[10, 20, 30, 40], [25, 25]])
    new_grid = grid.update_shape((35, 50))
    assert _edges(new_grid, 0) == (10, 20, 30, 40)
    assert new_grid._dimensions[0].nchunks == 3
    assert _edges(new_grid, 1) == (25, 25)


def test_update_shape_shrink_to_single_chunk() -> None:
    """Shrinking to fit within the first chunk reduces nchunks to 1"""
    grid = ChunkGrid.from_sizes((60, 50), [[10, 20, 30], [25, 25]])
    new_grid = grid.update_shape((5, 50))
    assert _edges(new_grid, 0) == (10, 20, 30)
    assert new_grid._dimensions[0].nchunks == 1
    assert _edges(new_grid, 1) == (25, 25)


def test_update_shape_shrink_multiple_dims() -> None:
    """Shrinking multiple dimensions reduces nchunks in each dimension"""
    grid = ChunkGrid.from_sizes((40, 60), [[10, 10, 15, 5], [20, 25, 15]])
    new_grid = grid.update_shape((25, 35))
    assert _edges(new_grid, 0) == (10, 10, 15, 5)
    assert new_grid._dimensions[0].nchunks == 3
    assert _edges(new_grid, 1) == (20, 25, 15)
    assert new_grid._dimensions[1].nchunks == 2


def test_update_shape_dimension_mismatch_error() -> None:
    """update_shape raises ValueError when new shape has different ndim"""
    grid = ChunkGrid.from_sizes((30, 70), [[10, 20], [30, 40]])
    with pytest.raises(ValueError, match="dimensions"):
        grid.update_shape((30, 70, 100))


def test_update_shape_boundary_cases() -> None:
    """update_shape handles grow-one-dim and shrink-both-dims edge cases correctly"""
    grid = ChunkGrid.from_sizes((60, 40), [[10, 20, 30], [15, 25]])
    new_grid = grid.update_shape((60, 65))
    assert _edges(new_grid, 0) == (10, 20, 30)
    assert _edges(new_grid, 1) == (15, 25, 25)

    grid2 = ChunkGrid.from_sizes((60, 50), [[10, 20, 30], [15, 25, 10]])
    new_grid2 = grid2.update_shape((30, 40))
    assert _edges(new_grid2, 0) == (10, 20, 30)
    assert new_grid2._dimensions[0].nchunks == 2
    assert _edges(new_grid2, 1) == (15, 25, 10)
    assert new_grid2._dimensions[1].nchunks == 2


def test_update_shape_regular_preserves_extents(tmp_path: Path) -> None:
    """Resize a regular array -- chunk_grid extents must match new shape."""
    z = zarr.create_array(
        store=tmp_path / "regular.zarr",
        shape=(100,),
        chunks=(10,),
        dtype="int32",
    )
    z[:] = np.arange(100, dtype="int32")
    z.resize(50)
    assert z.shape == (50,)
    assert ChunkGrid.from_metadata(z.metadata)._dimensions[0].extent == 50


# ---------------------------------------------------------------------------
# update_shape boundary tests
# ---------------------------------------------------------------------------


def test_update_shape_shrink_creates_boundary() -> None:
    """Shrinking extent into a chunk creates a boundary with clipped data_size"""
    grid = ChunkGrid.from_sizes((60,), [[10, 20, 30]])
    new_grid = grid.update_shape((45,))
    dim = new_grid._dimensions[0]
    assert isinstance(dim, VaryingDimension)
    assert tuple(dim.edges.expand()) == (10, 20, 30)
    assert dim.extent == 45
    assert dim.chunk_size(2) == 30
    assert dim.data_size(2) == 15


def test_update_shape_shrink_to_exact_boundary() -> None:
    """Shrinking to an exact chunk boundary reduces nchunks without partial data"""
    grid = ChunkGrid.from_sizes((60,), [[10, 20, 30]])
    new_grid = grid.update_shape((30,))
    dim = new_grid._dimensions[0]
    assert isinstance(dim, VaryingDimension)
    assert tuple(dim.edges.expand()) == (10, 20, 30)
    assert dim.nchunks == 2
    assert dim.edges.num_edges == 3
    assert dim.extent == 30
    assert dim.data_size(1) == 20


def test_update_shape_shrink_chunk_spec() -> None:
    """After shrink, ChunkSpec reflects boundary correctly."""
    grid = ChunkGrid.from_sizes((60,), [[10, 20, 30]])
    new_grid = grid.update_shape((45,))
    spec = new_grid[(2,)]
    assert spec is not None
    assert spec.codec_shape == (30,)
    assert spec.shape == (15,)
    assert spec.is_boundary is True


def test_update_shape_parse_chunk_grid_rebinds_extent() -> None:
    """parse_chunk_grid re-binds VaryingDimension extent to array shape."""
    g = ChunkGrid.from_sizes((60,), [[10, 20, 30]])
    g2 = ChunkGrid(
        dimensions=tuple(dim.resize(ext) for dim, ext in zip(g._dimensions, (50,), strict=True))
    )
    dim = g2._dimensions[0]
    assert isinstance(dim, VaryingDimension)
    assert dim.extent == 50
    assert dim.data_size(2) == 20


# ---------------------------------------------------------------------------
# Resize rectilinear tests
# ---------------------------------------------------------------------------


async def test_async_resize_grow() -> None:
    """Async resize grow appends new edge chunks and preserves existing data"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(30, 40),
        chunks=[[10, 20], [20, 20]],
        dtype="i4",
        zarr_format=3,
    )
    data = np.arange(30 * 40, dtype="i4").reshape(30, 40)
    await arr.setitem(slice(None), data)

    await arr.resize((50, 60))
    assert arr.shape == (50, 60)
    assert _edges(ChunkGrid.from_metadata(arr.metadata), 0) == (10, 20, 20)
    assert _edges(ChunkGrid.from_metadata(arr.metadata), 1) == (20, 20, 20)
    result = await arr.getitem((slice(0, 30), slice(0, 40)))
    np.testing.assert_array_equal(result, data)


async def test_async_resize_shrink() -> None:
    """Async resize shrink truncates data to the new shape"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(60, 50),
        chunks=[[10, 20, 30], [25, 25]],
        dtype="f4",
        zarr_format=3,
    )
    data = np.arange(60 * 50, dtype="f4").reshape(60, 50)
    await arr.setitem(slice(None), data)

    await arr.resize((25, 30))
    assert arr.shape == (25, 30)
    result = await arr.getitem(slice(None))
    np.testing.assert_array_equal(result, data[:25, :30])


def test_sync_resize_grow() -> None:
    """Sync resize grow expands the array and preserves existing data"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store,
        shape=(20, 30),
        chunks=[[8, 12], [10, 20]],
        dtype="u1",
        zarr_format=3,
    )
    data = np.arange(20 * 30, dtype="u1").reshape(20, 30)
    arr[:] = data
    arr.resize((35, 45))
    assert arr.shape == (35, 45)
    np.testing.assert_array_equal(arr[:20, :30], data)


def test_sync_resize_shrink() -> None:
    """Sync resize shrink truncates the array and returns correct data"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store,
        shape=(40, 50),
        chunks=[[10, 15, 15], [20, 30]],
        dtype="i2",
        zarr_format=3,
    )
    data = np.arange(40 * 50, dtype="i2").reshape(40, 50)
    arr[:] = data
    arr.resize((15, 30))
    assert arr.shape == (15, 30)
    np.testing.assert_array_equal(arr[:], data[:15, :30])


# ---------------------------------------------------------------------------
# Append rectilinear tests
# ---------------------------------------------------------------------------


async def test_append_first_axis() -> None:
    """Appending along axis 0 grows the array and concatenates data correctly"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(30, 20),
        chunks=[[10, 20], [10, 10]],
        dtype="i4",
        zarr_format=3,
    )
    initial = np.arange(30 * 20, dtype="i4").reshape(30, 20)
    await arr.setitem(slice(None), initial)

    append_data = np.arange(30 * 20, 45 * 20, dtype="i4").reshape(15, 20)
    await arr.append(append_data, axis=0)
    assert arr.shape == (45, 20)

    result = await arr.getitem(slice(None))
    np.testing.assert_array_equal(result, np.vstack([initial, append_data]))


async def test_append_second_axis() -> None:
    """Appending along axis 1 grows the array and concatenates data correctly"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(20, 30),
        chunks=[[10, 10], [10, 20]],
        dtype="f4",
        zarr_format=3,
    )
    initial = np.arange(20 * 30, dtype="f4").reshape(20, 30)
    await arr.setitem(slice(None), initial)

    append_data = np.arange(20 * 30, 20 * 45, dtype="f4").reshape(20, 15)
    await arr.append(append_data, axis=1)
    assert arr.shape == (20, 45)

    result = await arr.getitem(slice(None))
    np.testing.assert_array_equal(result, np.hstack([initial, append_data]))


def test_sync_append() -> None:
    """Sync append grows the array and preserves both initial and appended data"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store,
        shape=(20, 20),
        chunks=[[8, 12], [7, 13]],
        dtype="u2",
        zarr_format=3,
    )
    initial = np.arange(20 * 20, dtype="u2").reshape(20, 20)
    arr[:] = initial

    append_data = np.arange(20 * 20, 25 * 20, dtype="u2").reshape(5, 20)
    arr.append(append_data, axis=0)
    assert arr.shape == (25, 20)
    np.testing.assert_array_equal(arr[:20, :], initial)
    np.testing.assert_array_equal(arr[20:, :], append_data)


async def test_multiple_appends() -> None:
    """Multiple sequential appends accumulate data correctly"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(10, 10),
        chunks=[[3, 7], [4, 6]],
        dtype="i4",
        zarr_format=3,
    )
    initial = np.arange(10 * 10, dtype="i4").reshape(10, 10)
    await arr.setitem(slice(None), initial)

    all_data = [initial]
    for i in range(3):
        chunk = np.full((5, 10), i + 100, dtype="i4")
        await arr.append(chunk, axis=0)
        all_data.append(chunk)

    assert arr.shape == (25, 10)
    result = await arr.getitem(slice(None))
    np.testing.assert_array_equal(result, np.vstack(all_data))


async def test_append_with_partial_edge_chunks() -> None:
    """Appending data that creates partial edge chunks preserves all data"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(25, 30),
        chunks=[[10, 15], [12, 18]],
        dtype="f8",
        zarr_format=3,
    )
    initial = np.random.default_rng(42).random((25, 30))
    await arr.setitem(slice(None), initial)

    append_data = np.random.default_rng(43).random((10, 30))
    await arr.append(append_data, axis=0)
    assert arr.shape == (35, 30)

    result = np.asarray(await arr.getitem(slice(None)))
    np.testing.assert_array_almost_equal(result, np.vstack([initial, append_data]))


async def test_append_small_data() -> None:
    """Appending a small amount of data smaller than a chunk works correctly"""
    store = zarr.storage.MemoryStore()
    arr = await zarr.api.asynchronous.create_array(
        store=store,
        shape=(20, 20),
        chunks=[[8, 12], [7, 13]],
        dtype="i4",
        zarr_format=3,
    )
    data = np.arange(20 * 20, dtype="i4").reshape(20, 20)
    await arr.setitem(slice(None), data)

    small = np.full((3, 20), 999, dtype="i4")
    await arr.append(small, axis=0)
    assert arr.shape == (23, 20)
    result = await arr.getitem((slice(20, 23), slice(None)))
    np.testing.assert_array_equal(result, small)


# ---------------------------------------------------------------------------
# V2 regression tests
# ---------------------------------------------------------------------------


def test_v2_create_and_readback(tmp_path: Path) -> None:
    """Basic V2 array: create, write, read back."""
    data = np.arange(60, dtype="float64").reshape(6, 10)
    a = zarr.create_array(
        store=tmp_path / "v2.zarr",
        shape=data.shape,
        chunks=(3, 5),
        dtype=data.dtype,
        zarr_format=2,
    )
    a[:] = data
    np.testing.assert_array_equal(a[:], data)


def test_v2_chunk_grid_is_regular(tmp_path: Path) -> None:
    """V2 chunk_grid produces a regular ChunkGrid with FixedDimensions."""
    a = zarr.create_array(
        store=tmp_path / "v2.zarr",
        shape=(20, 30),
        chunks=(10, 15),
        dtype="int32",
        zarr_format=2,
    )
    grid = ChunkGrid.from_metadata(a.metadata)
    assert grid.is_regular
    assert grid.chunk_shape == (10, 15)
    assert grid.grid_shape == (2, 2)
    assert all(isinstance(d, FixedDimension) for d in grid._dimensions)


def test_v2_boundary_chunks(tmp_path: Path) -> None:
    """V2 boundary chunks: codec buffer size stays full, data is clipped."""
    a = zarr.create_array(
        store=tmp_path / "v2.zarr",
        shape=(25,),
        chunks=(10,),
        dtype="int32",
        zarr_format=2,
    )
    grid = ChunkGrid.from_metadata(a.metadata)
    assert grid._dimensions[0].nchunks == 3
    assert grid._dimensions[0].chunk_size(2) == 10
    assert grid._dimensions[0].data_size(2) == 5


def test_v2_slicing_with_boundary(tmp_path: Path) -> None:
    """V2 array slicing across boundary chunks returns correct data."""
    data = np.arange(25, dtype="int32")
    a = zarr.create_array(
        store=tmp_path / "v2.zarr",
        shape=(25,),
        chunks=(10,),
        dtype="int32",
        zarr_format=2,
    )
    a[:] = data
    np.testing.assert_array_equal(a[18:25], data[18:25])
    np.testing.assert_array_equal(a[:], data)


def test_v2_metadata_roundtrip(tmp_path: Path) -> None:
    """V2 metadata survives store close and reopen."""
    store_path = tmp_path / "v2.zarr"
    data = np.arange(12, dtype="float32").reshape(3, 4)
    a = zarr.create_array(
        store=store_path,
        shape=data.shape,
        chunks=(2, 2),
        dtype=data.dtype,
        zarr_format=2,
    )
    a[:] = data

    b = zarr.open_array(store=store_path, mode="r")
    assert b.metadata.zarr_format == 2
    assert b.chunks == (2, 2)
    assert ChunkGrid.from_metadata(b.metadata).chunk_shape == (2, 2)
    np.testing.assert_array_equal(b[:], data)


def test_v2_chunk_spec_via_grid(tmp_path: Path) -> None:
    """ChunkSpec from V2 grid has correct slices and codec_shape."""
    a = zarr.create_array(
        store=tmp_path / "v2.zarr",
        shape=(15, 20),
        chunks=(10, 10),
        dtype="int32",
        zarr_format=2,
    )
    grid = ChunkGrid.from_metadata(a.metadata)
    spec = grid[(0, 0)]
    assert spec is not None
    assert spec.shape == (10, 10)
    assert spec.codec_shape == (10, 10)
    spec = grid[(1, 1)]
    assert spec is not None
    assert spec.shape == (5, 10)
    assert spec.codec_shape == (10, 10)


# ---------------------------------------------------------------------------
# ChunkSizes tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "chunks", "expected"),
    [
        ((100, 80), (30, 40), ((30, 30, 30, 10), (40, 40))),
        ((90, 80), (30, 40), ((30, 30, 30), (40, 40))),
        ((60, 100), [[10, 20, 30], [50, 50]], ((10, 20, 30), (50, 50))),
        ((10,), (10,), ((10,),)),
        ((0, 80), (30, 40), ((), (40, 40))),
    ],
    ids=["regular", "regular-exact", "rectilinear", "single-chunk", "zero-length"],
)
def test_chunk_sizes(
    shape: tuple[int, ...], chunks: Any, expected: tuple[tuple[int, ...], ...]
) -> None:
    """chunk_sizes returns the per-dimension tuple of actual data sizes"""
    grid = ChunkGrid.from_sizes(shape, chunks)
    assert grid.chunk_sizes == expected


def test_array_read_chunk_sizes_regular() -> None:
    """Regular array exposes correct read_chunk_sizes and write_chunk_sizes"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store, shape=(100, 80), chunks=(30, 40), dtype="i4", zarr_format=3
    )
    assert arr.read_chunk_sizes == ((30, 30, 30, 10), (40, 40))
    assert arr.write_chunk_sizes == ((30, 30, 30, 10), (40, 40))


def test_array_read_chunk_sizes_rectilinear() -> None:
    """Rectilinear array exposes correct read_chunk_sizes and write_chunk_sizes"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store, shape=(60, 100), chunks=[[10, 20, 30], [50, 50]], dtype="i4", zarr_format=3
    )
    assert arr.read_chunk_sizes == ((10, 20, 30), (50, 50))
    assert arr.write_chunk_sizes == ((10, 20, 30), (50, 50))


def test_array_sharded_chunk_sizes() -> None:
    """Sharded array read_chunk_sizes reflects inner chunks and write_chunk_sizes reflects shards"""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store,
        shape=(120, 80),
        chunks=(60, 40),
        shards=(120, 80),
        dtype="i4",
        zarr_format=3,
    )
    assert arr.read_chunk_sizes == ((60, 60), (40, 40))
    assert arr.write_chunk_sizes == ((120,), (80,))


# ---------------------------------------------------------------------------
# Info display test
# ---------------------------------------------------------------------------


def test_chunk_grid_repr_regular() -> None:
    """ChunkGrid repr shows uniform chunk sizes and array shape for regular grids."""
    grid = ChunkGrid.from_sizes((100, 200), (10, 20))
    r = repr(grid)
    assert r == "ChunkGrid(chunk_sizes=(10, 20), array_shape=(100, 200))"


def test_chunk_grid_repr_rectilinear() -> None:
    """ChunkGrid repr shows per-chunk edge tuples for rectilinear dimensions."""
    grid = ChunkGrid.from_sizes((30,), ([10, 20],))
    r = repr(grid)
    assert "(10, 20)" in r
    assert "(30,)" in r


def test_info_display_rectilinear() -> None:
    """Array.info should not crash for rectilinear grids."""
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(
        store=store,
        shape=(30,),
        chunks=[[10, 20]],
        dtype="i4",
        zarr_format=3,
    )
    info = arr.info
    text = repr(info)
    assert "<variable>" in text
    assert "Array" in text


# ---------------------------------------------------------------------------
# nchunks tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "chunks", "expected"),
    [
        ((30,), [[10, 20]], 2),
        ((30, 40), [[10, 20], [15, 25]], 4),
    ],
    ids=["1d", "2d"],
)
def test_nchunks_rectilinear(
    shape: tuple[int, ...], chunks: list[list[int]], expected: int
) -> None:
    """Array.nchunks reports correct total chunk count for rectilinear arrays"""
    store = MemoryStore()
    a = zarr.create_array(store, shape=shape, chunks=chunks, dtype="int32")
    assert a.nchunks == expected


# ---------------------------------------------------------------------------
# iter_chunk_regions test
# ---------------------------------------------------------------------------


def test_iter_chunk_regions_rectilinear() -> None:
    """_iter_chunk_regions should work for rectilinear arrays."""
    from zarr.core.array import _iter_chunk_regions

    store = MemoryStore()
    a = zarr.create_array(store, shape=(30,), chunks=[[10, 20]], dtype="int32")
    regions = list(_iter_chunk_regions(a))
    assert len(regions) == 2
    assert regions[0] == (slice(0, 10, 1),)
    assert regions[1] == (slice(10, 30, 1),)


# ---------------------------------------------------------------------------
# RectilinearChunkGridMetadata metadata object tests (already parametrized)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("json_input", "expected_chunk_shapes"),
    [
        (
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [4, 8]},
            },
            (4, 8),
        ),
        (
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [[1, 2, 3], [10, 20]]},
            },
            ((1, 2, 3), (10, 20)),
        ),
        (
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [[[4, 3]], [10, 20]]},
            },
            ((4, 4, 4), (10, 20)),
        ),
        (
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [[[1, 3], 3], [5]]},
            },
            ((1, 1, 1, 3), (5,)),
        ),
        (
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [4, [10, 20]]},
            },
            (4, (10, 20)),
        ),
    ],
)
def test_rectilinear_from_dict(
    json_input: RectilinearChunkGridMetadataJSON,
    expected_chunk_shapes: tuple[int | tuple[int, ...], ...],
) -> None:
    """RectilinearChunkGridMetadata.from_dict correctly parses all spec forms."""
    grid = RectilinearChunkGridMetadata.from_dict(json_input)
    assert grid == RectilinearChunkGridMetadata(chunk_shapes=expected_chunk_shapes)


@pytest.mark.parametrize(
    ("chunk_shapes", "expected_json_shapes"),
    [
        ((4, 8), [4, 8]),
        (((4,), (8,)), [[4], [8]]),
        (((10, 20), (5, 5)), [[10, 20], [[5, 2]]]),
        (((4, 4, 4), (10, 20)), [[[4, 3]], [10, 20]]),
        ((4, (10, 20)), [4, [10, 20]]),
    ],
)
def test_rectilinear_to_dict(
    chunk_shapes: tuple[int | tuple[int, ...], ...],
    expected_json_shapes: list[Any],
) -> None:
    """RectilinearChunkGridMetadata.to_dict serializes back to spec-compliant JSON."""
    grid = RectilinearChunkGridMetadata(chunk_shapes=chunk_shapes)
    result = grid.to_dict()
    assert result["name"] == "rectilinear"
    assert result["configuration"]["kind"] == "inline"
    assert list(result["configuration"]["chunk_shapes"]) == expected_json_shapes


@pytest.mark.parametrize(
    "json_input",
    [
        {"name": "rectilinear", "configuration": {"kind": "inline", "chunk_shapes": [4, 8]}},
        {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": [[1, 2, 3], [10, 20]]},
        },
        {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": [[[4, 3]], [[5, 2]]]},
        },
    ],
)
def test_rectilinear_roundtrip(json_input: RectilinearChunkGridMetadataJSON) -> None:
    """from_dict -> to_dict -> from_dict produces the same grid."""
    grid1 = RectilinearChunkGridMetadata.from_dict(json_input)
    grid2 = RectilinearChunkGridMetadata.from_dict(grid1.to_dict())
    assert grid1.chunk_shapes == grid2.chunk_shapes


# ---------------------------------------------------------------------------
# Hypothesis property tests
# ---------------------------------------------------------------------------


pytest.importorskip("hypothesis")

import hypothesis.strategies as st
from hypothesis import event, given, settings

from tests.conftest import declared_chunk_data_sizes
from zarr.testing.strategies import _rectilinear_chunks


@st.composite
def rectilinear_arrays_st(
    draw: st.DrawFn,
) -> tuple[zarr.Array[Any], np.ndarray[Any, Any], list[int | list[int]]]:
    """Generate a rectilinear zarr array with random data, shape, and chunks,
    with the `chunks=` it was created with."""
    from zarr.storage import MemoryStore

    ndim = draw(st.integers(min_value=1, max_value=3))
    shape = draw(st.tuples(*[st.integers(min_value=2, max_value=20) for _ in range(ndim)]))
    chunk_shapes = draw(_rectilinear_chunks(shape=shape))
    event(f"ndim={ndim}, shape={shape}")

    a = np.arange(int(np.prod(shape)), dtype="int32").reshape(shape)
    store = MemoryStore()
    z = zarr.create_array(store=store, shape=shape, chunks=chunk_shapes, dtype="int32")
    z[:] = a
    return z, a, chunk_shapes


@settings(deadline=None, max_examples=50)
@given(data=st.data())
def test_property_block_indexing_rectilinear(data: st.DataObject) -> None:
    """Property test: block indexing on rectilinear arrays matches numpy."""
    z, a, chunks = data.draw(rectilinear_arrays_st())

    for dim in range(a.ndim):
        # The block extents come from the declaration, not from zarr's grid code.
        sizes = declared_chunk_data_sizes(chunks[dim], a.shape[dim])
        block_ix = data.draw(st.integers(min_value=0, max_value=len(sizes) - 1))
        sel = [slice(None)] * a.ndim
        start = sum(sizes[:block_ix])
        sel[dim] = slice(start, start + sizes[block_ix])
        block_sel: list[slice | int] = [slice(None)] * a.ndim
        block_sel[dim] = block_ix
        np.testing.assert_array_equal(
            z.blocks[tuple(block_sel)],
            a[tuple(sel)],
            err_msg=f"dim={dim}, block={block_ix}",
        )
