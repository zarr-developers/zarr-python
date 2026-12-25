"""Tests for the repairs that read invalid stored array metadata documents."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import warnings
import zipfile
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest

import zarr
from zarr.codecs import ShardingCodec
from zarr.codecs.numcodecs import Quantize
from zarr.core.array import AsyncArray
from zarr.core.group import ConsolidatedMetadata
from zarr.core.metadata import ArrayV2Metadata, ArrayV3Metadata
from zarr.core.metadata.repair import (
    RECREATE_HINT,
    RESAVE_HINT,
    repair_array_document,
)
from zarr.core.metadata.v3 import RectilinearChunkGridMetadata, RegularChunkGridMetadata
from zarr.core.sync import sync
from zarr.dtype import Int16
from zarr.errors import UnstableSpecificationWarning, ZarrUserWarning
from zarr.storage import LocalStore, MemoryStore, StorePath
from zarr.storage._common import make_store_path

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from zarr.core.common import JSON, ZarrFormat
    from zarr.types import AnyArray


def _v2_doc(shape: list[int], chunks: list[Any]) -> dict[str, JSON]:
    return {
        "zarr_format": 2,
        "shape": shape,
        "chunks": chunks,
        "dtype": "<i2",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "compressor": None,
    }


def _v3_doc(
    shape: list[int], chunk_shape: list[Any], inner: list[Any] | None = None
) -> dict[str, JSON]:
    bytes_codec: dict[str, JSON] = {"name": "bytes", "configuration": {"endian": "little"}}
    codecs: list[JSON] = [bytes_codec]
    if inner is not None:
        codecs = [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": inner,
                    "codecs": [bytes_codec],
                    "index_codecs": [bytes_codec, {"name": "crc32c"}],
                    "index_location": "end",
                },
            }
        ]
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": codecs,
    }


def _stored_chunks(doc: dict[str, Any]) -> Any:
    return (
        doc["chunks"]
        if doc["zarr_format"] == 2
        else doc["chunk_grid"]["configuration"]["chunk_shape"]
    )


def _chunk_shapes(metadata: ArrayV2Metadata | ArrayV3Metadata) -> tuple[Any, ...]:
    """The chunk shape of `metadata`, then the inner chunk shape of each sharding codec,
    from the outermost in."""
    if isinstance(metadata, ArrayV2Metadata):
        return (metadata.chunks,)
    assert isinstance(metadata.chunk_grid, RegularChunkGridMetadata)
    shapes: list[Any] = [metadata.chunk_grid.chunk_shape]
    codecs: tuple[Any, ...] = metadata.codecs
    while sharding := next((c for c in codecs if isinstance(c, ShardingCodec)), None):
        shapes.append(sharding.chunk_shape)
        codecs = sharding.codecs
    return tuple(shapes)


def _nested_sharded_doc(inner: list[Any], nested: list[Any]) -> dict[str, JSON]:
    """A Zarr format 3 document of shape `[8]` in one shard of chunk shape `inner`, whose
    codecs shard each chunk again, in chunks of shape `nested`."""
    doc = _v3_doc([8], [8], inner=inner)
    outer = cast("dict[str, Any]", cast("list[JSON]", doc["codecs"])[0])
    configuration = outer["configuration"]
    configuration["codecs"] = [{**outer, "configuration": {**configuration, "chunk_shape": nested}}]
    return doc


@pytest.mark.parametrize(
    ("doc", "expected", "repaired", "warning"),
    [
        (_v2_doc([10, 10], [4, 5]), ((4, 5),), "no", None),
        (_v3_doc([0, 0], [1, 1]), ((1, 1),), "no", None),
        (_v3_doc([10], [4], inner=[2]), ((4,), (2,)), "no", None),
        (_v2_doc([0, 4], [0, 4]), ((1, 4),), "moved", None),
        (_v3_doc([0], [False]), ((1,),), "moved", None),
        (_v2_doc([5], [True]), ((1,),), "respelled", None),
        (_v3_doc([5, 4], [True, 4]), ((1, 4),), "respelled", None),
        (
            _v2_doc([3], [0]),
            ((1,),),
            "moved",
            (
                r"^The stored chunk shape \[0\] is invalid: .* read as \[1\], reading 0 in "
                r"dimension 0 as 1, as no chunk can be stored under a chunk size of 0\.$"
            ),
        ),
        (
            _v3_doc([4, 3], [4, 0]),
            ((4, 1),),
            "moved",
            r"reading 0 in dimension 1 as .* under a chunk size of 0\.$",
        ),
        (
            _v2_doc([0, 3], [0, 0]),
            ((1, 1),),
            "moved",
            r"read as \[1, 1\], reading 0 in dimension 1 as .* under a chunk size of 0\.$",
        ),
        (_v3_doc([0], [0], inner=[4]), ((4,), (4,)), "moved", None),
        (
            _v3_doc([10], [0], inner=[4]),
            ((4,), (4,)),
            "moved",
            r"as 4, the inner chunk size, as no chunk can be stored under a chunk size of 0",
        ),
        (_v3_doc([0, 3], [0, 3], inner=[2, 3]), ((2, 3), (2, 3)), "moved", None),
        (_v3_doc([5], [True], inner=[True]), ((1,), (1,)), "respelled", None),
        (_nested_sharded_doc([4], [2]), ((8,), (4,), (2,)), "no", None),
        (_nested_sharded_doc([4], [True]), ((8,), (4,), (1,)), "respelled", None),
    ],
    ids=[
        "v2-valid",
        "v3-valid-empty-axes",
        "v3-valid-sharded",
        "v2-zero-empty-axis",
        "v3-false-empty-axis",
        "v2-true",
        "v3-true",
        "v2-zero-grown-axis",
        "v3-zero-grown-axis",
        "v2-zero-empty-and-grown-axes",
        "v3-sharded-zero-empty-axis",
        "v3-sharded-zero-grown-axis",
        "v3-sharded-zero-2d",
        "v3-sharded-true-inner-and-outer",
        "v3-nested-sharded-valid",
        "v3-nested-sharded-true",
    ],
)
def test_repair_array_document(
    doc: dict[str, JSON],
    expected: tuple[Any, ...],
    repaired: Literal["no", "respelled", "moved"],
    warning: str | None,
) -> None:
    """Valid documents pass unchanged. A stored chunk size of 0 or `false` is read as 1
    (the inner chunk size when sharded), however long the axis, and `true` as 1,
    in the chunk shape and in the inner chunk shape of every sharding codec, nested or
    not. `from_dict` marks the metadata of a document whose repair moves chunks (a
    chunk size read as another size), so the array stores the repair before it writes
    chunks, but not one that only respells a value (`true` as 1). It warns once, naming
    the array, only where a chunk size of 0 was stored for a non-empty axis (which then
    holds only its fill value), saying how that part was read and that recreating the
    array loses nothing (see `RECREATE_HINT`). The
    other readings give what zarr read before, so they are silent."""
    repaired_doc, readings = repair_array_document(doc, cast("ZarrFormat", doc["zarr_format"]))
    assert {
        k: v for k, v in repaired_doc.items() if k not in ("chunks", "chunk_grid", "codecs")
    } == {k: v for k, v in doc.items() if k not in ("chunks", "chunk_grid", "codecs")}
    assert bool(readings) is (repaired != "no")
    if repaired == "no":
        assert repaired_doc is doc
    metadata_cls = ArrayV2Metadata if doc["zarr_format"] == 2 else ArrayV3Metadata
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        metadata = metadata_cls.from_dict(dict(doc), path="group/array")
    assert _chunk_shapes(metadata) == expected
    assert metadata._stored_document == (doc if repaired == "moved" else None)
    messages = [str(w.message) for w in record]
    if warning is None:
        assert messages == []
    else:
        [message] = messages
        assert message.startswith("Array 'group/array': ")
        assert message.endswith(RECREATE_HINT)
        assert re.search(
            warning, message.removeprefix("Array 'group/array': ").removesuffix(f" {RECREATE_HINT}")
        )


@pytest.mark.parametrize(
    ("doc", "error"),
    [
        (_v2_doc([4], [0]) | {"order": "Z"}, "Failed to parse input for 'order'"),
        (_v3_doc([4], [0], inner=[2, 2]), "need to have the same number of dimensions"),
    ],
    ids=["v2", "v3-sharded"],
)
def test_invalid_repaired_document_raises_without_warning(doc: dict[str, JSON], error: str) -> None:
    """A document the repairs read that the metadata constructor then rejects raises
    that error, without first warning how it was read."""
    metadata_cls = ArrayV2Metadata if doc["zarr_format"] == 2 else ArrayV3Metadata
    assert repair_array_document(doc, cast("ZarrFormat", doc["zarr_format"]))[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        with pytest.raises(ValueError, match=error):
            metadata_cls.from_dict(doc)


def _v3_bytes_doc(data_type: str, fill_value: Any) -> dict[str, JSON]:
    """A Zarr format 3 document of a 0-d variable-length bytes array, as written
    before Zarr 3.1 (see `_legacy_bytes_fill_value_v3`)."""
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [],
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill_value,
        "codecs": [
            {"name": "vlen-bytes", "configuration": {}},
            {"name": "zstd", "configuration": {"level": 0, "checksum": False}},
        ],
        "attributes": {},
        "storage_transformers": [],
    }


@pytest.mark.parametrize("data_type", ["bytes", "variable_length_bytes"])
@pytest.mark.parametrize(
    ("fill_value", "expected"), [([], b""), ([104, 105], b"hi")], ids=["empty", "hi"]
)
def test_legacy_bytes_fill_value_read(data_type: str, fill_value: Any, expected: bytes) -> None:
    """A fill value stored as a list of byte values is read as the byte string it
    encodes, silently, and the metadata is not marked as repaired (no chunks move)."""
    metadata = _read_strictly(_v3_bytes_doc(data_type, fill_value))
    assert isinstance(metadata, ArrayV3Metadata)
    assert metadata.fill_value == expected
    assert metadata._stored_document is None
    # The repaired document round-trips through the current encoding. Writing the
    # data type warns that it has no stable Zarr V3 specification; that warning is
    # not about the repair, so it is not raised as an error here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnstableSpecificationWarning)
        round_tripped = ArrayV3Metadata.from_dict(metadata.to_dict())
    assert round_tripped.fill_value == expected


@pytest.mark.parametrize(
    "fill_value", [[256], [-1], ["a"], [True]], ids=["256", "-1", "str", "bool"]
)
def test_legacy_bytes_fill_value_not_bytes_rejected(fill_value: Any) -> None:
    """A stored list that is not a list of byte values is not repaired; the metadata
    constructor rejects it as before."""
    with pytest.raises(TypeError, match="Invalid type"):
        ArrayV3Metadata.from_dict(_v3_bytes_doc("bytes", fill_value))


def test_legacy_bytes_fill_value_opens(tmp_path: Path) -> None:
    """An array stored before Zarr 3.1 with the deprecated `bytes` data type and a
    list fill value opens and reads its fill value."""
    doc = _v3_bytes_doc("bytes", [])
    (tmp_path / "zarr.json").write_text(json.dumps(doc))
    array = _open_strictly(tmp_path)
    assert array[()] == b""


def _read_strictly(doc: dict[str, JSON]) -> ArrayV2Metadata | ArrayV3Metadata:
    """Read `doc`, failing on any warning that it was repaired."""
    metadata_cls = ArrayV2Metadata if doc["zarr_format"] == 2 else ArrayV3Metadata
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        return metadata_cls.from_dict(doc)


def _open_strictly(path: Path, mode: Literal["r", "a", "r+"] = "r") -> AnyArray:
    """Open the array at `path`, failing on any warning that its document was repaired."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        array = zarr.open_array(store=path, mode=mode)
    assert isinstance(array, zarr.Array)
    return array


def test_stored_negative_chunk_size_rejected() -> None:
    """No known writer stored a negative chunk size: it is rejected, not repaired."""
    with pytest.raises(ValueError, match="^Expected all values to be non-negative"):
        _read_strictly(_v2_doc([4], [-1]))


def test_stored_chunk_shape_ndim_mismatch_rejected() -> None:
    """A chunk shape with the wrong number of dimensions is not repaired, so its 0 is
    rejected."""
    with pytest.raises(ValueError, match="^Dimension 0: chunk edge length must be >= 1, got 0$"):
        _read_strictly(_v3_doc([4, 4], [0]))


@pytest.mark.parametrize("inner", [[0], [False]])
def test_stored_zero_chunk_size_of_shard_with_invalid_inner_chunk_shape_rejected(
    inner: list[Any],
) -> None:
    """A stored chunk size of 0 of a sharded array is read in multiples of the inner
    chunk size; if that is not an integer of at least 1, the 0 is not repaired, so it
    is rejected."""
    with pytest.raises(ValueError, match="^Dimension 0: chunk edge length must be >= 1, got 0$"):
        _read_strictly(_v3_doc([4], [0], inner=inner))


def _rectilinear_doc(shape: list[int], chunk_shapes: list[Any]) -> dict[str, JSON]:
    return _v3_doc(shape, [1] * len(shape)) | {
        "chunk_grid": {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": chunk_shapes},
        }
    }


@pytest.mark.parametrize(
    ("chunk_shapes", "expected"),
    [
        ([[[4, 2]], [[5, 2]]], ((4, 4), (5, 5))),
        ([[[4.0, 2]], [[5, 2]]], ((4, 4), (5, 5))),
        ([[3.0, 5.0], [[5, 2]]], ((3, 5), (5, 5))),
        ([[[4.0, 2], 2.0], [[5, 2]]], ((4, 4, 2), (5, 5))),
        ([[[4.0, 2]], [10]], ((4, 4), (10,))),
        ([[[4.0, 2]], [5.0, 5]], ((4, 4), (5, 5))),
        ([[True, 4], [[5, 2]]], ((1, 4), (5, 5))),
        ([[[True, 2], 3], [[5, 2]]], ((1, 1, 3), (5, 5))),
    ],
    ids=[
        "valid",
        "float-rle-size",
        "float-edges",
        "float-rle-size-and-edge",
        "float-sharded-outer",
        "float-2d",
        "true-edge",
        "true-rle-size",
    ],
)
def test_read_invalid_edges_in_rectilinear_grid(
    chunk_shapes: list[Any], expected: tuple[tuple[int, ...], ...]
) -> None:
    """A stored rectilinear chunk grid whose explicit edges or run-length encoded sizes
    are integral floats or JSON `true`, as zarr-python wrote them when given float or
    `True` edges, is read with those edges as the `int`s they equal, silently: zarr read
    these edges so before. The reading moves no chunks, so the metadata is not marked
    for re-saving."""
    shape = [sum(edges) for edges in expected]
    doc = _rectilinear_doc(shape, chunk_shapes)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        metadata = _read_strictly(doc)
        assert metadata.chunk_grid == RectilinearChunkGridMetadata(chunk_shapes=expected)
    assert metadata._stored_document is None


@pytest.mark.parametrize(
    ("doc", "error"),
    [
        (_v3_doc([20], [10.0]), "Dimension 0: chunk edge length must be an int, got 10.0"),
        (_v3_doc([4], [4.5]), "Dimension 0: chunk edge length must be an int, got 4.5"),
        (
            _v3_doc([8], [4], inner=[2.0]),
            "Expected an iterable of integers. Got [2.0] instead.",
        ),
        (_v2_doc([20], [10.0]), "Expected an iterable of integers. Got [10.0] instead."),
        (
            _rectilinear_doc([8], [[[4, 2.0]]]),
            "Dimension 0: RLE repeat count must be an int, got 2.0",
        ),
        (
            _rectilinear_doc([8], [4.0]),
            "Dimension 0: chunk edge length must be an int, got 4.0",
        ),
        (
            _rectilinear_doc([8], [[0.0, 8]]),
            "Dimension 0: chunk edge length must be an int, got 0.0",
        ),
    ],
    ids=[
        "regular",
        "regular-fractional",
        "sharding-inner",
        "v2",
        "rle-count",
        "rectilinear-bare",
        "rectilinear-zero",
    ],
)
def test_stored_float_chunk_size_rejected(doc: dict[str, JSON], error: str) -> None:
    """A float chunk size is read only where zarr-python stored one, as an edge of at
    least 1 of a rectilinear chunk grid. Anywhere else it is rejected, as zarr 3.4.0
    rejected a stored regular chunk size of `10.0`."""
    with zarr.config.set({"array.rectilinear_chunks": True}), pytest.raises(TypeError) as info:
        _read_strictly(doc)
    assert info.match(re.escape(error))


@pytest.mark.parametrize(
    ("chunks", "stored"),
    [
        ([[4, 4], [5, 5]], [[[4.0, 2]], [[5, 2]]]),
        ([[1, 3, 4], [5, 5]], [[True, 3, 4], [[5, 2]]]),
    ],
    ids=["float", "true"],
)
def test_invalid_edges_round_trip(
    tmp_path: Path, chunks: list[list[int]], stored: list[Any]
) -> None:
    """A store whose rectilinear chunk grid holds the float or `true` edges zarr-python
    wrote opens silently and reads its data. Those edges are read as the values they
    equal, so a write stores its chunks and leaves the document as it was stored."""
    path = tmp_path / "rectilinear.zarr"
    data = np.arange(80, dtype="int16").reshape(8, 10)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        zarr.create_array(path, shape=data.shape, chunks=chunks, dtype="int16")[...] = data
        _rewrite_doc(
            path, 3, lambda doc: doc["chunk_grid"]["configuration"].update(chunk_shapes=stored)
        )
        arr = _open_strictly(path, mode="a")
        np.testing.assert_array_equal(arr[...], data)
        arr[0, 0] = -1
        written = json.loads((path / "zarr.json").read_text())["chunk_grid"]["configuration"]
        assert json.dumps(written["chunk_shapes"]) == json.dumps(stored)
        data[0, 0] = -1
        np.testing.assert_array_equal(_open_strictly(path)[...], data)


def test_v2_constructor_rejects_chunks_of_wrong_length() -> None:
    with pytest.raises(ValueError, match="`chunks` has length 1, but `shape` has length 2"):
        ArrayV2Metadata(shape=(4, 4), chunks=(2,), dtype=Int16(), fill_value=0, order="C")


def _v2_metadata(chunks: Any) -> ArrayV2Metadata:
    return ArrayV2Metadata(shape=(4,), chunks=chunks, dtype=Int16(), fill_value=0, order="C")


def _rectilinear(chunk_shapes: tuple[Any, ...]) -> RectilinearChunkGridMetadata:
    with zarr.config.set({"array.rectilinear_chunks": True}):
        return RectilinearChunkGridMetadata(chunk_shapes=chunk_shapes)


def _rectilinear_from_dict(chunk_shapes: list[Any]) -> RectilinearChunkGridMetadata:
    with zarr.config.set({"array.rectilinear_chunks": True}):
        return RectilinearChunkGridMetadata.from_dict(
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": chunk_shapes},
            }
        )


def _second_edge(grid: RectilinearChunkGridMetadata) -> int:
    edges = grid.chunk_shapes[0]
    assert not isinstance(edges, int)
    return edges.size_of(1)


CHUNK_EDGE_SITES: dict[str, Callable[[Any], object]] = {
    "regular": lambda size: RegularChunkGridMetadata(chunk_shape=(size,)).chunk_shape[0],
    "rectilinear-bare": lambda size: _rectilinear((size,)).chunk_shapes[0],
    "rectilinear-edge": lambda size: _second_edge(_rectilinear(((4, size),))),
    "rectilinear-bare-json": lambda size: _rectilinear_from_dict([size]).chunk_shapes[0],
    "rectilinear-edge-json": lambda size: _second_edge(_rectilinear_from_dict([[4, size]])),
    "rectilinear-rle-json": lambda size: _second_edge(_rectilinear_from_dict([[[size, 2]]])),
}
"""Each place chunk grid metadata reads a chunk edge length, returning the edge it read."""


@pytest.mark.parametrize("site", CHUNK_EDGE_SITES)
@pytest.mark.parametrize(
    ("size", "expected"),
    [(4, 4), (True, 1)],
    ids=["int", "bool"],
)
def test_metadata_reads_integer_chunk_edge(site: str, size: object, expected: int) -> None:
    """Chunk grid metadata reads an `int` or a `bool` as the `int` chunk edge length it
    equals."""
    edge = CHUNK_EDGE_SITES[site](size)
    assert type(edge) is int
    assert edge == expected


@pytest.mark.parametrize("site", CHUNK_EDGE_SITES)
@pytest.mark.parametrize(
    "size",
    [4.0, np.float64(4.0), 4.5, float("inf"), "4", None, np.int64(4)],
    ids=["float", "numpy-float", "fractional", "inf", "str", "none", "numpy-int"],
)
def test_metadata_rejects_non_integer_chunk_edge(site: str, size: object) -> None:
    """A chunk edge length in metadata built in code is an `int`: a float is rejected,
    even an integral one (stored documents with integral floats are read by the
    repairs), and so is a NumPy integer, as zarr 3.4.0 rejected one."""
    with pytest.raises(
        TypeError,
        match=re.escape(f"Dimension 0: chunk edge length must be an int, got {size!r}"),
    ):
        CHUNK_EDGE_SITES[site](size)


@pytest.mark.parametrize("site", CHUNK_EDGE_SITES)
@pytest.mark.parametrize("size", [0, False, -1])
def test_metadata_rejects_chunk_edge_below_one(site: str, size: int) -> None:
    """Chunk grid metadata built in code is strict: a chunk edge length below 1 is
    rejected, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        with pytest.raises(
            ValueError, match=f"Dimension 0: chunk edge length must be >= 1, got {size}"
        ):
            CHUNK_EDGE_SITES[site](size)


@pytest.mark.parametrize("chunk_shape", [4, np.int64(4), None, "44", {"4": 4}])
def test_regular_chunk_grid_rejects_chunk_shape_not_a_sequence(chunk_shape: Any) -> None:
    """A regular chunk shape is an iterable of chunk edge lengths, but not a string or a
    mapping, which is rejected as a whole, not entry by entry."""
    with pytest.raises(
        TypeError,
        match=re.escape(
            f"A chunk shape must be an iterable of chunk edge lengths, got {chunk_shape!r}"
        ),
    ):
        RegularChunkGridMetadata(chunk_shape=chunk_shape)


def _sharding_chunk_shape(chunks: Any) -> tuple[tuple[int, ...], object]:
    codec = ShardingCodec(chunk_shape=chunks)
    configuration = cast("dict[str, JSON]", codec.to_dict()["configuration"])
    return codec.chunk_shape, configuration["chunk_shape"]


CHUNK_SHAPE_SITES: dict[str, Callable[[Any], tuple[tuple[int, ...], object]]] = {
    "v2": lambda chunks: ((md := _v2_metadata(chunks)).chunks, md.to_dict()["chunks"]),
    "sharding-inner": _sharding_chunk_shape,
}
"""`ArrayV2Metadata` and `ShardingCodec` read a chunk shape as an array shape, returning
the chunk shape and the value `to_dict` writes for it."""


@pytest.mark.parametrize("site", CHUNK_SHAPE_SITES)
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ((4,), (4,)),
        ([4], (4,)),
        (4, (4,)),
        (np.int64(4), (4,)),
        ((np.int64(4),), (4,)),
        (np.array([4]), (4,)),
        ((True,), (1,)),
        (range(4, 5), (4,)),
    ],
)
def test_chunk_shape_read_as_array_shape(
    site: str, chunks: object, expected: tuple[int, ...]
) -> None:
    """`ArrayV2Metadata` and `ShardingCodec` read their chunk shape as `parse_shapelike`
    reads an array shape: an integer or an iterable of integers, including NumPy
    integers and bools."""
    parsed, written = CHUNK_SHAPE_SITES[site](chunks)
    assert parsed == expected
    assert all(type(size) is int for size in parsed)
    assert written == expected


@pytest.mark.parametrize("chunks", [(0,), (False,)])
def test_v2_chunk_size_zero_written_as_given(chunks: tuple[Any, ...]) -> None:
    """`ArrayV2Metadata` accepts a chunk size of 0 and writes it back as given; reading
    a stored 0 is `zarr.core.metadata.repair`' business. `ShardingCodec` rejects one."""
    metadata = _v2_metadata(chunks)
    assert metadata.chunks == (0,)
    assert metadata.to_dict()["chunks"] == (0,)


@pytest.mark.parametrize("site", CHUNK_SHAPE_SITES)
def test_chunk_shape_read_as_array_shape_rejects_negative(site: str) -> None:
    with pytest.raises(ValueError, match="Expected all values to be non-negative"):
        CHUNK_SHAPE_SITES[site]((-1,))


@pytest.mark.parametrize("site", CHUNK_SHAPE_SITES)
@pytest.mark.parametrize("chunks", [(4.0,), "4", None])
def test_chunk_shape_read_as_array_shape_rejects_non_integer(site: str, chunks: object) -> None:
    with pytest.raises(TypeError, match="Expected an"):
        CHUNK_SHAPE_SITES[site](chunks)


def _rewrite_doc(path: Path, zarr_format: Literal[2, 3], edit: Any) -> None:
    doc_path = path / (".zarray" if zarr_format == 2 else "zarr.json")
    doc = json.loads(doc_path.read_text())
    edit(doc)
    doc_path.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("zarr_format", "shape", "stored", "inner", "expected", "warns"),
    [
        (2, (0, 4), [0, 4], None, (1, 4), False),
        (3, (5,), [True], None, (1,), False),
        (3, (10,), [0], (4,), (4,), True),
    ],
    ids=["v2-empty-2d", "v3-true", "v3-sharded-grown"],
)
def test_legacy_chunk_size_round_trip(
    tmp_path: Path,
    zarr_format: Literal[2, 3],
    shape: tuple[int, ...],
    stored: list[Any],
    inner: tuple[int, ...] | None,
    expected: tuple[int, ...],
    warns: bool,
) -> None:
    """A store whose metadata holds a chunk size written by older software opens (with a
    warning where a non-empty axis was stored with chunk size 0), reads and appends under
    the repaired grid, and re-saves valid metadata."""
    path = tmp_path / "legacy.zarr"
    arr = zarr.create_array(
        store=path,
        shape=shape,
        chunks=inner or expected,
        shards=expected if inner else None,
        dtype="int16",
        fill_value=0,
        zarr_format=zarr_format,
    )
    data = np.arange(np.prod(shape), dtype="int16").reshape(shape)
    arr[...] = data

    def store_legacy(doc: dict[str, Any]) -> None:
        if zarr_format == 2:
            doc["chunks"] = stored
        else:
            doc["chunk_grid"]["configuration"]["chunk_shape"] = stored

    _rewrite_doc(path, zarr_format, store_legacy)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", ZarrUserWarning)
        arr = zarr.open_array(store=path, mode="a")
    assert [
        re.match(r"^Array '.*legacy\.zarr': .* is read as", str(w.message)) is not None
        for w in record
    ] == [True] * warns
    assert (arr.shards or arr.chunks) == expected
    np.testing.assert_array_equal(arr[...], data)

    block = np.full((2, *shape[1:]), 7, dtype="int16")
    arr.append(block)
    arr.update_attributes({})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        reopened = zarr.open_array(store=path)
    np.testing.assert_array_equal(reopened[...], np.concatenate([data, block]))


@pytest.mark.parametrize(
    ("zarr_format", "shape", "inner", "expected"),
    [(2, (3,), None, (1,)), (3, (3,), None, (1,)), (3, (10,), (4,), (4,))],
    ids=["v2", "v3", "v3-sharded"],
)
@pytest.mark.parametrize("api", ["sync", "async", "async-concurrent"])
def test_write_stores_repaired_metadata_first(
    tmp_path: Path,
    zarr_format: Literal[2, 3],
    shape: tuple[int, ...],
    inner: tuple[int, ...] | None,
    expected: tuple[int, ...],
    api: str,
) -> None:
    """Writing chunks to an array read from a repaired document first stores the
    repaired metadata, so readers that do not repair (or read it differently) see
    the chunks the write stored."""
    path = tmp_path / "legacy.zarr"
    zarr.create_array(
        store=path,
        shape=shape,
        chunks=inner or expected,
        shards=expected if inner else None,
        dtype="int16",
        fill_value=0,
        zarr_format=zarr_format,
    )
    _rewrite_doc(
        path,
        zarr_format,
        lambda doc: (
            doc.update(chunks=[0])
            if zarr_format == 2
            else doc["chunk_grid"]["configuration"].update(chunk_shape=[0])
        ),
    )
    data = np.arange(1, shape[0] + 1, dtype="int16")
    with pytest.warns(ZarrUserWarning, match="is read as"):
        arr = zarr.open_array(store=path, mode="r+")
    if api == "sync":
        arr[:] = data
    elif api == "async":
        sync(arr.async_array.setitem(slice(None), data))
    else:

        async def write_twice() -> None:
            # Both writes find the metadata not yet stored, and both store it.
            await asyncio.gather(*(arr.async_array.setitem(slice(None), data) for _ in "ab"))

        sync(write_twice())

    assert arr.metadata._stored_document is None
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        reopened = zarr.open_array(store=path, mode="r")
    assert (reopened.shards or reopened.chunks) == expected
    np.testing.assert_array_equal(reopened[...], data)


def _legacy_array(path: Path, zarr_format: Literal[2, 3]) -> None:
    """Store an array of shape (3,) whose stored chunk shape is `[0]`."""
    zarr.create_array(store=path, shape=(3,), chunks=(3,), dtype="int16", zarr_format=zarr_format)
    _rewrite_doc(
        path,
        zarr_format,
        lambda doc: (
            doc.update(chunks=[0])
            if zarr_format == 2
            else doc["chunk_grid"]["configuration"].update(chunk_shape=[0])
        ),
    )


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_stale_handle_write_keeps_newer_metadata(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """A handle read from a repaired document stores the repair of what the store
    holds when it first writes chunks; if another handle stored valid metadata since,
    it stores no metadata and writes only its chunks."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        stale = zarr.open_array(store=path, mode="r+")
    with pytest.warns(ZarrUserWarning, match="is read as"):
        other = zarr.open_array(store=path, mode="r+")
    other.append(np.arange(1, 7, dtype="int16"))
    other.attrs["x"] = 1

    stale[0] = 9

    assert stale.metadata._stored_document is None
    reopened = _open_strictly(path)
    assert reopened.shape == (9,)
    assert reopened.attrs.asdict() == {"x": 1}
    np.testing.assert_array_equal(reopened[...], [9, 0, 0, 1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_stale_handle_write_keeps_valid_document_as_written(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """If the document the store holds when a handle read from a repaired document
    first writes chunks needs no repair, it is left as written, even where zarr would
    encode the same metadata differently (as another implementation may have written it)."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        stale = zarr.open_array(store=path, mode="r+")
    # Valid metadata for the same array, as another writer might store it: chunk size
    # 1, without the optional members zarr writes, as compact JSON.
    doc_path = path / (".zarray" if zarr_format == 2 else "zarr.json")
    doc = json.loads(doc_path.read_text())
    for optional in ("dimension_separator", "attributes", "storage_transformers"):
        doc.pop(optional, None)
    _stored_chunks(doc)[0] = 1
    doc_path.write_text(json.dumps(doc, separators=(",", ":")))
    written = doc_path.read_bytes()

    stale[0] = 9

    assert doc_path.read_bytes() == written
    np.testing.assert_array_equal(_open_strictly(path)[...], [9, 0, 0])


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_recreate_hint_recipe(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """The recipe the warning gives for an array read from a stored chunk size of 0
    recreates it with the chunk shape asked for, keeping its data type, fill value,
    attributes and codecs, and the array then reopens without a warning."""
    path = tmp_path / "legacy.zarr"
    zarr.create_array(
        store=path,
        shape=(3,),
        chunks=(3,),
        dtype="int16",
        fill_value=7,
        attributes={"units": "m"},
        zarr_format=zarr_format,
    )
    _rewrite_doc(
        path,
        zarr_format,
        lambda doc: (
            doc.update(chunks=[0])
            if zarr_format == 2
            else doc["chunk_grid"]["configuration"].update(chunk_shape=[0])
        ),
    )
    recipe = (
        "`zarr.from_array(array.store, name=array.path, data=array, chunks=<chunk shape>, "
        "overwrite=True, write_data=False)`"
    )
    with pytest.warns(ZarrUserWarning, match=re.escape(recipe)):
        array = zarr.open_array(store=path, mode="r+")

    zarr.from_array(
        array.store, name=array.path, data=array, chunks=(2,), overwrite=True, write_data=False
    )

    reopened = _open_strictly(path)
    assert reopened.chunks == (2,)
    assert reopened.dtype == array.dtype
    assert reopened.fill_value == 7
    assert reopened.attrs.asdict() == {"units": "m"}
    assert reopened.compressors == array.compressors
    assert reopened.filters == array.filters
    np.testing.assert_array_equal(reopened[...], [7, 7, 7])


def _store_zero(doc: dict[str, Any]) -> None:
    _stored_chunks(doc)[0] = 0


def _resize_to_10(doc: dict[str, Any]) -> None:
    doc["shape"] = [10]


def _store_chunk_size_3(doc: dict[str, Any]) -> None:
    _stored_chunks(doc)[0] = 3


def _halve_inner_chunk_shape(doc: dict[str, Any]) -> None:
    doc["codecs"][0]["configuration"]["chunk_shape"] = [2]


@pytest.mark.parametrize(
    ("zarr_format", "sharded", "change"),
    [
        (2, False, _store_chunk_size_3),
        (3, False, _store_chunk_size_3),
        (3, True, _halve_inner_chunk_shape),
    ],
    ids=["v2-chunk-size", "v3-chunk-size", "v3-sharded-inner-chunk-shape"],
)
def test_stale_handle_write_after_chunk_grid_change_raises(
    tmp_path: Path,
    zarr_format: Literal[2, 3],
    sharded: bool,
    change: Callable[[dict[str, Any]], None],
) -> None:
    """If the document the store holds when a handle read from a repaired document
    first writes chunks lays out chunks differently from the handle's metadata (another
    writer stored a different chunk size, or changed the inner chunk shape), the handle's
    chunks would not be found under it: the write raises and stores nothing."""
    path = tmp_path / "legacy.zarr"
    if sharded:
        zarr.create_array(store=path, shape=(3,), chunks=(4,), shards=(4,), dtype="int16")
        _rewrite_doc(path, 3, _store_zero)
    else:
        _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        stale = zarr.open_array(store=path, mode="r+")
    _rewrite_doc(path, zarr_format, change)
    documents = {p.name: p.read_bytes() for p in path.iterdir()}

    with pytest.raises(ValueError, match="has changed since this array was opened; reopen"):
        stale[0:3] = [7, 8, 9]

    assert stale.metadata._stored_document is not None
    assert {p.name: p.read_bytes() for p in path.iterdir()} == documents


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_stale_handle_write_after_resize_keeping_zero(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """A stored chunk size of 0 is read as 1 however long the axis is, so a resize by
    software that kept it lays out chunks as the handle does: the handle's first write
    stores the repair of the resized document, then its chunks."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        stale = zarr.open_array(store=path, mode="r+")
    _rewrite_doc(path, zarr_format, _resize_to_10)

    stale[0:3] = [7, 8, 9]

    reopened = _open_strictly(path)
    assert (reopened.shape, reopened.chunks) == ((10,), (1,))
    np.testing.assert_array_equal(reopened[...], [7, 8, 9, 0, 0, 0, 0, 0, 0, 0])


def _set_attribute(array: AnyArray) -> None:
    array.attrs["x"] = 1


def _grow(array: AnyArray) -> None:
    array.resize((9,))


@pytest.mark.parametrize("operation", [_set_attribute, _grow], ids=["attrs", "resize"])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_failed_metadata_save_keeps_stored_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    zarr_format: Literal[2, 3],
    operation: Callable[[AnyArray], None],
) -> None:
    """If storing an array's metadata fails, the array still stands for the document
    the store holds, which still needs its repair."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    doc_name = ".zarray" if zarr_format == 2 else "zarr.json"
    with pytest.warns(ZarrUserWarning, match="is read as"):
        arr = zarr.open_array(store=path, mode="r+")
    stored = (path / doc_name).read_bytes()
    original_set = LocalStore.set

    async def failing_set(self: LocalStore, key: str, *args: Any, **kwargs: Any) -> None:
        if key == doc_name:
            raise OSError(f"cannot store {key}")
        await original_set(self, key, *args, **kwargs)

    monkeypatch.setattr(LocalStore, "set", failing_set)

    with pytest.raises(OSError, match=f"cannot store {re.escape(doc_name)}"):
        operation(arr)

    assert arr.metadata._stored_document is not None
    assert (path / doc_name).read_bytes() == stored


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_write_without_stored_document(zarr_format: Literal[2, 3]) -> None:
    """An array read from a repaired document that no store holds (as
    `AsyncArray.from_dict` builds one) writes its chunks as any array does: there is no
    stored document to repair."""
    store = MemoryStore()
    doc = _v2_doc([3], [0]) if zarr_format == 2 else _v3_doc([3], [0])
    with pytest.warns(ZarrUserWarning, match="is read as"):
        array = zarr.Array(AsyncArray.from_dict(StorePath(store), doc))
    repaired = array.metadata._stored_document is not None

    array[:] = [1, 2, 3]

    assert (repaired, array.metadata._stored_document) == (True, None)
    np.testing.assert_array_equal(array[:], [1, 2, 3])
    assert not [key for key in store._store_dict if key.endswith((".zarray", "zarr.json"))]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_respelled_document_write_stores_only_chunks(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """A document whose repair only respells a value (a stored chunk size `true`, read
    as 1 as zarr read it before) moves no chunks, so a write stores its chunks and no
    metadata: in a `ZipStore`, which cannot replace an entry, the write adds no second
    metadata entry and gives no warning."""
    path = tmp_path / "legacy.zip"
    doc = _v2_doc([4, 4], [True, 4]) if zarr_format == 2 else _v3_doc([4, 4], [True, 4])
    name = ".zarray" if zarr_format == 2 else "zarr.json"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, json.dumps(doc))
    store = zarr.storage.ZipStore(path, mode="a")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        array = zarr.open_array(store, mode="a")
        array[0] = 5
    store.close()

    entries = [info.filename for info in zipfile.ZipFile(path).infolist()]
    assert entries.count(name) == 1
    assert len(entries) == 2
    np.testing.assert_array_equal(
        zarr.open_array(zarr.storage.ZipStore(path, mode="r"))[0], [5, 5, 5, 5]
    )


@pytest.mark.parametrize(
    "codec",
    [
        ShardingCodec(chunk_shape=(1,)),
        {
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [np.int64(2)],
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "crc32c"},
                ],
                "index_location": "end",
            },
        },
    ],
    ids=["codec-instance", "numpy-integer"],
)
def test_from_dict_keeps_values_that_are_not_json(codec: Any) -> None:
    """`from_dict` takes metadata built in code as well as stored documents, so the
    repairs read values that are not JSON (codec instances, NumPy integers) as they are,
    without encoding them, and the constructors read them as before."""
    doc: dict[str, Any] = _v3_doc([4], [4])
    doc["codecs"] = [codec]
    metadata = ArrayV3Metadata.from_dict(doc)
    assert metadata._stored_document is None
    assert isinstance(metadata.codecs[0], ShardingCodec)


@pytest.mark.parametrize(("shape", "expected"), [((0,), (1,)), ((3,), (1,))])
def test_array_from_metadata_with_chunk_size_zero(shape: tuple[int], expected: tuple[int]) -> None:
    """`ArrayV2Metadata` accepts a chunk size of 0, as a stored document may hold it. An
    array built from such metadata reads it as the repairs read that document, silently
    (no data was read or written under it): `create_hierarchy` stores the metadata as
    given and yields such an array, which stores the repair before its first write."""
    metadata = ArrayV2Metadata(shape=shape, chunks=(0,), dtype=Int16(), fill_value=0, order="C")
    store = MemoryStore()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        nodes = dict(zarr.create_hierarchy(store=store, nodes={"a": metadata}))
    array = nodes["a"]
    assert isinstance(array, zarr.Array)
    assert array.chunks == expected
    assert json.loads(store._store_dict["a/.zarray"].to_bytes())["chunks"] == [0]

    array[...] = 1

    # Writing an empty selection stores no chunks, so it stores no metadata either.
    resaved = list(expected) if array.size else [0]
    assert json.loads(store._store_dict["a/.zarray"].to_bytes())["chunks"] == resaved
    np.testing.assert_array_equal(zarr.open_array(store, path="a")[...], np.ones(shape))


def test_array_from_metadata_with_numpy_scalar_codec_configuration() -> None:
    """An array is built from metadata whose codec configuration holds NumPy scalars
    (which are not JSON values), as zarr always built one."""
    array = zarr.create_array(
        MemoryStore(), shape=(4,), chunks=(2,), dtype="f8", filters=[Quantize(digits=3, dtype="f8")]
    )
    assert isinstance(array.metadata, ArrayV3Metadata)
    # The codec keeps its configuration as given, though it is typed as JSON.
    digits = cast("JSON", np.int64(3))
    codecs = (Quantize(digits=digits, dtype="f8"), *array.metadata.codecs[1:])
    metadata = dataclasses.replace(array.metadata, codecs=codecs)

    assert AsyncArray(metadata, StorePath(MemoryStore())).metadata is metadata


def _rewrite_consolidated(
    path: Path, zarr_format: Literal[2, 3], name: str, edit: Callable[[dict[str, Any]], None]
) -> None:
    """Edit the document of the member `name` in the consolidated metadata at `path`."""
    if zarr_format == 2:
        document = json.loads((path / ".zmetadata").read_text())
        edit(document["metadata"][f"{name}/.zarray"])
        (path / ".zmetadata").write_text(json.dumps(document))
    else:
        _rewrite_doc(path, 3, lambda doc: edit(doc["consolidated_metadata"]["metadata"][name]))


def _consolidated_member(path: Path, zarr_format: Literal[2, 3], name: str) -> Any:
    if zarr_format == 2:
        return json.loads((path / ".zmetadata").read_text())["metadata"][f"{name}/.zarray"]
    return json.loads((path / "zarr.json").read_text())["consolidated_metadata"]["metadata"][name]


def _flagged_consolidated_group(path: Path, zarr_format: Literal[2, 3], member: str) -> None:
    """A group whose consolidated copy of the array `member` holds the stored chunk size
    0, and whose array `b` is valid."""
    group = zarr.open_group(path, mode="w", zarr_format=zarr_format)
    parent, _, name = member.rpartition("/")
    (group.require_group(parent) if parent else group).create_array(
        name, shape=(3,), chunks=(3,), dtype="int16"
    )
    group.create_array("b", shape=(1,), chunks=(1,), dtype="int16")
    zarr.consolidate_metadata(path)
    _rewrite_consolidated(path, zarr_format, member, _store_zero)


def _record_store_access(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record every `get` and `set` of a `LocalStore`, as `(method, key)`."""
    accesses: list[tuple[str, str]] = []
    for method in ("get", "set"):
        original = getattr(LocalStore, method)

        async def recording(
            self: LocalStore,
            key: str,
            *args: Any,
            _method: str = method,
            _original: Any = original,
            **kwargs: Any,
        ) -> Any:
            accesses.append((_method, key))
            return await _original(self, key, *args, **kwargs)

        monkeypatch.setattr(LocalStore, method, recording)
    return accesses


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("member", ["a", "g/a"])
@pytest.mark.parametrize("operation", ["attrs", "update_attributes_async", "delete-member"])
def test_group_write_stores_repaired_consolidated_member_as_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    zarr_format: Literal[2, 3],
    member: str,
    operation: str,
) -> None:
    """A group write stores only the group's own documents, reading none: it reads and
    writes no member document, and stores the consolidated copy of a member read from a
    document that had to be repaired exactly as it was stored, so every reader of the
    consolidated metadata reads that member as repaired again."""
    path = tmp_path / "group.zarr"
    _flagged_consolidated_group(path, zarr_format, member)
    stored = json.dumps(_consolidated_member(path, zarr_format, member))
    with pytest.warns(ZarrUserWarning, match="is read as"):
        group = zarr.open_group(path, mode="r+", use_consolidated=True)
    accesses = _record_store_access(monkeypatch)

    if operation == "attrs":
        group.attrs["x"] = 1
    elif operation == "update_attributes_async":
        sync(group.update_attributes_async({"x": 1}))
    else:
        del group["b"]

    own = {"zarr.json"} if zarr_format == 3 else {".zgroup", ".zattrs", ".zmetadata"}
    assert {method for method, _ in accesses} == {"set"}
    assert {key for _, key in accesses} == own
    assert json.dumps(_consolidated_member(path, zarr_format, member)) == stored
    with pytest.warns(ZarrUserWarning, match="is read as"):
        zarr.open_group(path, mode="r", use_consolidated=True)


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_concurrent_deletions_leave_no_repaired_member(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """Members deleted concurrently through one consolidated group handle stay deleted,
    also those read from documents that had to be repaired: no group write stores a
    member document."""
    path = tmp_path / "group.zarr"
    zarr.open_group(path, mode="w", zarr_format=zarr_format)
    for name in ("a", "b"):
        _legacy_array(path / name, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        zarr.consolidate_metadata(path)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        group = zarr.open_group(path, mode="r+", use_consolidated=True)

    async def delete_both() -> None:
        await asyncio.gather(*(group._async_group.delitem(name) for name in ("a", "b")))

    sync(delete_both())

    assert not (path / "a").exists()
    assert not (path / "b").exists()


def _consolidated_legacy_member(path: Path, zarr_format: Literal[2, 3]) -> Path:
    """A group whose array `a` is stored with chunk shape `[0]`, consolidated; the path
    of the array's own document."""
    zarr.open_group(path, mode="w", zarr_format=zarr_format)
    _legacy_array(path / "a", zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        zarr.consolidate_metadata(path)
    return path / "a" / (".zarray" if zarr_format == 2 else "zarr.json")


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_consolidated_repaired_member_stored_by_its_first_write(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """Consolidating a group copies the document of a member that had to be repaired as
    it is stored, and leaves that document as it is. The first chunk write through the
    consolidated metadata stores the member's repair before its chunks, the one write
    that stores it; consolidating again then copies the repair."""
    path = tmp_path / "group.zarr"
    document = _consolidated_legacy_member(path, zarr_format)
    legacy = document.read_bytes()
    assert json.dumps(_consolidated_member(path, zarr_format, "a")).encode() == legacy

    with pytest.warns(ZarrUserWarning, match="is read as"):
        array = zarr.open_group(path, mode="r+", use_consolidated=True)["a"]
    assert isinstance(array, zarr.Array)
    array[:] = [7, 8, 9]

    np.testing.assert_array_equal(_open_strictly(path / "a")[...], [7, 8, 9])
    zarr.consolidate_metadata(path)
    assert _stored_chunks(_consolidated_member(path, zarr_format, "a")) == [1]


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_consolidated_repaired_member_write_after_chunk_grid_change_raises(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """A member read from its consolidated copy, whose own document has since been
    stored with a different chunk size, would write chunks no reader finds: its first
    write raises and stores nothing."""
    path = tmp_path / "group.zarr"
    _consolidated_legacy_member(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        array = zarr.open_group(path, mode="r+", use_consolidated=True)["a"]
    assert isinstance(array, zarr.Array)
    _rewrite_doc(path / "a", zarr_format, _store_chunk_size_3)
    documents = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="has changed since this array was opened; reopen"):
        array[0:3] = [7, 8, 9]

    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == documents


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_consolidated_repaired_member_attributes_kept_by_group_write(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """Setting attributes of a member read from consolidated metadata stores the member's
    repaired document with them. A later write of the group, whose consolidated metadata
    shares the member's metadata, then stores that repair: the new attributes, not the
    legacy document as it was stored before."""
    path = tmp_path / "group.zarr"
    _consolidated_legacy_member(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        group = zarr.open_group(path, mode="r+", use_consolidated=True)

    group["a"].attrs["x"] = 1
    group.attrs["y"] = 2

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        attributes = dict(zarr.open_group(path, mode="r", use_consolidated=True)["a"].attrs)
    assert attributes == {"x": 1}
    assert _stored_chunks(_consolidated_member(path, zarr_format, "a")) == [1]
    assert not [w for w in record if "is read as" in str(w.message)]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_repaired_metadata_keeps_the_document_it_read(zarr_format: Literal[2, 3]) -> None:
    """Metadata read from a document that had to be repaired keeps that document as it
    was read, whatever becomes of the caller's dict (or the objects in it, which the
    metadata's attributes may hold): consolidated metadata stores it as read."""
    doc = _v2_doc([0], [0]) if zarr_format == 2 else _v3_doc([0], [0])
    doc["attributes"] = {"k": [1]}
    read = json.loads(json.dumps(doc))
    metadata_cls = ArrayV2Metadata if zarr_format == 2 else ArrayV3Metadata
    metadata = metadata_cls.from_dict(doc)

    cast("list[int]", metadata.attributes["k"]).append(2)
    doc["shape"] = [4]

    assert ConsolidatedMetadata(metadata={"a": metadata}).to_dict()["metadata"] == {"a": read}


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_empty_write_stores_no_metadata(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """A write of an empty selection stores no chunks, so it stores no metadata either."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    documents = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.warns(ZarrUserWarning, match="is read as"):
        array = zarr.open_array(store=path, mode="r+")

    array[0:0] = np.empty(0, dtype="int16")

    assert array.metadata._stored_document is not None
    assert {p.name: p.read_bytes() for p in path.iterdir()} == documents


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_from_dict_names_array(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """`AsyncArray.from_dict` names the array at its store path in the repair warning."""
    store_path = sync(make_store_path(tmp_path / "legacy.zarr"))
    doc = _v2_doc([4], [0]) if zarr_format == 2 else _v3_doc([4], [0])
    with pytest.warns(ZarrUserWarning, match=f"^Array {re.escape(repr(str(store_path)))}: "):
        AsyncArray.from_dict(store_path, doc)


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_legacy_chunk_size_consolidated(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """Consolidated metadata goes through the same repair as the arrays' own documents,
    with one warning naming each array by its path; re-saving the arrays and
    consolidating again leaves a group that opens without a warning."""
    path = tmp_path / "group.zarr"
    group = zarr.open_group(path, mode="w", zarr_format=zarr_format)
    names = ("a", "b")
    for name in names:
        group.create_array(name, shape=(2,), chunks=(2,), dtype="int32")
    zarr.consolidate_metadata(path)

    # What zarr-python wrote for `chunks=(0,)`, in both copies.
    for name in names:
        if zarr_format == 2:
            _rewrite_doc(path / name, 2, lambda doc: doc.update(chunks=[0]))
            zmetadata = json.loads((path / ".zmetadata").read_text())
            zmetadata["metadata"][f"{name}/.zarray"]["chunks"] = [0]
            (path / ".zmetadata").write_text(json.dumps(zmetadata))
        else:
            _rewrite_doc(
                path / name,
                3,
                lambda doc: doc["chunk_grid"]["configuration"].update(chunk_shape=[0]),
            )
            _rewrite_doc(
                path,
                3,
                lambda doc, name=name: doc["consolidated_metadata"]["metadata"][name]["chunk_grid"][
                    "configuration"
                ].update(chunk_shape=[0]),
            )

    for use_consolidated in (True, False):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always", ZarrUserWarning)
            group = zarr.open_group(path, mode="r+", use_consolidated=use_consolidated)
            arrays = [group[name] for name in names]
        assert all("zarr.consolidate_metadata" in str(w.message) for w in record)
        assert sorted(str(w.message).split(": ")[0] for w in record) == [
            f"Array '{group.store_path / name}'" for name in names
        ]
    for array in arrays:
        assert isinstance(array, zarr.Array)
        assert array.chunks == (1,)
        array.update_attributes({})
    zarr.consolidate_metadata(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        warnings.filterwarnings("ignore", "Consolidated metadata is currently not part")
        for use_consolidated in (True, False):
            reopened = zarr.open_group(path, mode="r", use_consolidated=use_consolidated)
            for name in names:
                array = reopened[name]
                assert isinstance(array, zarr.Array)
                assert array.chunks == (1,)


# A document copied verbatim from a store that zarr 3.2.1 wrote for
# `create_array(shape=(6, 20), chunks=(2, (5, 10, 5)), dtype="float32")`.
MIXED_REGULAR_GRID_DOC = """{
  "shape": [6, 20],
  "data_type": "float32",
  "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, [5, 10, 5]]}},
  "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
  "fill_value": 0.0,
  "codecs": [
    {"name": "bytes", "configuration": {"endian": "little"}},
    {"name": "zstd", "configuration": {"level": 0, "checksum": false}}
  ],
  "attributes": {},
  "zarr_format": 3,
  "node_type": "array",
  "storage_transformers": []
}"""


def _mixed_doc(shape: list[int], chunk_shape: list[Any]) -> dict[str, JSON]:
    doc: dict[str, JSON] = json.loads(MIXED_REGULAR_GRID_DOC)
    doc["shape"] = shape
    doc["chunk_grid"] = {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}
    return doc


@pytest.mark.parametrize(
    ("doc", "expected", "warning"),
    [
        (json.loads(MIXED_REGULAR_GRID_DOC), (2, (5, 10, 5)), r"^The stored chunk grid .* \[1\]"),
        (
            _mixed_doc([6, 20, 4], [2, [5, 10, 5], [1, 3]]),
            (2, (5, 10, 5), (1, 3)),
            r"^The stored chunk grid .* in dimensions \[1, 2\]",
        ),
        (_mixed_doc([6, 20], [2, [20]]), (2, (20,)), r"^The stored chunk grid .* \[1\]"),
        (_mixed_doc([6, 12], [2, [5, 10, 5]]), (2, (5, 10, 5)), r"^The stored chunk grid"),
        (_mixed_doc([0, 20], [2, [5, 10, 5]]), (2, (5, 10, 5)), r"^The stored chunk grid"),
        (_mixed_doc([6, 0], [2, [5, 10, 5]]), (2, (5, 10, 5)), r"^The stored chunk grid"),
        # JSON true is read as 1 silently; only the grid reading warns.
        (_mixed_doc([6, 20], [True, [5, 10, 5]]), (1, (5, 10, 5)), r"^The stored chunk grid"),
        (_mixed_doc([6, 20], [2, [5.0, 10.0, 5.0]]), (2, (5, 10, 5)), r"^The stored chunk grid"),
        (
            _mixed_doc([4, 10_000], [0, [10] * 1000]),
            (1, (10,) * 1000),
            r"^The stored chunk shape \[0, \[10, 10, .*\.\.\. is invalid: .* read as \[1, \[10, .*\.\.\.,",
        ),
    ],
    ids=[
        "written",
        "3d",
        "one-edge",
        "shrunk",
        "empty-int-axis",
        "empty-edge-axis",
        "true",
        "float-edges",
        "long",
    ],
)
def test_read_edge_lists_in_regular_grid(
    doc: dict[str, JSON], expected: tuple[int | tuple[int, ...], ...], warning: str
) -> None:
    """A `regular` chunk grid whose chunk shape mixes chunk sizes with lists of chunk
    edge lengths is read as the rectilinear chunk grid it describes, without the
    rectilinear chunks flag. `from_dict` warns once, naming the array and the axes,
    quoting a bounded part of the chunk shape, and saying that re-saving requires the
    flag."""
    with (
        zarr.config.set({"array.rectilinear_chunks": False}),
        warnings.catch_warnings(record=True) as record,
    ):
        warnings.simplefilter("always")
        metadata = ArrayV3Metadata.from_dict(doc, path="group/array")
    assert metadata.chunk_grid == RectilinearChunkGridMetadata(chunk_shapes=expected)
    [message] = [str(w.message) for w in record]
    assert re.search(warning, message.removeprefix("Array 'group/array': "))
    assert message.startswith("Array 'group/array': ")
    assert (
        "Re-saving the metadata stores that rectilinear chunk grid, so each step that "
        "follows requires `zarr.config.set({'array.rectilinear_chunks': True})`. "
    ) in message
    assert message.endswith(RESAVE_HINT)
    # The 1000-edge list is abbreviated: the message is two sentences and two hints, not
    # a dump of the edges.
    assert len(message) < 1600


def _rejected_without_warning(doc: dict[str, JSON]) -> pytest.ExceptionInfo[Exception]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        with pytest.raises((TypeError, ValueError)) as info:
            ArrayV3Metadata.from_dict(doc)
    return info


def test_regular_grid_of_only_edge_lists_rejected() -> None:
    """A regular chunk shape made only of edge lists was never stored (a rectilinear
    chunk grid was), so it is not read as rectilinear."""
    info = _rejected_without_warning(_mixed_doc([6, 20], [[1, 5], [5, 10, 5]]))
    assert info.match(re.escape("Dimension 0: chunk edge length must be an int, got [1, 5]"))


def test_run_length_encoded_edges_in_regular_grid_rejected() -> None:
    """Run-length encoded edges were never stored in a regular chunk shape."""
    info = _rejected_without_warning(_mixed_doc([6, 20], [2, [[5, 2], 10]]))
    assert info.match(re.escape("Dimension 1: chunk edge length must be an int, got [[5, 2], 10]"))


@pytest.mark.parametrize("edge", [5.5, "5"], ids=["fractional", "string"])
def test_non_int_edge_in_regular_grid_rejected(edge: object) -> None:
    """An edge that is not an integer is reported as such, not blamed on its list."""
    info = _rejected_without_warning(_mixed_doc([6, 20], [2, [edge, 15]]))
    assert info.match(re.escape(f"Dimension 1: chunk edge length must be an int, got {edge!r}"))


def test_edge_below_one_in_regular_grid_rejected() -> None:
    info = _rejected_without_warning(_mixed_doc([6, 20], [2, [0, 20]]))
    assert info.match("Dimension 1: chunk edge length must be >= 1, got 0")


def test_short_edges_in_regular_grid_rejected() -> None:
    info = _rejected_without_warning(_mixed_doc([6, 20], [2, [5, 10]]))
    assert info.match("sum to 15 but array shape extent is 20")


def _store_mixed_array(path: Path) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Write the chunks of the verbatim document and the document itself at `path`."""
    data = np.arange(120, dtype="float32").reshape(6, 20)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        arr = zarr.create_array(path, shape=data.shape, chunks=(2, (5, 10, 5)), dtype="float32")
        arr[...] = data
    (path / "zarr.json").write_text(MIXED_REGULAR_GRID_DOC)
    return data


def _update_attributes(arr: zarr.Array[Any], data: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr.update_attributes({})
    return data


def _write(arr: zarr.Array[Any], data: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr[:2] = -data[:2]
    return np.concatenate([-data[:2], data[2:]])


@pytest.mark.parametrize("store_metadata", [_update_attributes, _write], ids=["re-save", "write"])
def test_edge_lists_in_regular_grid_round_trip(
    tmp_path: Path,
    store_metadata: Callable[[zarr.Array[Any], np.ndarray[Any, Any]], np.ndarray[Any, Any]],
) -> None:
    """A store holding the verbatim document opens without the rectilinear chunks flag
    and reads its data. With the flag, re-saving the metadata, or writing chunks (which
    stores the metadata first), stores the rectilinear chunk grid, which then opens
    cleanly."""
    path = tmp_path / "mixed.zarr"
    data = _store_mixed_array(path)

    with (
        zarr.config.set({"array.rectilinear_chunks": False}),
        pytest.warns(ZarrUserWarning, match="read as that rectilinear chunk grid"),
    ):
        arr = zarr.open_array(path, mode="a")
    np.testing.assert_array_equal(arr[...], data)

    with zarr.config.set({"array.rectilinear_chunks": True}):
        expected = store_metadata(arr, data)
        assert json.loads((path / "zarr.json").read_text())["chunk_grid"] == {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": [2, [5, 10, 5]]},
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", ZarrUserWarning)
            reopened = zarr.open_array(path)
    np.testing.assert_array_equal(reopened[...], expected)


def _store_mixed_group(path: Path) -> None:
    """A group at `path` holding the verbatim document at `mixed` and a regular array
    `n`, with consolidated metadata that quotes the verbatim document."""
    group = zarr.open_group(path, mode="w")
    _store_mixed_array(path / "mixed")
    group.create_array("n", data=np.arange(4), chunks=(2,))
    with zarr.config.set({"array.rectilinear_chunks": True}):
        zarr.consolidate_metadata(path)
    group_doc = json.loads((path / "zarr.json").read_text())
    group_doc["consolidated_metadata"]["metadata"]["mixed"] = json.loads(MIXED_REGULAR_GRID_DOC)
    (path / "zarr.json").write_text(json.dumps(group_doc))


def _resize(path: Path) -> None:
    zarr.open_array(path / "mixed", mode="a").resize((6, 5))


def _write_chunks(path: Path) -> None:
    zarr.open_array(path / "mixed", mode="a")[...] = 1


def _delete_member(path: Path) -> None:
    del zarr.open_group(path, mode="a")["n"]


def _overwrite_hierarchy(path: Path) -> None:
    mixed = zarr.open_array(path / "mixed")
    list(zarr.create_hierarchy(store=LocalStore(path), nodes={"n": mixed.metadata}, overwrite=True))


def _overwrite_with_create(path: Path) -> None:
    zarr.create(shape=(4,), chunks=[[2, 2]], dtype="int64", store=path / "n", overwrite=True)


def _overwrite_with_create_array(path: Path) -> None:
    zarr.create_array(path / "n", shape=(4,), chunks=[[2, 2]], dtype="int64", overwrite=True)


def _set_group_attribute(path: Path) -> None:
    zarr.open_group(path, mode="a").attrs["x"] = 1


@pytest.mark.filterwarnings(
    "ignore:.*read as that rectilinear chunk grid:zarr.errors.ZarrUserWarning"
)
@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize(
    "action",
    [
        _resize,
        _write_chunks,
        _overwrite_hierarchy,
        _overwrite_with_create,
        _overwrite_with_create_array,
    ],
    ids=["resize", "write", "overwrite-hierarchy", "overwrite-create", "overwrite-create-array"],
)
def test_store_untouched_without_flag(tmp_path: Path, action: Callable[[Path], None]) -> None:
    """An operation that would store the rectilinear chunk grid read from the verbatim
    document fails without the flag before it deletes or writes anything."""
    path = tmp_path / "group.zarr"
    _store_mixed_group(path)
    stored = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    with (
        zarr.config.set({"array.rectilinear_chunks": False}),
        pytest.raises(ValueError, match="experimental and disabled by default"),
    ):
        action(path)
    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == stored


RECTILINEAR_GRID: dict[str, Any] = {
    "name": "rectilinear",
    "configuration": {"kind": "inline", "chunk_shapes": [2, [5, 10, 5]]},
}


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("member", ["mixed", "sub/mixed"])
def test_consolidate_edge_lists_in_regular_grid(tmp_path: Path, member: str) -> None:
    """Consolidating a group holding the verbatim document copies it as stored, with or
    without the flag, and leaves the member's document as it is, so the group opens and
    reads the member without the flag. Once the member's metadata is re-saved (which
    needs the flag), consolidating copies its rectilinear chunk grid."""
    path = tmp_path / "group.zarr"
    zarr.open_group(path, mode="w").create_group("sub")
    data = _store_mixed_array(path / member)
    for flag in (False, True):
        with (
            zarr.config.set({"array.rectilinear_chunks": flag}),
            pytest.warns(ZarrUserWarning, match="read as that rectilinear chunk grid"),
        ):
            zarr.consolidate_metadata(path)
        assert (path / member / "zarr.json").read_text() == MIXED_REGULAR_GRID_DOC
        assert _consolidated_member(path, 3, member) == json.loads(MIXED_REGULAR_GRID_DOC)
    with (
        zarr.config.set({"array.rectilinear_chunks": False}),
        pytest.warns(ZarrUserWarning, match="read as that rectilinear chunk grid"),
    ):
        mixed = zarr.open_group(path, mode="r")[member]
    assert isinstance(mixed, zarr.Array)
    np.testing.assert_array_equal(mixed[...], data)

    with zarr.config.set({"array.rectilinear_chunks": True}):
        with pytest.warns(ZarrUserWarning, match="read as that rectilinear chunk grid"):
            zarr.open_array(path / member, mode="a").update_attributes({})
        zarr.consolidate_metadata(path)
        assert _consolidated_member(path, 3, member)["chunk_grid"] == RECTILINEAR_GRID
        with warnings.catch_warnings():
            warnings.simplefilter("error", ZarrUserWarning)
            reopened = zarr.open_group(path, mode="r")[member]
    assert isinstance(reopened, zarr.Array)
    np.testing.assert_array_equal(reopened[...], data)


@pytest.mark.filterwarnings(
    "ignore:.*read as that rectilinear chunk grid:zarr.errors.ZarrUserWarning"
)
@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
@pytest.mark.parametrize("action", [_delete_member, _set_group_attribute], ids=["delete", "attrs"])
@pytest.mark.parametrize("flag", [False, True])
def test_group_write_stores_mixed_member_as_stored(
    tmp_path: Path, action: Callable[[Path], None], flag: bool
) -> None:
    """A group write, with or without the flag, stores the consolidated copy of the
    verbatim document as stored and leaves the member's own document as it is: the
    group opens and reads the member without the flag."""
    path = tmp_path / "group.zarr"
    _store_mixed_group(path)
    with zarr.config.set({"array.rectilinear_chunks": flag}):
        action(path)
    assert _consolidated_member(path, 3, "mixed") == json.loads(MIXED_REGULAR_GRID_DOC)
    assert (path / "mixed" / "zarr.json").read_text() == MIXED_REGULAR_GRID_DOC
    with zarr.config.set({"array.rectilinear_chunks": False}):
        mixed = zarr.open_group(path, mode="r", use_consolidated=True)["mixed"]
    assert isinstance(mixed, zarr.Array)
    assert mixed.read_chunk_sizes == ((2, 2, 2), (5, 10, 5))


@pytest.mark.filterwarnings("ignore:Consolidated metadata is currently not part:UserWarning")
def test_delete_member_without_flag_keeps_group(tmp_path: Path) -> None:
    """A deletion that would store a rectilinear chunk grid in the consolidated metadata
    fails without the flag before it deletes anything, and leaves the group listing the
    member."""
    path = tmp_path / "group.zarr"
    with zarr.config.set({"array.rectilinear_chunks": True}):
        group = zarr.open_group(path, mode="w")
        group.create_array("r", shape=(6, 20), chunks=(2, (5, 10, 5)), dtype="float32")
        group.create_array("n", shape=(2,), chunks=(1,), dtype="int8")
        zarr.consolidate_metadata(path)
        group = zarr.open_group(path, mode="a", use_consolidated=True)
    stored = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    with zarr.config.set({"array.rectilinear_chunks": False}):
        with pytest.raises(ValueError, match="experimental and disabled"):
            del group["n"]
    assert group.metadata.consolidated_metadata is not None
    assert sorted(group.metadata.consolidated_metadata.metadata) == ["n", "r"]
    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == stored
