import enum
import math
import pickle
import warnings
from typing import TYPE_CHECKING, Any, cast, get_args
from unittest.mock import AsyncMock

import numpy as np
import numpy.typing as npt
import pytest

import zarr
import zarr.api
import zarr.api.asynchronous
from zarr import Array
from zarr.abc.store import Store
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    ScaleOffset,
    ShardingCodec,
    TransposeCodec,
)
from zarr.codecs.numcodecs import CRC32, PackBits
from zarr.codecs.sharding import (
    INDEX_LOCATION,
    MAX_UINT_64,
    IndexLocation,
    ShardingCodecIndexLocation,
    SubchunkWriteOrder,
    _ShardIndex,
    _ShardReader,
)
from zarr.core.buffer import NDArrayLike, default_buffer_prototype
from zarr.core.dtype import Int32
from zarr.core.indexing import lexicographic_order_coords
from zarr.core.metadata.v3 import ArrayV3Metadata
from zarr.storage import MemoryStore, StorePath, ZipStore

from ..conftest import ArrayRequest
from .test_codecs import _AsyncArrayProxy, order_from_dim

if TYPE_CHECKING:
    from collections.abc import Callable


def _reads_are_sync(store_mock: AsyncMock) -> bool:
    """True when the partial-shard read for this store+pipeline goes through the
    synchronous methods (get_sync / get_ranges_sync). That requires BOTH the
    configured pipeline to be the sync (Fused) one AND the store to support sync
    reads — a Fused read against a non-sync store (e.g. ZipStore) falls back to
    the async path. Lets the partial-shard-read tests assert the same intent
    against whichever method family is actually exercised."""
    from zarr.abc.store import SupportsGetSync
    from zarr.core.config import config

    pipeline_is_sync = "Fused" in config.get("codec_pipeline.path")
    # store_mock wraps the real store; check the wrapped class for sync support.
    wrapped = getattr(store_mock, "_mock_wraps", store_mock)
    return pipeline_is_sync and isinstance(wrapped, SupportsGetSync)


def _index_read_count(store_mock: AsyncMock) -> int:
    """Number of shard-index reads, regardless of sync/async pipeline."""
    method = store_mock.get_sync if _reads_are_sync(store_mock) else store_mock.get
    return int(method.call_count)


def _range_read_count(store_mock: AsyncMock) -> int:
    """Number of coalesced chunk-data reads, regardless of sync/async pipeline."""
    method = store_mock.get_ranges_sync if _reads_are_sync(store_mock) else store_mock.get_ranges
    return int(method.call_count)


def _fail_index_read(store_mock: AsyncMock) -> None:
    """Simulate the shard-index load returning nothing, for the active path."""
    if _reads_are_sync(store_mock):
        store_mock.get_sync.return_value = None
    else:
        store_mock.get.return_value = None


def _fail_chunk_reads(
    store_mock: AsyncMock, key_absent_exc: type[Exception] = FileNotFoundError
) -> None:
    """Simulate chunk-data loads failing (key absent), for the active path.

    Async get_ranges raises a BaseExceptionGroup; the sync get_ranges_sync mirrors
    that contract, so both inject a FileNotFoundError-bearing group."""
    if _reads_are_sync(store_mock):

        def fail_sync(key: str, byte_ranges: Any, **kwargs: Any) -> Any:
            raise BaseExceptionGroup("chunk read failed", [key_absent_exc(key)])

        store_mock.get_ranges_sync = fail_sync
    else:

        async def fail_async(key: str, byte_ranges: Any, **kwargs: Any) -> Any:
            raise BaseExceptionGroup("chunk read failed", [key_absent_exc(key)])
            yield  # type: ignore[unreachable]  # marks this as an async generator

        store_mock.get_ranges = fail_async


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 1, dtype="uint8", order="C"),
        ArrayRequest(shape=(128,) * 2, dtype="uint8", order="C"),
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
@pytest.mark.parametrize("offset", [0, 10])
def test_sharding(
    store: Store,
    array_fixture: npt.NDArray[Any],
    index_location: IndexLocation,
    offset: int,
) -> None:
    """
    Test that we can create an array with a sharding codec, write data to that array, and get
    the same data out via indexing.
    """
    data = array_fixture
    spath = StorePath(store)

    arr = zarr.create_array(
        spath,
        shape=tuple(s + offset for s in data.shape),
        chunks=(32,) * data.ndim,
        shards={"shape": (64,) * data.ndim, "index_location": index_location},
        dtype=data.dtype,
        fill_value=6,
        filters=[TransposeCodec(order=order_from_dim("F", data.ndim))],
        compressors=BloscCodec(cname="lz4"),
    )
    write_region = tuple(slice(offset, None) for dim in range(data.ndim))
    arr[write_region] = data

    if offset > 0:
        empty_region = tuple(slice(0, offset) for dim in range(data.ndim))
        assert np.all(arr[empty_region] == arr.metadata.fill_value)

    read_data = arr[write_region]
    assert isinstance(read_data, NDArrayLike)
    assert data.shape == read_data.shape
    assert np.array_equal(data, read_data)


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("offset", [0, 10])
def test_sharding_scalar(
    store: Store,
    index_location: IndexLocation,
    offset: int,
) -> None:
    """
    Test that we can create an array with a sharding codec, write data to that array, and get
    the same data out via indexing.
    """
    spath = StorePath(store)

    arr = zarr.create_array(
        spath,
        shape=(128, 128),
        chunks=(32, 32),
        shards={"shape": (64, 64), "index_location": index_location},
        dtype="uint8",
        fill_value=6,
        filters=[TransposeCodec(order=order_from_dim("F", 2))],
        compressors=BloscCodec(cname="lz4"),
    )
    arr[:16, :16] = 10  # intentionally write partial chunks
    read_data = arr[:16, :16]
    np.testing.assert_array_equal(read_data, 10)


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
def test_sharding_partial(
    store: Store, array_fixture: npt.NDArray[Any], index_location: IndexLocation
) -> None:
    data = array_fixture
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=tuple(a + 10 for a in data.shape),
        chunks=(32, 32, 32),
        shards={"shape": (64, 64, 64), "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        filters=[TransposeCodec(order=order_from_dim("F", data.ndim))],
        dtype=data.dtype,
        fill_value=0,
    )

    a[10:, 10:, 10:] = data

    read_data = a[0:10, 0:10, 0:10]
    assert np.all(read_data == 0)

    read_data = a[10:, 10:, 10:]
    assert isinstance(read_data, NDArrayLike)
    assert data.shape == read_data.shape
    assert np.array_equal(data, read_data)


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
def test_sharding_partial_readwrite(
    store: Store, array_fixture: npt.NDArray[Any], index_location: IndexLocation
) -> None:
    data = array_fixture
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=data.shape,
        chunks=(1, data.shape[1], data.shape[2]),
        shards={"shape": data.shape, "index_location": index_location},
        dtype=data.dtype,
        fill_value=0,
        filters=None,
        compressors=None,
    )

    a[:] = data

    for x in range(data.shape[0]):
        read_data = a[x, :, :]
        assert np.array_equal(data[x], read_data)


@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_partial_read(
    store: Store, array_fixture: npt.NDArray[Any], index_location: IndexLocation
) -> None:
    data = array_fixture
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=tuple(a + 10 for a in data.shape),
        chunks=(32, 32, 32),
        shards={"shape": (64, 64, 64), "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        filters=[TransposeCodec(order=order_from_dim("F", data.ndim))],
        dtype=data.dtype,
        fill_value=1,
    )

    read_data = a[0:10, 0:10, 0:10]
    assert np.all(read_data == 1)


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_multiple_chunks_partial_shard_read(
    store: Store,
    index_location: IndexLocation,
) -> None:
    array_shape = (16, 64)
    shard_shape = (8, 32)
    chunk_shape = (2, 4)
    data = np.arange(np.prod(array_shape), dtype="float32").reshape(array_shape)

    store_mock = AsyncMock(wraps=store, spec=store.__class__)
    a = zarr.create_array(
        StorePath(store_mock),
        shape=data.shape,
        chunks=chunk_shape,
        shards={"shape": shard_shape, "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        dtype=data.dtype,
        fill_value=1,
    )
    a[:] = data

    store_mock.reset_mock()  # ignore store calls during array creation

    # Reads 3 (2 full, 1 partial) chunks each from 2 shards (a subset of both shards)
    # for a total of 6 chunks accessed
    assert np.allclose(a[0, 22:42], np.arange(22, 42, dtype="float32"))

    # 2 shard index reads + 2 coalesced chunk-data reads (one per shard)
    assert _index_read_count(store_mock) == 2
    assert _range_read_count(store_mock) == 2

    store_mock.reset_mock()

    # Reads 4 chunks from both shards along dimension 0 for a total of 8 chunks accessed
    assert np.allclose(a[:, 0], np.arange(0, data.size, array_shape[1], dtype="float32"))

    # 2 shard index reads + 2 coalesced chunk-data reads (one per shard)
    assert _index_read_count(store_mock) == 2
    assert _range_read_count(store_mock) == 2


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_duplicate_read_indexes(
    store: Store,
    index_location: IndexLocation,
) -> None:
    """
    Check that duplicate index reads are handled correctly when
    using get_ranges for chunk data.
    """
    array_shape = (15,)
    shard_shape = (8,)
    chunk_shape = (2,)
    data = np.arange(np.prod(array_shape), dtype="float32").reshape(array_shape)

    store_mock = AsyncMock(wraps=store, spec=store.__class__)
    a = zarr.create_array(
        StorePath(store_mock),
        shape=data.shape,
        chunks=chunk_shape,
        shards={"shape": shard_shape, "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        dtype=data.dtype,
        fill_value=-1,
    )
    a[:] = data

    store_mock.reset_mock()  # ignore store calls during array creation

    # Read the same index multiple times from two chunks
    indexer = [8, 8, 12, 12]
    assert np.array_equal(a[indexer], data[indexer])

    # 1 shard index read + 1 coalesced chunk-data read
    assert _index_read_count(store_mock) == 1
    assert _range_read_count(store_mock) == 1


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_read_empty_chunks_within_non_empty_shard_write_empty_false(
    store: Store, index_location: IndexLocation
) -> None:
    """
    Case where
        - some, but not all, chunks in the last shard are empty
        - the last shard is not complete (array length is not a multiple of shard shape),
          this takes us down the partial shard read path
        - write_empty_chunks=False so the shard index will have fewer entries than chunks in the shard
    """
    # array with mixed empty and non-empty chunks in second shard
    data = np.array([
        # shard 0. full 8 elements, all chunks have some non-fill data
        0, 1, 2, 3, 4, 5, 6, 7,
        # shard 1. 6 elements (< shard shape)
         2,  0, # chunk 0, written
        -9, -9, # chunk 1, all fill, not written
         4,  5  # chunk 2, written
    ], dtype="int32")  # fmt: off

    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=(14,),
        chunks=(2,),
        shards={"shape": (8,), "index_location": index_location},
        dtype="int32",
        fill_value=-9,
        filters=None,
        compressors=None,
        config={"write_empty_chunks": False},
    )
    a[:] = data

    assert np.array_equal(a[:], data)


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_read_empty_chunks_within_empty_shard_write_empty_false(
    store: Store, index_location: IndexLocation
) -> None:
    """
    Case where
        - all chunks in last shard are empty
        - the last shard is not complete (array length is not a multiple of shard shape),
          this takes us down the partial shard read path
        - write_empty_chunks=False so the shard index will have no entries
    """
    fill_value = -99
    shard_size = 8
    data = np.arange(14, dtype="int32")
    data[shard_size:] = fill_value  # 2nd shard is all fill value

    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=(14,),
        chunks=(2,),
        shards={"shape": (shard_size,), "index_location": index_location},
        dtype="int32",
        fill_value=fill_value,
        filters=None,
        compressors=None,
        config={"write_empty_chunks": False},
    )
    a[:] = data

    assert np.array_equal(a[:], data)


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_partial_shard_read__index_load_fails(
    store: Store, index_location: IndexLocation
) -> None:
    """Test fill value is returned when the call to the store to load the bytes of the shard's chunk index fails."""
    array_shape = (16,)
    shard_shape = (16,)
    chunk_shape = (8,)
    data = np.arange(np.prod(array_shape), dtype="float32").reshape(array_shape)
    fill_value = -999

    store_mock = AsyncMock(wraps=store, spec=store.__class__)

    a = zarr.create_array(
        StorePath(store_mock),
        shape=data.shape,
        chunks=chunk_shape,
        shards={"shape": shard_shape, "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        dtype=data.dtype,
        fill_value=fill_value,
    )
    a[:] = data

    # Loading the index returns None -> simulate an index load failure, on
    # whichever read method the active pipeline uses (get / get_sync).
    _fail_index_read(store_mock)

    # Read from one of two chunks in a shard to test the partial shard read path
    assert a[0] == fill_value
    assert a[0] != data[0]


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_partial_shard_read__index_chunk_slice_fails(
    store: Store,
    index_location: IndexLocation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test fill value is returned when looking up a chunk's byte slice within a shard fails."""
    array_shape = (16,)
    shard_shape = (16,)
    chunk_shape = (8,)
    data = np.arange(np.prod(array_shape), dtype="float32").reshape(array_shape)
    fill_value = -999

    monkeypatch.setattr(
        "zarr.codecs.sharding._ShardIndex.get_chunk_slice",
        lambda self, chunk_coords: None,
    )

    a = zarr.create_array(
        StorePath(store),
        shape=data.shape,
        chunks=chunk_shape,
        shards={"shape": shard_shape, "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        dtype=data.dtype,
        fill_value=fill_value,
    )
    a[:] = data

    # Read from one of two chunks in a shard to test the partial shard read path
    assert a[0] == fill_value
    assert a[0] != data[0]


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_partial_shard_read__chunk_load_fails(
    store: Store, index_location: IndexLocation
) -> None:
    """Test fill value is returned when the call to the store to load a chunk's bytes fails."""
    array_shape = (16,)
    shard_shape = (16,)
    chunk_shape = (8,)
    data = np.arange(np.prod(array_shape), dtype="float32").reshape(array_shape)
    fill_value = -999

    store_mock = AsyncMock(wraps=store, spec=store.__class__)

    a = zarr.create_array(
        StorePath(store_mock),
        shape=data.shape,
        chunks=chunk_shape,
        shards={"shape": shard_shape, "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        dtype=data.dtype,
        fill_value=fill_value,
    )
    a[:] = data

    # Set up store mock after array creation to simulate chunk load failure.
    # Index loads still succeed, but chunk-byte loads fail (the coalesced range
    # read raises a BaseExceptionGroup containing FileNotFoundError — the same
    # shape produced when a key is absent), on whichever read method the active
    # pipeline uses (get_ranges / get_ranges_sync).
    store_mock.reset_mock()
    _fail_chunk_reads(store_mock)

    # Read from one of two chunks in a shard to test the partial shard read path
    assert a[0] == fill_value
    assert a[0] != data[0]


@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_sharding_partial_overwrite(
    store: Store, array_fixture: npt.NDArray[Any], index_location: IndexLocation
) -> None:
    data = array_fixture[:10, :10, :10]
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=tuple(a + 10 for a in data.shape),
        chunks=(32, 32, 32),
        shards={"shape": (64, 64, 64), "index_location": index_location},
        compressors=BloscCodec(cname="lz4"),
        filters=[TransposeCodec(order=order_from_dim("F", data.ndim))],
        dtype=data.dtype,
        fill_value=1,
    )

    a[:10, :10, :10] = data

    read_data = a[0:10, 0:10, 0:10]
    assert np.array_equal(data, read_data)

    data += 10
    if isinstance(store, ZipStore):
        with pytest.warns(UserWarning, match="Duplicate name: "):
            a[:10, :10, :10] = data
    else:
        a[:10, :10, :10] = data
    read_data = a[0:10, 0:10, 0:10]
    assert np.array_equal(data, read_data)


# Zip storage raises a warning about a duplicate name, which we ignore.
@pytest.mark.filterwarnings("ignore:Duplicate name.*:UserWarning")
@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(127, 128, 129), dtype="uint16", order="F"),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "outer_index_location",
    ["start", "end"],
)
@pytest.mark.parametrize(
    "inner_index_location",
    ["start", "end"],
)
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_nested_sharding(
    store: Store,
    array_fixture: npt.NDArray[Any],
    outer_index_location: IndexLocation,
    inner_index_location: IndexLocation,
) -> None:
    data = array_fixture
    spath = StorePath(store)
    # compressors=None ensures no BytesBytesCodec is added, which keeps
    # supports_partial_decode=True and exercises the partial decode path
    a = zarr.create_array(
        spath,
        data=data,
        chunks=(64,) * data.ndim,
        compressors=None,
        serializer=ShardingCodec(
            chunk_shape=(32,) * data.ndim,
            codecs=[
                ShardingCodec(chunk_shape=(16,) * data.ndim, index_location=inner_index_location)
            ],
            index_location=outer_index_location,
        ),
    )

    a[:] = data

    read_data = a[0 : data.shape[0], 0 : data.shape[1], 0 : data.shape[2]]
    assert isinstance(read_data, NDArrayLike)
    assert data.shape == read_data.shape
    assert np.array_equal(data, read_data)


@pytest.mark.parametrize(
    "array_fixture",
    [
        ArrayRequest(shape=(128,) * 3, dtype="uint16", order="F"),
    ],
    indirect=["array_fixture"],
)
@pytest.mark.parametrize(
    "outer_index_location",
    ["start", "end"],
)
@pytest.mark.parametrize(
    "inner_index_location",
    ["start", "end"],
)
@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_nested_sharding_create_array(
    store: Store,
    array_fixture: npt.NDArray[Any],
    outer_index_location: IndexLocation,
    inner_index_location: IndexLocation,
) -> None:
    data = array_fixture
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=data.shape,
        chunks=(32, 32, 32),
        dtype=data.dtype,
        fill_value=0,
        serializer=ShardingCodec(
            chunk_shape=(32, 32, 32),
            codecs=[ShardingCodec(chunk_shape=(16, 16, 16), index_location=inner_index_location)],
            index_location=outer_index_location,
        ),
        filters=None,
        compressors=None,
    )

    a[:] = data

    read_data = a[:]
    assert np.array_equal(data, read_data)


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_open_sharding(store: Store) -> None:
    path = "open_sharding"
    spath = StorePath(store, path)
    a = zarr.create_array(
        spath,
        shape=(16, 16),
        chunks=(8, 8),
        shards=(16, 16),
        filters=[TransposeCodec(order=order_from_dim("F", 2))],
        compressors=BloscCodec(),
        dtype="int32",
        fill_value=0,
    )
    b = Array.open(spath)
    assert a.metadata == b.metadata


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_write_partial_sharded_chunks(store: Store) -> None:
    data = np.arange(0, 16 * 16, dtype="uint16").reshape((16, 16))
    spath = StorePath(store)
    a = zarr.create_array(
        spath,
        shape=(40, 40),
        chunks=(10, 10),
        shards=(20, 20),
        dtype=data.dtype,
        compressors=BloscCodec(),
        fill_value=1,
    )
    a[0:16, 0:16] = data
    assert np.array_equal(a[0:16, 0:16], data)


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
async def test_delete_empty_shards(store: Store) -> None:
    if not store.supports_deletes:
        pytest.skip("store does not support deletes")
    path = "delete_empty_shards"
    spath = StorePath(store, path)
    a = await zarr.api.asynchronous.create_array(
        spath,
        shape=(16, 16),
        chunks=(8, 8),
        shards=(8, 16),
        dtype="uint16",
        compressors=None,
        fill_value=1,
    )
    print(a.metadata.to_dict())
    await _AsyncArrayProxy(a)[:, :].set(np.zeros((16, 16)))
    await _AsyncArrayProxy(a)[8:, :].set(np.ones((8, 16)))
    await _AsyncArrayProxy(a)[:, 8:].set(np.ones((16, 8)))
    # chunk (0, 0) is full
    # chunks (0, 1), (1, 0), (1, 1) are empty
    # shard (0, 0) is half-full
    # shard (1, 0) is empty

    data = np.ones((16, 16), dtype="uint16")
    data[:8, :8] = 0
    assert np.array_equal(data, await _AsyncArrayProxy(a)[:, :].get())
    assert await store.get(f"{path}/c/1/0", prototype=default_buffer_prototype()) is None
    chunk_bytes = await store.get(f"{path}/c/0/0", prototype=default_buffer_prototype())
    assert chunk_bytes is not None
    assert len(chunk_bytes) == 16 * 2 + 8 * 8 * 2 + 4


def test_structured_dtype_fill_value() -> None:
    """Sharded arrays with a structured dtype are writable and readable even though
    the fill value is an (unhashable) ``np.void`` scalar: the sharding codec's
    chunk-spec caches key on ``ArraySpec``, whose hash must handle void fills
    (see https://github.com/zarr-developers/zarr-python/issues/3054)."""
    dtype = np.dtype([("a", "i4"), ("b", "f4")])
    arr = zarr.create_array(
        MemoryStore(),
        shape=(8,),
        chunks=(2,),
        shards=(4,),
        dtype=dtype,
        fill_value=(1, 2.0),
    )
    data = np.array([(i, i / 2) for i in range(8)], dtype=dtype)
    arr[:4] = data[:4]

    expected = np.zeros(8, dtype=dtype)
    expected[:4] = data[:4]
    expected[4:] = (1, 2.0)  # untouched shard reads back as the fill value
    assert np.array_equal(arr[:], expected)


@pytest.mark.parametrize(
    "codec",
    [
        ShardingCodec(chunk_shape=(8, 8)),
        ShardingCodec(chunk_shape=(8, 8), subchunk_write_order="lexicographic"),
    ],
    ids=["default", "lexicographic"],
)
def test_pickle(codec: ShardingCodec) -> None:
    """ShardingCodec round-trips through pickle, including the non-serialized
    ``subchunk_write_order`` (which ``to_dict`` omits and which must not silently
    revert to the ``morton`` default)."""
    restored = pickle.loads(pickle.dumps(codec))
    assert restored == codec
    assert restored.chunk_shape == codec.chunk_shape
    assert restored.subchunk_write_order == codec.subchunk_write_order


@pytest.mark.parametrize("store", ["local", "memory"], indirect=["store"])
@pytest.mark.parametrize("index_location", ["start", "end"])
async def test_sharding_with_empty_inner_chunk(store: Store, index_location: IndexLocation) -> None:
    data = np.arange(0, 16 * 16, dtype="uint32").reshape((16, 16))
    fill_value = 1

    path = f"sharding_with_empty_inner_chunk_{index_location}"
    spath = StorePath(store, path)
    a = await zarr.api.asynchronous.create_array(
        spath,
        shape=(16, 16),
        chunks=(4, 4),
        shards={"shape": (8, 8), "index_location": index_location},
        dtype="uint32",
        fill_value=fill_value,
    )
    data[:4, :4] = fill_value
    await a.setitem(..., data)
    print("read data")
    data_read = await a.getitem(...)
    assert np.array_equal(data_read, data)


@pytest.mark.parametrize("store", ["local", "memory"], indirect=["store"])
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("chunks_per_shard", [(5, 2), (2, 5), (5, 5)])
async def test_sharding_with_chunks_per_shard(
    store: Store, index_location: IndexLocation, chunks_per_shard: tuple[int]
) -> None:
    chunk_shape = (2, 1)
    shape = tuple(x * y for x, y in zip(chunks_per_shard, chunk_shape, strict=False))
    data = np.ones(np.prod(shape), dtype="int32").reshape(shape)
    fill_value = 42

    path = f"test_sharding_with_chunks_per_shard_{index_location}"
    spath = StorePath(store, path)
    a = zarr.create_array(
        spath,
        shape=shape,
        chunks=chunk_shape,
        shards={"shape": shape, "index_location": index_location},
        dtype="int32",
        fill_value=fill_value,
    )
    a[...] = data
    data_read = a[...]
    assert np.array_equal(data_read, data)


@pytest.mark.parametrize("store", ["local", "memory"], indirect=["store"])
def test_invalid_metadata(store: Store) -> None:
    spath1 = StorePath(store, "invalid_inner_chunk_shape")
    with pytest.raises(ValueError, match="chunks has 1 dimensions but shape has 2 dimensions"):
        zarr.create_array(
            spath1,
            shape=(16, 16),
            shards=(16, 16),
            chunks=(8,),
            dtype=np.dtype("uint8"),
            fill_value=0,
        )
    spath2 = StorePath(store, "invalid_inner_chunk_shape")
    with pytest.raises(ValueError, match="not divisible by the shard's inner chunk size"):
        zarr.create_array(
            spath2,
            shape=(16, 16),
            shards=(16, 16),
            chunks=(8, 7),
            dtype=np.dtype("uint8"),
            fill_value=0,
        )


def test_invalid_shard_shape() -> None:
    with pytest.raises(
        ValueError,
        match=(
            f"Chunk edge length {16} in dimension {0} is not "
            f"divisible by the shard's inner chunk size {9}\\."
        ),
    ):
        zarr.create_array(
            {},
            shape=(16, 16),
            shards=(16, 16),
            chunks=(9, 9),
            dtype=np.dtype("uint8"),
            fill_value=0,
        )


@pytest.mark.parametrize("store", ["local"], indirect=["store"])
def test_sharding_mixed_integer_list_indexing(store: Store) -> None:
    """Regression test for https://github.com/zarr-developers/zarr-python/issues/3691.

    Mixed integer/list indexing on sharded arrays should return the same
    shape and data as on equivalent chunked arrays.
    """
    import numpy as np

    data = np.arange(200 * 100 * 10, dtype=np.uint8).reshape(200, 100, 10)

    chunked = zarr.create_array(
        store,
        name="chunked",
        shape=(200, 100, 10),
        dtype=np.uint8,
        chunks=(200, 100, 1),
        overwrite=True,
    )
    chunked[:, :, :] = data

    sharded = zarr.create_array(
        store,
        name="sharded",
        shape=(200, 100, 10),
        dtype=np.uint8,
        chunks=(200, 100, 1),
        shards=(200, 100, 10),
        overwrite=True,
    )
    sharded[:, :, :] = data

    # Mixed integer + list indexing
    c = chunked[0:10, 0, [0, 1]]  # type: ignore[index]
    s = sharded[0:10, 0, [0, 1]]  # type: ignore[index]
    assert c.shape == s.shape == (10, 2), (  # type: ignore[union-attr]
        f"Expected (10, 2), got chunked={c.shape}, sharded={s.shape}"  # type: ignore[union-attr]
    )
    np.testing.assert_array_equal(c, s)

    # Multiple integer axes
    c2 = chunked[0, 0, [0, 1, 2]]  # type: ignore[index]
    s2 = sharded[0, 0, [0, 1, 2]]  # type: ignore[index]
    assert c2.shape == s2.shape == (3,)  # type: ignore[union-attr]
    np.testing.assert_array_equal(c2, s2)

    # Slice + integer + slice
    c3 = chunked[0:5, 1, 0:3]
    s3 = sharded[0:5, 1, 0:3]
    assert c3.shape == s3.shape == (5, 3)  # type: ignore[union-attr]
    np.testing.assert_array_equal(c3, s3)


async def stored_data_and_get_order(
    codec: ShardingCodec, chunks_per_shard: tuple[int, ...]
) -> list[tuple[int, ...]]:
    shard_shape = tuple(c * s for c, s in zip(chunks_per_shard, codec.chunk_shape, strict=True))
    store = MemoryStore()
    arr = zarr.create_array(
        StorePath(store),
        shape=shard_shape,
        dtype="uint8",
        chunks=shard_shape,
        serializer=codec,
        filters=None,
        compressors=None,
        fill_value=0,
    )

    arr[:] = np.arange(np.prod(shard_shape), dtype="uint8").reshape(shard_shape)

    shard_buf = await store.get("c/0/0", prototype=default_buffer_prototype())
    if shard_buf is None:
        raise RuntimeError("data write failed")
    index = (await _ShardReader.from_bytes(shard_buf, codec, chunks_per_shard)).index
    offset_to_coord: dict[int, tuple[int, ...]] = dict(
        zip(
            index.get_chunk_slices_vectorized(np.array(list(np.ndindex(chunks_per_shard))))[
                0
            ],  # start
            list(np.ndindex(chunks_per_shard)),  # coord
            strict=True,
        )
    )

    # The physical write order is recovered by sorting coordinates by start offset.
    return [coord for _, coord in sorted(offset_to_coord.items())]


@pytest.mark.parametrize(
    "subchunk_write_order",
    get_args(SubchunkWriteOrder),
)
async def test_encoded_subchunk_write_order(subchunk_write_order: SubchunkWriteOrder) -> None:
    """Subchunks must be physically laid out in the shard in the order specified by
    ``subchunk_write_order``.  We verify this by decoding the shard index and sorting
    the chunk coordinates by their byte offset.  ``unordered`` makes no stable-order
    promise, but is deterministic in this implementation, so it is checked the same way."""
    # Use a non-square chunks_per_shard so all orderings are distinguishable.
    chunks_per_shard = (3, 2)
    chunk_shape = (4, 4)
    codec = ShardingCodec(
        chunk_shape=chunk_shape,
        codecs=[BytesCodec()],
        index_codecs=[BytesCodec(), Crc32cCodec()],
        index_location="end",
        subchunk_write_order=subchunk_write_order,
    )

    actual_order = await stored_data_and_get_order(codec, chunks_per_shard)
    expected_order = list(codec._subchunk_order_iter(chunks_per_shard, subchunk_write_order))
    assert actual_order == expected_order


@pytest.mark.parametrize(
    "subchunk_write_order",
    get_args(SubchunkWriteOrder),
)
@pytest.mark.parametrize("do_partial", [True, False], ids=["partial", "complete"])
def test_subchunk_write_order_roundtrip(
    subchunk_write_order: SubchunkWriteOrder, do_partial: bool
) -> None:
    """Data written with any ``subchunk_write_order`` must round-trip correctly."""
    chunks_per_shard = (3, 2)
    chunk_shape = (4, 4)
    shard_shape = tuple(c * s for c, s in zip(chunks_per_shard, chunk_shape, strict=True))
    data = np.arange(np.prod(shard_shape), dtype="uint16").reshape(shard_shape)
    arr = zarr.create_array(
        StorePath(MemoryStore()),
        shape=shard_shape,
        dtype=data.dtype,
        chunks=shard_shape,
        serializer=ShardingCodec(
            chunk_shape=chunk_shape,
            codecs=[BytesCodec()],
            subchunk_write_order=subchunk_write_order,
        ),
        filters=None,
        compressors=None,
        fill_value=0,
    )
    if do_partial:
        sub_data = data[: (shard_shape[0] // 2)]
        arr[: (shard_shape[0] // 2)] = data[: (shard_shape[0] // 2)]
        data = np.vstack([sub_data, np.zeros_like(sub_data)])
    else:
        arr[:] = data
    np.testing.assert_array_equal(arr[:], data)


# --- Tests for ShardingCodecIndexLocation deprecation ---


@pytest.mark.parametrize("location", INDEX_LOCATION)
def test_sharding_codec_accepts_all_index_locations(location: IndexLocation) -> None:
    """
    Every value in INDEX_LOCATION is accepted by ShardingCodec and round-trips
    to the same value on the stored attribute. Catches drift between the
    IndexLocation type alias and the runtime INDEX_LOCATION tuple.
    """
    codec = ShardingCodec(chunk_shape=(1,), index_location=location)
    assert codec.index_location == location


@pytest.mark.parametrize("location", INDEX_LOCATION)
def test_sharding_codec_json_roundtrip_index_location(
    location: IndexLocation,
) -> None:
    """
    ShardingCodec.to_dict writes index_location as the bare literal string,
    and the round-trip through from_dict preserves equality. Asserting the
    on-disk index_location value (not just the round-trip) catches drift
    between ShardingCodec's runtime representation and the V3 wire form.
    """
    codec = ShardingCodec(chunk_shape=(1,), index_location=location)
    serialized = codec.to_dict()
    assert serialized["configuration"]["index_location"] == location  # type: ignore[index, call-overload]
    restored = ShardingCodec.from_dict(serialized)
    assert restored == codec


def test_sharding_codec_default_byte_order_is_little() -> None:
    """
    The default inner and index codecs store little-endian bytes, like the default
    serializer, so a sharded array written with defaults is byte-identical on every host.
    """
    serialized = ShardingCodec(chunk_shape=(1,)).to_dict()
    little = {"name": "bytes", "configuration": {"endian": "little"}}
    assert serialized["configuration"]["codecs"] == (little,)  # type: ignore[index, call-overload]
    assert serialized["configuration"]["index_codecs"][0] == little  # type: ignore[index, call-overload]


@pytest.mark.parametrize(
    ("member", "expected"),
    [("start", "start"), ("end", "end")],
)
def test_sharding_index_location_member_access_warns(member: str, expected: str) -> None:
    """
    Accessing a member on the deprecated ShardingCodecIndexLocation class
    emits a DeprecationWarning and resolves to the equivalent literal string.
    """
    with pytest.warns(DeprecationWarning, match=rf"ShardingCodecIndexLocation\.{member}"):
        value = getattr(ShardingCodecIndexLocation, member)
    assert value == expected


def test_sharding_index_location_class_imports_silently() -> None:
    """
    Importing the deprecated ShardingCodecIndexLocation class by name must not
    emit a warning; only member access does.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from zarr.codecs.sharding import (  # noqa: F401
            ShardingCodecIndexLocation as _SCIL,
        )


def test_sharding_codec_init_with_enum_instance_warns() -> None:
    """
    Passing a foreign enum.Enum instance to ShardingCodec.__init__ triggers
    the init-level deprecation warning (from _coerce_enum_input) and
    normalizes the value to the corresponding literal string. Covers the
    case where a downstream package defined its own enum-shaped class to
    bridge between zarr's old API and its own.
    """

    class LegacyIndexLocation(enum.Enum):
        end = "end"

    with pytest.warns(DeprecationWarning, match=r"Passing an enum to ShardingCodec"):
        codec = ShardingCodec(
            chunk_shape=(1,),
            index_location=cast(ShardingCodecIndexLocation, LegacyIndexLocation.end),
        )
    assert codec.index_location == "end"


def test_sharding_codec_init_with_deprecated_class_member() -> None:
    """
    The realistic legacy-upgrade idiom: ShardingCodec(index_location=ShardingCodecIndexLocation.end).
    Member access on ShardingCodecIndexLocation emits one DeprecationWarning
    (from the metaclass) and resolves to the bare string, which ShardingCodec
    then accepts without further warning. No second warning from
    _coerce_enum_input because the metaclass already produced a string.

    The cast is necessary because the metaclass __getattr__ is typed as
    returning str, which does not statically match the codec's
    IndexLocation parameter even though the runtime value does.
    """
    with pytest.warns(DeprecationWarning, match=r"ShardingCodecIndexLocation\.end"):
        codec = ShardingCodec(
            chunk_shape=(1,),
            index_location=cast(IndexLocation, ShardingCodecIndexLocation.end),
        )
    assert codec.index_location == "end"


def test_sharding_codec_rejects_unknown_index_location() -> None:
    """
    ShardingCodec.__init__ raises ValueError when index_location is outside
    INDEX_LOCATION, and the error message names the offending parameter.
    """
    kwargs: dict[str, Any] = {"chunk_shape": (1,), "index_location": "middle"}
    with pytest.raises(ValueError, match="index_location must be one of"):
        ShardingCodec(**kwargs)


@pytest.mark.parametrize(
    "index_codecs",
    [
        (BytesCodec(),),
        (BytesCodec(), Crc32cCodec()),
        (TransposeCodec(order=(1, 0)), BytesCodec(), Crc32cCodec()),
        (BytesCodec(), CRC32()),
    ],
)
def test_sharding_fixed_size_index_codecs_roundtrip(index_codecs: tuple[Any, ...]) -> None:
    """
    Any chain of fixed-size codecs is accepted as `index_codecs`, and data
    written through it reads back unchanged.
    """
    data = np.arange(16, dtype="uint16")
    arr = zarr.create_array(
        MemoryStore(),
        shape=data.shape,
        dtype=data.dtype,
        chunks=(2,),
        shards=(8,),
        compressors=None,
        serializer=ShardingCodec(chunk_shape=(2,), index_codecs=index_codecs),
    )
    arr[:] = data
    np.testing.assert_array_equal(arr[:], data)


@pytest.mark.parametrize("compressor", [GzipCodec(), BloscCodec()])
def test_sharding_codec_rejects_variable_size_index_codecs(compressor: Any) -> None:
    """
    ShardingCodec rejects an `index_codecs` chain containing a codec whose
    encoded size is not fixed, as the spec requires.
    """
    with pytest.raises(ValueError, match="must produce a fixed-size encoding"):
        ShardingCodec(chunk_shape=(2,), index_codecs=(BytesCodec(), compressor))


def test_sharding_index_location_attribute_error_for_unknown_member() -> None:
    """
    Attribute access for a name that is not a known member of the deprecated
    ShardingCodecIndexLocation class falls through to AttributeError.
    """
    with pytest.raises(AttributeError):
        getattr(ShardingCodecIndexLocation, "not_a_member")  # noqa: B009


@pytest.mark.parametrize("index_location", INDEX_LOCATION)
def test_create_array_with_dict_shards_index_location(
    index_location: IndexLocation,
) -> None:
    """
    zarr.create_array accepts a `ShardsConfigParam`-shaped dict for `shards`
    with an explicit `index_location`, and the resulting sharding codec
    stores that value. Covers the `isinstance(shards, dict)` branch in
    init_array that the tuple-shaped `shards` form doesn't reach.
    """
    arr = zarr.create_array(
        store={},
        shape=(8,),
        chunks=(2,),
        shards={"shape": (4,), "index_location": index_location},
        dtype="uint8",
    )
    assert isinstance(arr.metadata, ArrayV3Metadata)  # needed for mypy
    sharding = arr.metadata.codecs[0]
    assert isinstance(sharding, ShardingCodec)
    assert sharding.index_location == index_location


def test_sharding_zero_dimensional() -> None:
    """Regression test for https://github.com/zarr-developers/zarr-python/issues/3751"""
    arr = zarr.create_array({}, shape=(), dtype="f4", chunks=(), shards=())
    arr[()] = 42.0
    assert arr[()] == pytest.approx(42.0)
    # Overwriting should also work
    arr[()] = 43.0
    assert arr[()] == pytest.approx(43.0)


def test_shard_index_stores_chunks_per_shard_explicitly() -> None:
    """_ShardIndex stores the chunk grid shape as an explicit field."""
    index = _ShardIndex.create_empty((2, 3))
    assert index.chunks_per_shard == (2, 3)

    # 0-D: chunks_per_shard is the empty tuple, distinct from the array's rank
    index_0d = _ShardIndex.create_empty(())
    assert index_0d.chunks_per_shard == ()


@pytest.mark.parametrize("chunks_per_shard", [(), (3,), (2, 3)])
def test_shard_index_get_chunk_slices_vectorized(chunks_per_shard: tuple[int, ...]) -> None:
    """get_chunk_slices_vectorized works uniformly across chunk grid ranks, including 0-D."""
    index = _ShardIndex.create_empty(chunks_per_shard)
    # Write the first chunk; leave the rest (if any) empty.
    all_coords = list(lexicographic_order_coords(chunks_per_shard))
    index.set_chunk_slice(all_coords[0], slice(10, 14))

    coords_array = np.array(all_coords, dtype=np.uint64).reshape(
        len(all_coords), len(chunks_per_shard)
    )
    starts, ends, valid = index.get_chunk_slices_vectorized(coords_array)

    expected_valid = np.zeros(len(all_coords), dtype=bool)
    expected_valid[0] = True
    np.testing.assert_array_equal(valid, expected_valid)
    assert starts[0] == 10
    assert ends[0] == 14
    np.testing.assert_array_equal(starts[~expected_valid], MAX_UINT_64)


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    "pipeline_path",
    [
        "zarr.core.codec_pipeline.FusedCodecPipeline",
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
    ],
)
def test_sharding_vlen_inner_codec_roundtrip(pipeline_path: str) -> None:
    """A sharded array whose inner codec chain is a variable-length codec
    (VLenUTF8) must round-trip under either pipeline.

    Regression: the Fused pipeline's bulk-decode gate calls `c.is_fixed_size`
    on every inner codec. `is_fixed_size` is declared on the Codec ABC but had
    no default, so codecs that don't set it (VLenUTF8/VLenBytes, numcodecs
    wrappers) raised AttributeError on read — crashing every sharded read whose
    inner chain included such a codec.
    """
    # The variable-length StringDType resolves to a VLenUTF8Codec inner chain
    # (a fixed-width <U dtype would use BytesCodec, which has is_fixed_size).
    data = np.array(["aa", "bbbb", "c", "dddddd", "ee", "f"], dtype=np.dtypes.StringDType())
    with zarr.config.set({"codec_pipeline.path": pipeline_path}):
        arr = zarr.create_array(
            store=MemoryStore(),
            shape=(6,),
            chunks=(2,),
            shards=(6,),
            dtype=data.dtype,
            fill_value="",
        )
        arr[:] = data
        # full read (would hit the bulk-decode gate under Fused) ...
        assert np.array_equal(arr[:], data)
        # ... and a reordering read (partial-decode path)
        assert np.array_equal(arr.vindex[np.array([5, 4, 3, 2, 1, 0])], data[[5, 4, 3, 2, 1, 0]])


@pytest.mark.parametrize("chunks_per_shard", [(), (3,), (2, 3)])
def test_shard_reader_to_dict_vectorized(chunks_per_shard: tuple[int, ...]) -> None:
    """to_dict_vectorized derives its own coords and maps present chunks to buffers, empty to None.

    The reader is given the full per-shard chunk grid implicitly (it reads
    ``chunks_per_shard`` off its own index), so the result must contain every
    lexicographic coordinate as a key, with the stored bytes for present chunks
    and ``None`` for empty ones.
    """
    all_coords = list(lexicographic_order_coords(chunks_per_shard))
    # Lay two chunks back-to-back in the buffer; leave the rest (if any) empty.
    payload = b"abcdXY"
    index = _ShardIndex.create_empty(chunks_per_shard)
    index.set_chunk_slice(all_coords[0], slice(0, 4))
    present = {all_coords[0]: payload[0:4]}
    if len(all_coords) > 1:
        index.set_chunk_slice(all_coords[1], slice(4, 6))
        present[all_coords[1]] = payload[4:6]

    reader = _ShardReader()
    reader.index = index
    reader.buf = default_buffer_prototype().buffer.from_bytes(payload)

    result = reader.to_dict_vectorized()

    # Every lexicographic coordinate is present as a key, in order.
    assert list(result.keys()) == all_coords
    for coords in all_coords:
        buf = result[coords]
        if coords in present:
            assert buf is not None
            assert buf.to_bytes() == present[coords]
        else:
            assert buf is None


@pytest.mark.parametrize(
    "pipeline_path",
    [
        "zarr.core.codec_pipeline.FusedCodecPipeline",
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["single", "nested"])
@pytest.mark.parametrize(
    "selection",
    [
        pytest.param((np.array([3, 1, 2]), np.array([0, 2])), id="2d-arr-arr"),
        pytest.param((np.array([3, 0]), np.array([2, 0])), id="2d-arr-arr-unsorted-two-shards"),
        pytest.param((np.array([3, 1, 2]), 1, np.array([0, 2])), id="3d-arr-int-arr"),
        pytest.param((1, np.array([0, 2]), np.array([1, 3])), id="3d-int-arr-arr"),
        pytest.param((np.array([3, 1]), np.array([0, 2]), 2), id="3d-arr-arr-int"),
        pytest.param(
            (np.array([3, 1, 2]), np.array([0, 2]), np.array([1, 3])), id="3d-arr-arr-arr"
        ),
        pytest.param((np.array([3]), np.array([0, 2]), 1), id="3d-arr1-arr-int"),
    ],
)
def test_sharding_orthogonal_set_multiple_array_dims(
    selection: tuple[int | npt.NDArray[np.intp], ...], nested: bool, pipeline_path: str
) -> None:
    """Orthogonal set with more than one array-indexed dimension.

    ``OrthogonalIndexer`` converts such a chunk selection to an ``np.ix_`` tuple
    of broadcastable arrays before handing it to the codec pipeline. The
    sharding codec re-derives an indexer from that selection and gets a
    ``CoordinateIndexer``, whose projections address the value buffer flat.
    Regression test for the resulting shape mismatch on write.

    An integer index alongside the arrays is the case that a shape-equality
    guard misses: ``OrthogonalIndexer`` drops that axis from the value but
    ``np.ix_`` keeps it as a length-1 axis in the chunk selection, so the value
    and the re-derived indexer's ``sel_shape`` differ in rank while agreeing in
    element count.

    Parametrized over both pipelines because the partial-encode path is
    written twice -- ``_encode_partial_single`` for ``BatchedCodecPipeline``
    and ``_encode_partial_sync`` for ``FusedCodecPipeline``.
    """
    ndim = len(selection)
    shape = (4,) * ndim
    inner = ShardingCodec(chunk_shape=(1,) * ndim, codecs=(BytesCodec(),))
    serializer = ShardingCodec(
        chunk_shape=(2,) * ndim, codecs=((inner,) if nested else (BytesCodec(),))
    )
    base = np.arange(4**ndim, dtype="int32").reshape(shape)
    ix = np.ix_(*(np.atleast_1d(s) for s in selection))
    # The value is shaped like the orthogonal result: integer axes dropped.
    value_shape = tuple(len(s) for s in selection if not isinstance(s, int))
    value = np.arange(math.prod(value_shape), dtype="int32").reshape(value_shape) + 100

    with zarr.config.set({"codec_pipeline.path": pipeline_path}):
        a = zarr.create_array(
            MemoryStore(),
            shape=shape,
            chunks=(2,) + (4,) * (ndim - 1),
            dtype=base.dtype,
            serializer=serializer,
            compressors=None,
            fill_value=0,
        )
        a[:] = base
        a.oindex[selection] = value

        expected = base.copy()
        expected[ix] = value.reshape(expected[ix].shape)
        assert np.array_equal(a[:], expected)
        assert np.array_equal(a.oindex[selection], value)


@pytest.mark.parametrize(
    "pipeline_path",
    [
        "zarr.core.codec_pipeline.FusedCodecPipeline",
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
    ],
)
@pytest.mark.parametrize("store", ["memory", "local"], indirect=True)
@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("stored", [b"", b"abc"])
@pytest.mark.parametrize("op", ["full read", "partial read", "partial write"])
def test_sharding_truncated_shard_raises(
    pipeline_path: str, store: Store, index_location: IndexLocation, stored: bytes, op: str
) -> None:
    """A stored shard shorter than its index (zero-length included) is
    rejected by every read and partial-write path, under either pipeline,
    rather than read as missing by some paths and failing the checksum in
    others."""
    with zarr.config.set({"codec_pipeline.path": pipeline_path}):
        arr = zarr.create_array(
            store,
            shape=(8,),
            chunks=(2,),
            shards={"shape": (4,), "index_location": index_location},
            dtype="i4",
            compressors=None,
            fill_value=-1,
        )
        zarr.core.sync.sync(store.set("c/0", default_buffer_prototype().buffer.from_bytes(stored)))
        ops: dict[str, Callable[[], object]] = {
            "full read": lambda: arr[0:4],
            "partial read": lambda: arr[0:2],
            "partial write": lambda: arr.__setitem__(slice(0, 2), 7),
        }
        with pytest.raises(ValueError, match="too short to hold its index"):
            ops[op]()


@pytest.mark.filterwarnings(
    "ignore:Combining a `sharding_indexed` codec:zarr.errors.ZarrUserWarning"
)
@pytest.mark.parametrize(
    "inner_codecs",
    [
        (ShardingCodec(chunk_shape=(3, 10)),),
        (ShardingCodec(chunk_shape=(6, 20)),),
        (TransposeCodec(order=(1, 0)), ShardingCodec(chunk_shape=(10, 3))),
        (ShardingCodec(chunk_shape=(3, 10), codecs=(ShardingCodec(chunk_shape=(1, 5)),)),),
    ],
    ids=["divides", "equal", "after-transpose", "three-levels"],
)
def test_nested_sharding_roundtrip(inner_codecs: tuple[Any, ...]) -> None:
    """A sharding codec nested in a sharding codec is accepted when its inner chunk
    shape divides the chunk it encodes (the outer codec's inner chunk, as the codecs
    before it leave it, so permuted after a transpose), and data round-trips."""
    data = np.arange(1, 121, dtype="int32").reshape(6, 20)
    store = MemoryStore()
    arr = zarr.create_array(
        store,
        shape=data.shape,
        dtype=data.dtype,
        chunks=(6, 20),
        serializer=ShardingCodec(chunk_shape=(6, 20), codecs=inner_codecs),
    )
    arr[:] = data
    np.testing.assert_array_equal(zarr.open_array(store, mode="r")[:], data)


@pytest.mark.filterwarnings(
    "ignore:Combining a `sharding_indexed` codec:zarr.errors.ZarrUserWarning"
)
@pytest.mark.parametrize("nested_chunk_shape", [(4, 7), (12, 40), (3, 20, 1)])
def test_nested_sharding_rejects_indivisible_inner_chunk_shape(
    nested_chunk_shape: tuple[int, ...],
) -> None:
    """A sharding codec nested in a sharding codec is checked as the outer one is: an
    inner chunk shape that does not divide the chunk it encodes, or has another number
    of dimensions, is rejected when the array is created, and nothing is stored. Such
    arrays used to be created and to read back wrong data."""
    store = MemoryStore()
    with pytest.raises(ValueError, match="not divisible|same number of dimensions"):
        zarr.create_array(
            store,
            shape=(6, 20),
            dtype="int32",
            chunks=(6, 20),
            serializer=ShardingCodec(
                chunk_shape=(6, 20), codecs=(ShardingCodec(chunk_shape=nested_chunk_shape),)
            ),
        )
    assert store._store_dict == {}


@pytest.mark.parametrize("chunk_shape", [(0, 5), (5, 0), (False, 5), [0], 0])
def test_sharding_codec_rejects_inner_chunk_size_zero(chunk_shape: Any) -> None:
    """`ShardingCodec` rejects an inner chunk size of 0 (or `False`) when it is
    constructed, with a `ValueError` naming the dimension, so no array metadata, nested
    codec or stored document can hold one."""
    with pytest.raises(ValueError, match=r"Dimension \d: chunk edge length must be >= 1, got"):
        ShardingCodec(chunk_shape=chunk_shape)


@pytest.mark.filterwarnings(
    "ignore:Combining a `sharding_indexed` codec:zarr.errors.ZarrUserWarning"
)
def test_open_rejects_stored_nested_sharding_with_indivisible_inner_chunk_shape() -> None:
    """A stored array document whose nested sharding codec has an inner chunk shape
    that does not divide the chunk it encodes is rejected when the metadata is parsed,
    not when chunks are read or written."""
    valid = ArrayV3Metadata(
        shape=(6, 20),
        data_type=Int32(),
        chunk_grid={"name": "regular", "configuration": {"chunk_shape": (6, 20)}},
        chunk_key_encoding={"name": "default"},
        fill_value=0,
        codecs=(ShardingCodec(chunk_shape=(6, 20), codecs=(ShardingCodec(chunk_shape=(3, 10)),)),),
        attributes={},
        dimension_names=None,
    )
    doc: Any = valid.to_dict()
    doc["codecs"][0]["configuration"]["codecs"][0]["configuration"]["chunk_shape"] = (4, 7)
    with pytest.raises(ValueError, match="not divisible"):
        ArrayV3Metadata.from_dict(doc)


# Each layout pairs codecs with a fill value the inner chain can encode, as the codecs
# before it leave that value, and one it cannot. The accepted fill value is chosen so
# that neither the data type's default scalar (0) nor, where a filter precedes the
# sharding codec, the array's fill value as given would pass the inner chain.
_INNER_CHAIN_FILL_LAYOUTS: dict[str, tuple[dict[str, Any], int, int]] = {
    # `scale_offset` inside the shard: the inner chain encodes [100, 65535].
    "inside-shard": (
        {"chunks": (4,), "shards": (16,), "filters": [ScaleOffset(offset=100)]},
        100,
        0,
    ),
    # `scale_offset` before the sharding codec doubles the fill value, so the inner
    # chain sees 120 for an array fill value of 60, and 80 for 40. Its own
    # `scale_offset` encodes [100, 65535].
    "behind-filter": (
        {
            "chunks": (16,),
            "filters": [ScaleOffset(scale=2)],
            "serializer": ShardingCodec(
                chunk_shape=(4,), codecs=[ScaleOffset(offset=100), BytesCodec()]
            ),
        },
        60,
        40,
    ),
    # The fill value reaches a sharding codec nested in another one.
    "nested": (
        {
            "chunks": (16,),
            "serializer": ShardingCodec(
                chunk_shape=(8,),
                codecs=[
                    ShardingCodec(chunk_shape=(4,), codecs=[ScaleOffset(offset=100), BytesCodec()])
                ],
            ),
        },
        100,
        0,
    ),
}


@pytest.mark.filterwarnings(
    "ignore:Combining a `sharding_indexed` codec:zarr.errors.ZarrUserWarning"
)
@pytest.mark.parametrize("layout", _INNER_CHAIN_FILL_LAYOUTS)
def test_sharding_inner_chain_probed_with_array_fill_value(layout: str) -> None:
    """A sharding codec's inner chain is validated against the array's fill value, as
    the codecs before it leave it, not against the data type's default scalar
    (https://github.com/zarr-developers/zarr-python/issues/4511). The array is created,
    reads its fill value before any write, and round-trips a partial write."""
    codecs, fill_value, _ = _INNER_CHAIN_FILL_LAYOUTS[layout]
    store = MemoryStore()
    arr = zarr.create_array(
        store, shape=(16,), dtype="uint16", fill_value=fill_value, compressors=None, **codecs
    )
    expected = np.full(16, fill_value, dtype="uint16")
    np.testing.assert_array_equal(arr[:], expected)
    written = np.arange(110, 114, dtype="uint16")
    arr[4:8] = written
    expected[4:8] = written
    np.testing.assert_array_equal(zarr.open_array(store, mode="r")[:], expected)


@pytest.mark.filterwarnings(
    "ignore:Combining a `sharding_indexed` codec:zarr.errors.ZarrUserWarning"
)
@pytest.mark.parametrize("layout", _INNER_CHAIN_FILL_LAYOUTS)
def test_sharding_rejects_fill_value_inner_chain_cannot_encode(layout: str) -> None:
    """An array whose fill value the inner chain cannot encode is rejected: an
    unwritten inner chunk holds the fill value, so the array could not be read before
    its first write."""
    codecs, _, fill_value = _INNER_CHAIN_FILL_LAYOUTS[layout]
    with pytest.raises(ValueError, match="outside the range"):
        zarr.create_array(
            MemoryStore(),
            shape=(16,),
            dtype="uint16",
            fill_value=fill_value,
            compressors=None,
            **codecs,
        )


@pytest.mark.filterwarnings("ignore:Numcodecs codecs are not in the Zarr version 3 specification")
def test_sharding_rejects_filter_that_changes_the_number_of_dimensions() -> None:
    """A sharding codec behind a filter that flattens each chunk is rejected: the array's
    chunk grid, which the inner chunk shape is checked against, says nothing about the
    flattened chunk. Accepting it lost the end of each chunk whose flattened length the
    inner chunk size did not divide."""
    with pytest.raises(ValueError, match="has 1 dimensions, but the array's chunk grid has 2"):
        zarr.create_array(
            MemoryStore(),
            shape=(8, 8),
            chunks=(8, 8),
            dtype="bool",
            filters=[PackBits()],
            serializer=ShardingCodec(chunk_shape=(8,)),
            compressors=None,
        )
