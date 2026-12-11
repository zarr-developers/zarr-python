import dataclasses
import inspect
import json
import math
import multiprocessing as mp
import pickle
import re
import sys
from collections.abc import AsyncIterator
from itertools import accumulate, starmap
from typing import TYPE_CHECKING, Any, Literal
from unittest import mock

import numcodecs
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from packaging.version import Version

import zarr.api.asynchronous
import zarr.api.synchronous as sync_api
from tests.conftest import json_attributes, skip_object_dtype
from zarr import Array, Group
from zarr.abc.store import Store
from zarr.codecs import (
    BytesCodec,
    GzipCodec,
    TransposeCodec,
    ZstdCodec,
)
from zarr.core._info import ArrayInfo
from zarr.core.array import (
    AsyncArray,
    CompressorsLike,
    FiltersLike,
    ShardsLike,
    _iter_chunk_coords,
    _iter_chunk_regions,
    _iter_shard_coords,
    _iter_shard_keys,
    _iter_shard_regions,
    _parse_chunk_encoding_v2,
    _parse_chunk_encoding_v3,
    _shards_initialized,
    create_array,
    default_filters_v2,
    default_serializer_v3,
)
from zarr.core.array_spec import ArrayConfig, ArrayConfigParams
from zarr.core.buffer import NDArrayLike, NDArrayLikeOrScalar, cpu, default_buffer_prototype
from zarr.core.chunk_grids import (
    SHARDED_INNER_CHUNK_MAX_BYTES,
    guess_chunks,
    normalize_chunks_nd,
    resolve_outer_and_inner_chunks,
)
from zarr.core.chunk_key_encodings import ChunkKeyEncodingParams
from zarr.core.common import JSON, ChunksLike, ZarrFormat, ceildiv
from zarr.core.dtype import (
    DateTime64,
    Float32,
    Float64,
    Int16,
    Structured,
    TimeDelta64,
    UInt8,
    VariableLengthBytes,
    VariableLengthUTF8,
    ZDType,
    parse_dtype,
)
from zarr.core.dtype.common import ENDIANNESS_STR, EndiannessStr
from zarr.core.dtype.npy.common import NUMPY_ENDIANNESS_STR, endianness_from_numpy_str
from zarr.core.group import AsyncGroup
from zarr.core.indexing import BasicIndexer, _iter_grid, _iter_regions
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.core.metadata.v3 import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.errors import (
    ContainsArrayError,
    ContainsGroupError,
    ZarrUserWarning,
)
from zarr.storage import LocalStore, MemoryStore, StorePath
from zarr.storage._logging import LoggingStore
from zarr.types import AnyArray, AnyAsyncArray

from .test_dtype.conftest import zdtype_examples

if TYPE_CHECKING:
    from zarr.abc.codec import CodecJSON_V3


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("overwrite", [True, False])
@pytest.mark.parametrize("extant_node", ["array", "group"])
def test_array_creation_existing_node(
    store: LocalStore | MemoryStore,
    zarr_format: ZarrFormat,
    overwrite: bool,
    extant_node: Literal["array", "group"],
) -> None:
    """
    Check that an existing array or group is handled as expected during array creation.
    """
    spath = StorePath(store)
    group = Group.from_store(spath, zarr_format=zarr_format)
    expected_exception: type[ContainsArrayError | ContainsGroupError]
    if extant_node == "array":
        expected_exception = ContainsArrayError
        _ = group.create_array("extant", shape=(10,), dtype="uint8")
    elif extant_node == "group":
        expected_exception = ContainsGroupError
        _ = group.create_group("extant")
    else:
        raise AssertionError

    new_shape = (2, 2)
    new_dtype = "float32"

    if overwrite:
        if not store.supports_deletes:
            pytest.skip("store does not support deletes")
        arr_new = zarr.create_array(
            spath / "extant",
            shape=new_shape,
            dtype=new_dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
        )
        assert arr_new.shape == new_shape
        assert arr_new.dtype == new_dtype
    else:
        with pytest.raises(expected_exception):
            arr_new = zarr.create_array(
                spath / "extant",
                shape=new_shape,
                dtype=new_dtype,
                overwrite=overwrite,
                zarr_format=zarr_format,
            )


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
async def test_create_creates_parents(
    store: LocalStore | MemoryStore, zarr_format: ZarrFormat
) -> None:
    # prepare a root node, with some data set
    await zarr.api.asynchronous.open_group(
        store=store, path="a", zarr_format=zarr_format, attributes={"key": "value"}
    )

    # create a child node with a couple intermediates
    await zarr.api.asynchronous.create(
        shape=(2, 2), store=store, path="a/b/c/d", zarr_format=zarr_format
    )
    parts = ["a", "a/b", "a/b/c"]

    if zarr_format == 2:
        files = [".zattrs", ".zgroup"]
    else:
        files = ["zarr.json"]

    expected = [f"{part}/{file}" for file in files for part in parts]

    if zarr_format == 2:
        expected.extend([".zattrs", ".zgroup", "a/b/c/d/.zarray", "a/b/c/d/.zattrs"])
    else:
        expected.extend(["zarr.json", "a/b/c/d/zarr.json"])

    expected = sorted(expected)

    result = sorted([x async for x in store.list_prefix("")])

    assert result == expected

    paths = ["a", "a/b", "a/b/c"]
    for path in paths:
        g = await zarr.api.asynchronous.open_group(store=store, path=path)
        assert isinstance(g, AsyncGroup)


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_array_name_properties_no_group(
    store: LocalStore | MemoryStore, zarr_format: ZarrFormat
) -> None:
    arr = zarr.create_array(
        store=store, shape=(100,), chunks=(10,), zarr_format=zarr_format, dtype=">i4"
    )
    assert arr.path == ""
    assert arr.name == "/"
    assert arr.basename == ""


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_array_name_properties_with_group(
    store: LocalStore | MemoryStore, zarr_format: ZarrFormat
) -> None:
    root = Group.from_store(store=store, zarr_format=zarr_format)
    foo = root.create_array("foo", shape=(100,), chunks=(10,), dtype="i4")
    assert foo.path == "foo"
    assert foo.name == "/foo"
    assert foo.basename == "foo"

    bar = root.create_group("bar")
    spam = bar.create_array("spam", shape=(100,), chunks=(10,), dtype="i4")

    assert spam.path == "bar/spam"
    assert spam.name == "/bar/spam"
    assert spam.basename == "spam"


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("specify_fill_value", [True, False])
@pytest.mark.parametrize(
    "zdtype", zdtype_examples, ids=tuple(str(type(v)) for v in zdtype_examples)
)
def test_array_fill_value_default(
    store: MemoryStore, specify_fill_value: bool, zdtype: ZDType[Any, Any]
) -> None:
    """
    Test that creating an array with the fill_value parameter set to None, or unspecified,
    results in the expected fill_value attribute of the array, i.e. the default value of the dtype
    """
    shape = (10,)
    if specify_fill_value:
        arr = zarr.create_array(
            store=store,
            shape=shape,
            dtype=zdtype,
            zarr_format=3,
            chunks=shape,
            fill_value=None,
        )
    else:
        arr = zarr.create_array(store=store, shape=shape, dtype=zdtype, zarr_format=3, chunks=shape)
    expected_fill_value = zdtype.default_scalar()
    if isinstance(expected_fill_value, np.datetime64 | np.timedelta64):
        if np.isnat(expected_fill_value):
            assert np.isnat(arr.fill_value)
    elif isinstance(expected_fill_value, np.floating | np.complexfloating):
        if np.isnan(expected_fill_value):
            assert np.isnan(arr.fill_value)
    else:
        assert arr.fill_value == expected_fill_value
    # A simpler check would be to ensure that arr.fill_value.dtype == arr.dtype
    # But for some numpy data types (namely, U), scalars might not have length. An empty string
    # scalar from a `>U4` array would have dtype `>U`, and arr.fill_value.dtype == arr.dtype will fail.

    assert type(arr.fill_value) is type(np.array([arr.fill_value], dtype=arr.dtype)[0])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize(
    ("dtype_str", "fill_value"),
    [("bool", True), ("uint8", 99), ("float32", -99.9), ("complex64", 3 + 4j)],
)
def test_array_v3_fill_value(store: MemoryStore, fill_value: int, dtype_str: str) -> None:
    shape = (10,)
    arr = zarr.create_array(
        store=store,
        shape=shape,
        dtype=dtype_str,
        zarr_format=3,
        chunks=shape,
        fill_value=fill_value,
    )

    assert arr.fill_value == np.dtype(dtype_str).type(fill_value)
    assert arr.fill_value.dtype == arr.dtype


@pytest.mark.parametrize("store", ["memory"], indirect=True)
async def test_array_v3_nan_fill_value(store: MemoryStore) -> None:
    shape = (10,)
    arr = zarr.create_array(
        store=store,
        shape=shape,
        dtype=np.float64,
        zarr_format=3,
        chunks=shape,
        fill_value=np.nan,
    )
    arr[:] = np.nan

    assert np.isnan(arr.fill_value)
    assert arr.fill_value.dtype == arr.dtype
    # all fill value chunk is an empty chunk, and should not be written
    assert len([a async for a in store.list_prefix("/")]) == 0


@pytest.mark.parametrize("store", ["local"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
async def test_serializable_async_array(
    store: LocalStore | MemoryStore, zarr_format: ZarrFormat
) -> None:
    expected = await zarr.api.asynchronous.create_array(
        store=store, shape=(100,), chunks=(10,), zarr_format=zarr_format, dtype="i4"
    )
    # await expected.setitems(list(range(100)))

    p = pickle.dumps(expected)
    actual = pickle.loads(p)

    assert actual == expected
    # np.testing.assert_array_equal(await actual.getitem(slice(None)), await expected.getitem(slice(None)))
    # TODO: uncomment the parts of this test that will be impacted by the config/prototype changes in flight


@pytest.mark.parametrize("store", ["local"], indirect=["store"])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_serializable_sync_array(store: LocalStore, zarr_format: ZarrFormat) -> None:
    expected = zarr.create_array(
        store=store, shape=(100,), chunks=(10,), zarr_format=zarr_format, dtype="i4"
    )
    expected[:] = list(range(100))

    p = pickle.dumps(expected)
    actual = pickle.loads(p)

    assert actual == expected
    np.testing.assert_array_equal(actual[:], expected[:])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("zarr_format", [2, 3, "invalid"])
def test_storage_transformers(store: MemoryStore, zarr_format: ZarrFormat | str) -> None:
    """
    Test that providing an actual storage transformer produces a warning and otherwise passes through
    """
    metadata_dict: dict[str, JSON]
    if zarr_format == 3:
        metadata_dict = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": (10,),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (1,)}},
            "data_type": "uint8",
            "chunk_key_encoding": {"name": "v2", "configuration": {"separator": "/"}},
            "codecs": (BytesCodec().to_dict(),),
            "fill_value": 0,
            "storage_transformers": ({"test": "should_raise"}),
        }
    else:
        metadata_dict = {
            "zarr_format": zarr_format,
            "shape": (10,),
            "chunks": (1,),
            "dtype": "|u1",
            "dimension_separator": ".",
            "codecs": (BytesCodec().to_dict(),),
            "fill_value": 0,
            "order": "C",
            "storage_transformers": ({"test": "should_raise"}),
        }
    if zarr_format == 3:
        match = "Arrays with storage transformers are not supported in zarr-python at this time."
        with pytest.raises(ValueError, match=match):
            Array.from_dict(StorePath(store), data=metadata_dict)
    elif zarr_format == 2:
        # no warning
        Array.from_dict(StorePath(store), data=metadata_dict)
    else:
        match = f"Invalid zarr_format: {zarr_format}. Expected 2 or 3"
        with pytest.raises(ValueError, match=match):
            Array.from_dict(StorePath(store), data=metadata_dict)


@pytest.mark.parametrize("test_cls", [AnyArray, AnyAsyncArray])
@pytest.mark.parametrize("nchunks", [2, 5, 10])
def test_nchunks(test_cls: type[AnyArray] | type[AnyAsyncArray], nchunks: int) -> None:
    """
    Test that nchunks returns the number of chunks defined for the array.
    """
    store = MemoryStore()
    shape = 100
    arr = zarr.create_array(store, shape=(shape,), chunks=(ceildiv(shape, nchunks),), dtype="i4")
    expected = nchunks
    if test_cls == Array:
        observed = arr.nchunks
    else:
        observed = arr.async_array.nchunks
    assert observed == expected


@pytest.mark.parametrize("test_cls", [Array, AsyncArray])
@pytest.mark.parametrize(
    ("shape", "shard_shape", "chunk_shape"),
    [((10,), None, (1,)), ((10,), (1,), (1,)), ((40,), (20,), (5,))],
)
async def test_nchunks_initialized(
    test_cls: type[AnyArray] | type[AnyAsyncArray],
    shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
) -> None:
    """
    Test that nchunks_initialized accurately returns the number of stored partitions.
    """
    store = MemoryStore()
    if shard_shape is None:
        chunks_per_shard = 1
    else:
        chunks_per_shard = np.prod(np.array(shard_shape) // np.array(chunk_shape))

    arr = zarr.create_array(store, shape=shape, shards=shard_shape, chunks=chunk_shape, dtype="i1")

    # write chunks one at a time
    for idx, region in enumerate(arr._iter_shard_regions()):
        arr[region] = 1
        expected = idx + 1
        if test_cls == Array:
            observed = arr._nshards_initialized
            assert observed == arr.nchunks_initialized // chunks_per_shard
        else:
            observed = await arr.async_array._nshards_initialized()
            assert observed == await arr.async_array.nchunks_initialized() // chunks_per_shard
        assert observed == expected

    # delete chunks
    for idx, key in enumerate(arr._iter_shard_keys()):
        sync(arr.store_path.store.delete(key))
        if test_cls == Array:
            observed = arr._nshards_initialized
            assert observed == arr.nchunks_initialized // chunks_per_shard
        else:
            observed = await arr.async_array._nshards_initialized()
            assert observed == await arr.async_array.nchunks_initialized() // chunks_per_shard
        expected = arr._nshards - idx - 1
        assert observed == expected


@pytest.mark.parametrize("path", ["", "foo"])
@pytest.mark.parametrize(
    ("shape", "shard_shape", "chunk_shape"),
    [((10,), None, (1,)), ((10,), (1,), (1,)), ((40,), (20,), (5,))],
)
async def test_chunks_initialized(
    path: str, shape: tuple[int, ...], shard_shape: tuple[int, ...], chunk_shape: tuple[int, ...]
) -> None:
    """
    Test that chunks_initialized accurately returns the keys of stored chunks.
    """
    store = MemoryStore()
    arr = zarr.create_array(
        store, name=path, shape=shape, shards=shard_shape, chunks=chunk_shape, dtype="i1"
    )
    if path:
        await store.set(path, cpu.Buffer.from_bytes(b""))

    chunks_accumulated = tuple(
        accumulate(tuple(tuple(v.split(" ")) for v in arr._iter_shard_keys()))
    )
    for keys, region in zip(chunks_accumulated, arr._iter_shard_regions(), strict=False):
        arr[region] = 1
        observed = sorted(await _shards_initialized(arr.async_array))
        expected = sorted(keys)
        assert observed == expected


def test_nbytes_stored() -> None:
    arr = zarr.create(shape=(100,), chunks=(10,), dtype="i4", codecs=[BytesCodec(endian="little")])
    result = arr.nbytes_stored()
    assert result == 502  # the size of the metadata document. This is a fragile test.
    arr[:50] = 1
    result = arr.nbytes_stored()
    assert result == 702  # the size with 5 chunks filled.
    arr[50:] = 2
    result = arr.nbytes_stored()
    assert result == 902  # the size with all chunks filled.


async def test_nbytes_stored_async() -> None:
    arr = await zarr.api.asynchronous.create(
        shape=(100,), chunks=(10,), dtype="i4", codecs=[BytesCodec(endian="little")]
    )
    result = await arr.nbytes_stored()
    assert result == 502  # the size of the metadata document. This is a fragile test.
    await arr.setitem(slice(50), 1)
    result = await arr.nbytes_stored()
    assert result == 702  # the size with 5 chunks filled.
    await arr.setitem(slice(50, 100), 2)
    result = await arr.nbytes_stored()
    assert result == 902  # the size with all chunks filled.


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("depth", [0, 1, 8, 32, 65, 100])
@settings(max_examples=20, deadline=None)
@given(data=st.data())
def test_update_attrs(zarr_format: ZarrFormat, depth: int, data: st.DataObject) -> None:
    # regression test for https://github.com/zarr-developers/zarr-python/issues/2328
    store = MemoryStore()
    arr = zarr.create_array(
        store=store, shape=(5,), chunks=(5,), dtype="f8", zarr_format=zarr_format
    )
    attributes = data.draw(json_attributes(depth=depth))
    for key, value in attributes.items():
        arr.attrs[key] = value
    assert dict(arr.attrs) == attributes

    arr2 = zarr.open_array(store=store, zarr_format=zarr_format)
    assert dict(arr2.attrs) == attributes


@pytest.mark.parametrize(("chunks", "shards"), [((2, 2), None), ((2, 2), (4, 4))])
class TestInfo:
    def test_info_v2(self, chunks: tuple[int, int], shards: tuple[int, int] | None) -> None:
        arr = zarr.create_array(store={}, shape=(8, 8), dtype="f8", chunks=chunks, zarr_format=2)
        result = arr.info
        expected = ArrayInfo(
            _zarr_format=2,
            _data_type=arr.async_array._zdtype,
            _fill_value=arr.fill_value,
            _shape=(8, 8),
            _chunk_shape=chunks,
            _shard_shape=None,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _count_bytes=512,
            _compressors=(numcodecs.Zstd(),),
        )
        assert result == expected

    def test_info_v3(self, chunks: tuple[int, int], shards: tuple[int, int] | None) -> None:
        arr = zarr.create_array(store={}, shape=(8, 8), dtype="f8", chunks=chunks, shards=shards)
        result = arr.info
        expected = ArrayInfo(
            _zarr_format=3,
            _data_type=arr.async_array._zdtype,
            _fill_value=arr.fill_value,
            _shape=(8, 8),
            _chunk_shape=chunks,
            _shard_shape=shards,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _compressors=(ZstdCodec(),),
            _serializer=BytesCodec(endian="little"),
            _count_bytes=512,
        )
        assert result == expected

    def test_info_complete(self, chunks: tuple[int, int], shards: tuple[int, int] | None) -> None:
        arr = zarr.create_array(
            store={},
            shape=(8, 8),
            dtype="f8",
            chunks=chunks,
            shards=shards,
            compressors=(),
        )
        result = arr.info_complete()
        expected = ArrayInfo(
            _zarr_format=3,
            _data_type=arr.async_array._zdtype,
            _fill_value=arr.fill_value,
            _shape=(8, 8),
            _chunk_shape=chunks,
            _shard_shape=shards,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _serializer=BytesCodec(endian="little"),
            _count_bytes=512,
            _count_chunks_initialized=0,
            _count_bytes_stored=521 if shards is None else 982,  # the metadata?
        )
        assert result == expected

        arr[:4, :4] = 10
        result = arr.info_complete()
        if shards is None:
            expected = dataclasses.replace(
                expected, _count_chunks_initialized=4, _count_bytes_stored=649
            )
        else:
            expected = dataclasses.replace(
                expected, _count_chunks_initialized=1, _count_bytes_stored=1178
            )
        assert result == expected

    async def test_info_v2_async(
        self, chunks: tuple[int, int], shards: tuple[int, int] | None
    ) -> None:
        arr = await zarr.api.asynchronous.create_array(
            store={}, shape=(8, 8), dtype="f8", chunks=chunks, zarr_format=2
        )
        result = arr.info
        expected = ArrayInfo(
            _zarr_format=2,
            _data_type=Float64(),
            _fill_value=arr.metadata.fill_value,
            _shape=(8, 8),
            _chunk_shape=(2, 2),
            _shard_shape=None,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _count_bytes=512,
            _compressors=(numcodecs.Zstd(),),
        )
        assert result == expected

    async def test_info_v3_async(
        self, chunks: tuple[int, int], shards: tuple[int, int] | None
    ) -> None:
        arr = await zarr.api.asynchronous.create_array(
            store={},
            shape=(8, 8),
            dtype="f8",
            chunks=chunks,
            shards=shards,
        )
        result = arr.info
        expected = ArrayInfo(
            _zarr_format=3,
            _data_type=arr._zdtype,
            _fill_value=arr.metadata.fill_value,
            _shape=(8, 8),
            _chunk_shape=chunks,
            _shard_shape=shards,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _compressors=(ZstdCodec(),),
            _serializer=BytesCodec(endian="little"),
            _count_bytes=512,
        )
        assert result == expected

    async def test_info_complete_async(
        self, chunks: tuple[int, int], shards: tuple[int, int] | None
    ) -> None:
        arr = await zarr.api.asynchronous.create_array(
            store={},
            dtype="f8",
            shape=(8, 8),
            chunks=chunks,
            shards=shards,
            compressors=None,
        )
        result = await arr.info_complete()
        expected = ArrayInfo(
            _zarr_format=3,
            _data_type=arr._zdtype,
            _fill_value=arr.metadata.fill_value,
            _shape=(8, 8),
            _chunk_shape=chunks,
            _shard_shape=shards,
            _order="C",
            _read_only=False,
            _store_type="MemoryStore",
            _serializer=BytesCodec(endian="little"),
            _count_bytes=512,
            _count_chunks_initialized=0,
            _count_bytes_stored=521 if shards is None else 982,  # the metadata?
        )
        assert result == expected

        await arr.setitem((slice(4), slice(4)), 10)
        result = await arr.info_complete()
        if shards is None:
            expected = dataclasses.replace(
                expected, _count_chunks_initialized=4, _count_bytes_stored=553
            )
        else:
            expected = dataclasses.replace(
                expected, _count_chunks_initialized=1, _count_bytes_stored=1178
            )


def _chunk_keys(store: Store) -> set[str]:
    return {key for key in sync(_collect(store.list())) if not key.endswith("zarr.json")}


async def _collect(it: AsyncIterator[str]) -> list[str]:
    return [key async for key in it]


def _chunk_bytes(store: Store) -> dict[str, bytes]:
    proto = default_buffer_prototype()
    return {
        key: sync(store.get(key, prototype=proto)).to_bytes()  # type: ignore[union-attr]
        for key in _chunk_keys(store)
    }


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("extent", [3, 4, 9])
def test_prepend_writes_in_front_and_leaves_every_existing_chunk_untouched(
    store: MemoryStore, extent: int
) -> None:
    z = zarr.create_array(store=store, shape=(6, 4), chunks=(4, 2), dtype="int32", fill_value=-1)
    data = np.arange(24, dtype="int32").reshape(6, 4)
    z[:] = data
    before = _chunk_bytes(store)
    assert set(before) == {"c/0/0", "c/0/1", "c/1/0", "c/1/1"}

    front = np.full((extent, 4), 7, dtype="int32")
    assert z.prepend(front, axis=0) == (6 + extent, 4)

    after = _chunk_bytes(store)
    assert {k: after[k] for k in before} == before
    first = -(-extent // 4)
    assert set(after) - set(before) == {f"c/{-g}/{d}" for g in range(1, first + 1) for d in (0, 1)}
    np.testing.assert_array_equal(z[:extent], front)
    np.testing.assert_array_equal(z[extent:], data)
    assert z.domain == ((-extent, 6), (0, 4))
    document = _read_document(store)
    assert document["chunk_grid"] == {"name": "regular", "configuration": {"chunk_shape": [4, 2]}}
    assert document["bounds"] == {"inclusive_min": [-extent, 0], "exclusive_max": [6, 4]}
    assert "shape" not in document
    reopened = zarr.open_array(store=store, mode="r")
    assert reopened.domain == z.domain
    np.testing.assert_array_equal(reopened[:], z[:])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_prepend_twice_and_resize_keep_coordinates_stable(store: MemoryStore) -> None:
    z = zarr.create_array(store=store, shape=(5,), chunks=(4,), dtype="int16", fill_value=0)
    z[:] = np.arange(5, dtype="int16")
    z.prepend(np.array([-2, -1], dtype="int16"))
    z.prepend(np.array([-5, -4, -3], dtype="int16"))
    assert z.domain == ((-5, 5),)
    np.testing.assert_array_equal(z[:], np.arange(-5, 5))
    assert _chunk_keys(store) == {"c/-2", "c/-1", "c/0", "c/1"}

    z.resize((7,))
    assert z.domain == ((-5, 2),)
    np.testing.assert_array_equal(z[:], np.arange(-5, 2))
    assert _chunk_keys(store) == {"c/-2", "c/-1", "c/0"}

    assert z.append(np.array([2, 3, 4], dtype="int16")) == (10,)
    assert z.domain == ((-5, 5),)
    np.testing.assert_array_equal(z[:], np.arange(-5, 5))
    assert _chunk_keys(store) == {"c/-2", "c/-1", "c/0", "c/1"}


def _v3_metadata(z: zarr.Array[Any]) -> ArrayV3Metadata:
    assert isinstance(z.metadata, ArrayV3Metadata)
    return z.metadata


def _bounded_reference() -> tuple[zarr.Array[Any], npt.NDArray[Any]]:
    z = zarr.create_array(store={}, shape=(7, 9), chunks=(3, 4), dtype="int32", fill_value=-1)
    ref = np.arange(63, dtype="int32").reshape(7, 9)
    z[:] = ref
    z.prepend(np.full((2, 9), 100, dtype="int32"), axis=0)
    z.prepend(np.full((9, 3), 200, dtype="int32"), axis=1)
    ref = np.concatenate([np.full((2, 9), 100, dtype="int32"), ref], axis=0)
    ref = np.concatenate([np.full((9, 3), 200, dtype="int32"), ref], axis=1)
    assert _v3_metadata(z).first_chunk_offset == (1, 1)
    return z, ref


@pytest.mark.parametrize(
    "selection",
    [
        (0, 0),
        (slice(None), slice(None)),
        (slice(0, 2), slice(1, 10)),
        (slice(None, None, 2), slice(1, None, 3)),
        (slice(1, 8), 5),
    ],
)
def test_basic_selection_matches_numpy_on_a_partial_first_chunk(selection: Any) -> None:
    z, ref = _bounded_reference()
    np.testing.assert_array_equal(z[selection], ref[selection])
    z[selection] = 9
    ref[selection] = 9
    np.testing.assert_array_equal(z[:], ref)


def test_advanced_selections_match_numpy_on_a_partial_first_chunk() -> None:
    z, ref = _bounded_reference()
    rows = np.array([0, 2, 3, 8])
    cols = np.array([11, 0, 3, 4])
    mask = np.zeros(ref.shape, dtype=bool)
    mask[0, 0] = mask[2, 3] = mask[8, 11] = True
    row_mask = np.zeros(ref.shape[0], dtype=bool)
    row_mask[[0, 1, 5]] = True

    np.testing.assert_array_equal(z.get_orthogonal_selection((rows, cols)), ref[np.ix_(rows, cols)])
    np.testing.assert_array_equal(
        z.get_orthogonal_selection((row_mask, slice(0, 4))), ref[row_mask, :4]
    )
    np.testing.assert_array_equal(z.get_coordinate_selection((rows, cols)), ref[rows, cols])
    np.testing.assert_array_equal(z.get_mask_selection(mask), ref[mask])
    np.testing.assert_array_equal(z.get_block_selection((0, 0)), ref[:2, :3])
    np.testing.assert_array_equal(z.get_block_selection((slice(0, 2), 1)), ref[:5, 3:7])

    z.set_orthogonal_selection((rows, cols), 1)
    ref[np.ix_(rows, cols)] = 1
    z.set_coordinate_selection((np.array([0, 8]), np.array([0, 11])), 2)
    ref[[0, 8], [0, 11]] = 2
    z.set_mask_selection(mask, 3)
    ref[mask] = 3
    z.set_orthogonal_selection((row_mask, slice(0, 2)), 4)
    ref[row_mask, :2] = 4
    z.set_block_selection((0, 0), 5)
    ref[:2, :3] = 5
    np.testing.assert_array_equal(z[:], ref)


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_prepend_on_a_sharded_array_by_part_of_a_shard(store: MemoryStore) -> None:
    z = zarr.create_array(
        store=store, shape=(4, 2), chunks=(2, 2), shards=(4, 2), dtype="int16", fill_value=0
    )
    z[:] = 1
    before = _chunk_bytes(store)
    assert set(before) == {"c/0/0"}

    z.prepend(np.full((3, 2), 3, dtype="int16"), axis=0)

    np.testing.assert_array_equal(z[:3], 3)
    np.testing.assert_array_equal(z[3:], 1)
    after = _chunk_bytes(store)
    assert after["c/0/0"] == before["c/0/0"]
    assert set(after) == {"c/-1/0", "c/0/0"}


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_prepend_validates_its_input(store: MemoryStore) -> None:
    z = zarr.create_array(store=store, shape=(4, 3), chunks=(2, 3), dtype="uint8")
    with pytest.raises(ValueError, match="not compatible"):
        z.prepend(np.zeros((2, 4), dtype="uint8"), axis=0)
    with pytest.raises(ValueError, match="out of range"):
        z.prepend(np.zeros((2, 3), dtype="uint8"), axis=2)
    assert z.prepend([[4, 5, 6]]) == (5, 3)
    np.testing.assert_array_equal(z[0], [4, 5, 6])
    assert z.prepend(np.zeros((0, 3), dtype="uint8")) == (5, 3)


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_prepend_along_a_negative_axis_with_a_dot_separator(store: MemoryStore) -> None:
    z = zarr.create_array(
        store=store,
        shape=(2, 4),
        chunks=(2, 2),
        dtype="uint8",
        chunk_key_encoding={"name": "default", "separator": "."},
    )
    z[:] = 1
    assert z.prepend(np.full((2, 2), 5, dtype="uint8"), axis=-1) == (2, 6)
    np.testing.assert_array_equal(z[:, :2], 5)
    np.testing.assert_array_equal(z[:, 2:], 1)
    assert _chunk_keys(store) == {"c.0.-1", "c.0.0", "c.0.1"}


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_prepend_refuses_v2_and_rectilinear_arrays(
    store: MemoryStore, zarr_format: ZarrFormat
) -> None:
    z = zarr.create_array(
        store=store, shape=(4,), chunks=(2,), dtype="int8", zarr_format=zarr_format
    )
    if zarr_format == 2:
        with pytest.raises(TypeError, match="regular chunk grid"):
            z.prepend(np.zeros(2, dtype="int8"))
        assert z.shape == (4,)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        rectilinear = zarr.create_array(
            store=MemoryStore(), shape=(4,), chunks=[[2, 2]], dtype="int8"
        )
        with pytest.raises(TypeError, match="regular chunk grid"):
            rectilinear.prepend(np.zeros(2, dtype="int8"))


def _write_document(store: Store, document: dict[str, Any]) -> None:
    buffer = default_buffer_prototype().buffer.from_bytes(json.dumps(document).encode())
    sync(store.set("zarr.json", buffer))


def _read_document(store: Store) -> dict[str, Any]:
    buffer = sync(store.get("zarr.json", prototype=default_buffer_prototype()))
    assert buffer is not None
    return json.loads(buffer.to_bytes())  # type: ignore[no-any-return]


OFFSET_GRID: dict[str, Any] = {
    "name": "offset",
    "configuration": {
        "offset": [1, -1],
        "base_chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 5]}},
    },
}


def _open_offset_grid_array(store: Store) -> zarr.Array[Any]:
    """The 6 x 7 array of the offset chunk grid's registry entry: chunk 0 begins at (1, -1),
    the first element is at (-1, 0)."""
    zarr.create_array(store=store, shape=(6, 7), chunks=(4, 5), dtype="int32", fill_value=-1)
    document = _read_document(store)
    del document["shape"]
    document["bounds"] = {"inclusive_min": [-1, 0], "exclusive_max": [5, 7]}
    document["chunk_grid"] = OFFSET_GRID
    _write_document(store, document)
    return zarr.open_array(store=store, mode="r+")


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_bounds_round_trip_and_exactly_one_of_shape_and_bounds(store: MemoryStore) -> None:
    zarr.create_array(store=store, shape=(6, 4), chunks=(4, 2), dtype="int8")
    document = _read_document(store)
    assert "bounds" not in document

    document["bounds"] = {"inclusive_min": [-3, 2], "exclusive_max": [3, 6]}
    _write_document(store, document)
    with pytest.raises(ValueError, match="exactly one of 'shape' and 'bounds', not both"):
        zarr.open_array(store=store, mode="r")

    del document["shape"]
    _write_document(store, document)
    z = zarr.open_array(store=store, mode="r")
    assert z.shape == (6, 4)
    assert z.domain == ((-3, 3), (2, 6))
    metadata = _v3_metadata(z)
    assert metadata.inclusive_min == (-3, 2)
    assert metadata.first_chunk == (-1, 1)
    assert metadata.first_chunk_offset == (1, 0)
    assert metadata.to_dict()["bounds"] == {"inclusive_min": (-3, 2), "exclusive_max": (3, 6)}
    assert "shape" not in metadata.to_dict()
    assert ArrayV3Metadata.from_dict(metadata.to_dict()) == metadata

    del document["bounds"]
    _write_document(store, document)
    with pytest.raises(ValueError, match="exactly one of 'shape' and 'bounds'; neither"):
        zarr.open_array(store=store, mode="r")

    document["bounds"] = {"inclusive_min": [4, 0], "exclusive_max": [3, 6]}
    _write_document(store, document)
    with pytest.raises(ValueError, match=r"inclusive_min\[0\] = 4 exceeds"):
        zarr.open_array(store=store, mode="r")

    document["bounds"] = {"inclusive_min": [0], "exclusive_max": [3, 6]}
    _write_document(store, document)
    with pytest.raises(ValueError, match="exclusive_max has 2 element"):
        zarr.open_array(store=store, mode="r")


@pytest.mark.parametrize(
    "bounds",
    [
        {"inclusive_min": [-(2**63) - 1], "exclusive_max": [0]},
        {"inclusive_min": [0], "exclusive_max": [2**63]},
        {"inclusive_min": [-(2**63)], "exclusive_max": [2**63 - 1]},
    ],
)
def test_bounds_refuse_values_outside_int64(bounds: dict[str, list[int]]) -> None:
    from tests.test_metadata.conftest import minimal_metadata_dict_v3

    document: dict[str, Any] = dict(
        minimal_metadata_dict_v3(
            chunk_grid={"name": "regular", "configuration": {"chunk_shape": (4,)}}
        )
    )
    del document["shape"]
    document["bounds"] = bounds
    with pytest.raises(ValueError, match="not representable as a signed 64-bit integer"):
        ArrayV3Metadata.from_dict(document)


def test_offset_chunk_grid_round_trips_and_refuses_other_bases() -> None:
    from zarr.core.metadata.v3 import OffsetChunkGridMetadata, parse_chunk_grid

    grid = parse_chunk_grid(OFFSET_GRID)
    assert isinstance(grid, OffsetChunkGridMetadata)
    assert grid.offset == (1, -1)
    assert grid.chunk_shape == (4, 5)
    assert grid.to_dict() == {
        "name": "offset",
        "configuration": {
            "offset": (1, -1),
            "base_chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (4, 5)}},
        },
    }
    assert parse_chunk_grid(grid.to_dict()) == grid
    with pytest.raises(TypeError, match="cannot be passed as `chunks`"):
        zarr.create_array(store={}, shape=(6, 7), chunks=grid, dtype="int8")

    regular = {"name": "regular", "configuration": {"chunk_shape": [4, 5]}}
    with pytest.raises(ValueError, match="'rectilinear' base chunk grid is not supported"):
        OffsetChunkGridMetadata(
            offset=(0, 0),
            base_chunk_grid={  # type: ignore[arg-type]
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [[2, 2], 5]},
            },
        )
    with pytest.raises(ValueError, match="cannot wrap another offset chunk grid"):
        OffsetChunkGridMetadata(offset=(0, 0), base_chunk_grid=OFFSET_GRID)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offset has 1 element"):
        OffsetChunkGridMetadata(offset=(1,), base_chunk_grid=regular)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="offset must be a sequence of integers"):
        OffsetChunkGridMetadata(offset=(1.5, 0), base_chunk_grid=regular)  # type: ignore[arg-type]


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_updates_keep_the_stored_form_of_shape_or_bounds(store: MemoryStore) -> None:
    z = zarr.create_array(store=store, shape=(6, 4), chunks=(4, 2), dtype="int8")
    z.resize((8, 4))
    z.append(np.zeros((2, 4), dtype="int8"))
    z.attrs["note"] = 1
    document = _read_document(store)
    assert document["shape"] == [10, 4]
    assert "bounds" not in document

    del document["shape"]
    document["bounds"] = {"inclusive_min": [0, 0], "exclusive_max": [10, 4]}
    _write_document(store, document)
    z = zarr.open_array(store=store, mode="r+")
    assert _v3_metadata(z).bounded
    z.resize((12, 4))
    z.append(np.zeros((1, 4), dtype="int8"))
    z.attrs["note"] = 2
    document = _read_document(store)
    assert document["bounds"] == {"inclusive_min": [0, 0], "exclusive_max": [13, 4]}
    assert "shape" not in document
    metadata = ArrayV3Metadata.from_dict(document)
    assert metadata == _v3_metadata(zarr.open_array(store=store, mode="r"))
    assert ArrayV3Metadata.from_dict(metadata.to_dict()) == metadata


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_offset_grid_array_reads_and_writes_like_numpy(store: MemoryStore) -> None:
    z = _open_offset_grid_array(store)
    assert z.shape == (6, 7)
    assert z.chunks == (4, 5)
    assert z.domain == ((-1, 5), (0, 7))
    metadata = _v3_metadata(z)
    assert metadata.grid_origin == (1, -1)
    assert metadata.first_chunk == (-1, 0)
    assert metadata.first_chunk_offset == (2, 1)
    assert metadata.to_dict()["chunk_grid"] == metadata.chunk_grid.to_dict()
    assert metadata.to_dict()["bounds"] == {"inclusive_min": (-1, 0), "exclusive_max": (5, 7)}

    ref = np.arange(42, dtype="int32").reshape(6, 7)
    z[:] = ref
    assert _chunk_keys(store) == {"c/-1/0", "c/-1/1", "c/0/0", "c/0/1"}
    np.testing.assert_array_equal(z[:], ref)
    np.testing.assert_array_equal(z[1:4, 2:6], ref[1:4, 2:6])
    np.testing.assert_array_equal(z[::2, 3], ref[::2, 3])
    rows, cols = np.array([0, 5, 2]), np.array([6, 0, 4])
    np.testing.assert_array_equal(z.get_coordinate_selection((rows, cols)), ref[rows, cols])
    np.testing.assert_array_equal(z.get_block_selection((0, 1)), ref[:2, 4:7])
    z[2:5, 1:3] = 7
    ref[2:5, 1:3] = 7
    np.testing.assert_array_equal(zarr.open_array(store=store, mode="r")[:], ref)


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_prepend_keeps_an_offset_chunk_grid(store: MemoryStore) -> None:
    z = _open_offset_grid_array(store)
    ref = np.arange(42, dtype="int32").reshape(6, 7)
    z[:] = ref
    before = _chunk_bytes(store)

    front = np.full((3, 7), 9, dtype="int32")
    assert z.prepend(front, axis=0) == (9, 7)

    after = _chunk_bytes(store)
    assert set(after) == set(before) | {"c/-2/0", "c/-2/1"}
    assert after["c/0/0"] == before["c/0/0"]
    assert after["c/0/1"] == before["c/0/1"]
    assert z.domain == ((-4, 5), (0, 7))
    assert _v3_metadata(z).first_chunk == (-2, 0)
    assert _v3_metadata(z).first_chunk_offset == (3, 1)
    document = _read_document(store)
    assert document["chunk_grid"] == OFFSET_GRID
    assert document["bounds"] == {"inclusive_min": [-4, 0], "exclusive_max": [5, 7]}
    assert "shape" not in document
    np.testing.assert_array_equal(z[:3], front)
    np.testing.assert_array_equal(z[3:], ref)
    reopened = zarr.open_array(store=store, mode="r")
    assert reopened.domain == z.domain
    np.testing.assert_array_equal(reopened[:], z[:])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_resize_wrong_ndim_raises(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    """
    Resizing to a shape with a different number of dimensions is a ValueError.
    """
    z = zarr.create(shape=(10, 10), chunks=(5, 5), dtype="i4", store=store, zarr_format=zarr_format)
    with pytest.raises(ValueError, match="same number of dimensions"):
        z.resize((20,))


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_resize_1d(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    z = zarr.create(
        shape=105, chunks=10, dtype="i4", fill_value=0, store=store, zarr_format=zarr_format
    )
    a = np.arange(105, dtype="i4")
    z[:] = a
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (105,) == z.shape
    assert (105,) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(a, result)

    z.resize(205)
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (205,) == z.shape
    assert (205,) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(a, z[:105])
    np.testing.assert_array_equal(np.zeros(100, dtype="i4"), z[105:])

    z.resize(55)
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (55,) == z.shape
    assert (55,) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(a[:55], result)

    # via shape setter
    new_shape = (105,)
    z.shape = new_shape
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert new_shape == z.shape
    assert new_shape == result.shape


@pytest.mark.parametrize("chunks", [(1,), (2,), (4,)])
def test_resize_sharded_keeps_cells_beyond_shape(chunks: tuple[int, ...]) -> None:
    """A shard kept by a shrinking resize keeps its cells beyond the new shape, and a
    later write to the shard leaves them alone, so they come back when the array grows."""
    arr = zarr.create_array({}, shape=(4,), chunks=chunks, shards=(4,), dtype="int16", fill_value=0)
    arr[:] = [1, 2, 3, 4]
    arr.resize((2,))
    arr[:] = [9, 9]
    arr.resize((4,))
    np.testing.assert_array_equal(arr[:], [9, 9, 3, 4])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_resize_2d(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    z = zarr.create(
        shape=(105, 105),
        chunks=(10, 10),
        dtype="i4",
        fill_value=0,
        store=store,
        zarr_format=zarr_format,
    )
    a = np.arange(105 * 105, dtype="i4").reshape((105, 105))
    z[:] = a
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (105, 105) == z.shape
    assert (105, 105) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a, result)

    z.resize((205, 205))
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (205, 205) == z.shape
    assert (205, 205) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a, z[:105, :105])
    np.testing.assert_array_equal(np.zeros((100, 205), dtype="i4"), z[105:, :])
    np.testing.assert_array_equal(np.zeros((205, 100), dtype="i4"), z[:, 105:])

    z.resize((55, 55))
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (55, 55) == z.shape
    assert (55, 55) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a[:55, :55], result)

    z.resize((55, 1))
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (55, 1) == z.shape
    assert (55, 1) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a[:55, :1], result)

    z.resize((1, 55))
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert (1, 55) == z.shape
    assert (1, 55) == result.shape
    assert np.dtype("i4") == z.dtype
    assert np.dtype("i4") == result.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a[:1, :10], z[:, :10])
    np.testing.assert_array_equal(np.zeros((1, 55 - 10), dtype="i4"), z[:, 10:55])

    # via shape setter
    new_shape = (105, 105)
    z.shape = new_shape
    result = z[:]
    assert isinstance(result, NDArrayLike)
    assert new_shape == z.shape
    assert new_shape == result.shape


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_resize_growing_skips_chunk_enumeration(
    store: MemoryStore, zarr_format: ZarrFormat
) -> None:
    """Growing an array should not enumerate chunk coords for deletion (#3650 mitigation)."""
    z = zarr.create(
        shape=(10, 10),
        chunks=(5, 5),
        dtype="i4",
        fill_value=0,
        store=store,
        zarr_format=zarr_format,
    )
    z[:] = np.ones((10, 10), dtype="i4")

    grid_cls = type(z._chunk_grid)

    # growth only - ensure no chunk coords are enumerated
    with mock.patch.object(
        grid_cls,
        "all_chunk_coords",
        wraps=z._chunk_grid.all_chunk_coords,
    ) as mock_coords:
        z.resize((20, 20))
        mock_coords.assert_not_called()

    assert z.shape == (20, 20)
    np.testing.assert_array_equal(np.ones((10, 10), dtype="i4"), z[:10, :10])
    np.testing.assert_array_equal(np.zeros((10, 10), dtype="i4"), z[10:, 10:])

    # Shrinking also avoids full-grid enumeration.
    with mock.patch.object(
        grid_cls,
        "all_chunk_coords",
        wraps=z._chunk_grid.all_chunk_coords,
    ) as mock_coords:
        z.resize((5, 5))
        mock_coords.assert_not_called()

    assert z.shape == (5, 5)
    np.testing.assert_array_equal(np.ones((5, 5), dtype="i4"), z[:])

    # mixed: grow dim 0, shrink dim 1 - ensure deletion path runs
    z2 = zarr.create(
        shape=(10, 10),
        chunks=(5, 5),
        dtype="i4",
        fill_value=0,
        store=store,
        zarr_format=zarr_format,
        overwrite=True,
    )
    z2[:] = np.ones((10, 10), dtype="i4")

    with mock.patch.object(
        grid_cls,
        "all_chunk_coords",
        wraps=z2._chunk_grid.all_chunk_coords,
    ) as mock_coords:
        z2.resize((20, 5))
        mock_coords.assert_not_called()

    assert z2.shape == (20, 5)
    np.testing.assert_array_equal(np.ones((10, 5), dtype="i4"), z2[:10, :])
    np.testing.assert_array_equal(np.zeros((10, 5), dtype="i4"), z2[10:, :])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_append_1d(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    a = np.arange(105)
    z = zarr.create(shape=a.shape, chunks=10, dtype=a.dtype, store=store, zarr_format=zarr_format)
    z[:] = a
    assert a.shape == z.shape
    assert a.dtype == z.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(a, z[:])

    b = np.arange(105, 205)
    e = np.append(a, b)
    assert z.shape == (105,)
    z.append(b)
    assert e.shape == z.shape
    assert e.dtype == z.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(e, z[:])

    # check append handles array-like
    c = [1, 2, 3]
    f = np.append(e, c)
    z.append(c)
    assert f.shape == z.shape
    assert f.dtype == z.dtype
    assert (10,) == z.chunks
    np.testing.assert_array_equal(f, z[:])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_append_2d(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    a = np.arange(105 * 105, dtype="i4").reshape((105, 105))
    z = zarr.create(
        shape=a.shape, chunks=(10, 10), dtype=a.dtype, store=store, zarr_format=zarr_format
    )
    z[:] = a
    assert a.shape == z.shape
    assert a.dtype == z.dtype
    assert (10, 10) == z.chunks
    actual = z[:]
    np.testing.assert_array_equal(a, actual)

    b = np.arange(105 * 105, 2 * 105 * 105, dtype="i4").reshape((105, 105))
    e = np.append(a, b, axis=0)
    z.append(b)
    assert e.shape == z.shape
    assert e.dtype == z.dtype
    assert (10, 10) == z.chunks
    actual = z[:]
    np.testing.assert_array_equal(e, actual)


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_append_2d_axis(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    a = np.arange(105 * 105, dtype="i4").reshape((105, 105))
    z = zarr.create(
        shape=a.shape, chunks=(10, 10), dtype=a.dtype, store=store, zarr_format=zarr_format
    )
    z[:] = a
    assert a.shape == z.shape
    assert a.dtype == z.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(a, z[:])

    b = np.arange(105 * 105, 2 * 105 * 105, dtype="i4").reshape((105, 105))
    e = np.append(a, b, axis=1)
    z.append(b, axis=1)
    assert e.shape == z.shape
    assert e.dtype == z.dtype
    assert (10, 10) == z.chunks
    np.testing.assert_array_equal(e, z[:])


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_append_bad_shape(store: MemoryStore, zarr_format: ZarrFormat) -> None:
    a = np.arange(100)
    z = zarr.create(shape=a.shape, chunks=10, dtype=a.dtype, store=store, zarr_format=zarr_format)
    z[:] = a
    b = a.reshape(10, 10)
    with pytest.raises(ValueError, match="shape of data to append is not compatible"):
        z.append(b)


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("write_empty_chunks", [True, False])
@pytest.mark.parametrize("fill_value", [0, 5])
def test_write_empty_chunks_behavior(
    zarr_format: ZarrFormat, store: MemoryStore, write_empty_chunks: bool, fill_value: int
) -> None:
    """
    Check that the write_empty_chunks value of the config is applied correctly. We expect that
    when write_empty_chunks is True, writing chunks equal to the fill value will result in
    those chunks appearing in the store.

    When write_empty_chunks is False, writing chunks that are equal to the fill value will result in
    those chunks not being present in the store. In particular, they should be deleted if they were
    already present.
    """

    arr = zarr.create_array(
        store=store,
        shape=(2,),
        zarr_format=zarr_format,
        dtype="i4",
        fill_value=fill_value,
        chunks=(1,),
        config={"write_empty_chunks": write_empty_chunks},
    )

    assert arr.async_array.config.write_empty_chunks == write_empty_chunks

    # initialize the store with some non-fill value chunks
    arr[:] = fill_value + 1
    assert arr._nshards_initialized == arr._nshards

    arr[:] = fill_value

    if not write_empty_chunks:
        assert arr._nshards_initialized == 0
    else:
        assert arr._nshards_initialized == arr._nshards


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.parametrize("fill_value", [0.0, -0.0])
@pytest.mark.parametrize("dtype", ["f4", "f2"])
def test_write_empty_chunks_negative_zero(
    zarr_format: ZarrFormat, store: MemoryStore, fill_value: float, dtype: str
) -> None:
    # regression test for https://github.com/zarr-developers/zarr-python/issues/3144

    arr = zarr.create_array(
        store=store,
        shape=(2,),
        zarr_format=zarr_format,
        dtype=dtype,
        fill_value=fill_value,
        chunks=(1,),
        config={"write_empty_chunks": False},
    )
    assert arr.nchunks_initialized == 0

    # initialize the with the negated fill value (-0.0 for +0.0, +0.0 for -0.0)
    arr[:] = -fill_value
    assert arr.nchunks_initialized == arr.nchunks


@pytest.mark.parametrize(
    ("fill_value", "expected"),
    [
        (np.nan * 1j, ["NaN", "NaN"]),
        (np.nan, ["NaN", 0.0]),
        (np.inf, ["Infinity", 0.0]),
        (np.inf * 1j, ["NaN", "Infinity"]),
        (-np.inf, ["-Infinity", 0.0]),
        (math.inf, ["Infinity", 0.0]),
    ],
)
async def test_special_complex_fill_values_roundtrip(fill_value: Any, expected: list[Any]) -> None:
    store = MemoryStore()
    zarr.create_array(store=store, shape=(1,), dtype=np.complex64, fill_value=fill_value)
    content = await store.get("zarr.json", prototype=default_buffer_prototype())
    assert content is not None
    actual = json.loads(content.to_bytes())
    assert actual["fill_value"] == expected


@pytest.mark.parametrize("shape", [(1,), (2, 3), (4, 5, 6)])
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
@pytest.mark.parametrize("array_type", ["async", "sync"])
async def test_nbytes(
    shape: tuple[int, ...], dtype: str, array_type: Literal["async", "sync"]
) -> None:
    """
    Test that the ``nbytes`` attribute of an Array or AsyncArray correctly reports the capacity of
    the chunks of that array.
    """
    store = MemoryStore()
    arr = zarr.create_array(store=store, shape=shape, dtype=dtype, fill_value=0)
    if array_type == "async":
        assert arr.async_array.nbytes == np.prod(arr.shape) * arr.dtype.itemsize
    else:
        assert arr.nbytes == np.prod(arr.shape) * arr.dtype.itemsize


@pytest.mark.parametrize(
    ("array_shape", "chunk_shape", "target_shard_size_bytes", "expected_shards"),
    [
        pytest.param(
            (256, 256),
            (32, 32),
            129 * 129,
            (128, 128),
            id="2d_chunking_max_byes_does_not_evenly_divide",
        ),
        pytest.param(
            (256, 256), (32, 32), 64 * 64, (64, 64), id="2d_chunking_max_byes_evenly_divides"
        ),
        pytest.param(
            (256, 256),
            (64, 32),
            128 * 128,
            (128, 64),
            id="2d_non_square_chunking_max_byes_evenly_divides",
        ),
        pytest.param((256,), (2,), 255, (254,), id="max_bytes_just_below_array_shape"),
        pytest.param((256,), (2,), 256, (256,), id="max_bytes_equal_to_array_shape"),
        pytest.param((256,), (2,), 16, (16,), id="max_bytes_normal_val"),
        pytest.param((256,), (2,), 2, (2,), id="max_bytes_same_as_chunk"),
        pytest.param((256,), (2,), 1, (2,), id="max_bytes_less_than_chunk"),
        pytest.param((256,), (2,), None, (4,), id="use_default_auto_setting"),
        pytest.param((4,), (2,), None, (2,), id="small_array_shape_does_not_shard"),
    ],
)
def test_auto_partition_auto_shards(
    array_shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    target_shard_size_bytes: int | None,
    expected_shards: tuple[int, ...],
) -> None:
    """
    Test that automatically picking a shard size returns a tuple of 2 * the chunk shape for any axis
    where there are 8 or more chunks.
    """
    dtype = np.dtype("uint8")
    chunks_normalized = normalize_chunks_nd(chunk_shape, array_shape)
    with pytest.warns(
        ZarrUserWarning,
        match="Automatic shard shape inference is experimental and may change without notice.",
    ):
        with zarr.config.set({"array.target_shard_size_bytes": target_shard_size_bytes}):
            outer_chunks, _ = resolve_outer_and_inner_chunks(
                array_shape=array_shape,
                chunks=chunks_normalized,
                shard_shape="auto",
                item_size=dtype.itemsize,
            )
    auto_shards = outer_chunks.chunk_shape
    assert auto_shards == expected_shards


def test_auto_partition_auto_shards_with_auto_chunks_should_be_close_to_1MiB() -> None:
    """
    Test that automatically picking chunk and shard sizes together produces
    chunks close to 1 MiB and shards that are a multiple of the chunk size.
    """
    array_shape = (10_000_000,)
    item_size = 1
    # Auto-chunks with sharding use the default inner chunk size target
    chunks_normalized = guess_chunks(
        array_shape, item_size, max_bytes=SHARDED_INNER_CHUNK_MAX_BYTES
    )
    chunk_shape = chunks_normalized.chunk_shape
    chunk_bytes = np.prod(chunk_shape) * item_size
    assert chunk_bytes <= SHARDED_INNER_CHUNK_MAX_BYTES
    assert chunk_bytes > SHARDED_INNER_CHUNK_MAX_BYTES // 4  # should be in the right ballpark

    with pytest.warns(
        ZarrUserWarning,
        match="Automatic shard shape inference is experimental and may change without notice.",
    ):
        with zarr.config.set({"array.target_shard_size_bytes": 10_000_000}):
            outer_chunks, inner = resolve_outer_and_inner_chunks(
                array_shape=array_shape,
                chunks=chunks_normalized,
                shard_shape="auto",
                item_size=item_size,
            )
    assert inner is not None
    shard_shape = outer_chunks.chunk_shape
    # Shard dimensions must be multiples of chunk dimensions
    assert all(s % c == 0 for s, c in zip(shard_shape, chunk_shape, strict=True))


@pytest.mark.parametrize(
    "chunks",
    [(5, 5), [5, 5], np.array([5, 5]), (np.int64(5), np.int64(5))],
    ids=["tuple", "list", "array", "numpy-scalars"],
)
@pytest.mark.parametrize(
    "shards",
    [(10, 10), [10, 10], np.array([10, 10]), (np.int64(10), np.int64(10))],
    ids=["tuple", "list", "array", "numpy-scalars"],
)
def test_chunks_and_shards(chunks: ChunksLike, shards: ChunksLike) -> None:
    store = StorePath(MemoryStore())
    shape = (100, 100)
    expected_chunks = normalize_chunks_nd(chunks, shape).chunk_shape
    expected_shards = normalize_chunks_nd(shards, shape).chunk_shape

    arr_v3 = zarr.create_array(store=store / "v3", shape=shape, chunks=chunks, dtype="i4")
    assert arr_v3.chunks == expected_chunks
    assert arr_v3.shards is None

    arr_v3_sharding = zarr.create_array(
        store=store / "v3_sharding",
        shape=shape,
        chunks=chunks,
        shards=shards,
        dtype="i4",
    )
    assert arr_v3_sharding.chunks == expected_chunks
    assert arr_v3_sharding.shards == expected_shards

    arr_v2 = zarr.create_array(
        store=store / "v2", shape=shape, chunks=chunks, zarr_format=2, dtype="i4"
    )
    assert arr_v2.chunks == expected_chunks
    assert arr_v2.shards is None


@pytest.mark.parametrize("store", ["memory"], indirect=True)
@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    ("dtype", "fill_value_expected"), [("<U4", ""), ("<S4", b""), ("i", 0), ("f", 0.0)]
)
def test_default_fill_value(dtype: str, fill_value_expected: object, store: Store) -> None:
    a = zarr.create_array(store, shape=(5,), chunks=(5,), dtype=dtype)
    assert a.fill_value == fill_value_expected


@pytest.mark.parametrize("store", ["memory"], indirect=True)
class TestCreateArray:
    @staticmethod
    def test_chunks_and_shards(store: Store) -> None:
        spath = StorePath(store)
        shape = (100, 100)
        chunks = (5, 5)
        shards = (10, 10)

        arr_v3 = zarr.create_array(store=spath / "v3", shape=shape, chunks=chunks, dtype="i4")
        assert arr_v3.chunks == chunks
        assert arr_v3.shards is None

        arr_v3_sharding = zarr.create_array(
            store=spath / "v3_sharding",
            shape=shape,
            chunks=chunks,
            shards=shards,
            dtype="i4",
        )
        assert arr_v3_sharding.chunks == chunks
        assert arr_v3_sharding.shards == shards

        arr_v2 = zarr.create_array(
            store=spath / "v2", shape=shape, chunks=chunks, zarr_format=2, dtype="i4"
        )
        assert arr_v2.chunks == chunks
        assert arr_v2.shards is None

    @staticmethod
    @pytest.mark.parametrize("dtype", zdtype_examples)
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    def test_default_fill_value(dtype: ZDType[Any, Any], store: Store) -> None:
        """
        Test that the fill value of an array is set to the default value for the dtype object
        """
        a = zarr.create_array(store, shape=(5,), chunks=(5,), dtype=dtype)
        if isinstance(dtype, DateTime64 | TimeDelta64) and np.isnat(a.fill_value):
            assert np.isnat(dtype.default_scalar())
        else:
            assert a.fill_value == dtype.default_scalar()

    @staticmethod
    # @pytest.mark.parametrize("zarr_format", [2, 3])
    @pytest.mark.parametrize("dtype", zdtype_examples)
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    def test_default_fill_value_None(
        dtype: ZDType[Any, Any], store: Store, zarr_format: ZarrFormat
    ) -> None:
        """
        Test that the fill value of an array is set to the default value for an explicit None argument for
        Zarr Format 3, and to null for Zarr Format 2
        """
        a = zarr.create_array(
            store, shape=(5,), chunks=(5,), dtype=dtype, fill_value=None, zarr_format=zarr_format
        )
        if zarr_format == 3:
            if isinstance(dtype, DateTime64 | TimeDelta64) and np.isnat(a.fill_value):
                assert np.isnat(dtype.default_scalar())
            else:
                assert a.fill_value == dtype.default_scalar()
        elif zarr_format == 2:
            assert a.fill_value is None

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("dtype", zdtype_examples)
    def test_dtype_forms(dtype: ZDType[Any, Any], store: Store, zarr_format: ZarrFormat) -> None:
        """
        Test that the same array is produced from a ZDType instance, a numpy dtype, or a numpy string
        """
        skip_object_dtype(dtype)
        a = zarr.create_array(
            store, name="a", shape=(5,), chunks=(5,), dtype=dtype, zarr_format=zarr_format
        )

        b = zarr.create_array(
            store,
            name="b",
            shape=(5,),
            chunks=(5,),
            dtype=dtype.to_native_dtype(),
            zarr_format=zarr_format,
        )
        assert a.dtype == b.dtype

        # Structured dtypes do not have a numpy string representation that uniquely identifies them
        if not isinstance(dtype, Structured):
            if isinstance(dtype, VariableLengthUTF8):
                # in numpy 2.3, StringDType().str becomes the string 'StringDType()' which numpy
                # does not accept as a string representation of the dtype.
                c = zarr.create_array(
                    store,
                    name="c",
                    shape=(5,),
                    chunks=(5,),
                    dtype=dtype.to_native_dtype().char,
                    zarr_format=zarr_format,
                )
            else:
                c = zarr.create_array(
                    store,
                    name="c",
                    shape=(5,),
                    chunks=(5,),
                    dtype=dtype.to_native_dtype().str,
                    zarr_format=zarr_format,
                )
            assert a.dtype == c.dtype

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("dtype", zdtype_examples)
    def test_dtype_roundtrip(
        dtype: ZDType[Any, Any], store: Store, zarr_format: ZarrFormat
    ) -> None:
        """
        Test that creating an array, then opening it, gets the same array.
        """
        skip_object_dtype(dtype)
        a = zarr.create_array(store, shape=(5,), chunks=(5,), dtype=dtype, zarr_format=zarr_format)
        b = zarr.open_array(store)
        assert a.dtype == b.dtype

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("dtype", ["uint8", "float32", "U3", "S4", "V1"])
    @pytest.mark.parametrize(
        "compressors",
        [
            "auto",
            None,
            (),
            (ZstdCodec(level=3),),
            (ZstdCodec(level=3), GzipCodec(level=0)),
            ZstdCodec(level=3),
            {"name": "zstd", "configuration": {"level": 3}},
            ({"name": "zstd", "configuration": {"level": 3}},),
        ],
    )
    @pytest.mark.parametrize(
        "filters",
        [
            "auto",
            None,
            (),
            (
                TransposeCodec(
                    order=[
                        0,
                    ]
                ),
            ),
            (
                TransposeCodec(
                    order=[
                        0,
                    ]
                ),
                TransposeCodec(
                    order=[
                        0,
                    ]
                ),
            ),
            TransposeCodec(
                order=[
                    0,
                ]
            ),
            {"name": "transpose", "configuration": {"order": [0]}},
            ({"name": "transpose", "configuration": {"order": [0]}},),
        ],
    )
    @pytest.mark.parametrize(("chunks", "shards"), [((6,), None), ((3,), (6,))])
    async def test_v3_chunk_encoding(
        store: MemoryStore,
        compressors: CompressorsLike,
        filters: FiltersLike,
        dtype: str,
        chunks: tuple[int, ...],
        shards: tuple[int, ...] | None,
    ) -> None:
        """
        Test various possibilities for the compressors and filters parameter to create_array
        """
        arr = await create_array(
            store=store,
            dtype=dtype,
            shape=(12,),
            chunks=chunks,
            shards=shards,
            zarr_format=3,
            filters=filters,
            compressors=compressors,
        )
        filters_expected, _, compressors_expected = _parse_chunk_encoding_v3(
            filters=filters,
            compressors=compressors,
            serializer="auto",
            dtype=arr._zdtype,
        )
        assert arr.filters == filters_expected
        assert arr.compressors == compressors_expected

    @staticmethod
    @pytest.mark.parametrize("name", ["v2", "default", "invalid"])
    @pytest.mark.parametrize("separator", [".", "/"])
    async def test_chunk_key_encoding(
        name: str, separator: Literal[".", "/"], zarr_format: ZarrFormat, store: MemoryStore
    ) -> None:
        chunk_key_encoding = ChunkKeyEncodingParams(name=name, separator=separator)  # type: ignore[typeddict-item]
        error_msg = ""
        if name == "invalid":
            error_msg = r'Unknown chunk key encoding: "Chunk key encoding \'invalid\' not found in registered chunk key encodings: \[.*\]."'
        if zarr_format == 2 and name == "default":
            error_msg = "Invalid chunk key encoding. For Zarr format 2 arrays, the `name` field of the chunk key encoding must be 'v2'."
        if error_msg:
            with pytest.raises(ValueError, match=error_msg):
                arr = await create_array(
                    store=store,
                    dtype="uint8",
                    shape=(10,),
                    chunks=(1,),
                    zarr_format=zarr_format,
                    chunk_key_encoding=chunk_key_encoding,
                )
        else:
            arr = await create_array(
                store=store,
                dtype="uint8",
                shape=(10,),
                chunks=(1,),
                zarr_format=zarr_format,
                chunk_key_encoding=chunk_key_encoding,
            )
            if isinstance(arr.metadata, ArrayV2Metadata):
                assert arr.metadata.dimension_separator == separator

    @staticmethod
    @pytest.mark.parametrize(
        ("kwargs", "error_msg"),
        [
            ({"serializer": "bytes"}, "Zarr format 2 arrays do not support `serializer`."),
            ({"dimension_names": ["test"]}, "Zarr format 2 arrays do not support dimension names."),
        ],
    )
    async def test_create_array_invalid_v2_arguments(
        kwargs: dict[str, Any], error_msg: str, store: MemoryStore
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(error_msg)):
            await zarr.api.asynchronous.create_array(
                store=store, dtype="uint8", shape=(10,), chunks=(1,), zarr_format=2, **kwargs
            )

    @staticmethod
    @pytest.mark.parametrize(
        ("kwargs", "error_msg"),
        [
            (
                {"dimension_names": ["test"]},
                "dimension_names cannot be used for arrays with zarr_format 2.",
            ),
            (
                {"chunk_key_encoding": {"name": "default", "separator": "/"}},
                "chunk_key_encoding cannot be used for arrays with zarr_format 2. Use dimension_separator instead.",
            ),
            (
                {"codecs": "bytes"},
                "codecs cannot be used for arrays with zarr_format 2. Use filters and compressor instead.",
            ),
        ],
    )
    async def test_create_invalid_v2_arguments(
        kwargs: dict[str, Any], error_msg: str, store: MemoryStore
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(error_msg)):
            await zarr.api.asynchronous.create(
                store=store, dtype="uint8", shape=(10,), chunks=(1,), zarr_format=2, **kwargs
            )

    @staticmethod
    @pytest.mark.parametrize(
        ("kwargs", "error_msg"),
        [
            (
                {"chunk_shape": (1,), "chunks": (2,)},
                "Only one of chunk_shape or chunks can be provided.",
            ),
            (
                {"dimension_separator": "/"},
                "dimension_separator cannot be used for arrays with zarr_format 3. Use chunk_key_encoding instead.",
            ),
            (
                {"filters": []},
                "filters cannot be used for arrays with zarr_format 3. Use array-to-array codecs instead",
            ),
            (
                {"compressor": "blosc"},
                "compressor cannot be used for arrays with zarr_format 3. Use bytes-to-bytes codecs instead",
            ),
        ],
    )
    async def test_invalid_v3_arguments(
        kwargs: dict[str, Any], error_msg: str, store: MemoryStore
    ) -> None:
        kwargs.setdefault("chunks", (1,))
        with pytest.raises(ValueError, match=re.escape(error_msg)):
            zarr.create(store=store, dtype="uint8", shape=(10,), zarr_format=3, **kwargs)

    @staticmethod
    @pytest.mark.parametrize("dtype", ["uint8", "float32", "str", "U10", "S10", ">M8[10s]"])
    @pytest.mark.parametrize(
        "compressors",
        [
            "auto",
            None,
            numcodecs.Zstd(level=3),
            (),
            (numcodecs.Zstd(level=3),),
        ],
    )
    @pytest.mark.parametrize(
        "filters", ["auto", None, numcodecs.GZip(level=1), (numcodecs.GZip(level=1),)]
    )
    async def test_v2_chunk_encoding(
        store: MemoryStore, compressors: CompressorsLike, filters: FiltersLike, dtype: str
    ) -> None:
        if dtype == "str" and filters != "auto":
            pytest.skip("Only the auto filters are compatible with str dtype in this test.")
        arr: AsyncArray[ArrayV2Metadata] = await create_array(
            store=store,
            dtype=dtype,
            shape=(10,),
            zarr_format=2,
            compressors=compressors,
            filters=filters,
        )
        filters_expected, compressor_expected = _parse_chunk_encoding_v2(
            filters=filters, compressor=compressors, dtype=parse_dtype(dtype, zarr_format=2)
        )
        assert arr.metadata.zarr_format == 2  # guard for mypy
        assert arr.metadata.compressor == compressor_expected
        assert arr.metadata.filters == filters_expected

        # Normalize for property getters
        arr_compressors_expected = () if compressor_expected is None else (compressor_expected,)
        arr_filters_expected = () if filters_expected is None else filters_expected

        assert arr.compressors == arr_compressors_expected
        assert arr.filters == arr_filters_expected

    @staticmethod
    @pytest.mark.parametrize("dtype", [UInt8(), Float32(), VariableLengthUTF8()])
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    async def test_default_filters_compressors(
        store: MemoryStore, dtype: UInt8 | Float32 | VariableLengthUTF8, zarr_format: ZarrFormat
    ) -> None:
        """
        Test that the default ``filters`` and ``compressors`` are used when ``create_array`` is invoked with ``filters`` and ``compressors`` unspecified.
        """

        arr = await create_array(
            store=store,
            dtype=dtype,  # type: ignore[arg-type]
            shape=(10,),
            zarr_format=zarr_format,
        )

        sig = inspect.signature(create_array)

        if zarr_format == 3:
            expected_filters, expected_serializer, expected_compressors = _parse_chunk_encoding_v3(
                compressors=sig.parameters["compressors"].default,
                filters=sig.parameters["filters"].default,
                serializer=sig.parameters["serializer"].default,
                dtype=dtype,  # type: ignore[arg-type]
            )

        elif zarr_format == 2:
            default_filters, default_compressors = _parse_chunk_encoding_v2(
                compressor=sig.parameters["compressors"].default,
                filters=sig.parameters["filters"].default,
                dtype=dtype,  # type: ignore[arg-type]
            )
            if default_filters is None:
                expected_filters = ()
            else:
                expected_filters = default_filters  # type: ignore[assignment]

            if default_compressors is None:
                expected_compressors = ()
            else:
                expected_compressors = (default_compressors,)  # type: ignore[assignment]
            expected_serializer = None
        else:
            raise ValueError(f"Invalid zarr_format: {zarr_format}")

        assert arr.filters == expected_filters
        assert arr.serializer == expected_serializer
        assert arr.compressors == expected_compressors

    @staticmethod
    async def test_v2_no_shards(store: Store) -> None:
        """
        Test that creating a Zarr v2 array with ``shard_shape`` set to a non-None value raises an error.
        """
        msg = re.escape(
            "Zarr format 2 arrays can only be created with `shard_shape` set to `None`. Got `shard_shape=(5,)` instead."
        )
        with pytest.raises(ValueError, match=msg):
            _ = await create_array(
                store=store,
                dtype="uint8",
                shape=(10,),
                shards=(5,),
                zarr_format=2,
            )

    @staticmethod
    @pytest.mark.parametrize("impl", ["sync", "async"])
    async def test_with_data(impl: Literal["sync", "async"], store: Store) -> None:
        """
        Test that we can invoke ``create_array`` with a ``data`` parameter.
        """
        data = np.arange(10)
        name = "foo"
        arr: AnyAsyncArray | AnyArray
        if impl == "sync":
            arr = sync_api.create_array(store, name=name, data=data)
            stored = arr[:]
        elif impl == "async":
            arr = await create_array(store, name=name, data=data, zarr_format=3)
            stored = await arr._get_selection(
                BasicIndexer(..., shape=arr.shape, chunk_grid=arr._chunk_grid),
                prototype=default_buffer_prototype(),
            )
        else:
            raise ValueError(f"Invalid impl: {impl}")

        assert np.array_equal(stored, data)

    @staticmethod
    async def test_with_data_invalid_params(store: Store) -> None:
        """
        Test that failing to specify data AND shape / dtype results in a ValueError
        """
        with pytest.raises(ValueError, match="shape was not specified"):
            await create_array(store, data=None, shape=None, dtype=None)

        # we catch shape=None first, so specifying a dtype should raise the same exception as before
        with pytest.raises(ValueError, match="shape was not specified"):
            await create_array(store, data=None, shape=None, dtype="uint8")

        with pytest.raises(ValueError, match="dtype was not specified"):
            await create_array(store, data=None, shape=(10, 10))

    @staticmethod
    async def test_data_ignored_params(store: Store) -> None:
        """
        Test that specifying data AND shape AND dtype results in a ValueError
        """
        data = np.arange(10)
        with pytest.raises(
            ValueError, match="The data parameter was used, but the shape parameter was also used."
        ):
            await create_array(store, data=data, shape=data.shape, dtype=None, overwrite=True)

        # we catch shape first, so specifying a dtype should raise the same warning as before
        with pytest.raises(
            ValueError, match="The data parameter was used, but the shape parameter was also used."
        ):
            await create_array(store, data=data, shape=data.shape, dtype=data.dtype, overwrite=True)

        with pytest.raises(
            ValueError, match="The data parameter was used, but the dtype parameter was also used."
        ):
            await create_array(store, data=data, shape=None, dtype=data.dtype, overwrite=True)

    @staticmethod
    @pytest.mark.parametrize("write_empty_chunks", [True, False])
    async def test_write_empty_chunks_config(write_empty_chunks: bool, store: Store) -> None:
        """
        Test that the value of write_empty_chunks is sensitive to the global config when not set
        explicitly
        """
        with zarr.config.set({"array.write_empty_chunks": write_empty_chunks}):
            arr = await create_array(store, shape=(2, 2), dtype="i4")
            assert arr.config.write_empty_chunks == write_empty_chunks

    @staticmethod
    @pytest.mark.parametrize("path", [None, "", "/", "/foo", "foo", "foo/bar"])
    async def test_name(store: Store, zarr_format: ZarrFormat, path: str | None) -> None:
        arr = await create_array(
            store, shape=(2, 2), dtype="i4", name=path, zarr_format=zarr_format
        )
        if path is None:
            expected_path = ""
        elif path.startswith("/"):
            expected_path = path.lstrip("/")
        else:
            expected_path = path
        assert arr.path == expected_path
        assert arr.name == f"/{expected_path}"

        # test that implicit groups were created
        path_parts = expected_path.split("/")
        if len(path_parts) > 1:
            *parents, _ = ["", *accumulate(path_parts, lambda x, y: "/".join([x, y]))]  # noqa: FLY002
            for parent_path in parents:
                # this will raise if these groups were not created
                _ = await zarr.api.asynchronous.open_group(
                    store=store, path=parent_path, zarr_format=zarr_format
                )

    @staticmethod
    @pytest.mark.parametrize("endianness", ENDIANNESS_STR)
    def test_default_endianness(
        store: Store, zarr_format: ZarrFormat, endianness: EndiannessStr
    ) -> None:
        """
        Test that endianness is correctly set when creating an array when not specifying a serializer.
        """
        dtype = Int16(endianness=endianness)
        arr = zarr.create_array(store=store, shape=(1,), dtype=dtype, zarr_format=zarr_format)
        byte_order: str = arr[:].dtype.byteorder  # type: ignore[union-attr]
        assert byte_order in NUMPY_ENDIANNESS_STR
        assert endianness_from_numpy_str(byte_order) == endianness  # type: ignore[arg-type]


# The explicit id for b"a" avoids colliding with the auto-generated id for "a".
@pytest.mark.parametrize("value", [1, 1.4, "a", pytest.param(b"a", id="a-bytes"), np.array(1)])
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
def test_scalar_array(value: Any, zarr_format: ZarrFormat) -> None:
    arr = zarr.array(value, zarr_format=zarr_format)
    assert arr[...] == value
    assert arr.shape == ()
    assert arr.ndim == 0
    assert isinstance(arr[()], NDArrayLikeOrScalar)


@pytest.mark.parametrize("store", ["local"], indirect=True)
@pytest.mark.parametrize("store2", ["local"], indirect=["store2"])
@pytest.mark.parametrize("src_format", [2, 3])
@pytest.mark.parametrize("new_format", [2, 3, None])
async def test_creation_from_other_zarr_format(
    store: Store,
    store2: Store,
    src_format: ZarrFormat,
    new_format: ZarrFormat | None,
) -> None:
    if src_format == 2:
        src = zarr.create(
            (50, 50), chunks=(10, 10), store=store, zarr_format=src_format, dimension_separator="/"
        )
    else:
        src = zarr.create(
            (50, 50),
            chunks=(10, 10),
            store=store,
            zarr_format=src_format,
            chunk_key_encoding=("default", "."),
        )

    src[:] = np.arange(50 * 50).reshape((50, 50))
    result = zarr.from_array(
        store=store2,
        data=src,
        zarr_format=new_format,
    )
    np.testing.assert_array_equal(result[:], src[:])
    assert result.fill_value == src.fill_value
    assert result.dtype == src.dtype
    assert result.chunks == src.chunks
    expected_format = src_format if new_format is None else new_format
    assert result.metadata.zarr_format == expected_format
    if src_format == new_format:
        assert result.metadata == src.metadata

    result2 = zarr.array(
        data=src,
        store=store2,
        overwrite=True,
        zarr_format=new_format,
    )
    np.testing.assert_array_equal(result2[:], src[:])


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=True)
@pytest.mark.parametrize("store2", ["local", "memory", "zip"], indirect=["store2"])
@pytest.mark.parametrize("src_chunks", [(40, 10), (11, 50)])
@pytest.mark.parametrize(
    "new_chunks", [(40, 10), (11, 50), [40, 10], np.array([11, 50]), (np.int64(40), np.int64(10))]
)
@pytest.mark.parametrize(
    "new_shards",
    [None, (440, 100), [440, 100], np.array([440, 100]), (np.int64(440), np.int64(100))],
    ids=["none", "tuple", "list", "array", "numpy-scalars"],
)
@pytest.mark.parametrize("source_as_numpy", [False, True], ids=["zarr", "numpy"])
async def test_from_array(
    store: Store,
    store2: Store,
    src_chunks: tuple[int, int],
    new_chunks: ChunksLike,
    new_shards: ShardsLike | None,
    source_as_numpy: bool,
    zarr_format: ZarrFormat,
) -> None:
    if zarr_format == 2 and new_shards is not None:
        pytest.skip("Zarr format 2 does not support sharding")
    src_fill_value = 2
    src_dtype = np.dtype("uint8")
    src_attributes = None

    src = zarr.create(
        (100, 10),
        chunks=src_chunks,
        dtype=src_dtype,
        store=store,
        fill_value=src_fill_value,
        attributes=src_attributes,
        zarr_format=zarr_format,
    )
    src[:] = np.arange(1000).reshape((100, 10))

    new_fill_value = 3
    new_attributes: dict[str, JSON] = {"foo": "bar"}

    result = zarr.from_array(
        data=np.asarray(src) if source_as_numpy else src,
        store=store2,
        chunks=new_chunks,
        shards=new_shards,
        fill_value=new_fill_value,
        attributes=new_attributes,
        zarr_format=zarr_format,
    )

    np.testing.assert_array_equal(result[:], src[:])
    assert result.fill_value == new_fill_value
    assert result.dtype == src_dtype
    assert result.attrs == new_attributes
    np.testing.assert_array_equal(result.chunks, new_chunks)
    np.testing.assert_array_equal(result.shards, new_shards)


@pytest.mark.parametrize("zdtype", zdtype_examples, ids=str)
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
def test_from_array_preserves_dtype(zdtype: ZDType[Any, Any], zarr_format: ZarrFormat) -> None:
    source = zarr.create_array({}, shape=(4,), chunks=(2,), dtype=zdtype, zarr_format=zarr_format)
    expected = source[:]
    source[:] = expected

    result = zarr.from_array({}, data=source)

    assert result.dtype == source.dtype
    assert result._async_array._zdtype == source._async_array._zdtype
    np.testing.assert_array_equal(result[:], expected)
    reopened = zarr.open_array(result.store, mode="r")
    assert reopened._async_array._zdtype == source._async_array._zdtype
    np.testing.assert_array_equal(reopened[:], expected)


@pytest.mark.parametrize("store", ["local"], indirect=True)
@pytest.mark.parametrize("chunks", ["keep", "auto"])
@pytest.mark.parametrize("write_data", [True, False])
@pytest.mark.parametrize(
    "src",
    [
        np.arange(1000).reshape(10, 10, 10),
        zarr.ones((10, 10, 10)),
        5,
        [1, 2, 3],
        [[1, 2, 3], [4, 5, 6]],
    ],
)  # add other npt.ArrayLike?
async def test_from_array_arraylike(
    store: Store,
    chunks: Literal["auto", "keep"] | tuple[int, int],
    write_data: bool,
    src: AnyArray | npt.ArrayLike,
) -> None:
    fill_value = 42
    result = zarr.from_array(
        store, data=src, chunks=chunks, write_data=write_data, fill_value=fill_value
    )
    if write_data:
        np.testing.assert_array_equal(result[...], np.array(src))
    else:
        np.testing.assert_array_equal(result[...], np.full_like(src, fill_value))


@pytest.mark.parametrize("store", ["local", "memory"], indirect=True)
def test_from_array_keeps_fill_value_and_attributes(store: Store, zarr_format: ZarrFormat) -> None:
    """`from_array` defaults to the fill value and attributes of the source array."""
    attributes: dict[str, JSON] = {"units": "K", "nested": {"x": [1]}, "tags": ["a"]}
    src = zarr.create_array(
        store,
        name="src",
        shape=(4,),
        dtype="int32",
        fill_value=42,
        attributes=attributes,
        zarr_format=zarr_format,
    )
    src[:] = np.arange(4, dtype="int32")

    result = zarr.from_array({}, data=src)
    assert result.fill_value == 42
    assert dict(result.attrs) == attributes

    # The copied attributes must not alias the source's nested containers.
    nested = result.attrs["nested"]
    assert isinstance(nested, dict)
    nested_x = nested["x"]
    assert isinstance(nested_x, list)
    nested_x.append(99)
    tags = result.attrs["tags"]
    assert isinstance(tags, list)
    tags.append("b")
    assert src.attrs["nested"] == {"x": [1]}
    assert src.attrs["tags"] == ["a"]

    # A metadata-only copy must read back the source's fill value, not the dtype default.
    meta_only = zarr.from_array({}, data=src, write_data=False)
    np.testing.assert_array_equal(meta_only[:], np.full((4,), 42, dtype="int32"))


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_from_array_explicit_fill_value_and_attributes_override(
    store: Store, zarr_format: ZarrFormat
) -> None:
    """Explicit `fill_value` / `attributes` arguments take precedence over the source.

    An explicit ``fill_value=None`` selects the dtype's default scalar for Zarr format 3
    and a null fill value for Zarr format 2, matching `create_array`, rather than being
    treated as "keep the source's fill value". An empty ``attributes`` dict is likewise
    honoured, so it is possible to drop the source's attributes.
    """
    src = zarr.create_array(
        store,
        name="src",
        shape=(4,),
        dtype="int32",
        fill_value=42,
        attributes={"units": "K"},
        zarr_format=zarr_format,
    )

    assert zarr.from_array({}, data=src, fill_value=7).fill_value == 7
    assert dict(zarr.from_array({}, data=src, attributes={}).attrs) == {}
    assert dict(zarr.from_array({}, data=src, attributes={"a": 1}).attrs) == {"a": 1}

    explicit_none = zarr.from_array({}, data=src, fill_value=None)
    if zarr_format == 2:
        assert explicit_none.fill_value is None
    else:
        assert explicit_none.fill_value == 0  # int32 default scalar


def test_from_array_arraylike_gains_no_attributes() -> None:
    """A non-Array source has no attributes or fill value to keep."""
    result = zarr.from_array({}, data=np.arange(4, dtype="int32"))
    assert dict(result.attrs) == {}
    assert result.fill_value == 0


@pytest.mark.parametrize("store", ["local", "memory"], indirect=True)
@pytest.mark.parametrize(
    ("src_name", "dest_name"),
    [("a", "a"), ("g/a", "g"), ("g/a", ""), ("a", "a/c")],
)
def test_from_array_overwrite_overlapping_source_raises(
    store: Store, src_name: str, dest_name: str
) -> None:
    """Overwriting a destination that overlaps the source array raises instead of
    deleting the source before its data is copied."""
    src = zarr.create_array(store, name=src_name, data=np.arange(4.0), fill_value=-1.0)
    with pytest.raises(ValueError, match="paths overlap"):
        zarr.from_array(store, name=dest_name, data=src, overwrite=True)
    np.testing.assert_array_equal(src[...], np.arange(4.0))


@pytest.mark.parametrize("store", ["local", "memory"], indirect=True)
def test_from_array_overwrite_read_only_source_raises(store: Store) -> None:
    """A read-only view of the destination store still counts as overlapping."""
    zarr.create_array(store, name="a", data=np.arange(4.0), fill_value=-1.0)
    src = zarr.open_array(store.with_read_only(True), path="a")
    with pytest.raises(ValueError, match="paths overlap"):
        zarr.from_array(store, name="a", data=src, overwrite=True)
    np.testing.assert_array_equal(src[...], np.arange(4.0))


def test_from_array_overwrite_equal_memory_stores() -> None:
    """Distinct MemoryStores with equal contents don't overlap."""
    src_store, dest_store = MemoryStore(), MemoryStore()
    src = zarr.create_array(src_store, name="a", data=np.arange(4.0), fill_value=-1.0)
    zarr.create_array(dest_store, name="a", data=np.arange(4.0), fill_value=-1.0)
    result = zarr.from_array(dest_store, name="a", data=src, overwrite=True)
    np.testing.assert_array_equal(result[...], np.arange(4.0))


@pytest.mark.parametrize("store", ["memory"], indirect=True)
def test_from_array_overwrite_non_overlapping_source(store: Store) -> None:
    """Overlap checks respect path boundaries, and metadata-only copies are allowed."""
    src = zarr.create_array(
        store,
        name="ab",
        data=np.arange(4.0),
        chunks=(2,),
        fill_value=-1.0,
        attributes={"units": "K"},
    )
    zarr.create_array(store, name="a", shape=(2,), dtype="int8")
    result = zarr.from_array(store, name="a", data=src, overwrite=True)
    np.testing.assert_array_equal(result[...], np.arange(4.0))

    meta_only = zarr.from_array(store, name="ab", data=src, overwrite=True, write_data=False)
    np.testing.assert_array_equal(meta_only[...], np.full(4, -1.0))
    assert zarr.open_array(store, path="ab").metadata == src.metadata


def test_from_array_F_order() -> None:
    arr = zarr.create_array(store={}, data=np.array([1]), order="F", zarr_format=2)
    with pytest.warns(
        ZarrUserWarning,
        match="The existing order='F' of the source Zarr format 2 array will be ignored.",
    ):
        zarr.from_array(store={}, data=arr, zarr_format=3)


async def test_orthogonal_set_total_slice() -> None:
    """Ensure that a whole chunk overwrite does not read chunks"""
    store = MemoryStore()
    array = zarr.create_array(store, shape=(20, 20), chunks=(1, 2), dtype=int, fill_value=-1)
    with mock.patch("zarr.storage.MemoryStore.get", side_effect=RuntimeError):
        array[0, slice(4, 10)] = np.arange(6)

    array = zarr.create_array(
        store, shape=(20, 21), chunks=(1, 2), dtype=int, fill_value=-1, overwrite=True
    )
    with mock.patch("zarr.storage.MemoryStore.get", side_effect=RuntimeError):
        array[0, :] = np.arange(21)

    with mock.patch("zarr.storage.MemoryStore.get", side_effect=RuntimeError):
        array[:] = 1


@pytest.mark.skipif(
    Version(numcodecs.__version__) < Version("0.15.1"),
    reason="codec configuration is overwritten on older versions. GH2800",
)
def test_roundtrip_numcodecs() -> None:
    store = MemoryStore()

    compressors = [
        {"name": "numcodecs.shuffle", "configuration": {"elementsize": 2}},
        {"name": "numcodecs.zlib", "configuration": {"level": 4}},
    ]
    filters: list[CodecJSON_V3] = [
        {
            "name": "numcodecs.fixedscaleoffset",
            "configuration": {
                "scale": 100.0,
                "offset": 0.0,
                "dtype": "<f8",
                "astype": "<i2",
            },
        },
    ]

    # Create the array with the correct codecs
    root = zarr.group(store)
    root.create_array(
        "test",
        shape=(720, 1440),
        chunks=(720, 1440),
        dtype="float64",
        compressors=compressors,  # type: ignore[arg-type]
        filters=filters,  # type: ignore[arg-type]
        fill_value=-9.99,
        dimension_names=["lat", "lon"],
    )

    BYTES_CODEC = {"name": "bytes", "configuration": {"endian": "little"}}
    # Read in the array again and check compressor config
    root = zarr.open_group(store)
    metadata = root["test"].metadata.to_dict()
    expected = (*filters, BYTES_CODEC, *compressors)
    assert metadata["codecs"] == expected


def _index_array(arr: AnyArray, index: Any) -> Any:
    return arr[index]


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "fork",
            marks=[
                pytest.mark.skipif(
                    sys.platform in ("win32", "darwin"),
                    reason="fork not supported on Windows or OSX",
                ),
                # Python 3.15 deprecates fork() in multi-threaded processes, and zarr's
                # sync event-loop thread is always running here. Fork-safety despite
                # those threads is exactly what this test pins down, so keep running it.
                pytest.mark.filterwarnings(
                    r"ignore:This process \(pid=\d+\) is multi-threaded, use of fork\(\):DeprecationWarning"
                ),
            ],
        ),
        "spawn",
        pytest.param(
            "forkserver",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="forkserver not supported on Windows"
            ),
        ),
    ],
)
@pytest.mark.parametrize("store", ["local"], indirect=True)
@pytest.mark.parametrize("shards", [None, (20,)])
def test_multiprocessing(
    store: Store, method: Literal["fork", "spawn", "forkserver"], shards: tuple[int, ...] | None
) -> None:
    """
    Test that arrays can be pickled and indexed in child processes
    """
    data = np.arange(100)
    chunks: Literal["auto"] | tuple[int, ...]
    if shards is None:
        chunks = "auto"
    else:
        chunks = (1,)
    arr = zarr.create_array(store=store, data=data, shards=shards, chunks=chunks)
    ctx = mp.get_context(method)
    with ctx.Pool() as pool:
        results = pool.starmap(_index_array, [(arr, slice(len(data)))])
    assert all(np.array_equal(r, data) for r in results)


@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="fork not supported on Windows or OSX",
)
@pytest.mark.filterwarnings(
    r"ignore:This process \(pid=\d+\) is multi-threaded, use of fork\(\):DeprecationWarning"
)
@pytest.mark.parametrize("store", ["local"], indirect=True)
def test_multiprocessing_fork_codec_pipeline_pool(store: Store) -> None:
    """A forked child must not reuse the parent's codec-pipeline thread pool.

    Regression test for https://github.com/zarr-developers/zarr-python/issues/4478:
    submitting to the inherited pool hung forever because its threads did not
    survive the fork. The child must read FEWER chunks than the pool's inherited
    idle permits: once submissions exceed the stale permits, a real thread is
    spawned and the queued work drains normally. Single-chunk batches bypass the
    pool entirely.
    """
    data = np.arange(100).reshape(10, 10)
    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = zarr.create_array(store=store, shape=data.shape, chunks=(5, 5), dtype=data.dtype)
        arr[:] = data
        # Two multi-chunk reads: spawn 4 pool threads and leave all of their
        # idle-semaphore permits released before the fork.
        arr[:]
        arr[:]
        ctx = mp.get_context("fork")
        with ctx.Pool() as pool:
            # [:5] spans 2 chunks — below the ~4 inherited idle permits, so on
            # unfixed code both submissions are swallowed by the dead pool.
            result = pool.starmap_async(_index_array, [(arr, np.s_[:5])])
            (read_back,) = result.get(timeout=30)
        assert np.array_equal(read_back, data[:5])


def test_create_array_method_signature() -> None:
    """
    Test that the signature of the ``AsyncGroup.create_array`` function has nearly the same signature
    as the ``create_array`` function. ``AsyncGroup.create_array`` should take all of the same keyword
    arguments as ``create_array`` except ``store``.
    """

    base_sig = inspect.signature(create_array)
    meth_sig = inspect.signature(AsyncGroup.create_array)
    # ignore keyword arguments that are either missing or have different semantics when
    # create_array is invoked as a group method
    ignore_kwargs = {"zarr_format", "store", "name"}
    # TODO: make this test stronger. right now, it only checks that all the parameters in the
    # function signature are used in the method signature. we can be more strict and check that
    # the method signature uses no extra parameters.
    base_params = dict(filter(lambda kv: kv[0] not in ignore_kwargs, base_sig.parameters.items()))
    assert (set(base_params.items()) - set(meth_sig.parameters.items())) == set()


async def test_sharding_coordinate_selection() -> None:
    store = MemoryStore()
    g = zarr.open_group(store, mode="w")
    arr = g.create_array(
        name="a",
        shape=(2, 3, 4),
        chunks=(1, 2, 2),
        overwrite=True,
        dtype=np.float32,
        shards=(2, 4, 4),
    )
    arr[:] = np.arange(2 * 3 * 4).reshape((2, 3, 4))
    result = arr[1, [0, 1]]  # type: ignore[index]
    assert isinstance(result, NDArrayLike)
    assert (result == np.array([[12, 13, 14, 15], [16, 17, 18, 19]])).all()


@pytest.mark.parametrize("store", ["local", "memory", "zip"], indirect=["store"])
def test_array_repr(store: Store) -> None:
    shape = (2, 3, 4)
    dtype = "uint8"
    arr = zarr.create_array(store, shape=shape, dtype=dtype)
    assert str(arr) == f"<Array {store} shape={shape} dtype={dtype}>"


class UnknownObjectCodecDtype(VariableLengthUTF8):
    """A data type that requires an object codec with an unknown id, used for error-path tests."""

    object_codec_id = "unknown"  # type: ignore[assignment]


@pytest.mark.parametrize(
    "dtype", [VariableLengthUTF8(), VariableLengthBytes(), UnknownObjectCodecDtype()]
)
def test_chunk_encoding_no_object_codec_errors(dtype: ZDType[Any, Any]) -> None:
    """
    Test that a valuerror is raised when checking the chunk encoding for a v2 array with a
    data type that requires an object codec, but where no object codec is specified
    """
    if isinstance(dtype, VariableLengthUTF8):
        codec_name = "the numcodecs.VLenUTF8 codec"
    elif isinstance(dtype, VariableLengthBytes):
        codec_name = "the numcodecs.VLenBytes codec"
    else:
        codec_name = f"an unknown object codec with id {dtype.object_codec_id!r}"  # type: ignore[attr-defined]
    msg = (
        f"Data type {dtype} requires {codec_name}, "
        "but no such codec was specified in the filters or compressor parameters for "
        "this array. "
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        _parse_chunk_encoding_v2(filters=None, compressor=None, dtype=dtype)


def test_unknown_object_codec_default_serializer_v3() -> None:
    """
    Test that we get a valueerrror when trying to create the default serializer for a data type
    that requires an unknown object codec
    """
    dtype = UnknownObjectCodecDtype()
    msg = f"Data type {dtype} requires an unknown object codec: {dtype.object_codec_id!r}."
    with pytest.raises(ValueError, match=re.escape(msg)):
        default_serializer_v3(dtype)


def test_unknown_object_codec_default_filters_v2() -> None:
    """
    Test that we get a valueerrror when trying to create the default serializer for a data type
    that requires an unknown object codec
    """
    dtype = UnknownObjectCodecDtype()
    msg = f"Data type {dtype} requires an unknown object codec: {dtype.object_codec_id!r}."
    with pytest.raises(ValueError, match=re.escape(msg)):
        default_filters_v2(dtype)


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"),
    [
        ((10,), None, (1,)),
        ((10,), (1,), (1,)),
        ((30, 10), None, (2, 5)),
        ((30, 10), (4, 10), (2, 5)),
    ],
)
def test_chunk_grid_shape(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that the shape of the chunk grid and the shard grid are correctly indicated
    """
    if zarr_format == 2 and shard_shape is not None:
        with pytest.raises(
            ValueError,
            match="Zarr format 2 arrays can only be created with `shard_shape` set to `None`.",
        ):
            arr = zarr.create_array(
                {},
                dtype="uint8",
                shape=array_shape,
                chunks=chunk_shape,
                shards=shard_shape,
                zarr_format=zarr_format,
            )
        pytest.skip("Zarr format 2 arrays can only be created with `shard_shape` set to `None`.")
    else:
        arr = zarr.create_array(
            {},
            dtype="uint8",
            shape=array_shape,
            chunks=chunk_shape,
            shards=shard_shape,
            zarr_format=zarr_format,
        )

    chunk_grid_shape = tuple(starmap(ceildiv, zip(array_shape, chunk_shape, strict=True)))
    if shard_shape is None:
        _shard_shape = chunk_shape
    else:
        _shard_shape = shard_shape
    shard_grid_shape = tuple(starmap(ceildiv, zip(array_shape, _shard_shape, strict=True)))
    assert arr._chunk_grid_shape == chunk_grid_shape
    assert arr.cdata_shape == chunk_grid_shape
    assert arr.async_array.cdata_shape == chunk_grid_shape
    assert arr._shard_grid_shape == shard_grid_shape
    assert arr._nshards == np.prod(shard_grid_shape)


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"), [((10,), None, (1,)), ((30, 10), None, (2, 5))]
)
def test_iter_chunk_coords(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that we can use the various invocations of iter_chunk_coords to iterate over the coordinates
    of the origin of each chunk.
    """

    arr = zarr.create_array(
        {},
        dtype="uint8",
        shape=array_shape,
        chunks=chunk_shape,
        shards=shard_shape,
        zarr_format=zarr_format,
    )
    expected = tuple(_iter_grid(arr._shard_grid_shape))
    observed = tuple(_iter_chunk_coords(arr))
    assert observed == expected
    assert observed == tuple(arr._iter_chunk_coords())
    assert observed == tuple(arr.async_array._iter_chunk_coords())


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"),
    [((10,), (1,), (1,)), ((10,), None, (1,)), ((30, 10), (10, 5), (2, 5))],
)
def test_iter_shard_coords(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that we can use the various invocations of iter_shard_coords to iterate over the coordinates
    of the origin of each shard.
    """

    if zarr_format == 2 and shard_shape is not None:
        pytest.skip("Zarr format 2 does not support shard shape.")

    arr = zarr.create_array(
        {},
        dtype="uint8",
        shape=array_shape,
        chunks=chunk_shape,
        shards=shard_shape,
        zarr_format=zarr_format,
    )
    expected = tuple(_iter_grid(arr._shard_grid_shape))
    observed = tuple(_iter_shard_coords(arr))
    assert observed == expected
    assert observed == tuple(arr._iter_shard_coords())
    assert observed == tuple(arr.async_array._iter_shard_coords())


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"),
    [((10,), (1,), (1,)), ((10,), None, (1,)), ((30, 10), (10, 5), (2, 5))],
)
def test_iter_shard_keys(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that we can use the various invocations of iter_shard_keys to iterate over the stored
    keys of the shards of an array.
    """

    if zarr_format == 2 and shard_shape is not None:
        pytest.skip("Zarr format 2 does not support shard shape.")

    arr = zarr.create_array(
        {},
        dtype="uint8",
        shape=array_shape,
        chunks=chunk_shape,
        shards=shard_shape,
        zarr_format=zarr_format,
    )
    expected = tuple(
        arr.metadata.encode_chunk_key(key) for key in _iter_grid(arr._shard_grid_shape)
    )
    observed = tuple(_iter_shard_keys(arr))
    assert observed == expected
    assert observed == tuple(arr._iter_shard_keys())
    assert observed == tuple(arr.async_array._iter_shard_keys())


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"),
    [((10,), None, (1,)), ((10,), (1,), (1,)), ((30, 10), (10, 5), (2, 5))],
)
def test_iter_shard_regions(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that we can use the various invocations of iter_shard_regions to iterate over the regions
    spanned by the shards of an array.
    """
    if zarr_format == 2 and shard_shape is not None:
        pytest.skip("Zarr format 2 does not support shard shape.")

    arr = zarr.create_array(
        {},
        dtype="uint8",
        shape=array_shape,
        chunks=chunk_shape,
        shards=shard_shape,
        zarr_format=zarr_format,
    )
    if shard_shape is None:
        _shard_shape = chunk_shape
    else:
        _shard_shape = shard_shape
    expected = tuple(_iter_regions(arr.shape, _shard_shape))
    observed = tuple(_iter_shard_regions(arr))
    assert observed == expected
    assert observed == tuple(arr._iter_shard_regions())
    assert observed == tuple(arr.async_array._iter_shard_regions())


@pytest.mark.parametrize(
    ("array_shape", "shard_shape", "chunk_shape"), [((10,), None, (1,)), ((30, 10), None, (2, 5))]
)
def test_iter_chunk_regions(
    array_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_shape: tuple[int, ...],
    zarr_format: ZarrFormat,
) -> None:
    """
    Test that we can use the various invocations of iter_chunk_regions to iterate over the regions
    spanned by the chunks of an array.
    """
    arr = zarr.create_array(
        {},
        dtype="uint8",
        shape=array_shape,
        chunks=chunk_shape,
        shards=shard_shape,
        zarr_format=zarr_format,
    )

    expected = tuple(_iter_regions(arr.shape, chunk_shape))
    observed = tuple(_iter_chunk_regions(arr))
    assert observed == expected
    assert observed == tuple(arr._iter_chunk_regions())
    assert observed == tuple(arr.async_array._iter_chunk_regions())


@pytest.mark.parametrize("num_shards", [1, 3])
@pytest.mark.parametrize("array_type", ["numpy", "zarr"])
def test_create_array_with_data_num_gets(
    num_shards: int, array_type: Literal["numpy", "zarr"]
) -> None:
    """
    Test that creating an array with data only invokes a single get request per stored object
    """
    store = LoggingStore(store=MemoryStore())

    chunk_shape = (1,)
    shard_shape = (100,)
    shape = (shard_shape[0] * num_shards,)
    data: AnyArray | npt.NDArray[np.int64]
    if array_type == "numpy":
        data = np.zeros(shape[0], dtype="int64")
    else:
        data = zarr.zeros(shape, dtype="int64")

    zarr.create_array(store, data=data, chunks=chunk_shape, shards=shard_shape, fill_value=-1)  # type: ignore[arg-type]
    # One get for the metadata; full-shard writes should not read shard payloads.
    assert store.counter["get"] == 1


@pytest.mark.parametrize(
    ("selection", "expected_gets"),
    [(slice(None), 0), (slice(1, 9), 1)],
)
def test_shard_write_num_gets(selection: slice, expected_gets: int) -> None:
    """
    Test that partial-shard writes read the existing data and full-shard writes don't.
    """
    store = LoggingStore(store=MemoryStore())
    arr = zarr.create_array(
        store,
        shape=(10,),
        chunks=(1,),
        shards=(10,),
        dtype="int64",
        fill_value=-1,
    )
    arr[:] = 0

    store.counter.clear()

    arr[selection] = 1

    assert store.counter["get"] == expected_gets


@pytest.mark.parametrize("config", [{}, {"write_empty_chunks": True}, {"order": "C"}])
def test_with_config(config: ArrayConfigParams) -> None:
    """
    Test that `AsyncArray.with_config` and `Array.with_config` create a copy of the source
    array with a new runtime configuration.
    """
    # the config we start with
    source_config: ArrayConfigParams = {"write_empty_chunks": False, "order": "F"}
    source_array = zarr.create_array({}, shape=(1,), dtype="uint8", config=source_config)

    new_async_array_config_dict = source_array._async_array.with_config(config).config.to_dict()
    new_array_config_dict = source_array.with_config(config).config.to_dict()

    for key in source_config:
        if key in config:
            assert new_async_array_config_dict[key] == config[key]  # type: ignore[literal-required]
            assert new_array_config_dict[key] == config[key]  # type: ignore[literal-required]
        else:
            assert new_async_array_config_dict[key] == source_config[key]  # type: ignore[literal-required]
            assert new_array_config_dict[key] == source_config[key]  # type: ignore[literal-required]


def test_with_config_polymorphism() -> None:
    """
    Test that `AsyncArray.with_config` and `Array.with_config` accept dicts and full array config
    objects.
    """
    source_config: ArrayConfig = ArrayConfig.from_dict({"write_empty_chunks": False, "order": "F"})
    source_config_dict = source_config.to_dict()

    arr = zarr.create_array({}, shape=(1,), dtype="uint8")
    arr_source_config = arr.with_config(source_config)
    arr_source_config_dict = arr.with_config(source_config_dict)

    assert arr_source_config.config == arr_source_config_dict.config


@pytest.mark.parametrize(
    ("chunk_input", "expected"),
    [
        (-1, ((10,),)),
        ((-1,), ((10,),)),
        ((10,), ((10,),)),
        ((5,), ((5, 5),)),
        ((3,), ((3, 3, 3, 1),)),
    ],
    ids=["scalar-neg1", "tuple-neg1", "exact", "half", "remainder"],
)
async def test_create_array_chunks_1d(
    chunk_input: int | tuple[int, ...],
    expected: tuple[tuple[int, ...], ...],
) -> None:
    """Test that chunk normalization produces the expected chunk sizes for 1D arrays."""
    arr = await create_array(store={}, shape=(10,), chunks=chunk_input, dtype="uint8")
    assert arr.write_chunk_sizes == expected


@pytest.mark.parametrize(
    ("chunk_input", "expected"),
    [
        (-1, ((10,), (12,), (15,))),
        ((3, 4, 5), ((3, 3, 3, 1), (4, 4, 4), (5, 5, 5))),
        ((-1, 4, -1), ((10,), (4, 4, 4), (15,))),
        ((10, 12, 15), ((10,), (12,), (15,))),
        ((7, 3, 2), ((7, 3), (3, 3, 3, 3), (2, 2, 2, 2, 2, 2, 2, 1))),
    ],
    ids=["all-neg1", "mixed", "neg1-middle", "exact", "remainder"],
)
async def test_create_array_chunks_3d(
    chunk_input: int | tuple[int, ...],
    expected: tuple[tuple[int, ...], ...],
) -> None:
    """Test that chunk normalization produces the expected chunk sizes for 3D arrays."""
    shape = (10, 12, 15)
    arr = await create_array(store={}, shape=shape, chunks=chunk_input, dtype="float64")
    assert arr.write_chunk_sizes == expected


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"zarr_format": 2}, {"shards": (4,)}],
    ids=["v3", "v2", "sharded"],
)
async def test_chunk_sizes_zero_length(kwargs: dict[str, Any]) -> None:
    """A zero-length dimension has zero chunks, so its chunk sizes are empty."""
    arr = await create_array(store={}, shape=(0,), chunks=(2,), dtype="uint8", **kwargs)
    assert arr.read_chunk_sizes == arr.write_chunk_sizes == ((),)


def test_chunk_sizes_zero_length_rectilinear() -> None:
    """A rectilinear array resized to zero length has zero chunks along that axis."""
    with zarr.config.set({"array.rectilinear_chunks": True}):
        arr = zarr.create_array({}, shape=(10,), chunks=[[3, 5, 2]], dtype="uint8")
        arr.resize((0,))
        assert arr.read_chunk_sizes == arr.write_chunk_sizes == ((),)


async def test_create_array_huge_chunk_count() -> None:
    """Array creation must be O(1) in the number of chunks per dimension.

    With `shape=(2**62,)` and `chunks=(1,)` this dimension has 2**62 chunks;
    materializing one entry per chunk would raise ("array is too big").
    Companion to the indexing-time fix from gh-4174.
    """
    arr = await create_array(store={}, shape=(2**62,), chunks=(1,), dtype="int32")
    assert arr.shape == (2**62,)
    assert arr.chunks == (1,)
