from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

import zarr
from zarr.abc.buffer import ArrayLike, BufferPrototype, NDArrayLike
from zarr.buffer import cpu, gpu
from zarr.codecs.blosc import BloscCodec
from zarr.codecs.crc32c_ import Crc32cCodec
from zarr.codecs.gzip import GzipCodec
from zarr.codecs.transpose import TransposeCodec
from zarr.codecs.zstd import ZstdCodec
from zarr.errors import ZarrUserWarning
from zarr.storage import MemoryStore, StorePath
from zarr.testing.buffer import (
    NDBufferUsingTestNDArrayLike,
    StoreExpectingTestBuffer,
    TestBuffer,
    TestNDArrayLike,
)
from zarr.testing.utils import gpu_mark, gpu_test, skip_if_no_gpu

if TYPE_CHECKING:
    import types

try:
    import cupy as cp
except ImportError:
    cp = None


import zarr.api.asynchronous

if TYPE_CHECKING:
    import types


def test_nd_array_like(xp: types.ModuleType) -> None:
    ary = xp.arange(10)
    assert isinstance(ary, ArrayLike)
    assert isinstance(ary, NDArrayLike)


async def test_async_array_prototype() -> None:
    """Test the use of a custom buffer prototype"""

    expect = np.zeros((9, 9), dtype="uint16", order="F")
    a = await zarr.api.asynchronous.create_array(
        StorePath(StoreExpectingTestBuffer()) / "test_async_array_prototype",
        shape=expect.shape,
        chunks=(5, 5),
        dtype=expect.dtype,
        fill_value=0,
    )
    expect[1:4, 3:6] = np.ones((3, 3))

    my_prototype = BufferPrototype(buffer=TestBuffer, nd_buffer=NDBufferUsingTestNDArrayLike)

    await a.setitem(
        selection=(slice(1, 4), slice(3, 6)),
        value=np.ones((3, 3)),
        prototype=my_prototype,
    )
    got = await a.getitem(selection=(slice(0, 9), slice(0, 9)), prototype=my_prototype)
    # ignoring a mypy error here that TestNDArrayLike doesn't meet the NDArrayLike protocol
    # The test passes, so it clearly does.
    assert isinstance(got, TestNDArrayLike)
    assert np.array_equal(expect, got)  # type: ignore[unreachable]


@gpu_test
async def test_async_array_gpu_prototype() -> None:
    """Test the use of the GPU buffer prototype"""

    expect = cp.zeros((9, 9), dtype="uint16", order="F")
    a = await zarr.api.asynchronous.create_array(
        StorePath(MemoryStore()) / "test_async_array_gpu_prototype",
        shape=expect.shape,
        chunks=(5, 5),
        dtype=expect.dtype,
        fill_value=0,
    )
    expect[1:4, 3:6] = cp.ones((3, 3))

    await a.setitem(
        selection=(slice(1, 4), slice(3, 6)),
        value=cp.ones((3, 3)),
        prototype=gpu.buffer_prototype,
    )
    got = await a.getitem(selection=(slice(0, 9), slice(0, 9)), prototype=gpu.buffer_prototype)
    assert isinstance(got, cp.ndarray)
    assert cp.array_equal(expect, got)


async def test_codecs_use_of_prototype() -> None:
    expect = np.zeros((10, 10), dtype="uint16", order="F")
    a = await zarr.api.asynchronous.create_array(
        StorePath(StoreExpectingTestBuffer()) / "test_codecs_use_of_prototype",
        shape=expect.shape,
        chunks=(5, 5),
        dtype=expect.dtype,
        fill_value=0,
        compressors=[BloscCodec(), Crc32cCodec(), GzipCodec(), ZstdCodec()],
        filters=[TransposeCodec(order=(1, 0))],
    )
    expect[:] = np.arange(100).reshape(10, 10)

    my_prototype = BufferPrototype(buffer=TestBuffer, nd_buffer=NDBufferUsingTestNDArrayLike)

    await a.setitem(
        selection=(slice(0, 10), slice(0, 10)),
        value=expect[:],
        prototype=my_prototype,
    )
    got = await a.getitem(selection=(slice(0, 10), slice(0, 10)), prototype=my_prototype)
    # ignoring a mypy error here that TestNDArrayLike doesn't meet the NDArrayLike protocol
    # The test passes, so it clearly does.
    assert isinstance(got, TestNDArrayLike)
    assert np.array_equal(expect, got)  # type: ignore[unreachable]


@gpu_test
async def test_codecs_use_of_gpu_prototype() -> None:
    expect = cp.zeros((10, 10), dtype="uint16", order="F")
    a = await zarr.api.asynchronous.create_array(
        StorePath(MemoryStore()) / "test_codecs_use_of_gpu_prototype",
        shape=expect.shape,
        chunks=(5, 5),
        dtype=expect.dtype,
        fill_value=0,
        compressors=[BloscCodec(), Crc32cCodec(), GzipCodec(), ZstdCodec()],
        filters=[TransposeCodec(order=(1, 0))],
    )
    expect[:] = cp.arange(100).reshape(10, 10)
    msg = "Creating a zarr.buffer.gpu.Buffer with an array that does not support the __cuda_array_interface__ for zero-copy transfers, falling back to slow copy based path"
    with pytest.warns(ZarrUserWarning, match=msg):
        await a.setitem(
            selection=(slice(0, 10), slice(0, 10)),
            value=expect[:],
            prototype=gpu.buffer_prototype,
        )
    with pytest.warns(ZarrUserWarning, match=msg):
        got = await a.getitem(
            selection=(slice(0, 10), slice(0, 10)), prototype=gpu.buffer_prototype
        )
    assert isinstance(got, cp.ndarray)
    assert cp.array_equal(expect, got)


@gpu_test
async def test_sharding_use_of_gpu_prototype() -> None:
    with zarr.config.enable_gpu():
        expect = cp.zeros((10, 10), dtype="uint16", order="F")

        a = await zarr.api.asynchronous.create_array(
            StorePath(MemoryStore()) / "test_codecs_use_of_gpu_prototype",
            shape=expect.shape,
            chunks=(5, 5),
            shards=(10, 10),
            dtype=expect.dtype,
            fill_value=0,
        )
        expect[:] = cp.arange(100).reshape(10, 10)
        msg = "Creating a zarr.buffer.gpu.Buffer with an array that does not support the __cuda_array_interface__ for zero-copy transfers, falling back to slow copy based path"
        with pytest.warns(ZarrUserWarning, match=msg):
            await a.setitem(
                selection=(slice(0, 10), slice(0, 10)),
                value=expect[:],
                prototype=gpu.buffer_prototype,
            )
        with pytest.warns(ZarrUserWarning, match=msg):
            got = await a.getitem(
                selection=(slice(0, 10), slice(0, 10)), prototype=gpu.buffer_prototype
            )
        assert isinstance(got, cp.ndarray)
        assert cp.array_equal(expect, got)


@gpu_test
@pytest.mark.filterwarnings(
    "ignore:Creating a zarr.buffer.gpu.Buffer with an array that does not support:zarr.errors.ZarrUserWarning"
)
@pytest.mark.parametrize(
    "pipeline",
    [
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
        "zarr.core.codec_pipeline.FusedCodecPipeline",
    ],
)
@pytest.mark.parametrize("compressors", [None, "auto"])
def test_read_sharded_array_into_gpu_memory(
    pipeline: str, compressors: Literal["auto"] | None
) -> None:
    """Both codec pipelines read sharded arrays, compressed or not, into CuPy arrays.

    The uncompressed case takes the sharding codec's whole-shard fast path, which
    once copied each shard to host memory and then failed to assign it into the
    device output (zarr-developers/zarr-python#4654).
    """
    store = MemoryStore()
    z = zarr.create_array(
        store, shape=(100,), chunks=(10,), shards=(50,), dtype="int32", compressors=compressors
    )
    z[:] = np.arange(100, dtype="int32")

    with zarr.config.enable_gpu(), zarr.config.set({"codec_pipeline.path": pipeline}):
        got = zarr.open_array(store, mode="r")[:]

    assert isinstance(got, cp.ndarray)
    assert cp.array_equal(got, cp.arange(100, dtype="int32"))


def test_numpy_buffer_prototype() -> None:
    buffer = cpu.buffer_prototype.buffer.create_zero_length()
    ndbuffer = cpu.buffer_prototype.nd_buffer.create(shape=(1, 2), dtype=np.dtype("int64"))
    assert isinstance(buffer.as_array_like(), np.ndarray)
    assert isinstance(ndbuffer.as_ndarray_like(), np.ndarray)
    with pytest.raises(ValueError, match="Buffer does not contain a single scalar value"):
        ndbuffer.as_scalar()


@gpu_test
def test_gpu_buffer_prototype() -> None:
    buffer = gpu.buffer_prototype.buffer.create_zero_length()
    ndbuffer = gpu.buffer_prototype.nd_buffer.create(shape=(1, 2), dtype=cp.dtype("int64"))
    assert isinstance(buffer.as_array_like(), cp.ndarray)
    assert isinstance(ndbuffer.as_ndarray_like(), cp.ndarray)
    with pytest.raises(ValueError, match="Buffer does not contain a single scalar value"):
        ndbuffer.as_scalar()


@pytest.mark.parametrize(("shape", "key"), [((), ()), ((3, 4), (1, 2))])
def test_cpu_ndbuffer_getitem_returns_view(shape: tuple[int, ...], key: tuple[int, ...]) -> None:
    # https://github.com/zarr-developers/zarr-python/issues/4464
    data = np.full(shape, b"x" * 10)
    item = cpu.NDBuffer.from_numpy_array(data)[key].as_numpy_array()
    assert item.shape == ()
    assert np.shares_memory(item, data)


# TODO: the same test for other buffer classes
def test_cpu_buffer_as_scalar() -> None:
    buf = cpu.buffer_prototype.nd_buffer.create(shape=(), dtype="int64")
    assert buf.as_scalar() == buf.as_ndarray_like()[()]  # type: ignore[index]


@pytest.mark.parametrize(
    "prototype",
    [
        cpu.buffer_prototype,
        pytest.param(
            gpu.buffer_prototype,
            marks=[gpu_mark, skip_if_no_gpu],
        ),
        BufferPrototype(
            buffer=cpu.Buffer,
            nd_buffer=NDBufferUsingTestNDArrayLike,
        ),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 2),
        (1, 2, 3),
    ],
)
@pytest.mark.parametrize("dtype", ["int32", "float64"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_empty(
    prototype: BufferPrototype, shape: tuple[int, ...], dtype: str, order: Literal["C", "F"]
) -> None:
    buf = prototype.nd_buffer.empty(shape=shape, dtype=dtype, order=order)
    result = buf.as_ndarray_like()
    assert result.shape == shape
    assert result.dtype == dtype
    if order == "C":
        assert result.flags.c_contiguous  # type: ignore[attr-defined]
    else:
        assert result.flags.f_contiguous  # type: ignore[attr-defined]


def _all_equal_reference(data: np.ndarray, fill: float) -> bool:
    """`NDBuffer.all_equal` as it was before the fast paths: one full scan,
    comparing a zero `fill` bitwise through a void view."""
    if np.asarray(fill).dtype.kind == "f" and fill == 0.0:
        void = f"V{data.dtype.itemsize}"
        expected = np.broadcast_to(np.asarray(fill, data.dtype), data.shape)
        return bool(np.array_equal(data.view(void), expected.view(void)))
    return bool(np.array_equal(data, np.broadcast_to(fill, data.shape), equal_nan=True))


_BLOCK = 1 << 14


def _layouts(dtype: str) -> dict[str, np.ndarray]:
    """Buffers larger than one scan block and not a whole number of blocks."""
    side = 211
    return {
        "1d": np.zeros(_BLOCK * 3 + 7, dtype=dtype),
        "C": np.zeros((side, side), dtype=dtype),
        "F": np.zeros((side, side), dtype=dtype, order="F"),
        # a chunk carved out of a larger array, which is what the write path passes
        "strided": np.zeros((2 * side, 2 * side), dtype=dtype)[5 : side + 5, 7 : side + 7],
        "leading-1": np.zeros((1, _BLOCK * 2), dtype=dtype),
    }


@pytest.mark.parametrize(
    "dtype", ["float16", "float32", "float64", "complex64", "longdouble", "int32"]
)
@pytest.mark.parametrize("layout", ["1d", "C", "F", "strided", "leading-1"])
@pytest.mark.parametrize("contents", [0.0, -0.0, np.nan, 1.0])
@pytest.mark.parametrize("mismatch", [None, "first", "last"])
@pytest.mark.parametrize("fill", [0.0, -0.0, np.nan, 1.0, 0])
def test_all_equal(
    dtype: str, layout: str, contents: float, mismatch: str | None, fill: float
) -> None:
    """`all_equal` agrees with a full scan, whatever the layout or where a mismatch sits."""
    data = _layouts(dtype)[layout]
    if np.dtype(dtype).kind == "i" and contents != 1.0:
        contents = 0
    data[...] = contents
    if mismatch is not None:
        index = tuple(0 if mismatch == "first" else n - 1 for n in data.shape)
        data[index] = 7
    assert cpu.NDBuffer.from_numpy_array(data).all_equal(fill) == _all_equal_reference(data, fill)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_all_equal_distinguishes_negative_zero(dtype: str) -> None:
    """Regression test for #3144: -0.0 is not the same chunk as 0.0."""
    positive = np.zeros(_BLOCK * 2 + 3, dtype=dtype)
    negative = np.full_like(positive, -0.0)
    assert cpu.NDBuffer.from_numpy_array(positive).all_equal(0.0)
    assert not cpu.NDBuffer.from_numpy_array(negative).all_equal(0.0)
    assert cpu.NDBuffer.from_numpy_array(negative).all_equal(-0.0)
    assert not cpu.NDBuffer.from_numpy_array(positive).all_equal(-0.0)


@pytest.mark.parametrize(
    ("fill", "value"),
    [
        (complex(np.nan, 0), complex(np.nan, 7)),
        (complex(0, np.nan), complex(7, np.nan)),
        (complex(np.nan, 0), complex(0, np.nan)),
    ],
)
def test_all_equal_compares_complex_nan_components(fill: complex, value: complex) -> None:
    data = np.full((2, 3), fill, dtype=np.complex64)
    assert cpu.NDBuffer.from_numpy_array(data).all_equal(fill)

    data[1, 2] = value
    assert not cpu.NDBuffer.from_numpy_array(data).all_equal(fill)


@pytest.mark.parametrize("kind", ["M8", "m8"])
@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("scale_factor", [2, 2**31 - 1])
@pytest.mark.parametrize("fill_value", [None, 0, "NaT"])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.filterwarnings(
    "ignore:The 'generic' unit for NumPy timedelta is deprecated:DeprecationWarning"
)
def test_cpu_generic_time_allocation(
    kind: str,
    byteorder: str,
    scale_factor: int,
    fill_value: int | str | None,
    order: Literal["C", "F"],
) -> None:
    """Both allocation paths retain generic scale even when NumPy drops it."""
    dtype = np.dtype(f"{byteorder}{kind}[{scale_factor}generic]")
    empty = cpu.NDBuffer.empty((2, 3), dtype=dtype, order=order)
    filled = cpu.NDBuffer.create(shape=(2, 3), dtype=dtype, order=order, fill_value=fill_value)
    for buffer in (empty, filled):
        assert buffer.dtype == dtype
        array = buffer.as_numpy_array()
        assert array.flags.c_contiguous if order == "C" else array.flags.f_contiguous
    expected = -(2**63) if fill_value == "NaT" else 0
    np.testing.assert_array_equal(
        filled.as_numpy_array().view(dtype.byteorder + "i8"), np.full((2, 3), expected)
    )
