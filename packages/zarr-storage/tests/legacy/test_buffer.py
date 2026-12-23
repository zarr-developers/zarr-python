from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from zarr_storage.legacy.abc.buffer import ArrayLike, BufferPrototype, NDArrayLike
from zarr_storage.legacy.buffer import cpu, gpu
from zarr_storage.legacy.testing.buffer import (
    NDBufferUsingTestNDArrayLike,
)
from zarr_storage.legacy.testing.utils import gpu_mark, gpu_test, skip_if_no_gpu

if TYPE_CHECKING:
    import types

try:
    import cupy as cp
except ImportError:
    cp = None


if TYPE_CHECKING:
    import types


def test_nd_array_like(xp: types.ModuleType) -> None:
    ary = xp.arange(10)
    assert isinstance(ary, ArrayLike)
    assert isinstance(ary, NDArrayLike)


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
