from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from zarr.core.buffer import Buffer, BufferPrototype, cpu
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Self

    from zarr.abc.store import ByteRequest


__all__ = [
    "NDBufferUsingTestNDArrayLike",
    "StoreExpectingTestBuffer",
    "TestBuffer",
]


class TestNDArrayLike(np.ndarray):
    """An example of an ndarray-like class"""

    __test__ = False


class TestBuffer(cpu.Buffer):
    """Example of a custom Buffer that handles ArrayLike"""

    __test__ = False


class NDBufferUsingTestNDArrayLike(cpu.NDBuffer):
    """Example of a custom NDBuffer that handles MyNDArrayLike"""

    @classmethod
    def create(
        cls,
        *,
        shape: Iterable[int],
        dtype: npt.DTypeLike,
        order: Literal["C", "F"] = "C",
        fill_value: Any | None = None,
    ) -> Self:
        """Overwrite `NDBuffer.create` to create a TestNDArrayLike instance"""
        # numpy annotates methods such as `astype` as returning `ndarray`, not the subclass,
        # so mypy does not accept an `ndarray` subclass as an `NDArrayLike`.
        ret = cls(TestNDArrayLike(shape=tuple(shape), dtype=dtype, order=order))  # type: ignore[arg-type]
        if fill_value is not None:
            ret.fill(fill_value)
        return ret

    @classmethod
    def empty(
        cls,
        shape: tuple[int, ...],
        dtype: npt.DTypeLike,
        order: Literal["C", "F"] = "C",
    ) -> Self:
        return super(cpu.NDBuffer, cls).empty(shape=shape, dtype=dtype, order=order)


class StoreExpectingTestBuffer(MemoryStore):
    """Example of a custom Store that expect MyBuffer for all its non-metadata

    We assume that keys containing "json" is metadata
    """

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        if "json" not in key:
            assert isinstance(value, TestBuffer)
        await super().set(key, value, byte_range)

    def set_sync(self, key: str, value: Buffer) -> None:
        # Synchronous counterpart of `set`, used by FusedCodecPipeline. Mirror the
        # same buffer-type guard so the invariant holds whichever pipeline writes.
        if "json" not in key:
            assert isinstance(value, TestBuffer)
        super().set_sync(key, value)

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if "json" not in key and prototype is not None:
            assert prototype.buffer is TestBuffer
        ret = await super().get(key=key, prototype=prototype, byte_range=byte_range)
        if ret is not None and prototype is not None:
            assert isinstance(ret, prototype.buffer)
        return ret

    def get_sync(
        self,
        key: str,
        *,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        # Synchronous counterpart of `get`, used by FusedCodecPipeline.
        if "json" not in key and prototype is not None:
            assert prototype.buffer is TestBuffer
        ret = super().get_sync(key=key, prototype=prototype, byte_range=byte_range)
        if ret is not None and prototype is not None:
            assert isinstance(ret, prototype.buffer)
        return ret
