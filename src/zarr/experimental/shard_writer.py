"""Write one shard of a local array inner chunk by inner chunk."""

from __future__ import annotations

import operator
import threading
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from zarr.codecs.sharding import ShardingCodec, _ShardIndex
from zarr.core.array import _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.chunk_utils import encode_or_elide_chunk, fill_value_or_default
from zarr.core.metadata.v3 import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.storage._local import LocalStore, _LocalStreamWriter

if TYPE_CHECKING:
    from types import TracebackType

    import numpy.typing as npt

    from zarr.core.array import Array

__all__ = ["ShardWriter", "open_shard_writer"]


def _parse_coords(coords: Any, grid: tuple[int, ...], what: str) -> tuple[int, ...]:
    items = coords if isinstance(coords, tuple) else (coords,)
    if any(isinstance(c, (bool, np.bool_)) for c in items):
        raise TypeError(f"{what} coordinates must be integers, got {coords!r}")
    parsed = tuple(operator.index(c) for c in items)
    if len(parsed) != len(grid) or any(not 0 <= c < n for c, n in zip(parsed, grid, strict=True)):
        raise IndexError(f"{what} {coords!r} is outside the grid {grid}")
    return parsed


class ShardWriter:
    """Writes one shard. Use `open_shard_writer` to make one.

    `writer[i, j] = block` encodes one inner chunk and appends it to a temporary file. The
    coordinates count inner chunks from the start of the shard. The shard index is written
    last, and then the file takes the place of the shard.

    Threads may write different inner chunks of the same `ShardWriter`. Two writers of the
    same shard are not coordinated: with `overwrite=True`, the last one stored wins.
    """

    def __init__(self, array: Array[Any], shard_coords: Any, *, overwrite: bool) -> None:
        metadata = array.metadata
        if not isinstance(metadata, ArrayV3Metadata) or not any(
            isinstance(c, ShardingCodec) for c in metadata.codecs
        ):
            raise ValueError("The array is not sharded.")
        codec = metadata.codecs[0]
        if len(metadata.codecs) != 1 or not isinstance(codec, ShardingCodec):
            raise NotImplementedError(
                "Shards with other codecs before or after the sharding codec are not supported."
            )
        if not codec._sync_capable:
            raise NotImplementedError("The codecs of the shard cannot run synchronously.")
        if codec.index_location != "end":
            raise NotImplementedError("Only shards with the index at the end are supported.")
        store = array.store_path.store
        if type(store) is not LocalStore:
            raise NotImplementedError(f"Only LocalStore is supported, got {type(store).__name__}.")
        store._check_writable()

        async_array = array.async_array
        grid = async_array._chunk_grid
        self._shard = _parse_coords(shard_coords, grid.grid_shape, "shard")
        shard_spec = _get_chunk_spec(
            metadata, grid, self._shard, async_array.config, default_buffer_prototype()
        )
        self._codec = codec
        self._chunks_per_shard = codec._get_chunks_per_shard(shard_spec)
        self._chunk_spec = codec._get_chunk_spec(shard_spec)
        self._encode = codec._get_inner_chunk_transform(shard_spec).encode_chunk
        self._dtype = self._chunk_spec.dtype.to_native_dtype()
        position = grid[self._shard]
        assert position is not None  # noqa: S101
        # How much of the shard lies inside the array.
        self._extent = position.shape
        self._store = store
        self._key = (array.store_path / metadata.encode_chunk_key(self._shard)).path
        self._overwrite = overwrite

        self._lock = threading.Lock()
        self._state = "new"
        self._failed = False
        self._in_flight = 0
        self._claimed = np.zeros(self._chunks_per_shard, dtype=bool)
        self._index = _ShardIndex.create_empty(self._chunks_per_shard)
        self._position = 0
        self._stream: _LocalStreamWriter

    @property
    def chunk_grid_shape(self) -> tuple[int, ...]:
        """The number of inner chunks along each dimension that lie inside the array."""
        return tuple(
            -(-extent // edge)
            for extent, edge in zip(self._extent, self._chunk_spec.shape, strict=True)
        )

    def chunk_shape(self, coords: Any) -> tuple[int, ...]:
        """The shape of the block that `writer[coords] = block` expects.

        It is the inner chunk shape, cut where the array ends.
        """
        parsed = _parse_coords(coords, self.chunk_grid_shape, "inner chunk")
        return tuple(
            min(edge, extent - i * edge)
            for i, edge, extent in zip(parsed, self._chunk_spec.shape, self._extent, strict=True)
        )

    def __enter__(self) -> Self:
        with self._lock:
            if self._state != "new":
                raise RuntimeError("A ShardWriter can be used only once.")
            self._state = "closed"
            exclusive = not self._overwrite
            if exclusive and sync(self._store.exists(self._key)):
                raise FileExistsError(
                    f"Shard {self._shard} exists. Use overwrite=True to replace it."
                )
            self._stream = self._store._open_stream_writer(self._key, exclusive=exclusive)
            self._state = "open"
        return self

    def __setitem__(self, coords: Any, block: npt.ArrayLike) -> None:
        with self._lock:
            if self._state != "open":
                raise RuntimeError("The ShardWriter is not open.")
            self._in_flight += 1
        try:
            self._write_chunk(coords, block)
        except BaseException:
            self._failed = True
            raise
        finally:
            with self._lock:
                self._in_flight -= 1

    def _write_chunk(self, coords: Any, block: npt.ArrayLike) -> None:
        coords = _parse_coords(coords, self.chunk_grid_shape, "inner chunk")
        expected = self.chunk_shape(coords)
        data = np.asarray(block, dtype=self._dtype)
        if data.shape != expected:
            raise ValueError(f"Inner chunk {coords} has shape {expected}, got {data.shape}.")
        with self._lock:
            if self._claimed[coords]:
                raise ValueError(f"Inner chunk {coords} was already written.")
            self._claimed[coords] = True
        if expected != self._chunk_spec.shape:
            # As in ordinary writes, what lies past the end of the array is fill value.
            padded = np.full(
                self._chunk_spec.shape, fill_value_or_default(self._chunk_spec), dtype=self._dtype
            )
            padded[tuple(slice(n) for n in expected)] = data
            data = padded
        nd_buffer = self._chunk_spec.prototype.nd_buffer.from_ndarray_like(data)
        encoded = encode_or_elide_chunk(nd_buffer, self._chunk_spec, self._encode)
        if encoded is None:
            return
        with self._lock:
            if self._state != "open":
                raise RuntimeError("The ShardWriter was closed during a write.")
            if self._failed:
                raise RuntimeError("An earlier write to this shard failed.")
            end = self._position + len(encoded)
            self._stream.write(encoded)
            self._index.set_chunk_slice(coords, slice(self._position, end))
            self._position = end

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        with self._lock:
            self._state = "closed"
            unfinished = self._in_flight > 0
        if exc_type is not None or self._failed or unfinished:
            self._stream.abort()
            if exc_type is None:
                reason = "a write is still running" if unfinished else "a write failed"
                raise RuntimeError(f"Shard {self._shard} was not stored because {reason}.")
            return
        try:
            if self._index.is_all_empty():
                self._stream.abort()
                if self._overwrite:
                    sync(self._store.delete(self._key))
                return
            self._stream.write(self._codec._encode_shard_index_sync(self._index))
        except BaseException:
            self._stream.abort()
            raise
        self._stream.commit()


def open_shard_writer(
    array: Array[Any], shard_coords: int | tuple[int, ...], *, overwrite: bool = False
) -> ShardWriter:
    """Write one shard of `array` inner chunk by inner chunk.

    Assigning to part of a shard that exists reads and rewrites the whole shard, so filling
    a shard with many small assignments writes it many times. A `ShardWriter` encodes each
    inner chunk once and appends it to a temporary file, which becomes the shard at the
    end. In memory it keeps the shard index and the chunks being encoded, not the chunks
    already written.

    Only a `LocalStore` is supported, not its subclasses or wrappers.

    Parameters
    ----------
    array : Array
        A Zarr format 3 array on a `LocalStore`. The sharding codec must be its only codec, keep
        the shard index at the end (the default), and contain only codecs that can run
        synchronously.
    shard_coords : int or tuple of int
        The position of the shard in the grid of shards.
    overwrite : bool, default False
        Whether to replace a shard that exists. The whole shard is replaced: inner chunks
        that are not written read as the fill value.

    Returns
    -------
    ShardWriter
        A context manager. If the block raises, or any write fails, nothing is stored and
        an existing shard stays as it was.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> import zarr
    >>> from zarr.experimental.shard_writer import open_shard_writer
    >>> folder = TemporaryDirectory()
    >>> array = zarr.create_array(
    ...     folder.name, shape=(8,), chunks=(2,), shards=(8,), dtype="int64"
    ... )
    >>> with open_shard_writer(array, 0) as writer:
    ...     for i in range(4):
    ...         writer[i] = np.array([i, i])
    >>> array[:]
    array([0, 0, 1, 1, 2, 2, 3, 3])
    >>> folder.cleanup()
    """
    return ShardWriter(array, shard_coords, overwrite=overwrite)
