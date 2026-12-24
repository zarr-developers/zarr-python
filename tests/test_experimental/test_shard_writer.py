# The code under test is a context manager, so `pytest.raises` has to wrap whole blocks.
# ruff: noqa: PT012
from __future__ import annotations

import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, GzipCodec, ShardingCodec, TransposeCodec
from zarr.errors import ZarrUserWarning
from zarr.experimental.shard_writer import open_shard_writer
from zarr.storage import LocalStore, MemoryStore

if TYPE_CHECKING:
    from pathlib import Path

    from zarr.abc.store import Store


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    return LocalStore(tmp_path)


def _create(store: Store, shape: tuple[int, ...] = (8, 8)) -> zarr.Array[Any]:
    return zarr.create_array(
        store, shape=shape, chunks=(2, 2), shards=(4, 4), dtype="int32", fill_value=0
    )


def _equal(actual: Any, expected: Any) -> bool:
    return bool(np.all(np.asarray(actual) == expected))


def _fill(array: zarr.Array[Any], shard: tuple[int, ...], value: int, **kwargs: Any) -> None:
    with open_shard_writer(array, shard, **kwargs) as writer:
        for coords in np.ndindex(writer.chunk_grid_shape):
            writer[coords] = np.full(writer.chunk_shape(coords), value)


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.rglob("*") if p.is_file())


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_matches_numpy(tmp_path_factory: pytest.TempPathFactory, data: st.DataObject) -> None:
    """Whatever is written, in any order, reads back as the same writes to a NumPy array."""
    ndim = data.draw(st.integers(1, 3))
    dims = st.tuples(*[st.integers(1, 3) for _ in range(ndim)])
    chunks, per_shard = data.draw(dims), data.draw(dims)
    shards = tuple(c * n for c, n in zip(chunks, per_shard, strict=True))
    shape = tuple(data.draw(st.integers(1, 2 * s)) for s in shards)
    dtype = np.dtype(data.draw(st.sampled_from(["int8", ">u2", "int32", "float64", "bool"])))
    fill = data.draw(st.sampled_from([0, 1]))
    compression: list[Any] = data.draw(st.sampled_from([[], [GzipCodec()], [Crc32cCodec()]]))
    inner: list[Any] = [BytesCodec(), *compression]
    if data.draw(st.booleans()):
        inner.insert(0, TransposeCodec(order=data.draw(st.permutations(range(ndim)))))
    array = zarr.create_array(
        tmp_path_factory.mktemp("array"),
        shape=shape,
        chunks=shards,
        dtype=dtype,
        fill_value=fill,
        serializer=ShardingCodec(chunk_shape=chunks, codecs=inner),
        compressors=None,
        config={"write_empty_chunks": data.draw(st.booleans())},
    )
    rng = np.random.default_rng(data.draw(st.integers(0, 2**32 - 1)))
    model = rng.integers(0, 2, shape).astype(dtype)
    array[...] = model
    grid = [range(-(-n // s)) for n, s in zip(shape, shards, strict=True)]
    for shard in data.draw(st.sets(st.sampled_from(list(itertools.product(*grid))))):
        start = tuple(i * s for i, s in zip(shard, shards, strict=True))
        model[tuple(slice(b, b + s) for b, s in zip(start, shards, strict=True))] = fill
        with open_shard_writer(array, shard, overwrite=True) as writer:
            every = list(np.ndindex(writer.chunk_grid_shape))
            for coords in data.draw(st.permutations(every))[
                : data.draw(st.integers(0, len(every)))
            ]:
                block = rng.integers(0, 2, writer.chunk_shape(coords)).astype(dtype)
                writer[coords] = block
                at = [b + i * c for b, i, c in zip(start, coords, chunks, strict=True)]
                model[tuple(slice(a, a + n) for a, n in zip(at, block.shape, strict=True))] = block
    np.testing.assert_array_equal(array[...], model)


def test_threads_share_a_writer(tmp_path: Path) -> None:
    array = zarr.create_array(tmp_path, shape=(512,), chunks=(1,), shards=(512,), dtype="int32")
    with open_shard_writer(array, 0) as writer, ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: writer.__setitem__(i, [i + 1]), range(512)))
    np.testing.assert_array_equal(array[:], np.arange(1, 513))


def test_local_store_streams(tmp_path: Path) -> None:
    """Chunks reach the disk before the shard is complete, and under another name."""
    array = zarr.create_array(
        tmp_path, shape=(2**20,), chunks=(2**18,), shards=(2**20,), dtype="u1", compressors=None
    )
    with open_shard_writer(array, 0) as writer:
        for i in range(3):
            writer[i] = np.ones(2**18)
        (partial,) = tmp_path.rglob("*.partial")
        assert partial.stat().st_size >= 2**19
        assert not (tmp_path / "c" / "0").exists()
        assert array[0] == 0
    assert _files(tmp_path) == ["0", "zarr.json"]
    assert array[0] == 1


def test_existing_shard(store: LocalStore) -> None:
    array = _create(store)
    _fill(array, (0, 0), 1)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        _fill(array, (0, 0), 2)
    assert _equal(array[:4, :4], 1)
    _fill(array, (0, 0), 2, overwrite=True)
    assert _equal(array[:4, :4], 2)
    assert _equal(array[4:], 0)


def test_shard_that_appears_during_the_write(store: LocalStore) -> None:
    """Without `overwrite`, a shard stored by someone else in the meantime is kept."""
    array = _create(store)
    with pytest.raises(FileExistsError), open_shard_writer(array, (0, 0)) as writer:
        writer[0, 0] = np.full((2, 2), 1)
        array[:4, :4] = 5
    assert _equal(array[:4, :4], 5)


def test_nothing_written(store: LocalStore) -> None:
    array = _create(store)
    array[...] = 3
    with open_shard_writer(array, (0, 0), overwrite=True):
        pass
    assert _equal(array[:4, :4], 0)
    assert array.nchunks_initialized == 3 * 4


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_failure_keeps_the_old_shard(tmp_path: Path, error: type[BaseException]) -> None:
    array = _create(LocalStore(tmp_path))
    array[...] = 3
    before = _files(tmp_path)
    with pytest.raises(error), open_shard_writer(array, (0, 0), overwrite=True) as writer:
        writer[0, 0] = np.ones((2, 2))
        raise error
    assert _equal(array[...], 3)
    assert _files(tmp_path) == before


def test_swallowed_failure_stores_nothing(store: LocalStore) -> None:
    """A write that failed cannot be hidden by catching its error inside the block."""
    array = _create(store)
    array[...] = 3
    with (
        pytest.raises(RuntimeError, match="was not stored"),
        open_shard_writer(array, (0, 0), overwrite=True) as writer,
    ):
        writer[0, 0] = np.ones((2, 2))
        with pytest.raises(ValueError, match="has shape"):
            writer[0, 1] = np.ones((3, 3))
    assert _equal(array[...], 3)


def test_write_still_running_at_exit(monkeypatch: pytest.MonkeyPatch, store: LocalStore) -> None:
    array = _create(store)
    array[...] = 3
    started, release = threading.Event(), threading.Event()
    writer = open_shard_writer(array, (0, 0), overwrite=True)
    encode = writer._encode

    def slow(*args: Any) -> Any:
        started.set()
        release.wait(10)
        return encode(*args)

    monkeypatch.setattr(writer, "_encode", slow)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="still running"), writer:
            future = pool.submit(writer.__setitem__, (0, 0), np.ones((2, 2)))
            assert started.wait(10)
        release.set()
        with pytest.raises(RuntimeError, match="closed during a write"):
            future.result()
    assert _equal(array[...], 3)


def test_single_use(store: LocalStore) -> None:
    array = _create(store)
    writer = open_shard_writer(array, (0, 0))
    with pytest.raises(RuntimeError, match="not open"):
        writer[0, 0] = np.ones((2, 2))
    with writer:
        writer[0, 0] = np.ones((2, 2))
    with pytest.raises(RuntimeError, match="only once"), writer:
        pass
    with pytest.raises(RuntimeError, match="not open"):
        writer[0, 1] = np.ones((2, 2))


@pytest.mark.parametrize(
    ("coords", "error"),
    [
        ((0, 2), IndexError),
        ((-1, 0), IndexError),
        (0, IndexError),
        ((0.5, 0), TypeError),
        ((True, 0), TypeError),
    ],
)
def test_bad_coordinates(store: LocalStore, coords: Any, error: type[Exception]) -> None:
    array = _create(store)
    with pytest.raises(error):
        open_shard_writer(array, coords)
    writer = open_shard_writer(array, (0, 0))
    with pytest.raises(error), writer:
        writer[coords] = np.ones((2, 2))
    assert array.nchunks_initialized == 0


def test_chunk_written_twice(store: LocalStore) -> None:
    array = _create(store)
    with pytest.raises(ValueError, match="already written"), open_shard_writer(array, (0, 0)) as w:
        w[0, 0] = np.ones((2, 2))
        w[0, 0] = np.ones((2, 2))


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    ("dtype", "fill", "values"),
    [
        ("int16", 7, [1, 2]),
        ("U3", "q", ["ab", "\u00e9"]),
        ([("x", "i4"), ("y", "i4")], (7, 9), [(1, 2), (3, 4)]),
        ("variable_length_bytes", b"z\0", [b"a\0b", b""]),
        ("string", "\u03c6", ["", "\u03b1\u03b2"]),
    ],
)
def test_chunk_cut_by_the_edge(tmp_path: Path, dtype: Any, fill: Any, values: list[Any]) -> None:
    """The part past the end holds fill value, which a later resize shows."""
    if isinstance(dtype, list):
        dtype = np.dtype(dtype)
        fill = np.array(fill, dtype=dtype)[()]
    arrays = [
        zarr.create_array(
            tmp_path / name, shape=(5,), chunks=(3,), shards=(6,), dtype=dtype, fill_value=fill
        )
        for name in ("writer", "assigned")
    ]
    block = np.array(values, dtype=arrays[0].dtype)
    with open_shard_writer(arrays[0], 0) as writer:
        assert writer.chunk_shape(1) == (2,)
        writer[1] = block
    arrays[1][3:] = block
    for array in arrays:
        array.resize((6,))
    np.testing.assert_array_equal(arrays[0][:], arrays[1][:])
    assert arrays[0][5] == fill


def test_whole_block_at_the_edge_is_refused(store: LocalStore) -> None:
    array = _create(store, shape=(3, 3))
    with (
        pytest.raises(ValueError, match="has shape"),
        open_shard_writer(array, (0, 0)) as writer,
    ):
        writer[1, 1] = np.ones((2, 2))
    assert array.nchunks_initialized == 0


def test_block_reused_by_the_caller(tmp_path: Path) -> None:
    array = zarr.create_array(
        tmp_path, shape=(4,), chunks=(2,), shards=(4,), dtype="u1", compressors=None
    )
    block = np.array([1, 1], dtype="u1")
    with open_shard_writer(array, 0) as writer:
        writer[0] = block
        block[:] = 2
        writer[1] = block
    np.testing.assert_array_equal(array[:], [1, 1, 2, 2])


def test_shards_of_different_sizes(tmp_path: Path) -> None:
    with zarr.config.set({"array.rectilinear_chunks": True}):
        array = zarr.create_array(
            tmp_path, shape=(12,), chunks=(2,), shards=((4, 8),), dtype="int32"
        )
        for shard, grid in ((0, (2,)), (1, (4,))):
            with open_shard_writer(array, shard) as writer:
                assert writer.chunk_grid_shape == grid
                for i in range(*grid):
                    writer[i] = [10 * shard + i] * 2
        np.testing.assert_array_equal(array[::2], [0, 1, 10, 11, 12, 13])


@pytest.mark.parametrize("fail", ["close", "move"])
def test_failure_while_storing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str) -> None:
    """A full disk, or a failed rename, keeps the old shard and leaves no temporary file."""
    array = _create(LocalStore(tmp_path))
    array[...] = 3
    before = _files(tmp_path)

    def broken(*args: Any) -> None:
        raise OSError("disk full")

    writer = open_shard_writer(array, (0, 0), overwrite=True)
    with pytest.raises(OSError, match="disk full"), writer:
        writer[0, 0] = np.ones((2, 2))
        if fail == "move":
            monkeypatch.setattr("zarr.storage._local._move_with_retry", broken)
        else:
            file = writer._stream._file

            class FullDisk:
                write = file.write

                def close(self) -> None:
                    file.close()
                    broken()

            monkeypatch.setattr(writer._stream, "_file", FullDisk())
    assert _equal(array[...], 3)
    assert _files(tmp_path) == before


def test_failed_cleanup_does_not_hide_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = _create(LocalStore(tmp_path))
    writer = open_shard_writer(array, (0, 0))
    with pytest.raises(ZeroDivisionError), writer:
        file = writer._stream._file

        class FullDisk:
            def close(self) -> None:
                file.close()
                raise OSError("disk full")

        monkeypatch.setattr(writer._stream, "_file", FullDisk())
        raise ZeroDivisionError
    assert _files(tmp_path) == ["zarr.json"]


def test_read_only(tmp_path: Path) -> None:
    _create(LocalStore(tmp_path))
    with pytest.raises(ValueError, match="read-only"):
        open_shard_writer(zarr.open_array(tmp_path, mode="r"), (0, 0))


def test_temporary_file_that_cannot_be_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = _create(LocalStore(tmp_path))

    def locked(*args: Any, **kwargs: Any) -> None:
        raise PermissionError("in use")

    writer = open_shard_writer(array, (0, 0))
    with pytest.raises(ZeroDivisionError), writer:
        monkeypatch.setattr(type(writer._stream._tmp_path), "unlink", locked)
        raise ZeroDivisionError


def test_other_writes_after_a_failure(store: LocalStore) -> None:
    """Once a write has failed, later writes are refused as well."""
    array = _create(store)
    with (
        pytest.raises(RuntimeError, match="was not stored"),
        open_shard_writer(array, (0, 0)) as writer,
    ):
        with pytest.raises(ValueError, match="has shape"):
            writer[0, 0] = np.ones((3, 3))
        with pytest.raises(RuntimeError, match="earlier write"):
            writer[0, 1] = np.ones((2, 2))
    assert array.nchunks_initialized == 0


def test_failure_while_writing_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    array = _create(LocalStore(tmp_path))
    array[...] = 3
    before = _files(tmp_path)

    def broken(value: Any) -> None:
        raise OSError("disk full")

    writer = open_shard_writer(array, (0, 0), overwrite=True)
    with pytest.raises(OSError, match="disk full"), writer:
        writer[0, 0] = np.ones((2, 2))
        monkeypatch.setattr(writer._stream, "write", broken)
    assert _equal(array[...], 3)
    assert _files(tmp_path) == before


def test_empty_shard_is_not_created(tmp_path: Path) -> None:
    array = _create(LocalStore(tmp_path))
    with open_shard_writer(array, (0, 0)) as writer:
        writer[0, 0] = np.zeros((2, 2))
    assert _files(tmp_path) == ["zarr.json"]


def test_codec_without_sync_support(store: LocalStore, monkeypatch: pytest.MonkeyPatch) -> None:
    array = _create(store)
    monkeypatch.setattr(ShardingCodec, "_sync_capable", False)
    with pytest.raises(NotImplementedError, match="synchronously"):
        open_shard_writer(array, (0, 0))


def test_unsupported_stores_and_index(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="Only LocalStore"):
        open_shard_writer(_create(MemoryStore()), (0, 0))
    first = zarr.create_array(
        tmp_path,
        shape=(4,),
        chunks=(4,),
        dtype="int8",
        serializer=ShardingCodec(chunk_shape=(2,), index_location="start"),
        compressors=None,
    )
    with pytest.raises(NotImplementedError, match="index at the end"):
        open_shard_writer(first, 0)


def test_unsupported_arrays() -> None:
    plain = zarr.create_array({}, shape=(4,), chunks=(2,), dtype="int8")
    v2 = zarr.create_array({}, shape=(4,), chunks=(2,), dtype="int8", zarr_format=2)
    for array in (plain, v2):
        with pytest.raises(ValueError, match="not sharded"):
            open_shard_writer(array, 0)
    with pytest.warns(ZarrUserWarning, match="disables partial reads"):
        outer = zarr.create_array(
            {},
            shape=(4,),
            chunks=(4,),
            dtype="int8",
            serializer=ShardingCodec(chunk_shape=(2,)),
            compressors=GzipCodec(),
        )
    with pytest.raises(NotImplementedError, match="other codecs"):
        open_shard_writer(outer, 0)
