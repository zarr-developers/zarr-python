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


@pytest.fixture(params=["local", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    return LocalStore(tmp_path) if request.param == "local" else MemoryStore()


def _create(store: Store, shape: tuple[int, ...] = (8, 8), **kwargs: Any) -> zarr.Array[Any]:
    options: dict[str, Any] = {"chunks": (2, 2), "shards": (4, 4), "dtype": "int32"}
    return zarr.create_array(store, shape=shape, **(options | {"fill_value": 0} | kwargs))


def _fill(array: zarr.Array[Any], shard: tuple[int, ...], value: int, **kwargs: Any) -> None:
    with open_shard_writer(array, shard, **kwargs) as writer:
        for coords in np.ndindex(writer.chunk_grid_shape):
            writer[coords] = np.full(writer.chunk_shape(coords), value)


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.rglob("*") if p.is_file())


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_matches_numpy(data: st.DataObject) -> None:
    """Whatever is written, in any order, reads back as the same writes to a NumPy array."""
    ndim = data.draw(st.integers(1, 3))
    dims = st.tuples(*[st.integers(1, 3)] * ndim)
    chunks, per_shard = data.draw(dims), data.draw(dims)
    shards = tuple(c * n for c, n in zip(chunks, per_shard, strict=True))
    shape = tuple(data.draw(st.integers(1, 2 * s)) for s in shards)
    dtype = np.dtype(data.draw(st.sampled_from(["int8", ">u2", "int32", "float64", "bool"])))
    fill = data.draw(st.sampled_from([0, 1]))
    inner: list[Any] = [
        BytesCodec(),
        *data.draw(st.sampled_from([[], [GzipCodec()], [Crc32cCodec()]])),
    ]
    if data.draw(st.booleans()):
        inner.insert(0, TransposeCodec(order=data.draw(st.permutations(range(ndim)))))
    location = data.draw(st.sampled_from(["start", "end"]))
    array = zarr.create_array(
        {},
        shape=shape,
        chunks=shards,
        dtype=dtype,
        fill_value=fill,
        serializer=ShardingCodec(chunk_shape=chunks, codecs=inner, index_location=location),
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


def test_writes_the_shard_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store gets one value, the size of the shard, however many chunks arrive."""
    store = MemoryStore()
    array = _create(store, shape=(4, 4))
    sizes: list[int] = []
    original = MemoryStore.set_if_not_exists

    async def counting(self: MemoryStore, key: str, value: Any) -> None:
        sizes.append(len(value))
        await original(self, key, value)

    monkeypatch.setattr(MemoryStore, "set_if_not_exists", counting)
    _fill(array, (0, 0), 7)
    assert sizes == [len(store._store_dict["c/0/0"])]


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


def test_existing_shard(store: Store) -> None:
    array = _create(store)
    _fill(array, (0, 0), 1)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        _fill(array, (0, 0), 2)
    assert (array[:4, :4] == 1).all()
    _fill(array, (0, 0), 2, overwrite=True)
    assert (array[:4, :4] == 2).all()
    assert (array[4:] == 0).all()


def test_shard_that_appears_during_the_write(store: Store) -> None:
    """Without `overwrite`, a shard stored by someone else in the meantime is kept."""
    array = _create(store)
    with pytest.raises(FileExistsError), open_shard_writer(array, (0, 0)) as writer:
        writer[0, 0] = np.full((2, 2), 1)
        array[:4, :4] = 5
    assert (array[:4, :4] == 5).all()


def test_nothing_written(store: Store) -> None:
    array = _create(store)
    array[...] = 3
    with open_shard_writer(array, (0, 0), overwrite=True):
        pass
    assert (array[:4, :4] == 0).all()
    assert array.nchunks_initialized == 3 * 4


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_failure_keeps_the_old_shard(tmp_path: Path, error: type[BaseException]) -> None:
    array = _create(LocalStore(tmp_path))
    array[...] = 3
    before = _files(tmp_path)
    with pytest.raises(error), open_shard_writer(array, (0, 0), overwrite=True) as writer:
        writer[0, 0] = np.ones((2, 2))
        raise error
    assert (array[...] == 3).all()
    assert _files(tmp_path) == before


def test_swallowed_failure_stores_nothing(store: Store) -> None:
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
    assert (array[...] == 3).all()


def test_write_still_running_at_exit(monkeypatch: pytest.MonkeyPatch, store: Store) -> None:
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
    assert (array[...] == 3).all()


def test_single_use(store: Store) -> None:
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
def test_bad_coordinates(coords: Any, error: type[Exception]) -> None:
    array = _create(MemoryStore())
    with pytest.raises(error):
        open_shard_writer(array, coords)
    writer = open_shard_writer(array, (0, 0))
    with pytest.raises(error), writer:
        writer[coords] = np.ones((2, 2))
    assert array.nchunks_initialized == 0


def test_chunk_written_twice() -> None:
    array = _create(MemoryStore())
    with pytest.raises(ValueError, match="already written"), open_shard_writer(array, (0, 0)) as w:
        w[0, 0] = np.ones((2, 2))
        w[0, 0] = np.ones((2, 2))


def test_nothing_hides_past_the_end_of_the_array(store: Store) -> None:
    """A chunk cut by the edge is padded with fill value, which a later resize shows."""
    array = _create(store, shape=(3, 3))
    with open_shard_writer(array, (0, 0)) as writer:
        assert writer.chunk_shape((1, 1)) == (1, 1)
        with pytest.raises(ValueError, match="has shape"):
            writer._write_chunk((1, 1), np.ones((2, 2)))
        writer[1, 1] = [[9]]
    array.resize((4, 4))
    expected = np.zeros((4, 4))
    expected[2, 2] = 9
    np.testing.assert_array_equal(array[...], expected)


def test_read_only(tmp_path: Path) -> None:
    _create(LocalStore(tmp_path))
    with pytest.raises(ValueError, match="read-only"):
        open_shard_writer(zarr.open_array(tmp_path, mode="r"), (0, 0))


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
