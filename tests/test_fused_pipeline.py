"""Tests for FusedCodecPipeline -- the per-chunk-fused codec pipeline."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest

import zarr
from tests.conftest import Expect, gzip_streams_equal_except_mtime
from zarr.abc.codec import (
    ArrayBytesCodec,
    ArrayBytesCodecPartialDecodeMixin,
    ArrayBytesCodecPartialEncodeMixin,
    BytesBytesCodec,
)
from zarr.abc.store import Store, _store_supports_sync_io
from zarr.codecs.bytes import BytesCodec
from zarr.codecs.gzip import GzipCodec
from zarr.codecs.transpose import TransposeCodec
from zarr.codecs.zstd import ZstdCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import BufferPrototype, default_buffer_prototype
from zarr.core.buffer.cpu import NDBuffer as CPUNDBuffer
from zarr.core.chunk_utils import ChunkTransform, evolve_codecs
from zarr.core.codec_pipeline import AsyncChunkTransform, FusedCodecPipeline
from zarr.core.config import config as zarr_config
from zarr.core.dtype import Float32, Float64, Int32, UInt8, ZDType
from zarr.registry import register_codec
from zarr.storage import MemoryStore, StorePath, WrapperStore
from zarr.storage._utils import _normalize_byte_range_index
from zarr.testing.store import LatencyStore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable
    from pathlib import Path

    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, NDBuffer


_FLOAT64 = Float64()


def _make_spec(
    shape: tuple[int, ...],
    zdtype: ZDType[Any, Any] = _FLOAT64,
    fill_value: float = 0,
    *,
    write_empty_chunks: bool = True,
    prototype: BufferPrototype | None = None,
) -> ArraySpec:
    """An ArraySpec with the C-order defaults shared by the tests in this file."""
    return ArraySpec(
        shape=shape,
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(fill_value),
        config=ArrayConfig(order="C", write_empty_chunks=write_empty_chunks),
        prototype=prototype if prototype is not None else default_buffer_prototype(),
    )


@pytest.mark.parametrize(
    "codecs",
    [
        (BytesCodec(),),
        (BytesCodec(), GzipCodec(level=1)),
        (BytesCodec(), ZstdCodec(level=1)),
        (TransposeCodec(order=(1, 0)), BytesCodec()),
        (TransposeCodec(order=(1, 0)), BytesCodec(), ZstdCodec(level=1)),
    ],
    ids=["bytes-only", "gzip", "zstd", "transpose", "transpose+zstd"],
)
def test_construction(codecs: tuple[Any, ...]) -> None:
    """FusedCodecPipeline can be constructed from valid codec combinations."""
    pipeline = FusedCodecPipeline.from_codecs(codecs)
    assert pipeline.codecs == codecs


def test_sync_api_compute_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codec compute must never run on the thread driving the event loop.

    Every sync-API call, from every user thread, is serviced by the one global
    `zarr_io` event loop. Running decode/encode inline on that loop's thread
    turns it into a mutex around codec compute: concurrent readers serialize,
    and the penalty grows with codec cost (observed as "fused pipeline is
    slower for zstd data" under dask-style multi-threaded single-chunk reads).
    """
    compute_on_loop = {"decode": False, "encode": False}
    calls = {"decode": 0, "encode": 0}
    real_decode = ChunkTransform.decode_chunk
    real_encode = ChunkTransform.encode_chunk

    def _running_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    def traced_decode(self: ChunkTransform, chunk_bytes: Any, chunk_spec: Any) -> Any:
        calls["decode"] += 1
        compute_on_loop["decode"] = compute_on_loop["decode"] or _running_loop()
        return real_decode(self, chunk_bytes, chunk_spec)

    def traced_encode(self: ChunkTransform, chunk_array: Any, chunk_spec: Any) -> Any:
        calls["encode"] += 1
        compute_on_loop["encode"] = compute_on_loop["encode"] or _running_loop()
        return real_encode(self, chunk_array, chunk_spec)

    monkeypatch.setattr(ChunkTransform, "decode_chunk", traced_decode)
    monkeypatch.setattr(ChunkTransform, "encode_chunk", traced_encode)

    with zarr_config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = zarr.create_array(
            MemoryStore(),
            shape=(8, 8),
            chunks=(4, 4),
            dtype="float64",
            compressors=ZstdCodec(level=1),
        )
        data = np.arange(64, dtype="float64").reshape(8, 8)
        arr[:4, :4] = data[:4, :4]  # single-chunk write (batch of 1)
        arr[:] = data  # multi-chunk write
        # Guard against vacuity: if the sync fast path stops triggering, the
        # traced ChunkTransform methods are never called (the async fallback
        # uses AsyncChunkTransform) and the on-loop flags stay trivially False.
        assert calls["encode"] > 0
        assert compute_on_loop["encode"] is False

        np.testing.assert_array_equal(arr[:4, :4], data[:4, :4])  # single-chunk read
        np.testing.assert_array_equal(arr[:], data)  # multi-chunk read
        assert calls["decode"] > 0
        assert compute_on_loop["decode"] is False


def test_evolve_from_array_spec() -> None:
    """evolve_from_array_spec creates a sync transform."""
    pipeline = FusedCodecPipeline.from_codecs((BytesCodec(),))
    assert pipeline.sync_transform is None

    evolved = pipeline.evolve_from_array_spec(_make_spec((100,)))
    assert evolved.sync_transform is not None


# ---------------------------------------------------------------------------
# Sync path tests
#
# These exercise FusedCodecPipeline's synchronous API (write_sync / read_sync /
# sync_transform), which has no equivalent on BatchedCodecPipeline -- so they
# cannot live in the pipeline-agnostic CodecPipelineTests suite. The async
# roundtrip / fill-value behaviour is covered there (test_scenario) across both
# pipelines and sync/async stores.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("zdtype", "shape"),
    [
        (Float64(), (100,)),
        (Float32(), (50,)),
        (Int32(), (200,)),
        (Float64(), (10, 10)),
    ],
    ids=["f64-1d", "f32-1d", "i32-1d", "f64-2d"],
)
def test_read_write_sync_roundtrip(zdtype: ZDType[Any, Any], shape: tuple[int, ...]) -> None:
    """Data written via write_sync can be read back via read_sync."""
    store = MemoryStore()
    dtype = zdtype.to_native_dtype()
    spec = _make_spec(shape, zdtype)

    pipeline = FusedCodecPipeline.from_codecs((BytesCodec(),))
    pipeline = pipeline.evolve_from_array_spec(spec)

    data = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    value = CPUNDBuffer.from_numpy_array(data)
    chunk_selection = tuple(slice(0, s) for s in shape)
    out_selection = chunk_selection
    store_path = StorePath(store, "c/0")

    # Write sync
    pipeline.write_sync(
        [(store_path, spec, chunk_selection, out_selection, True)],
        value,
    )

    # Read sync
    out = CPUNDBuffer.from_numpy_array(np.zeros(shape, dtype=dtype))
    pipeline.read_sync(
        [(store_path, spec, chunk_selection, out_selection, True)],
        out,
    )

    np.testing.assert_array_equal(data, out.as_numpy_array())


def test_read_sync_missing_chunk_fills() -> None:
    """Sync read of a missing chunk fills with the fill value."""
    store = MemoryStore()
    spec = _make_spec((10,), fill_value=42.0)

    pipeline = FusedCodecPipeline.from_codecs((BytesCodec(),))
    pipeline = pipeline.evolve_from_array_spec(spec)

    out = CPUNDBuffer.from_numpy_array(np.zeros(10, dtype="float64"))
    store_path = StorePath(store, "c/0")
    chunk_sel = (slice(0, 10),)

    pipeline.read_sync(
        [(store_path, spec, chunk_sel, chunk_sel, True)],
        out,
    )

    np.testing.assert_array_equal(out.as_numpy_array(), np.full(10, 42.0))


def test_sync_write_async_read_roundtrip() -> None:
    """Data written via write_sync can be read back via async read."""
    from zarr.core.sync import sync

    store = MemoryStore()
    spec = _make_spec((100,))

    pipeline = FusedCodecPipeline.from_codecs((BytesCodec(),))
    pipeline = pipeline.evolve_from_array_spec(spec)

    data = np.arange(100, dtype="float64")
    value = CPUNDBuffer.from_numpy_array(data)
    chunk_sel = (slice(0, 100),)
    store_path = StorePath(store, "c/0")

    # Write sync
    pipeline.write_sync(
        [(store_path, spec, chunk_sel, chunk_sel, True)],
        value,
    )

    # Read async
    out = CPUNDBuffer.from_numpy_array(np.zeros(100, dtype="float64"))
    sync(
        pipeline.read(
            [(store_path, spec, chunk_sel, chunk_sel, True)],
            out,
        )
    )

    np.testing.assert_array_equal(data, out.as_numpy_array())


def test_chunk_transform_uses_runtime_prototype() -> None:
    """ChunkTransform must pass each codec the prototype from the runtime chunk_spec,
    not one captured at evolve time. Constructs ChunkTransform directly (a
    Fused-internal data structure with no BatchedCodecPipeline equivalent).
    """

    class _PrototypeRecordingCodec(BytesBytesCodec):  # type: ignore[misc,unused-ignore]
        """A no-op BB codec that records the prototype it was called with."""

        is_fixed_size = True
        seen_prototypes: list[object]

        def __init__(self) -> None:
            object.__setattr__(self, "seen_prototypes", [])

        def to_dict(self) -> dict[str, Any]:
            return {"name": "_prototype_recording", "configuration": {}}

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> _PrototypeRecordingCodec:
            return cls()

        def compute_encoded_size(self, input_byte_length: int, _spec: ArraySpec) -> int:
            return input_byte_length

        def _encode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer | None:
            self.seen_prototypes.append(chunk_spec.prototype)
            return chunk_bytes

        def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
            self.seen_prototypes.append(chunk_spec.prototype)
            return chunk_bytes

        async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer | None:
            return self._encode_sync(chunk_bytes, chunk_spec)

        async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
            return self._decode_sync(chunk_bytes, chunk_spec)

    recording = _PrototypeRecordingCodec()
    transform = ChunkTransform(codecs=(BytesCodec(), recording))

    def _spec(prototype: BufferPrototype) -> ArraySpec:
        return _make_spec((10,), write_empty_chunks=False, prototype=prototype)

    proto_default = default_buffer_prototype()
    # A distinct BufferPrototype instance with the same buffer/nd_buffer types --
    # fails an identity check but works at runtime.
    proto_other = BufferPrototype(buffer=proto_default.buffer, nd_buffer=proto_default.nd_buffer)
    assert proto_other is not proto_default

    arr = proto_default.nd_buffer.from_numpy_array(np.arange(10, dtype="float64"))
    transform.encode_chunk(arr, _spec(proto_default))
    transform.encode_chunk(arr, _spec(proto_other))

    assert recording.seen_prototypes[0] is proto_default
    assert recording.seen_prototypes[1] is proto_other, (
        "ChunkTransform did not pass the runtime prototype to the codec"
    )


# ---------------------------------------------------------------------------
# Thread-pool (max_workers > 1) tests
#
# The pool dispatch in read_sync/write_sync is Fused-only and off by default
# (codec_pipeline.max_workers defaults to 1 == sequential). These tests opt in
# and exercise the pool path end-to-end, exception propagation from workers,
# and concurrent decode through the shared ChunkTransform.
# ---------------------------------------------------------------------------

_FUSED_POOL_CONFIG = {
    "codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline",
    "codec_pipeline.max_workers": 4,
}


def test_read_write_with_thread_pool() -> None:
    """With max_workers > 1, multi-chunk reads and writes dispatch through the
    thread pool (pool.map in read_sync/write_sync) and produce the same results
    as sequential execution.

    The `_get_pool` spy pins that the pool branch actually fires: without it,
    a config-resolution regression (renamed key, `_resolve_max_workers`
    returning 1) would silently degrade all the pool tests into re-testing the
    sequential branch while staying green.
    """
    import zarr.core.codec_pipeline as cp_mod

    with zarr_config.set(_FUSED_POOL_CONFIG):
        assert cp_mod._resolve_max_workers() == 4, (
            "codec_pipeline.max_workers config did not reach _resolve_max_workers"
        )
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(100,),
            chunks=(10,),
            dtype="float64",
            compressors=None,
            fill_value=0.0,
        )
        assert isinstance(arr._async_array.codec_pipeline, FusedCodecPipeline)
        data = np.arange(100, dtype="float64")
        with patch.object(cp_mod, "_get_pool", wraps=cp_mod._get_pool) as pool_spy:
            arr[:] = data  # 10 chunks -> pool dispatch in write_sync
            assert pool_spy.call_count >= 1, "multi-chunk write did not take the pool branch"
            writes = pool_spy.call_count
            np.testing.assert_array_equal(arr[:], data)  # pool dispatch in read_sync
            assert pool_spy.call_count > writes, "multi-chunk read did not take the pool branch"
        arr[5:25] = 7.0  # partial write: merge path through the pool
        data[5:25] = 7.0
        np.testing.assert_array_equal(arr[:], data)


def test_thread_pool_write_worker_exception_propagates() -> None:
    """A store error raised inside a pool worker during write_sync surfaces to
    the caller (write_sync consumes pool.map, so worker exceptions re-raise)."""
    with zarr_config.set(_FUSED_POOL_CONFIG):
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(100,),
            chunks=(10,),
            dtype="float64",
            compressors=None,
            fill_value=0.0,
        )
        with (
            patch.object(store, "set_sync", side_effect=RuntimeError("simulated store error")),
            pytest.raises(RuntimeError, match="simulated store error"),
        ):
            arr[:] = np.arange(100, dtype="float64")


def test_thread_pool_read_worker_exception_propagates() -> None:
    """A store error raised inside a pool worker during read_sync surfaces to
    the caller (read_sync consumes pool.map into a tuple)."""
    with zarr_config.set(_FUSED_POOL_CONFIG):
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(100,),
            chunks=(10,),
            dtype="float64",
            compressors=None,
            fill_value=0.0,
        )
        arr[:] = np.arange(100, dtype="float64")
        with (
            patch.object(store, "get_sync", side_effect=RuntimeError("simulated store error")),
            pytest.raises(RuntimeError, match="simulated store error"),
        ):
            arr[:]


@pytest.mark.parametrize(
    ("has_process_cpu_count", "process_count", "expected"),
    [(True, 2, 2), (True, None, 1), (False, None, 12)],
    ids=["process-cpus", "unknown-cpu-count", "system-cpus"],
)
def test_resolve_max_workers_default(
    monkeypatch: pytest.MonkeyPatch,
    has_process_cpu_count: bool,
    process_count: int | None,
    expected: int,
) -> None:
    import zarr.core.codec_pipeline as cp_mod

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    if has_process_cpu_count:
        monkeypatch.setattr(os, "process_cpu_count", lambda: process_count, raising=False)
    else:
        monkeypatch.delattr(os, "process_cpu_count", raising=False)
    with zarr_config.set({"codec_pipeline.max_workers": None}):
        assert cp_mod._resolve_max_workers() == expected


def test_resolve_max_workers_warns_and_falls_back_on_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`codec_pipeline.max_workers` arrives via the config/env layer (e.g.
    `ZARR_CODEC_PIPELINE__MAX_WORKERS`), so garbage input should warn and fall
    back to the default rather than raising mid-read.
    """
    import zarr.core.codec_pipeline as cp_mod
    from zarr.errors import ZarrUserWarning

    monkeypatch.setattr(os, "process_cpu_count", lambda: 2, raising=False)
    with zarr_config.set({"codec_pipeline.max_workers": "fast"}):
        with pytest.warns(ZarrUserWarning, match="max_workers"):
            result = cp_mod._resolve_max_workers()
    assert result == 2


async def test_encode_and_write_as_completed_cancels_stray_writes_on_failure() -> None:
    """A failing write must not leave sibling writes running in the background.

    `_encode_and_write_as_completed` fires one write task per chunk as soon as
    its encode completes, then `gather`s them. Plain `gather` (without
    `return_exceptions=True`) re-raises the first exception without cancelling
    the other in-flight tasks, so a still-running write would keep going after
    the caller has already seen the exception -- and its eventual outcome is
    never retrieved (an unraisable "Task exception was never retrieved"
    warning if it later fails).

    The failing write raises only once the slow write is in flight. Encodes
    land in any order, and if the failing chunk's write has already raised
    when `gather` is called, `gather` fails its result immediately (it runs
    done-callbacks of finished children eagerly), so the slow write is
    cancelled before its first step. That is also correct, but it is not the
    in-flight cancellation this test checks.
    """
    from zarr.core.codec_pipeline import _encode_and_write_as_completed

    write_started = asyncio.Event()
    write_finished = False

    class _SlowByteSetter:
        async def get(
            self, prototype: BufferPrototype, byte_range: ByteRequest | None = None
        ) -> Buffer | None:
            return None

        async def set(self, value: Buffer) -> None:
            nonlocal write_finished
            write_started.set()
            await asyncio.sleep(0.2)
            write_finished = True

        async def delete(self) -> None:
            pass

        async def set_if_not_exists(self, default: Buffer) -> None:
            pass

    class _FailingByteSetter:
        async def get(
            self, prototype: BufferPrototype, byte_range: ByteRequest | None = None
        ) -> Buffer | None:
            return None

        async def set(self, value: Buffer) -> None:
            # Bounded so a regression that never starts the slow write fails
            # with a TimeoutError instead of hanging.
            await asyncio.wait_for(write_started.wait(), timeout=5)
            raise RuntimeError("simulated write failure")

        async def delete(self) -> None:
            pass

        async def set_if_not_exists(self, default: Buffer) -> None:
            pass

    chunk_spec = _make_spec((1,), UInt8())
    chunk_array = CPUNDBuffer.from_numpy_array(np.zeros(1, dtype="uint8"))
    transform = ChunkTransform(codecs=(BytesCodec(),))

    batch = [
        (_SlowByteSetter(), chunk_array, chunk_spec),
        (_FailingByteSetter(), chunk_array, chunk_spec),
    ]

    with pytest.raises(RuntimeError, match="simulated write failure"):
        await _encode_and_write_as_completed(batch, transform)  # type: ignore[arg-type]

    assert write_started.is_set()
    # Give the slow write's sleep long enough to finish if it were left
    # running unattended in the background instead of being cancelled.
    await asyncio.sleep(0.3)
    assert not write_finished, "the slow write should have been cancelled, not left running"


def test_concurrent_reads_shared_transform_with_pool() -> None:
    """Concurrent decode through the shared ChunkTransform produces correct data.

    The transform's `_resolve_specs` cache is shared mutable state. With no
    array->array codecs the cache is bypassed entirely, so this uses a transpose
    filter to force cache traffic, max_workers=4 so pool workers decode chunks
    concurrently, and an outer thread pool so multiple reads are in flight at
    once. Each round RE-OPENS the array so the shared transform starts with a
    cold spec cache and the concurrent readers race the non-atomic first fill —
    reading through a single pre-warmed handle would only ever exercise cache
    hits. This pins correctness under concurrency (it cannot prove the absence
    of a race, but a torn cache would corrupt results here).
    """
    from concurrent.futures import ThreadPoolExecutor

    with zarr_config.set(_FUSED_POOL_CONFIG):
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(40, 40),
            chunks=(5, 5),
            dtype="int32",
            filters=[TransposeCodec(order=(1, 0))],
            serializer=BytesCodec(),
            compressors=None,
            fill_value=-1,
        )
        data = np.arange(1600, dtype="int32").reshape(40, 40)
        arr[:] = data

        for _ in range(5):  # several rounds, each racing a cold cache
            fresh = zarr.open_array(store=store, mode="r")

            def read_row_block(i: int, handle: zarr.Array[Any] = fresh) -> np.ndarray:
                return np.asarray(handle[i * 4 : (i + 1) * 4, :])

            with ThreadPoolExecutor(max_workers=8) as ex:
                futures = {ex.submit(read_row_block, i): i for i in range(10)}
                for fut, i in futures.items():
                    np.testing.assert_array_equal(fut.result(), data[i * 4 : (i + 1) * 4, :])


def _read_region(arr: zarr.Array[Any], selection: Any) -> np.ndarray:
    return np.asarray(arr[selection])


@pytest.mark.skipif(sys.platform == "win32", reason="fork is not available on Windows")
@pytest.mark.filterwarnings(
    r"ignore:This process \(pid=\d+\) is multi-threaded, use of fork\(\):DeprecationWarning"
)
def test_forked_child_does_not_reuse_parent_pool(tmp_path: Path) -> None:
    """A forked child must not reuse the parent's codec-pipeline thread pool.

    Regression test for https://github.com/zarr-developers/zarr-python/issues/4478.
    Executor threads do not survive `fork()`, but the inherited executor keeps the
    idle-semaphore permits its parent's workers released. Each submission in the
    child consumes a permit instead of starting a thread, so a read of no more
    chunks than there are permits queues work that nothing runs.

    `max_workers` is pinned rather than left to `os.cpu_count()`: on a 1-CPU host
    the default resolves to 1, the parent never creates the pool, and the test
    would pass without exercising the bug.
    """
    import zarr.core.codec_pipeline as cp_mod

    data = np.arange(100).reshape(10, 10)
    with zarr_config.set(_FUSED_POOL_CONFIG):
        arr = zarr.create_array(
            store=str(tmp_path / "a.zarr"), shape=data.shape, chunks=(5, 5), dtype=data.dtype
        )
        arr[:] = data
        # Each multi-chunk read releases one idle permit per completed task, so after
        # two 4-chunk reads the pool holds more permits than the child read submits.
        arr[:]
        arr[:]
        assert cp_mod._pool is not None, "the parent read did not create the pool"
        with mp.get_context("fork").Pool(1) as pool:
            # `[:5]` spans 2 chunks. Without the after-fork reset, both submissions
            # are swallowed by the dead pool and `get` times out.
            result = pool.starmap_async(_read_region, [(arr, np.s_[:5])])
            (read_back,) = result.get(timeout=30)
    np.testing.assert_array_equal(read_back, data[:5])


def test_shared_transform_decode_alternating_specs() -> None:
    """A single ChunkTransform must decode chunks of DIFFERENT specs correctly
    when calls alternate, exercising eviction/refill of its single-entry
    `_resolve_specs` cache.

    The two specs differ in shape, so each call evicts the other's cached entry.
    A transpose filter forces the cache to be used (with no AA codec the cache is
    bypassed). The cache entry is stored as one atomic tuple precisely so a
    concurrent reader can never observe a key paired with another spec's resolved
    chain; this test pins the sequential eviction/refill correctness that
    underpins that guarantee. (The concurrent counterpart is
    `test_concurrent_reads_shared_transform_with_pool`.)
    """
    transform = ChunkTransform(codecs=(TransposeCodec(order=(1, 0)), BytesCodec()))

    # two distinct specs (different shapes) sharing the one transform + cache slot
    cases = []
    for shape in [(5, 7), (3, 11)]:
        spec = _make_spec(shape, Int32())
        arr = np.arange(int(np.prod(shape)), dtype="int32").reshape(shape)
        encoded = transform.encode_chunk(CPUNDBuffer.from_numpy_array(arr), spec)
        assert encoded is not None
        cases.append((spec, encoded, arr))

    # Alternate specs so every call evicts and refills the single cache slot.
    for i in range(20):
        spec, encoded, expected = cases[i % len(cases)]
        got = transform.decode_chunk(encoded, spec).as_numpy_array()
        np.testing.assert_array_equal(got, expected)


def test_sharded_fallback_inner_chunks_avoid_async_transform() -> None:
    """Inner chunks of a shard on a NON-sync store decode through the sync
    ChunkTransform, not per-chunk AsyncChunkTransform coroutines.

    The sharding byte getters are in-memory dict wrappers; they implement
    SyncByteGetter/SyncByteSetter, and the nested inner pipeline is evolved
    (so its sync transform exists), letting the nested read/write take the
    sync fast path. Without this, every inner chunk pays a coroutine for a
    dict lookup plus an async per-chunk transform — measured at 1.5x (raw) to
    3.6x (gzip) of sharded fallback read time.
    """
    calls = {"decode": 0, "encode": 0}
    orig_decode = AsyncChunkTransform.decode_chunk
    orig_encode = AsyncChunkTransform.encode_chunk

    async def spy_decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["decode"] += 1
        return await orig_decode(self, *args, **kwargs)

    async def spy_encode(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["encode"] += 1
        return await orig_encode(self, *args, **kwargs)

    # LatencyStore is not sync-capable -> the OUTER pipeline takes the async
    # fallback; the INNER chunks go over the sharding byte getters.
    store = LatencyStore(MemoryStore(), get_latency=0.0, set_latency=0.0)
    arr = zarr.create_array(
        store=store,
        shape=(100,),
        chunks=(10,),
        shards=(50,),
        dtype="uint8",
        compressors=None,
        fill_value=0,
    )
    if not isinstance(arr._async_array.codec_pipeline, FusedCodecPipeline):
        pytest.skip("sync fast path for inner chunks is specific to FusedCodecPipeline")

    data = np.arange(100, dtype="uint8")
    sync_calls = {"read_sync": 0}
    orig_read_sync = FusedCodecPipeline.read_sync

    def spy_read_sync(self: Any, *args: Any, **kwargs: Any) -> Any:
        sync_calls["read_sync"] += 1
        return orig_read_sync(self, *args, **kwargs)

    with (
        patch.object(AsyncChunkTransform, "decode_chunk", spy_decode),
        patch.object(AsyncChunkTransform, "encode_chunk", spy_encode),
        patch.object(FusedCodecPipeline, "read_sync", spy_read_sync),
    ):
        arr[:] = data
        out = np.asarray(arr[:])

    np.testing.assert_array_equal(out, data)
    assert calls == {"decode": 0, "encode": 0}, (
        f"inner chunks went through per-chunk AsyncChunkTransform coroutines: {calls}"
    )
    # The outer store is not sync-capable, so any read_sync calls are the
    # NESTED pipeline taking the sync fast path over the sharding byte getters
    # (the SyncByteGetter gate). Without the gate, inner chunks go through
    # concurrent_map with one coroutine per chunk. (Writes don't appear here:
    # the fallback write encodes whole shards through the outer sync transform
    # -> ShardingCodec._encode_sync, never touching the nested byte setters.)
    assert sync_calls["read_sync"] >= 1, "nested read did not take the sync fast path"


def test_write_over_sync_byte_setter_takes_sync_path() -> None:
    """`FusedCodecPipeline.write` routes a non-StorePath `SyncByteSetter` (the
    sharding codec's `_ShardingByteSetter`) through `write_sync`.

    This is the write-side twin of the SyncByteGetter gate: the read test
    above cannot guard it because fallback whole-array writes encode shards
    via `_encode_sync` and never touch the nested byte setters. The nested
    `write` over `_ShardingByteSetter` is reached from the async shard encode
    paths (`_encode_single`/`_encode_partial_single`), so pin the gate
    directly: without it, this write degrades to the async fallback (one
    coroutine per inner chunk for an in-memory dict store).
    """
    from zarr.codecs.sharding import _ShardingByteSetter

    spec = _make_spec((10,), UInt8())
    pipeline = FusedCodecPipeline.from_codecs([BytesCodec()]).evolve_from_array_spec(spec)
    assert pipeline.sync_transform is not None

    shard_dict: dict[tuple[int, ...], Any] = {}
    setter = _ShardingByteSetter(shard_dict, (0,))
    value = default_buffer_prototype().nd_buffer.from_numpy_array(np.arange(10, dtype="uint8"))

    sync_calls = {"write_sync": 0}
    orig_write_sync = FusedCodecPipeline.write_sync

    def spy_write_sync(self: Any, *args: Any, **kwargs: Any) -> Any:
        sync_calls["write_sync"] += 1
        return orig_write_sync(self, *args, **kwargs)

    sel = (slice(0, 10),)
    with patch.object(FusedCodecPipeline, "write_sync", spy_write_sync):
        asyncio.run(pipeline.write([(setter, spec, sel, sel, True)], value))

    assert sync_calls["write_sync"] >= 1, (
        "write over a SyncByteSetter did not take the sync fast path"
    )
    written = shard_dict[(0,)]
    np.testing.assert_array_equal(
        np.frombuffer(written.to_bytes(), dtype="uint8"), np.arange(10, dtype="uint8")
    )


# ---------------------------------------------------------------------------
# Async-only codecs inside a shard's inner codec chain
# ---------------------------------------------------------------------------


class _AsyncOnlyNoopCodec(BytesBytesCodec):  # type: ignore[misc,unused-ignore]
    """A no-op BB codec implementing ONLY the async codec interface.

    Deliberately does NOT satisfy `SupportsSyncCodec` (no `_decode_sync` /
    `_encode_sync`), modelling a third-party codec that predates the sync
    protocol. Class-level counters prove the codec actually ran.
    """

    is_fixed_size = True
    encode_calls = 0
    decode_calls = 0

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-async-only-noop", "configuration": {}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _AsyncOnlyNoopCodec:
        return cls()

    def compute_encoded_size(self, input_byte_length: int, _spec: Any) -> int:
        return input_byte_length

    async def _encode_single(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
        type(self).encode_calls += 1
        return chunk_bytes

    async def _decode_single(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
        type(self).decode_calls += 1
        return chunk_bytes


def test_sharded_roundtrip_with_async_only_inner_codec() -> None:
    """A sharded array whose INNER codec chain contains an async-only codec
    round-trips under FusedCodecPipeline (full write, partial write, full read,
    partial read).

    Regression: the pipeline's top-level guard (evolve_from_array_spec ->
    sync_transform=None) only inspected the top-level chain. ShardingCodec
    structurally satisfies SupportsSyncCodec, so a sync transform was built and
    the sync fast path dove into ShardingCodec's sync shard paths, which raised
    TypeError from the inner ChunkTransform. The pipeline must instead decline
    the sync fast path and fall back to the async inner pipeline, like
    BatchedCodecPipeline.
    """
    _AsyncOnlyNoopCodec.encode_calls = 0
    _AsyncOnlyNoopCodec.decode_calls = 0

    with zarr_config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(16, 16),
            shards=(8, 8),
            chunks=(4, 4),
            dtype="int32",
            compressors=[_AsyncOnlyNoopCodec()],
            fill_value=-1,
        )
        assert isinstance(arr._async_array.codec_pipeline, FusedCodecPipeline)

        data = np.arange(256, dtype="int32").reshape(16, 16)
        arr[:] = data  # full write
        np.testing.assert_array_equal(arr[:], data)  # full read
        np.testing.assert_array_equal(arr[2:11, 3:14], data[2:11, 3:14])  # partial read

        arr[5:7, 5:13] = 0  # partial write (read-merge-write of existing shards)
        data[5:7, 5:13] = 0
        np.testing.assert_array_equal(arr[:], data)

    assert _AsyncOnlyNoopCodec.encode_calls > 0, "async-only inner codec never encoded"
    assert _AsyncOnlyNoopCodec.decode_calls > 0, "async-only inner codec never decoded"

    # The stored bytes are valid for the default pipeline too: read them back
    # under BatchedCodecPipeline (default codec_pipeline.path). Opening from
    # metadata needs the codec name in the registry.
    register_codec("test-async-only-noop", _AsyncOnlyNoopCodec)
    reread = zarr.open_array(store=store, mode="r")
    np.testing.assert_array_equal(reread[:], data)


# ---------------------------------------------------------------------------
# AsyncChunkTransform: the async per-chunk codec chain used on the async
# fallback path. It is the async mirror of ChunkTransform, so it must produce
# identical bytes/arrays — except for gzip's embedded 4-byte MTIME header
# field, which the gzip case's comparator deliberately ignores.
# The default (Fused, sync-store) path never uses it;
# these tests drive it directly over multi-codec chains so the aa/bb loops and
# the all-fill drop branch are exercised.
# ---------------------------------------------------------------------------


def _bytes_identical(a: bytes, b: bytes) -> bool:
    return a == b


# Each case pairs a codec chain with the expected relationship between the
# async and sync encoders' output: byte-identical, except for a chain
# containing gzip, whose embedded 4-byte MTIME header field varies with the
# encode time.
_ASYNC_SYNC_PARITY_CASES: list[Expect[tuple[Any, ...], Callable[[bytes, bytes], bool]]] = [
    Expect(
        input=(BytesCodec(),),
        output=_bytes_identical,
        id="bytes-only",
    ),
    Expect(
        input=(BytesCodec(), GzipCodec(level=1)),
        output=gzip_streams_equal_except_mtime,
        id="bb",
    ),
    Expect(
        input=(TransposeCodec(order=(1, 0)), BytesCodec()),
        output=_bytes_identical,
        id="aa",
    ),
    Expect(
        input=(TransposeCodec(order=(1, 0)), BytesCodec(), ZstdCodec(level=1)),
        output=_bytes_identical,
        id="aa+ab+bb",
    ),
]


@pytest.mark.parametrize("case", _ASYNC_SYNC_PARITY_CASES, ids=lambda c: c.id)
def test_async_chunk_transform_matches_sync(
    case: Expect[tuple[Any, ...], Callable[[bytes, bytes], bool]],
) -> None:
    """`AsyncChunkTransform.decode_chunk`/`encode_chunk` must round-trip and
    produce what the synchronous `ChunkTransform` produces, across
    array->array, array->bytes, and bytes->bytes codec combinations. Each
    case's expected output is a byte-comparison function: exact equality,
    except for gzip, whose embedded 4-byte MTIME header field is deliberately
    ignored.

    This is the async mirror of the codecs the default pipeline runs
    synchronously; a divergence here corrupts data only on the async fallback
    path (remote stores), which no end-to-end test of the default pipeline
    touches.
    """
    shape = (4, 4)
    spec = _make_spec(shape, Int32())
    evolved = evolve_codecs(case.input, spec)
    sync_t = ChunkTransform(codecs=evolved)
    async_t = AsyncChunkTransform(codecs=evolved)

    data = np.arange(16, dtype="int32").reshape(shape)
    value = CPUNDBuffer.from_numpy_array(data)

    sync_bytes = sync_t.encode_chunk(value, spec)
    async_bytes = asyncio.run(async_t.encode_chunk(value, spec))
    assert sync_bytes is not None
    assert async_bytes is not None
    assert case.output(async_bytes.to_bytes(), sync_bytes.to_bytes())

    sync_arr = sync_t.decode_chunk(async_bytes, spec)
    async_arr = asyncio.run(async_t.decode_chunk(async_bytes, spec))
    np.testing.assert_array_equal(async_arr.as_numpy_array(), sync_arr.as_numpy_array())
    np.testing.assert_array_equal(async_arr.as_numpy_array(), data)


def test_async_decode_encode_passes_through_none_chunks() -> None:
    """`FusedCodecPipeline.decode`/`encode` (the async batch entry points used
    on the fallback path) map a None chunk to None and leave real chunks
    untouched — pins the None-passthrough branch the default sync path skips."""
    spec = _make_spec((4,), Int32())
    pipeline = FusedCodecPipeline.from_codecs([BytesCodec()]).evolve_from_array_spec(spec)

    data = np.arange(4, dtype="int32")
    value = CPUNDBuffer.from_numpy_array(data)

    # encode a real chunk and a None chunk together
    encoded = list(asyncio.run(pipeline.encode([(value, spec), (None, spec)])))
    assert encoded[1] is None
    assert encoded[0] is not None

    # decode the real chunk and a None chunk together
    decoded = list(asyncio.run(pipeline.decode([(encoded[0], spec), (None, spec)])))
    assert decoded[1] is None
    assert decoded[0] is not None
    np.testing.assert_array_equal(decoded[0].as_numpy_array(), data)


# ---------------------------------------------------------------------------
# Graceful fallback for partial-mixin codecs without private sync-partial hooks
#
# The public partial-decode/encode contract (`ArrayBytesCodecPartialDecodeMixin`
# / `ArrayBytesCodecPartialEncodeMixin`) only requires the async
# `_decode_partial_single` / `_encode_partial_single`. The fused pipeline must
# route such codecs through its full-chunk sync path instead of asserting on
# the private `_decode_partial_sync` / `_encode_partial_sync` hooks. The double
# below is a minimal conforming implementer of that contract; it guards the
# public extension API, so it must not grow the private sync-partial methods.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PartialMixinCodec(
    ArrayBytesCodec, ArrayBytesCodecPartialDecodeMixin, ArrayBytesCodecPartialEncodeMixin
):
    """Serializer with sync whole-chunk methods plus ONLY async partial methods.

    This is the pre-fused public contract for partial-capable codecs: the
    mixins' `_decode_partial_single` / `_encode_partial_single`. It must not
    implement `_decode_partial_sync` / `_encode_partial_sync`.
    """

    inner: BytesCodec = field(default_factory=BytesCodec)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartialMixinCodec:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-partial-mixin"}

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> PartialMixinCodec:
        return replace(self, inner=self.inner.evolve_from_array_spec(array_spec))

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        return self.inner.compute_encoded_size(input_byte_length, chunk_spec)

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self.inner._decode_sync(chunk_bytes, chunk_spec)

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        return self.inner._encode_sync(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_bytes, chunk_spec)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        return self._encode_sync(chunk_array, chunk_spec)

    async def _decode_partial_single(
        self, byte_getter: Any, selection: Any, chunk_spec: ArraySpec
    ) -> NDBuffer | None:
        chunk_bytes = await byte_getter.get(prototype=chunk_spec.prototype)
        if chunk_bytes is None:
            return None
        return self._decode_sync(chunk_bytes, chunk_spec)[selection]

    async def _encode_partial_single(
        self, byte_setter: Any, chunk_array: NDBuffer, selection: Any, chunk_spec: ArraySpec
    ) -> None:
        existing = await byte_setter.get(prototype=chunk_spec.prototype)
        if existing is None:
            full = chunk_spec.prototype.nd_buffer.create(
                shape=chunk_spec.shape,
                dtype=chunk_spec.dtype.to_native_dtype(),
                fill_value=chunk_spec.fill_value,
            )
        else:
            full = self._decode_sync(existing, chunk_spec)
        full[selection] = chunk_array
        encoded = self._encode_sync(full, chunk_spec)
        assert encoded is not None
        await byte_setter.set(encoded)


register_codec("test-partial-mixin", PartialMixinCodec)

_FUSED = {"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}
_BATCHED = {"codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline"}


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("dtype", ["uint8", "float64"])
def test_partial_mixin_codec_async_partial_only_round_trip(dtype: str) -> None:
    """A serializer advertising the partial mixins with only async partial
    methods must round-trip under the fused pipeline: full write, full read,
    partial read, partial write, plus cross-pipeline parity with
    BatchedCodecPipeline."""
    data = np.arange(64, dtype=dtype).reshape(8, 8)

    with zarr_config.set(_FUSED):
        store = MemoryStore()
        arr = zarr.create_array(
            store,
            shape=(8, 8),
            chunks=(4, 4),
            dtype=dtype,
            serializer=PartialMixinCodec(),
            compressors=None,
            filters=None,
            fill_value=0,
        )

        pipeline = arr._async_array.codec_pipeline
        assert isinstance(pipeline, FusedCodecPipeline)
        assert pipeline.supports_partial_decode
        assert pipeline.supports_partial_encode
        assert pipeline.sync_transform is not None

        arr[:] = data
        np.testing.assert_array_equal(arr[:], data)
        np.testing.assert_array_equal(arr[1:5, 2:7], data[1:5, 2:7])

        expected = data.copy()
        expected[2:6, 1:3] = 7
        arr[2:6, 1:3] = expected[2:6, 1:3]
        np.testing.assert_array_equal(arr[:], expected)

    with zarr_config.set(_BATCHED):
        np.testing.assert_array_equal(zarr.open_array(store, mode="r")[:], expected)


# Sync-IO capability gating (`zarr.abc.store._store_supports_sync_io`)
#
# The fused read/write fast paths must engage iff the store advertises the
# FULL synchronous IO surface (get_sync + set_sync + delete_sync): write_sync
# needs get_sync for partial-chunk read-modify-write and delete_sync for
# all-fill chunk cleanup, so gating on any single protocol can crash
# mid-batch. Wrappers must forward the capability of the wrapped store.
# ---------------------------------------------------------------------------


class AsyncOnlyStore(Store):
    """Dict-backed store implementing only the async `Store` surface (no `*_sync`)."""

    def __init__(self) -> None:
        super().__init__(read_only=False)
        self._data: dict[str, Buffer] = {}

    def __eq__(self, other: object) -> bool:
        return other is self

    @property
    def supports_writes(self) -> bool:
        return True

    @property
    def supports_deletes(self) -> bool:
        return True

    @property
    def supports_listing(self) -> bool:
        return True

    async def get(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        try:
            value = self._data[key]
        except KeyError:
            return None
        start, stop = _normalize_byte_range_index(value, byte_range)
        return prototype.buffer.from_buffer(value[start:stop])

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        return [await self.get(key, prototype, byte_range) for key, byte_range in key_ranges]

    async def exists(self, key: str) -> bool:
        return key in self._data

    async def set(self, key: str, value: Buffer) -> None:
        self._check_writable()
        self._data[key] = value

    async def delete(self, key: str) -> None:
        self._check_writable()
        self._data.pop(key, None)

    async def list(self) -> AsyncIterator[str]:
        for key in list(self._data):
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        for key in list(self._data):
            if key.startswith(prefix):
                yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        seen: set[str] = set()
        for key in list(self._data):
            if key.startswith(prefix):
                head = key.removeprefix(prefix).split("/")[0]
                if head not in seen:
                    seen.add(head)
                    yield head


class SetOnlySyncStore(AsyncOnlyStore):
    """Implements `set_sync` but not `get_sync`/`delete_sync` (partial sync surface)."""

    def set_sync(self, key: str, value: Buffer) -> None:
        self._check_writable()
        self._data[key] = value


@pytest.mark.parametrize(
    ("store_factory", "expect_sync_path"),
    [
        (MemoryStore, True),
        (lambda: WrapperStore(MemoryStore()), True),
        (lambda: LatencyStore(MemoryStore()), True),
        (SetOnlySyncStore, False),
        (lambda: WrapperStore(AsyncOnlyStore()), False),
    ],
    ids=[
        "full-sync",
        "wrapper-of-sync",
        "latency-wrapper-of-sync",
        "set-sync-only",
        "wrapper-of-async-only",
    ],
)
def test_sync_io_capability_gates_fused_paths(
    store_factory: Callable[[], Store], expect_sync_path: bool
) -> None:
    """The fused pipeline takes the sync fast path iff the store satisfies
    `_store_supports_sync_io`,
    and every store round-trips correctly through full writes, partial
    (read-modify-write) writes, and all-fill (delete) writes — a store with a
    partial sync surface must get a clean async fallback, never a mid-batch
    error."""
    store = store_factory()
    assert _store_supports_sync_io(store) is expect_sync_path

    calls = {"read_sync": 0, "write_sync": 0}
    orig_read_sync = FusedCodecPipeline.read_sync
    orig_write_sync = FusedCodecPipeline.write_sync

    def spy_read_sync(self: FusedCodecPipeline, *args: Any, **kwargs: Any) -> Any:
        calls["read_sync"] += 1
        return orig_read_sync(self, *args, **kwargs)

    def spy_write_sync(self: FusedCodecPipeline, *args: Any, **kwargs: Any) -> Any:
        calls["write_sync"] += 1
        return orig_write_sync(self, *args, **kwargs)

    with zarr_config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = zarr.create_array(
            store=store,
            shape=(8,),
            chunks=(4,),
            dtype="uint8",
            compressors=None,
            fill_value=0,
        )
        assert isinstance(arr._async_array.codec_pipeline, FusedCodecPipeline)
        with (
            patch.object(FusedCodecPipeline, "read_sync", spy_read_sync),
            patch.object(FusedCodecPipeline, "write_sync", spy_write_sync),
        ):
            data = np.arange(8, dtype="uint8")
            arr[:] = data  # complete-chunk writes
            arr[:3] = 7  # partial write -> read-modify-write needs get
            data[:3] = 7
            np.testing.assert_array_equal(arr[:], data)
            arr[4:8] = 0  # all-fill chunk -> delete needed
            data[4:8] = 0
            np.testing.assert_array_equal(arr[:], data)

    if expect_sync_path:
        assert calls["write_sync"] > 0, "sync-capable store did not take the sync write path"
        assert calls["read_sync"] > 0, "sync-capable store did not take the sync read path"
    else:
        assert calls["write_sync"] == 0, "non-sync store took the sync write path"
        assert calls["read_sync"] == 0, "non-sync store took the sync read path"
