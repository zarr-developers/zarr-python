"""Regression tests for explicit CacheStore persistent-state recovery (issue #4282)."""

import asyncio
from pathlib import Path

import pytest

from zarr.abc.store import RangeByteRequest
from zarr.core.buffer.core import default_buffer_prototype
from zarr.core.buffer.cpu import Buffer as CPUBuffer
from zarr.experimental.cache_store import CacheState, CacheStore
from zarr.storage import LocalStore, MemoryStore


def _buffer(data: bytes) -> CPUBuffer:
    return CPUBuffer.from_bytes(data)


async def _disk_bytes(store: LocalStore) -> int:
    return sum([await store.getsize(key) async for key in store.list()])


class TestPersistentCacheRecovery:
    async def test_reopen_accounts_for_old_entries_and_enforces_budget(
        self, tmp_path: Path
    ) -> None:
        source = MemoryStore()
        for i in range(6):
            await source.set(f"c/{i}", _buffer(bytes([i]) * 8))
        path = tmp_path / "cache"
        initial = CacheStore(source, cache_store=LocalStore(path), max_size=24)
        proto = default_buffer_prototype()
        for i in range(3):
            assert await initial.get(f"c/{i}", proto) is not None
        assert await _disk_bytes(LocalStore(path)) == 24

        backend = LocalStore(path)
        state = await CacheState.from_store(backend, max_size=24)
        reopened = CacheStore(source, cache_store=backend, max_size=24, cache_state=state)
        assert reopened.cache_info()["current_size"] == 24
        assert reopened.cache_info()["cached_keys"] == 3
        for i in range(3, 6):
            assert await reopened.get(f"c/{i}", proto) is not None

        assert await _disk_bytes(backend) == 24
        assert reopened.cache_info()["current_size"] == await _disk_bytes(backend)
        assert reopened.cache_stats()["evictions"] == 3

    async def test_recovered_entry_updates_lru_on_hit(self, tmp_path: Path) -> None:
        source = MemoryStore()
        backend = LocalStore(tmp_path / "cache")
        for key in ("a", "b"):
            await source.set(key, _buffer(key.encode() * 5))
            await backend.set(key, _buffer(key.encode() * 5))
        state = await CacheState.from_store(backend)
        first = next(iter(state.cache_order))
        cached = CacheStore(source, cache_store=backend, cache_state=state)
        assert await cached.get(first, default_buffer_prototype()) is not None
        assert next(reversed(state.cache_order)) == first

    async def test_preexisting_over_budget_cache_is_trimmed(self, tmp_path: Path) -> None:
        backend = LocalStore(tmp_path / "cache")
        for i in range(4):
            await backend.set(str(i), _buffer(b"x" * 10))
        state = await CacheState.from_store(backend, max_size=20)
        assert state.current_size == 20
        assert len(state.cache_order) == 2
        assert state.evictions == 2
        assert await _disk_bytes(backend) == 20

    async def test_unknown_age_revalidates_inherited_entry(self, tmp_path: Path) -> None:
        source = MemoryStore()
        backend = LocalStore(tmp_path / "cache")
        await source.set("key", _buffer(b"new"))
        await backend.set("key", _buffer(b"old"))
        state = await CacheState.from_store(backend)
        cached = CacheStore(source, cache_store=backend, cache_state=state, max_age_seconds=60)
        result = await cached.get("key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"new"
        cached_value = await backend.get("key", default_buffer_prototype())
        assert cached_value is not None
        assert cached_value.to_bytes() == b"new"
        assert cached.cache_info()["current_size"] == 3

    async def test_missing_source_removes_recovered_entry(self) -> None:
        source = MemoryStore()
        backend = MemoryStore()
        await backend.set("gone", _buffer(b"orphan"))
        state = await CacheState.from_store(backend)
        cached = CacheStore(source, cache_store=backend, cache_state=state, max_age_seconds=60)
        assert await cached.get("gone", default_buffer_prototype()) is None
        assert not await backend.exists("gone")
        assert cached.cache_info()["current_size"] == 0
        assert cached.cache_info()["cached_keys"] == 0

    async def test_access_reorder_tolerates_concurrent_removal(self) -> None:
        cached = CacheStore(MemoryStore(), cache_store=MemoryStore())
        await cached.set("gone", _buffer(b"value"))
        async with cached._state.lock:
            # The access waits for the lock while another task removes the key.
            task = asyncio.create_task(cached._update_access_order("gone"))
            await asyncio.sleep(0)
            cached._remove_from_tracking("gone")
        await task
        assert "gone" not in cached._state.cache_order

    async def test_replacement_does_not_evict_itself(self) -> None:
        backend = MemoryStore()
        cached = CacheStore(MemoryStore(), cache_store=backend, max_size=10)
        await cached.set("a", _buffer(b"aaaa"))
        await cached.set("b", _buffer(b"bbbbbb"))
        await cached.set("a", _buffer(b"AAAAAAAA"))
        assert await backend.exists("a")
        assert not await backend.exists("b")
        assert cached.cache_info()["current_size"] == 8

    async def test_delete_releases_accounted_bytes(self) -> None:
        cached = CacheStore(MemoryStore(), cache_store=MemoryStore(), max_size=20)
        await cached.set("key", _buffer(b"abcde"))
        await cached.delete("key")
        assert cached.cache_info()["current_size"] == 0
        assert cached.cache_info()["cached_keys"] == 0

    async def test_oversized_values_are_not_cached(self) -> None:
        source = MemoryStore()
        backend = MemoryStore()
        cached = CacheStore(source, cache_store=backend, max_size=5)
        await cached.set("written", _buffer(b"123456"))
        assert not await backend.exists("written")
        await source.set("read", _buffer(b"1234567"))
        assert await cached.get("read", default_buffer_prototype()) is not None
        assert not await backend.exists("read")
        assert cached.cache_info()["current_size"] == 0

    async def test_read_only_wrapper_shares_state(self) -> None:
        cached = CacheStore(MemoryStore(), cache_store=MemoryStore())
        reader = cached.with_read_only(True)
        assert reader._state is cached._state

    async def test_recovery_rejects_stores_without_listing(self) -> None:
        from unittest.mock import MagicMock

        store = MagicMock()
        store.supports_listing = False
        with pytest.raises(ValueError, match="supporting listing"):
            await CacheState.from_store(store)

    async def test_recovery_skips_file_removed_during_scan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = LocalStore(tmp_path / "cache")
        await backend.set("gone", _buffer(b"123"))
        await backend.set("kept", _buffer(b"12345"))
        getsize = backend.getsize

        async def getsize_after_removal(key: str) -> int:
            if key == "gone":
                await backend.delete(key)
            return await getsize(key)

        monkeypatch.setattr(backend, "getsize", getsize_after_removal)
        state = await CacheState.from_store(backend, max_size=10)

        assert list(state.cache_order) == ["kept"]
        assert state.key_sizes == {"kept": 5}
        assert state.current_size == 5

    async def test_range_entries_share_recovered_size_budget(self) -> None:
        source = MemoryStore()
        backend = MemoryStore()
        await source.set("key", _buffer(b"abcdefgh"))
        await source.set("other", _buffer(b"1234"))
        await backend.set("other", _buffer(b"1234"))
        state = await CacheState.from_store(backend, max_size=6)
        cached = CacheStore(source, cache_store=backend, max_size=6, cache_state=state)
        proto = default_buffer_prototype()
        first = RangeByteRequest(0, 3)
        second = RangeByteRequest(3, 6)
        third = RangeByteRequest(0, 6)

        assert await cached.get("key", proto, first) is not None
        assert not await backend.exists("other")
        assert cached.cache_info()["current_size"] == 3

        assert await cached.get("key", proto, second) is not None
        assert cached.cache_info()["current_size"] == 6

        # A larger range must evict both older ranges of the same key.
        result = await cached.get("key", proto, third)
        assert result is not None
        assert result.to_bytes() == b"abcdef"
        assert list(state.range_cache["key"]) == [third]
        assert list(state.cache_order) == [("key", third)]
        assert cached.cache_info()["current_size"] == 6

    async def test_oversized_range_is_not_tracked(self) -> None:
        source = MemoryStore()
        backend = MemoryStore()
        await source.set("key", _buffer(b"abcdef"))
        cached = CacheStore(source, cache_store=backend, max_size=3)
        proto = default_buffer_prototype()

        result = await cached.get("key", proto, RangeByteRequest(0, 6))
        assert result is not None
        assert result.to_bytes() == b"abcdef"
        assert cached.cache_info()["current_size"] == 0
        assert cached.cache_info()["cached_keys"] == 0
        assert not cached._state.range_cache

    async def test_expired_range_is_removed_when_source_disappears(self) -> None:
        source = MemoryStore()
        cached = CacheStore(source, cache_store=MemoryStore(), max_age_seconds=0)
        await source.set("key", _buffer(b"abcdef"))
        proto = default_buffer_prototype()
        first = RangeByteRequest(0, 3)
        second = RangeByteRequest(3, 6)

        assert await cached.get("key", proto, first) is not None
        assert await cached.get("key", proto, second) is not None
        assert cached.cache_info()["current_size"] == 6

        await source.delete("key")
        assert await cached.get("key", proto, first) is None
        assert cached.cache_info()["current_size"] == 3
        assert list(cached._state.range_cache["key"]) == [second]
        assert await cached.get("key", proto, second) is None
        assert cached.cache_info()["current_size"] == 0
        assert not cached._state.range_cache

    def test_cache_wrapper_cannot_rebind_to_another_store(self) -> None:
        cached = CacheStore(MemoryStore(), cache_store=MemoryStore())
        with pytest.raises(NotImplementedError, match="does not support this operation"):
            cached._with_store(MemoryStore())

    async def test_eviction_removes_last_range_for_key(self) -> None:
        source = MemoryStore()
        backend = MemoryStore()
        cached = CacheStore(source, cache_store=backend, max_size=3)
        proto = default_buffer_prototype()
        await source.set("key", _buffer(b"abcdef"))
        await source.set("other", _buffer(b"xyz"))

        byte_range = RangeByteRequest(0, 3)
        assert await cached.get("key", proto, byte_range) is not None
        assert cached.cache_info()["current_size"] == 3
        assert "key" in cached._state.range_cache

        result = await cached.get("other", proto)
        assert result is not None
        assert result.to_bytes() == b"xyz"
        assert "key" not in cached._state.range_cache
        assert list(cached._state.cache_order) == ["other"]
        assert cached.cache_info()["current_size"] == 3
        assert cached.cache_stats()["evictions"] == 1
        assert await backend.exists("other")

    async def test_oversized_range_preserves_other_cached_ranges(self) -> None:
        source = MemoryStore()
        cached = CacheStore(source, cache_store=MemoryStore(), max_size=3)
        await source.set("key", _buffer(b"abcdef"))
        proto = default_buffer_prototype()
        small = RangeByteRequest(0, 3)
        large = RangeByteRequest(0, 6)

        assert await cached.get("key", proto, small) is not None
        result = await cached.get("key", proto, large)
        assert result is not None
        assert result.to_bytes() == b"abcdef"
        assert list(cached._state.range_cache["key"]) == [small]
        assert list(cached._state.cache_order) == [("key", small)]
        assert cached.cache_info()["current_size"] == 3
        assert cached.cache_stats()["evictions"] == 0
