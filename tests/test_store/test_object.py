import io
import pickle
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, TypedDict

import pytest

obstore = pytest.importorskip("obstore")

from hypothesis.stateful import (
    run_state_machine_as_test,
)
from obstore.store import LocalStore, MemoryStore, S3Store

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import Buffer, cpu, default_buffer_prototype
from zarr.core.sync import _collect_aiterator
from zarr.storage import ObjectStore
from zarr.testing.stateful import ZarrHierarchyStateMachine
from zarr.testing.store import StoreTests


class _CallOnLoad:
    """Runs `callback` when it is unpickled."""

    callback: ClassVar[Callable[[], None]]

    def __reduce__(self) -> tuple[Callable[[], None], tuple[()]]:
        return _run_callback, ()


def _run_callback() -> None:
    _CallOnLoad.callback()


class _SlottedObjectStore(ObjectStore[LocalStore]):
    __slots__ = ("extra",)

    extra: int


class StoreKwargs(TypedDict):
    store: LocalStore
    read_only: bool


class TestObjectStore(StoreTests[ObjectStore[LocalStore], cpu.Buffer]):
    # store_cls is needed to do an isinstance check, so can't be a subscripted generic
    store_cls = ObjectStore  # type: ignore[assignment]
    buffer_cls = cpu.Buffer

    @pytest.fixture
    def store_kwargs(self, tmp_path: Path) -> StoreKwargs:
        store = LocalStore(prefix=tmp_path)
        return {"store": store, "read_only": False}

    @pytest.fixture
    def store(self, store_kwargs: StoreKwargs) -> ObjectStore[LocalStore]:
        return self.store_cls(**store_kwargs)

    async def get(self, store: ObjectStore[LocalStore], key: str) -> Buffer:
        assert isinstance(store.store, LocalStore)
        new_local_store = LocalStore(prefix=store.store.prefix)
        return self.buffer_cls.from_bytes(obstore.get(new_local_store, key).bytes())

    async def set(self, store: ObjectStore[LocalStore], key: str, value: Buffer) -> None:
        assert isinstance(store.store, LocalStore)
        new_local_store = LocalStore(prefix=store.store.prefix)
        obstore.put(new_local_store, key, value.to_bytes())

    def test_store_repr(self, store: ObjectStore[LocalStore]) -> None:
        from fnmatch import fnmatch

        pattern = "ObjectStore(object_store://LocalStore(*))"
        assert fnmatch(f"{store!r}", pattern)

    def test_store_supports_writes(self, store: ObjectStore[LocalStore]) -> None:
        assert store.supports_writes

    def test_store_supports_partial_writes(self, store: ObjectStore[LocalStore]) -> None:
        assert not store.supports_partial_writes

    def test_store_supports_listing(self, store: ObjectStore[LocalStore]) -> None:
        assert store.supports_listing

    def test_store_equal(self, store: ObjectStore[LocalStore]) -> None:
        """Test store equality"""
        # Test equality against a different instance type
        assert store != 0
        # Test equality against a different store type
        new_memory_store = ObjectStore(MemoryStore())
        assert store != new_memory_store
        # Test equality against a read only store
        assert isinstance(store.store, LocalStore)
        new_local_store = ObjectStore(LocalStore(prefix=store.store.prefix), read_only=True)
        assert store != new_local_store
        # Test two memory stores cannot be equal
        second_memory_store = ObjectStore(MemoryStore())
        assert new_memory_store != second_memory_store

    @pytest.mark.parametrize(
        "byte_range",
        [None, RangeByteRequest(1, 3), OffsetByteRequest(1), SuffixByteRequest(3)],
    )
    async def test_get_partial_values_missing_key(
        self, store: ObjectStore[LocalStore], byte_range: ByteRequest | None
    ) -> None:
        """A missing key reads as None and does not affect the other requests."""
        await store.set("a", self.buffer_cls.from_bytes(b"0123"))
        first, missing, last = await store.get_partial_values(
            default_buffer_prototype(),
            [("a", byte_range), ("missing", byte_range), ("a", None)],
        )
        expected = await store.get("a", default_buffer_prototype(), byte_range)
        assert expected is not None
        assert first is not None
        assert first.to_bytes() == expected.to_bytes()
        assert missing is None
        assert last is not None
        assert last.to_bytes() == b"0123"

    def test_pickle_uses_outer_unpickler(self, store: ObjectStore[LocalStore]) -> None:
        """Test that a restricted unpickler sees every class that is loaded, see GHSA-2q52."""
        seen = []

        class Unpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                seen.append(f"{module}.{name}")
                return super().find_class(module, name)

        assert Unpickler(io.BytesIO(pickle.dumps(store))).load() == store
        assert "obstore.store.LocalStore" in seen

    def test_unpickle_nested_pickle_raises(self, store: ObjectStore[LocalStore]) -> None:
        """Test that the nested pickle of earlier versions is refused and not loaded."""
        loaded = []
        nested = pickle.dumps(_CallOnLoad())
        _CallOnLoad.callback = lambda: loaded.append(True)
        new = object.__new__(ObjectStore)
        with pytest.raises(TypeError, match="pickled by an earlier version of Zarr-Python"):
            new.__setstate__({**store.__dict__, "store": nested})
        assert loaded == []

    def test_pickle_subclass_with_slots(self, tmp_path: Path) -> None:
        """Test that a subclass with __slots__, whose state is a tuple, can be pickled."""
        store = _SlottedObjectStore(LocalStore(prefix=tmp_path), read_only=True)
        store.extra = 1
        assert isinstance(store.__getstate__(), tuple)
        new = pickle.loads(pickle.dumps(store))
        assert new == store
        assert new.extra == 1

    def test_unpickle_slots_cannot_replace_store(self, store: ObjectStore[LocalStore]) -> None:
        """Test that the slots of a tuple state can't replace the obstore instance that was checked."""
        new = object.__new__(ObjectStore)
        new.__setstate__((store.__dict__, {"store": b"nested"}))
        assert new == store

    @pytest.mark.parametrize("value", [True, None, "path/to/store", {}])
    def test_unpickle_wrong_store_type_raises(
        self, store: ObjectStore[LocalStore], value: object
    ) -> None:
        """Test that unpickling applies the same check to the obstore instance as __init__."""
        new = object.__new__(ObjectStore)
        with pytest.raises(TypeError, match="expected an obstore store instance"):
            new.__setstate__({**store.__dict__, "store": value})
        assert new.__dict__ == {}

    @pytest.mark.parametrize(
        "state", [{}, {"_read_only": False}, None, True, ({}, {}), ({"store": None}, None)]
    )
    def test_unpickle_invalid_state_raises(self, state: Any) -> None:
        """Test that a state that is not a dict, or that has no store, is refused."""
        new = object.__new__(ObjectStore)
        with pytest.raises(TypeError, match="must be a dict with a 'store' key"):
            new.__setstate__(state)
        assert new.__dict__ == {}

    def test_store_init_raises(self) -> None:
        """Test __init__ raises appropriate error for improper store type"""
        with pytest.raises(TypeError):
            ObjectStore("path/to/store")  # type: ignore[type-var]

    async def test_store_getsize(self, store: ObjectStore[LocalStore]) -> None:
        buf = cpu.Buffer.from_bytes(b"\x01\x02\x03\x04")
        await self.set(store, "key", buf)
        size = await store.getsize("key")
        assert size == len(buf)

    async def test_store_getsize_prefix(self, store: ObjectStore[LocalStore]) -> None:
        buf = cpu.Buffer.from_bytes(b"\x01\x02\x03\x04")
        await self.set(store, "c/key1/0", buf)
        await self.set(store, "c/key2/0", buf)
        size = await store.getsize_prefix("c/key1")
        assert size == len(buf)
        total_size = await store.getsize_prefix("c")
        assert total_size == len(buf) * 2


@pytest.mark.filterwarnings(
    re.escape("ignore:datetime.datetime.utcnow() is deprecated:DeprecationWarning")
)
async def test_list_dir_ignores_s3_prefix_marker(moto_server: str) -> None:
    """Ensure obstore's exact-prefix S3 directory marker is not listed as a child."""
    boto3 = pytest.importorskip("boto3")
    bucket = "object-store-prefix-marker"
    client = boto3.client(
        "s3",
        endpoint_url=moto_server,
        region_name="us-east-1",
        aws_access_key_id="x",
        aws_secret_access_key="x",
    )
    client.create_bucket(Bucket=bucket)
    client.put_object(Bucket=bucket, Key="g/", Body=b"")

    store = ObjectStore(
        S3Store(
            bucket=bucket,
            endpoint=moto_server,
            region="us-east-1",
            access_key_id="x",
            secret_access_key="x",
            client_options={"allow_http": True},
            virtual_hosted_style_request=False,
        )
    )

    assert await _collect_aiterator(store.list_dir("g")) == ()
    assert await _collect_aiterator(store.list_dir("g/")) == ()


@pytest.mark.slow_hypothesis
def test_zarr_hierarchy() -> None:
    sync_store = ObjectStore(MemoryStore())

    def mk_test_instance_sync() -> ZarrHierarchyStateMachine:
        return ZarrHierarchyStateMachine(sync_store)

    run_state_machine_as_test(mk_test_instance_sync)  # type: ignore[arg-type]
