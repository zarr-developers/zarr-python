import asyncio
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import zarr.api.asynchronous
import zarr.core
import zarr.core.attributes
import zarr.storage
from tests.conftest import deep_nan_equal
from zarr.core.buffer import Buffer
from zarr.core.common import ZarrFormat

if TYPE_CHECKING:
    from zarr.types import AnyArray, AnyAsyncArray


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "data", [{"inf": np.inf, "-inf": -np.inf, "nan": np.nan}, {"a": 3, "c": 4}]
)
def test_put(data: dict[str, Any], zarr_format: ZarrFormat) -> None:
    store = zarr.storage.MemoryStore()
    attrs = zarr.core.attributes.Attributes(zarr.Group.from_store(store, zarr_format=zarr_format))
    attrs.put(data)
    expected = json.loads(json.dumps(data, allow_nan=True))
    assert deep_nan_equal(dict(attrs), expected)


def test_asdict() -> None:
    store = zarr.storage.MemoryStore()
    attrs = zarr.core.attributes.Attributes(
        zarr.Group.from_store(store, attributes={"a": 1, "b": 2})
    )
    result = attrs.asdict()
    assert result == {"a": 1, "b": 2}


def test_update_attributes_preserves_existing() -> None:
    """
    Test that `update_attributes` only updates the specified attributes
    and preserves existing ones.
    """
    store = zarr.storage.MemoryStore()
    z = zarr.create(10, store=store, overwrite=True)
    z.attrs["a"] = []
    z.attrs["b"] = 3
    assert dict(z.attrs) == {"a": [], "b": 3}

    z.update_attributes({"a": [3, 4], "c": 4})
    assert dict(z.attrs) == {"a": [3, 4], "b": 3, "c": 4}


class _FailingMetadataStore(zarr.storage.MemoryStore):
    """A memory store whose next metadata write can be held back and then made to fail."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        if self.fail_next and key.endswith("zarr.json"):
            self.fail_next = False
            self.started.set()
            await self.release.wait()
            raise OSError("write failed")
        await super().set(key, value, byte_range)


async def test_failed_update_keeps_concurrent_update() -> None:
    """
    When one attribute update fails in the store, an update that succeeded while the first was
    in progress is kept, both on the array and in the metadata written by the next update.
    """
    store = _FailingMetadataStore()
    z = await zarr.api.asynchronous.create_array(store, shape=(1,), dtype="uint8")

    store.fail_next = True
    failing = asyncio.create_task(z.update_attributes({"failed": 1}))
    await asyncio.wait_for(store.started.wait(), timeout=30)
    succeeding = asyncio.create_task(z.update_attributes({"succeeded": 2}))
    # Let the second update finish first if it can. If updates to one array take turns, it cannot
    # finish until the first one fails, so do not wait for it indefinitely.
    await asyncio.wait({succeeding}, timeout=1)
    store.release.set()
    with pytest.raises(OSError, match="write failed"):
        await failing
    await succeeding
    assert z.attrs["succeeded"] == 2

    await z.update_attributes({"later": 3})
    reopened = await zarr.api.asynchronous.open_array(store=store, mode="r+")
    assert reopened.attrs["succeeded"] == 2
    assert reopened.attrs["later"] == 3


def test_update_empty_attributes() -> None:
    """
    Ensure updating when initial attributes are empty works.
    """
    store = zarr.storage.MemoryStore()
    z = zarr.create(10, store=store, overwrite=True)
    assert dict(z.attrs) == {}
    z.update_attributes({"a": [3, 4], "c": 4})
    assert dict(z.attrs) == {"a": [3, 4], "c": 4}


def test_update_no_changes() -> None:
    """
    Ensure updating when no new or modified attributes does not alter existing ones.
    """
    store = zarr.storage.MemoryStore()
    z = zarr.create(10, store=store, overwrite=True)
    z.attrs["a"] = []
    z.attrs["b"] = 3

    z.update_attributes({})
    assert dict(z.attrs) == {"a": [], "b": 3}


@pytest.mark.parametrize("group", [True, False])
def test_del_works(group: bool) -> None:
    store = zarr.storage.MemoryStore()
    z: zarr.Group | AnyArray
    if group:
        z = zarr.create_group(store)
    else:
        z = zarr.create_array(store=store, shape=10, dtype=int)
    assert dict(z.attrs) == {}
    z.update_attributes({"a": [3, 4], "c": 4})
    del z.attrs["a"]
    assert dict(z.attrs) == {"c": 4}

    z2: zarr.Group | AnyArray
    if group:
        z2 = zarr.open_group(store)
    else:
        z2 = zarr.open_array(store)
    assert dict(z2.attrs) == {"c": 4}


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("node", ["group", "array"])
async def test_async_attributes(zarr_format: ZarrFormat, node: str) -> None:
    store = zarr.storage.MemoryStore()
    obj: zarr.AsyncGroup | AnyAsyncArray
    if node == "group":
        obj = await zarr.api.asynchronous.create_group(
            store=store, zarr_format=zarr_format, attributes={"a": 1, "b": 2}
        )
    else:
        obj = await zarr.api.asynchronous.create_array(
            store=store,
            shape=(2,),
            dtype="int32",
            zarr_format=zarr_format,
            attributes={"a": 1, "b": 2},
        )

    attrs = obj.attrs
    assert isinstance(attrs, zarr.core.attributes.AsyncAttributes)
    assert attrs == {"a": 1, "b": 2}
    assert attrs.asdict() == {"a": 1, "b": 2}
    assert attrs["a"] == 1
    assert list(attrs) == ["a", "b"]
    assert len(attrs) == 2
    assert await attrs.getitem("b") == 2

    with pytest.raises(TypeError):
        attrs["c"] = 3  # type: ignore[index]

    await attrs.setitem("c", 3)
    assert attrs == {"a": 1, "b": 2, "c": 3}

    await attrs.delitem("a")
    assert attrs == {"b": 2, "c": 3}
    with pytest.raises(KeyError):
        await attrs.delitem("missing")
    assert attrs == {"b": 2, "c": 3}

    await attrs.put({"x": 10})
    assert attrs == {"x": 10}

    reopened: zarr.AsyncGroup | AnyAsyncArray
    if node == "group":
        reopened = await zarr.api.asynchronous.open_group(store=store, mode="r")
    else:
        reopened = await zarr.api.asynchronous.open_array(store=store, mode="r")
    assert reopened.attrs == {"x": 10}
