"""Name-only traversal must not require array codec implementations."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

import zarr
from zarr import AsyncArray, Group
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.errors import MetadataValidationError, UnknownCodecError, ZarrUserWarning
from zarr.storage import LocalStore, MemoryStore

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from zarr.core.buffer import Buffer
    from zarr.core.common import ZarrFormat


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("path", ["", "nested/group"])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
async def test_keys_without_codec(
    tmp_path: Path,
    zarr_format: ZarrFormat,
    path: str,
    local: bool,
    asynchronous: bool,
    method: str,
) -> None:
    store = LocalStore(tmp_path) if local else MemoryStore()
    group = await zarr.api.asynchronous.create_group(
        store=store, path=path, zarr_format=zarr_format
    )
    readable = await group.create_array("readable", data=np.array([7], dtype="i4"))
    await group.create_array("plugin_array", shape=(1,), dtype="i4")
    subgroup = await group.create_group("subgroup")
    await subgroup.create_array("nested_array", shape=(1,), dtype="i4")
    key = "plugin_array/" + (".zarray" if zarr_format == 2 else "zarr.json")
    metadata_path = group.store_path / key
    buffer = await metadata_path.get()
    assert buffer is not None
    metadata = json.loads(buffer.to_bytes())
    if zarr_format == 2:
        metadata["compressor"] = {"id": "example.uninstalled"}
    else:
        metadata["codecs"].append({"name": "example.uninstalled", "configuration": {}})
    await metadata_path.set(
        default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode())
    )

    np.testing.assert_array_equal(await readable.getitem(slice(None)), [7])
    expected = {
        "keys": ["plugin_array", "readable", "subgroup"],
        "array_keys": ["plugin_array", "readable"],
        "group_keys": ["subgroup"],
    }[method]
    if asynchronous:
        result = [key async for key in getattr(group, method)()]
    else:
        result = list(getattr(Group(group), method)())
    assert sorted(result) == expected
    assert await group.nmembers() == 3
    assert len(Group(group)) == 3
    assert sorted(Group(group)) == ["plugin_array", "readable", "subgroup"]
    with pytest.raises(UnknownCodecError, match="example.uninstalled"):
        await group.getitem("plugin_array")
    with pytest.raises(UnknownCodecError, match="example.uninstalled"):
        [item async for item in group.arrays()]


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
def test_keys_consolidated_without_array_construction(zarr_format: ZarrFormat, method: str) -> None:
    group = zarr.group(zarr_format=zarr_format)
    group.create_array("array", shape=(1,), dtype="i4")
    group.create_group("group").create_array("nested", shape=(1,), dtype="i4")
    with pytest.warns(ZarrUserWarning) if zarr_format == 3 else contextlib.nullcontext():
        consolidated = zarr.consolidate_metadata(group.store)
    # The consolidated view must remain authoritative, even if storage has changed.
    group.create_array("unconsolidated", shape=(1,), dtype="i4")
    with (
        patch.object(AsyncArray, "__init__", side_effect=AssertionError("opened an array")),
        patch.object(type(group.store), "supports_listing", False),
        patch.object(group.store, "get", side_effect=AssertionError("read from storage")),
        patch.object(group.store, "list_dir", side_effect=AssertionError("listed storage")),
    ):
        assert (
            sorted(getattr(consolidated, method)())
            == {
                "keys": ["array", "group"],
                "array_keys": ["array"],
                "group_keys": ["group"],
            }[method]
        )


@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
@pytest.mark.parametrize(
    "metadata", [b"not json", b'{"zarr_format":3}', b'{"zarr_format":3,"node_type":"invalid"}']
)
def test_keys_invalid_node_metadata(method: str, metadata: bytes) -> None:
    group = zarr.group()
    sync(
        (group.store_path / "broken/zarr.json").set(
            default_buffer_prototype().buffer.from_bytes(metadata)
        )
    )
    with pytest.raises((ValueError, MetadataValidationError)):
        list(getattr(group, method)())


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
def test_keys_skip_non_nodes(zarr_format: ZarrFormat, method: str) -> None:
    group = zarr.group(zarr_format=zarr_format)
    sync((group.store_path / "extra").set(default_buffer_prototype().buffer.from_bytes(b"extra")))
    with pytest.warns(ZarrUserWarning, match="Object at extra is not recognized"):
        assert list(getattr(group, method)()) == []


@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
async def test_keys_concurrency_and_store_errors(method: str) -> None:
    group = await zarr.api.asynchronous.create_group(store=MemoryStore())
    for i in range(5):
        await group.create_array(str(i), shape=(1,), dtype="i4")
    original_get = group.store.get
    active = peak = 0

    async def get(*args: Any, **kwargs: Any) -> Buffer | None:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.01)
            return await original_get(*args, **kwargs)
        finally:
            active -= 1

    with zarr.config.set({"async.concurrency": 2}), patch.object(group.store, "get", get):
        [key async for key in getattr(group, method)()]
    assert peak == 2
    with patch.object(group.store, "get", side_effect=OSError("storage unavailable")):
        with pytest.raises(OSError, match="storage unavailable"):
            [key async for key in getattr(group, method)()]


@pytest.mark.parametrize("method", ["keys", "array_keys", "group_keys"])
def test_keys_without_listing(method: str) -> None:
    group = zarr.group()
    with patch.object(type(group.store), "supports_listing", False):
        with pytest.raises(ValueError, match="does not support listing"):
            list(getattr(group, method)())


@pytest.mark.parametrize(
    ("zarr_format", "filename", "metadata"),
    [
        (2, ".zarray", b"not json"),
        (2, ".zgroup", b"not json"),
        (2, ".zarray", b'{"zarr_format":3}'),
        (2, ".zgroup", b'{"zarr_format":3}'),
        (3, "zarr.json", b'{"zarr_format":2,"node_type":"array"}'),
    ],
)
def test_keys_invalid_format(zarr_format: ZarrFormat, filename: str, metadata: bytes) -> None:
    group = zarr.group(zarr_format=zarr_format)
    sync(
        (group.store_path / f"broken/{filename}").set(
            default_buffer_prototype().buffer.from_bytes(metadata)
        )
    )
    with pytest.raises((ValueError, MetadataValidationError)):
        list(group.keys())


async def _rewrite_array_metadata(
    group: zarr.AsyncGroup, name: str, zarr_format: ZarrFormat, **changes: Any
) -> None:
    metadata_path = group.store_path / name / (".zarray" if zarr_format == 2 else "zarr.json")
    buffer = await metadata_path.get()
    assert buffer is not None
    metadata = json.loads(buffer.to_bytes()) | changes
    await metadata_path.set(
        default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode())
    )


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("uninstalled_codec", [False, True])
@pytest.mark.parametrize("method", ["keys", "array_keys"])
@pytest.mark.parametrize(
    "changes",
    [{"shape": [-1]}, {"shape": "invalid"}, {"fill_value": "not a number"}],
    ids=["negative-shape", "string-shape", "bad-fill-value"],
)
async def test_keys_reject_malformed_array_metadata(
    zarr_format: ZarrFormat, uninstalled_codec: bool, method: str, changes: dict[str, Any]
) -> None:
    """Listing rejects an array document that opening the array rejects, whether or not
    its codecs are installed."""
    group = await zarr.api.asynchronous.create_group(store=MemoryStore(), zarr_format=zarr_format)
    await group.create_array("broken", shape=(1,), dtype="i4")
    if uninstalled_codec:
        if zarr_format == 2:
            changes = changes | {"compressor": {"id": "example.uninstalled"}}
        else:
            changes = changes | {"codecs": [{"name": "example.uninstalled"}]}
    await _rewrite_array_metadata(group, "broken", zarr_format, **changes)
    with pytest.raises((ValueError, TypeError, MetadataValidationError)):
        [key async for key in getattr(group, method)()]


@pytest.mark.parametrize(
    ("zarr_format", "changes"),
    [
        (3, {"codecs": "invalid"}),
        (3, {"codecs": [{"configuration": {}}]}),
        (2, {"compressor": "invalid"}),
        (2, {"filters": {"id": "example.uninstalled"}}),
    ],
    ids=["v3-codecs-string", "v3-codec-without-name", "v2-compressor-string", "v2-filters-object"],
)
async def test_keys_reject_malformed_codecs(
    zarr_format: ZarrFormat, changes: dict[str, Any]
) -> None:
    group = await zarr.api.asynchronous.create_group(store=MemoryStore(), zarr_format=zarr_format)
    await group.create_array("broken", shape=(1,), dtype="i4")
    await _rewrite_array_metadata(group, "broken", zarr_format, **changes)
    with pytest.raises((ValueError, TypeError, MetadataValidationError)):
        [key async for key in group.array_keys()]


async def test_keys_v2_object_dtype_with_uninstalled_compressor() -> None:
    """Setting an unavailable compressor aside keeps the filters that define an object dtype."""
    group = await zarr.api.asynchronous.create_group(store=MemoryStore(), zarr_format=2)
    await group.create_array("strings", shape=(1,), dtype=str)
    await _rewrite_array_metadata(group, "strings", 2, compressor={"id": "example.uninstalled"})
    assert [key async for key in group.array_keys()] == ["strings"]


@pytest.mark.parametrize("method", ["keys", "array_keys"])
async def test_keys_yield_before_slow_sibling(method: str) -> None:
    group = await zarr.api.asynchronous.create_group(store=MemoryStore())
    await group.create_array("fast", shape=(1,), dtype="i4")
    await group.create_array("slow", shape=(1,), dtype="i4")
    original_get = group.store.get
    release_slow = asyncio.Event()

    async def get(key: str, *args: Any, **kwargs: Any) -> Buffer | None:
        if key.startswith("slow/"):
            await release_slow.wait()
        return await original_get(key, *args, **kwargs)

    with patch.object(group.store, "get", get):
        names = aiter(getattr(group, method)())
        assert await asyncio.wait_for(anext(names), timeout=5) == "fast"
        release_slow.set()
        assert [key async for key in names] == ["slow"]
