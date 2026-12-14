"""Parts of `storage._common` and the buffer registry that zarr tests through arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import fsspec
import pytest

from zarr_storage.legacy import FsspecStore, MemoryStore, StorePath
from zarr_storage.legacy.core.buffer import cpu, default_buffer_prototype
from zarr_storage.legacy.core.config import config
from zarr_storage.legacy.errors import ContainsArrayError, ContainsGroupError
from zarr_storage.legacy.registry import get_buffer_class, get_ndbuffer_class
from zarr_storage.legacy.storage._common import ensure_no_existing_node, make_store, make_store_path

if TYPE_CHECKING:
    from pathlib import Path

VALUE = cpu.Buffer.from_bytes(b"{}")


async def test_fsmap_becomes_an_fsspec_store(tmp_path: Path) -> None:
    (tmp_path / "k").write_bytes(b"value")
    mapping = fsspec.get_mapper(f"file://{tmp_path}", asynchronous=True)
    store = await make_store(mapping)
    assert isinstance(store, FsspecStore)
    value = await store.get("k", default_buffer_prototype())
    assert value is not None
    assert value.to_bytes() == b"value"


async def test_fsmap_with_storage_options_raises(tmp_path: Path) -> None:
    mapping = fsspec.get_mapper(f"file://{tmp_path}", asynchronous=True)
    with pytest.raises(TypeError, match="storage_options"):
        await make_store_path(mapping, storage_options={"a": 1})


async def test_fsmap_with_a_path_raises(tmp_path: Path) -> None:
    mapping = fsspec.get_mapper(f"file://{tmp_path}", asynchronous=True)
    with pytest.raises(ValueError, match="'path' was provided"):
        await make_store_path(mapping, path="a")


async def test_open_w_minus_refuses_existing_data() -> None:
    store = MemoryStore()
    await store.set("a/k", VALUE)
    with pytest.raises(FileExistsError):
        await StorePath.open(store, "a", mode="w-")
    assert (await StorePath.open(store, "b", mode="w-")).path == "b"


@pytest.mark.parametrize(
    ("key", "value", "zarr_format", "error"),
    [
        ("a/.zarray", b"{}", 2, ContainsArrayError),
        ("a/.zgroup", b"{}", 2, ContainsGroupError),
        ("a/zarr.json", b'{"node_type": "array"}', 3, ContainsArrayError),
        ("a/zarr.json", b'{"node_type": "group"}', 3, ContainsGroupError),
    ],
)
async def test_ensure_no_existing_node_raises_for_a_node(
    key: str, value: bytes, zarr_format: Literal[2, 3], error: type[Exception]
) -> None:
    store = MemoryStore()
    await store.set(key, cpu.Buffer.from_bytes(value))
    with pytest.raises(error):
        await ensure_no_existing_node(StorePath(store, "a"), zarr_format=zarr_format)
    await ensure_no_existing_node(StorePath(store, "b"), zarr_format=zarr_format)


@pytest.mark.usefixtures("set_path")
def test_buffers_come_from_entry_points() -> None:
    with config.set({"buffer": "package_with_entrypoint.TestEntrypointBuffer"}):
        assert get_buffer_class().__name__ == "TestEntrypointBuffer"
    with config.set({"ndbuffer": "package_with_entrypoint.TestEntrypointGroup.NDBuffer"}):
        assert get_ndbuffer_class().__qualname__ == "TestEntrypointGroup.NDBuffer"


@pytest.mark.parametrize("path", ["zarr.buffer.cpu.Buffer", "zarr.core.buffer.cpu.Buffer"])
def test_buffers_keep_the_names_zarr_configures(path: str) -> None:
    with config.set({"buffer": path}):
        assert get_buffer_class() is cpu.Buffer
