"""The fixtures of zarr's `tests/conftest.py` that the store tests use."""

from __future__ import annotations

import os
import pathlib
import sys
from typing import TYPE_CHECKING

import pytest

from zarr_storage.legacy import LocalStore, MemoryStore, StorePath, ZipStore
from zarr_storage.legacy.core.config import config
from zarr_storage.legacy.registry import _collect_entrypoints

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Any, Literal

    from zarr_storage.legacy import Store


async def parse_store(store: Literal["local", "memory", "zip"], path: str) -> Store:
    if store == "local":
        return await LocalStore.open(path)
    if store == "memory":
        return await MemoryStore.open()
    return await ZipStore.open(f"{path}/zarr.zip", mode="w")


@pytest.fixture(params=[str, pathlib.Path])
def path_type(request: pytest.FixtureRequest) -> Any:
    return request.param


@pytest.fixture
async def store_path(tmp_path: pathlib.Path) -> StorePath:
    return StorePath(await LocalStore.open(str(tmp_path)))


@pytest.fixture
async def local_store(tmp_path: pathlib.Path) -> LocalStore:
    return await LocalStore.open(str(tmp_path))


@pytest.fixture
async def memory_store() -> MemoryStore:
    return await MemoryStore.open()


@pytest.fixture
async def store(request: pytest.FixtureRequest, tmp_path: pathlib.Path) -> Store:
    return await parse_store(request.param, str(tmp_path))


@pytest.fixture(params=["numpy", "cupy"])
def xp(request: pytest.FixtureRequest) -> Any:
    """Fixture to parametrize over numpy-like libraries"""
    if request.param == "cupy":
        request.node.add_marker(pytest.mark.gpu)
    return pytest.importorskip(request.param)


@pytest.fixture(autouse=True)
def reset_config() -> Generator[None, None, None]:
    config.reset()
    yield
    config.reset()


def _clear_registries() -> None:
    for registry in _collect_entrypoints():
        registry.lazy_load_list.clear()


@pytest.fixture
def set_path() -> Generator[None, None, None]:
    """Make `package_with_entrypoint`, beside this file, look installed."""
    here = str(pathlib.Path(__file__).parent.absolute())
    sys.path.append(here)
    _clear_registries()
    _collect_entrypoints()

    yield

    sys.path.remove(here)
    _clear_registries()
    _collect_entrypoints()
    config.reset()


@pytest.fixture(params=(2, 3), ids=["zarr2", "zarr3"])
def zarr_format(request: pytest.FixtureRequest) -> Literal[2, 3]:
    return request.param


@pytest.fixture(scope="session")
def moto_server() -> Generator[str, None, None]:
    """Start a session-scoped moto S3 server and yield its endpoint URL.

    The server binds an ephemeral port (port=0), so the endpoint is only known at
    runtime; consumers must take it from this fixture rather than a constant. A fixed
    port deadlocks under pytest-xdist: session-scoped fixtures run once per *worker*, so
    concurrent workers race to bind the same port, and the losers block forever inside
    ThreadedMotoServer.start(), whose server thread dies on "Address already in use"
    before ever setting the ready event that start() waits on.

    importorskip lives inside the fixture so moto is only required when a test actually
    requests an S3 backend, not for the whole test session."""
    moto_server_mod = pytest.importorskip("moto.moto_server.threaded_moto_server")

    server = moto_server_mod.ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    # moto needs *some* credentials present; use throwaway values if the environment has none.
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "foo")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "foo")
    try:
        yield f"http://{host}:{port}/"
    finally:
        server.stop()
