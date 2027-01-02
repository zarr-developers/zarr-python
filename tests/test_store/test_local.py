from __future__ import annotations

import asyncio
import errno
import inspect
import io
import os
import pathlib
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import zarr
import zarr.storage._local
from zarr import create_array
from zarr.abc.store import RangeByteRequest
from zarr.core.buffer import Buffer, cpu, default_buffer_prototype
from zarr.storage import LocalStore
from zarr.storage._local import _RETRY_DELAYS, _atomic_write, _move_with_retry
from zarr.testing.store import StoreTests
from zarr.testing.utils import assert_bytes_equal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

_LOCAL_STORE_FILE = zarr.storage._local.__file__
_ASYNC_CODE_FLAGS = inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR

try:
    import coverage as _coverage
except ImportError:  # pragma: no cover
    _COVERAGE_DIR = None
else:
    # coverage.py canonicalizes a source file's path (os.path.realpath, hence os.lstat) the
    # first time its tracer sees code from that file, and it does so on whatever thread is
    # running that code. Such calls carry coverage's own frames and are not LocalStore's.
    _COVERAGE_DIR = os.path.dirname(_coverage.__file__) + os.sep

# The syscall-level entry points that pathlib / os.path / shutil helpers bottom out in.
# Patching these, rather than each Path method, catches a blocking call no matter which
# helper made it. The list is deliberately wider than what LocalStore uses today.
_FILESYSTEM_CALLS: tuple[tuple[Any, str], ...] = (
    (os, "stat"),
    (os, "lstat"),
    (os, "access"),
    (os, "scandir"),
    (os, "listdir"),
    (os, "mkdir"),
    (os, "rmdir"),
    (os, "unlink"),
    (os, "remove"),
    (os, "link"),
    (os, "rename"),
    (os, "replace"),
    (os, "utime"),
    (os, "open"),
    (os, "fsync"),
    (io, "open"),
    # On Windows these are builtins (nt._path_isfile and friends) that never reach
    # os.stat, and from Python 3.14 Path.is_file, is_dir and exists call them.
    (os.path, "isfile"),
    (os.path, "isdir"),
    (os.path, "islink"),
    (os.path, "exists"),
    (os.path, "lexists"),
)


@dataclass
class _FilesystemCalls:
    """What the patched filesystem entry points saw from LocalStore code during one test."""

    off_loop: set[tuple[str, str]] = field(default_factory=set)
    """``(outermost LocalStore function, op)`` pairs made from a thread with no running loop."""
    on_loop: list[str] = field(default_factory=list)
    """Calls made on an event loop's thread from inside a LocalStore coroutine: violations."""

    def record(self, op: str) -> None:
        frame = inspect.currentframe()
        innermost = outermost = None
        while frame is not None:
            if _COVERAGE_DIR is not None and frame.f_code.co_filename.startswith(_COVERAGE_DIR):
                return  # the coverage tracer resolving a filename, not LocalStore doing I/O
            if frame.f_code.co_filename == _LOCAL_STORE_FILE:
                if innermost is None:
                    innermost = frame
                outermost = frame
            frame = frame.f_back
        if outermost is None or innermost is None:
            return  # not LocalStore's doing (pytest, tmp_path, the test body, ...)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # A worker thread, such as the one asyncio.to_thread uses: blocking is fine here.
            self.off_loop.add((outermost.f_code.co_name, op))
            return
        if not outermost.f_code.co_flags & _ASYNC_CODE_FLAGS:
            return  # a synchronous LocalStore method: its caller chose to block the loop
        site = (
            f"LocalStore.{outermost.f_code.co_name} called {op} at _local.py:{innermost.f_lineno}"
        )
        if site not in self.on_loop:
            self.on_loop.append(site)


async def _collect(keys: AsyncIterator[str]) -> list[str]:
    return [key async for key in keys]


class TestLocalStore(StoreTests[LocalStore, cpu.Buffer]):
    store_cls = LocalStore
    buffer_cls = cpu.Buffer

    async def test_delete_dir_on_a_file_raises(self, tmp_path: pathlib.Path) -> None:
        """`delete_dir` refuses a prefix that names a file rather than a directory."""
        store = await LocalStore.open(tmp_path)
        await store.set("file", self.buffer_cls.from_bytes(b"x"))
        with pytest.raises(ValueError, match="that is a file"):
            await store.delete_dir("file")
        assert await store.exists("file")

    @pytest.mark.parametrize(
        ("byte_range", "expected"),
        [
            (RangeByteRequest(0, 10**14), b"0123456789"),
            (RangeByteRequest(5, 10**14), b"56789"),
            (RangeByteRequest(20, 10**14), b""),
            (RangeByteRequest(5, 4), b""),
            (RangeByteRequest(5, 3), b""),
        ],
    )
    async def test_get_range_byte_request_clamps_to_file_size(
        self, store: LocalStore, byte_range: RangeByteRequest, expected: bytes
    ) -> None:
        """A `RangeByteRequest` that ends past the file or before its start reads like a slice."""
        await store.set("key", self.buffer_cls.from_bytes(b"0123456789"))
        observed = await store.get(
            "key", prototype=default_buffer_prototype(), byte_range=byte_range
        )
        assert_bytes_equal(observed, self.buffer_cls.from_bytes(expected))

    @pytest.fixture(autouse=True)
    def filesystem_calls(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[_FilesystemCalls]:
        """Fail if any LocalStore coroutine does filesystem I/O on the event loop thread.

        Every async method must hand its filesystem work to ``asyncio.to_thread``;
        doing it inline stalls every other task sharing the loop.
        """
        calls = _FilesystemCalls()

        def patch(module: Any, name: str) -> None:
            original = getattr(module, name)

            def wrapper(*args: Any, **kwargs: Any) -> Any:
                calls.record(f"{module.__name__}.{name}")
                return original(*args, **kwargs)

            monkeypatch.setattr(module, name, wrapper)

        for module, name in _FILESYSTEM_CALLS:
            patch(module, name)
        yield calls
        assert not calls.on_loop, "filesystem calls on the event loop thread:\n" + "\n".join(
            calls.on_loop
        )

    @pytest.mark.parametrize(
        ("method", "helper"),
        [
            ("open", "_ensure_root"),
            ("lazy_open", "_ensure_root"),
            ("get", "_get"),
            ("get_partial_values", "_get"),
            ("set", "_put"),
            ("set_if_not_exists", "_put"),
            ("exists", "_exists"),
            ("getsize", "_getsize"),
            ("delete", "_delete"),
            ("delete_dir", "_delete_dir"),
            ("list", "_list_files"),
            ("list_prefix", "_list_files"),
            ("list_dir", "_list_dir"),
            ("clear", "_clear"),
            ("move", "_move"),
        ],
    )
    async def test_filesystem_calls_are_observed(
        self,
        store: LocalStore,
        filesystem_calls: _FilesystemCalls,
        tmp_path_factory: pytest.TempPathFactory,
        method: str,
        helper: str,
    ) -> None:
        """The detector must see each async method's I/O, or its silence means nothing."""
        data = self.buffer_cls.from_bytes(b"x")
        await self.set(store, "a/b", data)
        ops: dict[str, Callable[[], Awaitable[object]]] = {
            "open": lambda: LocalStore.open(store.root),
            "lazy_open": lambda: LocalStore(store.root).get("a/b"),
            "get": lambda: store.get("a/b"),
            "get_partial_values": lambda: store.get_partial_values(
                cpu.buffer_prototype, [("a/b", None)]
            ),
            "set": lambda: store.set("a/c", data),
            "set_if_not_exists": lambda: store.set_if_not_exists("a/c", data),
            "exists": lambda: store.exists("a/b"),
            "getsize": lambda: store.getsize("a/b"),
            "delete": lambda: store.delete("a/b"),
            "delete_dir": lambda: store.delete_dir("a"),
            "list": lambda: _collect(store.list()),
            "list_prefix": lambda: _collect(store.list_prefix("a")),
            "list_dir": lambda: _collect(store.list_dir("a")),
            "clear": store.clear,
            "move": lambda: store.move(tmp_path_factory.mktemp("dest") / "moved"),
        }
        await ops[method]()
        assert helper in {function for function, _ in filesystem_calls.off_loop}

    async def test_concurrent_lazy_open(self, store_not_open: LocalStore) -> None:
        """Concurrent first calls on an unopened store all succeed.

        Opening now suspends (the root check runs in a thread), so every caller that
        finds the store closed races to open it; none of them may hit
        ``Store._open``'s "already open" error.
        """
        data = self.buffer_cls.from_bytes(b"x")
        keys = [f"k{i}" for i in range(8)]
        await asyncio.gather(
            store_not_open.get("missing"), *(store_not_open.set(k, data) for k in keys)
        )
        assert store_not_open._is_open
        for key in keys:
            assert_bytes_equal(await store_not_open.get(key), data)

    async def get(self, store: LocalStore, key: str) -> Buffer:
        return self.buffer_cls.from_bytes((store.root / key).read_bytes())

    async def set(self, store: LocalStore, key: str, value: Buffer) -> None:
        parent = (store.root / key).parent
        if not parent.exists():
            parent.mkdir(parents=True)
        (store.root / key).write_bytes(value.to_bytes())

    @pytest.fixture
    def store_kwargs(self, tmp_path: pathlib.Path) -> dict[str, str]:
        return {"root": str(tmp_path)}

    def test_store_repr(self, store: LocalStore) -> None:
        assert str(store) == f"file://{store.root.as_posix()}"

    def test_store_supports_writes(self, store: LocalStore) -> None:
        assert store.supports_writes

    def test_store_supports_listing(self, store: LocalStore) -> None:
        assert store.supports_listing

    async def test_empty_with_empty_subdir(self, store: LocalStore) -> None:
        assert await store.is_empty("")
        (store.root / "foo/bar").mkdir(parents=True)
        assert await store.is_empty("")

    def test_delete_sync_directory(self, store: LocalStore) -> None:
        """`delete_sync` on a key that is a directory must remove the whole tree.

        Mirrors the async `delete_dir` behavior: deleting `"foo"` where
        `"foo"` is a directory containing further nested paths should remove
        everything under it, not just fail or delete a single file.
        """
        (store.root / "foo" / "bar").mkdir(parents=True)
        (store.root / "foo" / "bar" / "baz").write_bytes(b"data")

        store.delete_sync("foo")

        assert not (store.root / "foo").exists()

    def test_creates_new_directory(self, tmp_path: pathlib.Path) -> None:
        target = tmp_path.joinpath("a", "b", "c")
        assert not target.exists()

        store = self.store_cls(root=target)
        zarr.group(store=store)

    def test_invalid_root_raises(self) -> None:
        """
        Test that a TypeError is raised when a non-str/Path type is used for the `root` argument
        """
        with pytest.raises(
            TypeError,
            match=r"'root' must be a string or Path instance. Got an instance of <class 'int'> instead.",
        ):
            LocalStore(root=0)  # type: ignore[arg-type]

    async def test_get_with_prototype_default(self, store: LocalStore) -> None:
        """
        Ensure that data can be read via ``store.get`` if the prototype keyword argument is unspecified, i.e. set to ``None``.
        """
        data_buf = self.buffer_cls.from_bytes(b"\x01\x02\x03\x04")
        key = "c/0"
        await self.set(store, key, data_buf)
        observed = await store.get(key, prototype=None)
        assert_bytes_equal(observed, data_buf)

    @pytest.mark.parametrize("ndim", [0, 1, 3])
    @pytest.mark.parametrize(
        "destination", ["destination", "foo/bar/destintion", pathlib.Path("foo/bar/destintion")]
    )
    async def test_move(
        self, tmp_path: pathlib.Path, ndim: int, destination: pathlib.Path | str
    ) -> None:
        origin = tmp_path / "origin"
        if isinstance(destination, str):
            destination = str(tmp_path / destination)
        else:
            destination = tmp_path / destination

        print(type(destination))
        store = await LocalStore.open(root=origin)
        shape = (4,) * ndim
        chunks = (2,) * ndim
        data = np.arange(4**ndim)
        if ndim > 0:
            data = data.reshape(*shape)
        array = create_array(store, data=data, chunks=chunks or "auto")

        await store.move(destination)

        assert store.root == pathlib.Path(destination)
        # A blocking check is fine here: the move has finished and nothing else is running.
        assert pathlib.Path(destination).exists()  # noqa: ASYNC240
        assert not origin.exists()
        assert np.array_equal(array[...], data)

        store2 = await LocalStore.open(root=origin)
        with pytest.raises(
            FileExistsError, match=re.escape(f"Destination root {destination} already exists")
        ):
            await store2.move(destination)


@pytest.mark.parametrize("exclusive", [True, False])
def test_atomic_write_successful(tmp_path: pathlib.Path, exclusive: bool) -> None:
    path = tmp_path / "data"
    with _atomic_write(path, "wb", exclusive=exclusive) as f:
        f.write(b"abc")
    assert path.read_bytes() == b"abc"
    assert list(path.parent.iterdir()) == [path]  # no temp files


@pytest.mark.parametrize("exclusive", [True, False])
def test_atomic_write_incomplete(tmp_path: pathlib.Path, exclusive: bool) -> None:
    path = tmp_path / "data"
    with pytest.raises(RuntimeError):  # noqa: PT012
        with _atomic_write(path, "wb", exclusive=exclusive) as f:
            f.write(b"a")
            raise RuntimeError
    assert not path.exists()
    assert list(path.parent.iterdir()) == []  # no temp files


def test_atomic_write_non_exclusive_preexisting(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "data"
    with path.open("wb") as f:
        f.write(b"xyz")
    assert path.read_bytes() == b"xyz"
    with _atomic_write(path, "wb", exclusive=False) as f:
        f.write(b"abc")
    assert path.read_bytes() == b"abc"
    assert list(path.parent.iterdir()) == [path]  # no temp files


def test_atomic_write_exclusive_preexisting(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "data"
    with path.open("wb") as f:
        f.write(b"xyz")
    assert path.read_bytes() == b"xyz"
    with pytest.raises(FileExistsError):
        with _atomic_write(path, "wb", exclusive=True) as f:
            f.write(b"abc")
    assert path.read_bytes() == b"xyz"
    assert list(path.parent.iterdir()) == [path]  # no temp files


def _oserror(winerror: int) -> OSError:
    """An OSError shaped like the one a failed MoveFileEx produces."""
    error = OSError(13, "Access is denied")
    error.winerror = winerror  # type: ignore[attr-defined]
    return error


class _FlakyMove:
    """A move that raises `error` the first `failures` times it is called."""

    def __init__(self, failures: int, error: OSError) -> None:
        self.failures = failures
        self.error = error
        self.attempts = 0

    def __call__(self, src: pathlib.Path, dst: pathlib.Path) -> None:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error
        src.replace(dst)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the delays `_move_with_retry` would sleep for instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(time, "sleep", recorded.append)
    return recorded


@pytest.mark.parametrize("winerror", [5, 32])
@pytest.mark.parametrize("failures", [1, 2, 3])
def test_move_with_retry_recovers(
    tmp_path: pathlib.Path, sleeps: list[float], winerror: int, failures: int
) -> None:
    """A destination that is briefly busy is retried, not reported."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.write_bytes(b"abc")
    move = _FlakyMove(failures, _oserror(winerror))

    _move_with_retry(src, dst, move)

    assert dst.read_bytes() == b"abc"
    assert move.attempts == failures + 1
    assert sleeps == list(_RETRY_DELAYS[:failures])


def test_move_with_retry_gives_up(tmp_path: pathlib.Path, sleeps: list[float]) -> None:
    """A destination that never frees still raises, after a bounded wait."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.write_bytes(b"abc")
    move = _FlakyMove(len(_RETRY_DELAYS) + 1, _oserror(5))

    with pytest.raises(OSError, match="Access is denied"):
        _move_with_retry(src, dst, move)

    assert move.attempts == len(_RETRY_DELAYS) + 1
    assert sleeps == list(_RETRY_DELAYS)
    assert sum(sleeps) < 1.0


@pytest.mark.parametrize("winerror", [2, 183, None])
def test_move_with_retry_does_not_retry_other_errors(
    tmp_path: pathlib.Path, sleeps: list[float], winerror: int | None
) -> None:
    """Only a busy destination is transient; everything else fails at once.

    183 is the case that matters: `ERROR_ALREADY_EXISTS` is how the
    `exclusive` path reports that a node is already there, and retrying it
    would overwrite what `_safe_move` refused to touch.
    """
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.write_bytes(b"abc")
    error = OSError(17, "boom")
    if winerror is not None:
        error.winerror = winerror  # type: ignore[attr-defined]
    move = _FlakyMove(1, error)

    with pytest.raises(OSError, match="boom"):
        _move_with_retry(src, dst, move)

    assert move.attempts == 1
    assert sleeps == []


@pytest.mark.parametrize("exclusive", [True, False])
def test_atomic_write_onto_directory(
    tmp_path: pathlib.Path, sleeps: list[float], exclusive: bool
) -> None:
    """Writing a key whose destination is a directory fails and leaves no temp file."""
    path = tmp_path / "node"
    path.mkdir()
    # The OSError subclass and its message depend on the platform and on `exclusive`.
    with pytest.raises(OSError), _atomic_write(path, "wb", exclusive=exclusive) as f:  # noqa: PT011
        f.write(b"abc")
    assert path.is_dir()
    assert list(tmp_path.iterdir()) == [path]  # no temp files


def test_atomic_write_uses_custom_temp_dir(tmp_path: pathlib.Path) -> None:
    """Temporary `.partial` files are staged inside `temp_dir`, not beside `path`."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    staging_dir = tmp_path / "staging" / "nested"
    path = store_dir / "chunk"

    with _atomic_write(path, "wb", temp_dir=staging_dir) as f:
        f.write(b"payload")
        staged_files = list(staging_dir.iterdir())
        assert len(staged_files) == 1
        assert staged_files[0].name.startswith("chunk.")
        assert staged_files[0].name.endswith(".partial")
        assert list(store_dir.iterdir()) == []

    assert path.read_bytes() == b"payload"
    assert list(staging_dir.iterdir()) == []
    assert list(store_dir.iterdir()) == [path]


def test_atomic_write_invalid_temp_dir_raises(tmp_path: pathlib.Path) -> None:
    """Non-str/Path `temp_dir` values are rejected before creating staging files."""
    with pytest.raises(TypeError, match="'temp_dir' must be a string, Path instance, or None"):
        with _atomic_write(tmp_path / "chunk", "wb", temp_dir=123):  # type: ignore[arg-type]
            pass  # pragma: no cover


def test_atomic_write_defaults_to_system_temp_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `temp_dir` is `None`, staging uses `tempfile.gettempdir()`."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    sys_tmp = tmp_path / "sys_tmp"
    sys_tmp.mkdir()
    monkeypatch.setattr("zarr.storage._local.tempfile.gettempdir", lambda: str(sys_tmp))

    path = store_dir / "c0"
    with _atomic_write(path, "wb") as f:
        f.write(b"data")
        assert len(list(sys_tmp.glob("*.partial"))) == 1
        assert list(store_dir.iterdir()) == []

    assert path.read_bytes() == b"data"
    assert list(sys_tmp.iterdir()) == []


@pytest.mark.parametrize("exclusive", [True, False])
@pytest.mark.parametrize("error_kind", ["exdev", "winerror"])
def test_atomic_write_cross_device_fallback(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    exclusive: bool,
    error_kind: str,
) -> None:
    """Cross-device rename errors copy the staged file and remove the temp file."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    staging_dir = tmp_path / "staging"
    path = store_dir / "chunk"

    def fail_cross_device(src: pathlib.Path, dst: pathlib.Path, move: object) -> None:
        if error_kind == "exdev":
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        err = OSError(17, "The system cannot move the file to a different disk drive")
        err.winerror = 17  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr("zarr.storage._local._move_with_retry", fail_cross_device)

    with _atomic_write(path, "wb", exclusive=exclusive, temp_dir=staging_dir) as f:
        f.write(b"cross-device-payload")

    assert path.read_bytes() == b"cross-device-payload"
    assert list(staging_dir.iterdir()) == []
    assert list(store_dir.iterdir()) == [path]


def test_atomic_write_cross_device_exclusive_preserves_existing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-device exclusive fallback refuses to overwrite an existing destination."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    staging_dir = tmp_path / "staging"
    path = store_dir / "chunk"
    path.write_bytes(b"original")

    def fail_cross_device(src: pathlib.Path, dst: pathlib.Path, move: object) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr("zarr.storage._local._move_with_retry", fail_cross_device)

    with pytest.raises(FileExistsError):
        with _atomic_write(path, "wb", exclusive=True, temp_dir=staging_dir) as f:
            f.write(b"replacement")

    assert path.read_bytes() == b"original"
    assert list(staging_dir.iterdir()) == []


def test_atomic_write_cross_device_non_exclusive_overwrites(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-device non-exclusive fallback replaces an existing destination cleanly."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    staging_dir = tmp_path / "staging"
    path = store_dir / "chunk"
    path.write_bytes(b"original")

    def fail_cross_device(src: pathlib.Path, dst: pathlib.Path, move: object) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr("zarr.storage._local._move_with_retry", fail_cross_device)

    with _atomic_write(path, "wb", exclusive=False, temp_dir=staging_dir) as f:
        f.write(b"replacement")

    assert path.read_bytes() == b"replacement"
    assert list(staging_dir.iterdir()) == []


async def test_local_store_temp_dir_config_and_precedence(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit `LocalStore(temp_dir=...)` overrides `local_store.temp_dir` config."""
    store_dir = tmp_path / "store"
    config_tmp = tmp_path / "config_tmp"
    explicit_tmp = tmp_path / "explicit_tmp"
    seen_dirs: list[pathlib.Path | str | None] = []
    original_put = zarr.storage._local._put

    def record_put(
        path: pathlib.Path,
        value: Buffer,
        exclusive: bool = False,
        *,
        temp_dir: pathlib.Path | str | None = None,
    ) -> int:
        seen_dirs.append(temp_dir)
        return original_put(path, value, exclusive=exclusive, temp_dir=temp_dir)

    monkeypatch.setattr(zarr.storage._local, "_put", record_put)

    buf = cpu.Buffer.from_bytes(b"abc")
    with zarr.config.set({"local_store.temp_dir": str(config_tmp)}):
        store = await LocalStore.open(store_dir)
        await store.set("a", buf)
        store.set_sync("b", buf)
        assert seen_dirs == [str(config_tmp), str(config_tmp)]

        explicit_store = await LocalStore.open(store_dir, temp_dir=str(explicit_tmp))
        assert explicit_store.temp_dir == explicit_tmp
        assert explicit_store.with_read_only(True).temp_dir == explicit_tmp
        await explicit_store.set("c", buf)
        await explicit_store.set_if_not_exists("d", buf)
        assert seen_dirs[2:] == [explicit_tmp, explicit_tmp]


async def test_local_store_listing_excludes_partial_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Store listings do not observe in-flight `.partial` files during writes."""
    store_dir = tmp_path / "store"
    staging_dir = tmp_path / "staging"
    store = await LocalStore.open(store_dir, temp_dir=staging_dir)
    await store.set("existing", cpu.Buffer.from_bytes(b"1"))

    observed_during_write: list[tuple[list[str], list[str], list[str]]] = []
    original_replace = pathlib.Path.replace

    def check_listing_before_replace(self_path: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        assert self_path.parent == staging_dir
        assert not list(store_dir.rglob("*.partial"))
        listed = zarr.storage._local._list_files(store_dir, "")
        prefixed = zarr.storage._local._list_files(store_dir, "group")
        listed_dir = zarr.storage._local._list_dir(store_dir / "group")
        observed_during_write.append((listed, prefixed, listed_dir))
        return original_replace(self_path, target)

    monkeypatch.setattr(pathlib.Path, "replace", check_listing_before_replace)

    await store.set("group/chunk", cpu.Buffer.from_bytes(b"hello"))
    assert observed_during_write == [(["existing"], [], [])]
    assert sorted(await _collect(store.list())) == ["existing", "group/chunk"]
    assert await _collect(store.list_prefix("group")) == ["group/chunk"]
    assert await _collect(store.list_dir("group")) == ["chunk"]
    assert list(staging_dir.iterdir()) == []


def test_local_store_invalid_temp_dir_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="'temp_dir' must be a string, Path instance, or None"):
        LocalStore(tmp_path, temp_dir=123)  # type: ignore[arg-type]


async def test_local_store_concurrent_writes_clean_staging(tmp_path: pathlib.Path) -> None:
    store_dir = tmp_path / "store"
    staging_dir = tmp_path / "staging"
    store = await LocalStore.open(store_dir, temp_dir=staging_dir)
    await asyncio.gather(
        *(store.set(f"k/{i}", cpu.Buffer.from_bytes(f"v{i}".encode())) for i in range(16))
    )
    assert len(await _collect(store.list())) == 16
    assert list(staging_dir.iterdir()) == []
