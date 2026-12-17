from __future__ import annotations

import copy
import functools
import http.server
import io
import json
import pathlib
import re
import threading
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from packaging.version import parse as parse_version

import zarr.api.asynchronous
from zarr import Array
from zarr.abc.store import OffsetByteRequest
from zarr.core.buffer import Buffer, cpu, default_buffer_prototype
from zarr.core.sync import _collect_aiterator, sync
from zarr.errors import ZarrUserWarning
from zarr.storage import FsspecStore
from zarr.storage._common import make_store
from zarr.storage._fsspec import _make_async
from zarr.testing.store import StoreTests

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    import botocore.client
    import s3fs

    from zarr.core.common import JSON


# Warning filter due to https://github.com/boto/boto3/issues/3889
pytestmark = [
    pytest.mark.filterwarnings(
        re.escape("ignore:datetime.datetime.utcnow() is deprecated:DeprecationWarning")
    ),
    # FsspecStore.from_url() and from_mapper() now close the aiohttp session on store.close().
    # This filter covers stores that are GC'd without an explicit close() call, and any
    # residual sessions from aiobotocore's ClientCreatorContext (a separate upstream issue).
    pytest.mark.filterwarnings("ignore:Unclosed client session:ResourceWarning"),
    pytest.mark.filterwarnings(
        "ignore:coroutine 'ClientCreatorContext.__aexit__' was never awaited:RuntimeWarning"
    ),
    # s3fs finalizers can fail when sessions are garbage collected without being entered
    pytest.mark.filterwarnings(
        "ignore:Exception ignored in.*finalize object.*:pytest.PytestUnraisableExceptionWarning"
    ),
]

fsspec = pytest.importorskip("fsspec")
fsspec_asyn = pytest.importorskip("fsspec.asyn")
fsspec_registry = pytest.importorskip("fsspec.registry")
s3fs = pytest.importorskip("s3fs")
requests = pytest.importorskip("requests")
# Skip this module entirely when moto is absent; the server itself comes from the shared
# `moto_server` fixture in tests/conftest.py.
pytest.importorskip("moto")
botocore = pytest.importorskip("botocore")

# ### amended from s3fs ### #
test_bucket_name = "test"
secure_bucket_name = "test-secure"


@pytest.fixture
def endpoint_url(moto_server: str) -> str:
    """Endpoint of the shared session-scoped moto server (see tests/conftest.py).

    A fixture rather than a module-level constant because the server binds an ephemeral
    port, so the endpoint is only known once the server is running."""
    return moto_server


def get_boto3_client(endpoint_url: str) -> botocore.client.BaseClient:
    # NB: we use the sync botocore client for setup
    session = botocore.session.Session()

    # Prevent IllegalLocationConstraintException by explicitly setting region to
    # "us-east-1", which does not require configuring LocationConstraint during
    # bucket creation. (It is, in fact, forbidden for that region.)  Necessary
    # in the face of "ambient" AWS configuration in a development environment
    # where the default region might be configured differently.
    return session.create_client("s3", endpoint_url=endpoint_url, region_name="us-east-1")


@pytest.fixture(autouse=True)
def s3(endpoint_url: str) -> Generator[s3fs.S3FileSystem, None, None]:
    """
    Quoting Martin Durant:
    pytest-asyncio creates a new event loop for each async test.
    When an async-mode s3fs instance is made from async, it will be assigned to the loop from
    which it is made. That means that if you use s3fs again from a subsequent test,
    you will have the same identical instance, but be running on a different loop - which fails.

    For the rest: it's very convenient to clean up the state of the store between tests,
    make sure we start off blank each time.

    https://github.com/zarr-developers/zarr-python/pull/1785#discussion_r1634856207
    """
    client = get_boto3_client(endpoint_url)
    client.create_bucket(Bucket=test_bucket_name, ACL="public-read")
    s3fs.S3FileSystem.clear_instance_cache()
    s3 = s3fs.S3FileSystem(
        anon=False,
        client_kwargs={"endpoint_url": endpoint_url},
        # Prevent "AssertionError: Session was never entered" from aiobotocore
        # at end of test execution.  Using clear_instance_cache is insufficient,
        # although still necessary.
        skip_instance_cache=True,
    )
    session = sync(s3.set_session())
    s3.invalidate_cache()
    yield s3
    requests.post(f"{endpoint_url}/moto-api/reset")
    client.close()
    sync(session.close())


# ### end from s3fs ### #


async def test_basic(endpoint_url: str) -> None:
    store = FsspecStore.from_url(
        f"s3://{test_bucket_name}/foo/spam/",
        storage_options={"endpoint_url": endpoint_url, "anon": False},
    )
    assert store.fs.asynchronous
    assert store.path == f"{test_bucket_name}/foo/spam"
    assert await _collect_aiterator(store.list()) == ()
    assert not await store.exists("foo")
    data = b"hello"
    await store.set("foo", cpu.Buffer.from_bytes(data))
    assert await store.exists("foo")
    buf = await store.get("foo", prototype=default_buffer_prototype())
    assert buf is not None
    assert buf.to_bytes() == data
    out = await store.get_partial_values(
        prototype=default_buffer_prototype(), key_ranges=[("foo", OffsetByteRequest(1))]
    )
    assert out[0] is not None
    assert out[0].to_bytes() == data[1:]


class TestFsspecStoreS3(StoreTests[FsspecStore, cpu.Buffer]):
    store_cls = FsspecStore
    buffer_cls = cpu.Buffer

    @pytest.fixture
    def store_kwargs(self, endpoint_url: str) -> dict[str, str | bool]:
        try:
            from fsspec import url_to_fs
        except ImportError:
            # before fsspec==2024.3.1
            from fsspec.core import url_to_fs
        fs, path = url_to_fs(
            f"s3://{test_bucket_name}", endpoint_url=endpoint_url, anon=False, asynchronous=True
        )
        return {"fs": fs, "path": path}

    @pytest.fixture
    async def store(self, store_kwargs: dict[str, Any]) -> FsspecStore:
        return self.store_cls(**store_kwargs)

    async def get(self, store: FsspecStore, key: str) -> Buffer:
        #  make a new, synchronous instance of the filesystem because this test is run in sync code
        new_fs = fsspec.filesystem(
            "s3", endpoint_url=store.fs.endpoint_url, anon=store.fs.anon, asynchronous=False
        )
        return self.buffer_cls.from_bytes(new_fs.cat(f"{store.path}/{key}"))

    async def set(self, store: FsspecStore, key: str, value: Buffer) -> None:
        #  make a new, synchronous instance of the filesystem because this test is run in sync code
        new_fs = fsspec.filesystem(
            "s3", endpoint_url=store.fs.endpoint_url, anon=store.fs.anon, asynchronous=False
        )
        new_fs.write_bytes(f"{store.path}/{key}", value.to_bytes())

    def test_store_repr(self, store: FsspecStore) -> None:
        assert str(store) == "<FsspecStore(S3FileSystem, test)>"

    def test_store_supports_writes(self, store: FsspecStore) -> None:
        assert store.supports_writes

    def test_store_supports_listing(self, store: FsspecStore) -> None:
        assert store.supports_listing

    async def test_fsspec_store_from_uri(self, store: FsspecStore, endpoint_url: str) -> None:
        storage_options = {
            "endpoint_url": endpoint_url,
            "anon": False,
        }

        meta: dict[str, JSON] = {
            "attributes": {"key": "value"},
            "zarr_format": 3,
            "node_type": "group",
        }

        await store.set(
            "zarr.json",
            self.buffer_cls.from_bytes(json.dumps(meta).encode()),
        )
        group = await zarr.api.asynchronous.open_group(
            store=f"s3://{test_bucket_name}", storage_options=storage_options
        )
        assert dict(group.attrs) == {"key": "value"}

        meta = {
            "attributes": {"key": "value-2"},
            "zarr_format": 3,
            "node_type": "group",
        }
        await store.set(
            "directory-2/zarr.json",
            self.buffer_cls.from_bytes(json.dumps(meta).encode()),
        )
        group = await zarr.api.asynchronous.open_group(
            store=f"s3://{test_bucket_name}/directory-2", storage_options=storage_options
        )
        assert dict(group.attrs) == {"key": "value-2"}

        meta = {
            "attributes": {"key": "value-3"},
            "zarr_format": 3,
            "node_type": "group",
        }
        await store.set(
            "directory-3/zarr.json",
            self.buffer_cls.from_bytes(json.dumps(meta).encode()),
        )
        group = await zarr.api.asynchronous.open_group(
            store=f"s3://{test_bucket_name}", path="directory-3", storage_options=storage_options
        )
        assert dict(group.attrs) == {"key": "value-3"}

    @pytest.mark.skipif(
        parse_version(fsspec.__version__) < parse_version("2024.03.01"),
        reason="Prior bug in from_upath",
    )
    def test_from_upath(self, endpoint_url: str) -> None:
        upath = pytest.importorskip("upath")
        path = upath.UPath(
            f"s3://{test_bucket_name}/foo/bar/",
            endpoint_url=endpoint_url,
            anon=False,
            asynchronous=True,
        )
        result = FsspecStore.from_upath(path)
        assert result.fs.endpoint_url == endpoint_url
        assert result.fs.asynchronous
        assert result.path == f"{test_bucket_name}/foo/bar"

    @pytest.mark.skipif(
        parse_version(fsspec.__version__) < parse_version("2024.03.01"),
        reason="Prior bug in from_upath",
    )
    def test_from_upath_sync_filesystem(self, endpoint_url: str) -> None:
        """
        A UPath built without ``asynchronous=True`` -- the common case -- yields an async-mode
        filesystem that keeps the original storage options.
        """
        upath = pytest.importorskip("upath")
        path = upath.UPath(
            f"s3://{test_bucket_name}/foo/bar/",
            endpoint_url=endpoint_url,
            anon=False,
        )
        assert not path.fs.asynchronous
        with warnings.catch_warnings():
            warnings.simplefilter("error", ZarrUserWarning)
            result = FsspecStore.from_upath(path)
        assert result.fs.asynchronous
        assert result.fs.endpoint_url == endpoint_url
        assert result.path == f"{test_bucket_name}/foo/bar"

    async def test_open_group_from_upath(self, endpoint_url: str) -> None:
        """
        Passing a remote UPath to the top-level API works.

        Regression test for https://github.com/zarr-developers/zarr-python/issues/4244.
        """
        upath = pytest.importorskip("upath")
        path = upath.UPath(
            f"s3://{test_bucket_name}/upath-group",
            endpoint_url=endpoint_url,
            anon=False,
        )
        group = await zarr.api.asynchronous.open_group(path, mode="w", attributes={"key": "value"})
        assert isinstance(group.store_path.store, FsspecStore)

        reopened = await zarr.api.asynchronous.open_group(path, mode="r")
        assert dict(reopened.attrs) == {"key": "value"}

    def test_init_warns_if_fs_asynchronous_is_false(self, endpoint_url: str) -> None:
        try:
            from fsspec import url_to_fs
        except ImportError:
            # before fsspec==2024.3.1
            from fsspec.core import url_to_fs
        fs, path = url_to_fs(
            f"s3://{test_bucket_name}", endpoint_url=endpoint_url, anon=False, asynchronous=False
        )
        store_kwargs = {"fs": fs, "path": path}
        with pytest.warns(ZarrUserWarning, match=r".* was not created with `asynchronous=True`.*"):
            self.store_cls(**store_kwargs)

    async def test_empty_nonexistent_path(self, store_kwargs: dict[str, Any]) -> None:
        # regression test for https://github.com/zarr-developers/zarr-python/pull/2343
        store_kwargs["path"] += "/abc"
        store = await self.store_cls.open(**store_kwargs)
        assert await store.is_empty("")

    async def test_delete_dir_unsupported_deletes(self, store: FsspecStore) -> None:
        store.supports_deletes = False
        with pytest.raises(
            NotImplementedError,
            match="This method is only available for stores that support deletes.",
        ):
            await store.delete_dir("test_prefix")

    # ── Filesystem lifecycle ──────────────────────────────────────────────────

    async def test_close_marks_store_closed(self, endpoint_url: str) -> None:
        """close() must succeed and mark the store not-open."""
        store = FsspecStore.from_url(
            f"s3://{test_bucket_name}/lifecycle/",
            storage_options={"endpoint_url": endpoint_url, "anon": False},
        )
        await store.set("probe", cpu.Buffer.from_bytes(b"x"))

        store.close()

        assert not store._is_open


def array_roundtrip(store: FsspecStore) -> None:
    """
    Round trip an array using a Zarr store

    Args:
        store: FsspecStore
    """
    data = np.ones((3, 3))
    arr = zarr.create_array(store=store, overwrite=True, data=data)
    assert isinstance(arr, Array)
    # Read set values
    arr2 = zarr.open_array(store=store)
    assert isinstance(arr2, Array)
    np.testing.assert_array_equal(arr[:], data)


@pytest.mark.parametrize(
    ("root", "key", "expected"),
    [
        # `"/"` as root collapses so that bare-key backends (notably
        # ReferenceFileSystem) get the right key. Regression test for
        # https://github.com/zarr-developers/zarr-python/issues/3922 .
        ("/", "zarr.json", "zarr.json"),
        ("", "zarr.json", "zarr.json"),
        # Trailing slashes on the root are stripped before joining.
        ("foo/", "zarr.json", "foo/zarr.json"),
        ("foo", "zarr.json", "foo/zarr.json"),
        # Leading slashes on the root are preserved -- absolute filesystem
        # paths must stay absolute. Regression test for the titiler-xarray
        # breakage that #3924 introduced when `normalize_path` was applied to
        # `FsspecStore.path`.
        ("/home/runner/data.zarr", "zarr.json", "/home/runner/data.zarr/zarr.json"),
        ("/home/runner/data.zarr/", "zarr.json", "/home/runner/data.zarr/zarr.json"),
        # Multi-segment keys.
        ("/home/foo", "a/b/zarr.json", "/home/foo/a/b/zarr.json"),
        ("", "a/b/zarr.json", "a/b/zarr.json"),
        # Trailing slash on the result is stripped (relevant when key is "").
        ("/home/foo", "", "/home/foo"),
    ],
)
def test_dereference_path(root: str, key: str, expected: str) -> None:
    """Verify the contract `_dereference_path` provides for `FsspecStore`.

    `FsspecStore.path` is stored verbatim; the join with a key must collapse a
    sentinel `"/"` root, strip trailing slashes, and preserve leading
    slashes on absolute paths.
    """
    from zarr.storage._utils import _dereference_path

    assert _dereference_path(root, key) == expected


async def test_fsspec_store_open_group_via_reference_filesystem() -> None:
    """End-to-end regression test for
    https://github.com/zarr-developers/zarr-python/issues/3922 .

    ``ReferenceFileSystem`` keys its refs by bare strings like ``"zarr.json"``.
    The bug was that ``FsspecStore(fs=ref_fs, path="/")`` produced
    ``"//zarr.json"`` at the join site and failed to find the entry, raising
    ``GroupNotFoundError``. This test pins ``path="/"`` explicitly to keep
    coverage even if the default value changes later.
    """
    import json

    from fsspec.implementations.reference import ReferenceFileSystem

    group_json = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    fs = ReferenceFileSystem(
        fo={"version": 1, "refs": {"zarr.json": group_json}},
        asynchronous=True,
    )
    store = FsspecStore(fs=fs, path="/", read_only=True)
    group = await zarr.api.asynchronous.open_group(store, mode="r")
    assert group.metadata.zarr_format == 3


async def test_fsspec_store_read_array_chunk_via_reference_filesystem() -> None:
    """End-to-end regression test that exercises the byte-range read path
    against ``ReferenceFileSystem``.

    Beyond opening a group (covered by
    ``test_fsspec_store_open_group_via_reference_filesystem``), this test
    constructs a small zarr v3 array whose chunk lives in the refs dict and
    reads it through the store. Path-handling bugs on the byte-range
    fetch path (used by kerchunk-style virtualization) would surface here
    rather than at metadata-open time.
    """
    import json

    import numpy as np
    from fsspec.implementations.reference import ReferenceFileSystem

    # Construct a minimal v3 zarr: a single 1-D uint8 array of length 4 with
    # one chunk of size 4. The chunk bytes are little-endian uint8s 1..4.
    array_meta = json.dumps(
        {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "data_type": "uint8",
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {},
        }
    )
    chunk_bytes = bytes([1, 2, 3, 4])

    refs: dict[str, str] = {
        "zarr.json": array_meta,
        # ReferenceFileSystem accepts raw bytes via base64 encoding or
        # latin-1-decoded strings; latin-1 round-trips bytes 1:1.
        "c/0": chunk_bytes.decode("latin-1"),
    }

    fs = ReferenceFileSystem(
        fo={"version": 1, "refs": refs},
        asynchronous=True,
    )
    store = FsspecStore(fs=fs, path="/", read_only=True)
    array = await zarr.api.asynchronous.open_array(store=store, mode="r")
    data = await array.getitem(slice(None))
    np.testing.assert_array_equal(data, np.array([1, 2, 3, 4], dtype="uint8"))


@pytest.mark.parametrize("path", ["", "/"])
async def test_fsspec_store_list_nested_via_reference_filesystem(path: str) -> None:
    """Listing below the root of a ``ReferenceFileSystem``-backed store.

    ``FsspecStore.from_url("reference://", ...)`` gives the store a path of
    ``""``, and the tests above use ``"/"``. Listing a nested prefix used to
    ask the filesystem for ``"/a"`` or ``"//a"``, which ``ReferenceFileSystem``
    does not find, so nested groups listed as empty.
    """
    import json

    from fsspec.implementations.reference import ReferenceFileSystem

    group_json = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    refs = {"zarr.json": group_json, "a/zarr.json": group_json, "a/b/zarr.json": group_json}
    fs = ReferenceFileSystem(fo={"version": 1, "refs": refs}, asynchronous=True)
    store = FsspecStore(fs=fs, path=path, read_only=True)

    assert sorted(await _collect_aiterator(store.list_dir(""))) == ["a", "zarr.json"]
    assert sorted(await _collect_aiterator(store.list_dir("a"))) == ["b", "zarr.json"]
    assert sorted(await _collect_aiterator(store.list_prefix("a/"))) == [
        "a/b/zarr.json",
        "a/zarr.json",
    ]

    group = await zarr.api.asynchronous.open_group(store, mode="r")
    subgroup = await group.get_group("a")
    assert [name async for name in subgroup.group_keys()] == ["b"]


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_wrap_sync_filesystem(tmp_path: pathlib.Path) -> None:
    """The local fs is not async so we should expect it to be wrapped automatically"""
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper

    store = FsspecStore.from_url(f"file://{tmp_path}", storage_options={"auto_mkdir": True})
    assert isinstance(store.fs, AsyncFileSystemWrapper)
    assert store.fs.async_impl
    array_roundtrip(store)


@pytest.mark.skipif(
    parse_version(fsspec.__version__) >= parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_wrap_sync_filesystem_raises(tmp_path: pathlib.Path) -> None:
    """The local fs is not async so we should expect it to be wrapped automatically"""
    with pytest.raises(ImportError, match="The filesystem .*"):
        FsspecStore.from_url(f"file://{tmp_path}", storage_options={"auto_mkdir": True})


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_no_wrap_async_filesystem(endpoint_url: str) -> None:
    """An async fs should not be wrapped automatically; fsspec's s3 filesystem is such an fs"""
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper

    store = FsspecStore.from_url(
        f"s3://{test_bucket_name}/foo/spam/",
        storage_options={"endpoint_url": endpoint_url, "anon": False, "asynchronous": True},
        read_only=False,
    )
    assert not isinstance(store.fs, AsyncFileSystemWrapper)
    assert store.fs.async_impl
    array_roundtrip(store)


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_open_fsmap_file(tmp_path: pathlib.Path) -> None:
    min_fsspec_with_async_wrapper = parse_version("2024.12.0")
    current_version = parse_version(fsspec.__version__)

    fs = fsspec.filesystem("file", auto_mkdir=True)
    mapper = fs.get_mapper(tmp_path)

    if current_version < min_fsspec_with_async_wrapper:
        # Expect ImportError for older versions
        with pytest.raises(
            ImportError,
            match=r"The filesystem .* is synchronous, and the required AsyncFileSystemWrapper is not available.*",
        ):
            array_roundtrip(mapper)
    else:
        # Newer versions should work
        array_roundtrip(mapper)


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_open_fsmap_file_raises(tmp_path: pathlib.Path) -> None:
    fsspec = pytest.importorskip("fsspec.implementations.local")
    fs = fsspec.LocalFileSystem(auto_mkdir=False)
    mapper = fs.get_mapper(tmp_path)
    with pytest.raises(FileNotFoundError, match="No such file or directory: .*"):
        array_roundtrip(mapper)


@pytest.mark.parametrize("asynchronous", [True, False])
def test_open_fsmap_s3(asynchronous: bool, endpoint_url: str) -> None:
    s3_filesystem = s3fs.S3FileSystem(
        asynchronous=asynchronous, endpoint_url=endpoint_url, anon=False
    )
    mapper = s3_filesystem.get_mapper(f"s3://{test_bucket_name}/map/foo/")
    array_roundtrip(mapper)


def test_open_s3map_raises(endpoint_url: str) -> None:
    with pytest.raises(TypeError, match="Unsupported type for store_like:.*"):
        zarr.open(store=0, mode="w", shape=(3, 3))
    s3_filesystem = s3fs.S3FileSystem(asynchronous=True, endpoint_url=endpoint_url, anon=False)
    mapper = s3_filesystem.get_mapper(f"s3://{test_bucket_name}/map/foo/")
    with pytest.raises(
        ValueError, match="'path' was provided but is not used for FSMap store_like objects"
    ):
        zarr.open(store=mapper, path="bar", mode="w", shape=(3, 3))
    with pytest.raises(
        TypeError,
        match="'storage_options' is only used when the store is passed as an FSSpec URI string.",
    ):
        zarr.open(store=mapper, storage_options={"anon": True}, mode="w", shape=(3, 3))


async def test_list_dir_http_yields_only_children(tmp_path: pathlib.Path) -> None:
    """list_dir over HTTP yields each direct child once, by bare name.

    An HTTP listing is scraped from an HTML index page, whose links include the site
    root, the parent, in-page anchors, queries, "./" relative links, and directories
    with a trailing "/".
    Regression test for https://github.com/zarr-developers/zarr-python/issues/3575,
    where the site-root link surfaced as a group member named "".
    """
    pytest.importorskip("aiohttp")
    links = [
        "/",
        "../",
        "./",
        "#",
        "#usage",
        "?sort=name",
        "a/",
        "a",
        "b",
        "./d",
        ".zgroup",
        "/group/c/",
    ]
    group = tmp_path / "group"
    group.mkdir()
    (group / "index.html").write_text(
        "<html><body>"
        + "".join(f'<a href="{link}">{link}</a>' for link in links)
        + "</body></html>"
    )

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

    handler = functools.partial(QuietHandler, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        store = FsspecStore.from_url(f"http://127.0.0.1:{server.server_port}/group")
        try:
            observed = await _collect_aiterator(store.list_dir(""))
        finally:
            store.close()
            server.shutdown()

    assert sorted(observed) == [".zgroup", "a", "b", "c", "d"]


async def test_close_does_not_close_filesystem_session() -> None:
    """close() must not touch the filesystem's session.

    fsspec caches and shares filesystem instances across callers, so the
    session is not the store's to close. HTTP is used because its aiohttp
    session is observably closed for good; s3fs transparently reconnects, which
    would hide a regression. No request is issued — set_session() only
    constructs the session.
    """
    pytest.importorskip("aiohttp")
    store = FsspecStore.from_url("http://example.com/a")
    session = await store.fs.set_session()

    store.close()

    assert not session.closed


async def test_close_does_not_break_a_sibling_store() -> None:
    """Closing one store must not close a session another store is using.

    Two stores from different URLs on one host are handed the same cached
    filesystem; a store that closed it on close() would take the sibling's
    session down too. This is the regression guard for that bug.
    """
    pytest.importorskip("aiohttp")
    s1 = FsspecStore.from_url("http://example.com/a")
    s2 = FsspecStore.from_url("http://example.com/b")
    session = await s2.fs.set_session()

    s1.close()

    assert not session.closed


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_from_mapper_wraps_sync_filesystem(tmp_path: pathlib.Path) -> None:
    """from_mapper() with a sync fs wraps it in an AsyncFileSystemWrapper."""
    import fsspec as _fsspec
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper

    fs = _fsspec.filesystem("file", auto_mkdir=True)
    mapper = fs.get_mapper(str(tmp_path))
    store = FsspecStore.from_mapper(mapper)
    assert isinstance(store.fs, AsyncFileSystemWrapper)


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
def test_with_read_only_shares_filesystem(tmp_path: pathlib.Path) -> None:
    """with_read_only() returns a store sharing the source's filesystem."""
    source = FsspecStore.from_url(f"file://{tmp_path}", storage_options={"auto_mkdir": False})

    derived = source.with_read_only(read_only=True)

    assert derived.fs is source.fs
    assert derived.read_only
    assert not source.read_only


def test_make_async_preserves_unserializable_storage_options() -> None:
    """A sync instance of an async filesystem whose storage options hold objects that
    cannot round-trip through JSON (e.g. an Azure credential) must still convert.

    See https://github.com/zarr-developers/zarr-python/issues/4220
    """
    pytest.importorskip("aiohttp")
    credential = object()  # stand-in for e.g. azure.identity.DefaultAzureCredential
    sync_fs = fsspec.filesystem("http", client_kwargs={"auth": credential})
    assert sync_fs.async_impl
    assert not sync_fs.asynchronous

    async_fs = _make_async(sync_fs)

    assert async_fs.asynchronous
    assert async_fs.client_kwargs["auth"] is credential


@pytest.mark.parametrize("asynchronous", [True, False])
def test_make_async(asynchronous: bool, endpoint_url: str) -> None:
    s3_filesystem = s3fs.S3FileSystem(
        asynchronous=asynchronous, endpoint_url=endpoint_url, anon=False
    )
    fs = _make_async(s3_filesystem)
    assert fs.asynchronous


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
async def test_delete_dir_wrapped_filesystem(tmp_path: Path) -> None:
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
    from fsspec.implementations.local import LocalFileSystem

    wrapped_fs = AsyncFileSystemWrapper(LocalFileSystem(auto_mkdir=True))
    store = FsspecStore(wrapped_fs, read_only=False, path=f"{tmp_path}/test/path")

    assert isinstance(store.fs, AsyncFileSystemWrapper)
    assert store.fs.asynchronous

    await store.set("zarr.json", cpu.Buffer.from_bytes(b"root"))
    await store.set("foo-bar/zarr.json", cpu.Buffer.from_bytes(b"root"))
    await store.set("foo/zarr.json", cpu.Buffer.from_bytes(b"bar"))
    await store.set("foo/c/0", cpu.Buffer.from_bytes(b"chunk"))
    await store.delete_dir("foo")
    assert await store.exists("zarr.json")
    assert await store.exists("foo-bar/zarr.json")
    assert not await store.exists("foo/zarr.json")
    assert not await store.exists("foo/c/0")


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
async def test_with_read_only_auto_mkdir(tmp_path: Path) -> None:
    """
    Test that creating a read-only copy of a store backed by the local file system does not error
    if auto_mkdir is False.
    """

    store_w = FsspecStore.from_url(f"file://{tmp_path}", storage_options={"auto_mkdir": False})
    _ = store_w.with_read_only()


@pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)
async def test_memory_scheme() -> None:
    """Test that the "memory" scheme creates a `MemoryFileSystem`-backed store"""
    store = await make_store("memory://test")
    assert isinstance(store, FsspecStore)
    assert store.fs.protocol == "memory"


# Protocol names for the filesystems below. fsspec reads a word at the head of a chained
# URL as a protocol only if it is a built-in protocol name or all lowercase letters.
SYNC_PROTOCOL = "zarrtestsync"
ASYNC_PROTOCOL = "zarrtestasync"


class _SyncStrictFS(fsspec.AbstractFileSystem):  # type: ignore[misc, name-defined]
    """A sync filesystem that, like `SFTPFileSystem`, rejects `asynchronous`."""

    protocol = SYNC_PROTOCOL
    async_impl = False

    def __init__(self, **kwargs: Any) -> None:
        if "asynchronous" in kwargs:
            raise TypeError("unexpected keyword argument 'asynchronous'")
        super().__init__(**kwargs)


class _AsyncFS(fsspec_asyn.AsyncFileSystem):  # type: ignore[misc, name-defined]
    protocol = ASYNC_PROTOCOL
    async_impl = True


@pytest.fixture
def registered_test_filesystems(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register `_SyncStrictFS` and `_AsyncFS` with fsspec for one test."""
    monkeypatch.setitem(fsspec_registry._registry, SYNC_PROTOCOL, _SyncStrictFS)
    monkeypatch.setitem(fsspec_registry._registry, ASYNC_PROTOCOL, _AsyncFS)


LocalFileSystem = fsspec.get_filesystem_class("file")

requires_async_wrapper = pytest.mark.skipif(
    parse_version(fsspec.__version__) < parse_version("2024.12.0"),
    reason="No AsyncFileSystemWrapper",
)


@pytest.mark.usefixtures("registered_test_filesystems")
@pytest.mark.parametrize(
    ("url", "storage_options", "fs_type"),
    [
        pytest.param(
            f"{SYNC_PROTOCOL}://bucket/data.zarr",
            {},
            _SyncStrictFS,
            id="sync-url",
            marks=requires_async_wrapper,
        ),
        pytest.param(
            f"{SYNC_PROTOCOL}::memory://bucket/data.zarr",
            {},
            _SyncStrictFS,
            id="sync-chained",
            marks=requires_async_wrapper,
        ),
        pytest.param(
            "bucket/data.zarr",
            {"protocol": SYNC_PROTOCOL},
            _SyncStrictFS,
            id="sync-protocol-option",
            marks=requires_async_wrapper,
        ),
        pytest.param(
            f"{SYNC_PROTOCOL}::memory://bucket/data.zarr",
            {"protocol": ASYNC_PROTOCOL},
            _SyncStrictFS,
            id="sync-chained-protocol-option",
            marks=requires_async_wrapper,
        ),
        pytest.param(
            "a::memory://bucket/data.zarr",
            {},
            LocalFileSystem,
            id="chain-head-is-path",
            marks=requires_async_wrapper,
        ),
        pytest.param(
            pathlib.Path("bucket/data.zarr"),
            {},
            LocalFileSystem,
            id="path-object",
            marks=requires_async_wrapper,
        ),
        pytest.param(f"{ASYNC_PROTOCOL}://bucket/data.zarr", {}, _AsyncFS, id="async-url"),
        pytest.param(
            f"{ASYNC_PROTOCOL}::memory://bucket/data.zarr", {}, _AsyncFS, id="async-chained"
        ),
        pytest.param(
            "bucket/data.zarr", {"protocol": ASYNC_PROTOCOL}, _AsyncFS, id="async-protocol-option"
        ),
    ],
)
def test_from_url_asynchronous(
    url: str | pathlib.Path, storage_options: dict[str, Any], fs_type: type[Any]
) -> None:
    """
    `from_url` passes `asynchronous=True` only to an async filesystem, and wraps a sync one.

    Regression test for https://github.com/zarr-developers/zarr-python/issues/3576.
    """
    given = dict(storage_options)
    # `from_url` is typed for `str`, but has always accepted a path object too.
    store = FsspecStore.from_url(url, storage_options=storage_options)  # type: ignore[arg-type]
    assert storage_options == given
    assert store.fs.asynchronous
    # A wrapped sync filesystem is the wrapper's `sync_fs`.
    assert isinstance(getattr(store.fs, "sync_fs", store.fs), fs_type)


@pytest.mark.usefixtures("registered_test_filesystems")
def test_from_url_async_filesystem_explicit_asynchronous_false() -> None:
    """`from_url` keeps an explicit `asynchronous=False`, and warns."""
    with pytest.warns(ZarrUserWarning, match=r"was not created with `asynchronous=True`"):
        store = FsspecStore.from_url(
            f"{ASYNC_PROTOCOL}://bucket/data.zarr", storage_options={"asynchronous": False}
        )
    assert isinstance(store.fs, _AsyncFS)
    assert not store.fs.asynchronous


def _v3_uint8_array_meta_json() -> str:
    return json.dumps(
        {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "data_type": "uint8",
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {},
        }
    )


async def test_from_url_reference_http_end_to_end(tmp_path: pathlib.Path) -> None:
    """
    `FsspecStore.from_url` configures `ReferenceFileSystem` remote options as async
    while keeping `target_options` synchronous for loading the reference file.

    Regression test for https://github.com/zarr-developers/zarr-python/issues/2946.
    """
    pytest.importorskip("aiohttp")
    from fsspec.implementations.http import HTTPFileSystem

    # Clear cached HTTPFileSystem instances bound to closed event loops from earlier async tests.
    HTTPFileSystem.clear_instance_cache()
    expected = np.array([10, 20, 30, 40], dtype="uint8")
    (tmp_path / "chunk.bin").write_bytes(expected.tobytes())

    seen_headers: dict[str, dict[str, str]] = {}

    class RecordingHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_headers[self.path] = {k.lower(): v for k, v in self.headers.items()}
            super().do_GET()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    handler = functools.partial(RecordingHandler, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        array_meta = _v3_uint8_array_meta_json()
        ref_doc = {
            "version": 1,
            "refs": {
                "zarr.json": array_meta,
                "c/0": [f"{base_url}/chunk.bin", 0, 4],
            },
        }
        tmpl_doc = {
            "version": 1,
            "templates": {"u": f"{base_url}/chunk.bin"},
            "refs": {
                "zarr.json": array_meta,
                "c/0": ["{{u}}", 0, 4],
            },
        }
        (tmp_path / "test.grib.ref").write_text(json.dumps(ref_doc), encoding="utf-8")
        (tmp_path / "refs.json").write_text(json.dumps(ref_doc), encoding="utf-8")
        (tmp_path / "refs_tmpl.json").write_text(json.dumps(tmpl_doc), encoding="utf-8")

        try:
            for url in (
                f"reference::{base_url}/test.grib.ref",
                f"reference::{base_url}/refs_tmpl.json",
                f"reference::simplecache::{base_url}/refs.json",
            ):
                store = FsspecStore.from_url(url, read_only=True)
                assert store.fs.asynchronous
                assert store.fs.fss["http"].asynchronous
                arr = await zarr.api.asynchronous.open_array(store=store, mode="r")
                np.testing.assert_array_equal(await arr.getitem(slice(None)), expected)

            # Top-level synchronous open_array (the path xarray uses) works without options.
            # Clear cache around the sync call because it runs on zarr's background loop.
            HTTPFileSystem.clear_instance_cache()
            sync_arr = zarr.open_array(f"reference::{base_url}/test.grib.ref", mode="r")
            np.testing.assert_array_equal(sync_arr[:], expected)
            HTTPFileSystem.clear_instance_cache()

            # User-supplied target_options and remote_options are preserved and unmutated.
            seen_headers.clear()
            storage_options: dict[str, Any] = {
                "fo": f"{base_url}/refs.json",
                "target_protocol": "http",
                "target_options": {"headers": {"X-Target": "target-val"}},
                "remote_options": {"headers": {"X-Remote": "remote-val"}},
            }
            snapshot = copy.deepcopy(storage_options)
            store = FsspecStore.from_url(
                "reference://", storage_options=storage_options, read_only=True
            )
            assert storage_options == snapshot
            assert store.fs.asynchronous
            assert store.fs.fss["http"].asynchronous
            arr = await zarr.api.asynchronous.open_array(store=store, mode="r")
            np.testing.assert_array_equal(await arr.getitem(slice(None)), expected)
            assert seen_headers["/refs.json"].get("x-target") == "target-val"
            assert seen_headers["/chunk.bin"].get("x-remote") == "remote-val"

            # Explicit target_options={"asynchronous": False} stays synchronous and unmutated.
            target_async_opts: dict[str, Any] = {
                "fo": f"{base_url}/refs.json",
                "target_options": {"asynchronous": False},
            }
            target_snapshot = copy.deepcopy(target_async_opts)
            store = FsspecStore.from_url(
                "reference://", storage_options=target_async_opts, read_only=True
            )
            assert target_async_opts == target_snapshot
            assert store.fs.asynchronous
            assert store.fs.fss["http"].asynchronous
        finally:
            HTTPFileSystem.clear_instance_cache()
            server.shutdown()


def test_from_url_reference_https_chained_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `FsspecStore.from_url("reference::https://...")` keeps target loading sync
    and initializes the remote `https` filesystem with `asynchronous=True`.

    Regression test for https://github.com/zarr-developers/zarr-python/issues/2946.
    """
    pytest.importorskip("aiohttp")
    from fsspec.implementations.http import HTTPFileSystem

    ref_payload = json.dumps(
        {
            "version": 1,
            "refs": {
                "zarr.json": _v3_uint8_array_meta_json(),
                "c/0": ["https://example.invalid/chunk.bin", 0, 4],
            },
        }
    ).encode()
    observed_target_async: list[bool] = []

    def fake_open(self: Any, path: str, mode: str = "rb", **kwargs: Any) -> io.BytesIO:
        observed_target_async.append(bool(self.asynchronous))
        return io.BytesIO(ref_payload)

    monkeypatch.setattr(HTTPFileSystem, "_open", fake_open)
    store = FsspecStore.from_url("reference::https://example.invalid/refs.json")
    assert observed_target_async == [False]
    assert store.fs.asynchronous
    assert isinstance(store.fs.fss["https"], HTTPFileSystem)
    assert store.fs.fss["https"].asynchronous


@requires_async_wrapper
async def test_from_url_reference_local_and_memory_chained(tmp_path: pathlib.Path) -> None:
    """Chained `reference::file://` and `reference::memory://` stores read sync chunks."""
    expected = np.array([10, 20, 30, 40], dtype="uint8")
    chunk_file = tmp_path / "chunk.bin"
    chunk_file.write_bytes(expected.tobytes())
    array_meta = _v3_uint8_array_meta_json()

    local_ref_file = tmp_path / "refs_local.json"
    local_ref_file.write_text(
        json.dumps(
            {
                "version": 1,
                "refs": {"zarr.json": array_meta, "c/0": [chunk_file.as_posix(), 0, 4]},
            }
        ),
        encoding="utf-8",
    )
    local_store = FsspecStore.from_url(f"reference::file://{local_ref_file.as_posix()}")
    assert local_store.fs.asynchronous
    local_arr = await zarr.api.asynchronous.open_array(store=local_store, mode="r")
    np.testing.assert_array_equal(await local_arr.getitem(slice(None)), expected)

    mem_fs = fsspec.filesystem("memory")
    mem_prefix = "zarr_test_ref_2946"
    mem_chunk = f"{mem_prefix}/chunk.bin"
    mem_refs = f"{mem_prefix}/refs.json"
    mem_fs.pipe_file(mem_chunk, expected.tobytes())
    mem_fs.pipe_file(
        mem_refs,
        json.dumps(
            {
                "version": 1,
                "refs": {"zarr.json": array_meta, "c/0": [f"memory://{mem_chunk}", 0, 4]},
            }
        ).encode(),
    )
    try:
        mem_store = FsspecStore.from_url(f"reference::memory://{mem_refs}")
        assert mem_store.fs.asynchronous
        mem_arr = await zarr.api.asynchronous.open_array(store=mem_store, mode="r")
        np.testing.assert_array_equal(await mem_arr.getitem(slice(None)), expected)
    finally:
        mem_fs.rm(mem_prefix, recursive=True)


@pytest.mark.usefixtures("registered_test_filesystems")
def test_from_url_reference_options_and_protocols(tmp_path: pathlib.Path) -> None:
    """
    `from_url` handles explicit `remote_protocol`, nested per-protocol options,
    explicit `fs`, and explicit `asynchronous=False` without mutating caller dicts.
    """
    pytest.importorskip("aiohttp")
    from fsspec.implementations.http import HTTPFileSystem

    group_json = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    inline_ref = {"version": 1, "refs": {"zarr.json": group_json}}
    https_ref = {
        "version": 1,
        "refs": {"zarr.json": group_json, "c/0": ["https://example.invalid/chunk.bin", 0, 4]},
    }
    ref_file = tmp_path / "refs_https.json"
    ref_file.write_text(json.dumps(https_ref), encoding="utf-8")

    # Strict sync remote_protocol must not receive asynchronous=True.
    sync_remote_opts: dict[str, Any] = {"fo": inline_ref, "remote_protocol": SYNC_PROTOCOL}
    store_sync_remote = FsspecStore.from_url("reference://", storage_options=sync_remote_opts)
    assert store_sync_remote.fs.asynchronous
    assert sync_remote_opts == {"fo": inline_ref, "remote_protocol": SYNC_PROTOCOL}

    # Explicit async remote_protocol receives asynchronous=True.
    async_remote_opts: dict[str, Any] = {"fo": inline_ref, "remote_protocol": "https"}
    store_async_remote = FsspecStore.from_url("reference://", storage_options=async_remote_opts)
    assert store_async_remote.fs.asynchronous
    assert store_async_remote.fs.fss["https"].asynchronous
    assert async_remote_opts == {"fo": inline_ref, "remote_protocol": "https"}

    # Per-protocol nested options in a chained URL are preserved and unmutated.
    nested_opts: dict[str, Any] = {
        "reference": {"remote_options": {"headers": {"X-Nested": "1"}}},
    }
    nested_snapshot = copy.deepcopy(nested_opts)
    store_nested = FsspecStore.from_url(
        f"reference::file://{ref_file.as_posix()}", storage_options=nested_opts
    )
    assert nested_opts == nested_snapshot
    assert store_nested.fs.asynchronous
    assert store_nested.fs.fss["https"].asynchronous
    assert store_nested.fs.storage_options["remote_options"] == {
        "headers": {"X-Nested": "1"},
        "asynchronous": True,
    }

    # Explicit remote_options={"asynchronous": False} is respected, not overwritten.
    explicit_remote_false: dict[str, Any] = {
        "fo": inline_ref,
        "remote_options": {"asynchronous": False},
    }
    explicit_snapshot = copy.deepcopy(explicit_remote_false)
    store_explicit_remote = FsspecStore.from_url(
        "reference://", storage_options=explicit_remote_false
    )
    assert explicit_remote_false == explicit_snapshot
    assert store_explicit_remote.fs.storage_options["remote_options"] == {"asynchronous": False}

    # Explicit asynchronous=False (top-level or per-protocol) keeps remote sync and warns.
    for url, opts in (
        ("reference://", {"fo": https_ref, "asynchronous": False}),
        (f"reference::file://{ref_file.as_posix()}", {"reference": {"asynchronous": False}}),
    ):
        snap = copy.deepcopy(opts)
        with pytest.warns(ZarrUserWarning, match=r"was not created with `asynchronous=True`"):
            store_false = FsspecStore.from_url(url, storage_options=opts)
        assert opts == snap
        assert not store_false.fs.asynchronous
        assert not store_false.fs.fss["https"].asynchronous

    # Explicit sync `fs` instance is converted to async; already-async `fs` is kept as-is.
    # HTTPFileSystem.protocol is ("http", "https"), so ReferenceFileSystem keys it under "http".
    sync_http = HTTPFileSystem(asynchronous=False)
    fs_opts: dict[str, Any] = {"fo": https_ref, "fs": sync_http}
    store_converted_fs = FsspecStore.from_url("reference://", storage_options=fs_opts)
    assert fs_opts["fs"] is sync_http
    assert store_converted_fs.fs.asynchronous
    assert store_converted_fs.fs.fss["http"].asynchronous

    async_http = HTTPFileSystem(asynchronous=True)
    store_kept_fs = FsspecStore.from_url(
        "reference://", storage_options={"fo": https_ref, "fs": async_http}
    )
    assert store_kept_fs.fs.fss["http"] is async_http


def test_make_async_and_from_mapper_reference_filesystem() -> None:
    """
    `_make_async` and `FsspecStore.from_mapper` convert a synchronous
    `ReferenceFileSystem` and its remote filesystem(s) to async mode.
    """
    pytest.importorskip("aiohttp")
    from fsspec.implementations.http import HTTPFileSystem
    from fsspec.implementations.reference import ReferenceFileSystem

    group_json = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    https_ref = {
        "version": 1,
        "refs": {"zarr.json": group_json, "c/0": ["https://example.invalid/chunk.bin", 0, 4]},
    }

    sync_ref = ReferenceFileSystem(fo=https_ref, asynchronous=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ZarrUserWarning)
        store = FsspecStore.from_mapper(sync_ref.get_mapper(""))
    assert store.fs.asynchronous
    assert store.fs.fss["https"].asynchronous

    remote_opts: dict[str, Any] = {"asynchronous": False, "headers": {"X-A": "1"}}
    sync_ref_with_opts = ReferenceFileSystem(
        fo=https_ref, asynchronous=False, remote_options=remote_opts
    )
    converted = _make_async(sync_ref_with_opts)
    assert remote_opts == {"asynchronous": False, "headers": {"X-A": "1"}}
    assert converted.asynchronous
    assert converted.fss["https"].asynchronous
    assert converted.storage_options["remote_options"] == {
        "asynchronous": True,
        "headers": {"X-A": "1"},
    }

    sync_ref_with_fs = ReferenceFileSystem(
        fo=https_ref, asynchronous=False, fs=HTTPFileSystem(asynchronous=False)
    )
    converted_fs = _make_async(sync_ref_with_fs)
    assert converted_fs.asynchronous
    assert converted_fs.fss["http"].asynchronous
