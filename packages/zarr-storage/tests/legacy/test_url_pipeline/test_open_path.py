"""
URL pipelines through the public open path: `zarr.open_*`, `make_store_path`,
`make_store` and `consolidate_metadata`, rather than the private resolver.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, ClassVar

import pytest

import zarr_storage.legacy.core.sync
import zarr_storage.legacy.registry
from zarr_storage.legacy.abc.url_pipeline import URLPipelineAdapter
from zarr_storage.legacy.errors import URLPipelineError, ZarrUserWarning
from zarr_storage.legacy.registry import register_url_adapter
from zarr_storage.legacy.storage import MemoryStore, PipelineSegment, StorePath, URLPipeline
from zarr_storage.legacy.storage._common import make_store, make_store_path

if TYPE_CHECKING:
    from zarr_storage.legacy.storage import PipelineContext

pytestmark = pytest.mark.usefixtures("clean_url_adapter_registry")


class ClosingStore(MemoryStore):
    """A memory store that records how often it is closed."""

    closes: ClassVar[list[ClosingStore]] = []

    def close(self) -> None:
        ClosingStore.closes.append(self)
        super().close()


class RecordingAdapter(URLPipelineAdapter):
    """Records each call; returns a fresh `ClosingStore` honoring `read_only`."""

    calls: ClassVar[list[PipelineContext]] = []
    read_only_store: ClassVar[bool] = False

    @classmethod
    async def open_pipeline_segment(
        cls, segment: PipelineSegment, context: PipelineContext
    ) -> StorePath:
        cls.calls.append(context)
        store = await ClosingStore.open(read_only=cls.read_only_store or context.read_only)
        return StorePath(store, segment.body)


@pytest.fixture
def recording() -> type[RecordingAdapter]:
    RecordingAdapter.calls = []
    RecordingAdapter.read_only_store = False
    ClosingStore.closes = []
    register_url_adapter("rec", RecordingAdapter)
    return RecordingAdapter


class TestModeValidation:
    async def test_invalid_mode_rejected_for_plain_stores(self) -> None:
        with pytest.raises(ValueError, match="Invalid mode"):
            await make_store_path({}, mode="bogus")  # type: ignore[arg-type]


class TestStoresClosedOnError:
    async def test_make_store_residual_path(self, recording: type[RecordingAdapter]) -> None:
        with pytest.raises(URLPipelineError, match="path inside a store"):
            await make_store(URLPipeline.from_url("memory:|rec:sub"))
        assert len(ClosingStore.closes) == 1


class TestFormatSegments:
    @pytest.mark.parametrize("url", ["zarr3:", "zarr2:/data|zarr3:", "zarr:x|rec:", "ZARR3:"])
    def test_format_scheme_cannot_be_root(self, url: str) -> None:
        with pytest.raises(URLPipelineError, match="cannot be the root"):
            URLPipeline.from_url(url)

    @pytest.mark.parametrize("body", ["../x", "a/../../x", "./x", "a/./b"])
    def test_node_path_dot_segments_rejected_at_parse(self, body: str) -> None:
        with pytest.raises(URLPipelineError, match="node path of a format segment"):
            URLPipeline.from_url(f"memory:|zarr3:{body}")

    def test_zarr_segment_must_be_last(self) -> None:
        with pytest.raises(URLPipelineError, match="must be the last segment"):
            URLPipeline.from_url("memory:|zarr:|rec:")


class TestMemoryRoot:
    @pytest.mark.parametrize("body", ["../x", "a/../b", "./a"])
    async def test_dot_segments_rejected(self, body: str) -> None:
        with pytest.raises(URLPipelineError, match=r"'\.' or '\.\.'"):
            await make_store_path(URLPipeline.from_url(f"memory:{body}"))

    @pytest.mark.parametrize("storage_options", [{}, {"anon": True}])
    async def test_storage_options_rejected(self, storage_options: dict[str, object]) -> None:
        with pytest.raises(TypeError, match="'storage_options' was provided but unused"):
            await make_store_path(URLPipeline.from_url("memory:x"), storage_options=storage_options)


class TestRootSchemeCase:
    async def test_uppercase_fsspec_root(self) -> None:
        """fsspec matches protocols case-sensitively, so the root gets the lowercased scheme."""
        pytest.importorskip("fsspec")
        pytest.importorskip("aiohttp")
        from zarr_storage.legacy.storage import FsspecStore

        store_path = await make_store_path(URLPipeline.from_url("HTTPS://example.com/d"))
        assert isinstance(store_path.store, FsspecStore)
        assert store_path.store.path == "https://example.com/d"


class TestRegisterURLAdapter:
    @pytest.mark.parametrize("scheme", ["", "a b", "1abc", "a_b", "zip:"])
    def test_invalid_scheme_rejected(self, scheme: str) -> None:
        with pytest.raises(ValueError, match="not a valid URL scheme"):
            register_url_adapter(scheme, RecordingAdapter)

    @pytest.mark.parametrize("scheme", ["file", "memory", "zarr", "zarr2", "ZARR3"])
    def test_reserved_scheme_rejected(self, scheme: str) -> None:
        with pytest.raises(ValueError, match="handled by zarr-python itself"):
            register_url_adapter(scheme, RecordingAdapter)

    def test_vendor_scheme_accepted(self) -> None:
        register_url_adapter("Vendor.My-Scheme+x", RecordingAdapter)
        assert (
            zarr_storage.legacy.registry._get_url_adapter("vendor.my-scheme+x") is RecordingAdapter
        )

    @pytest.mark.parametrize("scheme", ["foo\n", "\u212aelvin"])
    def test_register_rejects_scheme_tricks(self, scheme: str) -> None:
        with pytest.raises(ValueError, match="not a valid URL scheme"):
            register_url_adapter(scheme, RecordingAdapter)


class TestSegmentValidation:
    @pytest.mark.parametrize(
        ("fields", "error"),
        [
            ((1, "b", None), TypeError),
            (("s", 2, None), TypeError),
            (("s", "b", 3), TypeError),
            (("S3", "b", None), URLPipelineError),
            (("", "b", None), URLPipelineError),
            (("a b", "b", None), URLPipelineError),
            # a hand-built segment obeys the parser's rules, so its url parses back to it
            (("file", "/tmp/a|evil:", None), URLPipelineError),
            (("s3", "//b|zarr3:", None), URLPipelineError),
            (("s3", "//b", "x|evil:"), URLPipelineError),
            (("s3", "//b?q", None), URLPipelineError),
            (("s3", "//b#f", None), URLPipelineError),
            (("s3", "//b", "q#f"), URLPipelineError),
            (("s3", "//b\n", None), URLPipelineError),
            (("s3", "//b ", None), URLPipelineError),
            (("s3", "//b", " "), URLPipelineError),
        ],
    )
    def test_invalid_fields(self, fields: tuple[object, ...], error: type[Exception]) -> None:
        scheme, body, query = fields
        with pytest.raises(error):
            PipelineSegment(scheme=scheme, body=body, query=query)  # type: ignore[arg-type]

    def test_fields_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            PipelineSegment("s3", "//b", None)  # type: ignore[call-arg]

    def test_hand_built_pipe_in_body_cannot_reach_an_adapter(self) -> None:
        with pytest.raises(URLPipelineError, match="cannot contain '|'"):
            URLPipeline((PipelineSegment(scheme="file", body="/tmp/a|evil:", query=None),))


class TestMessages:
    def test_repr_is_the_url(self) -> None:
        assert repr(URLPipeline.from_url("memory:|zarr3:a")) == "URLPipeline('memory:|zarr3:a')"

    def test_invalid_root_scheme_message(self) -> None:
        with pytest.raises(URLPipelineError, match="invalid URL scheme 'a_b'"):
            URLPipeline.from_url("a_b://x")

    @pytest.mark.parametrize("url", ["/a|b", "file:/a#b", " s3://b"])
    def test_no_percent_encoding_advice(self, url: str) -> None:
        with pytest.raises(URLPipelineError) as info:
            URLPipeline.from_url(url)
        assert "%7C" not in str(info.value)
        assert "%23" not in str(info.value)
        assert "%20" not in str(info.value)

    def test_no_adapter_error_does_not_list_installed_schemes(
        self, recording: type[RecordingAdapter]
    ) -> None:
        with pytest.raises(URLPipelineError) as info:
            zarr_storage.legacy.core.sync.sync(
                make_store_path(URLPipeline.from_url("memory:|nope:"))
            )
        assert "rec" not in str(info.value)


class TestSecretsAreRedacted:
    URL = "https://user:pw@h/x?token=SECRET|rec:|zarr2:"

    def test_reprs(self) -> None:
        pipeline = URLPipeline.from_url(self.URL)
        context = zarr_storage.legacy.storage.PipelineContext(
            preceding=pipeline.segments[:1], mode="r", storage_options={"secret": "SECRET"}
        )
        for text in (repr(pipeline), repr(pipeline.segments[0]), repr(context)):
            assert "SECRET" not in text
            assert "pw" not in text
        assert str(pipeline) == self.URL  # str() stays lossless

    @pytest.mark.parametrize(
        "url",
        [
            "https://h/x?token=SECRET| zip:",
            "https://h/x?token=SECRET||zip:",
            "https://h/x?token=SECRET#frag",
            "https://h/x?token=SECRET|zarr3:|zip:",
            "/x?token=SECRET",
            "a_b://x?token=SECRET",
        ],
    )
    def test_parse_errors(self, url: str) -> None:
        with pytest.raises(URLPipelineError) as info:
            URLPipeline.from_url(url)
        assert "SECRET" not in str(info.value)


class TestEntryPointNames:
    @pytest.mark.parametrize("name", ["file", "Memory", "zarr3", "a b", "x\n"])
    def test_unusable_entry_point_names_ignored(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from importlib.metadata import EntryPoint, EntryPoints

        fake = EntryPoints(
            [EntryPoint(name=name, value="nowhere:Adapter", group="zarr.url_adapters")]
        )
        monkeypatch.setattr(zarr_storage.legacy.registry, "get_entry_points", lambda: fake)
        zarr_storage.legacy.registry._url_adapter_registry.lazy_load_list.clear()
        with pytest.warns(ZarrUserWarning, match="ignoring the 'zarr.url_adapters' entry point"):
            zarr_storage.legacy.registry._collect_entrypoints()
        assert zarr_storage.legacy.registry._url_adapter_registry.lazy_load_list == []


class TestLimits:
    def test_hand_built_pipeline_segment_limit(self) -> None:
        segment = PipelineSegment(scheme="w", body="", query=None)
        root = PipelineSegment(scheme="memory", body="", query=None)
        URLPipeline((root, *[segment] * 31))
        with pytest.raises(URLPipelineError, match="1 to 32 segments"):
            URLPipeline((root, *[segment] * 32))


class TestWindowsFileRoots:
    """Windows path rules, checked on any platform by patching `sys.platform`."""

    @pytest.mark.parametrize(
        "url",
        [
            r"file:/\attacker\share\data",
            r"file:///\attacker\share",
            r"file://localhost/\attacker\share",
            r"file:\\attacker\share",
        ],
    )
    async def test_unc_paths_rejected(self, url: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        with pytest.raises(URLPipelineError, match="authority|'//'|absolute local path"):
            await make_store_path(URLPipeline.from_url(url), mode="r")

    @pytest.mark.parametrize(
        "url", [r"file:C:x", r"file:/C:..\x", "file:C:/a/../b", "file:/C:/a:stream"]
    )
    async def test_drive_relative_and_dot_paths_rejected(
        self, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        with pytest.raises(URLPipelineError, match=r"absolute local path|'\.' or '\.\.'|':'"):
            await make_store_path(URLPipeline.from_url(url), mode="r")
