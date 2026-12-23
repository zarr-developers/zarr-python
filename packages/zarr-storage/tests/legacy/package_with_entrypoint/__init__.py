"""A package that advertises buffers and a URL adapter through zarr's entry-point groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zarr_storage.legacy import MemoryStore, StorePath
from zarr_storage.legacy.abc.url_pipeline import URLPipelineAdapter
from zarr_storage.legacy.core import buffer

if TYPE_CHECKING:
    from zarr_storage.legacy import PipelineContext, PipelineSegment


class TestEntrypointBuffer(buffer.Buffer):
    pass


class TestEntrypointNDBuffer(buffer.NDBuffer):
    pass


class TestEntrypointGroup:
    class Buffer(buffer.Buffer):
        pass

    class NDBuffer(buffer.NDBuffer):
        pass


class TestEntrypointURLAdapter(URLPipelineAdapter):
    """URL pipeline adapter discovered via the zarr.url_adapters entry point."""

    @classmethod
    async def open_pipeline_segment(
        cls, segment: PipelineSegment, context: PipelineContext
    ) -> StorePath:
        store = await MemoryStore.open(read_only=context.read_only)
        return StorePath(store, path=segment.body)
