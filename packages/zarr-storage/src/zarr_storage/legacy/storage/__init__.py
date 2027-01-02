# Generated from src/zarr/storage/__init__.py by scripts/sync_legacy.py. Change that file, not this one.
import importlib
import sys
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any

from zarr_storage.legacy.errors import ZarrDeprecationWarning
from zarr_storage.legacy.storage._common import StoreLike, StorePath
from zarr_storage.legacy.storage._fsspec import FsspecStore
from zarr_storage.legacy.storage._local import LocalStore
from zarr_storage.legacy.storage._logging import LoggingStore
from zarr_storage.legacy.storage._memory import GpuMemoryStore, ManagedMemoryStore, MemoryStore
from zarr_storage.legacy.storage._obstore import ObjectStore
from zarr_storage.legacy.storage._url_pipeline import PipelineContext, PipelineSegment, URLPipeline
from zarr_storage.legacy.storage._wrapper import WrapperStore
from zarr_storage.legacy.storage._zip import ZipStore

__all__ = [
    "FsspecStore",
    "GpuMemoryStore",
    "LocalStore",
    "LoggingStore",
    "ManagedMemoryStore",
    "MemoryStore",
    "ObjectStore",
    "PipelineContext",
    "PipelineSegment",
    "StoreLike",
    "StorePath",
    "URLPipeline",
    "WrapperStore",
    "ZipStore",
]


class VerboseModule(ModuleType):
    def __setattr__(self, attr: str, value: Any) -> None:
        if attr == "default_compressor":
            warnings.warn(
                "setting zarr.storage.default_compressor is deprecated, use "
                "zarr.config to configure array.v2_default_compressor "
                "e.g. config.set({'codecs.zstd':'numcodecs.Zstd', 'array.v2_default_compressor.numeric': 'zstd'})",
                ZarrDeprecationWarning,
                stacklevel=2,
            )
        else:
            super().__setattr__(attr, value)

    def __reduce__(self) -> tuple[Callable[[str], ModuleType], tuple[str]]:
        # Serializers such as cloudpickle dispatch on the exact type, so they have no
        # reduce for this subclass. Pickle the module by name instead.
        return importlib.import_module, (self.__name__,)


sys.modules[__name__].__class__ = VerboseModule
