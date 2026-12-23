"""The store API of zarr-python 3, and its stores.

The module `zarr.X` is `zarr_storage.legacy.X` here: the store interface (`zarr.abc.store`), the
stores and `StorePath` (`zarr.storage`), and what they build on (buffers, configuration, errors).
This module exports the public names of `zarr.abc.store` and `zarr.storage`.

Until zarr depends on this package, these are copies: a store from here is not an instance of
`zarr.abc.store.Store`, and zarr doesn't accept it. Use `zarr.storage` with zarr.
"""

from zarr_storage.legacy.abc.store import (
    ByteGetter,
    ByteRequest,
    ByteSetter,
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
    SupportsDeleteSync,
    SupportsGetSync,
    SupportsSetSync,
    SupportsSyncStore,
    SyncByteGetter,
    SyncByteSetter,
    set_or_delete,
)
from zarr_storage.legacy.storage import (
    FsspecStore,
    GpuMemoryStore,
    LocalStore,
    LoggingStore,
    ManagedMemoryStore,
    MemoryStore,
    ObjectStore,
    PipelineContext,
    PipelineSegment,
    StoreLike,
    StorePath,
    URLPipeline,
    WrapperStore,
    ZipStore,
)

__all__ = [
    "ByteGetter",
    "ByteRequest",
    "ByteSetter",
    "FsspecStore",
    "GpuMemoryStore",
    "LocalStore",
    "LoggingStore",
    "ManagedMemoryStore",
    "MemoryStore",
    "ObjectStore",
    "OffsetByteRequest",
    "PipelineContext",
    "PipelineSegment",
    "RangeByteRequest",
    "Store",
    "StoreLike",
    "StorePath",
    "SuffixByteRequest",
    "SupportsDeleteSync",
    "SupportsGetSync",
    "SupportsSetSync",
    "SupportsSyncStore",
    "SyncByteGetter",
    "SyncByteSetter",
    "URLPipeline",
    "WrapperStore",
    "ZipStore",
    "set_or_delete",
]
