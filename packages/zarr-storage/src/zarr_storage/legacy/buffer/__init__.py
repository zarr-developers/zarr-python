# Generated from src/zarr/buffer/__init__.py by scripts/sync_legacy.py. Change that file, not this one.
"""
Implementations of the Zarr Buffer interface.

See Also
========
zarr.abc.buffer: Abstract base class for the Zarr Buffer interface.
"""

from zarr_storage.legacy.buffer import cpu, gpu
from zarr_storage.legacy.core.buffer import default_buffer_prototype

__all__ = ["cpu", "default_buffer_prototype", "gpu"]
