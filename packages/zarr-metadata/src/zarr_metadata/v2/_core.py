"""The context this package provides for Zarr v2."""

from __future__ import annotations

from typing import Final

from zarr_metadata.v2._context import ZarrV2Context
from zarr_metadata.v2.codec import CODECS_V2
from zarr_metadata.v2.data_type import DATA_TYPES_V2

CORE_V2_CONTEXT: Final = ZarrV2Context(data_types=DATA_TYPES_V2, codecs=CODECS_V2)
"""The context of every v2 definition this package provides.

It holds the data types that zarr-python 2.x writes and the codecs that
numcodecs 0.16 configures. It is the default `context` of the functions that
read v2 metadata.
"""

RENAMED_CONTEXTS_V2: Final = {"CORE_V2": ("CORE_V2_CONTEXT", CORE_V2_CONTEXT)}
"""The deprecated name `CORE_V2`, mapped to the current name and the context."""

__all__ = ["CORE_V2_CONTEXT", "RENAMED_CONTEXTS_V2"]
