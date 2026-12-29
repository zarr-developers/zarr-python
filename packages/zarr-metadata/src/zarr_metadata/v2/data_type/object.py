"""The definition of the v2 `object` family, `|O`."""

from __future__ import annotations

from typing import Final

from zarr_metadata.v2._definition import ZarrV2DataTypeDefinition
from zarr_metadata.v2._types.data_type import ZarrV2ObjectConfiguration


def _canonical(configuration: ZarrV2ObjectConfiguration) -> ZarrV2ObjectConfiguration:
    """Return the configuration with its byte order set to `|`.

    `|` means no byte order. NumPy writes it for this type.
    """
    return {**configuration, "byteorder": "|"}


OBJECT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="object", configuration=ZarrV2ObjectConfiguration, canonical=_canonical
)
"""The definition of `|O`, Python objects that a filter encodes.

The fill value may be any JSON value. The canonical byte order is `|`.
"""

__all__ = ["OBJECT_DATA_TYPE_V2", "ZarrV2ObjectConfiguration"]
