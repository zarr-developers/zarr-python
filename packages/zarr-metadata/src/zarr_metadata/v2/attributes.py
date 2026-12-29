"""Types for `.zattrs`, the user attributes document of a Zarr v2 node.

See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
"""

from collections.abc import Mapping
from typing import Final, Literal

from zarr_metadata._common import JSONValue

ZarrV2ZAttrsJSON = Mapping[str, JSONValue]
"""The `.zattrs` document of a v2 array or group, as stored.

A JSON object of user-defined attributes. This type does not constrain the names or
values of its members. The members the spec defines for a node are in the sibling
`.zarray` or `.zgroup` document (`ZarrV2ZArrayJSON`, `ZarrV2ZGroupJSON`).

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330
"""


ZarrV2AttributesStoreKey = Literal[".zattrs"]
"""Literal type of the store key of a v2 node's `.zattrs` document."""

ZARR_V2_ATTRIBUTES_STORE_KEY: Final[ZarrV2AttributesStoreKey] = ".zattrs"
"""The store key of a v2 node's `.zattrs` document, relative to the node's path.

Arrays and groups both store their attributes under this key.
"""


__all__ = [
    "ZARR_V2_ATTRIBUTES_STORE_KEY",
    "ZarrV2AttributesStoreKey",
    "ZarrV2ZAttrsJSON",
]
