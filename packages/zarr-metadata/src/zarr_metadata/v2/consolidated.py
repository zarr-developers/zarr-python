"""Zarr v2 consolidated metadata types, for the `.zmetadata` document.

`.zmetadata` gathers the metadata documents of a hierarchy into one document. It is a
convention of the reference Python implementation of Zarr v2. The Zarr v2 spec does
not define it.
"""

from collections.abc import Mapping
from typing import Final, Literal

from typing_extensions import TypedDict

from zarr_metadata.v2.array import ZarrV2ZArrayJSON
from zarr_metadata.v2.attributes import ZarrV2ZAttrsJSON
from zarr_metadata.v2.group import ZarrV2ZGroupJSON


class ZarrV2ConsolidatedMetadataJSON(TypedDict):
    """The `.zmetadata` document of a v2 hierarchy.

    `metadata` maps each store key, such as `"foo/bar/.zarray"` or `"foo/.zattrs"`, to
    the document stored at that key. A key is the node's path followed by the name of
    the document. The name gives the type of the value:

    - `<path>/.zarray` -> `ZarrV2ZArrayJSON`
    - `<path>/.zgroup` -> `ZarrV2ZGroupJSON`
    - `<path>/.zattrs` -> `ZarrV2ZAttrsJSON`

    The type does not tie the type of a value to its key. Check the end of the key at
    runtime to narrow the value.

    The document has exactly these two members. The type is not declared closed, but
    `read_consolidated_metadata_v2` reports any other member as a problem.
    """

    zarr_consolidated_format: Literal[1]
    """The version of the consolidated metadata format, `1`."""
    metadata: Mapping[str, ZarrV2ZArrayJSON | ZarrV2ZGroupJSON | ZarrV2ZAttrsJSON]
    """The content of each metadata document in the hierarchy, by its store key.

    `ZarrV2ConsolidatedMetadataJSON` states the type of the value at each key.
    """


ZarrV2ConsolidatedMetadataStoreKey = Literal[".zmetadata"]
"""Literal type of the store key of a v2 hierarchy's `.zmetadata` document."""

ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY: Final[ZarrV2ConsolidatedMetadataStoreKey] = ".zmetadata"
"""The store key of a v2 hierarchy's `.zmetadata` document, relative to its root.

The key is a convention of the reference Python implementation of Zarr v2. The v2
spec does not define it.
"""


__all__ = [
    "ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY",
    "ZarrV2ConsolidatedMetadataJSON",
    "ZarrV2ConsolidatedMetadataStoreKey",
]
