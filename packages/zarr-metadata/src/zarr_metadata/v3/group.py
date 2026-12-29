"""Types of the Zarr v3 group metadata document.

See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#group-metadata
"""

from collections.abc import Mapping
from typing import Final, Literal, NotRequired

from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata.v3._common import ZarrV3ExtensionField


class ZarrV3GroupMetadataJSON(TypedDict, extra_items=ZarrV3ExtensionField):
    """The JSON of a Zarr v3 group metadata document, the `zarr.json` of a group.

    A member the spec does not define is an extra field. Its value is any JSON, typed
    `ZarrV3ExtensionField`.

    See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#group-metadata
    """

    zarr_format: Literal[3]
    """The Zarr format version, `3`."""
    node_type: Literal["group"]
    """The kind of node the document describes, `"group"`."""
    attributes: NotRequired[Mapping[str, JSONValue]]
    """The user attributes, a JSON object with any members.

    A float here may also be NaN or an infinity. These are not JSON. Python's `json`
    module writes them by default as the bare tokens `NaN`, `Infinity` and `-Infinity`.
    """


ZarrV3GroupMetadataStoreKey = Literal["zarr.json"]
"""The type of the store key of a v3 group's metadata document, `"zarr.json"`.

The same literal as `ZarrV3ArrayMetadataStoreKey`.
"""

ZARR_V3_GROUP_METADATA_STORE_KEY: Final[ZarrV3GroupMetadataStoreKey] = "zarr.json"
"""The store key of a v3 group's metadata document, `"zarr.json"`.

A v3 array's metadata document has the same key. The document's `node_type` member
distinguishes a group from an array.
"""


__all__ = [
    "ZARR_V3_GROUP_METADATA_STORE_KEY",
    "ZarrV3GroupMetadataJSON",
    "ZarrV3GroupMetadataStoreKey",
]
