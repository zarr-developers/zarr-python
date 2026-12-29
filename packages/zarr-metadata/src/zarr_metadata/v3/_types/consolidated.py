"""The types of v3 consolidated metadata.

These are the envelope that the core spec fixes, and the listed documents as the
reference implementation writes them. Only types are defined here, and no definition
is imported. `zarr_metadata.v3.consolidated` re-exports these names. It also holds the
definition that reads a group's `consolidated_metadata` member.
"""

from collections.abc import Mapping
from typing import Final, Literal

from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON


class ZarrV3ConsolidatedMetadataEnvelopeJSON(TypedDict, closed=True):
    """The `consolidated_metadata` member of a v3 group document, as the core spec fixes it.

    The spec allows this one extra field on a group, for historical reasons. It fixes
    the envelope: `kind` is `"inline"`, `must_understand` is false and `metadata` is an
    object. The spec leaves the members of `metadata` to the reference implementation.
    Here they are any JSON. `ZarrV3ConsolidatedMetadataJSON` types them as v3 array and
    group documents. `CONSOLIDATED_METADATA_EXTRA_FIELD` reads a group's member as this
    type.

    See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L802-L816
    """

    kind: Literal["inline"]
    """How the documents are carried. Always `"inline"`, in the group's own document."""
    must_understand: Literal[False]
    """Always `false`. A reader that does not recognize consolidated metadata may ignore it."""
    metadata: Mapping[str, JSONValue]
    """The listed documents, by each node's path from the group, as any JSON."""


class ZarrV3ConsolidatedMetadataJSON(TypedDict, closed=True):
    """The `consolidated_metadata` member that the reference implementation writes.

    It has the members of `ZarrV3ConsolidatedMetadataEnvelopeJSON`. Each member of
    `metadata` is typed as a v3 array or group document. A v2 document is not allowed. A
    listed group may carry its own `consolidated_metadata` member. No specification
    defines the listed documents. `CONSOLIDATED_METADATA_EXTRA_FIELD` reads a group's
    member as the envelope type, not as this one. `ZarrV3ConsolidatedMetadata` reads the
    listed documents.

    See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L802-L816
    """

    kind: Literal["inline"]
    """How the documents are carried. Always `"inline"`, in the group's own document."""
    must_understand: Literal[False]
    """Always `false`. A reader that does not recognize consolidated metadata may ignore it."""
    metadata: Mapping[str, ZarrV3ArrayMetadataJSON | ZarrV3GroupMetadataJSON]
    """The metadata document of each node below the group, by its path from the group.

    A path joins its segments with `"/"`, e.g. `"child/grandchild"`.
    """


ZARR_V3_CONSOLIDATED_METADATA_KEY: Final = "consolidated_metadata"
"""The name of the member of a v3 group document that holds consolidated metadata.

It is a member of the group's own `zarr.json`, not a store key. The v2 counterpart,
`.zmetadata`, is a store key. The core spec names the member and fixes its envelope.
The form of the listed documents is a convention of the reference implementation.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L802-L816
"""


__all__ = [
    "ZARR_V3_CONSOLIDATED_METADATA_KEY",
    "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    "ZarrV3ConsolidatedMetadataJSON",
]
