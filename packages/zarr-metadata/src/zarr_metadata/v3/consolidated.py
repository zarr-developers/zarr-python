"""Zarr v3 consolidated metadata types.

Consolidated metadata is embedded in a group's `zarr.json` as the extra field
`consolidated_metadata`. The v3 core spec names that member and fixes its
envelope, `{kind, must_understand, metadata}`. No specification defines the
entries of `metadata`. They follow a convention of the reference Python
implementation and of zarrs. This is a known interoperability extension outside
the core spec.

- `ZarrV3ConsolidatedMetadataEnvelopeJSON` types the envelope, with any JSON as
  the entries.
- `ZarrV3ConsolidatedMetadataJSON` types the entries as the reference
  implementation writes them.
- `CONSOLIDATED_METADATA_EXTRA_FIELD` is the definition that reads a group's
  member as the envelope. `CORE_CONTEXT` holds that definition.
"""

from typing import Any, Final

from zarr_metadata.v3._definition import GroupExtraFieldDefinition
from zarr_metadata.v3._types.consolidated import (
    ZARR_V3_CONSOLIDATED_METADATA_KEY,
    ZarrV3ConsolidatedMetadataEnvelopeJSON,
    ZarrV3ConsolidatedMetadataJSON,
)

CONSOLIDATED_METADATA_EXTRA_FIELD: Final[GroupExtraFieldDefinition[Any]] = (
    GroupExtraFieldDefinition(
        name=ZARR_V3_CONSOLIDATED_METADATA_KEY,
        configuration=ZarrV3ConsolidatedMetadataEnvelopeJSON,
    )
)
"""The definition of a group's `consolidated_metadata` extra field.

It reads the member's value as the envelope the core spec fixes,
`ZarrV3ConsolidatedMetadataEnvelopeJSON`. That type holds the listed documents as
`JSONValue`, and this definition does not read them. `ZarrV3ConsolidatedMetadata`
reads them.
"""


__all__ = [
    "CONSOLIDATED_METADATA_EXTRA_FIELD",
    "ZARR_V3_CONSOLIDATED_METADATA_KEY",
    "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    "ZarrV3ConsolidatedMetadataJSON",
]
