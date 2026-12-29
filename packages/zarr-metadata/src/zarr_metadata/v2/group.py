"""The JSON types of Zarr v2 group metadata, and the store key of `.zgroup`.

`ZarrV2ZGroupJSON` is the `.zgroup` document that a store holds.
`ZarrV2GroupMetadataJSON` is that document with the attributes of the group's `.zattrs`
document folded in. `ZARR_V2_GROUP_METADATA_STORE_KEY` is the store key `.zgroup`.

See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
"""

from collections.abc import Mapping
from typing import Final, Literal, NotRequired

from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue


class ZarrV2ZGroupJSON(TypedDict, closed=True):
    """The `.zgroup` document of a Zarr v2 group.

    The store key is `<path>/.zgroup`. The spec defines one member, `zarr_format`, and
    forbids others
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L306-L313).
    User attributes are in the sibling `.zattrs` document, typed by `ZarrV2ZAttrsJSON`.
    They are not part of this type.

    See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
    """

    zarr_format: Literal[2]
    """The Zarr format version, `2`."""


class ZarrV2GroupMetadataJSON(TypedDict, closed=True):
    """A Zarr v2 group's `.zgroup` document with its `.zattrs` attributes folded in.

    No store holds this form. A store holds two documents: `.zgroup`, with the
    `zarr_format` member
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L306-L313),
    and `.zattrs`, with the user attributes
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330).
    This type folds them into one object that holds the whole metadata of a v2 group. To
    read or write the stored documents, use `ZarrV2ZGroupJSON` and `ZarrV2ZAttrsJSON`.

    The type is closed. `.zgroup` holds no other members ("Other keys MUST NOT be
    present",
    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313),
    and `attributes` is the only member folded in.

    See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
    """

    zarr_format: Literal[2]
    """The Zarr format version, `2`."""
    attributes: NotRequired[Mapping[str, JSONValue]]
    """User attributes from the sibling `.zattrs` document, not from `.zgroup`.

    Absent when the group has no `.zattrs`. `{}` when `.zattrs` is an empty object.
    """


ZarrV2GroupMetadataStoreKey = Literal[".zgroup"]
"""Literal type of the store key of a v2 group's `ZarrV2ZGroupJSON` document."""

ZARR_V2_GROUP_METADATA_STORE_KEY: Final[ZarrV2GroupMetadataStoreKey] = ".zgroup"
"""The store key `.zgroup`, which holds a v2 group's `ZarrV2ZGroupJSON` document."""


__all__ = [
    "ZARR_V2_GROUP_METADATA_STORE_KEY",
    "ZarrV2GroupMetadataJSON",
    "ZarrV2GroupMetadataStoreKey",
    "ZarrV2ZGroupJSON",
]
