"""Private types for Pydantic's metadata JSON schemas.

These TypedDicts mirror the public document types and omit `ReadOnly` qualifiers
on declaration members because Pydantic warns about them.

The validation schema describes the default context. The serialization schema
also covers documents parsed with a context that has no definitions. If the
serialization type excludes values the model can hold, Pydantic can drop object
members or emit warnings.

A v3 group's validation schema defines the inline `consolidated_metadata`
structure. Its serialization schema accepts this member as an extra field with
any JSON value.

A v2 array's validation schema accepts `dtype` as a string or an array of field
records. Its serialization schema allows any JSON value as an array element.

Pydantic builds a schema from Python types. It cannot embed a JSON Schema that has its
own `$defs`, such as the ones `zarr_metadata.json_schema` writes. The v3 document
schemas are recursive and cannot be inlined either.
`test_the_pydantic_schema_agrees_with_the_package_schema` checks that the two schemas
accept the same documents.
"""

from __future__ import annotations

from collections.abc import Mapping  # resolved by Pydantic at runtime
from typing import Annotated, Literal, NotRequired

from annotated_types import MinLen
from pydantic import Field
from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue, ZarrV3ExtensionName
from zarr_metadata.v2.codec import (  # resolved by Pydantic at runtime
    ZarrV2CodecMetadata,
)
from zarr_metadata.v2.data_type import (  # resolved by Pydantic at runtime
    ZarrV2DataTypeMetadata,
)

NonNegativeInt = Annotated[int, Field(ge=0)]
ExtensionName = ZarrV3ExtensionName
"""An extension name that `well_named` accepts.

The schema pydantic generates from it rejects the names the reader rejects. The type
carries the pattern as a `Pattern`, which pydantic writes into the schema unchanged.
"""


class ZarrV3NamedConfigJSON(TypedDict, closed=True):
    """Closed v3 named configuration of a codec or a storage transformer.

    `must_understand` may be `false` here.
    """

    name: ExtensionName
    configuration: NotRequired[Mapping[str, JSONValue]]
    must_understand: NotRequired[bool]


class ZarrV3MandatoryNamedConfigJSON(TypedDict, closed=True):
    """Closed v3 named configuration of a data type, chunk grid or chunk key encoding.

    `must_understand` may only be `true` here.
    """

    name: ExtensionName
    configuration: NotRequired[Mapping[str, JSONValue]]
    must_understand: NotRequired[Literal[True]]


ZarrV3DeclarationJSON = ExtensionName | ZarrV3NamedConfigJSON
ZarrV3MandatoryDeclarationJSON = ExtensionName | ZarrV3MandatoryNamedConfigJSON
ZarrV3CodecPipelineJSON = Annotated[tuple[ZarrV3DeclarationJSON, ...], MinLen(1)]
ZarrV2FilterPipelineJSON = tuple[ZarrV2CodecMetadata, ...]


class ZarrV3ArrayMetadataJSON(TypedDict, extra_items=JSONValue):
    """Schema input for a v3 array document, open to extra fields of any JSON value."""

    zarr_format: Literal[3]
    node_type: Literal["array"]
    data_type: ZarrV3MandatoryDeclarationJSON
    shape: tuple[NonNegativeInt, ...]
    chunk_grid: ZarrV3MandatoryDeclarationJSON
    chunk_key_encoding: ZarrV3MandatoryDeclarationJSON
    fill_value: JSONValue
    codecs: ZarrV3CodecPipelineJSON
    attributes: NotRequired[Mapping[str, JSONValue]]
    storage_transformers: NotRequired[tuple[ZarrV3DeclarationJSON, ...]]
    dimension_names: NotRequired[tuple[str | None, ...]]


class ZarrV3ConsolidatedMetadataEnvelopeJSON(TypedDict, closed=True):
    """Schema input for the `consolidated_metadata` member of a v3 group document.

    Closed. Each member of `metadata` may be any JSON value.
    """

    kind: Literal["inline"]
    must_understand: Literal[False]
    metadata: Mapping[str, JSONValue]


class ZarrV3ConsolidatedMetadataJSON(TypedDict, closed=True):
    """Schema input for a v3 inline consolidated-metadata declaration read on its own.

    Closed. Each member of `metadata` is a v3 array document or a v3 group document.
    """

    kind: Literal["inline"]
    must_understand: Literal[False]
    metadata: Mapping[str, ZarrV3ArrayMetadataJSON | ZarrV3GroupMetadataJSON]


class ZarrV3GroupMetadataJSON(TypedDict, extra_items=JSONValue):
    """Schema input for a v3 group document, open to extra fields of any JSON value."""

    zarr_format: Literal[3]
    node_type: Literal["group"]
    attributes: NotRequired[Mapping[str, JSONValue]]
    consolidated_metadata: NotRequired[ZarrV3ConsolidatedMetadataEnvelopeJSON]


class ZarrV3WrittenGroupMetadataJSON(TypedDict, extra_items=JSONValue):
    """Serialization schema for v3 group metadata.

    Pydantic treats `consolidated_metadata` as an extra field and preserves its
    complete JSON value.
    """

    zarr_format: Literal[3]
    node_type: Literal["group"]
    attributes: NotRequired[Mapping[str, JSONValue]]


class ZarrV3WrittenConsolidatedMetadataJSON(TypedDict, closed=True):
    """Closed serialization schema for v3 inline consolidated metadata.

    Each entry in `metadata` uses the serialization schema for a v3 array or group.
    """

    kind: Literal["inline"]
    must_understand: Literal[False]
    metadata: Mapping[str, ZarrV3ArrayMetadataJSON | ZarrV3WrittenGroupMetadataJSON]


class ZarrV2ArrayMetadataJSON(TypedDict, extra_items=JSONValue):
    """Schema input for a v2 array document merged with its attributes.

    Open to other members. The v2 spec says other keys "SHOULD NOT be present ... and
    SHOULD be ignored by implementations"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).
    `ZarrV2GroupMetadataJSON` is closed, because the spec says "MUST NOT" for the group
    document
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313).
    """

    zarr_format: Literal[2]
    shape: tuple[NonNegativeInt, ...]
    chunks: tuple[NonNegativeInt, ...]
    dtype: ZarrV2DataTypeMetadata
    compressor: ZarrV2CodecMetadata | None
    fill_value: JSONValue
    order: Literal["C", "F"]
    filters: ZarrV2FilterPipelineJSON | None
    dimension_separator: NotRequired[Literal[".", "/"]]
    attributes: NotRequired[Mapping[str, JSONValue]]


class ZarrV2WrittenArrayMetadataJSON(TypedDict, extra_items=JSONValue):
    """Serialization schema for v2 array metadata merged with its attributes.

    `dtype` accepts a string or an array of JSON values so Pydantic can preserve
    unclaimed structured data types.
    """

    zarr_format: Literal[2]
    shape: tuple[NonNegativeInt, ...]
    chunks: tuple[NonNegativeInt, ...]
    dtype: str | tuple[JSONValue, ...]
    compressor: ZarrV2CodecMetadata | None
    fill_value: JSONValue
    order: Literal["C", "F"]
    filters: ZarrV2FilterPipelineJSON | None
    dimension_separator: NotRequired[Literal[".", "/"]]
    attributes: NotRequired[Mapping[str, JSONValue]]


class ZarrV2GroupMetadataJSON(TypedDict, closed=True):
    """Schema input for a v2 group document merged with its attributes, closed."""

    zarr_format: Literal[2]
    attributes: NotRequired[Mapping[str, JSONValue]]


class ZarrV2ConsolidatedMetadataJSON(TypedDict, closed=True):
    """Schema input for a v2 consolidated-metadata document.

    Closed. Each member of `metadata` may be any JSON value.
    """

    zarr_consolidated_format: Literal[1]
    metadata: Mapping[str, JSONValue]


__all__ = [
    "ZarrV2ArrayMetadataJSON",
    "ZarrV2ConsolidatedMetadataJSON",
    "ZarrV2GroupMetadataJSON",
    "ZarrV2WrittenArrayMetadataJSON",
    "ZarrV3ArrayMetadataJSON",
    "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    "ZarrV3ConsolidatedMetadataJSON",
    "ZarrV3DeclarationJSON",
    "ZarrV3GroupMetadataJSON",
    "ZarrV3WrittenConsolidatedMetadataJSON",
    "ZarrV3WrittenGroupMetadataJSON",
]
