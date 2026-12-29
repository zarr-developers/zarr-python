"""The v3 node types, the JSON type of a v3 declaration, and the declaration aliases.

A declaration alias is the type of a member that holds a declaration of one kind.

This module is private. Both code paths that read a declaration import it: the model,
which checks the members of a document, and the definitions, which read a declaration's
configuration. Public consumers import `ZarrV3NodeType`, `ZARR_V3_NODE_TYPE`,
`is_zarr_v3_node_type` and `ZarrV3DeclarationJSON` from `zarr_metadata.v3`, and the
aliases from `zarr_metadata.v3.definition`. One declaration is read with
`zarr_metadata.definition.resolve`.
"""

from typing import Final, TypeAlias

from typing_extensions import TypeAliasType, TypeIs

from zarr_metadata._common import JSONValue, ZarrV3NamedConfigJSON
from zarr_metadata._hierarchy import NodeType

ZarrV3NodeType = NodeType
"""Literal type of the permitted values of the `node_type` member of a v3 document.

The same type as `NodeType`. An array's document declares `"array"`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L483-L487)
and a group's `"group"`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L760-L764).
"""

ZARR_V3_NODE_TYPE: Final = ("array", "group")
"""Tuple of the permitted values of the `node_type` member of a v3 document."""


def is_zarr_v3_node_type(value: object) -> TypeIs[ZarrV3NodeType]:
    """Return whether `value` is one of `ZARR_V3_NODE_TYPE`.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True when `value` is `"array"` or `"group"`. A type checker then narrows `value`
        to `ZarrV3NodeType`.
    """
    return value in ZARR_V3_NODE_TYPE


ZarrV3ExtensionField: TypeAlias = JSONValue
"""The JSON value of an extra field of a v3 document.

An extra field is a top-level member that the spec does not define. Its value is any
JSON. An extra field that no definition in the context claims is not interpreted. A
definition that claims it decides what it holds.

A reader may ignore an extra field that is an object with the member
`must_understand: false`. Every other value must be understood. The reader checks that,
not this type.
"""

ZarrV3DeclarationJSON: TypeAlias = str | ZarrV3NamedConfigJSON
"""The JSON of any v3 declaration: a bare name or a `ZarrV3NamedConfigJSON` object.

The object has the members `name`, `configuration` and `must_understand`. In a v3 array
document, `data_type`, `chunk_grid`, `chunk_key_encoding`, each element of `codecs` and
each element of `storage_transformers` have this shape. So does each element of the
`codecs` and `index_codecs` of the `sharding_indexed` codec.
"""


# A member that holds a declaration is annotated with the alias for its
# kind. A scope uses that alias to decide which kind to read the declaration as.
# Each alias is defined as the declaration's JSON type, so a type checker and
# `check` both see it as `ZarrV3DeclarationJSON`.

ZarrV3DataTypeDeclaration = TypeAliasType("ZarrV3DataTypeDeclaration", ZarrV3DeclarationJSON)
"""The type of a member that holds a data type declaration.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a data type. It is read in the same context as the object that contains it. A
document's `data_type` and a struct field's data type use it.
"""
ZarrV3ChunkGridDeclaration = TypeAliasType("ZarrV3ChunkGridDeclaration", ZarrV3DeclarationJSON)
"""The type of a member that holds a chunk grid declaration.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a chunk grid. A document's `chunk_grid` uses it.
"""
ZarrV3ChunkKeyEncodingDeclaration = TypeAliasType(
    "ZarrV3ChunkKeyEncodingDeclaration", ZarrV3DeclarationJSON
)
"""The type of a member that holds a chunk key encoding declaration.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a chunk key encoding. A document's `chunk_key_encoding` uses it.
"""
ZarrV3CodecDeclaration = TypeAliasType("ZarrV3CodecDeclaration", ZarrV3DeclarationJSON)
"""The type of a member that holds a codec declaration.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a codec. A document's `codecs` is `tuple[ZarrV3CodecDeclaration, ...]`, and
so is a shard's.
"""
ZarrV3StaticCodecDeclaration = TypeAliasType("ZarrV3StaticCodecDeclaration", ZarrV3DeclarationJSON)
"""The type of a member that holds a declaration of a codec of static encoded size.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a codec. A codec of dynamic size in such a member is a problem at the
declaration. The size of an unclaimed codec is not checked. A shard's `index_codecs`
uses this alias, because a reader locates the index from a size it knows before reading
it.
"""
ZarrV3StorageTransformerDeclaration = TypeAliasType(
    "ZarrV3StorageTransformerDeclaration", ZarrV3DeclarationJSON
)
"""The type of a member that holds a storage transformer declaration.

A type checker reads it as `ZarrV3DeclarationJSON`. A context reads a member annotated
with it as a storage transformer. A document's `storage_transformers` is
`tuple[ZarrV3StorageTransformerDeclaration, ...]`.
"""


__all__ = [
    "ZARR_V3_NODE_TYPE",
    "ZarrV3ChunkGridDeclaration",
    "ZarrV3ChunkKeyEncodingDeclaration",
    "ZarrV3CodecDeclaration",
    "ZarrV3DataTypeDeclaration",
    "ZarrV3DeclarationJSON",
    "ZarrV3ExtensionField",
    "ZarrV3NodeType",
    "ZarrV3StaticCodecDeclaration",
    "ZarrV3StorageTransformerDeclaration",
    "is_zarr_v3_node_type",
]
