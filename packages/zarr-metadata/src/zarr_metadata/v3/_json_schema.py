"""JSON Schemas of v3 declarations and `zarr.json` documents that a context reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, get_args

from typing_extensions import is_typeddict

from zarr_metadata._common import EmptyConfiguration, ZarrV3ExtensionName
from zarr_metadata._typed_json import Schemas, is_alias
from zarr_metadata.definition._context import require_context
from zarr_metadata.definition._definition import (
    Definition,
    as_kind,
    declaration_kind,
    envelope_of,
)
from zarr_metadata.v3._context import ZarrV3Context, ZarrV3Kind, is_v3_kind
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3._definition import (
    RAW_BYTES_NAME,
    RAW_BYTES_NAME_PATTERN,
    STATIC_SIZE_ALIASES,
    ArrayExtraFieldDefinition,
    CodecDefinition,
    DataTypeDefinition,
    ExtraFieldDefinition,
    GroupExtraFieldDefinition,
)
from zarr_metadata.v3._envelope import ZarrV3Envelope
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata._common import JSONValue
    from zarr_metadata._typed_json import JSONSchema, SchemaLeaf


def kind_declaration(kind: type[Definition[Any]]) -> object:
    """Return the declaration alias for a member that holds any declaration of `kind`.

    The alias is the first one the kind declares that does not restrict the declaration.
    For example, `ZarrV3CodecDeclaration` instead of `ZarrV3StaticCodecDeclaration`.

    Parameters
    ----------
    kind : type of Definition
        A kind of definition.

    Returns
    -------
    object
        The declaration alias.
    """
    return next(alias for alias in kind.declaration_aliases if alias not in STATIC_SIZE_ALIASES)


_RAW_BYTES_SCHEMA_PATTERN: Final = f"^{RAW_BYTES_NAME_PATTERN.pattern}(?![\\s\\S])"
"""`RAW_BYTES_NAME_PATTERN`, matched against the whole name, as a JSON Schema pattern.

A lookahead for "no character at all" anchors the match to the end of the name. A `$`
also matches before a final newline in a validator that matches patterns the way Python
does. Such a validator would read `"r16\\n"`, which is not a valid name, as raw bits.
"""


def declaration_json_schema_v3(
    kind: type[ZarrV3Kind], *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> JSONSchema:
    """Return the JSON Schema of one declaration read as `kind` in `context`.

    The schema holds everything `resolve` checks, except the rules. It accepts a
    declaration that a definition in `context` reads: its name, its configuration as the
    TypedDict declares it, an optional `must_understand`, and its bare name when it needs
    no configuration. The `must_understand` must be `true`, unless the declaration is a
    codec or a storage transformer. It also accepts a name that no definition claims,
    with any configuration. That keeps the format open. A declaration inside a
    configuration is written the same way, in the same context. A member that accepts
    only codecs of static size accepts only those. An extra field is written as the
    member alone, `{name: value}`.

    The nested declarations and the configuration of each definition are in `$defs`,
    under the name of the declaration alias or TypedDict. Constraints that only a rule
    enforces (a blosc `typesize` checked against its `shuffle`) are not in the schema. A
    declaration the schema accepts may still have a problem.

    Parameters
    ----------
    kind : type of ZarrV3Kind
        The kind to read the declaration as, with or without type arguments.
    context : ZarrV3Context, optional
        The context whose definitions the schema describes. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    JSONSchema
        A JSON Schema draft 2020-12 document.

    Raises
    ------
    TypeError
        If `kind` is not a Zarr v3 kind, or `context` is not a `ZarrV3Context`.
    """
    asked = as_kind(kind)
    if not is_v3_kind(asked):
        msg = (
            f"{asked.__name__} is a kind of another format; the JSON Schema writer writes "
            "Zarr v3 declarations only"
        )
        raise TypeError(msg)
    require_context(context, ZarrV3Context)
    schemas = Schemas(declaration_schemas(context))
    if issubclass(asked, (ArrayExtraFieldDefinition, GroupExtraFieldDefinition)):
        return schemas.document(_extra_field_schema(asked, context, schemas))
    return schemas.document(schemas.of(kind_declaration(asked)))


def declaration_schemas(context: ZarrV3Context) -> SchemaLeaf:
    """Return the schema leaf that `declaration_json_schema_v3` uses.

    The leaf writes each declaration alias as a declaration of its kind read in
    `context`.

    Parameters
    ----------
    context : ZarrV3Context
        The context whose definitions the schemas describe.

    Returns
    -------
    SchemaLeaf
        The leaf. It returns None for an annotation that is not a declaration alias.
    """

    def leaf(annotation: object, schemas: Schemas) -> JSONSchema | None:
        kind = declaration_kind(annotation)
        if kind is None or not is_alias(annotation):
            return None
        alias = annotation
        static = annotation in STATIC_SIZE_ALIASES
        return schemas.defined(
            alias, alias.__name__, lambda: _declaration_schema(kind, static, context, schemas)
        )

    return leaf


def _declaration_schema(
    kind: type[Definition[Any]], static: bool, context: ZarrV3Context, schemas: Schemas
) -> JSONSchema:
    """Return the schema of a declaration of `kind` as `context` reads it.

    The schema accepts a declaration that a definition in `context` reads, or a
    declaration that none of them claims. When `static` is true, the only codec
    definitions it includes are those of static size.

    `kind` is always a v3 kind. The v3 document TypedDicts hold v3 declarations only. A
    v3 definition whose configuration holds a declaration of the other format is refused
    when it is built. `declaration_json_schema_v3` refuses a kind of the other format
    before it writes anything. The check in this function only narrows `kind` for the
    type checker.
    """
    if not is_v3_kind(kind):
        msg = f"{kind.__name__} is a kind of another format, which a v3 schema does not hold"
        raise TypeError(msg)
    table = context.definitions_of(kind)
    branches: list[JSONValue] = []
    for definition in table.values():
        if static and isinstance(definition, CodecDefinition) and definition.size != "static":
            continue
        branches.extend(_read_by(kind, definition, schemas))
    branches.extend(_unclaimed(kind, table, schemas))
    return {"anyOf": branches}


def _extra_field_schema(
    kind: type[ArrayExtraFieldDefinition[Any] | GroupExtraFieldDefinition[Any]],
    context: ZarrV3Context,
    schemas: Schemas,
) -> JSONSchema:
    """Return the schema of an extra field of `kind` as `context` reads it.

    The extra field is written as the member alone, `{name: value}`. The schema accepts
    a member whose name a definition in `context` claims, with the value its
    configuration declares. It also accepts a member with any other name that the spec
    does not define, with any JSON value.
    """
    claimed = list(context.definitions_of(kind).values())
    branches: list[JSONValue] = [
        {
            "type": "object",
            "properties": {definition.name: schemas.of(definition.configuration)},
            "required": [definition.name],
            "additionalProperties": False,
        }
        for definition in claimed
    ]
    unclaimed: JSONSchema = {"type": "object", "minProperties": 1, "maxProperties": 1}
    # Neither a claimed key nor a member the spec defines is an unclaimed member.
    others = sorted({definition.name for definition in claimed} | kind.spec_members)
    unclaimed["propertyNames"] = {"not": {"enum": [*others]}}
    branches.append(unclaimed)
    return {"anyOf": branches}


def written_name(definition: Definition[Any]) -> JSONSchema:
    """Return the JSON Schema of the names a document may use for `definition`.

    Parameters
    ----------
    definition : Definition
        The definition.

    Returns
    -------
    JSONSchema
        A schema that accepts the definition's name. For the raw bits data type, a
        schema that accepts `r` followed by a size.
    """
    if isinstance(definition, DataTypeDefinition) and definition.name == RAW_BYTES_NAME:
        return {"type": "string", "pattern": _RAW_BYTES_SCHEMA_PATTERN}
    return {"const": definition.name}


def _read_by(
    kind: type[Definition[Any]], definition: Definition[Any], schemas: Schemas
) -> list[JSONValue]:
    """Return the schemas of the declarations `definition` reads.

    The schemas are an object with the definition's name and configuration, and the bare
    name when the definition needs no configuration. The raw bits name encodes the
    configuration. The bare raw bits name is always accepted, and a configuration
    written next to it must be empty.
    """
    carried = isinstance(definition, DataTypeDefinition) and definition.name == RAW_BYTES_NAME
    name = written_name(definition)
    bare = carried or not definition.requires_configuration
    configuration = schemas.of(EmptyConfiguration if carried else definition.configuration)
    envelope = _envelope(kind, name, configuration, schemas)
    if not bare:
        envelope["required"] = ["name", "configuration"]
    return [name, envelope] if bare else [envelope]


def _unclaimed(
    kind: type[Definition[Any]], table: Mapping[str, Definition[Any]], schemas: Schemas
) -> list[JSONValue]:
    """Return the schemas of the declarations of `kind` that no definition in `table` claims.

    The schemas accept a name that no definition in `table` uses, either bare or with
    any configuration.
    """
    claimed: list[JSONValue] = [written_name(definition) for definition in table.values()]
    name = schemas.of(ZarrV3ExtensionName)
    if len(claimed) != 0:
        name["not"] = {"anyOf": claimed}
    return [name, _envelope(kind, name, None, schemas)]


def _envelope(
    kind: type[Definition[Any]],
    name: JSONSchema,
    configuration: JSONSchema | None,
    schemas: Schemas,
) -> JSONSchema:
    """Return the schema of a declaration of `kind` written as an object.

    The schema is the one of the TypedDict in the JSON type of the kind's declaration,
    `ZarrV3NamedConfigJSON` or `ZarrV3MandatoryNamedConfigJSON`. That TypedDict says
    which members the object may hold, which it requires, and what `must_understand` may
    be. `name` replaces the schema of the name. `configuration` replaces the schema of
    the configuration, unless it is None.
    """
    written = envelope_of(kind)
    if not isinstance(written, ZarrV3Envelope):
        # Every kind that reaches here is one of the spec's extension points. The
        # check only narrows the envelope for the type checker.
        msg = f"{kind.__name__} does not write a declaration as a named configuration"
        raise TypeError(msg)
    typeddict = next(branch for branch in get_args(written.declaration) if is_typeddict(branch))
    envelope = schemas.object_of(typeddict)
    properties: dict[str, JSONValue] = {**_member_object(envelope, "properties"), "name": name}
    if configuration is not None:
        properties["configuration"] = configuration
    return {**envelope, "properties": properties}


def node_metadata_json_schema_v3(
    *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> JSONSchema:
    """Return the JSON Schema of a v3 `zarr.json` document read in `context`.

    The schema accepts an array document or a group document as `read_node_metadata_v3`
    reads it, except for the rules. Use it in an editor that validates a `zarr.json`
    while it is written, or in a validator written in another language.

    Each extension point is a declaration as `context` reads it: either a name that a
    definition in `context` claims, with the configuration that definition declares, or
    a name that no definition claims. When the document names a data type that `context`
    claims, the fill value must have the JSON shape that the data type's definition
    declares (for `int8`, an integer in [-128, 127]).

    In a context that claims `consolidated_metadata`, such as `CORE_CONTEXT`, a group's
    `consolidated_metadata` is the envelope the core spec fixes. The documents it lists
    may be any JSON, because the reader does not read them. A `null` value is refused,
    because the reader refuses it. zarr-python 3.0 and 3.1 wrote `null`.

    Each document is in `$defs` under the name of its TypedDict.
    `ZarrV3ArrayMetadataJSON` describes only an array.

    A JSON Schema describes each member on its own. It does not contain the rules that
    relate members to each other: one dimension name per dimension of the shape, a chunk
    grid that fits the shape, codecs in pipeline order with each codec checked against
    the chunk it receives, and the checks in a definition's `rules`. A document the
    schema accepts may still have a problem. Every JSON document that
    `read_node_metadata_v3` reads without a problem is accepted by the schema.

    A validator reads JSON as a parser returns it, with arrays as lists. A model's
    `to_json` returns tuples, and a Python validator does not accept tuples as arrays.

    Parameters
    ----------
    context : ZarrV3Context, optional
        The context whose definitions the schema describes. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    JSONSchema
        A JSON Schema draft 2020-12 document.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    schemas = Schemas(_documents(context))
    array = schemas.of(ZarrV3ArrayMetadataJSON)
    group = schemas.of(ZarrV3GroupMetadataJSON)
    return schemas.document({"anyOf": [array, group]})


def _documents(context: ZarrV3Context) -> SchemaLeaf:
    """Return the schema leaf for documents read in `context`.

    The leaf writes an array's fill value constrained by its data type, each declaration
    as `context` reads it, and each extra field that a definition in `context` claims.
    """
    declarations = declaration_schemas(context)

    def leaf(annotation: object, schemas: Schemas) -> JSONSchema | None:
        if annotation is ZarrV3ArrayMetadataJSON:
            return schemas.defined(
                annotation, annotation.__name__, lambda: _array(context, schemas)
            )
        if annotation is ZarrV3GroupMetadataJSON:
            return schemas.defined(
                annotation,
                annotation.__name__,
                lambda: _with_extra_fields(
                    schemas.object_of(ZarrV3GroupMetadataJSON), context.group_extra_fields, schemas
                ),
            )
        return declarations(annotation, schemas)

    return leaf


def _with_extra_fields(
    schema: JSONSchema, definitions: Mapping[str, ExtraFieldDefinition[Any]], schemas: Schemas
) -> JSONSchema:
    """Return a node document's `schema` with a property for each extra field.

    The extra fields are those in `definitions`.

    Each property is the member's value, as the configuration TypedDict of the
    definition that claims its name declares it.
    """
    if len(definitions) == 0:
        return schema
    properties = _member_object(schema, "properties")
    extra: dict[str, JSONValue] = {
        key: schemas.of(definition.configuration) for key, definition in definitions.items()
    }
    return {**schema, "properties": {**properties, **extra}}


def _member_object(schema: Mapping[str, JSONValue], key: str) -> Mapping[str, JSONValue]:
    """Return the object at member `key` of `schema`.

    Parameters
    ----------
    schema : Mapping of str to JSONValue
        A schema this module built.
    key : str
        The name of the member.

    Returns
    -------
    Mapping of str to JSONValue
        The object, or an empty one when the member is absent.

    Raises
    ------
    TypeError
        If the member is not an object. This indicates a bug in the schema this module
        built.
    """
    found = schema.get(key, {})
    if not isinstance(found, Mapping):
        msg = f"the schema member {key!r} is an object, got {found!r}"
        raise TypeError(msg)
    return found


def _array(context: ZarrV3Context, schemas: Schemas) -> JSONSchema:
    """Return the schema of an array document.

    The schema is the document's TypedDict, with a property for each array extra field
    that `context` claims and a constraint on the fill value for each data type that
    `context` claims. A constraint applies when the document names that data type. A
    data type that declares no fill value shape adds no constraint.
    """
    schema = schemas.object_of(ZarrV3ArrayMetadataJSON)
    schema = _with_extra_fields(schema, context.array_extra_fields, schemas)
    held: list[JSONValue] = []
    for definition in context.data_types.values():
        fill_value = schemas.of(definition.fill_value)
        if len(fill_value) == 0:
            continue  # a data type that declares no fill value shape accepts any JSON
        name = written_name(definition)
        named: JSONSchema = {
            "anyOf": [name, {"type": "object", "properties": {"name": name}, "required": ["name"]}]
        }
        condition: JSONSchema = {
            "if": {"properties": {"data_type": named}, "required": ["data_type"]},
            "then": {"properties": {"fill_value": fill_value}},
        }
        held.append(condition)
    return schema if len(held) == 0 else {**schema, "allOf": held}


__all__ = [
    "declaration_json_schema_v3",
    "declaration_schemas",
    "node_metadata_json_schema_v3",
    "written_name",
]
