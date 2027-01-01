"""JSON Schemas for what the package reads: a TypedDict, a declaration in a context, and a `zarr.json`.

Each schema is tested against the reader it is generated from. The schema
accepts every value the reader finds no problem with. The schema also
expresses what the type declares: a bound, a key that a closed TypedDict
does not declare, a name that a context claims. The schema does not express
constraints that only a rule checks.
"""

from __future__ import annotations

import json
import re
import types
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal, NewType, NotRequired, cast

import pytest
from annotated_types import Ge, Gt, Interval, Le, Len, Lt, MaxLen, MinLen, MultipleOf, Predicate
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter, ValidationError
from typing_extensions import Doc, TypeAliasType, TypedDict

from tests.v3.test_every_definition import CASES, KINDS
from zarr_metadata._typed_json import Schemas
from zarr_metadata.definition import (
    Definition,
    resolve,
)
from zarr_metadata.json_schema import (
    declaration_json_schema_v3,
    json_schema,
    node_metadata_json_schema_v3,
)
from zarr_metadata.model import read_node_metadata_v3
from zarr_metadata.typed_json import JSONValue, Pattern, check
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON, ZarrV2ZArrayJSON
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v3 import ZarrV3DeclarationJSON, ZarrV3MandatoryDeclarationJSON
from zarr_metadata.v3.codec.gzip import GzipCodecConfiguration
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ZARR_PYTHON_CONTEXT,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    StorageTransformerDefinition,
    ZarrV3Context,
    ZarrV3Kind,
)

DIALECT = "https://json-schema.org/draft/2020-12/schema"

# Special forms called at run time. They are typed loosely because a type
# checker would check their arguments as it does in an annotation.
_annotated: Any = Annotated
_new_type: Callable[[str, object], object] = cast("Any", NewType)
_alias_type: Callable[[str, object], object] = cast("Any", TypeAliasType)

Level = TypeAliasType("Level", Annotated[int, Interval(ge=0, le=9)])
Tree = TypeAliasType("Tree", "int | tuple[Tree, ...]")
Name = NewType("Name", str)
Count = _new_type("Count", Annotated[int, Ge(0)])


class Inner(TypedDict, closed=True):
    x: int


class Open(TypedDict, closed=False):
    x: NotRequired[int]


class Extra(TypedDict, extra_items=int):
    x: str


class ExtraJSON(TypedDict, extra_items=JSONValue):
    x: str


class Node(TypedDict, closed=True):
    children: tuple[Node, ...]


def _closed(name: str, annotations: dict[str, object]) -> type:
    """A closed TypedDict with these required keys, created here so its annotations resolve in this module."""
    base: object = TypedDict
    namespace = {"__annotations__": annotations, "__module__": __name__}
    return types.new_class(name, (base,), {"closed": True}, lambda body: body.update(namespace))


def _holding(annotation: object) -> type:
    """A closed TypedDict with one required key, `value`, of type `annotation`."""
    return _closed("Holder", {"value": annotation})


# A second class named `Inner`. The schema must tell it apart from the first.
Both = _closed("Both", {"first": Inner, "second": _closed("Inner", {"y": str})})


def _held(member: dict[str, Any], defs: dict[str, Any] | None = None) -> dict[str, Any]:
    """The schema of `_holding(annotation)`, where `member` is the schema of `annotation`."""
    schema: dict[str, Any] = {
        "$schema": DIALECT,
        "type": "object",
        "properties": {"value": member},
        "required": ["value"],
        "additionalProperties": False,
    }
    return schema if defs is None else {**schema, "$defs": defs}


INNER = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
    "additionalProperties": False,
}

SHAPES: list[tuple[str, type, dict[str, Any]]] = [
    ("int", _holding(int), _held({"type": "integer"})),
    ("float", _holding(float), _held({"type": "number"})),
    ("bool", _holding(bool), _held({"type": "boolean"})),
    ("str", _holding(str), _held({"type": "string"})),
    ("null", _holding(None), _held({"type": "null"})),
    ("json", _holding(JSONValue), _held({})),
    ("one-value", _holding(Literal["a"]), _held({"const": "a"})),
    # Sorted in the checker's order, so the order in the source does not matter.
    ("values", _holding(Literal["b", "a", 1]), _held({"enum": ["a", "b", 1]})),
    ("array", _holding(tuple[int, ...]), _held({"type": "array", "items": {"type": "integer"}})),
    ("array-of-json", _holding(tuple[JSONValue, ...]), _held({"type": "array"})),
    (
        "pair",
        _holding(tuple[int, str]),
        _held(
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "items": False,
                "minItems": 2,
            }
        ),
    ),
    ("empty-array", _holding(tuple[()]), _held({"type": "array", "maxItems": 0})),
    (
        "union",
        _holding(int | None),
        _held({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
    ),
    (
        "mapping",
        _holding(Mapping[str, int]),
        _held({"type": "object", "additionalProperties": {"type": "integer"}}),
    ),
    ("mapping-of-json", _holding(Mapping[str, JSONValue]), _held({"type": "object"})),
    ("newtype", _holding(Name), _held({"type": "string"})),
    (
        "interval",
        _holding(Annotated[int, Interval(ge=0, le=9)]),
        _held({"type": "integer", "minimum": 0, "maximum": 9}),
    ),
    (
        "exclusive-bounds",
        _holding(Annotated[float, Gt(0), Lt(1)]),
        _held({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}),
    ),
    (
        "doc",
        _holding(Annotated[int, Ge(0), Doc("a count")]),
        _held({"type": "integer", "description": "a count", "minimum": 0}),
    ),
    (
        "a-step",
        _holding(Annotated[int, Gt(0), MultipleOf(4)]),
        _held({"type": "integer", "exclusiveMinimum": 0, "multipleOf": 4}),
    ),
    (
        "non-empty-string",
        _holding(Annotated[str, MinLen(1)]),
        _held({"type": "string", "minLength": 1}),
    ),
    (
        "non-empty-array",
        _holding(Annotated[tuple[int, ...], MinLen(1)]),
        _held({"type": "array", "items": {"type": "integer"}, "minItems": 1}),
    ),
    (
        "length-range",
        _holding(Annotated[tuple[int, ...], Len(1, 3)]),
        _held({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}),
    ),
    # A length bound and the length of a fixed-length array set the same
    # keyword, and the stricter is kept.
    (
        "a-length-on-a-pair",
        _holding(Annotated[tuple[int, str], MinLen(1), MaxLen(3)]),
        _held(
            {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "string"}],
                "items": False,
                "minItems": 2,
                "maxItems": 3,
            }
        ),
    ),
    (
        "a-pattern",
        _holding(Annotated[str, Pattern("^[a-z]+$", "lower-case letters")]),
        _held({"type": "string", "pattern": "^[a-z]+$"}),
    ),
    (
        "a-pattern-and-a-length",
        _holding(Annotated[str, MinLen(1), Pattern("^a")]),
        _held({"type": "string", "minLength": 1, "pattern": "^a"}),
    ),
    # Metadata that is not a `Doc` adds nothing to the schema.
    ("note", _holding(Annotated[str, "a note"]), _held({"type": "string"})),
    # A value must meet its type's bounds and its `NewType`'s bounds. When
    # both set the same keyword, the stricter bound is kept.
    (
        "bounds-on-a-bounded-newtype",
        _holding(_annotated[Count, Ge(-5), Lt(9)]),
        _held({"type": "integer", "minimum": 0, "exclusiveMaximum": 9}),
    ),
    (
        "alias",
        _holding(Level),
        _held(
            {"$ref": "#/$defs/Level"},
            {"Level": {"type": "integer", "minimum": 0, "maximum": 9}},
        ),
    ),
    (
        "alias-holding-itself",
        _holding(Tree),
        _held(
            {"$ref": "#/$defs/Tree"},
            {
                "Tree": {
                    "anyOf": [
                        {"type": "integer"},
                        {"type": "array", "items": {"$ref": "#/$defs/Tree"}},
                    ]
                }
            },
        ),
    ),
    ("typeddict", _holding(Inner), _held({"$ref": "#/$defs/Inner"}, {"Inner": INNER})),
    (
        "open",
        Open,
        {"$schema": DIALECT, "type": "object", "properties": {"x": {"type": "integer"}}},
    ),
    (
        "extra-items",
        Extra,
        {
            "$schema": DIALECT,
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "additionalProperties": {"type": "integer"},
        },
    ),
    (
        "extra-items-of-json",
        ExtraJSON,
        {
            "$schema": DIALECT,
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        },
    ),
    # A recursive TypedDict is referred to with `$ref`, not written inline.
    (
        "holding-itself",
        Node,
        {
            "$schema": DIALECT,
            "$ref": "#/$defs/Node",
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}
                    },
                    "required": ["children"],
                    "additionalProperties": False,
                }
            },
        },
    ),
    (
        "one-name-two-classes",
        Both,
        {
            "$schema": DIALECT,
            "type": "object",
            "properties": {
                "first": {"$ref": "#/$defs/Inner"},
                "second": {"$ref": "#/$defs/Inner2"},
            },
            "required": ["first", "second"],
            "additionalProperties": False,
            "$defs": {
                "Inner": INNER,
                "Inner2": {
                    "type": "object",
                    "properties": {"y": {"type": "string"}},
                    "required": ["y"],
                    "additionalProperties": False,
                },
            },
        },
    ),
    (
        "a-definition-s-configuration",
        GzipCodecConfiguration,
        {
            "$schema": DIALECT,
            "type": "object",
            "properties": {"level": {"type": "integer", "minimum": 0, "maximum": 9}},
            "required": ["level"],
            "additionalProperties": False,
        },
    ),
]


@pytest.mark.parametrize(
    ("shape", "expected"), [case[1:] for case in SHAPES], ids=[case[0] for case in SHAPES]
)
def test_json_schema_writes_what_check_reads(shape: type, expected: dict[str, Any]) -> None:
    schema = json_schema(shape)
    assert schema == expected
    Draft202012Validator.check_schema(schema)
    assert json.loads(json.dumps(schema)) == schema


def test_json_schema_refuses_what_is_not_a_typeddict() -> None:
    with pytest.raises(TypeError, match="is not a TypedDict"):
        json_schema(int)


def test_json_schema_refuses_what_check_cannot_read() -> None:
    unread = _holding(bytes)
    with pytest.raises(TypeError) as raised:
        check({}, unread)
    with pytest.raises(TypeError, match=str(raised.value)):
        json_schema(unread)


def test_error_a_schema_that_fails_to_write_leaves_nothing_behind() -> None:
    # A schema is reserved before it is written, so that it can refer to
    # itself. The reservation is dropped when writing fails, so that nothing
    # refers to an empty schema, which would accept anything.
    schemas = Schemas()
    unread = _closed("Unread", {"value": bytes})
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        schemas.of(unread)
    assert schemas.document({}) == {"$schema": DIALECT}
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        schemas.of(unread)
    # The schema it wrote for a nested shape before it failed is also
    # dropped, and so are the uses it counted. A later root of that shape,
    # used once, is written inline.
    held = _closed("Held", {"x": int})
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        schemas.of(_closed("Partly", {"held": held, "value": bytes}))
    assert schemas.document({}) == {"$schema": DIALECT}
    assert schemas.document(schemas.of(held)) == {
        "$schema": DIALECT,
        **Schemas().object_of(held),
    }


def test_json_schema_refuses_metadata_check_does_not_hold_a_value_to() -> None:
    with pytest.raises(TypeError, match="is not a constraint the checker reads"):
        json_schema(_holding(Annotated[int, Predicate(bool)]))


_PROPERTY = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_MARKERS: dict[str, Callable[[int], object]] = {"ge": Ge, "gt": Gt, "le": Le, "lt": Lt}
_LOW = st.none() | st.tuples(st.sampled_from(("ge", "gt")), st.integers(-3, 3))
_HIGH = st.none() | st.tuples(st.sampled_from(("le", "lt")), st.integers(-3, 3))
_LAYERS = st.lists(
    st.tuples(st.sampled_from(("annotated", "newtype", "alias")), _LOW, _HIGH),
    min_size=1,
    max_size=3,
)
_NUMBERS = st.integers(-5, 5) | st.floats(-5, 5, allow_nan=False) | st.sampled_from((True, "1"))


def _integral_as_int(value: object) -> object:
    """`value` as JSON Schema reads a number: `1.0` is the integer 1."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


@_PROPERTY
@given(base=st.sampled_from((int, float)), layers=_LAYERS, values=st.lists(_NUMBERS, max_size=8))
def test_bounds_in_layers_are_written_as_check_holds_a_value_to_them(
    base: type, layers: list[tuple[str, object, object]], values: list[object]
) -> None:
    # Bounds on a number, on a `NewType` of it, or on an alias of it, in
    # several layers. The schema accepts what `check` accepts, where a number
    # with no fraction is read as the integer it equals.
    annotation: object = base
    for index, (how, low, high) in enumerate(layers):
        sides = [cast("tuple[str, int]", side) for side in (low, high) if side is not None]
        bounds = [_MARKERS[name](bound) for name, bound in sides]
        bounded = _annotated[(annotation, *bounds)] if len(bounds) != 0 else annotation
        if how == "newtype":
            annotation = _new_type(f"Bounded{index}", bounded)
        elif how == "alias":
            annotation = _alias_type(f"Bounded{index}", bounded)
        else:
            annotation = bounded
    holder = _holding(annotation)
    try:
        schema = json_schema(holder)
    except TypeError:
        # A second bound on the same side, which neither `json_schema` nor `check` supports.
        event("refused")
        with pytest.raises(TypeError):
            check({}, holder)
        return
    validator = Draft202012Validator(schema)
    for value in values:
        accepted = check({"value": _integral_as_int(value)}, holder)[1] == ()
        event("accepted" if accepted else "refused a value")
        assert validator.is_valid(cast("Any", {"value": value})) == accepted, (value, schema)


# --- values changed in one place --------------------------------------------

_GONE = object()
_NAMES = ("r16", "r16\n", "r*", "gzip", "bytes", "crc32c", "int8", "regular", "default", "acme.x")
_KEYS = ("name", "configuration", "must_understand", "level", "x")
_SCALARS = (
    st.none()
    | st.booleans()
    | st.integers(-3, 300)
    | st.floats(-3, 3, allow_nan=False)
    | st.sampled_from(_NAMES)
    | st.text(max_size=3)
)
_VALUES = st.recursive(
    _SCALARS,
    lambda inner: (
        st.lists(inner, max_size=2)
        | st.dictionaries(st.sampled_from(_KEYS) | st.text(max_size=2), inner, max_size=2)
    ),
    max_leaves=4,
)


def _places(value: object, path: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    """Every place in `value`: itself, and each member or entry inside it, depth first."""
    found = [path]
    if isinstance(value, dict):
        for key, entry in cast("dict[str, object]", value).items():
            found += _places(entry, (*path, key))
    elif isinstance(value, list):
        for index, entry in enumerate(cast("list[object]", value)):
            found += _places(entry, (*path, index))
    return found


def _at(value: object, path: tuple[str | int, ...]) -> object:
    for step in path:
        value = cast("Any", value)[step]
    return value


def _put(value: object, path: tuple[str | int, ...], new: object) -> object:
    """`value` with the item at `path` replaced by `new`, or removed when `new` is `_GONE`."""
    if len(path) == 0:
        return new
    step, rest = path[0], path[1:]
    copy: Any = (
        dict(cast("dict[str, object]", value))
        if isinstance(value, dict)
        else list(cast("list[object]", value))
    )
    if len(rest) == 0 and new is _GONE:
        del copy[step]
    else:
        copy[step] = _put(copy[step], rest, new)
    return copy


@st.composite
def _changed(draw: st.DrawFn, value: object) -> object:
    """`value` changed in one or two places: an item replaced, dropped or added, a string extended by one character, or a declaration renamed."""
    for _ in range(draw(st.integers(1, 2))):
        path = draw(st.sampled_from(_places(value)))
        here = _at(value, path)
        how = draw(st.sampled_from(("replace", "drop", "add", "extend", "rename")))
        if how == "drop" and len(path) != 0:
            value = _put(value, path, _GONE)
        elif how == "add" and isinstance(here, dict):
            members = cast("dict[str, object]", here)
            value = _put(value, path, {**members, draw(st.sampled_from(_KEYS)): draw(_VALUES)})
        elif how == "add" and isinstance(here, list):
            value = _put(value, path, [*cast("list[object]", here), draw(_VALUES)])
        elif how == "extend" and isinstance(here, str):
            value = _put(value, path, here + draw(st.sampled_from(("\n", " ", "0", "x"))))
        elif how == "rename" and isinstance(here, dict) and "name" in here:
            value = _put(value, (*path, "name"), draw(st.sampled_from(_NAMES)))
        elif how == "rename" and isinstance(here, str):
            value = _put(value, path, draw(st.sampled_from(_NAMES)))
        else:
            value = _put(value, path, draw(_VALUES))
    return value


_CONTEXTS = (CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT, ZARR_PYTHON_CONTEXT, ZarrV3Context())
_DECLARATION_BASES: tuple[tuple[str, object], ...] = (
    *CASES,
    # Names that nothing claims, so nothing checks their configuration.
    ("codecs:acme.x", {"name": "acme.x", "configuration": {"x": [1]}}),
    ("data_type:acme.t", {"name": "acme.t", "configuration": {"bits": 8}}),
    ("chunk_grid:acme.g", {"name": "acme.g", "configuration": {"chunk_shape": [0]}}),
)
_DECLARATION_SCHEMAS: dict[tuple[type[ZarrV3Kind], int], Draft202012Validator] = {}


def _declaration_validator(kind: type[ZarrV3Kind], context: int) -> Draft202012Validator:
    if (kind, context) not in _DECLARATION_SCHEMAS:
        schema = declaration_json_schema_v3(kind, context=_CONTEXTS[context])
        _DECLARATION_SCHEMAS[(kind, context)] = Draft202012Validator(schema)
    return _DECLARATION_SCHEMAS[(kind, context)]


# --- a declaration in a context ---------------------------------------------

_INDEXED = {"chunk_shape": [2], "codecs": ["bytes"]}

# Each declaration, the kind and context it is read in, whether the schema accepts
# it, and whether the context reads it without a problem. Where the two
# differ, a rule found a problem that the schema cannot express.
DECLARATIONS: list[tuple[str, object, type[ZarrV3Kind], ZarrV3Context, bool, bool]] = [
    (
        "object",
        {"name": "gzip", "configuration": {"level": 5}},
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "out-of-bounds",
        {"name": "gzip", "configuration": {"level": 12}},
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "unknown-key",
        {"name": "gzip", "configuration": {"level": 5, "window": 15}},
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    ("bare-name-needing-a-configuration", "gzip", CodecDefinition, CORE_CONTEXT, False, False),
    ("bare-name", "bytes", CodecDefinition, CORE_CONTEXT, True, True),
    (
        "understood",
        {"name": "gzip", "configuration": {"level": 5}, "must_understand": True},
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "may-be-ignored",
        {"name": "gzip", "configuration": {"level": 5}, "must_understand": False},
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "may-be-ignored-not-a-boolean",
        {"name": "gzip", "configuration": {"level": 5}, "must_understand": "false"},
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "storage-transformer-may-be-ignored",
        {"name": "acme.transformer", "must_understand": False},
        StorageTransformerDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "data-type-not-understood",
        {"name": "int8", "must_understand": False},
        DataTypeDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "chunk-grid-not-understood",
        {"name": "regular", "configuration": {"chunk_shape": [1]}, "must_understand": False},
        ChunkGridDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "chunk-key-encoding-not-understood",
        {"name": "default", "must_understand": False},
        ChunkKeyEncodingDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "unclaimed-data-type-not-understood",
        {"name": "acme.type", "must_understand": False},
        DataTypeDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "stray-member",
        {"name": "gzip", "configuration": {"level": 5}, "version": 2},
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "unclaimed",
        {"name": "zfpy", "configuration": {"mode": 4}},
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    ("unclaimed-bare", "zfpy", CodecDefinition, CORE_CONTEXT, True, True),
    (
        "unclaimed-may-be-ignored",
        {"name": "zfpy", "must_understand": False},
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    # Nothing in an empty context claims gzip, so nothing checks it.
    (
        "empty-context",
        {"name": "gzip", "configuration": {"level": 12}},
        CodecDefinition,
        ZarrV3Context(),
        True,
        True,
    ),
    (
        "a-rule",
        {
            "name": "blosc",
            "configuration": {"cname": "lz4", "clevel": 1, "shuffle": "shuffle", "blocksize": 0},
        },
        CodecDefinition,
        CORE_CONTEXT,
        True,
        False,
    ),
    (
        "static-index-codec",
        {
            "name": "sharding_indexed",
            "configuration": {**_INDEXED, "index_codecs": ["bytes", "crc32c"]},
        },
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "dynamic-index-codec",
        {
            "name": "sharding_indexed",
            "configuration": {
                **_INDEXED,
                "index_codecs": [{"name": "gzip", "configuration": {"level": 1}}],
            },
        },
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "unclaimed-index-codec",
        {
            "name": "sharding_indexed",
            "configuration": {**_INDEXED, "index_codecs": ["bytes", "acme.sum"]},
        },
        CodecDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    (
        "inner-codec-out-of-bounds",
        {
            "name": "sharding_indexed",
            "configuration": {
                **_INDEXED,
                "codecs": ["bytes", {"name": "gzip", "configuration": {"level": 12}}],
                "index_codecs": ["bytes"],
            },
        },
        CodecDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    ("raw-bits", "r16", DataTypeDefinition, CORE_CONTEXT, True, True),
    (
        "raw-bits-object",
        {"name": "r16", "configuration": {}},
        DataTypeDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    # The values a raw-bits name carries are not also written in a configuration.
    (
        "raw-bits-configured",
        {"name": "r16", "configuration": {"bits": 16}},
        DataTypeDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    ("raw-bits-of-a-size-the-spec-refuses", "r12", DataTypeDefinition, CORE_CONTEXT, True, False),
    # `r*` is the notation of the spec's table, not a name: `*` is not
    # allowed in a name.
    ("raw-bits-notation", "r*", DataTypeDefinition, CORE_CONTEXT, False, False),
    # The pattern is matched to the end of the name, as the package matches
    # it, so a validator that matches as Python does must not accept a final
    # newline. It is also not a name, because a newline is not allowed in one.
    (
        "raw-bits-and-a-newline",
        {"name": "r16\n", "configuration": {"x": 1}},
        DataTypeDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "struct-field-out-of-bounds",
        {
            "name": "struct",
            "configuration": {
                "fields": [
                    {
                        "name": "acme.t",
                        "data_type": {
                            "name": "numpy.datetime64",
                            "configuration": {"unit": "s", "scale_factor": 0},
                        },
                    }
                ]
            },
        },
        DataTypeDefinition,
        CORE_AND_EXTENSIONS_CONTEXT,
        False,
        False,
    ),
    (
        "grid-out-of-bounds",
        {"name": "regular", "configuration": {"chunk_shape": [0]}},
        ChunkGridDefinition,
        CORE_CONTEXT,
        False,
        False,
    ),
    (
        "encoding",
        {"name": "v2", "configuration": {"separator": "/"}},
        ChunkKeyEncodingDefinition,
        CORE_CONTEXT,
        True,
        True,
    ),
    ("transformer", {"name": "acme.cache"}, StorageTransformerDefinition, CORE_CONTEXT, True, True),
]


@pytest.mark.parametrize(
    ("declaration", "kind", "context", "accepted", "clean"),
    [case[1:] for case in DECLARATIONS],
    ids=[case[0] for case in DECLARATIONS],
)
def test_declaration_json_schema_says_what_the_context_reads(
    declaration: object, kind: type[ZarrV3Kind], context: ZarrV3Context, accepted: bool, clean: bool
) -> None:
    schema = declaration_json_schema_v3(kind, context=context)
    Draft202012Validator.check_schema(schema)
    assert Draft202012Validator(schema).is_valid(cast("Any", declaration)) == accepted
    assert (resolve(declaration, kind, context)[1] == ()) == clean


@pytest.mark.parametrize(
    ("key", "declaration"), CASES, ids=[f"{key}:{index}" for index, (key, _) in enumerate(CASES)]
)
def test_every_example_declaration_is_one_its_schema_accepts(key: str, declaration: object) -> None:
    schema = declaration_json_schema_v3(KINDS[key.split(":")[0]], context=ZARR_PYTHON_CONTEXT)
    assert Draft202012Validator(schema).is_valid(cast("Any", declaration))


@_PROPERTY
@given(st.data())
def test_a_declaration_read_without_a_problem_is_one_its_schema_accepts(
    data: st.DataObject,
) -> None:
    # Each example is changed in one place and read in one of four contexts.
    # If the context still reads it without a problem, the schema accepts it.
    key, example = data.draw(st.sampled_from(_DECLARATION_BASES), label="example")
    kind = KINDS[key.split(":")[0]]
    context = data.draw(st.sampled_from(range(len(_CONTEXTS))), label="context")
    declaration = data.draw(_changed(json.loads(json.dumps(example))), label="declaration")
    read = resolve(declaration, kind, _CONTEXTS[context])[1] == ()
    event("read without a problem" if read else "a problem")
    if read:
        assert _declaration_validator(kind, context).is_valid(cast("Any", declaration))


def test_error_declaration_json_schema_v3_refuses_a_context_of_another_format() -> None:
    """A v2 context cannot read a v3 declaration, so `declaration_json_schema_v3` raises `TypeError` for one, as every v3 reader does."""
    with pytest.raises(TypeError, match="context: expected a ZarrV3Context, got a ZarrV2Context"):
        declaration_json_schema_v3(CodecDefinition, context=CORE_V2_CONTEXT)  # pyright: ignore[reportArgumentType]


def test_declaration_json_schema_refuses_what_is_not_a_kind() -> None:
    with pytest.raises(TypeError, match="is not a kind of metadata"):
        declaration_json_schema_v3(Definition, context=CORE_CONTEXT)  # pyright: ignore[reportArgumentType]


# --- a zarr.json ------------------------------------------------------------

ARRAY: dict[str, Any] = {
    "zarr_format": 3,
    "node_type": "array",
    "shape": [4, 4],
    "data_type": "int8",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
    "chunk_key_encoding": {"name": "default"},
    "fill_value": 0,
    "codecs": [{"name": "bytes"}, {"name": "gzip", "configuration": {"level": 5}}],
}
FLOATS: dict[str, Any] = {
    **ARRAY,
    "data_type": "float32",
    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
}
GROUP: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}


def _consolidated(**metadata: object) -> dict[str, Any]:
    return {
        **GROUP,
        "consolidated_metadata": {"kind": "inline", "must_understand": False, "metadata": metadata},
    }


# Each document, whether the schema accepts it, and whether
# `read_node_metadata_v3` finds no problem with it.
DOCUMENTS: list[tuple[str, dict[str, Any], bool, bool]] = [
    ("array", ARRAY, True, True),
    ("group", {**GROUP, "attributes": {"a": [1, None]}}, True, True),
    ("fill-value-out-of-range", {**ARRAY, "fill_value": 300}, False, False),
    ("fill-value-of-the-wrong-type", {**ARRAY, "fill_value": "0"}, False, False),
    ("float-fill-value", {**FLOATS, "fill_value": "NaN"}, True, True),
    ("hex-fill-value", {**FLOATS, "fill_value": "0x7fc00000"}, True, True),
    # A string that is not a float value is found by a rule, not the schema.
    ("fill-value-a-rule-refuses", {**FLOATS, "fill_value": "nan"}, True, False),
    ("unclaimed-data-type", {**ARRAY, "data_type": "acme.int7", "fill_value": "any"}, True, True),
    (
        "a-name-raw-bits-and-a-newline",
        {**ARRAY, "data_type": "r16\n", "fill_value": "any"},
        False,
        False,
    ),
    ("raw-bits", {**ARRAY, "data_type": "r16", "fill_value": [0, 255]}, True, True),
    (
        "raw-bits-byte-out-of-range",
        {**ARRAY, "data_type": "r16", "fill_value": [0, 256]},
        False,
        False,
    ),
    (
        "codec-may-be-ignored",
        {**ARRAY, "codecs": [{"name": "bytes", "must_understand": False}]},
        True,
        True,
    ),
    (
        "storage-transformer-may-be-ignored",
        {**ARRAY, "storage_transformers": [{"name": "acme.transformer", "must_understand": False}]},
        True,
        True,
    ),
    (
        "data-type-not-understood",
        {**ARRAY, "data_type": {"name": ARRAY["data_type"], "must_understand": False}},
        False,
        False,
    ),
    (
        "codec-out-of-bounds",
        {**ARRAY, "codecs": [{"name": "bytes"}, {"name": "gzip", "configuration": {"level": 12}}]},
        False,
        False,
    ),
    ("negative-shape", {**ARRAY, "shape": [-1, 4]}, False, False),
    ("wrong-format", {**ARRAY, "zarr_format": 2}, False, False),
    (
        "no-node-type",
        {key: value for key, value in ARRAY.items() if key != "node_type"},
        False,
        False,
    ),
    ("an-extension-field", {**ARRAY, "acme": {"must_understand": False}}, True, True),
    # Constraints across several members are checked by the rules, not the schema.
    ("names-for-another-rank", {**ARRAY, "dimension_names": ["x"]}, True, False),
    (
        "codecs-out-of-order",
        {**ARRAY, "codecs": [{"name": "gzip", "configuration": {"level": 5}}, "bytes"]},
        True,
        False,
    ),
    ("consolidated", _consolidated(a=ARRAY, b=GROUP), True, True),
    ("consolidated-null", {**GROUP, "consolidated_metadata": None}, False, False),
    # A group's validator checks the envelope of its consolidated metadata,
    # and does not read the documents it lists. Nor does the schema.
    ("consolidated-entries-not-read", _consolidated(a={**ARRAY, "fill_value": 300}), True, True),
    (
        "consolidated-kind",
        {
            **GROUP,
            "consolidated_metadata": {"kind": "sidecar", "must_understand": False, "metadata": {}},
        },
        False,
        False,
    ),
]

NODE_SCHEMA = node_metadata_json_schema_v3()


@pytest.mark.parametrize(
    ("document", "accepted", "clean"),
    [case[1:] for case in DOCUMENTS],
    ids=[case[0] for case in DOCUMENTS],
)
def test_node_metadata_json_schema_says_what_a_zarr_json_holds(
    document: dict[str, Any], accepted: bool, clean: bool
) -> None:
    assert Draft202012Validator(NODE_SCHEMA).is_valid(document) == accepted
    assert (read_node_metadata_v3(document).problems == ()) == clean


_BASES: tuple[dict[str, Any], ...] = (
    ARRAY,
    FLOATS,
    {**ARRAY, "data_type": "r16", "fill_value": [0, 0]},
    {
        **ARRAY,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 1],
                    "codecs": ["bytes", {"name": "gzip", "configuration": {"level": 1}}],
                    "index_codecs": ["bytes", "crc32c"],
                },
            }
        ],
    },
    _consolidated(a=ARRAY, b=GROUP),
)
_NODE_SCHEMAS: dict[int, Draft202012Validator] = {}


def _node_validator(context: int) -> Draft202012Validator:
    if context not in _NODE_SCHEMAS:
        _NODE_SCHEMAS[context] = Draft202012Validator(
            node_metadata_json_schema_v3(context=_CONTEXTS[context])
        )
    return _NODE_SCHEMAS[context]


@_PROPERTY
@given(st.data())
def test_a_document_read_without_a_problem_is_one_its_schema_accepts(data: st.DataObject) -> None:
    # Each document is changed in one place and read in one of four contexts.
    # If `read_node_metadata_v3` finds no problem, the schema accepts it.
    base = data.draw(st.sampled_from(_BASES), label="base")
    context = data.draw(st.sampled_from(range(len(_CONTEXTS))), label="context")
    document = data.draw(_changed(json.loads(json.dumps(base))), label="document")
    read = read_node_metadata_v3(document, context=_CONTEXTS[context]).problems == ()
    event("read without a problem" if read else "a problem")
    if read:
        assert _node_validator(context).is_valid(cast("Any", document))


@pytest.mark.parametrize(
    "context",
    [CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT, ZARR_PYTHON_CONTEXT, ZarrV3Context()],
    ids=["core", "core-and-extensions", "zarr-python", "empty"],
)
def test_every_schema_is_a_json_schema_written_the_same_each_time(context: ZarrV3Context) -> None:
    schema = node_metadata_json_schema_v3(context=context)
    Draft202012Validator.check_schema(schema)
    assert json.loads(json.dumps(schema)) == schema
    assert schema == node_metadata_json_schema_v3(context=context)
    defs = cast("dict[str, JSONValue]", schema["$defs"])
    assert {"ZarrV3ArrayMetadataJSON", "ZarrV3GroupMetadataJSON"} <= defs.keys()
    for kind in (
        CodecDefinition,
        DataTypeDefinition,
        ChunkGridDefinition,
        ChunkKeyEncodingDefinition,
        StorageTransformerDefinition,
    ):
        Draft202012Validator.check_schema(declaration_json_schema_v3(kind, context=context))


@pytest.mark.parametrize(
    ("inner", "outer", "expected"),
    [
        (Gt(1), Gt(3), {"type": "integer", "exclusiveMinimum": 3}),
        (Gt(3), Gt(1), {"type": "integer", "exclusiveMinimum": 3}),
        (Lt(9), Lt(5), {"type": "integer", "exclusiveMaximum": 5}),
        (Lt(5), Lt(9), {"type": "integer", "exclusiveMaximum": 5}),
        (Le(5), Le(9), {"type": "integer", "maximum": 5}),
        (Le(9), Le(5), {"type": "integer", "maximum": 5}),
        (Ge(5), Ge(9), {"type": "integer", "minimum": 9}),
        (Ge(9), Ge(5), {"type": "integer", "minimum": 9}),
        (MultipleOf(4), MultipleOf(6), {"type": "integer", "multipleOf": 12}),
    ],
    ids=[
        "gt-looser-inside",
        "gt-stricter-inside",
        "lt",
        "lt-stricter-inside",
        "le",
        "le-stricter-inside",
        "ge",
        "ge-stricter-inside",
        "two-steps-are-their-least-common-multiple",
    ],
)
def test_the_stricter_of_two_bounds_of_one_keyword_is_kept(
    inner: object, outer: object, expected: dict[str, object]
) -> None:
    # A bounded NewType with another bound on top: for each keyword, the
    # stricter bound is kept, whichever layer it is on.
    # pyright does not allow `Annotated` in `NewType`; the runtime does.
    Bounded = cast("Callable[[str, object], type]", NewType)("Bounded", _annotated[int, inner])
    assert json_schema(_holding(_annotated[Bounded, outer])) == _held(expected)


def test_a_stray_member_beside_an_unclaimed_name_is_refused_by_the_schema() -> None:
    # The schema rejects it, as the reader does: the envelope of an
    # unclaimed name holds only the name and its configuration.
    declaration = {"name": "zfpy", "version": 2}
    assert [(p.loc, p.kind) for p in resolve(declaration, CodecDefinition, CORE_CONTEXT)[1]] == [
        (("version",), "unknown_key")
    ]
    assert not Draft202012Validator(
        declaration_json_schema_v3(CodecDefinition, context=CORE_CONTEXT)
    ).is_valid(declaration)


@pytest.mark.parametrize(
    "name",
    [
        "zstd",
        "numcodecs.adler32",
        "vlen-utf8",
        "acme_x",
        "r16",
        "https://example.com/c",
        "urn:acme:c",
        "urn:acme:%C3%BC",
        "",
        " ",
        "Int8",
        "9x",
        "int8 ",
        "int8\n",
        "foo/bar",
        "-int8",
        "a",
        "r*",
        "x:",
        "a: b",
        "urn:acme:c\n",
        "urn:acme:ü",
        "urn:a\x1c",
        "urn:a﻿",
    ],
)
def test_the_schema_names_an_extension_as_the_reader_does(name: str) -> None:
    # A name matches the spec's regex or is a URI. The schema's `pattern`
    # accepts exactly the names that `well_named` accepts.
    declaration = {"name": name}
    _, problems = resolve(declaration, CodecDefinition, CORE_CONTEXT)
    accepted = len(problems) == 0
    assert (
        Draft202012Validator(
            declaration_json_schema_v3(CodecDefinition, context=CORE_CONTEXT)
        ).is_valid(declaration)
        is accepted
    )
    assert accepted is (
        name
        in (
            "zstd",
            "numcodecs.adler32",
            "vlen-utf8",
            "acme_x",
            "https://example.com/c",
            "urn:acme:c",
            "urn:acme:%C3%BC",
        )
        or name == "r16"
    )


@pytest.mark.parametrize("shape", [ZarrV2ArrayMetadataJSON, ZarrV2ZArrayJSON])
def test_the_schema_of_a_v2_array_document_names_each_declaration_by_its_alias(shape: type) -> None:
    """A v2 array document annotates `dtype`, `compressor` and each entry of `filters` with a declaration alias, and its schema names each by that alias, which stands for the JSON a declaration is written as."""
    schema = cast("dict[str, Any]", json_schema(shape))
    codec = {"$ref": "#/$defs/ZarrV2CodecDeclaration"}
    assert {key: schema["properties"][key] for key in ("dtype", "compressor", "filters")} == {
        "dtype": {"$ref": "#/$defs/ZarrV2DataTypeDeclaration"},
        "compressor": {"anyOf": [codec, {"type": "null"}]},
        "filters": {"anyOf": [{"type": "array", "items": codec}, {"type": "null"}]},
    }
    assert schema["$defs"]["ZarrV2DataTypeDeclaration"] == {
        "$ref": "#/$defs/ZarrV2DataTypeMetadata"
    }
    assert schema["$defs"]["ZarrV2CodecDeclaration"] == {"$ref": "#/$defs/ZarrV2CodecMetadata"}


_PATTERNS = ["^[a-z]+$", "b", r"^[a-z][a-z0-9_.-]+(?![\s\S])", "^a|b$", "[0-9]{2}", "^$"]


@given(
    pattern=st.sampled_from(_PATTERNS),
    text=st.text(alphabet="abAB09_.-\n ", max_size=5),
)
def test_the_checker_its_schema_and_pydantic_agree_on_a_pattern(pattern: str, text: str) -> None:
    """A string matches a `Pattern` when Python's `re` finds the expression in it. `check`, the JSON Schema written for the type and a pydantic `TypeAdapter` over the type give the same answer for each string."""
    holder = _holding(Annotated[str, Pattern(pattern)])
    expected = re.search(pattern, text) is not None
    value = {"value": text}
    assert (len(check(value, holder)[1]) == 0) is expected
    assert Draft202012Validator(json_schema(holder)).is_valid(value) is expected
    adapter = TypeAdapter(holder)
    assert Draft202012Validator(adapter.json_schema()).is_valid(value) is expected
    if expected:
        assert adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError) as raised:
            adapter.validate_python(value)
        assert [each["type"] for each in raised.value.errors()] == ["string_pattern_mismatch"]


def test_pydantic_writes_a_pattern_into_its_json_schema() -> None:
    """pydantic's JSON Schema of a string type holds the `Pattern` of the type as `pattern`."""
    schema = TypeAdapter(Annotated[str, Pattern("^a")]).json_schema()
    assert schema == {"type": "string", "pattern": "^a"}


def test_error_the_schema_of_a_type_with_two_patterns() -> None:
    """A JSON Schema of a string takes one pattern. `json_schema` raises for a type that carries two. The checker refuses the type too."""
    with pytest.raises(TypeError, match="a string type carries one pattern"):
        json_schema(_holding(Annotated[str, Pattern("^a"), Pattern("b$")]))


@pytest.mark.parametrize(
    "annotation",
    [Annotated[str, Pattern("^a"), Pattern("b$")], Annotated[str, Pattern("^a"), Pattern("^a")]],
    ids=["two-patterns", "the-same-twice"],
)
def test_error_pydantic_writes_the_schema_of_a_type_with_two_patterns(annotation: object) -> None:
    """A JSON Schema of a string takes one pattern. pydantic raises when it writes the schema of a type that carries two. The checker refuses the same types."""
    adapter: TypeAdapter[str] = TypeAdapter(annotation)
    with pytest.raises(TypeError, match="a string type carries one pattern"):
        adapter.json_schema()


def test_error_pydantic_reads_a_pattern_on_what_is_not_a_string() -> None:
    """pydantic raises when it builds the schema of a type with a `Pattern` on something that is not a string. No value of the type reaches the regular expression."""
    with pytest.raises(TypeError, match="a pattern is on a string, and a string or null is not"):
        TypeAdapter(_annotated[str | None, Pattern("^a")])


class _HoldsADeclaration(TypedDict, closed=True):
    value: ZarrV3DeclarationJSON


class _HoldsAMandatoryDeclaration(TypedDict, closed=True):
    value: ZarrV3MandatoryDeclarationJSON


@pytest.mark.parametrize(
    ("kind", "holder", "takes_false"),
    [
        (CodecDefinition, _HoldsADeclaration, True),
        (StorageTransformerDefinition, _HoldsADeclaration, True),
        (DataTypeDefinition, _HoldsAMandatoryDeclaration, False),
        (ChunkGridDefinition, _HoldsAMandatoryDeclaration, False),
        (ChunkKeyEncodingDefinition, _HoldsAMandatoryDeclaration, False),
    ],
    ids=["codec", "storage-transformer", "data-type", "chunk-grid", "chunk-key-encoding"],
)
@pytest.mark.parametrize(
    ("declaration", "accepted"),
    [
        ("acme", True),
        ({"name": "acme"}, True),
        ({"name": "acme", "configuration": {}}, True),
        ({"name": "acme", "configuration": {"level": [1, None]}}, True),
        ({"name": "acme", "must_understand": True}, True),
        ({"name": "https://example.com/acme"}, True),
        # None stands for "only a kind that a reader may ignore accepts this".
        ({"name": "acme", "must_understand": False}, None),
        ("Acme", False),
        ("acme\n", False),
        ("", False),
        ({"name": "Acme"}, False),
        ({"name": 5}, False),
        ({}, False),
        ({"name": "acme", "must_understand": 1}, False),
        ({"name": "acme", "must_understand": 0}, False),
        ({"name": "acme", "must_understand": "true"}, False),
        ({"name": "acme", "must_understand": None}, False),
        ({"name": "acme", "configuration": None}, False),
        ({"name": "acme", "configuration": []}, False),
        ({"name": "acme", "extra": 1}, False),
        (5, False),
        (None, False),
        (["acme"], False),
    ],
)
def test_the_type_of_a_declaration_says_what_the_reader_accepts(
    kind: type[ZarrV3Kind],
    holder: type,
    takes_false: bool,
    declaration: JSONValue,
    accepted: bool | None,
) -> None:
    """The JSON type of a declaration says everything a reader checks of a declaration that no definition claims.

    A codec and a storage transformer have the type `ZarrV3DeclarationJSON`. A data
    type, a chunk grid and a chunk key encoding have `ZarrV3MandatoryDeclarationJSON`,
    which does not take a `must_understand` of `false`. The reader, `check` over the
    type, the JSON Schema of the type, the JSON Schema of the declaration and pydantic's
    JSON Schema of the type all accept the same declarations.
    """
    expected = takes_false if accepted is None else accepted
    empty = ZarrV3Context()
    value = {"value": declaration}
    assert (len(resolve(declaration, kind, empty)[1]) == 0) is expected
    assert (len(check(value, holder)[1]) == 0) is expected
    assert Draft202012Validator(json_schema(holder)).is_valid(value) is expected
    written = declaration_json_schema_v3(kind, context=empty)
    assert Draft202012Validator(written).is_valid(declaration) is expected
    assert Draft202012Validator(TypeAdapter(holder).json_schema()).is_valid(value) is expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (CodecDefinition, ZarrV3DeclarationJSON),
        (StorageTransformerDefinition, ZarrV3DeclarationJSON),
        (DataTypeDefinition, ZarrV3MandatoryDeclarationJSON),
        (ChunkGridDefinition, ZarrV3MandatoryDeclarationJSON),
        (ChunkKeyEncodingDefinition, ZarrV3MandatoryDeclarationJSON),
    ],
    ids=["codec", "storage-transformer", "data-type", "chunk-grid", "chunk-key-encoding"],
)
def test_every_alias_of_a_kind_names_the_type_of_its_declaration(
    kind: type[ZarrV3Kind], expected: object
) -> None:
    """A kind with two aliases, such as a codec, names one JSON type with both. The reader checks an envelope against the type of the first alias."""
    assert len(kind.declaration_aliases) != 0
    assert all(alias.__value__ == expected for alias in kind.declaration_aliases)
