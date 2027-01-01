"""Tests for `zarr_metadata.pydantic`, the optional pydantic field-type module.

The hand-rolled recipes in `test_pydantic.py` document how the integration
works; this module ships it. Instances are the CORE model classes (no
parallel hierarchy), so values interoperate freely with non-pydantic code.
"""

import json
import math
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.json_schema import JsonSchemaMode

import zarr_metadata.pydantic as zmp
from zarr_metadata import _pydantic_schema
from zarr_metadata.definition import AcceptedDeclaration, UnclaimedDeclaration
from zarr_metadata.json_schema import json_schema, node_metadata_json_schema_v3
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
)
from zarr_metadata.problems import ValidationProblem
from zarr_metadata.typed_json import JSONValue
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
from zarr_metadata.v2.group import ZarrV2GroupMetadataJSON
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, CORE_CONTEXT, ZarrV3Context

V3_ARRAY_DOC = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
V2_ARRAY_DOC = dict(ZarrV2ArrayMetadata.create_default(shape=(4,), chunks=(2,)).to_json())
V3_GROUP_DOC = {"zarr_format": 3, "node_type": "group", "attributes": {"a": 1}}
V2_GROUP_DOC = {"zarr_format": 2, "attributes": {"a": 1}}
V3_CONSOLIDATED_DOC = {
    "kind": "inline",
    "must_understand": False,
    "metadata": {"a": dict(V3_ARRAY_DOC)},
}
V2_CONSOLIDATED_DOC = {
    "zarr_consolidated_format": 1,
    "metadata": {".zgroup": {"zarr_format": 2}},
}

FIELD_CASES = [
    pytest.param(zmp.ZarrV3ArrayMetadataField, ZarrV3ArrayMetadata, V3_ARRAY_DOC, id="array-v3"),
    pytest.param(zmp.ZarrV2ArrayMetadataField, ZarrV2ArrayMetadata, V2_ARRAY_DOC, id="array-v2"),
    pytest.param(zmp.ZarrV3GroupMetadataField, ZarrV3GroupMetadata, V3_GROUP_DOC, id="group-v3"),
    pytest.param(zmp.ZarrV2GroupMetadataField, ZarrV2GroupMetadata, V2_GROUP_DOC, id="group-v2"),
    pytest.param(
        zmp.ZarrV3ConsolidatedMetadataField,
        ZarrV3ConsolidatedMetadata,
        V3_CONSOLIDATED_DOC,
        id="consolidated-v3",
    ),
    pytest.param(
        zmp.ZarrV2ConsolidatedMetadataField,
        ZarrV2ConsolidatedMetadata,
        V2_CONSOLIDATED_DOC,
        id="consolidated-v2",
    ),
]


@pytest.mark.parametrize(("field_type", "model_cls", "doc"), FIELD_CASES)
def test_field_type_validates_and_dumps_canonically(
    field_type: object, model_cls: type, doc: dict[str, object]
) -> None:
    """Each field type parses its raw document into the CORE model class,
    passes existing instances through unchanged, and dumps the canonical
    document via to_json."""
    adapter = TypeAdapter(field_type)
    model = adapter.validate_python(doc)
    assert type(model) is model_cls
    assert adapter.validate_python(model) is model
    assert adapter.dump_python(model) == model.to_json()


def test_core_instances_interoperate() -> None:
    """A core model instance (e.g. returned by zarr-python) drops straight
    into a pydantic field — the reason the module ships Annotated aliases over
    the core classes rather than pydantic-aware subclasses."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    core = ZarrV3ArrayMetadata.from_json(V3_ARRAY_DOC)
    manifest = Manifest(metadata=core)
    assert manifest.metadata is core


def test_validation_error_carries_problems() -> None:
    """A defective document fails with the library's loc-annotated messages."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    doc = dict(V3_ARRAY_DOC)
    del doc["chunk_key_encoding"]
    with pytest.raises(ValidationError) as raised:
        Manifest.model_validate({"metadata": doc})
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (
        "missing_key",
        ("metadata", "chunk_key_encoding"),
        "missing required key 'chunk_key_encoding'",
    )
    # For a missing key, the input is the object that lacks the key, as in pydantic's own errors.
    assert error["input"] == doc


def test_json_schema_generation() -> None:
    """model_json_schema works, describing the document form each field accepts."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    schema = Manifest.model_json_schema()
    metadata_schema = schema["$defs"]["ZarrV3ArrayMetadataJSON"]
    assert schema["properties"]["metadata"]["$ref"] == "#/$defs/ZarrV3ArrayMetadataJSON"
    assert metadata_schema["required"] == [
        "zarr_format",
        "node_type",
        "data_type",
        "shape",
        "chunk_grid",
        "chunk_key_encoding",
        "fill_value",
        "codecs",
    ]
    assert metadata_schema["properties"]["zarr_format"] == {
        "const": 3,
        "title": "Zarr Format",
        "type": "integer",
    }


def test_json_schema_generation_emits_no_warnings() -> None:
    """Consumers can generate every public integration schema without warning filters."""
    field_types = (
        zmp.ZarrV3ArrayMetadataField,
        zmp.ZarrV2ArrayMetadataField,
        zmp.ZarrV3GroupMetadataField,
        zmp.ZarrV2GroupMetadataField,
        zmp.ZarrV3ConsolidatedMetadataField,
        zmp.ZarrV2ConsolidatedMetadataField,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for field_type in field_types:
            TypeAdapter(field_type).json_schema()


def test_v2_recursive_structured_dtype_is_in_pydantic_schema() -> None:
    """The schema accepts nested structured dtypes supported by the v2 specification."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["dtype"] = [["outer", [["inner", "<i4"]]]]
    doc["fill_value"] = None
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).dtype.to_json() == (("outer", (("inner", "<i4"),)),)
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def _assert_runtime_and_schema_reject(
    field_type: object, document: Mapping[str, JSONValue]
) -> None:
    adapter = TypeAdapter(field_type)
    with pytest.raises(ValidationError):
        adapter.validate_python(document)
    assert list(Draft202012Validator(adapter.json_schema()).iter_errors(document))


def test_v3_array_schema_rejects_empty_codecs() -> None:
    """The generated schema mirrors the runtime non-empty codec pipeline rule."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["codecs"] = []

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


def test_array_schemas_reject_negative_dimensions() -> None:
    """Both array schemas mirror the runtime non-negative dimension rule."""
    for field_type, source in (
        (zmp.ZarrV3ArrayMetadataField, V3_ARRAY_DOC),
        (zmp.ZarrV2ArrayMetadataField, V2_ARRAY_DOC),
    ):
        doc = json.loads(json.dumps(source))
        doc["shape"] = [-1]
        _assert_runtime_and_schema_reject(field_type, doc)


def test_v2_array_schema_allows_empty_filters() -> None:
    """The v2 schema, like the runtime, accepts an empty list, because the spec says "a list ... or null" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79)."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["filters"] = []
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).filters == ()
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


@pytest.mark.parametrize("field", ["data_type", "chunk_grid", "chunk_key_encoding"])
def test_v3_array_schema_rejects_false_where_the_spec_does_not_support_it(field: str) -> None:
    """A data type, a chunk grid or a chunk key encoding cannot set `must_understand` to false, in the schema or at runtime."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc[field] = {"name": "example", "must_understand": False}

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


@pytest.mark.parametrize("field", ["codecs", "storage_transformers"])
def test_v3_array_schema_accepts_false_on_a_codec_or_a_storage_transformer(field: str) -> None:
    """A codec or a storage transformer can set `must_understand` to false, in the schema and at runtime, and the field writes it back."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    entry = {"name": "example", "must_understand": False}
    doc[field] = [*doc.get(field, []), entry]
    adapter = TypeAdapter(zmp.ZarrV3ArrayMetadataField)

    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)
    model = adapter.validate_python(doc)
    assert adapter.dump_python(model, mode="json")[field][-1] == entry


def test_declaration_schema_rejects_unknown_members() -> None:
    """Named-configuration envelopes are closed in both runtime and schema validation."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["codecs"] = [{"name": "bytes", "unexpected": 1}]

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


@pytest.mark.parametrize(
    ("field_type", "source"),
    [
        (zmp.ZarrV2GroupMetadataField, V2_GROUP_DOC),
        (zmp.ZarrV2ConsolidatedMetadataField, V2_CONSOLIDATED_DOC),
    ],
)
def test_v2_schema_rejects_unknown_document_members(
    field_type: object, source: dict[str, object]
) -> None:
    """Closed v2 merged documents expose their runtime boundary in JSON Schema."""
    doc = json.loads(json.dumps(source))
    doc["unexpected"] = 1

    _assert_runtime_and_schema_reject(field_type, doc)


def test_v2_array_schema_allows_unknown_document_members() -> None:
    """The v2 array document is open ("SHOULD be ignored", https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92) in both runtime and schema validation. An unknown member is kept as written."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["unexpected"] = 1
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).to_json()["unexpected"] == 1
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def test_v3_array_schema_allows_unknown_extension_fields() -> None:
    """Schema constraints do not close the v3 top-level extension namespace."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["vendor_extension"] = {"anything": [1, 2]}
    adapter = TypeAdapter(zmp.ZarrV3ArrayMetadataField)

    held = adapter.validate_python(doc).extra_fields["vendor_extension"]
    assert held.to_json() == {"vendor_extension": {"anything": (1, 2)}}
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def test_json_roundtrip() -> None:
    """model_dump_json output re-validates to an equal pydantic model."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    manifest = Manifest.model_validate({"metadata": V3_ARRAY_DOC})
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_core_package_does_not_import_pydantic() -> None:
    """Importing zarr_metadata (in a fresh interpreter) must not import
    pydantic: the integration is opt-in via zarr_metadata.pydantic."""
    import subprocess
    import sys

    code = "import sys, zarr_metadata; assert 'pydantic' not in sys.modules, 'leaked'"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_non_finite_attribute_is_kept_by_constants_serialization() -> None:
    """Pydantic writes a non-finite number as `null` unless the enclosing
    model writes it the way the store does. The module docstring explains how."""

    class Manifest(BaseModel):
        model_config = ConfigDict(ser_json_inf_nan="constants")
        metadata: zmp.ZarrV3GroupMetadataField

    document = b'{"metadata": {"zarr_format": 3, "node_type": "group", "attributes": {"x": NaN}}}'
    written = Manifest.model_validate_json(document).model_dump_json()
    held = Manifest.model_validate_json(written).metadata.attributes["x"]
    assert isinstance(held, float)
    assert math.isnan(held)


# --- the context a v3 field type reads in ------------------------------------

_WITH_ZSTD = ZarrV3ArrayMetadata.create_default(
    shape=(4,),
    codecs=({"name": "bytes"}, {"name": "zstd", "configuration": {"level": 3, "checksum": False}}),
).to_json()


@pytest.mark.parametrize(
    ("context", "read"),
    [
        (None, True),
        (CORE_CONTEXT, False),
        ({zmp.CONTEXT_KEY: CORE_CONTEXT}, False),
        ({"another validator's": 1}, True),
    ],
    ids=["none", "a-context", "a-mapping-holding-one", "a-mapping-holding-none"],
)
def test_a_v3_field_type_takes_its_context_from_the_validation_context(
    context: object, read: bool
) -> None:
    """pydantic passes the validation context to every validator. When it is a `Context`, the field type reads in it. When it is a mapping, the field type reads in the `Context` under `CONTEXT_KEY`. Otherwise the field type reads in the default. `zstd` is an extension, so `CORE_CONTEXT` leaves it unclaimed."""
    model = TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(_WITH_ZSTD, context=context)
    assert isinstance(model.codecs[1], AcceptedDeclaration) is read


class _Bound(BaseModel):
    """A model whose field is read in `CORE_CONTEXT`, whatever the validation context holds."""

    metadata: Annotated[ZarrV3ArrayMetadata, zmp.InContext(CORE_CONTEXT)]


def test_a_field_bound_to_a_context_reads_in_that_context() -> None:
    """`Annotated[ZarrV3ArrayMetadata, InContext(CORE_CONTEXT)]` reads a document in `CORE_CONTEXT`, whatever the validation context holds, and reads an instance again in `CORE_CONTEXT`: an instance read in `CORE_CONTEXT` with `zstd` unclaimed stays as it is. The field writes the document as written, and a type checker sees the model class."""
    for context in (
        None,
        CORE_AND_EXTENSIONS_CONTEXT,
        {zmp.CONTEXT_KEY: CORE_AND_EXTENSIONS_CONTEXT},
    ):
        read = _Bound.model_validate({"metadata": _WITH_ZSTD}, context=context).metadata
        assert read.context == CORE_CONTEXT
        assert isinstance(read.codecs[1], UnclaimedDeclaration)
    held = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_CONTEXT)
    assert _Bound(metadata=held).metadata == held
    assert _Bound(metadata=held).model_dump()["metadata"] == held.to_json()


_NO_EXTRA_FIELDS = ZarrV3Context()
"""A v3 context that leaves `consolidated_metadata` unclaimed."""


class _BoundGroup(BaseModel):
    """A model with a group field bound to `_NO_EXTRA_FIELDS`."""

    metadata: Annotated[ZarrV3GroupMetadata, zmp.InContext(_NO_EXTRA_FIELDS)]


class _DefaultGroup(BaseModel):
    """A model with a group field that accepts a context at validation time."""

    metadata: zmp.ZarrV3GroupMetadataField


def _read_bound(document: object) -> BaseModel:
    return _BoundGroup.model_validate({"metadata": document})


def _read_with_validation_context(document: object) -> BaseModel:
    return _DefaultGroup.model_validate({"metadata": document}, context=_NO_EXTRA_FIELDS)


def _read_as_an_instance(document: object) -> BaseModel:
    return _DefaultGroup(metadata=ZarrV3GroupMetadata(document, context=_NO_EXTRA_FIELDS))


_ANOTHER_KIND = {"kind": "elsewhere", "url": "s3://bucket", "must_understand": False}
_GROUP_LISTING_ELSEWHERE = {
    "zarr_format": 3,
    "node_type": "group",
    "consolidated_metadata": _ANOTHER_KIND,
}


@pytest.mark.parametrize(
    "read",
    [_read_bound, _read_with_validation_context, _read_as_an_instance],
    ids=["in-context", "validation-context", "instance"],
)
def test_a_field_writes_an_unclaimed_member_however_its_context_was_given(
    read: Callable[[object], BaseModel],
) -> None:
    """Preserve unclaimed `consolidated_metadata` in Python and JSON dumps.

    Exercise a bound context, a validation context, and an existing group instance.
    """
    model = read(_GROUP_LISTING_ELSEWHERE)
    assert model.model_dump() == {"metadata": _GROUP_LISTING_ELSEWHERE}
    assert json.loads(model.model_dump_json()) == {"metadata": _GROUP_LISTING_ELSEWHERE}


_NO_DEFINITIONS_V2 = ZarrV2Context()
"""A v2 context that leaves data types and codecs unclaimed."""

_UNCLAIMED_CASES = [
    pytest.param(
        zmp.ZarrV3GroupMetadataField,
        _NO_EXTRA_FIELDS,
        _GROUP_LISTING_ELSEWHERE,
        id="group-v3-consolidated-of-another-kind",
    ),
    pytest.param(
        zmp.ZarrV3GroupMetadataField,
        _NO_EXTRA_FIELDS,
        {
            **V3_GROUP_DOC,
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": False,
                "metadata": {},
                "written_by": "x",
            },
        },
        id="group-v3-inline-with-another-member",
    ),
    pytest.param(
        zmp.ZarrV3GroupMetadataField,
        _NO_EXTRA_FIELDS,
        {**V3_GROUP_DOC, "consolidated_metadata": [1, [2.5, None]]},
        id="group-v3-consolidated-not-an-object",
    ),
    pytest.param(
        zmp.ZarrV3ConsolidatedMetadataField,
        _NO_EXTRA_FIELDS,
        {
            "kind": "inline",
            "must_understand": False,
            "metadata": {"a": _GROUP_LISTING_ELSEWHERE, "a/b": dict(V3_ARRAY_DOC)},
        },
        id="consolidated-v3-listing-such-a-group",
    ),
    pytest.param(
        zmp.ZarrV3ArrayMetadataField,
        _NO_EXTRA_FIELDS,
        {
            **V3_ARRAY_DOC,
            "data_type": {"name": "acme.type", "configuration": {"a": [1, {"b": None}]}},
            "fill_value": {"x": [1, 2]},
            "codecs": [{"name": "acme.codec", "configuration": {"levels": [1, 2]}}],
            "acme.field": {"must_understand": False, "more": [1]},
        },
        id="array-v3-declarations",
    ),
    pytest.param(
        zmp.ZarrV2ArrayMetadataField,
        _NO_DEFINITIONS_V2,
        {**V2_ARRAY_DOC, "dtype": [["a", "<i4", 3], [["title", "b"], "<f8"], ["c"]]},
        id="array-v2-records-the-default-context-refuses",
    ),
    pytest.param(
        zmp.ZarrV2ArrayMetadataField,
        _NO_DEFINITIONS_V2,
        {
            **V2_ARRAY_DOC,
            "dtype": "<Q9",
            "fill_value": [1, {"a": None}],
            "compressor": {"id": "acme", "levels": [1, {"a": 2}]},
            "filters": [{"id": "acme.filter", "k": None}],
        },
        id="array-v2-declarations",
    ),
    pytest.param(
        zmp.ZarrV2ConsolidatedMetadataField,
        _NO_DEFINITIONS_V2,
        {
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": {"zarr_format": 2},
                "a/.zarray": {**V2_ARRAY_DOC, "dtype": [["a", "<i4", 3]]},
            },
        },
        id="consolidated-v2-listing-such-an-array",
    ),
]
"""Metadata examples with members left unclaimed by a context with no definitions."""


@pytest.mark.parametrize(("field_type", "context", "document"), _UNCLAIMED_CASES)
def test_a_field_writes_what_no_definition_claims_as_it_was_written(
    field_type: object, context: ZarrV3Context | ZarrV2Context, document: dict[str, Any]
) -> None:
    """Check that Python and JSON dumps match `to_json` for unclaimed metadata."""
    adapter: TypeAdapter[Any] = TypeAdapter(field_type)
    model = adapter.validate_python(document, context=context)
    written = model.to_json()
    assert json.loads(json.dumps(written)) == json.loads(json.dumps(document))
    assert adapter.dump_python(model) == written
    assert json.loads(adapter.dump_json(model)) == json.loads(json.dumps(written))


def test_the_schema_a_field_writes_accepts_what_a_context_with_no_definitions_reads() -> None:
    """Check the schemas for unclaimed v3 consolidated metadata and v2 dtypes."""
    group = TypeAdapter(zmp.ZarrV3GroupMetadataField)
    assert "consolidated_metadata" in group.json_schema(mode="validation")["properties"]
    written_group = group.json_schema(mode="serialization")
    assert "consolidated_metadata" not in written_group["properties"]
    assert Draft202012Validator(written_group).is_valid(_GROUP_LISTING_ELSEWHERE)

    array = TypeAdapter(zmp.ZarrV2ArrayMetadataField)
    document = json.loads(json.dumps({**V2_ARRAY_DOC, "dtype": [["a", "<i4", 3]]}))
    assert not Draft202012Validator(array.json_schema(mode="validation")).is_valid(document)
    assert Draft202012Validator(array.json_schema(mode="serialization")).is_valid(document)
    written_array = Draft202012Validator(array.json_schema(mode="serialization"))
    for dtype in (5, {"a": 1}, None):
        assert not written_array.is_valid({**document, "dtype": dtype})


@pytest.mark.parametrize(
    ("read", "written", "differing"),
    [
        (
            _pydantic_schema.ZarrV3GroupMetadataJSON,
            _pydantic_schema.ZarrV3WrittenGroupMetadataJSON,
            {"consolidated_metadata"},
        ),
        (
            _pydantic_schema.ZarrV3ConsolidatedMetadataJSON,
            _pydantic_schema.ZarrV3WrittenConsolidatedMetadataJSON,
            {"metadata"},
        ),
        (
            _pydantic_schema.ZarrV2ArrayMetadataJSON,
            _pydantic_schema.ZarrV2WrittenArrayMetadataJSON,
            {"dtype"},
        ),
    ],
    ids=["group-v3", "consolidated-v3", "array-v2"],
)
def test_the_type_a_field_writes_is_the_type_it_reads_but_for_the_members_named(
    read: Any,  # noqa: ANN401 - a TypedDict class
    written: Any,  # noqa: ANN401 - a TypedDict class
    differing: set[str],
) -> None:
    """Compare the validation and serialization TypedDicts.

    Check member types and required keys outside the expected differences, along
    with the rules for extra fields.
    """
    declared = read.__annotations__.keys() | written.__annotations__.keys()
    assert {
        name
        for name in declared
        if read.__annotations__.get(name) != written.__annotations__.get(name)
    } == differing
    assert read.__required_keys__ - differing == written.__required_keys__ - differing
    assert (read.__closed__, read.__extra_items__) == (written.__closed__, written.__extra_items__)


@pytest.mark.parametrize("mode", ["validation", "serialization"])
@pytest.mark.parametrize(
    ("bound", "field_type"),
    [
        (Annotated[ZarrV3ArrayMetadata, zmp.InContext(CORE_CONTEXT)], zmp.ZarrV3ArrayMetadataField),
        (Annotated[ZarrV3GroupMetadata, zmp.InContext(CORE_CONTEXT)], zmp.ZarrV3GroupMetadataField),
        (
            Annotated[ZarrV3ConsolidatedMetadata, zmp.InContext(CORE_CONTEXT)],
            zmp.ZarrV3ConsolidatedMetadataField,
        ),
        (
            Annotated[ZarrV2ArrayMetadata, zmp.InContext(CORE_V2_CONTEXT)],
            zmp.ZarrV2ArrayMetadataField,
        ),
        (
            Annotated[ZarrV2GroupMetadata, zmp.InContext(CORE_V2_CONTEXT)],
            zmp.ZarrV2GroupMetadataField,
        ),
        (
            Annotated[ZarrV2ConsolidatedMetadata, zmp.InContext(CORE_V2_CONTEXT)],
            zmp.ZarrV2ConsolidatedMetadataField,
        ),
    ],
    ids=[
        "array-v3",
        "group-v3",
        "consolidated-v3",
        "array-v2",
        "group-v2",
        "consolidated-v2",
    ],
)
def test_a_field_bound_to_a_context_has_the_schema_of_its_field_type(
    bound: object,
    field_type: object,
    mode: JsonSchemaMode,
) -> None:
    """A field bound to a context reads and writes the same documents as the field type of its model class, so its JSON Schema is the field type's, for validation and for serialization."""
    assert TypeAdapter(bound).json_schema(mode=mode) == TypeAdapter(field_type).json_schema(
        mode=mode
    )


def test_error_a_field_bound_to_a_context_refuses_an_instance_it_reads_differently() -> None:
    """An instance read where `zstd` is claimed would lose that meaning in `CORE_CONTEXT`, so a field bound to `CORE_CONTEXT` refuses it with a `ValidationError`, rather than passing it through in its own context."""
    with pytest.raises(ValidationError):
        _Bound(metadata=ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT))


def test_error_a_field_bound_to_a_context_of_the_other_format() -> None:
    """A field of a v3 model bound to a v2 context is refused when pydantic builds its schema, as every v3 reader refuses a v2 context."""
    with pytest.raises(TypeError, match="context: expected a ZarrV3Context, got a ZarrV2Context"):
        TypeAdapter(Annotated[ZarrV3ArrayMetadata, zmp.InContext(CORE_V2_CONTEXT)])


def test_error_a_context_given_to_validation_reads_an_instance_in_it() -> None:
    """A `Context` given as the validation context reads an instance again in that `Context`, as a bound field does, so an instance that would lose a meaning there is refused. With none given, an instance passes through unchanged."""
    adapter = TypeAdapter(zmp.ZarrV3ArrayMetadataField)
    instance = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    assert adapter.validate_python(instance) is instance
    with pytest.raises(ValidationError):
        adapter.validate_python(instance, context=CORE_CONTEXT)


_WAYS_TO_GIVE_A_CONTEXT = [
    pytest.param(
        lambda value, context: TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            value, context=context
        ),
        id="validation-context",
    ),
    pytest.param(
        lambda value, context: TypeAdapter(
            Annotated[ZarrV3ArrayMetadata, zmp.InContext(context)]
        ).validate_python(value),
        id="in-context",
    ),
]


@pytest.mark.parametrize("validate", _WAYS_TO_GIVE_A_CONTEXT)
def test_error_an_instance_a_context_finds_problems_in_reports_each_one(validate: Any) -> None:  # noqa: ANN401 - a validating function
    """An instance read again in a context that claims more can show problems its own context did not check. pydantic gets one line error per problem, with the problem's kind as its type, at its location, and the value found there as its input, as for a document."""
    document: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
    document["codecs"] = (
        *document["codecs"],
        {"name": "gzip", "configuration": {"level": 99}},
        {"name": "zstd", "configuration": {"level": "x", "checksum": False}},
    )
    instance = ZarrV3ArrayMetadata(document, context=ZarrV3Context())
    with pytest.raises(ValidationError) as raised:
        validate(instance, CORE_AND_EXTENSIONS_CONTEXT)
    assert [(line["type"], line["loc"], line["input"]) for line in raised.value.errors()] == [
        ("invalid_value", ("codecs", 1, "configuration", "level"), 99),
        ("invalid_type", ("codecs", 2, "configuration", "level"), "x"),
    ]


@pytest.mark.parametrize("validate", _WAYS_TO_GIVE_A_CONTEXT)
def test_error_an_instance_a_context_reads_differently_reports_each_conflict(validate: Any) -> None:  # noqa: ANN401 - a validating function
    """An instance read where `zstd` is claimed would lose that meaning in `CORE_CONTEXT`. pydantic gets one `context_conflict` line error per conflict, at the declaration it is in, with that declaration as written as its input, and a message that names the codec."""
    instance = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    with pytest.raises(ValidationError) as raised:
        validate(instance, CORE_CONTEXT)
    (line,) = raised.value.errors()
    assert (line["type"], line["loc"]) == ("context_conflict", ("codecs", 1))
    assert line["input"] == instance.to_json()["codecs"][1]
    assert "zstd" in line["msg"]


_ZLIB_V2 = {"id": "zlib", "level": 1}


_V3_LISTING_WITH_ZSTD = ZarrV3ConsolidatedMetadata(
    {**V3_CONSOLIDATED_DOC, "metadata": {"a": _WITH_ZSTD}}, context=CORE_AND_EXTENSIONS_CONTEXT
)
_V2_LISTING_WITH_ZLIB = ZarrV2ConsolidatedMetadata(
    {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            "a/.zarray": {**V2_ARRAY_DOC, "compressor": _ZLIB_V2},
        },
    },
    context=CORE_V2_CONTEXT,
)
_V2_WITHOUT_CODECS = ZarrV2Context(data_types=CORE_V2_CONTEXT.data_types.values())


@pytest.mark.parametrize(
    ("validate", "instance", "loc", "found", "named"),
    [
        pytest.param(
            lambda value: TypeAdapter(zmp.ZarrV3ConsolidatedMetadataField).validate_python(
                value, context=CORE_CONTEXT
            ),
            _V3_LISTING_WITH_ZSTD,
            ("metadata", "a", "codecs", 1),
            _WITH_ZSTD["codecs"][1],
            "zstd",
            id="v3-validation-context",
        ),
        pytest.param(
            lambda value: TypeAdapter(
                Annotated[ZarrV3ConsolidatedMetadata, zmp.InContext(CORE_CONTEXT)]
            ).validate_python(value),
            _V3_LISTING_WITH_ZSTD,
            ("metadata", "a", "codecs", 1),
            _WITH_ZSTD["codecs"][1],
            "zstd",
            id="v3-in-context",
        ),
        pytest.param(
            lambda value: TypeAdapter(zmp.ZarrV2ConsolidatedMetadataField).validate_python(
                value, context={zmp.CONTEXT_KEY_V2: _V2_WITHOUT_CODECS}
            ),
            _V2_LISTING_WITH_ZLIB,
            ("metadata", "a/.zarray", "compressor"),
            _ZLIB_V2,
            "zlib",
            id="v2-validation-context",
        ),
        pytest.param(
            lambda value: TypeAdapter(
                Annotated[ZarrV2ConsolidatedMetadata, zmp.InContext(_V2_WITHOUT_CODECS)]
            ).validate_python(value),
            _V2_LISTING_WITH_ZLIB,
            ("metadata", "a/.zarray", "compressor"),
            _ZLIB_V2,
            "zlib",
            id="v2-in-context",
        ),
    ],
)
def test_error_a_consolidated_instance_a_context_reads_differently_reports_each_conflict(
    validate: Callable[[object], object],
    instance: object,
    loc: tuple[str | int, ...],
    found: object,
    named: str,
) -> None:
    """A consolidated instance read again in a context that claims less would lose the meaning of a listed node's declaration, through a validation context or a field bound with `InContext`. pydantic gets one `context_conflict` line error, located at the declaration inside the listed node, a node's path for v3 and its file for v2, with that declaration as written as its input, and a message that names the codec."""
    with pytest.raises(ValidationError) as raised:
        validate(instance)
    (line,) = raised.value.errors()
    assert (line["type"], line["loc"]) == ("context_conflict", loc)
    assert line["input"] == found
    assert named in line["msg"]


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[ZarrV3ArrayMetadata | None, zmp.InContext(CORE_CONTEXT)],
        Annotated[dict[str, Any], zmp.InContext(CORE_CONTEXT)],
    ],
    ids=["an-optional-model", "a-dict"],
)
def test_error_in_context_annotates_a_model_class(annotation: object) -> None:
    """`InContext` reads a document as one model class of this package, so annotating anything else, such as an optional model or a `dict`, is a `TypeError` when pydantic builds the schema."""
    with pytest.raises(TypeError, match="InContext annotates a model class of zarr_metadata.model"):
        TypeAdapter(annotation)


def test_error_in_context_takes_a_context() -> None:
    """`InContext` fixes a context, so `None` is a `TypeError` when it is built."""
    with pytest.raises(TypeError, match="InContext takes a ZarrV3Context or a ZarrV2Context"):
        zmp.InContext(None)  # pyright: ignore[reportArgumentType]


def test_error_a_validation_context_names_a_key_of_this_package_it_does_not_have() -> None:
    """A mapping validation context with a key that starts like this package's keys, but is not one of them, is a `TypeError`, so a misspelled key is not read as no `Context` at all."""
    with pytest.raises(TypeError, match="zarr_metadata_contxt"):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            _WITH_ZSTD, context={"zarr_metadata_contxt": CORE_CONTEXT}
        )


def test_error_a_validation_context_holds_a_value_that_is_not_a_context() -> None:
    with pytest.raises(TypeError, match=zmp.CONTEXT_KEY):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            _WITH_ZSTD, context={zmp.CONTEXT_KEY: "CORE_CONTEXT"}
        )


def test_each_problem_is_a_line_error_of_pydantic_s() -> None:
    # Problems are reported the way pydantic reports its own errors: one line
    # error per problem, with the problem's kind as its type, at the problem's
    # loc under the field's loc, with the input found there and the expected
    # values. A message that contains JSON is kept unchanged.
    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    doc = {
        **V3_ARRAY_DOC,
        "fill_value": {"a": 1},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 12}},
        ],
    }
    with pytest.raises(ValidationError) as raised:
        Manifest.model_validate({"metadata": doc})
    errors = raised.value.errors()
    assert [(e["type"], e["loc"], e["input"]) for e in errors] == [
        ("invalid_value", ("metadata", "codecs", 1, "configuration", "level"), 12),
        ("invalid_type", ("metadata", "fill_value"), {"a": 1}),
    ]
    assert errors[0].get("ctx") == {"ge": 0, "le": 9}
    assert errors[1]["msg"] == 'expected an integer, got {"a": 1}'


def test_a_message_holding_a_ctx_placeholder_is_reported_as_it_is() -> None:
    # pydantic renders a message as a template over its ctx, with no way to
    # escape a placeholder. A document value written as `{expected}` would be
    # shown as the ctx's `expected`. So such a message is passed whole in the
    # ctx instead.
    doc = {**V3_ARRAY_DOC, "zarr_format": "{expected}"}
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(doc)
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (
        "invalid_type",
        ("zarr_format",),
        'expected 3, got "{expected}"',
    )
    assert error.get("ctx") == {"expected": (3,), "message": 'expected 3, got "{expected}"'}


def test_a_ctx_key_named_message_yields_to_a_message_holding_a_placeholder() -> None:
    # The `message` key that carries the message goes last in the ctx, so no
    # ctx key after it is substituted into the carried text. When no message
    # needs to be carried, a ctx key named `message` is kept.
    ctx = {"message": "theirs", "expected": 3}
    problem = ValidationProblem(("a",), 'got "{expected}"', "invalid_value", ctx=ctx)
    error = ValidationError.from_exception_data("T", [zmp._line_error(problem, {"a": 1})]).errors()[
        0
    ]
    assert error["msg"] == 'got "{expected}"'
    assert error.get("ctx") == {"expected": 3, "message": 'got "{expected}"'}
    assert list(error.get("ctx", {})) == ["expected", "message"]
    plain = ValidationProblem(("a",), "got 1", "invalid_value", ctx=ctx)
    error = ValidationError.from_exception_data("T", [zmp._line_error(plain, {"a": 1})]).errors()[0]
    assert (error["msg"], error.get("ctx")) == ("got 1", ctx)


def test_a_line_error_for_what_a_problem_could_not_hold_reports_what_sits_there() -> None:
    # A problem holds no input when the value is not JSON that a reader walks
    # (here, an `AcceptedDeclaration` built by hand and placed among the codecs). The
    # line error then reports that object. For a missing key, the line error
    # reports the object that lacks the key.
    smuggled = AcceptedDeclaration(
        json="gzip", name="gzip", definition=GZIP_CODEC, configuration={"level": 1}
    )
    doc = {
        **V3_ARRAY_DOC,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, smuggled],
    }
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(doc)
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"]) == ("invalid_type", ("codecs", 1))
    assert error["input"] is smuggled


def test_the_pydantic_schema_refuses_a_null_consolidated_metadata_as_the_reader_does() -> None:
    # The schema and the reader give the same result for `null` here: both refuse it.
    schema = TypeAdapter(zmp.ZarrV3GroupMetadataField).json_schema()
    document = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": None}
    assert not Draft202012Validator(schema).is_valid(document)
    with pytest.raises(ValidationError):
        TypeAdapter(zmp.ZarrV3GroupMetadataField).validate_python(document)


def test_a_line_error_for_a_document_past_the_cap_renders() -> None:
    # The depth problem holds no input. The line error reports the subtree
    # at its loc. pydantic renders it like any other input: truncated in
    # `str` and whole in `json`.
    deep: dict[str, object] = {}
    for _ in range(2_000):
        deep = {"a": deep}
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            {**V3_ARRAY_DOC, "attributes": deep}
        )
    (error,) = raised.value.errors()
    assert (error["type"], len(error["loc"])) == ("invalid_value", 256)
    assert "nested deeper" in str(raised.value)
    assert json.loads(raised.value.json())[0]["type"] == "invalid_value"


@pytest.mark.parametrize("declaration", ["Foo/bar", "", "r*", {"name": "Int8"}])
def test_the_pydantic_schema_names_an_extension_as_the_reader_does(declaration: object) -> None:
    # The schema that pydantic generates checks a name the same way the reader does.
    schema = TypeAdapter(zmp.ZarrV3ArrayMetadataField).json_schema()
    # Use arrays as lists, as JSON parses them, because `jsonschema` does not accept a tuple.
    document: dict[str, Any] = json.loads(json.dumps(V3_ARRAY_DOC))
    assert Draft202012Validator(schema).is_valid(document)
    named: dict[str, Any] = {**document, "data_type": declaration}
    assert not Draft202012Validator(schema).is_valid(named)
    with pytest.raises(ValidationError):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(named)


def test_v2_field_types_take_their_context_from_the_validation_context() -> None:
    """The v2 declaration types read a document in the `Context` taken from the validation context. The validation context is either a `Context` itself or holds one in its `zarr_metadata_context_v2` item. When it holds none, they read in `CORE_V2_CONTEXT`. The v3 declaration types work the same way."""
    from zarr_metadata.definition import UnclaimedDeclaration
    from zarr_metadata.v2.data_type.scalar import UINT_DATA_TYPE_V2
    from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context

    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    assert adapter.validate_python(doc).context is CORE_V2_CONTEXT
    small = ZarrV2Context(data_types=[UINT_DATA_TYPE_V2])
    read = adapter.validate_python({**doc, "compressor": {"id": "zlib"}}, context=small)
    assert read.context is small
    assert isinstance(read.compressor, UnclaimedDeclaration)
    held = adapter.validate_python(doc, context={"zarr_metadata_context_v2": small})
    assert held.context is small
    group = TypeAdapter(zmp.ZarrV2GroupMetadataField).validate_python(V2_GROUP_DOC, context=small)
    assert group.context is small


def test_each_format_reads_in_its_own_context_key() -> None:
    """A mapping validation context gives each format's `Context` under its own key: `zarr_metadata_context` for v3 and `zarr_metadata_context_v2` for v2. So a v3 context given for the v3 declarations leaves the v2 declarations in `CORE_V2_CONTEXT`. A validation context that is a bare `Context` serves every declaration type of its format."""
    from zarr_metadata.definition import UnclaimedDeclaration
    from zarr_metadata.v2.data_type.scalar import UINT_DATA_TYPE_V2
    from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
    from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT

    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    small = ZarrV2Context(data_types=[UINT_DATA_TYPE_V2])
    v3_only = adapter.validate_python(
        doc, context={"zarr_metadata_context": CORE_AND_EXTENSIONS_CONTEXT}
    )
    assert v3_only.context is CORE_V2_CONTEXT
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {**doc, "fill_value": "garbage"},
            context={"zarr_metadata_context": CORE_AND_EXTENSIONS_CONTEXT},
        )
    own = adapter.validate_python(doc, context={"zarr_metadata_context_v2": small})
    assert own.context is small
    bare = adapter.validate_python({**doc, "compressor": {"id": "zlib"}}, context=small)
    assert bare.context is small
    assert isinstance(bare.compressor, UnclaimedDeclaration)
    assert zmp.CONTEXT_KEY_V2 == "zarr_metadata_context_v2"


_TESTS = Path(__file__).parent.parent
_NODE_SCHEMA_V3 = node_metadata_json_schema_v3(context=ZarrV3Context())
_SCHEMA_PAIRS: dict[str, tuple[object, Mapping[str, Any], str]] = {
    "v3-array": (zmp.ZarrV3ArrayMetadataField, _NODE_SCHEMA_V3, "v3/array"),
    "v3-group": (zmp.ZarrV3GroupMetadataField, _NODE_SCHEMA_V3, "v3/group"),
    "v2-array": (zmp.ZarrV2ArrayMetadataField, json_schema(ZarrV2ArrayMetadataJSON), "v2/array"),
    "v2-group": (zmp.ZarrV2GroupMetadataField, json_schema(ZarrV2GroupMetadataJSON), "v2/group"),
}


def _variants(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The document, and copies of it that break one rule each."""
    yield document
    for key in ("data_type", "chunk_grid", "chunk_key_encoding"):
        if isinstance(document.get(key), dict):
            yield {**document, key: {**document[key], "name": "Not A Name"}}
            yield {**document, key: {**document[key], "must_understand": False}}
    if "codecs" in document:
        yield {**document, "codecs": []}
    for key in ("shape", "chunks"):
        if key in document:
            yield {**document, key: [-1] * len(document[key])}
    yield {**document, "zarr_format": 7}


@pytest.mark.parametrize(
    ("field_type", "schema", "corpus"), list(_SCHEMA_PAIRS.values()), ids=list(_SCHEMA_PAIRS)
)
def test_the_pydantic_schema_agrees_with_the_package_schema(
    field_type: object, schema: Mapping[str, Any], corpus: str
) -> None:
    """Pydantic needs its own copies of the document types to write a JSON Schema, because it cannot embed a schema with its own `$defs`. Each fixture document, and each copy of it that breaks one rule, is accepted by the pydantic field type's schema exactly when `zarr_metadata.json_schema` accepts it, so the copies cannot drift."""
    ours = Draft202012Validator(schema)
    theirs = Draft202012Validator(TypeAdapter(field_type).json_schema())
    documents = sorted((_TESTS / corpus).glob("*.json"))
    assert documents != []
    for path in documents:
        for document in _variants(json.loads(path.read_text())):
            assert theirs.is_valid(document) == ours.is_valid(document), (path.name, document)
