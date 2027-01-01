"""Tests for the metadata models in `zarr_metadata.model`."""

import copy
import dataclasses
import json
import math
import pickle
from collections import UserDict
from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeGuard, cast, get_args, get_origin, get_type_hints

import pytest
from typing_extensions import Unpack

from tests.model._cases import Expect, ExpectFail, mutate_nested_containers
from zarr_metadata._json import (
    JSON_DEPTH,
    arrays_to_tuples,
    is_json,
    json_text,
    parse_json,
    prefixed,
    validate_json,
)
from zarr_metadata._typed_json import alias_value, typeddict_keys
from zarr_metadata.definition import (
    AcceptedDeclaration,
    ConstantFillValue,
    EmptyConfiguration,
    Nested,
    RefusedDeclaration,
    UnclaimedDeclaration,
    canonical_of,
    configuration_of,
    resolve,
    with_problems,
)
from zarr_metadata.definition._definition import declarations_of
from zarr_metadata.model import (
    UNSET,
    ZarrV2ArrayMetadata,
    ZarrV2ArrayMetadataReading,
    ZarrV2ArrayMetadataUpdate,
    ZarrV2GroupMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    ZarrV3ArrayMetadataUpdate,
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
    default_array_metadata_v2,
    default_array_metadata_v3,
    default_group_metadata_v2,
    default_group_metadata_v3,
    is_node_name_v3,
    is_node_path_v3,
    read_array_metadata_v2,
    read_array_metadata_v3,
    read_consolidated_metadata_v2,
    read_group_metadata_v2,
    read_group_metadata_v3,
)
from zarr_metadata.problems import MetadataValidationError, ValidationProblem
from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
from zarr_metadata.v3._definition import variable_length
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ZARR_PYTHON_CONTEXT,
    ArrayBytesCodecDefinition,
    ArrayExtraFieldDefinition,
    CodecDefinition,
    DataTypeDefinition,
    ZarrV3Context,
)

if TYPE_CHECKING:
    from zarr_metadata.typed_json import JSONValue
    from zarr_metadata.v2.codec import ZarrV2CodecMetadata
    from zarr_metadata.v3 import ZarrV3MandatoryNamedConfigJSON, ZarrV3NamedConfigJSON
    from zarr_metadata.v3.definition import ZarrV3CodecDeclaration

# --- public exports --------------------------------------------------------


# `ZARR_V3_CONSOLIDATED_METADATA_KEY` is deliberately absent: it names a key
# *inside* a v3 group document, not a store key, so it has no paired `Literal`
# and no `to_key_value` signature to appear in. See `test_v3_consolidated_key_
# is_not_a_store_key`, which pins that distinction.
STORE_KEY_PAIRS = [
    ("ZARR_V2_ARRAY_METADATA_STORE_KEY", "ZarrV2ArrayMetadataStoreKey", "zarr_metadata.v2.array"),
    ("ZARR_V3_ARRAY_METADATA_STORE_KEY", "ZarrV3ArrayMetadataStoreKey", "zarr_metadata.v3.array"),
    ("ZARR_V2_ATTRIBUTES_STORE_KEY", "ZarrV2AttributesStoreKey", "zarr_metadata.v2.attributes"),
    ("ZARR_V2_GROUP_METADATA_STORE_KEY", "ZarrV2GroupMetadataStoreKey", "zarr_metadata.v2.group"),
    ("ZARR_V3_GROUP_METADATA_STORE_KEY", "ZarrV3GroupMetadataStoreKey", "zarr_metadata.v3.group"),
    (
        "ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY",
        "ZarrV2ConsolidatedMetadataStoreKey",
        "zarr_metadata.v2.consolidated",
    ),
]


def test_store_key_pairs_agree() -> None:
    """Each store-key constant's Literal type alias holds exactly that constant, so the pair cannot drift apart."""
    import importlib

    for const_name, alias_name, module_name in STORE_KEY_PAIRS:
        module = importlib.import_module(module_name)
        assert (getattr(module, const_name),) == get_args(getattr(module, alias_name))


def test_store_keys_are_defined_in_their_spec_modules() -> None:
    """Store keys are facts about the on-disk specs, so each is exported only by the `v2`/`v3` module describing that document, not by the model layer."""
    import importlib

    import zarr_metadata.model

    for const_name, alias_name, module_name in STORE_KEY_PAIRS:
        module = importlib.import_module(module_name)
        for name in (const_name, alias_name):
            assert name in module.__all__, f"{name} should be exported by {module_name}"
            assert name not in zarr_metadata.model.__all__, (
                f"{name} should not be exported by the model"
            )


def test_v3_consolidated_key_is_not_a_store_key() -> None:
    """v3 consolidated metadata is embedded as a field inside the group's own
    `zarr.json`, not persisted under its own store key. It therefore has no
    paired `Literal` alias, unlike every true store key — which is why it is
    excluded from `STORE_KEY_PAIRS` rather than merely forgotten."""
    import importlib

    from zarr_metadata.v3 import consolidated

    assert "ZARR_V3_CONSOLIDATED_METADATA_KEY" in consolidated.__all__
    assert not hasattr(consolidated, "ZarrV3ConsolidatedMetadataKey")
    assert consolidated.ZARR_V3_CONSOLIDATED_METADATA_KEY not in {
        getattr(importlib.import_module(module_name), const_name)
        for const_name, _, module_name in STORE_KEY_PAIRS
    }


def test_v3_node_store_keys_agree() -> None:
    """v3 keys both node types' metadata under one store key, distinguished by
    the document's `node_type`. The array and group constants are separately
    typed but must name the same file; adjacency used to make that obvious, and
    they now live in different modules."""
    from zarr_metadata.v3.array import ZARR_V3_ARRAY_METADATA_STORE_KEY
    from zarr_metadata.v3.group import ZARR_V3_GROUP_METADATA_STORE_KEY

    assert ZARR_V3_ARRAY_METADATA_STORE_KEY == ZARR_V3_GROUP_METADATA_STORE_KEY


def test_validation_diagnostics_exported_from_package() -> None:
    """The readers are exported from the model, and the problem types from `zarr_metadata.problems`."""
    import zarr_metadata.model
    import zarr_metadata.problems

    for name in ("ValidationProblem", "MetadataValidationError", "ProblemKind"):
        assert name in zarr_metadata.problems.__all__
        assert name not in zarr_metadata.model.__all__
    for name in (
        "read_array_metadata_v3",
        "read_array_metadata_v2",
    ):
        assert name in zarr_metadata.model.__all__
        assert hasattr(zarr_metadata.model, name)


def test_expect_expectfail_smoke() -> None:
    """The Expect/ExpectFail test-case dataclasses behave as expected."""
    e = Expect(input=1, output=2, id="x")
    assert (e.input, e.output, e.id) == (1, 2, "x")
    f = ExpectFail(input=1, exception=ValueError, id="y", msg="boom")
    with f.raises():
        raise ValueError("boom")


def test_v3_from_json_error_lists_all_problems() -> None:
    """A malformed v3 document surfaces every problem via MetadataValidationError.problems."""
    doc: dict[str, object] = dict(ZarrV3ArrayMetadata.create_default().to_json())
    del doc["shape"]
    doc["data_type"] = 5
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV3ArrayMetadata.from_json(doc)
    locs = {p.loc for p in exc_info.value.problems}
    assert ("shape",) in locs
    assert ("data_type",) in locs


# --- JSON type / fill_value contract ---------------------------------------


def test_json_value_type_accepts_json_shapes() -> None:
    # JSONValue is the package's public JSON type alias; assigning JSON-shaped
    # values to it is valid.
    """The JSONValue type alias accepts JSON-shaped values."""
    value: JSONValue = {"a": [1, 2.0, "x", True, None]}
    assert value == {"a": [1, 2.0, "x", True, None]}


def test_string_nan_fill_value_roundtrips() -> None:
    # A float's non-finite fill values are the spec strings ("NaN",
    # "Infinity", "-Infinity"):
    #   https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79
    # The string form round-trips cleanly under default dataclass equality,
    # unlike a raw float('nan'), which is not JSON.
    """A float array's string 'NaN' fill_value round-trips cleanly."""
    m = ZarrV3ArrayMetadata.create_default(fill_value="NaN", data_type="float32")
    assert ZarrV3ArrayMetadata.from_json(m.to_json()) == m
    assert ZarrV3ArrayMetadata.from_json(m.to_json()).fill_value == "NaN"


# --- V3 baseline -----------------------------------------------------------


def test_v3_to_json_emits_canonical_document() -> None:
    """V3 to_json emits exactly the expected document (which covers every
    spec-required key by construction)."""
    out = ZarrV3ArrayMetadata.create_default(shape=(10,), data_type="int32").to_json()
    assert out == {
        "zarr_format": 3,
        "node_type": "array",
        "shape": (10,),
        "fill_value": 0,
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (10,)}},
        "codecs": ({"name": "bytes", "configuration": {"endian": "little"}},),
        "chunk_key_encoding": {"name": "default"},
    }


@pytest.mark.parametrize(
    "data_type",
    ["int32", {"name": "int32"}, {"name": "int32", "configuration": {}}],
    ids=["bare-name", "object", "empty-configuration"],
)
def test_v3_a_data_type_with_nothing_to_configure_is_written_by_its_bare_name(
    data_type: object,
) -> None:
    # Core data types have been written this way since Zarr v3.0, and
    # zarr-python reads them this way. Every other extension point is an object.
    document = {
        **ZarrV3ArrayMetadata.create_default(shape=(10,)).to_json(),
        "data_type": data_type,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    }
    model = ZarrV3ArrayMetadata.from_json(document)
    # The document is written back as it was written. The declaration on its own
    # is written by its bare name, which every reader accepts.
    assert model.to_json()["data_type"] == data_type
    assert model.data_type.to_json() == "int32"


def test_v3_dimension_names_included_when_present() -> None:
    """V3 to_json includes dimension_names when they are set."""
    out: dict[str, object] = dict(
        ZarrV3ArrayMetadata.create_default(shape=(4,), dimension_names=("x",)).to_json()
    )
    assert out["dimension_names"] == ("x",)


def test_v3_dimension_names_omitted_when_none() -> None:
    """V3 to_json omits dimension_names when they are UNSET."""
    model = ZarrV3ArrayMetadata.create_default()
    assert model.dimension_names is UNSET
    assert "dimension_names" not in model.to_json()


# --- BUG 1: attributes gated on dimension_names ----------------------------


def test_v3_attributes_included_when_dimension_names_is_none() -> None:
    """Attributes must be emitted regardless of dimension_names.

    Regression: attributes were gated on `dimension_names is not None`,
    so non-empty attributes were silently dropped when there were no
    dimension names.
    """
    model = ZarrV3ArrayMetadata.create_default(attributes={"foo": "bar"})
    assert model.dimension_names is UNSET
    out: dict[str, object] = dict(model.to_json())
    assert out["attributes"] == {"foo": "bar"}


# --- BUG 2: single storage transformer dropped -----------------------------


def test_v3_single_storage_transformer_included() -> None:
    """A single storage transformer must be emitted.

    Regression: the guard used `> 1` instead of `> 0`, dropping a
    lone storage transformer.
    """
    st: ZarrV3NamedConfigJSON = {"name": "some_transformer"}
    out: dict[str, object] = dict(
        ZarrV3ArrayMetadata.create_default(storage_transformers=(st,)).to_json()
    )
    assert out["storage_transformers"] == ({"name": "some_transformer"},)


def test_v3_no_storage_transformers_omitted() -> None:
    """V3 to_json omits storage_transformers when the document wrote none, and writes an empty one as written."""
    assert "storage_transformers" not in ZarrV3ArrayMetadata.create_default().to_json()
    written = dict(ZarrV3ArrayMetadata.create_default(storage_transformers=()).to_json())
    assert written["storage_transformers"] == ()


# --- V3 extra fields -------------------------------------------------------


def _written_extra_fields(model: ZarrV3ArrayMetadata) -> dict[str, object]:
    """Each extra field of `model`, by key, as the document writes the member's value."""
    return {key: cast("Any", extra.to_json())[key] for key, extra in model.extra_fields.items()}


def test_v3_extra_fields_merged() -> None:
    """V3 to_json merges extra_fields into the top-level document."""
    model = ZarrV3ArrayMetadata.create_default(extra_fields={"my_ext": {"must_understand": False}})
    assert _written_extra_fields(model) == {"my_ext": {"must_understand": False}}
    assert model.to_json()["my_ext"] == {"must_understand": False}


# --- V3 key/value ----------------------------------------------------------


def test_v3_to_key_value_is_valid_json_under_zarr_json() -> None:
    """V3 to_key_value produces valid JSON bytes under the zarr.json key."""
    kv = ZarrV3ArrayMetadata.create_default(attributes={"a": 1}).to_key_value()
    assert set(kv) == {"zarr.json"}
    parsed = json.loads(kv["zarr.json"].decode("utf-8"))
    assert parsed["zarr_format"] == 3
    assert parsed["attributes"] == {"a": 1}


# --- V3 standard-key sets --------------------------------------------------


def test_spec_members_are_the_members_the_spec_defines() -> None:
    """`ArrayExtraFieldDefinition.spec_members` holds every member of `ZarrV3ArrayMetadataJSON`, required or not, and nothing else: any other member of an array document is an extra field."""
    members = ArrayExtraFieldDefinition.spec_members
    assert (
        members
        == ZarrV3ArrayMetadataJSON.__required_keys__ | ZarrV3ArrayMetadataJSON.__optional_keys__
    )
    assert {"zarr_format", "node_type", "shape", "codecs", "dimension_names"} <= members
    assert "my_ext" not in members


# --- create_default --------------------------------------------------------


def test_v3_create_default_is_valid_empty_array() -> None:
    """V3 create_default builds a structurally valid empty array that round-trips."""
    m = ZarrV3ArrayMetadata.create_default()
    assert m.shape == ()
    assert m.data_type.to_json() == "uint8"
    assert m.fill_value == 0
    assert m.attributes == {}
    assert m.extra_fields == {}
    # the default document is structurally valid and round-trips
    assert read_array_metadata_v3(m.to_json()).problems == ()
    assert ZarrV3ArrayMetadata.from_json(m.to_json()) == m


_LITTLE_BYTES: dict[str, Any] = {"name": "bytes", "configuration": {"endian": "little"}}


def _grid(*chunk_shape: int) -> dict[str, Any]:
    return {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}


_BUILD_AND_READ: dict[object, tuple[Callable[..., Any], Callable[..., Any]]] = {
    ZarrV3ArrayMetadata: (default_array_metadata_v3, read_array_metadata_v3),
    ZarrV3GroupMetadata: (default_group_metadata_v3, read_group_metadata_v3),
    ZarrV2ArrayMetadata: (default_array_metadata_v2, read_array_metadata_v2),
    ZarrV2GroupMetadata: (default_group_metadata_v2, read_group_metadata_v2),
}


def _default_document(model: object, arguments: dict[str, Any]) -> dict[str, Any]:
    build, _ = _BUILD_AND_READ[model]
    return dict(build(**arguments))


def _acme_vlen_text(configuration: EmptyConfiguration, nested: Nested) -> "ZarrV3CodecDeclaration":
    """The `acme.vlen-text` codec, alone."""
    return {"name": "acme.vlen-text"}


_ACME_TEXT_CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.union(
    ZarrV3Context(
        data_types=[
            DataTypeDefinition(
                name="acme.text",
                configuration=EmptyConfiguration,
                fill_value_default=ConstantFillValue(""),
                array_bytes_codec_default=_acme_vlen_text,
                storage=variable_length,
            ),
            DataTypeDefinition(
                name="acme.bare-text",
                configuration=EmptyConfiguration,
                fill_value_default=ConstantFillValue(""),
                storage=variable_length,
            ),
        ],
        codecs=[
            ArrayBytesCodecDefinition(
                name="acme.vlen-text",
                configuration=EmptyConfiguration,
                size="dynamic",
            )
        ],
    )
)
"""A context with an extension's data types whose values vary in size: `acme.text`, which declares its array -> bytes codec `acme.vlen-text`, and `acme.bare-text`, which declares none."""


_UINT8_IS_7_CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.copy(
    update={
        "data_types": {
            **CORE_AND_EXTENSIONS_CONTEXT.data_types,
            "uint8": dataclasses.replace(
                CORE_AND_EXTENSIONS_CONTEXT.data_types["uint8"],
                fill_value_default=ConstantFillValue(7),
            ),
        }
    }
)

_V2_UINT_IS_7_CONTEXT = CORE_V2_CONTEXT.copy(
    update={
        "data_types": {
            **CORE_V2_CONTEXT.data_types,
            "uint": dataclasses.replace(
                CORE_V2_CONTEXT.data_types["uint"], fill_value_default=ConstantFillValue(7)
            ),
        }
    }
)

_UINT8_WITHOUT_DEFAULT_CONTEXT = ZarrV3Context(
    data_types=[DataTypeDefinition(name="uint8", configuration=EmptyConfiguration)]
)


@pytest.mark.parametrize(
    ("model", "context", "overrides", "expected"),
    [
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {},
            {"chunk_grid": _grid(), "fill_value": 0, "codecs": (_LITTLE_BYTES,)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"shape": (4, 0)},
            {"chunk_grid": _grid(4, 1)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "bool"},
            {"fill_value": False},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "float32"},
            {"fill_value": 0.0},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "complex64"},
            {"fill_value": (0.0, 0.0)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "r16"},
            {"fill_value": (0, 0)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {
                "data_type": {
                    "name": "numpy.datetime64",
                    "configuration": {"unit": "s", "scale_factor": 1},
                }
            },
            {"fill_value": "NaT"},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {
                "data_type": {
                    "name": "struct",
                    "configuration": {
                        "fields": (
                            {"name": "a", "data_type": "int16"},
                            {"name": "b", "data_type": "bool"},
                        )
                    },
                }
            },
            {"fill_value": {"a": 0, "b": False}, "codecs": (_LITTLE_BYTES,)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "string"},
            {"fill_value": "", "codecs": ({"name": "vlen-utf8"},)},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"data_type": "bytes"},
            {"fill_value": "", "codecs": ({"name": "vlen-bytes"},)},
        ),
        (
            ZarrV3ArrayMetadata,
            ZARR_PYTHON_CONTEXT,
            {"data_type": "variable_length_bytes"},
            {"fill_value": "", "codecs": ({"name": "vlen-bytes"},)},
        ),
        (
            ZarrV3ArrayMetadata,
            _ACME_TEXT_CONTEXT,
            {"data_type": "acme.text"},
            {"fill_value": "", "codecs": ({"name": "acme.vlen-text"},)},
        ),
        (
            ZarrV3ArrayMetadata,
            ZARR_PYTHON_CONTEXT,
            {"data_type": {"name": "raw_bytes", "configuration": {"length_bytes": 2}}},
            {"fill_value": "AAA="},
        ),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"shape": (4,), "chunk_grid": _grid(2), "data_type": "bool", "fill_value": True},
            {"chunk_grid": _grid(2), "fill_value": True},
        ),
        (ZarrV3ArrayMetadata, ZarrV3Context(), {}, {"fill_value": 0, "codecs": (_LITTLE_BYTES,)}),
        (ZarrV3ArrayMetadata, _UINT8_IS_7_CONTEXT, {}, {"fill_value": 7}),
        (ZarrV3ArrayMetadata, _UINT8_WITHOUT_DEFAULT_CONTEXT, {}, {"fill_value": 0}),
        (
            ZarrV3ArrayMetadata,
            CORE_AND_EXTENSIONS_CONTEXT,
            {"extra_fields": {"acme": {"must_understand": False}}, "attributes": {"a": [1]}},
            {"acme": {"must_understand": False}, "attributes": {"a": (1,)}},
        ),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {}, {"chunks": (), "fill_value": 0}),
        (ZarrV2ArrayMetadata, ZarrV2Context(), {}, {"fill_value": 0}),
        (ZarrV2ArrayMetadata, _V2_UINT_IS_7_CONTEXT, {}, {"fill_value": 7}),
        (ZarrV2ArrayMetadata, ZarrV2Context(), {"dtype": "|b1"}, {"fill_value": None}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"shape": (0, 3)}, {"chunks": (1, 3)}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"shape": (4,), "chunks": (2,)}, {"chunks": (2,)}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "|b1"}, {"fill_value": False}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "<c8"}, {"fill_value": (0.0, 0.0)}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "|V2"}, {"fill_value": "AAA="}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "<U2"}, {"fill_value": ""}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "<M8[s]"}, {"fill_value": "NaT"}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "|O"}, {"fill_value": None}),
        (
            ZarrV2ArrayMetadata,
            CORE_V2_CONTEXT,
            {"dtype": "|b1", "fill_value": True},
            {"fill_value": True},
        ),
    ],
)
def test_default_array_metadata_derives_the_members_not_given(
    model: Any,  # noqa: ANN401
    context: Any,  # noqa: ANN401
    overrides: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    """A default document derives each member that depends on another, when it is not given itself: the chunk grid (v3) or chunks (v2) from `shape`, one chunk covering the array with a length of 1 for a dimension of length 0; the fill value from the data type's default, `null` for a v2 dtype with none; and, in v3, the codecs from the array -> bytes codec the data type declares, such as `vlen-utf8` for `string` or an extension's own codec, and `bytes` for a data type that declares none. A member given is kept. The document writes the members in the order it always has."""
    document = _default_document(model, {"context": context, **overrides})
    assert model.create_default(context=context, **overrides).to_json() == document
    assert {key: document[key] for key in expected} == expected
    assert [type(document[key]) for key in expected] == [type(expected[key]) for key in expected]
    order = (
        ["zarr_format", "node_type", "shape", "fill_value", "data_type", "chunk_grid", "codecs"]
        if model is ZarrV3ArrayMetadata
        else ["zarr_format", "shape", "chunks", "dtype", "fill_value", "order"]
    )
    assert [key for key in document if key in order] == order


@pytest.mark.parametrize(
    ("model", "context", "default"),
    [
        (ZarrV3ArrayMetadata, CORE_AND_EXTENSIONS_CONTEXT, {"data_type": "uint8"}),
        (ZarrV3ArrayMetadata, ZarrV3Context(), {"data_type": "uint8"}),
        (ZarrV3ArrayMetadata, _UINT8_IS_7_CONTEXT, {"data_type": "uint8"}),
        (ZarrV3ArrayMetadata, _UINT8_WITHOUT_DEFAULT_CONTEXT, {"data_type": "uint8"}),
        (ZarrV2ArrayMetadata, CORE_V2_CONTEXT, {"dtype": "|u1"}),
        (ZarrV2ArrayMetadata, ZarrV2Context(), {"dtype": "|u1"}),
    ],
)
def test_giving_the_default_data_type_changes_nothing(
    model: Any,  # noqa: ANN401
    context: Any,  # noqa: ANN401
    default: dict[str, Any],
) -> None:
    without = {"context": context}
    assert _default_document(model, {**without, **default}) == _default_document(model, without)


def test_the_default_data_type_has_its_fill_value_however_it_is_spelled() -> None:
    document = default_array_metadata_v3(context=ZarrV3Context(), data_type={"name": "uint8"})
    assert (document["data_type"], document["fill_value"]) == ({"name": "uint8"}, 0)


@pytest.mark.parametrize("model", _BUILD_AND_READ)
def test_a_default_document_is_the_callers_to_change(model: Any) -> None:  # noqa: ANN401
    attributes = {"a": {"b": 1}}
    first = _default_document(model, {"attributes": attributes})
    pristine = copy.deepcopy(first)
    mutate_nested_containers(first)
    assert attributes == {"a": {"b": 1}}
    assert _default_document(model, {"attributes": attributes}) == pristine
    shown = model.create_default(attributes=attributes).attributes
    assert json.dumps(_default_document(model, {"attributes": shown})) == json.dumps(pristine)


@pytest.mark.parametrize("not_json", [{1}, {1: "x"}, b"x"])
@pytest.mark.parametrize("model", _BUILD_AND_READ)
def test_a_default_document_with_a_value_that_is_not_json_is_the_callers_to_change(
    model: Any,  # noqa: ANN401
    not_json: object,
) -> None:
    attributes = {"a": not_json, "b": {"c": [1, {"d": 2}]}, "e": MappingProxyType({"f": [3]})}
    pristine = {"a": copy.deepcopy(not_json), "b": {"c": [1, {"d": 2}]}, "e": {"f": [3]}}
    document = _default_document(model, {"attributes": attributes})
    assert document["attributes"] == {"a": not_json, "b": {"c": (1, {"d": 2})}, "e": {"f": (3,)}}
    mutate_nested_containers(document)
    assert attributes == pristine


def test_a_default_document_copies_the_levels_a_reader_walks() -> None:
    given: dict[str, Any] = {"a": b"x"}
    for _ in range(2000):
        given = {"a": given}
    held = _default_document(ZarrV3ArrayMetadata, {"attributes": given})["attributes"]
    copied_levels = 0
    while held is not given:
        copied_levels += 1
        held, given = held["a"], given["a"]
    assert copied_levels == JSON_DEPTH - 1


@pytest.mark.parametrize(
    ("model", "members", "problems"),
    [
        (
            ZarrV3ArrayMetadata,
            {"dimension_names": ("x",)},
            [(("dimension_names",), "invalid_value")],
        ),
        (ZarrV3ArrayMetadata, {"shape": (-1,)}, [(("shape", 0), "invalid_value")]),
        (ZarrV3ArrayMetadata, {"data_type": 1}, [(("data_type",), "invalid_type")]),
        (ZarrV3ArrayMetadata, {"attributes": {"a": {1}}}, [(("attributes", "a"), "invalid_type")]),
        (ZarrV3GroupMetadata, {"attributes": {"a": {1}}}, [(("attributes", "a"), "invalid_type")]),
        (
            ZarrV3GroupMetadata,
            {"consolidated_metadata": None},
            [(("consolidated_metadata",), "invalid_type")],
        ),
        (ZarrV2GroupMetadata, {"attributes": {"a": {1}}}, [(("attributes", "a"), "invalid_type")]),
        (ZarrV2ArrayMetadata, {"chunks": (2,)}, [(("chunks",), "invalid_value")]),
        (ZarrV2ArrayMetadata, {"shape": (-1,)}, [(("shape", 0), "invalid_value")]),
        (ZarrV2ArrayMetadata, {"dtype": 1}, [(("dtype",), "invalid_type")]),
        (
            ZarrV2ArrayMetadata,
            {"dtype": (("a", "foo"),)},
            [(("dtype", 0, 1), "invalid_value"), (("fill_value",), "invalid_type")],
        ),
    ],
)
def test_a_default_document_may_have_problems(
    model: Any,  # noqa: ANN401
    members: dict[str, Any],
    problems: list[tuple[tuple[str | int, ...], str]],
) -> None:
    document = _default_document(model, members)
    assert document == {**_default_document(model, {}), **members}
    _, read = _BUILD_AND_READ[model]
    assert [(p.loc, p.kind) for p in read(document).problems] == problems


@pytest.mark.parametrize(
    ("model", "members", "missing"),
    [
        (ZarrV3ArrayMetadata, {"data_type": "acme.unknown"}, "fill_value"),
        (ZarrV3ArrayMetadata, {"data_type": UNSET}, "data_type"),
        (ZarrV2ArrayMetadata, {"dtype": UNSET}, "dtype"),
    ],
)
def test_error_a_default_document_is_never_without_a_required_member(
    model: Any,  # noqa: ANN401
    members: dict[str, Any],
    missing: str,
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        _default_document(model, members)
    assert [(p.loc, p.kind) for p in raised.value.problems] == [((missing,), "missing_key")]


@pytest.mark.parametrize("model", _BUILD_AND_READ)
def test_error_a_default_document_takes_no_unknown_member(model: Any) -> None:  # noqa: ANN401
    with pytest.raises(TypeError, match="unknown member 'shapes'"):
        _default_document(model, {"shapes": ()})


def test_error_create_default_needs_a_fill_value_for_a_data_type_without_a_default() -> None:
    """A data type that nothing in the context claims has no default fill value, so `create_default` needs one given: the fill value is reported missing."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(data_type="acme.unknown")
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("fill_value",), "missing_key")]


def test_error_create_default_derives_bytes_for_a_data_type_that_declares_no_codec() -> None:
    """A data type that declares no array -> bytes codec gets `bytes`, which refuses a data type whose values vary in size. The note names the codecs filled in, since the caller did not write them."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(context=_ACME_TEXT_CONTEXT, data_type="acme.bare-text")
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("codecs", 0), "invalid_value")]
    (note,) = getattr(raised.value, "__notes__", [])
    assert 'codecs = [{"name": "bytes", "configuration": {"endian": "little"}}]' in note


def test_error_create_default_reports_a_member_dropped_and_derives_nothing_from_it() -> None:
    """A member given as `UNSET` is left out and derives nothing, so the members derived from it keep their defaults, and the only problem is the member dropped. `data_type` is not typed to take `UNSET`, since a document needs it, but an untyped caller can pass it."""
    dropped = cast("dict[str, Any]", {"data_type": UNSET})
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(**dropped)
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("data_type",), "missing_key")]


def test_error_create_default_names_the_members_it_filled_in() -> None:
    """When the document has a problem, the error notes each member `create_default` filled in, since a default may not fit a member given: here, `dimension_names` given without `shape`."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(dimension_names=("x",))
    notes = getattr(raised.value, "__notes__", [])
    assert len(notes) == 1
    assert notes[0].startswith("create_default filled in the members not given: shape = [], ")
    assert "dimension_names" not in notes[0]


@pytest.mark.parametrize(
    ("model", "members"),
    [
        (ZarrV3ArrayMetadata, {"attributes": {"a": 1}, "fill_value": 3}),
        (ZarrV3ArrayMetadata, {"dimension_names": UNSET, "attributes": UNSET}),
        (ZarrV3GroupMetadata, {"attributes": {"a": 1}}),
        (
            ZarrV3GroupMetadata,
            {
                "consolidated_metadata": ZarrV3ConsolidatedMetadata(
                    {
                        "kind": "inline",
                        "must_understand": False,
                        "metadata": {"x": ZarrV3ArrayMetadata.create_default()},
                    }
                )
            },
        ),
        (ZarrV2ArrayMetadata, {"fill_value": 3, "attributes": {"k": "v"}}),
        (ZarrV2ArrayMetadata, {"dimension_separator": "/"}),
        (ZarrV2GroupMetadata, {"attributes": {"k": "v"}}),
        (ZarrV2GroupMetadata, {"attributes": UNSET}),
    ],
    ids=[
        "v3-array",
        "v3-array-unset",
        "v3-group",
        "v3-group-consolidated-model",
        "v2-array",
        "v2-array-optional-member",
        "v2-group",
        "v2-group-unset",
    ],
)
def test_create_default_takes_the_members_replace_takes(
    model: object, members: dict[str, Any]
) -> None:
    """Every model's `create_default` takes the same keyword members as its `replace`, including `UNSET` to drop a member and, for a v3 group, a `ZarrV3ConsolidatedMetadata` as `consolidated_metadata`. For members that no other member is derived from, applying them at creation gives the same model as applying them afterwards: `replace` derives nothing, so a `shape` or data type given to it keeps the grid and fill value of the model it is called on."""
    kind = cast("Any", model)
    created = kind.create_default(**members)
    assert created == kind.create_default().replace(**members)
    assert created.to_json() == _default_document(model, members)


def test_v2_create_default_is_valid_empty_array() -> None:
    """V2 create_default builds a structurally valid empty array that round-trips."""
    m = ZarrV2ArrayMetadata.create_default()
    assert m.shape == ()
    assert m.chunks == ()
    assert m.fill_value == 0
    assert m.compressor is None
    assert m.filters is None
    assert m.attributes == {}
    assert "attributes" not in m.to_json()
    assert read_array_metadata_v2(m.to_json()).problems == ()
    assert ZarrV2ArrayMetadata.from_json(m.to_json()) == m


# --- V3 replace ------------------------------------------------------------

# Cluster 3: replace same-shape pairs across versions — parametrized

REPLACE_NEW_INSTANCE_PARAMS = [
    pytest.param(ZarrV3ArrayMetadata, id="v3"),
    pytest.param(ZarrV2ArrayMetadata, id="v2"),
]


@pytest.mark.parametrize("model_cls", REPLACE_NEW_INSTANCE_PARAMS)
def test_replace_returns_new_instance(
    model_cls: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
) -> None:
    """`replace` returns a new instance with the field replaced, leaving the original unchanged."""
    base = model_cls.create_default(shape=(10,))
    updated = base.replace(shape=(20,))
    assert updated.shape == (20,)
    assert base.shape == (10,)  # original unchanged
    assert isinstance(updated, model_cls)


REPLACE_NO_ARGS_PARAMS = [
    pytest.param(ZarrV3ArrayMetadata, id="v3"),
    pytest.param(ZarrV2ArrayMetadata, id="v2"),
]


@pytest.mark.parametrize("model_cls", REPLACE_NO_ARGS_PARAMS)
def test_replace_no_args_returns_equal_model(
    model_cls: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
) -> None:
    """`replace` with no arguments returns a model equal to the original."""
    base = model_cls.create_default()
    updated = base.replace()
    assert updated == base


# V3-only replace tests — kept direct (extra_fields is v3-specific)


def test_replace_can_add_an_extension_member() -> None:
    """`replace` can add a member the spec does not define, which the model holds in extra_fields."""
    base = ZarrV3ArrayMetadata.create_default()
    updated = base.replace(extra_fields={"my_ext": {"must_understand": False}})
    assert _written_extra_fields(updated) == {"my_ext": {"must_understand": False}}


def test_replace_reads_every_member_in_the_models_own_context() -> None:
    """`replace` reads the new document in the context the model was read in, so a name that context leaves unclaimed stays unclaimed. Use `with_context` to read it in another context.

    `zstd` is an extension, so `CORE_CONTEXT` leaves it unclaimed and unchecked.
    """
    little: ZarrV3NamedConfigJSON = {"name": "bytes", "configuration": {"endian": "little"}}
    zstd: ZarrV3NamedConfigJSON = {"name": "zstd", "configuration": {"level": 3, "checksum": False}}
    base = ZarrV3ArrayMetadata.create_default(context=CORE_CONTEXT, codecs=(little, zstd))
    assert isinstance(base.codecs[1], UnclaimedDeclaration)
    kept = base.replace(attributes={"k": 1})
    assert kept.codecs[1] == base.codecs[1]
    assert kept.context == CORE_CONTEXT
    given = base.with_context(CORE_AND_EXTENSIONS_CONTEXT).replace(codecs=(little, zstd))
    assert isinstance(given.codecs[1], AcceptedDeclaration)


def test_replace_leaves_out_a_member_given_as_unset() -> None:
    """`replace` removes each member that a document may omit when it is given as `UNSET`: `dimension_names`, `attributes`, and a member the spec does not define."""
    base = ZarrV3ArrayMetadata.create_default(
        shape=(2,),
        dimension_names=("x",),
        attributes={"a": 1},
        extra_fields={"my_ext": {"must_understand": False}},
    )
    for updated, member in (
        (base.replace(dimension_names=UNSET), "dimension_names"),
        (base.replace(attributes=UNSET), "attributes"),
        (base.replace(extra_fields={"my_ext": UNSET}), "my_ext"),
    ):
        written = updated.to_json()
        assert member not in written
        assert {key: value for key, value in base.to_json().items() if key != member} == written


@pytest.mark.parametrize(
    "members",
    [
        {"data_type": {"name": "uint8"}},
        {"codecs": ("bytes",)},
        {"codecs": ({"name": "bytes", "configuration": {}, "must_understand": True},)},
        {"chunk_key_encoding": {"name": "default", "configuration": {}}},
        {"codecs": ({"name": "bytes"}, {"name": "acme.codec", "configuration": {}})},
        {
            "shape": (4,),
            "codecs": (
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": (2,),
                        "codecs": ({"name": "bytes"},),
                        "index_codecs": (
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            "crc32c",
                        ),
                    },
                },
            ),
        },
    ],
    ids=[
        "data-type-object",
        "codec-bare",
        "codec-verbose",
        "empty-configuration",
        "unclaimed",
        "a-declaration-a-codec-holds-bare",
    ],
)
def test_a_model_is_what_its_document_says_not_how_it_is_spelled(
    members: ZarrV3ArrayMetadataUpdate,
) -> None:
    """A model read back from its own document equals itself, and it equals the model read from any other spelling of the same document."""
    model = ZarrV3ArrayMetadata.create_default(**members)
    assert ZarrV3ArrayMetadata.from_json(model.to_json()) == model
    written = {**model.to_json(), **members}
    assert ZarrV3ArrayMetadata.from_json(written) == model


_DATETIME = {"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}}
_LITTLE = {"name": "bytes", "configuration": {"endian": "little"}}


@pytest.mark.parametrize(
    ("data_type", "left", "right", "same"),
    [
        ("float32", "NaN", "0x7fc00000", True),
        ("float32", 1, 1.0, True),
        ("float32", 0.1, 0.10000000149011612, True),
        ("float32", 0.0, -0.0, False),
        ("float32", "NaN", "0xffc00000", False),
        (_DATETIME, "NaT", -(2**63), True),
        ("bytes", [65], "QR==", True),
        # The fill value of a data type that nothing in the context claims is
        # not interpreted, and is compared as JSON text.
        ("acme.decimal", {"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ("acme.decimal", [1, 2], [2, 1], False),
        ("acme.decimal", True, 1, False),
        ("acme.decimal", 0.0, -0.0, False),
    ],
)
def test_two_models_are_one_array_when_their_fill_values_are_one_value(
    data_type: object, left: object, right: object, same: bool
) -> None:
    """Two models are equal when their fill values are the same value, however each is spelled, just as two declarations are equal when they read the same."""
    codecs = [{"name": "vlen-bytes"} if data_type == "bytes" else _LITTLE]
    document = {**ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(), "codecs": codecs}
    models = [
        ZarrV3ArrayMetadata.from_json({**document, "data_type": data_type, "fill_value": value})
        for value in (left, right)
    ]
    assert (models[0] == models[1]) is same
    assert (models[1] == models[0]) is same
    assert models[0] == ZarrV3ArrayMetadata.from_json(models[0].to_json())
    # Equal models have equal hashes.
    if same:
        assert hash(models[0]) == hash(models[1])
    # Consolidated metadata holding the arrays compares the same way.
    held = [
        ZarrV3ConsolidatedMetadata({**_INLINE, "metadata": {"a": model.to_json()}})
        for model in models
    ]
    assert (held[0] == held[1]) is same


_INLINE: dict[str, Any] = {"kind": "inline", "must_understand": False}
_NOSHUFFLE = {"cname": "lz4", "clevel": 5, "shuffle": "noshuffle", "blocksize": 0}


@pytest.mark.parametrize(
    ("member", "left", "right"),
    [
        (
            "codecs",
            [_LITTLE, {"name": "blosc", "configuration": _NOSHUFFLE}],
            [_LITTLE, {"name": "blosc", "configuration": {**_NOSHUFFLE, "typesize": 4}}],
        ),
        (
            "codecs",
            [_LITTLE, {"name": "zstd", "configuration": {"level": 1}}],
            [_LITTLE, {"name": "zstd", "configuration": {"level": 1, "checksum": False}}],
        ),
        (
            "chunk_key_encoding",
            "default",
            {"name": "default", "configuration": {"separator": "/"}},
        ),
        (
            "codecs",
            [{"name": "cast_value", "configuration": {"data_type": "uint16"}}, _LITTLE],
            [
                {
                    "name": "cast_value",
                    "configuration": {"data_type": "uint16", "rounding": "nearest-even"},
                },
                _LITTLE,
            ],
        ),
        (
            "data_type",
            {"name": "numpy.datetime64", "configuration": {"unit": "us", "scale_factor": 1}},
            {"name": "numpy.datetime64", "configuration": {"unit": "μs", "scale_factor": 1}},
        ),
        (
            "data_type",
            {"name": "numpy.timedelta64", "configuration": {"unit": "us", "scale_factor": 10}},
            {"name": "numpy.timedelta64", "configuration": {"unit": "μs", "scale_factor": 10}},
        ),
    ],
    ids=[
        "blosc-typesize-noshuffle",
        "zstd-checksum-false",
        "default-separator",
        "cast-value-rounding",
        "datetime64-microseconds",
        "timedelta64-microseconds",
    ],
)
def test_two_models_are_one_array_when_their_declarations_read_the_same(
    member: str, left: object, right: object
) -> None:
    """The spec's equivalences, which each definition's `canonical` normalizes, hold for a model's `==`, even though `to_json` writes each declaration as given."""
    document = ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json()
    models = [ZarrV3ArrayMetadata.from_json({**document, member: value}) for value in (left, right)]
    assert models[0] == models[1]
    assert hash(models[0]) == hash(models[1])
    assert models[0].to_json() != models[1].to_json()


_BIG = {"name": "bytes", "configuration": {"endian": "big"}}
_TO_UINT8 = {"name": "cast_value", "configuration": {"data_type": "uint8"}}
_TO_FLOAT32 = {"name": "cast_value", "configuration": {"data_type": "float32"}}


def _shard_of(*codecs: object) -> dict[str, object]:
    return {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [1],
            "codecs": list(codecs),
            "index_codecs": [_LITTLE, {"name": "crc32c"}],
        },
    }


@pytest.mark.parametrize(
    ("data_type", "left", "right", "same"),
    [
        ("uint8", [_LITTLE], [{"name": "bytes"}], True),
        ("uint8", [_LITTLE], [_BIG], True),
        ("uint16", [_LITTLE], [_BIG], False),
        ("uint8", [_TO_FLOAT32, _LITTLE], [_TO_FLOAT32, _BIG], False),
        ("uint16", [_TO_UINT8, _LITTLE], [_TO_UINT8, {"name": "bytes"}], True),
        ("uint8", [_shard_of(_LITTLE)], [_shard_of({"name": "bytes"})], True),
        ("uint16", [_shard_of(_LITTLE)], [_shard_of(_BIG)], False),
    ],
    ids=[
        "one-byte-endian-or-none",
        "one-byte-either-endian",
        "two-bytes-either-endian",
        "cast-to-four-bytes",
        "cast-to-one-byte",
        "shard-of-one-byte",
        "shard-of-two-bytes",
    ],
)
def test_two_models_are_one_array_when_each_codec_means_the_same_for_its_chunk(
    data_type: str, left: object, right: object, same: bool
) -> None:
    """A codec is compared for the chunk it receives, as `codec_for_chunk` writes it: the `endian` of a `bytes` codec tells two arrays apart only where a value takes several bytes. `refines` agrees with `==`, and `to_json` writes each codec as given."""
    document = ZarrV3ArrayMetadata.create_default(shape=(2,), data_type=data_type).to_json()
    models = [
        ZarrV3ArrayMetadata.from_json({**document, "codecs": codecs}) for codecs in (left, right)
    ]
    assert (models[0] == models[1]) is same
    assert models[0].refines(models[1]) is same
    assert models[1].refines(models[0]) is same
    assert models[0].to_json() != models[1].to_json()
    if same:
        assert hash(models[0]) == hash(models[1])


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ({"a": math.nan}, {"a": math.nan}, True),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ({"a": True}, {"a": 1}, False),
        ({"a": 0.0}, {"a": -0.0}, False),
        ({"a": 1}, {"a": 1.0}, False),
    ],
    ids=["nan", "key-order", "bool-vs-int", "signed-zero", "int-vs-float"],
)
def test_user_json_compares_as_text(
    left: "dict[str, JSONValue]", right: "dict[str, JSONValue]", same: bool
) -> None:
    """Attributes are not interpreted, so they compare as the document writes them: `NaN` equals `NaN`, `true` is not `1`, and `-0.0` is not `0.0`."""
    arrays = [ZarrV3ArrayMetadata.create_default(attributes=held) for held in (left, right)]
    groups = [ZarrV3GroupMetadata.create_default(attributes=held) for held in (left, right)]
    v2 = [ZarrV2ArrayMetadata.create_default(attributes=held) for held in (left, right)]
    for models in (arrays, groups, v2):
        assert (models[0] == models[1]) is same
        if same:
            assert hash(models[0]) == hash(models[1])


def test_a_model_holding_nan_user_data_equals_its_copies() -> None:
    # Python's `==` on the value alone would say otherwise, since `nan != nan`.
    model = ZarrV3ArrayMetadata.create_default(attributes={"_FillValue": math.nan})
    assert ZarrV3ArrayMetadata.from_key_value(model.to_key_value()) == model
    assert pickle.loads(pickle.dumps(model)) == model
    assert ZarrV3ArrayMetadata.from_json(json.loads(json.dumps(model.to_json()))) == model


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        (0.0, 0.0, True),
        ("NaN", "NaN", True),
        (0.0, -0.0, False),
        (1, 1.0, True),
        ("Infinity", "NaN", False),
    ],
)
def test_two_v2_models_are_one_array_when_their_documents_are_written_alike(
    left: object, right: object, same: bool
) -> None:
    """A v2 model compares by what its document means. For a float type, a fill value written as an integer or as a float is the same value, `0.0` and `-0.0` are different values, and `NaN` equals `NaN`."""
    model = ZarrV2ArrayMetadata.create_default(shape=(2,), chunks=(2,), dtype="<f4")
    models = [model.replace(fill_value=cast("JSONValue", value)) for value in (left, right)]
    assert (models[0] == models[1]) is same
    if same:
        assert hash(models[0]) == hash(models[1])


def test_a_model_pickles_and_copies_with_its_definitions() -> None:
    model = ZarrV3ArrayMetadata.create_default(
        codecs=(
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 1}},
        ),
        context=CORE_CONTEXT,
    )
    for again in (pickle.loads(pickle.dumps(model)), copy.copy(model), copy.deepcopy(model)):
        assert again == model
        assert configuration_of(again.codecs[1], GZIP_CODEC) == {"level": 1}


def test_replace_replaces_a_member_rather_than_merging_into_it() -> None:
    """`replace` replaces each member it is given whole, and keeps the others."""
    base = ZarrV3ArrayMetadata.create_default(
        extra_fields={"a": {"must_understand": False, "x": 1}, "b": {"must_understand": False}}
    )
    updated = base.replace(extra_fields={"a": {"must_understand": False}})
    assert _written_extra_fields(updated) == {
        "a": {"must_understand": False},
        "b": {"must_understand": False},
    }


# --- V2 model --------------------------------------------------------------


def test_v2_partial_keys_match_settable_model_fields() -> None:
    """The v2 partial TypedDict must list exactly the settable fields."""
    assert set(ZarrV2ArrayMetadataUpdate.__annotations__) == {
        "shape",
        "dtype",
        "chunks",
        "fill_value",
        "order",
        "compressor",
        "filters",
        "dimension_separator",
        "attributes",
        "extra_fields",
    }


def test_v2_to_key_value_splits_zarray_and_zattrs() -> None:
    """V2 to_key_value splits the document into .zarray and .zattrs."""
    kv = ZarrV2ArrayMetadata.create_default(attributes={"a": 1}).to_key_value()
    assert set(kv) == {".zarray", ".zattrs"}
    zarray = json.loads(kv[".zarray"].decode("utf-8"))
    zattrs = json.loads(kv[".zattrs"].decode("utf-8"))
    assert zarray["zarr_format"] == 2
    assert zattrs == {"a": 1}


def test_v2_zarray_excludes_attributes() -> None:
    """The on-disk `.zarray` document must not contain user attributes.

    In v2, attributes live only in the sibling `.zattrs` file. The bundled
    `ZarrV2ArrayMetadataJSON` / `to_json()` carry attributes for convenience, but
    `to_key_value()` must split them out.
    """
    kv = ZarrV2ArrayMetadata.create_default(attributes={"a": 1}).to_key_value()
    zarray = json.loads(kv[".zarray"].decode("utf-8"))
    assert "attributes" not in zarray


def test_v2_to_json_still_includes_attributes() -> None:
    """`to_json()` is the bundled in-memory form and keeps attributes."""
    out: dict[str, object] = dict(ZarrV2ArrayMetadata.create_default(attributes={"a": 1}).to_json())
    assert out["attributes"] == {"a": 1}


# --- arrays_to_tuples helper ----------------------------------------------

ARRAYS_TO_TUPLES_CASES = [
    Expect([1, 2, 3], (1, 2, 3), id="top-level-list"),
    Expect({"a": [1, [2, 3]], "b": "x"}, {"a": (1, (2, 3)), "b": "x"}, id="nested-in-dict"),
    Expect(5, 5, id="scalar-int"),
    Expect("s", "s", id="scalar-str"),
    Expect(None, None, id="scalar-none"),
    Expect(
        {"name": "bytes", "configuration": {"nums": [1, 2]}},
        {"name": "bytes", "configuration": {"nums": (1, 2)}},
        id="dict-keys-preserved",
    ),
]


@pytest.mark.parametrize("case", ARRAYS_TO_TUPLES_CASES, ids=lambda c: c.id)
def test_arrays_to_tuples(case: Expect[object, object]) -> None:
    """arrays_to_tuples recursively converts JSON arrays to tuples."""
    assert arrays_to_tuples(case.input) == case.output


# --- ZarrV3ArrayMetadata.from_json ----------------------------------------


def test_v3_from_json_reconstructs_required_fields() -> None:
    """V3 from_json reconstructs the required fields from a document."""
    doc = ZarrV3ArrayMetadata.create_default(
        shape=(7,), attributes={"a": 1}, data_type="int32"
    ).to_json()
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert model.shape == (7,)
    assert model.data_type.to_json() == "int32"
    assert model.attributes == {"a": 1}


def test_v3_from_json_defaults_for_omitted_optionals() -> None:
    """V3 from_json supplies defaults for omitted optional fields."""
    doc = ZarrV3ArrayMetadata.create_default(attributes={}, storage_transformers=()).to_json()
    # to_json omits these entirely; from_json must restore defaults
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert model.attributes == {}
    assert model.storage_transformers == ()
    assert model.dimension_names is UNSET


def test_v3_from_json_routes_unknown_keys_to_extra_fields() -> None:
    """V3 from_json routes unknown top-level keys into extra_fields. No definition in the default context claims `my_ext`, so it is an `UnclaimedDeclaration`, written as the document wrote it."""
    doc = ZarrV3ArrayMetadata.create_default(
        extra_fields={"my_ext": {"must_understand": False}}
    ).to_json()
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert isinstance(model.extra_fields["my_ext"], UnclaimedDeclaration)
    assert _written_extra_fields(model) == {"my_ext": {"must_understand": False}}


def test_v3_from_json_standard_keys_not_in_extra_fields() -> None:
    """V3 from_json keeps standard keys out of extra_fields."""
    doc = ZarrV3ArrayMetadata.create_default(
        shape=(10,), attributes={"a": 1}, dimension_names=("x",)
    ).to_json()
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert model.extra_fields == {}


def test_v3_from_json_nested_arrays_in_attributes_become_tuples() -> None:
    """V3 from_json converts nested arrays in attributes into tuples."""
    doc = ZarrV3ArrayMetadata.create_default(attributes={"scale": [[1, 2], [3, 4]]}).to_json()
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert model.attributes == {"scale": ((1, 2), (3, 4))}


# --- ZarrV3ArrayMetadata.from_key_value ----------------------------------


def test_v3_from_key_value_parses_zarr_json() -> None:
    """V3 from_key_value parses the zarr.json entry into a model."""
    kv = ZarrV3ArrayMetadata.create_default(shape=(3,)).to_key_value()
    model = ZarrV3ArrayMetadata.from_key_value(kv)
    assert model.shape == (3,)


# --- Cluster 2: from_key_value missing-key raises (parametrized) -----------

FROM_KEY_VALUE_MISSING_PARAMS = [
    pytest.param(
        ZarrV3ArrayMetadata,
        ExpectFail({}, MetadataValidationError, id="v3-missing-zarr-json", msg="missing store key"),
        id="v3-missing-zarr-json",
    ),
    pytest.param(
        ZarrV2ArrayMetadata,
        ExpectFail({}, MetadataValidationError, id="v2-missing-zarray", msg="missing store key"),
        id="v2-missing-zarray",
    ),
]


@pytest.mark.parametrize(("model_cls", "case"), FROM_KEY_VALUE_MISSING_PARAMS)
def test_from_key_value_missing_key_raises(
    model_cls: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
    case: ExpectFail[dict[str, bytes]],
) -> None:
    """from_key_value raises MetadataValidationError when the required store key is absent."""
    with case.raises():
        model_cls.from_key_value(case.input)


# --- Cluster 1: round-trips (model → json → model, parametrized) -----------

ROUNDTRIP_MODEL_JSON_PARAMS = [
    pytest.param(
        ZarrV3ArrayMetadata,
        ZarrV3ArrayMetadata.create_default(
            shape=(10,),
            attributes={"a": 1},
            dimension_names=("x",),
            storage_transformers=({"name": "acme.t"},),
            extra_fields={"ext": {"must_understand": False}},
        ),
        id="v3-full",
    ),
    pytest.param(
        ZarrV3ArrayMetadata,
        ZarrV3ArrayMetadata.create_default(attributes={}, storage_transformers=()),
        id="v3-empty-optionals",
    ),
    pytest.param(
        ZarrV2ArrayMetadata,
        ZarrV2ArrayMetadata.create_default(attributes={"a": 1}, filters=None, compressor=None),
        id="v2-basic",
    ),
]


@pytest.mark.parametrize(("model_cls", "model"), ROUNDTRIP_MODEL_JSON_PARAMS)
def test_roundtrip_model_json_model(
    model_cls: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
    model: ZarrV3ArrayMetadata | ZarrV2ArrayMetadata,
) -> None:
    """A model round-trips through to_json/from_json back to an equal model."""
    assert model_cls.from_json(model.to_json()) == model


# --- Round-trips (model → key_value → model) --------------------------------


def test_roundtrip_via_key_value() -> None:
    """A model round-trips through to_key_value/from_key_value back to an equal model."""
    # Not parametrized over the two classes: a mapping's key type is
    # invariant, so one reader signature cannot accept the union of what
    # the two classes write.
    v3 = ZarrV3ArrayMetadata.create_default(attributes={"a": 1})
    v2 = ZarrV2ArrayMetadata.create_default(attributes={"a": 1})
    assert ZarrV3ArrayMetadata.from_key_value(v3.to_key_value()) == v3
    assert ZarrV2ArrayMetadata.from_key_value(v2.to_key_value()) == v2


# --- Round-trips (json → model → json, direction distinct — kept direct) ---


def test_v3_roundtrip_json_model_json() -> None:
    """A v3 document round-trips through from_json/to_json back to an equal document."""
    doc = ZarrV3ArrayMetadata.create_default(
        shape=(10,), attributes={"a": 1}, dimension_names=("x",)
    ).to_json()
    assert ZarrV3ArrayMetadata.from_json(doc).to_json() == doc


def test_v2_roundtrip_json_model_json() -> None:
    """A v2 document round-trips through from_json/to_json back to an equal document."""
    doc = ZarrV2ArrayMetadata.create_default(attributes={"a": 1}).to_json()
    assert ZarrV2ArrayMetadata.from_json(doc).to_json() == doc


# --- to_json shares no mutable state with the model ------------------------

TO_JSON_NO_ALIASING_PARAMS = [
    pytest.param(
        ZarrV3ArrayMetadata.create_default(
            shape=(2,),
            attributes={"a": {"b": [1]}},
            # A name that nothing in the context claims, so reading it checks
            # only the document structure, and its configuration can nest.
            codecs=({"name": "acme.nested", "configuration": {"opts": {"level": 1}}},),
            extra_fields={"ext": {"must_understand": False, "cfg": {"x": [1]}}},
        ),
        id="v3",
    ),
    pytest.param(
        ZarrV2ArrayMetadata.create_default(
            attributes={"a": {"b": [1]}},
            # Ids that nothing in the context claims, so their parameters can
            # nest. A complex type, whose fill value is a pair.
            dtype="<c8",
            compressor={"id": "acme.zstd", "opts": {"level": 1}},
            filters=({"id": "acme.delta", "cfg": [1]},),
            fill_value=[0, 0],
        ),
        id="v2",
    ),
]


@pytest.mark.parametrize("model", TO_JSON_NO_ALIASING_PARAMS)
def test_to_json_shares_no_mutable_state_with_model(
    model: ZarrV3ArrayMetadata | ZarrV2ArrayMetadata,
) -> None:
    """Mutating a document returned by to_json leaves the model unchanged."""
    baseline = copy.deepcopy(model.to_json())
    mutate_nested_containers(model.to_json())
    assert model.to_json() == baseline


@pytest.mark.parametrize("model", TO_JSON_NO_ALIASING_PARAMS)
def test_from_json_shares_no_mutable_state_with_its_input(
    model: ZarrV3ArrayMetadata | ZarrV2ArrayMetadata,
) -> None:
    """Mutating the document a model was read from leaves the model unchanged."""
    # With arrays already as tuples, the reader has nothing to rebuild, so
    # only a copy keeps the model separate from its input.
    document = arrays_to_tuples(model.to_json())
    read = type(model).from_json(document)
    baseline = copy.deepcopy(read.to_json())
    mutate_nested_containers(document)
    assert read.to_json() == baseline


def test_v3_parser_accepts_bare_string_data_type() -> None:
    """V3 from_json accepts a bare-string data_type and re-serializes it canonically."""
    doc = ZarrV3ArrayMetadata.create_default().to_json()
    doc["data_type"] = "int32"
    doc["codecs"] = ({"name": "bytes", "configuration": {"endian": "little"}},)
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert (model.data_type.json, model.data_type.name) == ("int32", "int32")
    assert model.to_json()["data_type"] == "int32"


@pytest.mark.parametrize("name", ["bytes", "acme.codec", "urn:example:codec"])
def test_declaration_accepts_a_name_as_the_spec_names_one(name: str) -> None:
    """The envelope check accepts a name in a form the spec allows for an extension name, whether or not a definition in the context claims it."""
    assert resolve({"name": name}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[1] == ()


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_declaration_must_understand_must_be_boolean(value: object) -> None:
    """must_understand is a JSON boolean, not a truthy scalar."""
    _, problems = resolve(
        {"name": "acme.x", "must_understand": value}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT
    )
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("must_understand",), "invalid_type")
    ]


def test_declaration_rejects_unknown_envelope_member() -> None:
    """Unknown envelope keys cannot be silently discarded during normalization."""
    _, problems = resolve(
        {"name": "acme.x", "typo": 1}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT
    )
    assert [(problem.loc, problem.kind) for problem in problems] == [(("typo",), "unknown_key")]


def test_canonical_array_metadata_preserves_optional_unknown_extensions() -> None:
    codec: ZarrV3NamedConfigJSON = {
        "name": "acme.codec",
        "configuration": {"a": 1},
        "must_understand": False,
    }
    transformer: ZarrV3NamedConfigJSON = {"name": "acme.cache", "must_understand": False}
    model = ZarrV3ArrayMetadata.create_default(
        codecs=("bytes", codec), storage_transformers=(transformer,)
    )

    canonical = model.canonicalize().to_json()
    assert canonical["codecs"][-1] == codec
    assert canonical.get("storage_transformers") == (transformer,)
    assert model != model.replace(storage_transformers=({"name": "acme.cache"},))


@pytest.mark.parametrize("field", ["data_type", "chunk_grid", "chunk_key_encoding"])
def test_error_required_extension_points_reject_must_understand_false(field: str) -> None:
    """Core extension points needed to locate or decode chunks cannot be ignored, whether or not a definition claims the name. The spec does not support `must_understand: false` there."""
    doc: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default().to_json())
    written = doc[field]
    named = {"name": written} if isinstance(written, str) else dict(written)
    for declaration in ({"name": "optional"}, named):
        doc[field] = {**declaration, "must_understand": False}
        assert [
            (problem.loc, problem.kind) for problem in read_array_metadata_v3(doc).problems
        ] == [((field, "must_understand"), "invalid_value")]


def test_v3_codecs_cannot_be_empty() -> None:
    """The core document requires at least one array-to-bytes codec."""
    doc: dict[str, object] = dict(ZarrV3ArrayMetadata.create_default().to_json())
    doc["codecs"] = ()
    assert [(problem.loc, problem.kind) for problem in read_array_metadata_v3(doc).problems] == [
        (("codecs",), "invalid_value")
    ]


def test_v2_roundtrip_with_compressor_and_filters() -> None:
    # Non-None compressor/filters must round-trip; extra assertion on .compressor.
    """A v2 model with non-None compressor and filters round-trips."""
    compressor: ZarrV2CodecMetadata = {"id": "blosc", "clevel": 5}
    filters: tuple[ZarrV2CodecMetadata, ...] = ({"id": "delta", "dtype": "<i4"},)
    m = ZarrV2ArrayMetadata.create_default(compressor=compressor, filters=filters)
    restored = ZarrV2ArrayMetadata.from_json(m.to_json())
    assert restored == m
    assert restored.compressor is not None
    assert restored.compressor.to_json() == {"id": "blosc", "clevel": 5}


# --- ZarrV2ArrayMetadata.from_json ----------------------------------------


def test_v2_from_json_reconstructs_fields() -> None:
    """V2 from_json reconstructs the fields from a document."""
    doc = ZarrV2ArrayMetadata.create_default(shape=(4,), attributes={"a": 1}, dtype="<i4").to_json()
    model = ZarrV2ArrayMetadata.from_json(doc)
    assert model.shape == (4,)
    assert model.dtype.to_json() == "<i4"
    assert model.attributes == {"a": 1}


def test_v2_from_json_attributes_absent_is_empty() -> None:
    """V2 from_json reads an absent attributes key as empty attributes. The
    document still differs from one with an explicit empty mapping, but both
    mean no attributes, so the models are equal, as in v3."""
    absent = ZarrV2ArrayMetadata.from_json(ZarrV2ArrayMetadata.create_default().to_json())
    explicit = ZarrV2ArrayMetadata.from_json(
        ZarrV2ArrayMetadata.create_default(attributes={}).to_json()
    )
    assert absent.attributes == {}
    assert "attributes" not in absent.to_json()
    assert explicit.attributes == {}
    assert explicit.to_json().get("attributes") == {}
    assert absent == explicit


# --- ZarrV2ArrayMetadata.from_key_value --------------------------------


def test_v2_from_key_value_remerges_zattrs() -> None:
    """V2 from_key_value re-merges .zattrs back into attributes."""
    kv = ZarrV2ArrayMetadata.create_default(attributes={"a": 1}, shape=(10,)).to_key_value()
    model = ZarrV2ArrayMetadata.from_key_value(kv)
    assert model.attributes == {"a": 1}
    assert model.shape == (10,)


def test_v2_from_key_value_rejects_zarray_attributes() -> None:
    """A raw `.zarray` document must not carry `attributes`: they live in `.zattrs`."""
    doc: dict[str, object] = dict(ZarrV2ArrayMetadata.create_default().to_json())
    doc.pop("attributes", None)
    doc["attributes"] = {}

    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ArrayMetadata.from_key_value({".zarray": json.dumps(doc).encode()})

    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((".zarray", "attributes"), "invalid_value")
    ]


def test_v2_from_key_value_keeps_zarray_extra_members() -> None:
    """Other raw `.zarray` members "SHOULD be ignored by implementations" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92). They are not checked, and they are kept as written."""
    doc: dict[str, object] = dict(ZarrV2ArrayMetadata.create_default().to_json())
    doc.pop("attributes", None)
    doc["vendor_extension"] = {}

    model = ZarrV2ArrayMetadata.from_key_value({".zarray": json.dumps(doc).encode()})

    assert model.to_json()["vendor_extension"] == {}
    assert model.extra_fields == {"vendor_extension": {}}


def test_v2_zattrs_presence_round_trips() -> None:
    """The .zattrs file's presence is part of the store: an absent file reads
    as empty attributes and emits no .zattrs; an explicit empty file reads as
    {} and emits .zattrs — the two stores stay distinct through a round-trip."""
    explicit_kv = dict(ZarrV2ArrayMetadata.create_default(attributes={}).to_key_value())
    assert ".zattrs" in explicit_kv
    absent_kv = dict(explicit_kv)
    del absent_kv[".zattrs"]

    absent = ZarrV2ArrayMetadata.from_key_value(absent_kv)
    explicit = ZarrV2ArrayMetadata.from_key_value(explicit_kv)
    assert absent.attributes == {}
    assert explicit.attributes == {}
    assert ".zattrs" not in absent.to_key_value()
    assert ".zattrs" in explicit.to_key_value()


def test_v2_from_json_nested_arrays_in_attributes_become_tuples() -> None:
    """V2 from_json converts nested arrays in attributes into tuples."""
    doc = ZarrV2ArrayMetadata.create_default(attributes={"axes": [[0, 1], [2, 3]]}).to_json()
    model = ZarrV2ArrayMetadata.from_json(doc)
    assert model.attributes == {"axes": ((0, 1), (2, 3))}


# --- scalar wire-type guards (is_/validate_/parse_) ------------------------
#
# Each value is modelled once as Expect[object, frozenset[tuple[str | int, ...]]]
# where `output` is the set of expected problem locs validate_* must report —
# frozenset() means VALID. Valid iff output == frozenset().

JSON_VALIDATE_CASES: list[Expect[object, frozenset[tuple[str | int, ...]]]] = [
    Expect("s", frozenset(), id="str"),
    Expect(1, frozenset(), id="int"),
    Expect(1.5, frozenset(), id="float"),
    Expect(True, frozenset(), id="bool"),
    Expect(None, frozenset(), id="none"),
    Expect({"a": [1, {"b": None}], "c": "x"}, frozenset(), id="nested-containers"),
    Expect((1, 2, 3), frozenset(), id="tuple-array"),
    # The readers do not check that a number is finite; that is for the code
    # that parses the text. (NaN is left out: it does not equal itself.)
    Expect(float("inf"), frozenset(), id="inf"),
    Expect(float("-inf"), frozenset(), id="negative-inf"),
    Expect(object(), frozenset({()}), id="object"),
    Expect(b"abc", frozenset({()}), id="bytes"),
    Expect(bytearray(b"abc"), frozenset({()}), id="bytearray"),
    Expect({1: "x"}, frozenset({()}), id="non-str-key"),
    Expect([1, object()], frozenset({(1,)}), id="non-json-list-item"),
    Expect({"ok": object()}, frozenset({("ok",)}), id="non-json-value"),
]


@pytest.mark.parametrize("case", JSON_VALIDATE_CASES, ids=lambda c: c.id)
def test_is_json(case: Expect[object, frozenset[tuple[str | int, ...]]]) -> None:
    """is_json reports whether a value is JSON-serializable."""
    assert is_json(case.input) is (case.output == frozenset())


@pytest.mark.parametrize("case", JSON_VALIDATE_CASES, ids=lambda c: c.id)
def test_validate_json(case: Expect[object, frozenset[tuple[str | int, ...]]]) -> None:
    """validate_json reports the problems (and their locs) for a value."""
    problems = validate_json(case.input)
    assert (problems == ()) is (case.output == frozenset())
    assert {p.loc for p in problems} >= case.output


@pytest.mark.parametrize("case", JSON_VALIDATE_CASES, ids=lambda c: c.id)
def test_parse_json(case: Expect[object, frozenset[tuple[str | int, ...]]]) -> None:
    """parse_json returns valid JSON values and raises on invalid ones."""
    if case.output == frozenset():
        parsed = parse_json(case.input)
        assert arrays_to_tuples(parsed) == arrays_to_tuples(case.input)
    else:
        with pytest.raises(MetadataValidationError):
            parse_json(case.input)


def test_parse_json_materializes_abstract_containers() -> None:
    """Accepted Mapping and Sequence values normalize to JSON encoder containers."""
    value = UserDict({"values": range(3)})

    parsed = parse_json(value)

    assert parsed == {"values": (0, 1, 2)}
    assert type(parsed) is dict
    assert type(parsed["values"]) is tuple
    json.dumps(parsed, allow_nan=False)


@pytest.mark.parametrize(
    "guard",
    [
        is_json,
        is_node_name_v3,
        is_node_path_v3,
    ],
    ids=lambda guard: guard.__name__,
)
def test_a_guard_narrows_only_when_it_says_yes(guard: Callable[[object], bool]) -> None:
    """Each guard returns False for some values of its type (`is_json(math.nan)`
    is False, and a NaN is a `float`), so it is a `TypeGuard`. A `TypeIs` would
    tell a type checker to exclude such a type when the guard returns False."""
    assert get_origin(get_type_hints(guard)["return"]) is TypeGuard


def test_json_type_guard_rejects_abstract_sequence() -> None:
    """A guard cannot narrow an abstract sequence that only the parser materializes."""
    assert not is_json(range(3))
    assert parse_json(range(3)) == (0, 1, 2)


def test_a_declaration_read_from_abstract_containers_writes_canonical_containers() -> None:
    """`resolve` reads a declaration given as abstract containers, and the declaration writes canonical containers at every nesting level."""
    value = UserDict({"name": "example", "configuration": UserDict({"values": range(2)})})

    declaration, problems = resolve(value, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(declaration, UnclaimedDeclaration)
    written = declaration.to_json()

    assert problems == ()
    assert isinstance(written, dict)
    assert written == {"name": "example", "configuration": {"values": (0, 1)}}
    assert type(written["configuration"]) is dict


def test_validate_json_reports_json_in_message() -> None:
    """validate_json's message for a non-JSON value mentions JSON."""
    problems = validate_json(object())
    assert problems[0].loc == ()
    assert "JSON" in problems[0].message


DECLARATION_VALIDATE_CASES: list[Expect[object, frozenset[tuple[str | int, ...]]]] = [
    Expect("bytes", frozenset(), id="bare-string"),
    Expect({"name": "acme.x", "configuration": {"a": 1}}, frozenset(), id="named-config"),
    Expect({"name": "bytes"}, frozenset(), id="name-only"),
    Expect(5, frozenset({()}), id="not-str-or-mapping"),
    Expect({"configuration": {}}, frozenset({("name",)}), id="missing-name"),
    Expect({"name": 3}, frozenset({("name",)}), id="non-str-name"),
    Expect(
        {"name": "x", "configuration": [1]},
        frozenset({("configuration",)}),
        id="config-not-mapping",
    ),
    Expect(
        {"name": "x", "configuration": {1: "y"}},
        frozenset({("configuration",)}),
        id="config-non-str-key",
    ),
]


@pytest.mark.parametrize("case", DECLARATION_VALIDATE_CASES, ids=lambda c: c.id)
def test_resolve_reports_the_problems_of_a_declaration(
    case: Expect[object, frozenset[tuple[str | int, ...]]],
) -> None:
    """`resolve` reports the problems of a declaration value, read as a codec."""
    _, problems = resolve(case.input, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert (problems == ()) is (case.output == frozenset())
    assert {p.loc for p in problems} >= case.output


# --- array-document readers and models --------------------------------------
#
# Each case starts from a valid document (built by `make`) and applies a
# mutation. `expected_locs` are loc paths the reader must report for the
# invalid cases (a subset check, so accumulation of OTHER problems is allowed).


def _build_v3(**overrides: Unpack[ZarrV3ArrayMetadataUpdate]) -> dict[str, object]:
    return dict(ZarrV3ArrayMetadata.create_default(**overrides).to_json())


def _build_v2(**overrides: Unpack[ZarrV2ArrayMetadataUpdate]) -> dict[str, object]:
    return dict(ZarrV2ArrayMetadata.create_default(**overrides).to_json())


def _mutate(build: Callable[[], dict], mutate: Callable[[dict], object]) -> Callable[[], dict]:
    def _factory() -> dict:
        doc = build()
        mutate(doc)
        return doc

    return _factory


def _del(key: str) -> Callable[[dict], object]:
    return lambda doc: doc.pop(key)


def _set(key: str, value: object) -> Callable[[dict], object]:
    return lambda doc: doc.__setitem__(key, value)


V3_DOC_CASES: list[Expect[Callable[[], object], frozenset[tuple[str | int, ...]]]] = [
    Expect(_build_v3, frozenset(), id="valid"),
    Expect(
        lambda: _build_v3(shape=(10,), attributes={"a": 1}, dimension_names=("x",)),
        frozenset(),
        id="valid-with-attributes-and-dim-names",
    ),
    Expect(
        lambda: dict(
            ZarrV3ArrayMetadata.create_default(
                extra_fields={"my_ext": {"must_understand": False}}
            ).to_json()
        ),
        frozenset(),
        id="valid-with-extra-fields",
    ),
    Expect(_mutate(_build_v3, _del("shape")), frozenset({("shape",)}), id="missing-shape"),
    Expect(
        _mutate(_build_v3, _set("data_type", 5)),
        frozenset({("data_type",)}),
        id="bad-data-type",
    ),
    Expect(
        _mutate(_build_v3, _set("shape", "not-a-shape")),
        frozenset({("shape",)}),
        id="shape-not-sequence",
    ),
    Expect(
        _mutate(_build_v3, _set("shape", [1, "x"])),
        frozenset({("shape", 1)}),
        id="shape-non-int-item",
    ),
    Expect(
        _mutate(_build_v3, _set("codecs", (5,))),
        frozenset({("codecs", 0)}),
        id="bad-codec-entry",
    ),
    Expect(lambda: [1, 2, 3], frozenset({()}), id="non-mapping-list"),
    Expect(lambda: "nope", frozenset({()}), id="non-mapping-str"),
    Expect(
        _mutate(_mutate(_build_v3, _del("shape")), _set("data_type", 5)),
        frozenset({("shape",), ("data_type",)}),
        id="missing-shape-and-bad-data-type",
    ),
]

V2_DOC_CASES: list[Expect[Callable[[], object], frozenset[tuple[str | int, ...]]]] = [
    Expect(_build_v2, frozenset(), id="valid"),
    Expect(lambda: _build_v2(attributes={"a": 1}), frozenset(), id="valid-with-attributes"),
    Expect(
        lambda: _build_v2(compressor=None, filters=None),
        frozenset(),
        id="valid-none-compressor-filters",
    ),
    Expect(
        _mutate(_build_v2, _del("chunks")),
        frozenset({("chunks",)}),
        id="missing-chunks",
    ),
    Expect(
        _mutate(_build_v2, _set("shape", [1, "x"])),
        frozenset({("shape", 1)}),
        id="bad-shape",
    ),
    Expect(
        _mutate(_mutate(_build_v2, _del("chunks")), _set("shape", [1, "x"])),
        frozenset({("chunks",), ("shape", 1)}),
        id="missing-chunks-and-bad-shape",
    ),
]

ALL_DOC_CASES = [
    *(
        pytest.param(read_array_metadata_v3, ZarrV3ArrayMetadata, c, id=f"v3-{c.id}")
        for c in V3_DOC_CASES
    ),
    *(
        pytest.param(read_array_metadata_v2, ZarrV2ArrayMetadata, c, id=f"v2-{c.id}")
        for c in V2_DOC_CASES
    ),
]


@pytest.mark.parametrize(("read", "model", "case"), ALL_DOC_CASES)
def test_array_metadata_reader_and_model_agree(
    read: Callable[[object], ZarrV2ArrayMetadataReading | ZarrV3ArrayMetadataReading],
    model: type[ZarrV2ArrayMetadata | ZarrV3ArrayMetadata],
    case: Expect[Callable[[], object], frozenset[tuple[str | int, ...]]],
) -> None:
    """The reader and the model's `from_json` agree on validity for each case, and the reader reports the expected locs."""
    doc = case.input()
    valid = case.output == frozenset()
    problems = read(doc).problems
    assert (problems == ()) is valid
    assert {p.loc for p in problems} >= case.output
    if valid:
        assert model.from_json(doc).to_json() == doc
    else:
        with pytest.raises(MetadataValidationError):
            model.from_json(doc)


# --- strict from_json validation -------------------------------------------


FROM_JSON_REJECT_PARAMS = [
    pytest.param(
        ZarrV3ArrayMetadata,
        ExpectFail(lambda: {"zarr_format": 3}, MetadataValidationError, id="x"),
        id="v3-missing-required",
    ),
    pytest.param(
        ZarrV3ArrayMetadata,
        ExpectFail(_mutate(_build_v3, _set("data_type", 5)), MetadataValidationError, id="x"),
        id="v3-bad-field-type",
    ),
    pytest.param(
        ZarrV2ArrayMetadata,
        ExpectFail(lambda: {"zarr_format": 2}, MetadataValidationError, id="x"),
        id="v2-missing-required",
    ),
]


@pytest.mark.parametrize(("model", "case"), FROM_JSON_REJECT_PARAMS)
def test_from_json_rejects_malformed(
    model: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
    case: ExpectFail[Callable[[], object]],
) -> None:
    """from_json raises MetadataValidationError on a malformed document."""
    with case.raises():
        model.from_json(case.input())


# --- ValidationProblem / MetadataValidationError / _prefix -----------------
# Small structural tests — not "parametrize over inputs" shaped, kept direct.


def test_validation_problem_str_with_loc() -> None:
    """ValidationProblem.__str__ renders a non-empty loc as a dotted path."""
    p = ValidationProblem(loc=("codecs", 0, "name"), message="expected str", kind="invalid_type")
    assert str(p) == "codecs.0.name: expected str"


def test_validation_problem_str_empty_loc() -> None:
    """ValidationProblem.__str__ renders an empty loc as <root>."""
    p = ValidationProblem(loc=(), message="not a mapping", kind="invalid_type")
    assert str(p) == "<root>: not a mapping"


def test_validation_problem_is_frozen() -> None:
    """ValidationProblem is immutable (frozen dataclass)."""
    p = ValidationProblem(loc=("shape",), message="x", kind="invalid_type")
    with pytest.raises(dataclasses.FrozenInstanceError):
        # setattr: assigning to a frozen field is an intentional runtime error,
        # spelled dynamically so it is not also a static type error.
        setattr(p, "message", "y")  # noqa: B010


def test_metadata_validation_error_holds_problems() -> None:
    """MetadataValidationError carries its problem list and renders them in its message."""
    problems = [
        ValidationProblem(loc=("shape",), message="missing required key", kind="missing_key"),
        ValidationProblem(
            loc=("data_type",), message="expected a declaration", kind="invalid_type"
        ),
    ]
    err = MetadataValidationError(problems)
    assert err.problems == tuple(problems)
    assert "shape: missing required key" in str(err)
    assert "data_type: expected a declaration" in str(err)


def test_the_error_pickles_and_copies_as_its_problems() -> None:
    error = MetadataValidationError([ValidationProblem(("a",), "bad a", "invalid_value")])
    error.add_note("while reading a")
    for again in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
        assert type(again) is MetadataValidationError
        assert again.problems == error.problems
        assert str(again) == str(error)
        assert again.__notes__ == ["while reading a"]


def test_error_a_problem_refuses_a_loc_that_is_not_a_tuple() -> None:
    # The missing comma: `("level")` is a string. Read as a location, it
    # would be a path through each of its characters.
    with pytest.raises(TypeError, match="loc is a tuple of keys and indices"):
        ValidationProblem(("level"), "bad level", "invalid_value")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("part", [True, 1.5], ids=["bool", "float"])
def test_error_a_problem_refuses_a_loc_part_that_is_not_a_key_or_an_index(part: object) -> None:
    # `True` is an `int` in Python, and would index a sequence as 1.
    with pytest.raises(TypeError, match="loc is a tuple of keys and indices"):
        ValidationProblem(("a", part), "bad a", "invalid_value")  # pyright: ignore[reportArgumentType]


def test_error_a_problem_refuses_a_message_that_is_not_a_string() -> None:
    with pytest.raises(TypeError, match="message is a string"):
        ValidationProblem(("level",), 7, "invalid_value")  # pyright: ignore[reportArgumentType]


def test_error_a_problem_refuses_a_kind_that_is_not_one() -> None:
    # A consumer that dispatches on kinds would never handle a kind
    # outside the set.
    with pytest.raises(TypeError, match="kind is one of"):
        ValidationProblem(("level",), "bad level", "invalid")  # pyright: ignore[reportArgumentType]


class _EqualToEveryKind:
    """An object that is not a kind but compares equal to every kind."""

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return 0


def test_error_a_problem_refuses_a_kind_that_only_compares_equal_to_one() -> None:
    # `in` tests equality, and any object can claim to be equal.
    with pytest.raises(TypeError, match="kind is one of"):
        ValidationProblem(("level",), "bad level", _EqualToEveryKind())  # pyright: ignore[reportArgumentType]


def test_error_the_error_refuses_what_is_not_a_problem() -> None:
    # A list of one-element tuples of problems is a likely mistake. Without
    # this check it would fail later, far away, where a `loc` is read from
    # an entry.
    with pytest.raises(TypeError, match="takes ValidationProblem values, got tuple"):
        MetadataValidationError([(ValidationProblem(("a",), "bad a", "invalid_value"),)])  # pyright: ignore[reportArgumentType]


def test_prefix_prepends_loc_head() -> None:
    """`prefixed` prepends a loc head to each problem's loc."""
    problems = [ValidationProblem(loc=("name",), message="expected str", kind="invalid_type")]
    located = prefixed(0, problems)
    assert located == (
        ValidationProblem(loc=(0, "name"), message="expected str", kind="invalid_type"),
    )


# --- Stricter v2/v3 field validation and error kinds -------------------------


def test_v2_dtype_must_be_string_or_records() -> None:
    """A non-string, non-records v2 dtype is rejected with an invalid_type problem."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"dtype": 42}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("dtype",), "invalid_type")]


@pytest.mark.parametrize(
    ("read", "document", "loc"),
    [
        (
            read_array_metadata_v3,
            {**ZarrV3ArrayMetadata.create_default().to_json(), "codecs": b""},
            ("codecs",),
        ),
        (
            read_array_metadata_v3,
            {**ZarrV3ArrayMetadata.create_default().to_json(), "storage_transformers": bytearray()},
            ("storage_transformers",),
        ),
        (
            read_array_metadata_v3,
            {**ZarrV3ArrayMetadata.create_default(shape=()).to_json(), "dimension_names": b""},
            ("dimension_names",),
        ),
        (
            read_array_metadata_v2,
            {**ZarrV2ArrayMetadata.create_default().to_json(), "dtype": b""},
            ("dtype",),
        ),
        (
            read_array_metadata_v2,
            {**ZarrV2ArrayMetadata.create_default().to_json(), "dtype": (("f0", b""),)},
            ("dtype", 0, 1),
        ),
        (
            read_array_metadata_v2,
            {**ZarrV2ArrayMetadata.create_default().to_json(), "filters": b""},
            ("filters",),
        ),
    ],
    ids=["codecs", "storage-transformers", "dimension-names", "dtype", "dtype-record", "filters"],
)
def test_error_bytes_are_not_an_array(
    read: Callable[[object], ZarrV2ArrayMetadataReading | ZarrV3ArrayMetadataReading],
    document: dict[str, object],
    loc: tuple[str | int, ...],
) -> None:
    """`bytes` is a sequence to Python but not an array to JSON. Where a document
    expects an array, an empty `bytes` no longer passes as an empty array."""
    assert [(p.loc, p.kind) for p in read(document).problems] == [(loc, "invalid_type")]


def test_v2_structured_dtype_records_accepted() -> None:
    """A structured v2 dtype (field records, optionally nested/shaped) validates."""
    dtype = (("a", "<i4"), ("b", (("c", "|u1"),)), ("d", "<f8", (2, 2)))
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {
        "dtype": dtype,
        "fill_value": None,
    }
    assert read_array_metadata_v2(doc).problems == ()


def test_v2_structured_dtype_malformed_record_rejected() -> None:
    """A field record with the wrong arity is rejected, at the record."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"dtype": (("a",),)}
    problems = read_array_metadata_v2(doc).problems
    assert [p.loc for p in problems] == [("dtype", 0)]


def test_v2_order_literal_enforced() -> None:
    """An order other than 'C' or 'F' is rejected with an invalid_value problem."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"order": "Q"}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("order",), "invalid_value")]


def test_v2_compressor_must_be_codec_or_none() -> None:
    """A compressor that is not null or a codec config mapping is rejected."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"compressor": "zlib"}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("compressor",), "invalid_type")]


def test_v2_compressor_requires_string_id() -> None:
    """A compressor mapping without a string id is rejected, at the id."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"compressor": {"level": 3}}
    problems = read_array_metadata_v2(doc).problems
    assert [p.loc for p in problems] == [("compressor", "id")]


def test_v2_filters_must_be_codec_sequence_or_none() -> None:
    """Filters that are not null or a sequence of codec configs are rejected. An item that is not a codec is reported at the item, and anything else at the field."""
    for bad, at in ((7, ("filters",)), ((5,), ("filters", 0)), ("gzip", ("filters",))):
        doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"filters": bad}
        problems = read_array_metadata_v2(doc).problems
        assert [(p.loc, p.kind) for p in problems] == [(at, "invalid_type")], bad


def test_v2_shape_and_chunks_must_have_equal_rank() -> None:
    """Raw v2 metadata requires one chunk length per array dimension."""
    doc = dict(ZarrV2ArrayMetadata.create_default(shape=(2, 3)).to_json())
    doc["chunks"] = (1,)

    assert [(p.loc, p.kind) for p in read_array_metadata_v2(doc).problems] == [
        (("chunks",), "invalid_value")
    ]
    with pytest.raises(MetadataValidationError, match="same number of dimensions"):
        ZarrV2ArrayMetadata.from_key_value({".zarray": json.dumps(doc).encode()})


def test_v3_dimension_names_must_name_each_dimension() -> None:
    """A v3 array document that writes `dimension_names` writes one name per dimension of its shape."""
    doc = {
        **ZarrV3ArrayMetadata.create_default(shape=(2, 3)).to_json(),
        "dimension_names": ("x",),
    }
    (problem,) = read_array_metadata_v3(doc).problems
    assert (problem.loc, problem.kind) == (("dimension_names",), "invalid_value")
    assert problem.message == "expected one name per dimension of shape"


def test_v2_filters_may_be_empty() -> None:
    """An empty filter list is a list: the spec says "a list ... or null", with no minimum.

    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79
    """
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json())
    doc["filters"] = ()

    assert read_array_metadata_v2(doc).problems == ()
    assert ZarrV2ArrayMetadata.from_key_value({".zarray": json.dumps(doc).encode()}).filters == ()


def test_v2_dimension_separator_literal_enforced() -> None:
    """A dimension_separator other than '.' or '/' is rejected."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"dimension_separator": "-"}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("dimension_separator",), "invalid_value")]


def test_v2_zarr_format_literal_enforced() -> None:
    """A v2 document claiming zarr_format 3 is rejected with an invalid_value problem."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"zarr_format": 3}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("zarr_format",), "invalid_value")]


def test_v3_zarr_format_literal_enforced() -> None:
    """A v3 document claiming zarr_format 2 is rejected with an invalid_value problem."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"zarr_format": 2}
    problems = read_array_metadata_v3(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("zarr_format",), "invalid_value")]


@pytest.mark.parametrize(
    ("document", "read"),
    [
        pytest.param(
            dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"zarr_format": 2.0},
            read_array_metadata_v2,
            id="v2",
        ),
        pytest.param(
            dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"zarr_format": 3.0},
            read_array_metadata_v3,
            id="v3",
        ),
    ],
)
def test_array_zarr_format_rejects_float(
    document: object,
    read: Callable[[object], ZarrV2ArrayMetadataReading | ZarrV3ArrayMetadataReading],
) -> None:
    """Integer-valued floats do not satisfy integer format literals. The float is the wrong type, as `4.0` is in `shape` and `1.0` in a codec's integer literal."""
    problems = read(document).problems
    assert [(p.loc, p.kind) for p in problems] == [(("zarr_format",), "invalid_type")]


def test_array_v2_keeps_an_unknown_document_member() -> None:
    """Other .zarray keys "SHOULD NOT be present ... and SHOULD be ignored": they are tolerated, not checked, and kept as written in `extra_fields`.

    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92
    """
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"unexpected": 1}

    assert read_array_metadata_v2(doc).problems == ()
    model = ZarrV2ArrayMetadata.from_json(doc)
    assert model.to_json()["unexpected"] == 1
    assert model.extra_fields == {"unexpected": 1}


@pytest.mark.parametrize(
    ("member", "kind"),
    [
        (object(), "invalid_type"),
        ({1, 2}, "invalid_type"),
        (b"\x00", "invalid_type"),
    ],
    ids=["object", "set", "bytes"],
)
def test_error_array_v2_unknown_member_that_is_not_json(member: object, kind: str) -> None:
    """Ignored does not mean unchecked: an unknown member must be a JSON value, as in v3."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"unexpected": member}

    assert [(p.loc, p.kind) for p in read_array_metadata_v2(doc).problems] == [
        (("unexpected",), kind)
    ]


def test_an_unknown_member_may_hold_a_non_finite_number_in_either_format() -> None:
    """A member the spec does not define is not read, so like attributes it may hold `NaN` and the infinities, in a v2 `.zarray` as in a v3 document, read alone or in consolidated metadata."""
    v2 = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"unexpected": math.nan}
    v3 = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"unexpected": math.nan}
    zmetadata = {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": v2}}
    assert read_array_metadata_v2(v2).problems == ()
    assert read_array_metadata_v3(v3).problems == ()
    assert read_consolidated_metadata_v2(zmetadata).problems == ()
    model = read_array_metadata_v2(v2).metadata
    assert model is not None
    assert math.isnan(cast("float", model.extra_fields["unexpected"]))


@pytest.mark.parametrize("key", [7, None, True, (1, 2)], ids=["int", "none", "bool", "tuple"])
def test_error_array_v2_key_that_is_not_a_string(key: object) -> None:
    """A document's keys must be strings. Previously, the v2 parser returned a document like this one."""
    doc: dict[object, object] = {**ZarrV2ArrayMetadata.create_default().to_json(), key: "x"}

    assert [(p.loc, p.kind) for p in read_array_metadata_v2(doc).problems] == [((), "invalid_type")]


def test_array_v3_from_json_materializes_abstract_containers() -> None:
    """A flexible input mapping becomes the canonical dict/tuple model shape."""
    # `range(2)` gives the shape (0, 1), which the default grid for that shape fits.
    doc = UserDict(dict(ZarrV3ArrayMetadata.create_default(shape=(0, 1)).to_json()))
    doc["shape"] = range(2)

    model = ZarrV3ArrayMetadata.from_json(doc)

    assert model.shape == (0, 1)
    assert type(model.shape) is tuple


def test_from_key_value_rejects_non_standard_json_constant() -> None:
    """A NaN constant, which `json.loads` reads, is not a float fill value: the spec writes it by its name."""
    doc = dict(ZarrV3ArrayMetadata.create_default(data_type="float32").to_json())
    doc["fill_value"] = float("nan")
    raw = json.dumps(doc)

    with pytest.raises(
        MetadataValidationError,
        match="fill_value: expected a non-finite value written by its name",
    ):
        ZarrV3ArrayMetadata.from_key_value({"zarr.json": raw.encode()})


@pytest.mark.parametrize(
    ("members", "problems"),
    [
        # A float's non-finite fill value is written by its name.
        ({"data_type": "float32", "fill_value": math.nan}, [(("fill_value",), "invalid_value")]),
        # A fill value given, 0, is not a boolean. A data type requires a
        # fill value of that type.
        ({"data_type": "bool", "fill_value": 0}, [(("fill_value",), "invalid_type")]),
        # Values of more than one byte require an `endian`.
        (
            {"data_type": "int16", "codecs": ({"name": "bytes"},)},
            [(("codecs", 0, "configuration"), "missing_key")],
        ),
        ({"shape": (2,), "dimension_names": ("x", "y")}, [(("dimension_names",), "invalid_value")]),
        # The shape is not derived from the grid, and the scalar default
        # shape does not fit the grid. A grid must fit its shape.
        (
            {"chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (10, 10)}}},
            [(("chunk_grid", "configuration", "chunk_shape"), "invalid_value")],
        ),
    ],
    ids=[
        "non-finite-fill-value",
        "fill-value-of-another-type",
        "no-endian",
        "names-past-shape",
        "grid-of-another-rank",
    ],
)
def test_error_create_default_refuses_a_document_with_a_problem(
    members: ZarrV3ArrayMetadataUpdate, problems: list[tuple[tuple[str | int, ...], str]]
) -> None:
    """A model is built by a read, so a document that the read refuses produces no model, and nothing is written."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(**members)
    assert [(p.loc, p.kind) for p in raised.value.problems] == problems


@pytest.mark.parametrize(
    ("members", "problems"),
    [
        ({"fill_value": 300}, [(("fill_value",), "invalid_value")]),
        # A shape requires a grid that fits it.
        ({"shape": (4, 4)}, [(("chunk_grid", "configuration", "chunk_shape"), "invalid_value")]),
    ],
    ids=["fill-value-out-of-range", "shape-without-its-grid"],
)
def test_error_replace_refuses_a_document_with_a_problem(
    members: ZarrV3ArrayMetadataUpdate, problems: list[tuple[tuple[str | int, ...], str]]
) -> None:
    base = ZarrV3ArrayMetadata.create_default(shape=(4,))
    with pytest.raises(MetadataValidationError) as raised:
        base.replace(**members)
    assert [(p.loc, p.kind) for p in raised.value.problems] == problems


def test_error_replace_refuses_to_leave_out_a_member_a_document_holds() -> None:
    base = ZarrV3ArrayMetadata.create_default(shape=(4,))
    with pytest.raises(MetadataValidationError) as raised:
        base.replace(shape=UNSET)  # pyright: ignore[reportArgumentType]
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("shape",), "missing_key")]


@pytest.mark.parametrize(
    ("shape", "loc", "kind"),
    [
        (5, ("shape",), "invalid_type"),
        (None, ("shape",), "invalid_type"),
        (("a",), ("shape", 0), "invalid_type"),
        ((-1,), ("shape", 0), "invalid_value"),
    ],
    ids=["a-number", "null", "not-integers", "negative"],
)
def test_error_create_default_reports_a_shape_it_cannot_read(
    shape: object, loc: tuple[str | int, ...], kind: str
) -> None:
    """A shape that cannot be read is reported the way the read reports it, rather than as a failure to derive a grid from it."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ArrayMetadata.create_default(shape=shape)  # pyright: ignore[reportArgumentType]
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(loc, kind)]


@pytest.mark.parametrize(
    ("model", "members", "problems"),
    [
        (ZarrV3ArrayMetadata, {"data_type": 5}, [(("data_type",), "invalid_type")]),
        (ZarrV3ArrayMetadata, {"data_type": "r12"}, [(("data_type",), "invalid_value")]),
        (
            ZarrV3ArrayMetadata,
            {"data_type": {"name": "fixed_length_utf32", "configuration": {"length_bytes": 3}}},
            [(("data_type", "configuration", "length_bytes"), "invalid_value")],
        ),
        (ZarrV2ArrayMetadata, {"dtype": 5}, [(("dtype",), "invalid_type")]),
        (ZarrV2ArrayMetadata, {"dtype": "<i3"}, [(("dtype",), "invalid_value")]),
    ],
    ids=["v3-a-number", "v3-bits", "v3-configuration", "v2-a-number", "v2-size"],
)
def test_error_create_default_reports_a_data_type_it_cannot_read(
    model: Any,  # noqa: ANN401
    members: dict[str, Any],
    problems: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """A data type with a problem derives nothing: the fill value and codecs keep their defaults, so the data type's problem is the only one reported, as for a shape it cannot read."""
    with pytest.raises(MetadataValidationError) as raised:
        model.create_default(**members)
    assert [(p.loc, p.kind) for p in raised.value.problems] == problems


def test_a_codec_that_is_not_json_is_placed_by_the_definition_that_claims_its_name() -> None:
    """A codec whose configuration is not JSON is refused, and takes the kind of the definition that claims its name, as a codec refused for a JSON configuration does: `gzip` is a bytes -> bytes codec. A document with a declaration that is not JSON is not typed, so its codecs are not read as a pipeline, and only the codec's own problem is reported."""
    document = {
        **ZarrV3ArrayMetadata.create_default().to_json(),
        "codecs": [{"name": "gzip", "configuration": {"level": b"5"}}],
    }
    reading = read_array_metadata_v3(document)
    assert [(p.loc, p.kind) for p in reading.problems] == [
        (("codecs", 0, "configuration", "level"), "invalid_type"),
    ]
    codec = reading.pipeline[0].codec
    assert isinstance(codec, RefusedDeclaration)
    assert codec.definition is not None
    assert codec.definition.kind == "bytes_bytes"


def test_a_shard_nested_as_deep_as_a_reader_walks_is_read_and_written() -> None:
    """Every walker of declarations uses more than one stack frame per shard, so the deepest nesting the cap allows is where the interpreter's recursion limit would show. One shard deeper is reported as the depth problem."""
    little = {"name": "bytes", "configuration": {"endian": "little"}}

    def nested(shards: int) -> list[object]:
        codecs: list[object] = [little]
        for _ in range(shards):
            codecs = [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [1],
                        "codecs": codecs,
                        "index_codecs": [little],
                    },
                }
            ]
        return codecs

    # Each shard adds three levels (its object, its configuration, and the
    # `codecs` in it), and the innermost codec's configuration is the last
    # container a reader walks.
    deepest = (JSON_DEPTH - 4) // 3
    codecs = nested(deepest)
    document = {**ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(), "codecs": codecs}
    assert read_array_metadata_v3(document).problems == ()
    model = ZarrV3ArrayMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    assert ZarrV3ArrayMetadata.from_key_value(model.to_key_value()) == model
    assert hash(model) == hash(ZarrV3ArrayMetadata.from_json(document))
    assert pickle.loads(pickle.dumps(model)) == model
    assert copy.deepcopy(model) == model
    (shard,) = model.codecs
    assert json_text(canonical_of(shard, ())) == json_text(cast("JSONValue", codecs[0]))
    # Each level has a shard and its index codec, plus the innermost codec.
    assert len(list(with_problems(declarations_of(shard), ()))) == 2 * deepest + 1
    problems = read_array_metadata_v3({**document, "codecs": nested(deepest + 1)}).problems
    assert {(problem.kind, len(problem.loc), problem.message) for problem in problems} == {
        ("invalid_value", JSON_DEPTH, f"nested deeper than the {JSON_DEPTH} levels a reader walks")
    }


def test_a_model_is_written_as_deep_as_it_is_read() -> None:
    """A fill value nested as deep as a reader walks is written back. Its data type is claimed by nothing in the context, so it accepts any JSON. The model also survives pickling and deep-copying, which use two stack frames per level."""
    fill_value: dict[str, object] = {}
    for _ in range(JSON_DEPTH - 2):
        fill_value = {"x": fill_value}
    document = {
        **ZarrV3ArrayMetadata.create_default().to_json(),
        "data_type": "acme.deep",
        "fill_value": fill_value,
    }
    model = ZarrV3ArrayMetadata.from_json(document)
    assert model.to_json()["fill_value"] == fill_value
    assert ZarrV3ArrayMetadata.from_key_value(model.to_key_value()) == model
    assert pickle.loads(pickle.dumps(model)) == model
    assert copy.deepcopy(model) == model


def test_a_declaration_s_configuration_member_is_counted_from_the_declaration_s_root() -> None:
    # `resolve` reads a declaration on its own, from the declaration's root. A member
    # of its configuration is two levels down, and the cap counts from the
    # root, not from the member.
    nested: dict[str, object] = {}
    for _ in range(JSON_DEPTH - 2):
        nested = {"x": nested}
    declaration = {"name": "acme.x", "configuration": {"y": nested}}
    _, problems = resolve(declaration, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert [(len(p.loc), p.kind) for p in problems] == [(JSON_DEPTH, "invalid_value")]
    assert problems[0].loc[:2] == ("configuration", "y")
    shallower = {"name": "acme.x", "configuration": {"y": nested["x"]}}
    assert resolve(shallower, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[1] == ()


def test_a_v2_dtype_of_nested_records_is_read_to_the_levels_a_reader_walks() -> None:
    """Field records nest a dtype two levels per record. Previously the shape check recursed one record at a time with no cap, and a thousand records overflowed."""

    def records(levels: int) -> object:
        dtype: object = "<i4"
        for _ in range(levels):
            dtype = [["f", dtype]]
        return dtype

    # `dtype` is one level down. Each record's list is one level below the
    # previous record, and the record itself is one level below that.
    deepest = (JSON_DEPTH - 2) // 2
    document = {
        **ZarrV2ArrayMetadata.create_default(shape=(2,)).to_json(),
        "dtype": records(deepest),
        "fill_value": None,
    }
    assert read_array_metadata_v2(document).problems == ()
    model = ZarrV2ArrayMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    for levels in (deepest + 1, 1000):
        problems = read_array_metadata_v2({**document, "dtype": records(levels)}).problems
        assert [(problem.kind, len(problem.loc)) for problem in problems] == [
            ("invalid_value", JSON_DEPTH)
        ]


def _records_with_a_subarray(levels: int) -> dict[str, object]:
    """A v2 array document whose dtype is field records nested `levels` deep, the innermost with a subarray shape, which is an array one level below its record."""
    dtype: object = [["f", "<i4", [2]]]
    for _ in range(levels - 1):
        dtype = [["f", dtype]]
    return {
        **ZarrV2ArrayMetadata.create_default(shape=(2,)).to_json(),
        "dtype": dtype,
        "fill_value": None,
    }


def test_a_v2_dtype_of_nested_records_with_a_subarray_shape_is_read_one_level_short() -> None:
    """Records nested one level short of the deepest a reader walks are read with a subarray shape. The deepest records with one are still JSON within the levels a reader walks: the shape sits at the last level."""
    deepest = (JSON_DEPTH - 2) // 2
    document = _records_with_a_subarray(deepest - 1)
    assert read_array_metadata_v2(document).problems == ()
    model = ZarrV2ArrayMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    assert validate_json(_records_with_a_subarray(deepest)) == ()


def test_error_a_v2_dtype_of_records_nested_deeper_than_a_reader_walks_is_refused() -> None:
    """Records nested one level past the deepest a reader walks, with a subarray shape, are not JSON within the levels a reader walks, and the reader refuses the document for its depth: the problem is located one level past the last that a reader walks."""
    document = _records_with_a_subarray((JSON_DEPTH - 2) // 2 + 1)
    assert len(validate_json(document)) != 0
    assert [
        (problem.kind, len(problem.loc)) for problem in read_array_metadata_v2(document).problems
    ] == [("invalid_value", JSON_DEPTH)]


@pytest.mark.xfail(
    reason=(
        "a struct's configuration is the synthetic {'fields': records}, so its records are "
        "checked one level deeper than the document writes them"
    )
)
def test_a_v2_dtype_of_nested_records_with_a_subarray_shape_is_read_to_the_levels_a_reader_walks() -> (
    None
):
    """The subarray shape of the innermost of the deepest records a reader walks sits at the last level, within the limit, so the document is valid.

    It is refused. The struct's definition checks its records as the
    member `fields` of its configuration, one level below where the
    document writes them, and so finds the shape one level too deep.
    Reading the document by its TypedDict does not change this: it types
    the `dtype` where it sits, but the definition still reads the records
    in its configuration.
    """
    document = _records_with_a_subarray((JSON_DEPTH - 2) // 2)
    assert read_array_metadata_v2(document).problems == ()


def test_a_v2_document_nested_as_deep_as_a_reader_walks_is_read_and_written() -> None:
    """Previously the v2 models were copied with `copy.deepcopy`, which uses two stack frames per level, and they overflowed on documents that their validators accept."""
    fill_value: dict[str, object] = {}
    for _ in range(JSON_DEPTH - 2):
        fill_value = {"x": fill_value}
    # An object type, whose fill value is any JSON.
    document = {
        **ZarrV2ArrayMetadata.create_default(shape=(2,), dtype="|O").to_json(),
        "fill_value": fill_value,
    }
    assert read_array_metadata_v2(document).problems == ()
    model = ZarrV2ArrayMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    assert ZarrV2ArrayMetadata.from_key_value(model.to_key_value()) == model
    assert hash(model) == hash(ZarrV2ArrayMetadata.from_json(document))
    assert pickle.loads(pickle.dumps(model)) == model
    assert copy.deepcopy(model) == model
    problems = read_array_metadata_v2({**document, "fill_value": {"x": fill_value}}).problems
    assert [(problem.kind, len(problem.loc)) for problem in problems] == [
        ("invalid_value", JSON_DEPTH)
    ]


def test_v3_node_type_literal_enforced() -> None:
    """A v3 array document claiming node_type 'group' is rejected."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"node_type": "group"}
    problems = read_array_metadata_v3(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("node_type",), "invalid_value")]


def test_missing_key_kind_is_machine_readable() -> None:
    """A missing required key is distinguishable by kind, without message matching."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json())
    del doc["chunk_key_encoding"]
    problems = read_array_metadata_v3(doc).problems
    assert problems == (
        ValidationProblem(
            ("chunk_key_encoding",), "missing required key 'chunk_key_encoding'", "missing_key"
        ),
    )


# --- Unified error channels ---------------------------------------------------


def test_from_key_value_invalid_json_raises_metadata_error() -> None:
    """Undecodable store bytes raise MetadataValidationError (kind invalid_json), not JSONDecodeError."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV3ArrayMetadata.from_key_value({"zarr.json": b"{not json"})
    assert [p.kind for p in exc_info.value.problems] == ["invalid_json"]


def test_from_key_value_invalid_utf8_raises_metadata_error() -> None:
    """Invalid UTF-8 store bytes use the same invalid_json error channel."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV3ArrayMetadata.from_key_value({"zarr.json": b"\x80"})
    assert [p.kind for p in exc_info.value.problems] == ["invalid_json"]


def test_v2_from_key_value_scalar_root_raises_metadata_error() -> None:
    """A scalar .zarray document fails through the unified metadata error channel."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ArrayMetadata.from_key_value({".zarray": b"null"})
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((".zarray",), "invalid_type")
    ]


def test_from_key_value_missing_key_kind() -> None:
    """A missing store key surfaces as a missing_key problem at the store-key loc."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ArrayMetadata.from_key_value({})
    assert exc_info.value.problems == (
        ValidationProblem((".zarray",), "missing store key", "missing_key"),
    )


# --- Adversarial-probe fixes: documents that used to pass validation ---------


def test_shape_rejects_json_booleans() -> None:
    """JSON booleans are not integers: shape/chunks containing true/false are
    rejected (bool is an int subclass in Python, so isinstance alone passes)."""
    v3 = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"shape": (True, True)}
    assert [p.loc for p in read_array_metadata_v3(v3).problems] == [("shape", 0), ("shape", 1)]
    v2 = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"chunks": (True,)}
    assert [p.loc for p in read_array_metadata_v2(v2).problems] == [("chunks", 0)]


def test_shape_rejects_negative_dimensions() -> None:
    """Dimension lengths must be non-negative; a negative entry is invalid_value."""
    v3 = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"shape": (-1,)}
    assert [(p.loc, p.kind) for p in read_array_metadata_v3(v3).problems] == [
        (("shape", 0), "invalid_value")
    ]
    v2 = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"chunks": (-5,)}
    assert [(p.loc, p.kind) for p in read_array_metadata_v2(v2).problems] == [
        (("chunks", 0), "invalid_value")
    ]


def test_dimension_names_length_must_match_shape() -> None:
    """dimension_names must have one entry per dimension of shape."""
    doc = dict(ZarrV3ArrayMetadata.create_default(shape=(10,)).to_json()) | {
        "dimension_names": ("x", "y", "z")
    }
    assert [(p.loc, p.kind) for p in read_array_metadata_v3(doc).problems] == [
        (("dimension_names",), "invalid_value")
    ]


def test_attributes_values_must_be_json() -> None:
    """Attribute values are JSON-checked recursively (like fill_value), so a
    non-serializable value is a validation problem, not a later TypeError."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"attributes": {"a": {1, 2}}}
    problems = read_array_metadata_v3(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("attributes", "a"), "invalid_type")]


def test_configuration_values_must_be_json() -> None:
    """Configuration values are JSON-checked recursively, so an int-keyed dict
    cannot pass validation and be silently rewritten by json.dumps."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": {1: 2}}}
    }
    problems = read_array_metadata_v3(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [
        (("chunk_grid", "configuration", "chunk_shape"), "invalid_type")
    ]


def test_v3_extension_keys_must_be_strings() -> None:
    """A non-string top-level key cannot be represented by a v3 document type."""
    doc: dict[object, object] = {**ZarrV3ArrayMetadata.create_default().to_json()}
    doc[1] = {"must_understand": False}
    assert [(problem.loc, problem.kind) for problem in read_array_metadata_v3(doc).problems] == [
        ((), "invalid_type")
    ]


def test_v3_extension_values_must_be_json() -> None:
    """Extension payloads are JSON-checked before a model is constructed."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json())
    doc["ext"] = {"must_understand": False, "payload": object()}
    assert [(problem.loc, problem.kind) for problem in read_array_metadata_v3(doc).problems] == [
        (("ext", "payload"), "invalid_type")
    ]


def test_v3_json_extension_without_waiver_is_preserved_as_must_understand() -> None:
    """A JSON extension without an explicit false waiver remains must-understand."""
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json())
    doc["ext"] = 1
    assert read_array_metadata_v3(doc).problems == ()
    model = ZarrV3ArrayMetadata.from_json(doc)
    assert model.extra_fields["ext"].to_json() == {"ext": 1}
    assert model.must_understand_fields == {"ext": 1}


def test_v2_codec_configuration_values_must_be_json() -> None:
    """Non-JSON codec parameters are rejected for compressors and filters."""
    for field, value, expected_loc in (
        ("compressor", {"id": "x", "payload": object()}, ("compressor", "payload")),
        ("filters", ({"id": "x", "payload": object()},), ("filters", 0, "payload")),
    ):
        doc = dict(ZarrV2ArrayMetadata.create_default().to_json())
        doc[field] = value
        assert [
            (problem.loc, problem.kind) for problem in read_array_metadata_v2(doc).problems
        ] == [(expected_loc, "invalid_type")]


def test_dimension_sequences_reject_binary_values() -> None:
    """Binary buffers are not JSON arrays even though they are integer sequences."""
    v3 = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"shape": b"\x02"}
    v2 = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"chunks": b"\x02"}
    assert [(problem.loc, problem.kind) for problem in read_array_metadata_v3(v3).problems] == [
        (("shape",), "invalid_type")
    ]
    assert [(problem.loc, problem.kind) for problem in read_array_metadata_v2(v2).problems] == [
        (("chunks",), "invalid_type")
    ]


def test_array_models_write_json_lists_as_tuples() -> None:
    """A model read from a document with lists, as `json.loads` returns it, writes the document with tuples."""
    v3_raw = json.loads(json.dumps(ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json()))
    v2_raw = json.loads(json.dumps(ZarrV2ArrayMetadata.create_default(shape=(2,)).to_json()))

    assert read_array_metadata_v3(v3_raw).problems == ()
    assert read_array_metadata_v2(v2_raw).problems == ()

    v3_written = ZarrV3ArrayMetadata.from_json(v3_raw).to_json()
    v2_written = ZarrV2ArrayMetadata.from_json(v2_raw).to_json()
    assert isinstance(v3_written["shape"], tuple)
    assert isinstance(v3_written["codecs"], tuple)
    assert isinstance(v2_written["shape"], tuple)
    assert isinstance(v2_written["chunks"], tuple)


def test_array_models_materialize_abstract_nested_json() -> None:
    """A model reads an abstract sequence nested in its document, and writes it as a tuple."""
    # A 16-bit raw data type, whose fill value is two byte values.
    v3 = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"data_type": "r16"}
    v3["fill_value"] = range(2)
    # A complex type, whose fill value is a pair.
    v2 = dict(ZarrV2ArrayMetadata.create_default(dtype="<c8", fill_value=[0, 0]).to_json())
    v2["fill_value"] = range(2)

    assert ZarrV3ArrayMetadata.from_json(v3).to_json()["fill_value"] == (0, 1)
    assert ZarrV2ArrayMetadata.from_json(v2).to_json()["fill_value"] == (0, 1)


# --- must_understand partition (spec: MUST fail to open unrecognized fields) --


def test_must_understand_fields_partition() -> None:
    """must_understand_fields contains every extra field not explicitly waived
    with must_understand: false, including implicitly-true and non-mapping
    fields, so a reader can discharge the spec's fail-to-open duty by
    subtracting the extensions it recognizes.

    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1575-L1578
    """
    model = ZarrV3ArrayMetadata.create_default(
        extra_fields={
            "ext_a": {"name": "a", "must_understand": False},
            "ext_b": {"name": "b"},
            "ext_c": {"name": "c", "must_understand": True},
            "ext_d": 123,
        },
    )
    assert set(model.must_understand_fields) == {"ext_b", "ext_c", "ext_d"}
    recognized = {"ext_b"}
    assert model.must_understand_fields.keys() - recognized == {"ext_c", "ext_d"}


def test_must_understand_fields_empty_when_all_waived() -> None:
    """must_understand_fields is empty when every extra field is explicitly waived."""
    model = ZarrV3ArrayMetadata.create_default(
        extra_fields={"ext_a": {"name": "a", "must_understand": False}}
    )
    assert model.must_understand_fields == {}


def test_dimension_names_null_field_rejected() -> None:
    """A dimension_names field whose VALUE is null is invalid: the spec permits
    null as an element (an unnamed dimension), never as the field value — "not
    specified" is spelled by omitting the key. Consumers bridging from an
    in-memory None sentinel must drop the key, not write null.

    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L635-L638
    """
    doc = dict(ZarrV3ArrayMetadata.create_default().to_json()) | {"dimension_names": None}
    problems = read_array_metadata_v3(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("dimension_names",), "invalid_type")]
    # and the model's own UNSET spelling correctly maps to key absence
    model = ZarrV3ArrayMetadata.create_default()
    assert model.dimension_names is UNSET
    assert "dimension_names" not in model.to_json()


# --- create_default derives the chunk grid from shape ------------------------


def test_v3_create_default_chunk_grid_follows_shape() -> None:
    """Overriding shape without chunk_grid derives a consistent default grid:
    one chunk covering the array (chunk_shape == shape), instead of silently
    keeping the scalar default's 0-d grid."""
    model = ZarrV3ArrayMetadata.create_default(shape=(100, 100))
    assert model.chunk_grid.to_json() == {
        "name": "regular",
        "configuration": {"chunk_shape": (100, 100)},
    }


@pytest.mark.parametrize("member", ["data_type", "chunk_grid", "chunk_key_encoding"])
def test_a_keyword_of_replace_has_the_type_of_the_member_it_replaces(member: str) -> None:
    """A keyword of `replace` and `create_default` for a declaration that a reader must understand has the JSON type of that member of the document."""
    keyword = typeddict_keys(ZarrV3ArrayMetadataUpdate).members[member][0]
    written = typeddict_keys(ZarrV3ArrayMetadataJSON).members[member][0]
    assert keyword == alias_value(written)


def test_v3_create_default_explicit_chunk_grid_respected() -> None:
    """An explicit chunk_grid override wins over the shape-derived default."""
    grid: ZarrV3MandatoryNamedConfigJSON = {
        "name": "regular",
        "configuration": {"chunk_shape": (10, 10)},
    }
    model = ZarrV3ArrayMetadata.create_default(shape=(100, 100), chunk_grid=grid)
    assert model.chunk_grid.to_json() == grid


def test_v2_create_default_chunks_follow_shape() -> None:
    """Overriding shape without chunks derives chunks == shape."""
    model = ZarrV2ArrayMetadata.create_default(shape=(100, 100))
    assert model.chunks == (100, 100)


def test_v2_create_default_explicit_chunks_respected() -> None:
    """An explicit chunks override wins over the shape-derived default."""
    model = ZarrV2ArrayMetadata.create_default(shape=(100, 100), chunks=(10, 10))
    assert model.chunks == (10, 10)


def test_v3_create_default_zero_length_dimensions() -> None:
    """The derived grid gives a dimension of length 0 a chunk length of 1:
    the regular grid requires chunk sizes greater than zero, so every reader
    accepts the written grid, and it fits the shape it chunks."""
    model = ZarrV3ArrayMetadata.create_default(shape=(0, 3))
    assert model.chunk_grid.to_json() == {
        "name": "regular",
        "configuration": {"chunk_shape": (1, 3)},
    }
    assert read_array_metadata_v3(model.to_json()).problems == ()


# --- v2 dimension_separator default (roborev job 426) -------------------------


def test_v2_absent_dimension_separator_means_dot() -> None:
    """A .zarray that omits dimension_separator uses the v2 convention default
    '.', not '/': chunk keys of real-world default-separator v2 arrays look
    like '0.0'. The model reports '.' and compares equal to a document that
    writes '.', but `to_json` and `to_key_value` write the document as it was
    read, without the key. `replace` with `UNSET` removes the key."""
    explicit = ZarrV2ArrayMetadata.create_default(dimension_separator=".")
    assert explicit.to_json().get("dimension_separator") == "."
    model = ZarrV2ArrayMetadata.create_default()
    assert model.dimension_separator == "."
    assert "dimension_separator" not in model.to_json()
    assert b"dimension_separator" not in model.to_key_value()[".zarray"]
    assert model == explicit
    assert hash(model) == hash(explicit)
    removed = explicit.replace(dimension_separator=UNSET)
    assert "dimension_separator" not in removed.to_json()
    assert removed.dimension_separator == "."


def test_v2_from_key_value_without_separator_means_dot() -> None:
    """The .zarray store-file path applies the same '.' default for an absent
    dimension_separator key."""
    import json as _json

    doc = ZarrV2ArrayMetadata.create_default().to_json()
    assert "dimension_separator" not in doc

    model = ZarrV2ArrayMetadata.from_key_value({".zarray": _json.dumps(doc).encode()})
    assert model.dimension_separator == "."


def test_v2_null_dimension_separator_rejected() -> None:
    """dimension_separator may be absent, '.', or '/' — never null: the
    document grammar has no null spelling for this field."""
    doc = dict(ZarrV2ArrayMetadata.create_default().to_json()) | {"dimension_separator": None}
    problems = read_array_metadata_v2(doc).problems
    assert [(p.loc, p.kind) for p in problems] == [(("dimension_separator",), "invalid_type")]


def test_dimension_names_absent_and_all_null_are_distinct() -> None:
    """An absent dimension_names field and an explicit all-null one are
    semantically different documents: the explicit form says every dimension
    has a name, which is null; absence says there are no dimension names.
    The model preserves the distinction (UNSET vs a tuple of Nones), and both
    spellings round-trip faithfully."""
    absent_doc = dict(ZarrV3ArrayMetadata.create_default(shape=(2, 3)).to_json())
    explicit_doc = absent_doc | {"dimension_names": (None, None)}

    absent = ZarrV3ArrayMetadata.from_json(absent_doc)
    explicit = ZarrV3ArrayMetadata.from_json(explicit_doc)

    assert absent.dimension_names is UNSET
    assert explicit.dimension_names == (None, None)
    assert absent != explicit
    assert "dimension_names" not in absent.to_json()
    assert absent.to_json() == absent_doc
    assert explicit.to_json() == explicit_doc


@pytest.mark.parametrize(
    ("read", "document", "member", "value", "kind"),
    [
        (read_array_metadata_v3, ZarrV3ArrayMetadata, "zarr_format", "3", "invalid_type"),
        (read_array_metadata_v3, ZarrV3ArrayMetadata, "zarr_format", 2, "invalid_value"),
        (read_array_metadata_v3, ZarrV3ArrayMetadata, "node_type", 5, "invalid_type"),
        (read_array_metadata_v3, ZarrV3ArrayMetadata, "node_type", "group", "invalid_value"),
        (read_array_metadata_v2, ZarrV2ArrayMetadata, "order", 1, "invalid_type"),
        (read_array_metadata_v2, ZarrV2ArrayMetadata, "order", "Q", "invalid_value"),
        (
            read_array_metadata_v2,
            ZarrV2ArrayMetadata,
            "dimension_separator",
            ":",
            "invalid_value",
        ),
    ],
)
def test_error_a_member_outside_the_values_it_takes(
    read: Callable[[object], ZarrV2ArrayMetadataReading | ZarrV3ArrayMetadataReading],
    document: type[ZarrV3ArrayMetadata | ZarrV2ArrayMetadata],
    member: str,
    value: object,
    kind: str,
) -> None:
    # A value is the wrong type when none of the allowed values has its JSON
    # type (a string where a number belongs). Otherwise it is the wrong value.
    written = {**document.create_default().to_json(), member: value}
    assert [(p.loc, p.kind) for p in read(written).problems] == [((member,), kind)]


def test_error_a_document_nested_deeper_than_a_reader_walks_is_a_problem() -> None:
    # Not a `RecursionError`: a 10 KB document from an untrusted writer,
    # nested past the interpreter's limit, is refused at the first level past
    # the ones a reader walks. Every reader refuses it, and so does the model.
    deep: dict[str, object] = {}
    for _ in range(2_000):
        deep = {"a": deep}
    document = {**ZarrV3ArrayMetadata.create_default().to_json(), "attributes": deep}
    problems = read_array_metadata_v3(document).problems
    assert [(len(p.loc), p.kind) for p in problems] == [(JSON_DEPTH, "invalid_value")]
    assert problems[0].loc[:2] == ("attributes", "a")
    assert not is_json(document)
    assert read_group_metadata_v3(document).problems != ()
    assert read_array_metadata_v2(document).problems != ()
    assert read_group_metadata_v2(document).problems != ()
    with pytest.raises(MetadataValidationError):
        ZarrV3ArrayMetadata.from_json(document)


def test_error_a_declaration_object_in_a_document_is_not_json() -> None:
    # An `AcceptedDeclaration` built by hand, with a configuration its definition
    # refuses, and inserted into a document is refused as a non-JSON value.
    # So nothing built by hand passes as read. A model holds its own declarations
    # as read.
    smuggled = AcceptedDeclaration(
        json="gzip", name="gzip", definition=GZIP_CODEC, configuration={"level": 99, "window": 1}
    )
    document = {
        **ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(),
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, smuggled],
    }
    assert [(p.loc, p.kind) for p in read_array_metadata_v3(document).problems] == [
        (("codecs", 1), "invalid_type")
    ]
    with pytest.raises(MetadataValidationError):
        ZarrV3ArrayMetadata.from_json(document)
    # `replace` refuses a declaration among the members it is given with a
    # `TypeError`, as `test_error_replace_takes_declarations_as_json` shows.
    model = ZarrV3ArrayMetadata.create_default(shape=(2,))
    with pytest.raises(TypeError, match="to_json"):
        model.replace(codecs=cast("Any", (model.codecs[0].to_json(), smuggled)))


def test_a_problem_shows_an_integer_too_long_to_write_by_its_size(
    interpreter_writes_4300_digits: None,
) -> None:
    # `int` refuses to write more than 4,300 digits. The message gives the
    # size instead of raising. A document's `zarr_format` is refined
    # first, in either format, which refuses the integer itself.
    documents = (
        {**ZarrV2ArrayMetadata.create_default().to_json(), "zarr_format": 10**5000},
        {**ZarrV3ArrayMetadata.create_default().to_json(), "zarr_format": 10**5000},
    )
    for document, read in zip(
        documents, (read_array_metadata_v2, read_array_metadata_v3), strict=True
    ):
        (problem,) = read(document).problems
        assert (problem.loc, problem.message) == (
            ("zarr_format",),
            (
                f"an integer of {(10**5000).bit_length()} bits has more digits than JSON text "
                "holds here, as sys.get_int_max_str_digits bounds it"
            ),
        )
    problem = resolve({"name": "gzip", 10**5000: 1}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[
        1
    ][0]
    assert problem.message == f"non-string key an integer of {(10**5000).bit_length()} bits"
    # No TypedDict types the `zarr_consolidated_format` of a v2 listing. The reader
    # compares it with its one value, and the message shows the integer by its size.
    listing = {"zarr_consolidated_format": 10**5000, "metadata": {}}
    (problem,) = read_consolidated_metadata_v2(listing).problems
    assert (problem.loc, problem.message) == (
        ("zarr_consolidated_format",),
        f"expected 1, got an integer of {(10**5000).bit_length()} bits",
    )
    # When such an integer is inside a container (JSON or not) or a key, the
    # message says the interpreter will not write the value.
    for held in ([10**5000], [10**5000, object()]):
        document = {**ZarrV2ArrayMetadata.create_default().to_json(), "zarr_format": held}
        (problem,) = read_array_metadata_v2(document).problems
        assert (
            problem.message == "expected 2, got a value of type list the interpreter will not write"
        )
    problem = resolve(
        {"name": "gzip", (10**5000,): 1}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT
    )[1][0]
    assert problem.message == "non-string key a value of type tuple the interpreter will not write"
    # The same applies to a value that `refine_json` reports as not JSON at
    # all: a set holding such an integer.
    document = {**ZarrV3ArrayMetadata.create_default().to_json(), "attributes": {"a": {10**5000}}}
    (problem,) = read_array_metadata_v3(document).problems
    assert (problem.loc, problem.message) == (
        ("attributes", "a"),
        "not a JSON-serializable value: a value of type set the interpreter will not write",
    )


def test_a_problem_shows_a_value_nested_too_deep_to_write_by_saying_so() -> None:
    # `_refine` stops at `JSON_DEPTH`. A value nested past it is described as
    # too deep instead of shown by its repr, because repr has its own limit
    # that depends on the interpreter and platform. One level past the cap,
    # which any repr would write, is enough to test this.
    deep: list[object] = []
    innermost = deep
    for _ in range(JSON_DEPTH + 1):
        nested: list[object] = []
        innermost.append(nested)
        innermost = nested
    document = {**ZarrV2ArrayMetadata.create_default().to_json(), "zarr_format": deep}
    # Only one problem: a value that the literal check refuses is not walked,
    # so the depth rule does not also check it.
    assert [
        (problem.loc, problem.kind, problem.message)
        for problem in read_array_metadata_v2(document).problems
    ] == [(("zarr_format",), "invalid_type", "expected 2, got a value nested too deep to show")]
    # A v3 document's `zarr_format` is refused the same way.
    assert [
        (problem.loc, problem.kind, problem.message)
        for problem in read_array_metadata_v3(
            {**ZarrV3ArrayMetadata.create_default().to_json(), "zarr_format": deep}
        ).problems
    ] == [(("zarr_format",), "invalid_type", "expected 3, got a value nested too deep to show")]
