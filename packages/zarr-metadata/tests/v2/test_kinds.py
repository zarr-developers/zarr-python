"""The two kinds of declaration in a v2 array document: a dtype in NumPy's spelling, and a numcodecs configuration."""

from __future__ import annotations

from typing import Any

import pytest
from typing_extensions import TypedDict

from zarr_metadata.definition import AcceptedDeclaration, Definition, EmptyConfiguration
from zarr_metadata.definition._definition import declaration_kind, envelope_of
from zarr_metadata.model import ZarrV2ArrayMetadata, read_array_metadata_v2
from zarr_metadata.v2 import definition as v2_definition
from zarr_metadata.v2._definition import parse_typestr
from zarr_metadata.v2.definition import (
    CORE_V2_CONTEXT,
    ZarrV2CodecDeclaration,
    ZarrV2CodecDefinition,
    ZarrV2Context,
    ZarrV2DataTypeDefinition,
)
from zarr_metadata.v3.definition import (
    ArrayExtraFieldDefinition,
    ChunkGridDefinition,
    GroupExtraFieldDefinition,
)

Loc = tuple[str | int, ...]


@pytest.mark.parametrize(
    ("name", "code", "carried"),
    [
        ("<f4", "f", {"byteorder": "<", "itemsize": 4}),
        (">i8", "i", {"byteorder": ">", "itemsize": 8}),
        ("|b1", "b", {"byteorder": "|", "itemsize": 1}),
        ("|S12", "S", {"byteorder": "|", "itemsize": 12}),
        ("<U0", "U", {"byteorder": "<", "itemsize": 0}),
        ("|O", "O", {"byteorder": "|"}),
        ("<M8[ns]", "M", {"byteorder": "<", "itemsize": 8, "unit": "ns", "scale_factor": 1}),
        ("<m8[10s]", "m", {"byteorder": "<", "itemsize": 8, "unit": "s", "scale_factor": 10}),
        ("<M8", "M", {"byteorder": "<", "itemsize": 8}),
    ],
)
def test_a_typestr_parses_into_its_code_and_what_it_carries(
    name: str, code: str, carried: dict[str, Any]
) -> None:
    """A NumPy typestr splits into its type code and the values the name carries: the byte order, the item size if one is written, and a time unit with its multiplier if one is given in brackets."""
    assert parse_typestr(name) == (code, carried)


@pytest.mark.parametrize(
    "name",
    [
        "float32",
        "f4",
        "<f",
        "<f4x",
        "",
        "<",
        "<f4[ns",
        "[('a','<f4')]",
        "<M8[ns][s]",
        "<f\u0664",
        "<M8[\u0663ns]",
    ],
)
def test_error_a_string_that_is_no_typestr_parses_to_none(name: str) -> None:
    """A string without a byte order, a type code and a size in that order is not a typestr."""
    assert parse_typestr(name) is None


@pytest.mark.parametrize(
    ("name", "filed", "carried"),
    [
        ("<f4", "float", {"byteorder": "<", "itemsize": 4}),
        ("|b1", "bool", {"byteorder": "|", "itemsize": 1}),
        (
            "<M8[ns]",
            "datetime64",
            {"byteorder": "<", "itemsize": 8, "unit": "ns", "scale_factor": 1},
        ),
        ("struct", "struct", None),
        ("<e2", "<e2", None),
        ("float", None, None),
    ],
    ids=["float", "bool", "datetime", "struct", "unknown-code", "family-name"],
)
def test_a_v2_dtype_name_is_filed_under_its_family(
    name: str, filed: str | None, carried: dict[str, Any] | None
) -> None:
    """A typestr is filed under its family and carries its byte order, size and unit. `struct` is filed under itself. A typestr whose type code the spec does not list is filed under itself, so a context leaves it unclaimed. A family name is not filed under anything, because no document writes it."""
    assert envelope_of(ZarrV2DataTypeDefinition).filed_under(name) == (filed, carried)


@pytest.mark.parametrize(
    ("value", "name", "configuration"),
    [
        ("<f4", "<f4", None),
        (
            [["x", "<f4"], ["y", "<i4", [2]]],
            "struct",
            {"fields": [["x", "<f4"], ["y", "<i4", [2]]]},
        ),
        ((("x", "<f4"),), "struct", {"fields": (("x", "<f4"),)}),
        ("struct", None, None),
        (3, None, None),
        ({"name": "float32"}, None, None),
    ],
    ids=["string", "records", "refined-records", "struct-string", "number", "v3-object"],
)
def test_a_v2_dtype_is_a_string_or_records(
    value: object, name: str | None, configuration: object
) -> None:
    """A dtype declaration is either a string, which is its name, or an array of field records, which is a `struct` whose configuration is the records. Any other value has no name, and so has the string `struct`: it is not a typestr, and only records read as a struct."""
    assert envelope_of(ZarrV2DataTypeDefinition).named_configuration(value) == (
        name,
        configuration,
        (),
    )


@pytest.mark.parametrize(
    ("value", "problems"),
    [
        ("<f4", []),
        ("struct", [((), "invalid_value")]),
        ([["x", "<f4"]], []),
        ("float32", [((), "invalid_value")]),
        (3, [((), "invalid_type")]),
        ({"name": "float32"}, [((), "invalid_type")]),
    ],
)
def test_a_v2_dtype_envelope_is_a_typestr_or_records(
    value: object, problems: list[tuple[Loc, str]]
) -> None:
    """The envelope of a dtype declaration is valid when it is a typestr or an array of records. A string that is neither, `struct` included, is reported as an invalid value, and the message names the typestr form. Any other value is reported as an invalid type."""
    found = envelope_of(ZarrV2DataTypeDefinition).problems(value)
    assert [(p.loc, p.kind) for p in found] == problems
    if value == "float32":
        assert "typestr" in found[0].message


def test_a_v2_dtype_writes_back_as_a_string_or_records() -> None:
    """`declaration_json` writes a dtype as its string, and a struct as its records. The name is located at the declaration, and so is each record: a place under the struct's `fields` is located without `fields`."""
    assert envelope_of(ZarrV2DataTypeDefinition).declaration_json("<f4", {}) == "<f4"
    records = (("x", "<f4"),)
    assert (
        envelope_of(ZarrV2DataTypeDefinition).declaration_json("struct", {"fields": records})
        == records
    )
    assert envelope_of(ZarrV2DataTypeDefinition).in_configuration(("dtype",), ()) == ("dtype",)
    assert envelope_of(ZarrV2DataTypeDefinition).in_configuration(("dtype",), ("fields", 0, 1)) == (
        "dtype",
        0,
        1,
    )
    assert envelope_of(ZarrV2DataTypeDefinition).name_loc(("dtype",)) == ("dtype",)


@pytest.mark.parametrize(
    ("value", "name", "configuration", "problems"),
    [
        ({"id": "zlib", "level": 1}, "zlib", {"level": 1}, []),
        ({"id": "packbits"}, "packbits", {}, []),
        ({"level": 1}, None, None, [(("id",), "missing_key")]),
        ({"id": 3}, None, None, [(("id",), "invalid_type")]),
        ({"id": ""}, "", {}, [(("id",), "invalid_value")]),
        ("zlib", None, None, [((), "invalid_type")]),
    ],
    ids=["parameters", "bare", "no-id", "id-not-a-string", "empty-id", "not-an-object"],
)
def test_a_v2_codec_is_an_object_with_a_string_id(
    value: object,
    name: str | None,
    configuration: dict[str, Any] | None,
    problems: list[tuple[Loc, str]],
) -> None:
    """A codec declaration is an object. Its `id` is its name and its other members are its parameters. A value that is not an object, or has no string `id`, has no name, and the envelope problems say why."""
    assert envelope_of(ZarrV2CodecDefinition).named_configuration(value) == (
        name,
        configuration,
        (),
    )
    assert [(p.loc, p.kind) for p in envelope_of(ZarrV2CodecDefinition).problems(value)] == problems


def test_a_v2_codec_writes_back_with_its_id_beside_its_parameters() -> None:
    """`declaration_json` writes a codec as `{"id": name, **parameters}`. The parameters are located at the declaration and the name is located under `id`."""
    assert envelope_of(ZarrV2CodecDefinition).declaration_json("zlib", {"level": 1}) == {
        "id": "zlib",
        "level": 1,
    }
    assert envelope_of(ZarrV2CodecDefinition).in_configuration(("compressor",), ("level",)) == (
        "compressor",
        "level",
    )
    assert envelope_of(ZarrV2CodecDefinition).name_loc(("compressor",)) == ("compressor", "id")
    assert envelope_of(ZarrV2CodecDefinition).filed_under("zlib") == ("zlib", None)


def test_error_a_v2_definition_is_named_as_its_format_names_one() -> None:
    """Building a v2 codec definition with an empty id raises an error. So does building a v2 data type definition named by a typestr that a document would write, instead of by a family name."""
    with pytest.raises(TypeError, match="so no document names it"):
        ZarrV2CodecDefinition(name="", configuration=EmptyConfiguration)
    with pytest.raises(TypeError, match="is how a document writes"):
        ZarrV2DataTypeDefinition(name="<f4", configuration=EmptyConfiguration)


class _Wraps(TypedDict, closed=True):
    """A v2 codec's parameters with a member that holds another v2 codec."""

    inner: ZarrV2CodecDeclaration


def test_read_configuration_keeps_a_nested_v2_codec_id_and_parameters() -> None:
    definition = ZarrV2CodecDefinition(name="acme_wrap", configuration=_Wraps)
    written = {"inner": {"id": "zlib", "level": 1}}
    assert definition.read_configuration(written) == (written, ())


_WRAP_CONTEXT = CORE_V2_CONTEXT.union(
    ZarrV2Context(codecs=[ZarrV2CodecDefinition(name="acme_wrap", configuration=_Wraps)])
)


_WRAPPED = {
    **ZarrV2ArrayMetadata.create_default().to_json(),
    "compressor": {"id": "acme_wrap", "inner": {"id": "zlib", "level": 1}},
    "filters": [{"id": "zlib", "level": 2}],
}
"""A v2 array document whose compressor holds another codec."""


def test_a_v2_codec_declaration_is_read_as_a_codec_wherever_its_alias_annotates_a_member() -> None:
    """`ZarrV2CodecDeclaration` annotates a member that holds a v2 codec, and a context reads what the member holds as a v2 codec. The members are a document's `compressor`, each entry of its `filters`, and a member of a codec's own parameters. The alias is public, beside `ZarrV2DataTypeDeclaration`."""
    assert declaration_kind(ZarrV2CodecDeclaration) is ZarrV2CodecDefinition
    assert {"ZarrV2CodecDeclaration", "ZarrV2DataTypeDeclaration"} <= set(v2_definition.__all__)
    reading = read_array_metadata_v2(_WRAPPED, context=_WRAP_CONTEXT)
    assert reading.problems == ()
    assert [(loc, type(found), found.name) for loc, found in reading.declarations()] == [
        (("dtype",), AcceptedDeclaration, "|u1"),
        (("compressor",), AcceptedDeclaration, "acme_wrap"),
        (("compressor", "inner"), AcceptedDeclaration, "zlib"),
        (("filters", 0), AcceptedDeclaration, "zlib"),
    ]


def test_error_a_problem_in_a_v2_codec_that_a_codec_holds_is_located_where_it_is_written() -> None:
    """A problem in a v2 codec that another codec's parameters hold is located in the document, through the member that holds it."""
    bad = {**_WRAPPED, "compressor": {"id": "acme_wrap", "inner": {"id": "zlib", "level": 99}}}
    assert [
        (p.loc, p.kind) for p in read_array_metadata_v2(bad, context=_WRAP_CONTEXT).problems
    ] == [(("compressor", "inner", "level"), "invalid_value")]


@pytest.mark.parametrize(
    ("bases", "format"),
    [
        ((Definition,), 2),
        ((Definition,), 3),
        ((ChunkGridDefinition,), 2),
        ((ArrayExtraFieldDefinition,), 2),
        ((GroupExtraFieldDefinition,), 2),
    ],
    ids=["v2", "v3", "chunk-grid", "array-extra-field", "group-extra-field"],
)
def test_error_a_kind_declares_its_own_envelope(bases: tuple[type, ...], format: int) -> None:
    """A kind must declare its own envelope, even when a base class has one."""
    with pytest.raises(TypeError, match="a kind declares its own envelope"):
        type("NoEnvelope", bases, {}, kind=True, format=format)


def test_error_a_kind_requires_an_envelope_instance() -> None:
    """Reject an invalid envelope when the kind is defined."""
    with pytest.raises(TypeError, match="a kind declares its own envelope"):
        type("InvalidEnvelope", (Definition,), {"_envelope": None}, kind=True, format=2)
