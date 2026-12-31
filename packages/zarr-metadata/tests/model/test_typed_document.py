"""Typing a v3 node document by its TypedDict before a context reads it: `typed_document`."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import pytest
from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata._json import JSON_DEPTH
from zarr_metadata.definition import AcceptedDeclaration, RefusedDeclaration, resolve
from zarr_metadata.definition._definition import typed_document
from zarr_metadata.model import (
    ZarrV3ArrayMetadata,
    read_array_metadata_v3,
    read_consolidated_metadata_v2,
    read_consolidated_metadata_v3,
    read_group_metadata_v3,
    read_node_metadata_v2,
    read_node_metadata_v3,
)
from zarr_metadata.v3._common import ZarrV3CodecDeclaration
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.definition import (
    CORE_CONTEXT,
    ArrayExtraFieldDefinition,
    CodecDefinition,
    DataTypeDefinition,
    ZarrV3Context,
)
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from collections.abc import Callable

    from zarr_metadata._typed_json import Loc


def _deep(levels: int) -> object:
    value: object = 1
    for _ in range(levels):
        value = [value]
    return value


_PAST_THE_LEVELS = _deep(JSON_DEPTH + 10)


class _Note(TypedDict, closed=True):
    note: JSONValue
    must_understand: bool


class _Mix(TypedDict, closed=True):
    codec: ZarrV3CodecDeclaration
    scale: float
    note: JSONValue
    must_understand: bool


_NOTE_CONTEXT = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.note", configuration=_Note),
            ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix),
        ]
    )
)


def _mix(codec: object, scale: object) -> dict[str, object]:
    return {"codec": codec, "scale": scale, "note": math.nan, "must_understand": True}


def _array(**members: object) -> dict[Any, Any]:
    doc = json.loads(json.dumps(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json()))
    return {**doc, **members}


@pytest.mark.parametrize(
    ("doc", "context", "expected"),
    [
        # A declaration that is not JSON does not hide a problem in another
        # declaration of the same member.
        (
            _array(
                codecs=[
                    {"name": "bytes", "configuration": {1: 1}},
                    {"name": "BAD"},
                ]
            ),
            CORE_CONTEXT,
            {
                (("codecs", 0, "configuration"), "invalid_type"),
                (("codecs", 1, "name"), "invalid_value"),
            },
        ),
        (
            _array(
                codecs=[
                    {"name": "bytes", "configuration": {"endian": b"little"}},
                    {"name": "zstd", "configuration": {"level": _PAST_THE_LEVELS}},
                ]
            ),
            CORE_CONTEXT,
            {
                (("codecs", 0, "configuration", "endian"), "invalid_type"),
                (("codecs", 1, "configuration", "level", ...), "invalid_value"),
            },
        ),
        (
            _array(
                codecs=[
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "gzip", "configuration": {"level": 99}},
                    {"name": "zstd", "configuration": {"level": _PAST_THE_LEVELS}},
                ]
            ),
            CORE_CONTEXT,
            {
                (("codecs", 1, "configuration", "level"), "invalid_value"),
                (("codecs", 2, "configuration", "level", ...), "invalid_value"),
            },
        ),
        # A claimed extension field is refined by the definition that claims
        # it: nesting past the levels is a problem, and a number of any value
        # is JSON.
        (
            _array(
                **{"acme.note": {"note": [float("nan"), _PAST_THE_LEVELS], "must_understand": True}}
            ),
            _NOTE_CONTEXT,
            {(("acme.note", "note", 1, 0, ...), "invalid_value")},
        ),
        # A declaration the configuration holds is reported where it is not
        # JSON. A number that is not finite is a number.
        (
            _array(
                **{
                    "acme.mix": _mix(
                        {"name": "bytes", "configuration": {"endian": b"little"}}, math.inf
                    )
                }
            ),
            _NOTE_CONTEXT,
            {(("acme.mix", "codec", "configuration", "endian"), "invalid_type")},
        ),
        # A key the configuration does not declare is reported, and what it
        # holds is still refined.
        (
            _array(**{"acme.note": {"note": 1, "must_understand": True, "x": b"x"}}),
            _NOTE_CONTEXT,
            {(("acme.note", "x"), "unknown_key"), (("acme.note", "x"), "invalid_type")},
        ),
        # A key that is not a string is reported by the configuration's
        # checker, and refuses the member.
        (
            _array(**{"acme.note": {"note": 1, "must_understand": True, 5: 1}}),
            _NOTE_CONTEXT,
            {(("acme.note",), "invalid_type")},
        ),
    ],
    ids=[
        "non-json-codec",
        "bytes-and-deep-codecs",
        "bad-level-and-deep",
        "claimed-deep",
        "not-json-in-a-nested-declaration",
        "not-json-under-unknown-key",
        "non-string-key-in-a-member",
    ],
)
def test_every_problem_in_a_document_is_reported(
    doc: dict[str, object], context: ZarrV3Context, expected: set[tuple[Loc, str]]
) -> None:
    reading = read_array_metadata_v3(doc, context=context)
    # A problem past the levels is located at the container that holds
    # too many levels, deep inside the member: it is compared by where it
    # starts.
    found = {
        (problem.loc if len(problem.loc) <= 5 else (*problem.loc[:4], ...), problem.kind)
        for problem in reading.problems
    }
    assert found == expected
    # Each problem is reported once.
    assert len({(problem.loc, problem.kind) for problem in reading.problems}) == len(
        reading.problems
    )
    # A claimed extension field is placed by its definition, refused when it
    # has a problem.
    for key in ("acme.note", "acme.mix"):
        if key in doc:
            refused = any(loc[0] == key for loc, _ in expected)
            assert isinstance(reading.extra_fields[key], RefusedDeclaration) is refused


@pytest.mark.parametrize(
    ("read", "document", "missing_at"),
    [
        (read_node_metadata_v3, {}, {("node_type",), ("zarr_format",)}),
        (read_node_metadata_v3, {"zarr_format": 3}, {("node_type",)}),
        (
            read_array_metadata_v3,
            {},
            {
                (key,)
                for key in (
                    "chunk_grid",
                    "chunk_key_encoding",
                    "codecs",
                    "data_type",
                    "fill_value",
                    "node_type",
                    "shape",
                    "zarr_format",
                )
            },
        ),
        (read_group_metadata_v3, {}, {("node_type",), ("zarr_format",)}),
        (
            read_array_metadata_v3,
            _array(codecs=[{"configuration": {}}]),
            {("codecs", 0, "name")},
        ),
        (
            read_node_metadata_v2,
            {".zarray": {"zarr_format": 2}},
            {
                (".zarray", key)
                for key in (
                    "chunks",
                    "compressor",
                    "dtype",
                    "fill_value",
                    "filters",
                    "order",
                    "shape",
                )
            },
        ),
        (
            read_node_metadata_v2,
            {
                ".zarray": {
                    "zarr_format": 2,
                    "shape": [4],
                    "chunks": [2],
                    "dtype": "|i1",
                    "compressor": {"level": 1},
                    "fill_value": 0,
                    "order": "C",
                    "filters": None,
                }
            },
            {(".zarray", "compressor", "id")},
        ),
        (read_node_metadata_v2, {".zgroup": {}}, {(".zgroup", "zarr_format")}),
        (read_consolidated_metadata_v2, {}, {("metadata",), ("zarr_consolidated_format",)}),
    ],
    ids=[
        "v3-node",
        "v3-node-without-a-type",
        "v3-array",
        "v3-group",
        "v3-declaration",
        "v2-array",
        "v2-codec",
        "v2-group",
        "v2-listing",
    ],
)
def test_error_every_reader_names_the_key_that_is_missing(
    read: Callable[[object], Any], document: object, missing_at: set[Loc]
) -> None:
    """A required key that a document lacks is reported the same way by every reader: at the key, with a message that names it. The readers that check a document by hand build the problem where the annotation checker does."""
    missing = [found for found in read(document).problems if found.kind == "missing_key"]
    assert {found.loc for found in missing} == missing_at
    assert len(missing) == len(missing_at)
    for found in missing:
        assert found.message == f"missing required key {found.loc[-1]!r}"


@pytest.mark.parametrize(
    ("key", "member"),
    [
        ("acme.note", {"note": [float("nan")], "must_understand": True}),
        ("acme.mix", _mix({"name": "bytes"}, 1.5)),
    ],
    ids=["a-non-finite-number", "a-nested-declaration"],
)
def test_a_claimed_extension_field_without_a_problem_is_accepted(
    key: str, member: dict[str, object]
) -> None:
    """A claimed extension field is refined by the definition that claims it. A number of any value is JSON, and a declaration that the field holds is read where it sits, so neither is a problem and the field is accepted."""
    reading = read_array_metadata_v3(_array(**{key: member}), context=_NOTE_CONTEXT)
    assert reading.problems == ()
    assert isinstance(reading.extra_fields[key], AcceptedDeclaration)


def test_error_a_configuration_refuses_a_declaration_in_it_that_is_not_json() -> None:
    # Without a context, as with one: the declaration is not JSON, and that is
    # reported where it is not.
    definition = ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix)
    configuration, problems = definition.read_configuration(
        _mix({"name": "bytes", "configuration": {"endian": b"little"}}, 1.5)
    )
    assert configuration is None
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("codec", "configuration", "endian"), "invalid_type")
    ]


@pytest.mark.parametrize(
    "declaration",
    ["uint8", {"name": "uint8"}, "r16", {"name": "r16"}],
    ids=["name", "object", "carried-name", "carried-object"],
)
def test_a_declaration_without_a_configuration_reads_up_to_the_last_level(
    declaration: object,
) -> None:
    # The empty configuration such a declaration has is not in the input,
    # so it is not counted as a level below it.
    resolved, problems = resolve(
        declaration, DataTypeDefinition, CORE_CONTEXT, ("x",) * (JSON_DEPTH - 1)
    )
    assert problems == ()
    assert isinstance(resolved, AcceptedDeclaration)


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"foo": math.nan}, [(("foo",), "unknown_key")]),
        (
            {"foo": b"a", "bar": {1}},
            [
                (("foo",), "unknown_key"),
                (("foo",), "invalid_type"),
                (("bar",), "unknown_key"),
                (("bar",), "invalid_type"),
            ],
        ),
        ({"foo": _deep(JSON_DEPTH - 2)}, [(("foo",), "unknown_key")]),
        ({"kind": math.inf}, [(("kind",), "invalid_type")]),
        # What is not JSON does not keep either reader from reporting every
        # other problem.
        (
            {"kind": "x", "foo": b"a"},
            [(("foo",), "unknown_key"), (("foo",), "invalid_type"), (("kind",), "invalid_value")],
        ),
        ({"foo": {1: 2}}, [(("foo",), "unknown_key"), (("foo",), "invalid_type")]),
        (
            {"foo": _deep(JSON_DEPTH - 1)},
            [(("foo",), "unknown_key"), (("foo", 0), "invalid_value")],
        ),
    ],
    ids=[
        "a-number-that-is-not-finite",
        "two-keys",
        "deepest",
        "kind-a-number",
        "not-json-beside-a-wrong-value",
        "non-string-key",
        "past-the-levels",
    ],
)
def test_error_a_consolidated_envelope_refines_a_member_it_leaves_out(
    extra: dict[str, object], expected: list[tuple[Loc, str]]
) -> None:
    # Read alone or in its group, the envelope reports the same problems,
    # in the same order, and counts depth from the root of the group. A
    # problem past the levels is compared by where it starts.
    array = json.loads(json.dumps(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json()))
    envelope = {"kind": "inline", "must_understand": False, "metadata": {"x": array}, **extra}
    group = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": envelope,
    }
    alone = read_consolidated_metadata_v3(envelope).problems
    in_group = read_group_metadata_v3(group).problems
    assert [(problem.loc[:2], problem.kind) for problem in alone] == expected
    assert [(problem.loc[:3], problem.kind) for problem in in_group] == [
        (("consolidated_metadata", *loc), kind) for loc, kind in expected
    ]


def test_error_a_consolidated_envelope_counts_depth_from_the_group() -> None:
    # The envelope is a group's member, so a member it leaves out reaches
    # the last level one list sooner than it would at the root.
    array = json.loads(json.dumps(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json()))
    envelope = {
        "kind": "inline",
        "must_understand": False,
        "metadata": {"x": array},
        "foo": _deep(JSON_DEPTH - 1),
    }
    problems = read_consolidated_metadata_v3(envelope).problems
    assert [(problem.loc[:1], problem.kind) for problem in problems] == [
        (("foo",), "unknown_key"),
        (("foo",), "invalid_value"),
    ]
    assert len(problems[1].loc) == JSON_DEPTH - 1


@pytest.mark.parametrize("levels", [JSON_DEPTH - 2, JSON_DEPTH - 1], ids=["one-past", "two-past"])
def test_error_a_declaration_counts_depth_from_the_root_under_an_envelope_member(
    levels: int,
) -> None:
    # A member the envelope does not declare is refined where it sits, from
    # the root of the document, so what is nested too deep under it is
    # reported, and the declaration is refused.
    doc = _array(codecs=[{"name": "bytes", "x": _deep(levels)}])
    reading = read_array_metadata_v3(doc)
    assert [(problem.loc[:4], problem.kind) for problem in reading.problems] == [
        (("codecs", 0, "x"), "unknown_key"),
        (("codecs", 0, "x", 0), "invalid_value"),
    ]


def test_error_a_configuration_with_a_nested_declaration_too_deep_is_refused() -> None:
    # Without a context, a nested declaration that is not JSON refuses the
    # configuration that holds it, with every reason.
    definition = ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix)
    configuration, problems = definition.read_configuration(
        _mix({"name": "bytes", "x": _deep(JSON_DEPTH - 1)}, 1.5)
    )
    assert configuration is None
    assert [(problem.loc[:3], problem.kind) for problem in problems] == [
        (("codec", "x"), "unknown_key"),
        (("codec", "x", 0), "invalid_value"),
    ]


def test_error_a_codec_holding_a_codec_that_is_not_json_is_refused() -> None:
    # The inner codec's problem is its own, and the codec that holds it is
    # refused too, so that an accepted codec always writes JSON.
    sharding = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2],
            "codecs": [{"name": "bytes", "configuration": {"endian": b"little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        },
    }
    resolved, problems = resolve(sharding, CodecDefinition, CORE_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("configuration", "codecs", 0, "configuration", "endian"), "invalid_type")
    ]


GZIP_99 = {"name": "gzip", "configuration": {"level": 99}}
TWO_LENGTHS = {"name": "regular", "configuration": {"chunk_shape": [2, 2]}}
GROUP = {"zarr_format": 3, "node_type": "group"}
REFINED = {"shape": (4,), "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (4,)}}}
"""The members of `_array()` that hold an array, as a read refines them: each array a tuple."""
POINTS = [("data_type",), ("chunk_grid",), ("codecs", 0), ("chunk_key_encoding",)]


def _without(key: str) -> dict[Any, Any]:
    return {name: value for name, value in _array().items() if name != key}


@pytest.mark.parametrize(
    ("doc", "shape", "document", "extension_fields", "declarations"),
    [
        (
            _array(),
            ZarrV3ArrayMetadataJSON,
            {**_array(), **REFINED, "codecs": (_array()["codecs"][0],)},
            {},
            POINTS,
        ),
        # A member the TypedDict does not declare is passed on as written,
        # and is not in the typed document. A declaration with a problem in
        # its configuration, or with a name nothing claims, is still a
        # declaration: a context's reading of it reports what is wrong.
        (
            _array(
                codecs=["bytes", GZIP_99, "acme.codec"],
                attributes={"a": [1]},
                dimension_names=["x"],
                **{"acme.note": [1]},
            ),
            ZarrV3ArrayMetadataJSON,
            {
                **_array(),
                **REFINED,
                "codecs": ("bytes", GZIP_99, "acme.codec"),
                "attributes": {"a": (1,)},
                "dimension_names": ("x",),
            },
            {"acme.note": [1]},
            [*POINTS[:3], ("codecs", 1), ("codecs", 2), POINTS[3]],
        ),
        (GROUP, ZarrV3GroupMetadataJSON, GROUP, {}, []),
        (
            {**GROUP, "attributes": {"a": 1}, "consolidated_metadata": None},
            ZarrV3GroupMetadataJSON,
            {**GROUP, "attributes": {"a": 1}},
            {"consolidated_metadata": None},
            [],
        ),
    ],
    ids=["an-array", "an-array-with-an-extension-field", "a-group", "a-group-with-members"],
)
def test_typed_document_holds_a_document_as_its_typeddict(
    doc: dict[Any, Any],
    shape: type,
    document: dict[str, object],
    extension_fields: dict[str, object],
    declarations: list[Loc],
) -> None:
    """A document in which each member has its type is held as its TypedDict: each declared member, refined. Each member the TypedDict does not declare is passed on as written, and each declaration is passed on at its location."""
    typed = typed_document(doc, shape)
    assert typed.problems == ()
    assert typed.document == document
    assert typed.extension_fields == extension_fields
    assert [declaration.loc for declaration in typed.declarations] == declarations


@pytest.mark.parametrize(
    ("doc", "problems", "declarations"),
    [
        (_array(shape="x"), [(("shape",), "invalid_type")], POINTS),
        (_array(shape=[-1]), [(("shape", 0), "invalid_value")], POINTS),
        (_without("fill_value"), [(("fill_value",), "missing_key")], POINTS),
        (_array(dimension_names=5), [(("dimension_names",), "invalid_type")], POINTS),
        # The declarations a member holds are passed on only when the
        # member has its type.
        (_array(codecs=[]), [(("codecs",), "invalid_value")], [POINTS[0], POINTS[1], POINTS[3]]),
    ],
    ids=[
        "a-shape-that-is-not-an-array",
        "a-negative-length",
        "no-fill-value",
        "names-that-are-not-an-array",
        "no-codecs",
    ],
)
def test_error_typed_document_holds_no_document_when_a_member_has_not_its_type(
    doc: dict[Any, Any], problems: list[tuple[Loc, str]], declarations: list[Loc]
) -> None:
    """A member that is missing, or is not what its annotation says, is a problem, and the result holds no typed document. The declarations of the other members are still passed on, so each is read on its own."""
    typed = typed_document(doc, ZarrV3ArrayMetadataJSON)
    assert typed.document is None
    assert [(problem.loc, problem.kind) for problem in typed.problems] == problems
    assert [declaration.loc for declaration in typed.declarations] == declarations


@pytest.mark.parametrize(
    "member",
    [
        {"data_type": math.nan},
        {"data_type": 5},
        {"data_type": {"configuration": {}}},
        {"data_type": {"name": "uint8", "configuration": 5}},
        {"codecs": ["bytes", {"configuration": {}}]},
        {"codecs": ["bytes", {"name": "gzip", "configuration": {"level": b"5"}}]},
    ],
    ids=[
        "a-number-that-is-not-finite",
        "a-number",
        "no-name",
        "a-configuration-that-is-not-an-object",
        "a-codec-with-no-name",
        "a-codec-that-is-not-json",
    ],
)
def test_error_typed_document_holds_no_document_when_a_declaration_is_not_one(
    member: dict[str, object],
) -> None:
    """A member that holds something that is not a declaration (it is not JSON, has no name, or has a configuration that is not an object) leaves no typed document. Typing reports no problem for it: the context that reads the declaration does."""
    typed = typed_document(_array(**member), ZarrV3ArrayMetadataJSON)
    assert typed.document is None
    assert typed.problems == ()
    assert len(read_array_metadata_v3(_array(**member)).problems) == 1


TRANSPOSE_TWO = {"name": "transpose", "configuration": {"order": [1, 0]}}
"""A transpose of two axes: `_array()` has one."""
SHARD_OF_TWO = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": [2, 2],
        "codecs": [{"name": "transpose", "configuration": {"order": [0]}}, "bytes"],
        "index_codecs": ["bytes"],
    },
}
"""A shard with two inner chunk lengths, which `_array()`'s one axis does not have, and an inner transpose of one axis, which the shard's two lengths do not have."""


NO_FILL_VALUE = (("fill_value",), "missing_key")
GRID_OF_TWO = (("chunk_grid", "configuration", "chunk_shape"), "invalid_value")
"""The problem of `TWO_LENGTHS` over `_array()`'s one dimension."""


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        # In each of these documents a member is missing, has not its type
        # or is not a declaration. Each also has a problem between two
        # other members, which is not reported until the first is fixed.
        (_array(shape="x", fill_value="high"), [(("shape",), "invalid_type")]),
        ({**_without("fill_value"), "chunk_grid": TWO_LENGTHS}, [NO_FILL_VALUE]),
        ({**_without("fill_value"), "dimension_names": ["x", "y"]}, [NO_FILL_VALUE]),
        ({**_without("fill_value"), "codecs": [TRANSPOSE_TWO, "bytes"]}, [NO_FILL_VALUE]),
        ({**_without("fill_value"), "codecs": ["bytes", "bytes"]}, [NO_FILL_VALUE]),
        (
            _array(dimension_names=5, chunk_grid=TWO_LENGTHS),
            [(("dimension_names",), "invalid_type")],
        ),
        (_array(data_type=math.nan, chunk_grid=TWO_LENGTHS), [(("data_type",), "invalid_type")]),
        (_array(data_type=5, dimension_names=["x", "y"]), [(("data_type",), "invalid_type")]),
        (
            _array(storage_transformers=[{"name": "acme.t", "configuration": 5}], fill_value="x"),
            [(("storage_transformers", 0, "configuration"), "invalid_type")],
        ),
        (
            {**_without("chunk_grid"), "dimension_names": ["x", "y"]},
            [(("chunk_grid",), "missing_key")],
        ),
        (
            _array(chunk_key_encoding=5, fill_value="high"),
            [(("chunk_key_encoding",), "invalid_type")],
        ),
        (
            _array(chunk_key_encoding={"configuration": {}}, codecs=["bytes", "bytes"]),
            [(("chunk_key_encoding", "name"), "missing_key")],
        ),
        # A declaration's own problem is a fact about that declaration, so
        # it is reported with every other problem of the document.
        (
            _array(shape="x", codecs=["bytes", GZIP_99]),
            [
                (("shape",), "invalid_type"),
                (("codecs", 1, "configuration", "level"), "invalid_value"),
            ],
        ),
        # A storage transformer with no problem is still in the reading.
        (
            _array(shape="x", storage_transformers=[{"name": "acme.t", "must_understand": False}]),
            [(("shape",), "invalid_type")],
        ),
        # In each of the documents below, the second problem is one that
        # only a check reading the member with the first problem finds.
        (_array(shape="x", chunk_grid=TWO_LENGTHS), [(("shape",), "invalid_type")]),
        (_array(shape="x", dimension_names=["x", "y"]), [(("shape",), "invalid_type")]),
        # The codecs are read as a pipeline from the grid's chunks over the
        # shape. Without them, their order is not checked, and a shard does
        # not check its inner codecs against the chunk lengths it writes.
        (_array(shape="x", codecs=["bytes", "bytes"]), [(("shape",), "invalid_type")]),
        (_array(shape=[-1], codecs=[SHARD_OF_TWO]), [(("shape", 0), "invalid_value")]),
        (_array(chunk_grid=5, codecs=["bytes", "bytes"]), [(("chunk_grid",), "invalid_type")]),
        # A member that holds something that is not a declaration.
        (_array(data_type=5, fill_value="high"), [(("data_type",), "invalid_type")]),
        (_array(data_type=math.nan, codecs=["bytes", "bytes"]), [(("data_type",), "invalid_type")]),
        # One codec that is not a declaration, first or last, is enough:
        # the order of these codecs is wrong, and is not checked.
        (
            _array(codecs=[{"name": "gzip", "configuration": 5}, "bytes"]),
            [(("codecs", 0, "configuration"), "invalid_type")],
        ),
        (
            _array(codecs=["bytes", {"name": "bytes", "configuration": 5}]),
            [(("codecs", 1, "configuration"), "invalid_type")],
        ),
    ],
    ids=[
        "a-shape-that-is-not-an-array-and-a-fill-value-of-no-type",
        "no-fill-value-and-a-grid-of-two-axes",
        "no-fill-value-and-two-names",
        "no-fill-value-and-a-transpose-of-two-axes",
        "no-fill-value-and-codecs-out-of-order",
        "names-that-are-not-an-array-and-a-grid-of-two-axes",
        "a-data-type-that-is-not-json-and-a-grid-of-two-axes",
        "a-data-type-that-is-a-number-and-two-names",
        "a-storage-transformer-that-is-not-a-declaration-and-a-fill-value-of-no-type",
        "no-chunk-grid-and-two-names",
        "a-chunk-key-encoding-that-is-a-number-and-a-fill-value-of-no-type",
        "a-chunk-key-encoding-with-no-name-and-codecs-out-of-order",
        "a-shape-that-is-not-an-array-beside-a-codec-with-a-problem",
        "a-shape-that-is-not-an-array-beside-a-storage-transformer",
        "a-shape-that-is-not-an-array-under-a-grid-of-two-axes",
        "a-shape-that-is-not-an-array-under-two-names",
        "a-shape-that-is-not-an-array-and-codecs-out-of-order",
        "a-negative-length-and-a-shard-of-two-axes",
        "a-grid-that-is-a-number-and-codecs-out-of-order",
        "a-data-type-that-is-a-number-and-a-fill-value-of-no-type",
        "a-data-type-that-is-not-json-and-codecs-out-of-order",
        "a-first-codec-that-is-not-a-declaration-and-codecs-out-of-order",
        "a-last-codec-that-is-not-a-declaration-and-two-array-to-bytes-codecs",
    ],
)
def test_error_no_check_between_members_runs_in_a_document_that_is_not_typed(
    doc: dict[Any, Any], expected: list[tuple[Loc, str]]
) -> None:
    """The checks between members run only on a typed document. A member that is missing, has not its type or holds something that is not a declaration is reported, and a problem between two other members is not. A problem inside a declaration is still reported. The codecs are not read as a pipeline, and each declaration that was read is still in the reading."""
    reading = read_array_metadata_v3(doc)
    assert reading.metadata is None
    assert [(problem.loc, problem.kind) for problem in reading.problems] == expected
    assert [stage.codec for stage in reading.pipeline] == [
        declaration for loc, declaration in reading.declarations() if loc[:-1] == ("codecs",)
    ]
    assert len(reading.pipeline) == len(doc["codecs"])
    assert all(stage.incoming is None and len(stage.inner) == 0 for stage in reading.pipeline)
    assert {loc for loc, _ in reading.declarations() if len(loc) <= 2} == {
        declaration.loc for declaration in typed_document(doc, ZarrV3ArrayMetadataJSON).declarations
    }


_FAULTS: dict[str, object] = {
    "dimension_names": ["x", "y"],
    "extra": b"x",
    "codecs": ["bytes", GZIP_99],
    "storage_transformers": [{"name": "acme.t", "must_understand": 5}],
    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "x"}},
    "chunk_grid": TWO_LENGTHS,
    "shape": [4],
    "data_type": {"name": "uint8", "configuration": {"x": 1}},
    "zarr_format": 3,
}
"""Members of a v3 array document, written last member first, each with a problem a context or a check finds."""


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        (
            {**_FAULTS, 3: 4, "attributes": 5, "other": {1: 2}},
            [
                (),
                ("node_type",),
                ("fill_value",),
                ("attributes",),
                ("extra",),
                ("other",),
                ("data_type", "configuration", "x"),
                ("chunk_key_encoding", "configuration", "separator"),
                ("codecs", 1, "configuration", "level"),
                ("storage_transformers", 0, "must_understand"),
            ],
        ),
        (
            {**_FAULTS, "fill_value": 300, "node_type": "array"},
            [
                ("extra",),
                ("data_type", "configuration", "x"),
                ("chunk_key_encoding", "configuration", "separator"),
                ("codecs", 1, "configuration", "level"),
                ("storage_transformers", 0, "must_understand"),
                ("chunk_grid", "configuration", "chunk_shape"),
                ("fill_value",),
                ("dimension_names",),
            ],
        ),
    ],
    ids=["a-document-that-is-not-typed", "a-typed-document"],
)
def test_error_problems_come_by_type_then_by_declaration_then_by_check(
    doc: dict[Any, Any], expected: list[Loc]
) -> None:
    """The problems of a v3 array document come in a fixed order, in any order it writes its members in: a key that is not a string; then each member's type, a missing member's included, in the order the TypedDict declares the members; then each member the TypedDict does not declare, in the order the document writes them; then the declarations each member holds, in the order the TypedDict declares the members; then each check of a member against the members it depends on, in the order the table of checks in `docs/validation-rules.md` lists them."""
    assert [problem.loc for problem in read_array_metadata_v3(doc).problems] == expected


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ({}, [GRID_OF_TWO]),
        (
            {"codecs": ["bytes", GZIP_99]},
            [(("codecs", 1, "configuration", "level"), "invalid_value"), GRID_OF_TWO],
        ),
        ({"data_type": "BAD NAME"}, [(("data_type",), "invalid_value"), GRID_OF_TWO]),
        (
            {"chunk_key_encoding": {"name": "default", "must_understand": 5}},
            [(("chunk_key_encoding", "must_understand"), "invalid_type"), GRID_OF_TWO],
        ),
        (
            {"codecs": [{"name": "bytes", "configuration": {"endian": "little"}, "x": 1}]},
            [(("codecs", 0, "x"), "unknown_key"), GRID_OF_TWO],
        ),
        ({"acme.x": b"x"}, [(("acme.x",), "invalid_type"), GRID_OF_TWO]),
    ],
    ids=[
        "alone",
        "a-codec-with-a-problem",
        "a-data-type-with-a-bad-name",
        "a-must-understand-that-is-not-a-boolean",
        "a-key-the-envelope-does-not-declare",
        "an-extra-field-that-is-not-json",
    ],
)
def test_error_a_declaration_with_a_problem_is_still_compared(
    member: dict[str, object], expected: list[tuple[Loc, str]]
) -> None:
    """A declaration with a problem of its own, whether or not the context refuses it for the problem, is still a declaration, so the checks that read it run: here the reader finds two lengths in a grid over one dimension, and reads the codecs as a pipeline. The problem of the declaration comes before the problem the check finds, after any in a member the spec does not define."""
    reading = read_array_metadata_v3(_array(chunk_grid=TWO_LENGTHS, **member))
    assert [(problem.loc, problem.kind) for problem in reading.problems] == expected
    first = reading.pipeline[0].incoming
    assert first is not None
    assert first.data_type is reading.data_type
