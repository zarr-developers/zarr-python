"""Typing a v2 node document by its TypedDict before a context reads it, with `typed_document`."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest

from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition import AcceptedDeclaration, RefusedDeclaration, UnclaimedDeclaration
from zarr_metadata.definition._definition import typed_document
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    read_array_metadata_v2,
    read_group_metadata_v2,
)
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.group import ZarrV2GroupMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata._typed_json import Loc


def _array(**members: object) -> dict[object, object]:
    """A v2 array document of one dimension, as `json.loads` gives it, with `members` set."""
    doc = json.loads(json.dumps(ZarrV2ArrayMetadata.create_default(shape=(4,)).to_json()))
    return {**doc, **members}


def _without(key: str) -> dict[object, object]:
    doc = _array()
    del doc[key]
    return doc


ZLIB = {"id": "zlib", "level": 1}
DELTA = {"id": "delta", "dtype": "<i4"}
ZLIB_99 = {"id": "zlib", "level": 99}
"""A codec with a problem of its own: a level out of range."""
RECORDS = [["a", "<f4"], ["b", "|u1", [2]]]
GROUP: dict[object, object] = {"zarr_format": 2}


@pytest.mark.parametrize(
    ("doc", "shape", "document", "extension_fields", "declarations"),
    [
        (
            _array(),
            ZarrV2ArrayMetadataJSON,
            {**_array(), "shape": (4,), "chunks": (4,)},
            {},
            [("dtype",)],
        ),
        (
            _array(compressor=ZLIB, filters=[DELTA, {"id": "acme"}], dtype="<i4"),
            ZarrV2ArrayMetadataJSON,
            {
                **_array(compressor=ZLIB, filters=(DELTA, {"id": "acme"}), dtype="<i4"),
                "shape": (4,),
                "chunks": (4,),
            },
            {},
            [("dtype",), ("compressor",), ("filters", 0), ("filters", 1)],
        ),
        (
            _array(dtype=RECORDS, fill_value=None, filters=[], attributes={"a": [1]}, extra=b"x"),
            ZarrV2ArrayMetadataJSON,
            {
                **_array(fill_value=None, filters=(), attributes={"a": (1,)}),
                "dtype": (("a", "<f4"), ("b", "|u1", (2,))),
                "shape": (4,),
                "chunks": (4,),
            },
            {"extra": b"x"},
            [("dtype",)],
        ),
        (GROUP, ZarrV2GroupMetadataJSON, GROUP, {}, []),
        (
            {**GROUP, "attributes": {"a": [1]}},
            ZarrV2GroupMetadataJSON,
            {**GROUP, "attributes": {"a": (1,)}},
            {},
            [],
        ),
    ],
    ids=[
        "an-array",
        "an-array-with-codecs",
        "an-array-with-a-struct-and-other-members",
        "a-group",
        "a-group-with-attributes",
    ],
)
def test_typed_document_holds_a_v2_document_as_its_typeddict(
    doc: dict[object, object],
    shape: type,
    document: dict[str, object],
    extension_fields: dict[str, object],
    declarations: list[Loc],
) -> None:
    """A v2 document in which each member has its type is held as its TypedDict: each declared member, refined. Its `dtype`, its `compressor` and each of its `filters` are passed on as declarations, at their locations: a struct's record types are inside the `dtype`, and a `compressor` or `filters` of `null` holds none. A member the open array TypedDict does not declare is passed on as written."""
    typed = typed_document(doc, shape)
    assert typed.problems == ()
    assert typed.document == document
    assert typed.members == document
    assert typed.extension_fields == extension_fields
    assert [declaration.loc for declaration in typed.declarations] == declarations


@pytest.mark.parametrize(
    ("doc", "problems", "declarations"),
    [
        (_array(shape="x"), [(("shape",), "invalid_type")], [("dtype",)]),
        (
            _array(chunks=[-1, True]),
            [(("chunks", 0), "invalid_value"), (("chunks", 1), "invalid_type")],
            [("dtype",)],
        ),
        (_without("fill_value"), [(("fill_value",), "missing_key")], [("dtype",)]),
        (_array(order="Q"), [(("order",), "invalid_value")], [("dtype",)]),
        (_array(zarr_format=3), [(("zarr_format",), "invalid_value")], [("dtype",)]),
        (
            _array(dimension_separator="-"),
            [(("dimension_separator",), "invalid_value")],
            [("dtype",)],
        ),
        (_array(attributes=5), [(("attributes",), "invalid_type")], [("dtype",)]),
        # The declarations a member holds are passed on only when the
        # member has its type: a codec, or a list of them, or `null`.
        (
            _array(compressor="zlib", filters=[DELTA]),
            [(("compressor",), "invalid_type")],
            [("dtype",), ("filters", 0)],
        ),
        (
            _array(compressor=ZLIB, filters=DELTA),
            [(("filters",), "invalid_type")],
            [("dtype",), ("compressor",)],
        ),
        (_without("dtype"), [(("dtype",), "missing_key")], []),
    ],
    ids=[
        "a-shape-that-is-not-an-array",
        "chunk-lengths-that-are-not-lengths",
        "no-fill-value",
        "an-order-that-is-not-one",
        "another-format",
        "a-separator-that-is-not-one",
        "attributes-that-are-not-an-object",
        "a-compressor-that-is-a-string",
        "filters-that-are-an-object",
        "no-dtype",
    ],
)
def test_error_typed_document_holds_no_v2_array_when_a_member_has_not_its_type(
    doc: dict[object, object], problems: list[tuple[Loc, str]], declarations: list[Loc]
) -> None:
    """A member of a v2 array document that is missing, or is not what its annotation says, is a problem, and the result holds no typed document. The declarations of the other members are still passed on, so each is read on its own, and so is each member that has its type."""
    typed = typed_document(doc, ZarrV2ArrayMetadataJSON)
    assert typed.document is None
    assert [(problem.loc, problem.kind) for problem in typed.problems] == problems
    assert [declaration.loc for declaration in typed.declarations] == declarations
    wrong = {problem.loc[0] for problem in typed.problems}
    assert set(typed.members) == set(doc) - wrong


@pytest.mark.parametrize(
    ("doc", "problems"),
    [
        ({}, [(("zarr_format",), "missing_key")]),
        ({"zarr_format": 3}, [(("zarr_format",), "invalid_value")]),
        ({**GROUP, "attributes": [1]}, [(("attributes",), "invalid_type")]),
        ({**GROUP, "attributes": {1: 2}}, [(("attributes",), "invalid_type")]),
        ({**GROUP, "shape": [4]}, [(("shape",), "unknown_key")]),
        ({**GROUP, 1: 2}, [((), "invalid_type")]),
    ],
    ids=[
        "no-format",
        "another-format",
        "attributes-that-are-an-array",
        "an-attribute-key-that-is-not-a-string",
        "a-member-the-spec-forbids",
        "a-key-that-is-not-a-string",
    ],
)
def test_error_typed_document_holds_no_v2_group_when_a_member_has_not_its_type(
    doc: dict[object, object], problems: list[tuple[Loc, str]]
) -> None:
    """A member of a v2 group document that is missing, is not what its annotation says, or is not one the closed TypedDict declares is a problem, and the result holds no typed document. The group reader reports the same problems."""
    typed = typed_document(doc, ZarrV2GroupMetadataJSON)
    assert typed.document is None
    assert typed.extension_fields == {}
    assert [(problem.loc, problem.kind) for problem in typed.problems] == problems
    reading = read_group_metadata_v2(doc)
    assert reading.metadata is None
    assert [(problem.loc, problem.kind) for problem in reading.problems] == problems


@pytest.mark.parametrize(
    "member",
    [
        {"dtype": 5},
        {"dtype": "struct"},
        {"dtype": [["a", b"<f4"]]},
        {"compressor": {"level": 1}},
        {"compressor": {"id": 5}},
        {"compressor": {"id": "zlib", "level": b"1"}},
        {"filters": [DELTA, 5]},
        {"filters": [{}]},
    ],
    ids=[
        "a-dtype-that-is-a-number",
        "a-dtype-named-struct",
        "a-dtype-that-is-not-json",
        "a-compressor-with-no-id",
        "a-compressor-whose-id-is-a-number",
        "a-compressor-that-is-not-json",
        "a-filter-that-is-a-number",
        "a-filter-with-no-id",
    ],
)
def test_error_typed_document_holds_no_v2_array_when_a_declaration_is_not_one(
    member: dict[str, object],
) -> None:
    """A member that holds something that is not a declaration (it is not JSON, is not a typestr or a list of records, or is not an object with a string `id`) leaves no typed document. Typing reports no problem for it. The context that reads the declaration reports the problem."""
    typed = typed_document(_array(**member), ZarrV2ArrayMetadataJSON)
    assert typed.document is None
    assert typed.problems == ()
    reading = read_array_metadata_v2(_array(**member))
    assert len(reading.problems) == 1
    (key,) = member
    assert reading.problems[0].loc[0] == key


@pytest.mark.parametrize(
    ("member", "own"),
    [
        ({}, []),
        ({"compressor": ZLIB_99}, [(("compressor", "level"), "invalid_value")]),
        ({"filters": [{"id": "delta"}]}, [(("filters", 0, "dtype"), "missing_key")]),
        (
            {"compressor": {"id": "zlib", "level": 1, "x": 1}},
            [(("compressor", "x"), "unknown_key")],
        ),
        ({"extra": b"x"}, [(("extra",), "invalid_type")]),
        ({"compressor": {"id": "acme"}}, []),
    ],
    ids=[
        "alone",
        "a-compressor-with-a-problem",
        "a-filter-with-a-problem",
        "a-key-the-codec-does-not-declare",
        "a-member-the-spec-does-not-define-that-is-not-json",
        "a-compressor-nothing-claims",
    ],
)
def test_error_members_are_compared_in_a_typed_v2_document(
    member: dict[str, object], own: list[tuple[Loc, str]]
) -> None:
    """In a v2 document in which each member is present and has its type, the reader compares the members: here it finds two chunk lengths for an array of one dimension, and then a fill value that the dtype does not hold. A problem inside a codec, or in a member the spec does not define, is reported first and does not stop that."""
    reading = read_array_metadata_v2(_array(chunks=[2, 2], fill_value=300, **member))
    assert [(problem.loc, problem.kind) for problem in reading.problems] == [
        *own,
        (("chunks",), "invalid_value"),
        (("fill_value",), "invalid_value"),
    ]


def test_a_fill_value_is_not_checked_against_a_dtype_nothing_claims() -> None:
    """A dtype that nothing in the context claims says nothing about the fill value, so the comparison finds nothing, and the document is valid."""
    unclaimed = read_array_metadata_v2(_array(dtype="<x4", fill_value="anything"))
    assert unclaimed.problems == ()
    assert isinstance(unclaimed.dtype, UnclaimedDeclaration)
    assert unclaimed.metadata is not None


def test_error_a_fill_value_is_not_checked_against_a_dtype_the_context_refuses() -> None:
    """A dtype that the context refuses says nothing about the fill value, so the comparison finds nothing. The document is typed, and the dtype's own problem is the only one."""
    refused = read_array_metadata_v2(_array(dtype="<f3", fill_value="anything"))
    assert [(problem.loc, problem.kind) for problem in refused.problems] == [
        (("dtype",), "invalid_value")
    ]
    assert isinstance(refused.dtype, RefusedDeclaration)


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        # Each of these documents has a second problem that only comparing
        # two members finds: a fill value the dtype does not hold, or two
        # chunk lengths for one dimension.
        (_array(shape="x", fill_value=300), [(("shape",), "invalid_type")]),
        (_array(shape=[-1], fill_value="high"), [(("shape", 0), "invalid_value")]),
        (_array(order="Q", chunks=[2, 2]), [(("order",), "invalid_value")]),
        ({**_without("order"), "fill_value": 300}, [(("order",), "missing_key")]),
        ({**_without("compressor"), "chunks": [2, 2]}, [(("compressor",), "missing_key")]),
        (_array(zarr_format=3, fill_value=300), [(("zarr_format",), "invalid_value")]),
        (_array(attributes=5, chunks=[2, 2]), [(("attributes",), "invalid_type")]),
        (_array(filters=5, fill_value=300), [(("filters",), "invalid_type")]),
        # A member that holds something that is not a declaration.
        (_array(compressor={"level": 1}, fill_value=300), [(("compressor", "id"), "missing_key")]),
        (_array(filters=[5], chunks=[2, 2]), [(("filters", 0), "invalid_type")]),
        (_array(dtype=5, chunks=[2, 2]), [(("dtype",), "invalid_type")]),
        # A declaration's own problem is reported whether or not the members
        # are compared.
        (
            _array(shape="x", compressor=ZLIB_99, fill_value=300),
            [(("shape",), "invalid_type"), (("compressor", "level"), "invalid_value")],
        ),
    ],
    ids=[
        "a-shape-that-is-not-an-array",
        "a-negative-length",
        "an-order-that-is-not-one",
        "no-order",
        "no-compressor",
        "another-format",
        "attributes-that-are-not-an-object",
        "filters-that-are-a-number",
        "a-compressor-with-no-id",
        "a-filter-that-is-a-number",
        "a-dtype-that-is-a-number",
        "beside-a-codec-with-a-problem",
    ],
)
def test_error_members_are_not_compared_in_a_v2_document_that_is_not_typed(
    doc: dict[object, object], expected: list[tuple[Loc, str]]
) -> None:
    """In a v2 document with a member that is missing, has not its type, or holds something that is not a declaration, the reader reports that, and each declaration's own problems, and does not compare one member with another. Each declaration is still in the reading."""
    reading = read_array_metadata_v2(doc)
    assert reading.metadata is None
    assert [(problem.loc, problem.kind) for problem in reading.problems] == expected
    assert {loc for loc, _ in reading.declarations() if len(loc) <= 2} == {
        declaration.loc for declaration in typed_document(doc, ZarrV2ArrayMetadataJSON).declarations
    }


def _kinds(value: object) -> object:
    """`value`, the `compressor` or `filters` of a reading, with each declaration replaced by its type."""
    if value is None or value is UNSET:
        return value
    if isinstance(value, tuple):
        return tuple(type(entry) for entry in cast("tuple[object, ...]", value))
    return type(value)


@pytest.mark.parametrize(
    ("doc", "compressor", "filters"),
    [
        (_array(order="Q", compressor=None, filters=None), None, None),
        ({**_without("compressor"), "order": "Q", "filters": []}, UNSET, ()),
        ({**_without("filters"), "compressor": "zlib"}, UNSET, UNSET),
        (_array(order="Q", compressor=ZLIB, filters=5), AcceptedDeclaration, UNSET),
        (
            _array(order="Q", compressor={"id": 5}, filters=[DELTA, 5]),
            RefusedDeclaration,
            (AcceptedDeclaration, RefusedDeclaration),
        ),
    ],
    ids=[
        "both-null",
        "no-compressor-and-no-filters-in-the-list",
        "a-compressor-that-is-a-string-and-no-filters",
        "filters-that-are-a-number",
        "codecs-that-are-not-codecs",
    ],
)
def test_error_a_reading_shows_the_codecs_of_a_v2_document_that_is_not_typed(
    doc: dict[object, object], compressor: object, filters: object
) -> None:
    """The reading of a document with a problem still tells a `compressor` or `filters` written as `null` (None) from one the document does not have, or a `compressor` that is neither an object nor `null`, or `filters` that are neither an array nor `null` (`UNSET`). It holds each codec that was read. That includes a codec the context refused, and an empty list of filters."""
    reading = read_array_metadata_v2(doc)
    assert reading.metadata is None
    assert (_kinds(reading.compressor), _kinds(reading.filters)) == (compressor, filters)


_OUT_OF_ORDER: dict[object, object] = {
    "filters": [ZLIB_99, {"id": "delta"}],
    "order": "Q",
    "extra": b"x",
    "compressor": ZLIB_99,
    "dtype": "<f3",
    "chunks": "x",
    "shape": [-1],
    "zarr_format": 2,
    1: 2,
}
"""A v2 array document that writes its members in another order than its TypedDict declares them. It has a key that is not a string and no `fill_value`, and each other member has a problem."""


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        (
            _OUT_OF_ORDER,
            [
                (),
                ("shape", 0),
                ("chunks",),
                ("fill_value",),
                ("order",),
                ("extra",),
                ("filters", 0, "level"),
                ("filters", 1, "dtype"),
                ("compressor", "level"),
                ("dtype",),
            ],
        ),
        (
            {
                "filters": [ZLIB_99, {"id": "delta"}],
                "order": "C",
                "extra": b"x",
                "compressor": ZLIB_99,
                "dtype": "|u1",
                "chunks": [2, 2],
                "shape": [4],
                "zarr_format": 2,
                "fill_value": 300,
            },
            [
                ("extra",),
                ("filters", 0, "level"),
                ("filters", 1, "dtype"),
                ("compressor", "level"),
                ("chunks",),
                ("fill_value",),
            ],
        ),
    ],
    ids=["a-document-that-is-not-typed", "a-typed-document"],
)
def test_error_problems_come_by_member_then_by_declaration_then_between_members(
    doc: dict[object, object], expected: list[Loc]
) -> None:
    """The problems of a v2 array document come in a fixed order: a key that is not a string; then each member's own, a missing member's included, in the order the TypedDict declares the members; then each member the TypedDict does not declare; then each declaration's, in the order the document writes them, the entries of `filters` in their order; then, in a typed document, those between two members, `chunks` before the fill value."""
    assert [problem.loc for problem in read_array_metadata_v2(doc).problems] == expected


def test_error_a_member_the_v2_array_document_does_not_declare_must_be_json() -> None:
    """A v2 array document is open, so a member the spec does not define is not a problem for being there, but it must be JSON: each one that is not is reported where it sits."""
    doc = _array(extra={"a": [1, b"x"]}, other={1: 2}, kept=[1])
    reading = read_array_metadata_v2(doc)
    assert [(problem.loc, problem.kind) for problem in reading.problems] == [
        (("extra", "a", 1), "invalid_type"),
        (("other",), "invalid_type"),
    ]


def test_a_member_the_v2_array_document_does_not_declare_is_kept_where_it_is_written() -> None:
    """A v2 array document is open, so a model keeps each member the spec does not define, refined, and writes every member in the order the document has them: one written first, one between two members the spec defines, and one written last."""
    members = list(_array().items())
    doc = {"first": {"a": [1]}, **dict(members[:3]), "between": [1], **dict(members[3:]), "last": 1}
    model = ZarrV2ArrayMetadata(doc)
    assert dict(model.extra_fields) == {"first": {"a": (1,)}, "between": (1,), "last": 1}
    assert list(model.to_json()) == list(doc)
    assert json.loads(json.dumps(model.to_json())) == doc
