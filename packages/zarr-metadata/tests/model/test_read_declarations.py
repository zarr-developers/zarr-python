"""Tests for `read_declarations`, which reads the declarations of a typed v2 or v3 document."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from zarr_metadata import UNSET
from zarr_metadata.definition import AcceptedDeclaration, RefusedDeclaration
from zarr_metadata.definition._definition import declaring_members, typed_document
from zarr_metadata.model._array_v2 import ArrayDeclarationsV2
from zarr_metadata.model._array_v3 import ArrayDeclarationsV3
from zarr_metadata.model._shared import read_declarations
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v3 import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata._typed_json import Loc

V3: dict[object, object] = {
    "storage_transformers": [],
    "codecs": ["bytes", {"name": "gzip", "configuration": {"level": 99}}],
    "fill_value": 0,
    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "x"}},
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
    "data_type": "uint8",
    "shape": [4],
    "node_type": "array",
    "zarr_format": 3,
}
"""A v3 array document that writes its members last member first, with a problem in two declarations."""

V2: dict[object, object] = {
    "filters": [],
    "order": "C",
    "fill_value": 0,
    "compressor": None,
    "dtype": "|u1",
    "chunks": [2],
    "shape": [4],
    "zarr_format": 2,
}
"""A v2 array document that writes its members last member first."""


@pytest.mark.parametrize(
    ("doc", "at", "members", "problems"),
    [
        (
            V3,
            (),
            ["data_type", "chunk_grid", "chunk_key_encoding", "codecs", "storage_transformers"],
            [
                ("chunk_key_encoding", "configuration", "separator"),
                ("codecs", 1, "configuration", "level"),
            ],
        ),
        (
            V3,
            ("metadata", "a"),
            ["data_type", "chunk_grid", "chunk_key_encoding", "codecs", "storage_transformers"],
            [
                ("chunk_key_encoding", "configuration", "separator"),
                ("codecs", 1, "configuration", "level"),
            ],
        ),
        (
            {key: value for key, value in V3.items() if key != "chunk_grid"} | {"codecs": 5},
            (),
            ["data_type", "chunk_key_encoding", "storage_transformers"],
            [("chunk_key_encoding", "configuration", "separator")],
        ),
        (
            {**V3, "data_type": 5},
            (),
            ["data_type", "chunk_grid", "chunk_key_encoding", "codecs", "storage_transformers"],
            [
                ("data_type",),
                ("chunk_key_encoding", "configuration", "separator"),
                ("codecs", 1, "configuration", "level"),
            ],
        ),
    ],
    ids=[
        "every-member",
        "under-a-location",
        "a-missing-member-and-a-mistyped-member",
        "a-member-that-is-not-a-declaration",
    ],
)
def test_read_declarations_reads_each_typed_member_in_the_order_the_typeddict_declares(
    doc: dict[object, object], at: Loc, members: list[str], problems: list[Loc]
) -> None:
    """Each member that holds declarations and has its type is read, in the order the TypedDict declares the members and in any order the document writes them. A member that is missing or has not its type has no key. A member that holds something that is not a declaration is read, as a refused declaration. The problems are located in the document, wherever `at` places the document in the input."""
    typed = typed_document(doc, ZarrV3ArrayMetadataJSON, at)
    declared, found = read_declarations(
        typed, ZarrV3ArrayMetadataJSON, ArrayDeclarationsV3, CORE_AND_EXTENSIONS_CONTEXT, at
    )
    assert list(declared) == members
    assert [problem.loc for problem in found] == problems
    if "codecs" in declared:
        assert [type(codec) for codec in declared["codecs"]] == [
            AcceptedDeclaration,
            RefusedDeclaration,
        ]
    assert declared.get("storage_transformers") == ()
    assert isinstance(declared.get("data_type"), AcceptedDeclaration) is (doc["data_type"] != 5)


@pytest.mark.parametrize(
    ("changes", "compressor", "filters"),
    [
        ({}, None, ()),
        ({"filters": None}, None, None),
        ({"compressor": {"id": "zlib", "level": 1}, "filters": [{"id": "zlib", "level": 1}]}, 1, 1),
    ],
    ids=["null-and-an-empty-list", "null-and-null", "a-codec-and-a-list-of-one"],
)
def test_read_declarations_reads_a_v2_null_as_none_and_a_list_as_a_tuple(
    changes: dict[object, object], compressor: object, filters: object
) -> None:
    """A v2 `compressor` or `filters` that is `null` is read as None. An empty `filters` is read as an empty tuple. A codec is read as a declaration, and a list of codecs as a tuple of declarations."""
    typed = typed_document({**V2, **changes}, ZarrV2ArrayMetadataJSON)
    declared, found = read_declarations(
        typed, ZarrV2ArrayMetadataJSON, ArrayDeclarationsV2, CORE_V2_CONTEXT
    )
    assert found == []
    assert list(declared) == ["dtype", "compressor", "filters"]
    assert isinstance(declared.get("dtype"), AcceptedDeclaration)
    held = declared.get("compressor")
    assert held is None if compressor is None else isinstance(held, AcceptedDeclaration)
    listed = declared.get("filters")
    if filters == 1:
        assert listed is not None
        assert [type(codec) for codec in listed] == [AcceptedDeclaration]
    else:
        assert listed == filters


def test_error_read_declarations_reads_a_null_v3_data_type_as_a_refused_declaration() -> None:
    """A `data_type` of `null` is read as a declaration the context refuses, with a problem at the member. The document takes one declaration there and no `null`."""
    typed = typed_document({**V3, "data_type": None}, ZarrV3ArrayMetadataJSON)
    declared, found = read_declarations(
        typed, ZarrV3ArrayMetadataJSON, ArrayDeclarationsV3, CORE_AND_EXTENSIONS_CONTEXT
    )
    assert isinstance(declared.get("data_type"), RefusedDeclaration)
    assert (("data_type",), "invalid_type") in [(problem.loc, problem.kind) for problem in found]


def test_error_read_declarations_reads_a_null_v2_dtype_as_a_refused_declaration() -> None:
    """A `dtype` of `null` is read as a declaration the context refuses, with a problem at the member. A `compressor` of `null` beside it is read as None."""
    typed = typed_document({**V2, "dtype": None}, ZarrV2ArrayMetadataJSON)
    declared, found = read_declarations(
        typed, ZarrV2ArrayMetadataJSON, ArrayDeclarationsV2, CORE_V2_CONTEXT
    )
    assert isinstance(declared.get("dtype"), RefusedDeclaration)
    assert declared.get("compressor", UNSET) is None
    assert [(problem.loc, problem.kind) for problem in found] == [(("dtype",), "invalid_type")]


@pytest.mark.parametrize(
    ("shape", "declared"),
    [
        (ZarrV3ArrayMetadataJSON, ArrayDeclarationsV3),
        (ZarrV2ArrayMetadataJSON, ArrayDeclarationsV2),
    ],
    ids=["v3", "v2"],
)
def test_the_declarations_of_an_array_name_each_member_that_holds_declarations(
    shape: type, declared: type
) -> None:
    """The TypedDict that `read_declarations` returns for an array document declares the members of the document that hold declarations, no more and no fewer, and requires none of them."""
    assert declared.__optional_keys__ == declaring_members(shape)
    assert declared.__required_keys__ == frozenset()
