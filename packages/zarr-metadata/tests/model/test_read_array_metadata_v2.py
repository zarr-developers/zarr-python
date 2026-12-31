"""Tests for reading a v2 array document once. A reading holds each declaration as the context read it, every problem, and the model."""

from __future__ import annotations

from typing import Any

import pytest

from zarr_metadata.definition import (
    AcceptedDeclaration,
    EmptyConfiguration,
    RefusedDeclaration,
    UnclaimedDeclaration,
)
from zarr_metadata.model import (
    UNSET,
    ZarrV2ArrayMetadata,
    read_array_metadata_v2,
)
from zarr_metadata.problems import MetadataValidationError
from zarr_metadata.v2.codec.compression import ZLIB_CODEC_V2
from zarr_metadata.v2.data_type.scalar import FLOAT_DATA_TYPE_V2
from zarr_metadata.v2.definition import (
    CORE_V2_CONTEXT,
    ZarrV2CodecDefinition,
    ZarrV2Context,
)

Loc = tuple[str | int, ...]
BASE: dict[str, Any] = dict(ZarrV2ArrayMetadata.create_default(shape=(4,)).to_json())
PRIVATE = ZarrV2Context(data_types=[FLOAT_DATA_TYPE_V2], codecs=[ZLIB_CODEC_V2])


@pytest.mark.parametrize(
    ("changes", "context", "dtype", "compressor", "filters", "locs"),
    [
        ({}, CORE_V2_CONTEXT, AcceptedDeclaration, None, None, [("dtype",)]),
        (
            {
                "dtype": "<f4",
                "compressor": {"id": "zlib", "level": 1},
                "filters": [{"id": "delta", "dtype": "<f4"}],
            },
            CORE_V2_CONTEXT,
            AcceptedDeclaration,
            AcceptedDeclaration,
            (AcceptedDeclaration,),
            [("dtype",), ("compressor",), ("filters", 0)],
        ),
        (
            {"dtype": "<e2", "compressor": {"id": "x"}},
            CORE_V2_CONTEXT,
            UnclaimedDeclaration,
            UnclaimedDeclaration,
            None,
            [("dtype",), ("compressor",)],
        ),
        ({"dtype": "|u1"}, PRIVATE, UnclaimedDeclaration, None, None, [("dtype",)]),
        (
            {"dtype": [["a", "<f4"]], "filters": [], "fill_value": None},
            CORE_V2_CONTEXT,
            AcceptedDeclaration,
            None,
            (),
            [("dtype",), ("dtype", 0, 1)],
        ),
    ],
    ids=["default", "all-read", "unclaimed", "private-context", "struct"],
)
def test_a_reading_holds_each_declaration_as_the_context_read_it(
    changes: dict[str, Any],
    context: ZarrV2Context,
    dtype: type,
    compressor: object,
    filters: object,
    locs: list[Loc],
) -> None:
    """`read_array_metadata_v2` reads the document once in the given context (`CORE_V2_CONTEXT` by default). Each of `dtype`, `compressor` and `filters` is an `AcceptedDeclaration`, an `UnclaimedDeclaration`, or None, depending on what the document contains. `declarations()` returns them in document order, with a struct's record types after the struct. A valid document produces no problems."""
    reading = read_array_metadata_v2({**BASE, **changes}, context=context)
    assert reading.problems == ()
    assert type(reading.dtype) is dtype
    assert (None if reading.compressor is None else type(reading.compressor)) == compressor
    assert reading.filters is not UNSET
    found = None if reading.filters is None else tuple(type(f) for f in reading.filters)
    assert found == filters
    assert [loc for loc, _ in reading.declarations()] == locs


@pytest.mark.parametrize(
    ("value", "problems"),
    [
        ({**BASE, "dtype": "float32"}, [(("dtype",), "invalid_value")]),
        (
            {**BASE, "compressor": {"id": "zlib", "level": 10}},
            [(("compressor", "level"), "invalid_value")],
        ),
        ({**BASE, "fill_value": "NaN"}, [(("fill_value",), "invalid_type")]),
        (3, [((), "invalid_type")]),
    ],
    ids=["dtype", "compressor", "fill", "not-an-object"],
)
def test_error_a_reading_reports_every_problem(
    value: object, problems: list[tuple[Loc, str]]
) -> None:
    """Reading an invalid document reports every problem. A refused declaration is held as a `RefusedDeclaration`, and the reading has no model."""
    reading = read_array_metadata_v2(value)
    assert [(p.loc, p.kind) for p in reading.problems] == problems
    assert reading.metadata is None
    if isinstance(value, dict) and "dtype" in problems[0][0]:
        assert isinstance(reading.dtype, RefusedDeclaration)


def test_error_filters_that_are_not_an_array_are_not_read_as_null() -> None:
    """A `filters` member that is neither null nor an array is a problem, and the reading holds no filters for it: `UNSET`, not None, because None means that the document writes `null`."""
    reading = read_array_metadata_v2({**BASE, "filters": {"id": "crc32"}})
    assert [(p.loc, p.kind) for p in reading.problems] == [(("filters",), "invalid_type")]
    assert reading.filters is UNSET


def test_the_v2_readers_read_in_the_context_given() -> None:
    """`read_array_metadata_v2` and the model's `from_json` take a context. In a context that does not claim `|u1`, the default document still validates, because an unclaimed dtype is not checked. In a context where a private `zlib` definition takes no level, a `level` in the document is a problem."""
    assert read_array_metadata_v2(BASE, context=PRIVATE).problems == ()
    assert ZarrV2ArrayMetadata.from_json(BASE, context=PRIVATE).to_json()["dtype"] == "|u1"
    bare = ZarrV2CodecDefinition(name="zlib", configuration=EmptyConfiguration)
    doc = {**BASE, "compressor": {"id": "zlib", "level": 1}}
    assert read_array_metadata_v2(doc).problems == ()
    found = read_array_metadata_v2(
        doc,
        context=CORE_V2_CONTEXT.copy(update={"codecs": {**CORE_V2_CONTEXT.codecs, "zlib": bare}}),
    ).problems
    assert [p.loc for p in found] == [("compressor", "level")]


class _EqualTo:
    """A value that compares equal to a string without being one."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __eq__(self, other: object) -> bool:
        return other == self.text

    __hash__ = None  # pyright: ignore[reportAssignmentType]


@pytest.mark.parametrize(
    ("key", "value"),
    [("order", _EqualTo("C")), ("dimension_separator", _EqualTo("."))],
    ids=["order", "dimension_separator"],
)
def test_error_a_v2_member_that_only_compares_equal_to_an_allowed_value_is_refused(
    key: str, value: object
) -> None:
    """`order` and `dimension_separator` are checked after refinement. A value that is not a string, but compares equal to an allowed string, is outside the allowed set. It is reported as the wrong type, and no model accepts it."""
    document = {**BASE, key: value}
    problems = read_array_metadata_v2(document).problems
    assert [(found.loc, found.kind) for found in problems] == [((key,), "invalid_type")]
    assert read_array_metadata_v2(document).metadata is None
    with pytest.raises(MetadataValidationError):
        ZarrV2ArrayMetadata(document)
