"""Typing a v3 node document by its TypedDict before a scope reads it: `typed_document`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from typing_extensions import TypeAliasType, TypedDict

from zarr_metadata._common import JSONValue, UserJSONValue
from zarr_metadata._json import JSON_DEPTH, Problems, refine_user_data
from zarr_metadata.definition import Definition
from zarr_metadata.definition._definition import typed_document
from zarr_metadata.model import ZarrV3ArrayMetadata, read_array_metadata_v3
from zarr_metadata.v3._common import ZarrV3CodecDeclaration, ZarrV3DeclarationJSON
from zarr_metadata.v3.definition import CORE_CONTEXT, ArrayExtraFieldDefinition, ZarrV3Context

if TYPE_CHECKING:
    from zarr_metadata._typed_json import Loc


def _deep(levels: int) -> object:
    value: object = 1
    for _ in range(levels):
        value = [value]
    return value


_PAST_THE_LEVELS = _deep(JSON_DEPTH + 10)


class _Note(TypedDict, closed=True):
    note: UserJSONValue
    must_understand: bool


_NOTE_CONTEXT = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.note", configuration=_Note, finite=False)
        ]
    )
)


def _array(**members: object) -> dict[str, object]:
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
                    {"name": "bytes", "configuration": {"endian": float("nan")}},
                    {"name": "zstd", "configuration": {"level": _PAST_THE_LEVELS}},
                ]
            ),
            CORE_CONTEXT,
            {
                (("codecs", 0, "configuration", "endian"), "invalid_value"),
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
        # it: a number that is not finite is allowed where the definition
        # allows one, and nesting past the levels is still a problem.
        (
            _array(
                **{"acme.note": {"note": [float("nan"), _PAST_THE_LEVELS], "must_understand": True}}
            ),
            _NOTE_CONTEXT,
            {(("acme.note", "note", 1, 0, ...), "invalid_value")},
        ),
        (
            _array(**{"acme.note": {"note": [float("nan")], "must_understand": True}}),
            _NOTE_CONTEXT,
            set(),
        ),
    ],
    ids=[
        "non-json-codec",
        "nan-and-deep-codecs",
        "bad-level-and-deep",
        "claimed-deep",
        "claimed-nan",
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
    if "acme.note" in doc:
        assert "acme.note" in reading.extra_fields


class _PairDocument(TypedDict, closed=True):
    pair: tuple[ZarrV3CodecDeclaration, float]


class _NestedDocument(TypedDict, closed=True):
    nested: tuple[tuple[ZarrV3CodecDeclaration, ...], ...]


class _OpenDocument(TypedDict):
    codec: ZarrV3CodecDeclaration


_OwnWayDeclaration = TypeAliasType("_OwnWayDeclaration", ZarrV3DeclarationJSON)


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _OwnWayDefinition(Definition[Any], kind=True, format=3):
    label: ClassVar[str] = "own-way declaration"
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (_OwnWayDeclaration,)

    @classmethod
    def _refined(
        cls, data: object, loc: Loc, definition: Definition[Any] | None
    ) -> tuple[JSONValue | None, Problems]:
        return refine_user_data(data, loc)


class _OwnWayDocument(TypedDict, closed=True):
    own: _OwnWayDeclaration


def test_error_a_member_holding_a_declaration_and_a_scalar_is_not_compiled() -> None:
    with pytest.raises(TypeError, match="may hold only declarations and JSON values"):
        typed_document({}, _PairDocument)


def test_error_a_member_holding_declarations_in_nested_arrays_is_not_compiled() -> None:
    with pytest.raises(TypeError, match="may hold only declarations and JSON values"):
        typed_document({}, _NestedDocument)


def test_error_a_member_holding_a_kind_that_refines_its_own_way_is_not_compiled() -> None:
    with pytest.raises(TypeError, match="which are not refined as JSON"):
        typed_document({}, _OwnWayDocument)


def test_error_a_document_whose_other_keys_are_not_user_data_is_not_compiled() -> None:
    with pytest.raises(TypeError, match="must be closed, or have extra_items=UserJSONValue"):
        typed_document({}, _OpenDocument)
