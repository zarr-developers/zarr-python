"""Typing a v3 node document by its TypedDict before a scope reads it: `typed_document`."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pytest
from typing_extensions import TypedDict

from zarr_metadata._common import UserJSONValue
from zarr_metadata._json import JSON_DEPTH
from zarr_metadata.definition import AcceptedDeclaration, resolve
from zarr_metadata.model import ZarrV3ArrayMetadata, read_array_metadata_v3
from zarr_metadata.v3._common import ZarrV3CodecDeclaration
from zarr_metadata.v3.definition import (
    CORE_CONTEXT,
    ArrayExtraFieldDefinition,
    DataTypeDefinition,
    ZarrV3Context,
)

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


class _Mix(TypedDict, closed=True):
    codec: ZarrV3CodecDeclaration
    scale: float
    note: UserJSONValue
    must_understand: bool


_NOTE_CONTEXT = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.note", configuration=_Note, finite=False),
            ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix, finite=False),
        ]
    )
)


def _mix(codec: object, scale: object) -> dict[str, object]:
    return {"codec": codec, "scale": scale, "note": math.nan, "must_understand": True}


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
        # A definition that allows user data allows a number that is not
        # finite only where its configuration says `UserJSONValue`: not in a
        # number, and not in a declaration it holds, which is reported where
        # it is not JSON.
        (
            _array(**{"acme.mix": _mix({"name": "bytes"}, 1.5)}),
            _NOTE_CONTEXT,
            set(),
        ),
        (
            _array(
                **{
                    "acme.mix": _mix(
                        {"name": "bytes", "configuration": {"endian": math.nan}}, math.inf
                    )
                }
            ),
            _NOTE_CONTEXT,
            {
                (("acme.mix", "codec", "configuration", "endian"), "invalid_value"),
                (("acme.mix", "scale"), "invalid_value"),
            },
        ),
    ],
    ids=[
        "non-json-codec",
        "nan-and-deep-codecs",
        "bad-level-and-deep",
        "claimed-deep",
        "claimed-nan",
        "user-data-where-annotated",
        "not-finite-elsewhere",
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


@pytest.mark.parametrize("declaration", ["uint8", {"name": "uint8"}], ids=["name", "object"])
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
