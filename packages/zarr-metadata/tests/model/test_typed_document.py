"""Typing a v3 node document by its TypedDict before a scope reads it: `typed_document`."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pytest
from typing_extensions import TypedDict

from zarr_metadata._common import UserJSONValue
from zarr_metadata._json import JSON_DEPTH
from zarr_metadata.definition import AcceptedDeclaration, RefusedDeclaration, resolve
from zarr_metadata.model import (
    ZarrV3ArrayMetadata,
    read_array_metadata_v3,
    read_consolidated_metadata_v3,
    read_group_metadata_v3,
)
from zarr_metadata.v3._common import ZarrV3CodecDeclaration
from zarr_metadata.v3.definition import (
    CORE_CONTEXT,
    ArrayExtraFieldDefinition,
    CodecDefinition,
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
            ArrayExtraFieldDefinition(name="acme.note", configuration=_Note),
            ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix),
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
        # A number that is not finite may stand only where the configuration
        # says `UserJSONValue`: not in a number, and not in a declaration it
        # holds, which is reported where it is not JSON.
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
        # A key the configuration does not declare is reported, and what it
        # holds is still refined: no annotation says it may hold a number
        # that is not finite.
        (
            _array(**{"acme.note": {"note": 1, "must_understand": True, "x": math.nan}}),
            _NOTE_CONTEXT,
            {(("acme.note", "x"), "unknown_key"), (("acme.note", "x"), "invalid_value")},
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
        "nan-and-deep-codecs",
        "bad-level-and-deep",
        "claimed-deep",
        "claimed-nan",
        "user-data-where-annotated",
        "not-finite-elsewhere",
        "not-finite-under-unknown-key",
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


def test_error_a_configuration_refuses_a_declaration_in_it_that_is_not_json() -> None:
    # Without a scope, as with one: the declaration is not JSON, and that is
    # reported where it is not.
    definition = ArrayExtraFieldDefinition(name="acme.mix", configuration=_Mix)
    configuration, problems = definition.read_configuration(
        _mix({"name": "bytes", "configuration": {"endian": math.nan}}, 1.5)
    )
    assert configuration is None
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("codec", "configuration", "endian"), "invalid_value")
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
        ({"foo": math.nan}, [(("foo",), "unknown_key"), (("foo",), "invalid_value")]),
        (
            {"foo": math.nan, "bar": math.inf},
            [
                (("foo",), "unknown_key"),
                (("foo",), "invalid_value"),
                (("bar",), "unknown_key"),
                (("bar",), "invalid_value"),
            ],
        ),
        ({"foo": _deep(JSON_DEPTH - 2)}, [(("foo",), "unknown_key")]),
        ({"kind": math.inf}, [(("kind",), "invalid_value")]),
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
        "nan",
        "two-keys",
        "deepest",
        "kind-not-finite",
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
    # Without a scope, a nested declaration that is not JSON refuses the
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
            "codecs": [{"name": "bytes", "configuration": {"endian": math.nan}}],
            "index_codecs": [{"name": "bytes"}],
        },
    }
    resolved, problems = resolve(sharding, CodecDefinition, CORE_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("configuration", "codecs", 0, "configuration", "endian"), "invalid_value")
    ]
