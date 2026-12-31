"""Checks for unclaimed declarations and caller-selected omissions."""

from __future__ import annotations

from typing import Annotated, Any, NotRequired

import pytest
from annotated_types import MinLen
from typing_extensions import TypedDict

from zarr_metadata import UNSET
from zarr_metadata.definition import UnclaimedDeclaration
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV2GroupMetadata,
    ZarrV2NodeMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3GroupMetadata,
    ZarrV3NodeMetadata,
    read_node_metadata_v3,
    read_openable_node_metadata_v3,
)
from zarr_metadata.model._shared import assess_metadata
from zarr_metadata.v3 import CORE_CONTEXT
from zarr_metadata.v3.definition import (
    ArrayExtraFieldDefinition,
    GroupExtraFieldDefinition,
    StorageTransformerDefinition,
    ZarrV3ChunkGridDeclaration,
    ZarrV3CodecDeclaration,
    ZarrV3Context,
    ZarrV3DataTypeDeclaration,
)

ARRAY: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
GROUP: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}
V2_ARRAY: dict[str, Any] = dict(ZarrV2ArrayMetadata.create_default(shape=(4,)).to_json())
ZSTD = {"name": "zstd", "configuration": {"level": 1, "checksum": False}}


class _MirrorConfiguration(TypedDict, closed=True):
    """The value of an `acme.mirror` member: a codec, and the waiver."""

    codec: ZarrV3CodecDeclaration
    must_understand: NotRequired[bool]


MIRRORING = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.mirror", configuration=_MirrorConfiguration)
        ]
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.mirror` member that holds a codec."""

GROUP_MIRRORING = CORE_CONTEXT.union(
    ZarrV3Context(
        group_extra_fields=[
            GroupExtraFieldDefinition(name="acme.mirror", configuration=_MirrorConfiguration)
        ]
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.mirror` member of a group that holds a codec."""

SHARD: dict[str, Any] = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": (2,),
        "codecs": ("bytes", ZSTD),
        "index_codecs": ({"name": "bytes", "configuration": {"endian": "little"}},),
    },
}
IGNORABLE_ZSTD = {**ZSTD, "must_understand": False}
"""A codec `CORE_CONTEXT` does not claim, which says a reader may ignore it."""
SHARD_OF_IGNORABLE = {
    **SHARD,
    "configuration": {**SHARD["configuration"], "codecs": ("bytes", IGNORABLE_ZSTD)},
}
"""A shard a reader must understand, whose inner codecs hold one it may ignore."""
IGNORABLE_SHARD = {**SHARD, "must_understand": False}
"""A shard a reader may ignore whole, with the unclaimed codec it holds."""
IGNORABLE: tuple[tuple[str, dict[str, Any], set[tuple[str | int, ...]]], ...] = (
    ("an-ignorable-codec", {**ARRAY, "codecs": ("bytes", IGNORABLE_ZSTD)}, set()),
    (
        "a-codec-that-says-it-must-be-understood",
        {**ARRAY, "codecs": ("bytes", {**ZSTD, "must_understand": True})},
        {("codecs", 1)},
    ),
    ("an-ignorable-codec-inside-a-shard", {**ARRAY, "codecs": (SHARD_OF_IGNORABLE,)}, set()),
    (
        "a-storage-transformer",
        {**ARRAY, "storage_transformers": ({"name": "acme.cache"},)},
        {("storage_transformers", 0)},
    ),
    (
        "an-ignorable-storage-transformer",
        {**ARRAY, "storage_transformers": ({"name": "acme.cache", "must_understand": False},)},
        set(),
    ),
)
"""Documents with a codec or a storage transformer that says whether a reader must understand it, each with an id and the locations of the unclaimed declarations a reader must understand, in `CORE_CONTEXT`."""
IGNORED = {"must_understand": False}
"""The member that says a reader may ignore the declaration it is in."""
ACME_X = {"name": "acme.x", "must_understand": False}
"""An unknown optional codec."""


@pytest.mark.parametrize(
    ("model", "unclaimed"),
    [
        (ZarrV3ArrayMetadata(ARRAY, context=CORE_CONTEXT), set()),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": ("bytes", ZSTD)}, context=CORE_CONTEXT),
            {("codecs", 1)},
        ),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": (SHARD,)}, context=CORE_CONTEXT),
            {("codecs", 0, "configuration", "codecs", 1)},
        ),
        (ZarrV3ArrayMetadata({**ARRAY, "acme": {"x": 1}}, context=CORE_CONTEXT), {("acme",)}),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme": {"must_understand": False}}, context=CORE_CONTEXT
            ),
            set(),
        ),
        (ZarrV3GroupMetadata({**GROUP, "acme": 1}, context=CORE_CONTEXT), {("acme",)}),
        (
            ZarrV3GroupMetadata({**GROUP, "acme": {"must_understand": 0}}, context=CORE_CONTEXT),
            {("acme",)},
        ),
        (
            ZarrV3GroupMetadata({**GROUP, "acme": {"must_understand": None}}, context=CORE_CONTEXT),
            {("acme",)},
        ),
        (ZarrV2ArrayMetadata({**V2_ARRAY, "compressor": {"id": "acme"}}), {("compressor",)}),
        (ZarrV2GroupMetadata.create_default(), set()),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}}}, context=MIRRORING
            ),
            {("acme.mirror", "codec")},
        ),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
                context=MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip"}}}, context=GROUP_MIRRORING
            ),
            {("acme.mirror", "codec")},
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
                context=GROUP_MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip", "must_understand": False}}},
                context=MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip", "must_understand": False}}},
                context=GROUP_MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": (IGNORABLE_SHARD,)}, context=CORE_CONTEXT),
            set(),
        ),
        *(
            (ZarrV3ArrayMetadata(document, context=CORE_CONTEXT), unclaimed)
            for _, document, unclaimed in IGNORABLE
        ),
    ],
    ids=[
        "all-claimed",
        "a-codec",
        "a-codec-inside-a-shard",
        "an-extra-member",
        "a-waived-extra-member",
        "a-group-member",
        "a-group-member-whose-must-understand-is-zero",
        "a-group-member-whose-must-understand-is-null",
        "a-v2-codec",
        "a-v2-group",
        "a-codec-inside-a-claimed-member",
        "a-codec-inside-a-claimed-member-that-waives",
        "a-codec-inside-a-claimed-group-member",
        "a-codec-inside-a-claimed-group-member-that-waives",
        "an-ignorable-codec-inside-a-claimed-member",
        "an-ignorable-codec-inside-a-claimed-group-member",
        "a-codec-inside-an-ignorable-shard",
        *(name for name, _, _ in IGNORABLE),
    ],
)
def test_unclaimed_declarations_are_what_a_reader_must_understand(
    model: Any,  # noqa: ANN401 - a model of either format
    unclaimed: set[tuple[str | int, ...]],
) -> None:
    """`unclaimed_declarations` maps the location of each declaration nothing in the context claims to the declaration, at any depth: a codec inside a shard is located inside the shard's configuration. An extra field, a codec or a storage transformer that says `"must_understand": false` is left out with every declaration inside it, claimed or not, as the spec lets a reader ignore it. So when it is empty, each declaration the context does not claim is one a reader may ignore, or is inside one."""
    found = model.unclaimed_declarations
    assert set(found) == unclaimed
    assert all(isinstance(declaration, UnclaimedDeclaration) for declaration in found.values())


@pytest.mark.parametrize(
    ("kind", "document", "context"),
    [(ZarrV3ArrayMetadata, ARRAY, MIRRORING), (ZarrV3GroupMetadata, GROUP, GROUP_MIRRORING)],
    ids=["array", "group"],
)
@pytest.mark.parametrize(
    ("member", "wider", "narrower"),
    [
        (
            {"codec": {"name": "gzip", "configuration": {"level": 1}}},
            {("acme.mirror",)},
            set(),
        ),
        ({"codec": {"name": "acme.zip"}}, {("acme.mirror",)}, {("acme.mirror", "codec")}),
        ({"codec": {"name": "acme.zip"}, "must_understand": False}, set(), set()),
    ],
    ids=["a-claimed-codec", "an-unclaimed-codec", "waived"],
)
def test_a_model_that_refines_another_has_no_more_to_understand(
    kind: Any,  # noqa: ANN401 - a v3 node model class
    document: dict[str, Any],
    context: Any,  # noqa: ANN401 - a v3 context
    member: dict[str, Any],
    wider: set[tuple[str | int, ...]],
    narrower: set[tuple[str | int, ...]],
) -> None:
    """A context that claims more of a document reads a model that refines the model of a context that claims less, and its `unclaimed_declarations` lie at or inside those of the model it refines, for an array and for a group. Here `CORE_CONTEXT` leaves an unwaived `acme.mirror` member unclaimed as a whole; the context that claims the member leaves at most the codec inside it, which lies inside the member, and a waived member is left out by both."""
    claimed_less = kind({**document, "acme.mirror": member}, context=CORE_CONTEXT)
    claimed_more = kind({**document, "acme.mirror": member}, context=context)
    assert claimed_more.refines(claimed_less)
    assert set(claimed_less.unclaimed_declarations) == wider
    assert set(claimed_more.unclaimed_declarations) == narrower
    assert all(
        any(loc[: len(outer)] == outer for outer in claimed_less.unclaimed_declarations)
        for loc in claimed_more.unclaimed_declarations
    )


def test_node_type_tells_a_type_checker_which_model_a_node_is() -> None:
    """`node_type` and `zarr_format` are literal types, so branching on them narrows a union of node models for a type checker as well as at run time. pyright checks this test: it reads `shape` only on arrays, and `consolidated()` only on a v3 group."""
    nodes: list[ZarrV2NodeMetadata | ZarrV3NodeMetadata] = [
        ZarrV3ArrayMetadata.create_default(shape=(4,)),
        ZarrV3GroupMetadata.create_default(),
        ZarrV2ArrayMetadata.create_default(shape=(4,)),
        ZarrV2GroupMetadata.create_default(),
    ]
    shapes = [node.shape for node in nodes if node.node_type == "array"]
    assert shapes == [(4,), (4,)]
    for node in nodes:
        if node.zarr_format == 3 and node.node_type == "group":
            assert node.consolidated() is None


@pytest.mark.parametrize(
    ("document", "context", "unclaimed", "problems"),
    [
        (ARRAY, CORE_CONTEXT, set(), set()),
        ({**ARRAY, "codecs": ("bytes", ZSTD)}, CORE_CONTEXT, {("codecs", 1)}, set()),
        (
            {**ARRAY, "codecs": (SHARD,)},
            CORE_CONTEXT,
            {("codecs", 0, "configuration", "codecs", 1)},
            set(),
        ),
        ({**ARRAY, "acme": 1}, CORE_CONTEXT, {("acme",)}, set()),
        ({**ARRAY, "acme": {"must_understand": False}}, CORE_CONTEXT, set(), set()),
        ({**GROUP, "acme": {"name": "acme"}}, CORE_CONTEXT, {("acme",)}, set()),
        ({**GROUP, "acme": {"must_understand": False}}, CORE_CONTEXT, set(), set()),
        (
            {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}}},
            MIRRORING,
            {("acme.mirror", "codec")},
            set(),
        ),
        (
            {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
            MIRRORING,
            set(),
            set(),
        ),
        (
            {**ARRAY, "fill_value": "x", "codecs": ("bytes", ZSTD)},
            CORE_CONTEXT,
            {("codecs", 1)},
            {("fill_value",)},
        ),
        ({**GROUP, "node_type": "acme"}, CORE_CONTEXT, set(), {("node_type",)}),
        ("not a node", CORE_CONTEXT, set(), {()}),
        *(
            (document, CORE_CONTEXT, unclaimed, set())
            for _, document, unclaimed in IGNORABLE
            if unclaimed
        ),
        ({**ARRAY, "codecs": ({"name": "bytes", **IGNORED},)}, CORE_CONTEXT, set(), set()),
    ],
    ids=[
        "all-claimed",
        "a-codec",
        "a-codec-inside-a-shard",
        "an-extra-member",
        "a-waived-extra-member",
        "a-group-member",
        "a-waived-group-member",
        "a-codec-inside-a-claimed-member",
        "a-codec-inside-a-claimed-member-that-waives",
        "with-other-problems",
        "an-unknown-node-type",
        "not-an-object",
        *(name for name, _, unclaimed in IGNORABLE if unclaimed),
        "a-claimed-codec-that-may-be-ignored-is-used",
    ],
)
def test_read_openable_node_metadata_v3_reports_what_a_reader_must_understand(
    document: object,
    context: Any,  # noqa: ANN401 - a v3 context
    unclaimed: set[tuple[str | int, ...]],
    problems: set[tuple[str | int, ...]],
) -> None:
    """`read_openable_node_metadata_v3` keeps every problem `read_node_metadata_v3` finds and adds one of kind `unclaimed_declaration` at the location of each declaration `unclaimed_declarations` lists, with what the document writes there as its input, whether or not the document has other problems. It gives a model exactly when there are no problems, and the model is the one `read_node_metadata_v3` gives."""
    plain = read_node_metadata_v3(document, context=context)
    reading = read_openable_node_metadata_v3(document, context=context)
    assert reading.problems[: len(plain.problems)] == plain.problems
    assert {problem.loc for problem in plain.problems} == problems
    added = reading.problems[len(plain.problems) :]
    assert {problem.loc for problem in added} == unclaimed
    assert all(problem.kind == "unclaimed_declaration" for problem in added)
    assert all(problem.input is not UNSET for problem in added)
    if plain.metadata is not None:
        assert set(plain.metadata.unclaimed_declarations) == unclaimed
    if len(reading.problems) == 0:
        assert reading.metadata == plain.metadata
        assert reading.metadata is not None
    else:
        assert reading.metadata is None


@pytest.mark.parametrize(
    ("codecs", "plain_kind", "unresolved", "model_unclaimed"),
    [
        (("bytes", ACME_X), None, [(("codecs", 1), True)], set()),
        (
            (ACME_X, {"name": "gzip", "configuration": {"level": 1}}),
            None,
            [(("codecs", 0), True)],
            set(),
        ),
        (
            ({"name": "gzip", "configuration": {"level": 1}}, ACME_X),
            "invalid_value",
            [(("codecs", 1), True)],
            set(),
        ),
        (
            ("bytes", ACME_X, ZSTD),
            None,
            [(("codecs", 1), True), (("codecs", 2), False)],
            {("codecs", 2)},
        ),
        (
            ("bytes", ACME_X, {"name": "gzip", "configuration": {"level": 99}}),
            "invalid_value",
            [(("codecs", 1), True)],
            set(),
        ),
    ],
)
def test_openable_reader_checks_the_pipeline_as_supplied(
    codecs: tuple[object, ...],
    plain_kind: str | None,
    unresolved: list[tuple[tuple[str | int, ...], bool]],
    model_unclaimed: set[tuple[str | int, ...]],
) -> None:
    document = {**ARRAY, "codecs": codecs}
    plain = read_node_metadata_v3(document, context=CORE_CONTEXT)
    assert [problem.kind for problem in plain.problems] == (
        [] if plain_kind is None else [plain_kind]
    )
    if plain.metadata is not None:
        assert set(plain.metadata.unclaimed_declarations) == model_unclaimed

    reading = read_openable_node_metadata_v3(document, context=CORE_CONTEXT)
    assert reading.problems[: len(plain.problems)] == plain.problems
    added = reading.problems[len(plain.problems) :]
    assert [problem.kind for problem in added] == ["unclaimed_declaration"] * len(unresolved)
    assert [(problem.loc, "optional_at" in problem.ctx) for problem in added] == unresolved
    assert reading.metadata is None


class _WrapConfiguration(TypedDict, closed=True):
    codecs: Annotated[tuple[ZarrV3CodecDeclaration, ...], MinLen(1)]


WRAPPING = CORE_CONTEXT.union(
    ZarrV3Context(
        storage_transformers=[
            StorageTransformerDefinition(name="acme.wrap", configuration=_WrapConfiguration)
        ]
    )
)


@pytest.mark.parametrize(
    "outer_flag", [False, True], ids=["optional-transformer", "required-transformer"]
)
def test_assessment_retains_all_optional_locations(outer_flag: bool) -> None:
    wrapper = {
        "name": "acme.wrap",
        "must_understand": outer_flag,
        "configuration": {"codecs": (ACME_X,)},
    }
    location = ("storage_transformers", 0, "configuration", "codecs", 0)
    document = {**ARRAY, "storage_transformers": (wrapper,)}
    plain = read_node_metadata_v3(document, context=WRAPPING)
    assessment = assess_metadata(plain.declarations(), plain.problems)
    assert assessment.problems == ()
    (item,) = assessment.unresolved
    assert item.loc == location
    assert item.declaration.name == "acme.x"
    assert item.optional_at == (
        (location,) if outer_flag else (("storage_transformers", 0), location)
    )

    reading = read_openable_node_metadata_v3(document, context=WRAPPING)
    (problem,) = reading.problems
    assert problem.loc == location
    assert problem.input == ACME_X
    assert problem.ctx == {"optional_at": item.optional_at}
    assert problem.kind == "unclaimed_declaration"

    if not outer_flag:
        proposed = {**ARRAY, "storage_transformers": ()}
        assert read_openable_node_metadata_v3(proposed, context=WRAPPING).metadata is not None


def test_error_caller_omits_the_only_codec_inside_a_transformer() -> None:
    document = {
        **ARRAY,
        "storage_transformers": (
            {"name": "acme.wrap", **IGNORED, "configuration": {"codecs": ()}},
        ),
    }
    reading = read_openable_node_metadata_v3(document, context=WRAPPING)
    (problem,) = reading.problems
    assert problem.loc == ("storage_transformers", 0, "configuration", "codecs")
    assert problem.kind == "invalid_value"
    assert problem.ctx == {"min_length": 1}
    assert reading.metadata is None


def test_error_caller_omits_the_only_possible_encoder() -> None:
    gzip = {"name": "gzip", "configuration": {"level": 1}}
    reading = read_openable_node_metadata_v3({**ARRAY, "codecs": (gzip,)}, context=CORE_CONTEXT)
    (problem,) = reading.problems
    assert (problem.loc, problem.message) == (
        ("codecs",),
        "expected an array -> bytes codec, got none",
    )
    assert reading.metadata is None


class _UnionConfiguration(TypedDict, closed=True):
    must_understand: NotRequired[bool]
    items: (
        tuple[ZarrV3CodecDeclaration, ZarrV3DataTypeDeclaration] | tuple[ZarrV3ChunkGridDeclaration]
    )


UNION_CONTEXT = CORE_CONTEXT.union(
    ZarrV3Context(
        group_extra_fields=[
            GroupExtraFieldDefinition(name="acme.union", configuration=_UnionConfiguration)
        ]
    )
)


def test_error_caller_omission_changes_the_kind_of_a_remaining_declaration() -> None:
    before = {**GROUP, "acme.union": {"items": (ACME_X, "uint8")}}
    original = read_openable_node_metadata_v3(before, context=UNION_CONTEXT)
    (unresolved,) = original.problems
    assert unresolved.loc == ("acme.union", "items", 0)
    assert unresolved.ctx == {"optional_at": (("acme.union", "items", 0),)}
    assert unresolved.message == (
        "nothing in the context claims the codec 'acme.x'. "
        "Supply a definition or metadata with an allowed omission"
    )

    after = {**GROUP, "acme.union": {"items": ("uint8",)}}
    reading = read_openable_node_metadata_v3(after, context=UNION_CONTEXT)
    (problem,) = reading.problems
    assert problem.loc == ("acme.union", "items", 0)
    assert problem.kind == "unclaimed_declaration"
    assert problem.message == (
        "nothing in the context claims the chunk grid 'uint8', "
        "which a reader must understand to open the node"
    )
    assert reading.metadata is None


def test_error_assessment_retains_the_optional_location_of_a_refused_holder() -> None:
    configuration = {**SHARD["configuration"], "chunk_shape": ("x",)}
    document = {**ARRAY, "codecs": ({**IGNORABLE_SHARD, "configuration": configuration},)}
    plain = read_node_metadata_v3(document, context=CORE_CONTEXT)
    assert [problem.loc for problem in plain.problems] == [
        ("codecs", 0, "configuration", "chunk_shape", 0)
    ]

    reading = read_openable_node_metadata_v3(document, context=CORE_CONTEXT)
    assert reading.problems[:1] == plain.problems
    (unresolved,) = reading.problems[1:]
    assert unresolved.loc == ("codecs", 0, "configuration", "codecs", 1)
    assert unresolved.kind == "unclaimed_declaration"
    assert unresolved.ctx == {"optional_at": (("codecs", 0),)}
    assert reading.metadata is None


def test_error_an_extra_field_that_is_not_json_must_be_understood() -> None:
    member = {"codec": ZSTD, "must_understand": False, "junk": b"not JSON"}
    document = {**ARRAY, "acme.mirror": member}
    plain = read_node_metadata_v3(document, context=MIRRORING)
    holder = dict(plain.declarations())[("acme.mirror",)]
    assert holder.json is UNSET
    assert holder.must_understand

    reading = read_openable_node_metadata_v3(document, context=MIRRORING)
    assert reading.problems[: len(plain.problems)] == plain.problems
    (unresolved,) = reading.problems[len(plain.problems) :]
    assert unresolved.loc == ("acme.mirror", "codec")
    assert unresolved.ctx == {}
    assert reading.metadata is None


@pytest.mark.parametrize("flag", [False, True, 0], ids=["optional", "required", "not-a-bool"])
def test_error_a_holder_that_is_not_json_must_be_understood(flag: object) -> None:
    wrapper = {**IGNORABLE_SHARD, "must_understand": flag, "junk": b"not JSON"}
    document = {**ARRAY, "codecs": (wrapper,)}
    plain = read_node_metadata_v3(document, context=CORE_CONTEXT)
    assert plain.problems
    holder = dict(plain.declarations())[("codecs", 0)]
    assert holder.json is UNSET
    assert holder.must_understand

    reading = read_openable_node_metadata_v3(document, context=CORE_CONTEXT)
    assert reading.problems[: len(plain.problems)] == plain.problems
    (unresolved,) = reading.problems[len(plain.problems) :]
    assert unresolved.loc == ("codecs", 0, "configuration", "codecs", 1)
    assert unresolved.ctx == {}
    assert reading.metadata is None
