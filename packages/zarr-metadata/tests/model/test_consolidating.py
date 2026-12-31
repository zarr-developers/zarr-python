"""Tests for building consolidated metadata from node models. A model is accepted when it reads the same in the consolidated metadata's context, or gains information there. It is refused when it conflicts or would lose information. A group takes the result through `replace`, and writes its document."""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any, cast, get_type_hints

import pytest

from zarr_metadata._json import JSON_DEPTH, is_canonical_json
from zarr_metadata.definition import EmptyConfiguration
from zarr_metadata.model import (
    ZarrV3ArrayMetadata,
    ZarrV3ConsolidatedMetadata,
    ZarrV3ConsolidatedMetadataInput,
    ZarrV3GroupMetadata,
    ZarrV3NodeMetadataInput,
    default_group_metadata_v3,
    read_consolidated_metadata_v3,
    read_group_metadata_v3,
)
from zarr_metadata.problems import MetadataValidationError
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.data_type.raw import RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ArrayBytesCodecDefinition,
    ZarrV3Context,
)

ARRAY: dict[str, Any] = {
    **ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json(),
    "codecs": ("bytes",),
}
"""A `uint8` array whose `bytes` codec has no configuration, so a private `bytes` definition with no configuration also reads it."""
ZSTD = {"name": "zstd", "configuration": {"level": 3, "checksum": False}}
LOOSE_ZSTD = {"name": "zstd", "configuration": {"level": 30}}
WITH_ZSTD = {**ARRAY, "codecs": (*ARRAY["codecs"], ZSTD)}
WITH_LOOSE_ZSTD = {**ARRAY, "codecs": (*ARRAY["codecs"], LOOSE_ZSTD)}
MY_BYTES = ArrayBytesCodecDefinition(name="bytes", configuration=EmptyConfiguration, size="static")
PRIVATE = CORE_CONTEXT.copy(update={"codecs": {**CORE_CONTEXT.codecs, "bytes": MY_BYTES}})
INLINE: dict[str, Any] = {"kind": "inline", "must_understand": False}


def _consolidated(
    context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT, **entries: object
) -> ZarrV3ConsolidatedMetadata:
    """The consolidated metadata that lists `entries`, read in `context`."""
    return ZarrV3ConsolidatedMetadata({**INLINE, "metadata": entries}, context=context)


def _group_document(**entries: object) -> dict[str, Any]:
    """A group document whose consolidated metadata lists `entries`."""
    return {
        "zarr_format": 3,
        "node_type": "group",
        "consolidated_metadata": {**INLINE, "metadata": entries},
    }


@pytest.mark.parametrize(
    ("context", "child", "beside", "gained"),
    [
        (CORE_AND_EXTENSIONS_CONTEXT, ZarrV3ArrayMetadata(ARRAY), {}, False),
        (CORE_AND_EXTENSIONS_CONTEXT, ZarrV3ArrayMetadata(ARRAY, context=CORE_CONTEXT), {}, False),
        (
            CORE_AND_EXTENSIONS_CONTEXT,
            ZarrV3ArrayMetadata(WITH_ZSTD, context=CORE_CONTEXT),
            {},
            True,
        ),
        (
            CORE_CONTEXT,
            ZarrV3GroupMetadata(_group_document(x=ARRAY), context=ZarrV3Context()),
            {"a/x": ZarrV3ArrayMetadata(ARRAY, context=ZarrV3Context())},
            True,
        ),
    ],
    ids=["same-context", "unused-definitions", "gain", "listed-group-and-its-child"],
)
def test_a_model_is_accepted_as_a_consolidated_entry_when_it_refines_into_the_context(
    context: ZarrV3Context,
    child: ZarrV3ArrayMetadata | ZarrV3GroupMetadata,
    beside: dict[str, Any],
    gained: bool,
) -> None:
    """A node model can be given wherever consolidated metadata lists a document. The model is accepted in two cases. If the context of the consolidated metadata reads every claim of the model identically, the model's reading is kept and not read again. If that context claims something that the model's context left unclaimed, the model's document is read again in that context. In both cases the consolidated metadata holds the model in its own context, equals the one built from the documents, and a group it is given to writes plain JSON. A group model's declarations are its extra fields: read in a context that claims nothing, its `consolidated_metadata` is unclaimed, and the context of the consolidated metadata gains it. A listed group's own listing is listed flat next to it, as the convention asks."""
    held = _consolidated(context, a=child, **beside)
    node = held.metadata["a"]
    assert node.context is held.context
    assert cast("Any", node).refines(child)
    assert (node == child) is not gained
    if not gained and isinstance(child, ZarrV3ArrayMetadata):
        assert isinstance(node, ZarrV3ArrayMetadata)
        assert node.reading.pipeline is child.reading.pipeline
    written = {path: _documents(entry) for path, entry in beside.items()}
    assert held == _consolidated(context, a=child.to_json(), **written)
    group = ZarrV3GroupMetadata.create_default(context=context, consolidated_metadata=held)
    document = group.to_json()
    assert is_canonical_json(document)
    assert read_group_metadata_v3(document).problems == ()


def _documents(value: object) -> object:
    """Return `value` with every node model in it, at any depth, replaced by its document."""
    if isinstance(value, (ZarrV3ArrayMetadata, ZarrV3GroupMetadata)):
        return value.to_json()
    if isinstance(value, dict):
        return {key: _documents(item) for key, item in cast("dict[str, object]", value).items()}
    return value


def test_documents_as_written_and_pickle() -> None:
    """Consolidated metadata built from models writes each child's document as the child wrote it, and so does a group it is given to. Both pickle like any other model."""
    child = ZarrV3ArrayMetadata({**ARRAY, "data_type": {"name": "uint8"}})
    held = _consolidated(CORE_AND_EXTENSIONS_CONTEXT, a=child)
    assert held.to_json()["metadata"]["a"] == child.to_json()
    group = ZarrV3GroupMetadata.create_default(consolidated_metadata=held)
    written = cast("Any", group.to_json())["consolidated_metadata"]
    assert written["metadata"]["a"] == child.to_json()
    assert pickle.loads(pickle.dumps(held)) == held
    assert pickle.loads(pickle.dumps(group)) == group


def test_error_a_model_that_conflicts_with_the_context_is_refused_at_its_path() -> None:
    """A model read with a private `bytes`, given to consolidated metadata whose context reads the core `bytes`, is a conflict. The problem is at the entry's path, names the kind and the name, and tells the two definitions apart. The model is not silently read again."""
    child = ZarrV3ArrayMetadata(ARRAY, context=PRIVATE)
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(CORE_AND_EXTENSIONS_CONTEXT, a=child)
    (problem,) = raised.value.problems
    assert problem.loc == ("metadata", "a", "codecs", 0)
    assert problem.kind == "invalid_value"
    assert problem.message == (
        "expected a document read in the context of the consolidated metadata, got a model that "
        "reads the codec 'bytes' by ArrayBytesCodecDefinition(name='bytes') of EmptyConfiguration, which "
        "that context reads by ArrayBytesCodecDefinition(name='bytes') of BytesCodecConfiguration"
    )


def test_error_a_model_that_would_lose_a_meaning_is_refused_at_its_path() -> None:
    """A model read in a context that claims `zstd`, given to consolidated metadata whose context leaves `zstd` unclaimed, would lose information. It is refused, the same way a conflict is."""
    child = ZarrV3ArrayMetadata(WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(CORE_CONTEXT, a=child)
    (problem,) = raised.value.problems
    assert problem.loc == ("metadata", "a", "codecs", 1)
    assert problem.message.endswith("which that context leaves unclaimed")


def test_error_a_gain_that_surfaces_a_problem_is_reported_at_the_problem() -> None:
    """A model whose context left `zstd` unclaimed, given to consolidated metadata whose context claims it, is read again in that context. A level that the `zstd` definition refuses is reported as a problem at its location."""
    child = ZarrV3ArrayMetadata(WITH_LOOSE_ZSTD, context=CORE_CONTEXT)
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(CORE_AND_EXTENSIONS_CONTEXT, a=child)
    assert [problem.loc for problem in raised.value.problems] == [
        ("metadata", "a", "codecs", 1, "configuration", "level")
    ]


def test_the_reader_sees_models_as_the_constructor_does() -> None:
    """Given a member that lists models, `read_consolidated_metadata_v3` reads them the same way the constructor does, and holds the adopted model."""
    reading = read_consolidated_metadata_v3(
        {**INLINE, "metadata": {"a": ZarrV3ArrayMetadata(ARRAY)}}
    )
    assert reading.problems == ()
    assert reading.metadata is not None
    assert isinstance(reading.metadata.metadata["a"], ZarrV3ArrayMetadata)


def test_error_the_reader_reports_a_conflicting_model_as_the_constructor_does() -> None:
    """Given a member that lists a model which conflicts with the context, `read_consolidated_metadata_v3` reports the conflict at the entry's path, as the constructor refuses it."""
    member = {**INLINE, "metadata": {"a": ZarrV3ArrayMetadata(ARRAY, context=PRIVATE)}}
    reading = read_consolidated_metadata_v3(member)
    assert [problem.loc for problem in reading.problems] == [("metadata", "a", "codecs", 0)]
    assert reading.metadata is None


def test_a_group_writes_the_consolidated_metadata_it_is_given_in_its_own_context() -> None:
    """A `ZarrV3ConsolidatedMetadata` given to `replace` is written as its document. It does not bring its own context into the group: the group's `context` stays its own, and reading the written member in that context gives the models in it."""
    held = _consolidated(CORE_AND_EXTENSIONS_CONTEXT, a=ZarrV3ArrayMetadata(ARRAY))
    group = ZarrV3GroupMetadata.create_default(context=CORE_CONTEXT, attributes={"t": 1})
    updated = group.replace(consolidated_metadata=held)
    assert updated.context == CORE_CONTEXT
    assert updated.attributes == {"t": 1}
    assert updated.consolidated_metadata == held.to_json()
    again = ZarrV3ConsolidatedMetadata(updated.consolidated_metadata, context=updated.context)
    assert again.metadata["a"].context == CORE_CONTEXT
    assert again == held


def test_error_a_group_refuses_consolidated_metadata_that_conflicts_with_its_context() -> None:
    """A `ZarrV3ConsolidatedMetadata` read in another context is read again in the group's context before the group writes it, as a listing of node models is. A model read with a private `bytes` conflicts with the core `bytes` the group reads, so `replace` and `create_default` refuse it at the child's path."""
    held = _consolidated(PRIVATE, a=ZarrV3ArrayMetadata(ARRAY, context=PRIVATE))
    group = ZarrV3GroupMetadata.create_default(context=CORE_AND_EXTENSIONS_CONTEXT)
    for write in (
        lambda: group.replace(consolidated_metadata=held),
        lambda: ZarrV3GroupMetadata.create_default(
            context=CORE_AND_EXTENSIONS_CONTEXT, consolidated_metadata=held
        ),
        lambda: default_group_metadata_v3(
            context=CORE_AND_EXTENSIONS_CONTEXT, consolidated_metadata=held
        ),
    ):
        with pytest.raises(MetadataValidationError) as raised:
            write()
        assert [problem.loc for problem in raised.value.problems] == [
            ("consolidated_metadata", "metadata", "a", "codecs", 0)
        ]


def test_error_a_group_refuses_consolidated_metadata_that_would_lose_a_meaning() -> None:
    """A listing read in a context that claims `zstd`, given to a group whose context leaves `zstd` unclaimed, would lose information when the group's context reads it, so the group refuses it at the child's path."""
    held = _consolidated(CORE_AND_EXTENSIONS_CONTEXT, a=ZarrV3ArrayMetadata(WITH_ZSTD))
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3GroupMetadata.create_default(context=CORE_CONTEXT).replace(consolidated_metadata=held)
    assert [problem.loc for problem in raised.value.problems] == [
        ("consolidated_metadata", "metadata", "a", "codecs", 1)
    ]


@pytest.mark.parametrize(
    ("context", "found"),
    [
        (ZarrV3Context(), []),
        (CORE_CONTEXT, [("metadata", "g", "consolidated_metadata", "garbage")]),
    ],
    ids=["unclaimed", "claimed"],
)
def test_a_listed_group_s_listing_is_read_only_where_the_context_claims_it(
    context: ZarrV3Context, found: list[tuple[str | int, ...]]
) -> None:
    """A listed group's own `consolidated_metadata` is a listing only in a context that claims the member. In a context that leaves it unclaimed, the listed group keeps it as written, so the reader does not read it either, whatever it holds."""
    group = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": {"garbage": 1}}
    reading = read_consolidated_metadata_v3({**INLINE, "metadata": {"g": group}}, context=context)
    assert [problem.loc for problem in reading.problems if problem.kind == "unknown_key"] == found


def test_a_group_reads_its_listing_in_its_own_context() -> None:
    """`consolidated()` reads the documents a group's `consolidated_metadata` lists in the group's own context, so a child reads as the group's reader would read it, and returns None for a group that lists none."""
    group = ZarrV3GroupMetadata(_group_document(a=WITH_ZSTD), context=CORE_CONTEXT)
    listing = group.consolidated()
    assert listing is not None
    assert listing.context == CORE_CONTEXT
    assert listing.metadata["a"].context == CORE_CONTEXT
    assert listing == ZarrV3ConsolidatedMetadata(group.consolidated_metadata, context=CORE_CONTEXT)
    assert ZarrV3GroupMetadata.create_default().consolidated() is None


def test_error_a_group_s_listing_with_a_problem_is_located_in_the_group() -> None:
    """A group opens whatever its listing holds, but `consolidated()` reads every listed document, and raises their problems located in the group's document, under `consolidated_metadata`."""
    group = ZarrV3GroupMetadata(_group_document(a=WITH_LOOSE_ZSTD))
    with pytest.raises(MetadataValidationError) as raised:
        group.consolidated()
    assert [problem.loc for problem in raised.value.problems] == [
        ("consolidated_metadata", "metadata", "a", "codecs", 1, "configuration", "level")
    ]


@pytest.mark.parametrize("listing", [5, None], ids=["a-number", "null"])
def test_error_a_group_s_listing_that_is_not_an_object(listing: object) -> None:
    """In a context that leaves `consolidated_metadata` unclaimed, a group holding one that is not an object, a number or null, opens. The group still writes a listing, so `consolidated()` refuses it with an `invalid_type` problem located at the member, rather than answering that the group lists none."""
    group = ZarrV3GroupMetadata(
        {"zarr_format": 3, "node_type": "group", "consolidated_metadata": listing},
        context=ZarrV3Context(),
    )
    with pytest.raises(MetadataValidationError) as raised:
        group.consolidated()
    assert [(problem.loc, problem.kind, problem.message) for problem in raised.value.problems] == [
        (("consolidated_metadata",), "invalid_type", "expected an object")
    ]


def test_children_of_different_contexts_consolidate_in_their_union() -> None:
    """Children read in different contexts are consolidated in the union of their contexts. Each child refines into that context, and the consolidated metadata reads in it."""
    a = ZarrV3ArrayMetadata(ARRAY, context=CORE_CONTEXT)
    b = ZarrV3ArrayMetadata(WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    context = a.context.union(b.context)
    held = _consolidated(context, a=a, b=b)
    assert held.context == CORE_AND_EXTENSIONS_CONTEXT
    assert held.metadata["a"] == a
    assert held.metadata["b"] == b


def test_error_a_model_inside_a_listed_document_is_not_json() -> None:
    """Node models are taken only as the entries of consolidated metadata. A model inside a listed group's own listing is a value that is not JSON, and is refused there."""
    listed = _group_document(x=ZarrV3ArrayMetadata(ARRAY))
    reading = read_consolidated_metadata_v3({**INLINE, "metadata": {"a": listed, "a/x": ARRAY}})
    assert [(problem.loc, problem.kind) for problem in reading.problems] == [
        (("metadata", "a", "consolidated_metadata", "metadata", "x"), "invalid_type")
    ]


def test_error_a_model_listed_too_deep_is_refused_where_it_sits() -> None:
    """A model that is valid on its own, with attributes nested to the last level a reader walks, goes past the depth cap when listed as a document in consolidated metadata, which sits under a group's key. The reader and the constructor refuse it there, as a group refuses its document."""
    deep: list[object] = []
    for _ in range(JSON_DEPTH - 3):
        deep = [deep]
    child = ZarrV3ArrayMetadata({**ARRAY, "attributes": {"x": deep}})
    member = {**INLINE, "metadata": {"a": child}}
    reading = read_consolidated_metadata_v3(member)
    assert [problem.loc[:3] for problem in reading.problems] == [("metadata", "a", "attributes")]
    assert reading.metadata is None
    with pytest.raises(MetadataValidationError):
        ZarrV3ConsolidatedMetadata(member)
    assert [
        problem.loc[:4]
        for problem in read_group_metadata_v3(_group_document(a=child.to_json())).problems
    ] == [("consolidated_metadata", "metadata", "a", "attributes")]


def test_error_a_data_type_conflict_names_the_kind_and_the_written_name() -> None:
    """A conflict over a data type names the kind in words and the name as the document writes it (`r16`, which the `r*` definition claims). When the two definitions print the same, the message says that they differ."""
    strict = dataclasses.replace(
        RAW_BYTES_DATA_TYPE, fill_value_rules=lambda configuration, nested, value: iter(())
    )
    child = ZarrV3ArrayMetadata(
        {**ARRAY, "data_type": "r16", "fill_value": [0, 0], "codecs": ("bytes",)},
        context=CORE_CONTEXT.copy(update={"data_types": {**CORE_CONTEXT.data_types, "r*": strict}}),
    )
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(CORE_CONTEXT, a=child)
    (problem,) = raised.value.problems
    assert problem.loc == ("metadata", "a", "data_type")
    assert problem.message == (
        "expected a document read in the context of the consolidated metadata, got a model that "
        "reads the data type 'r16' by another definition than the one that context reads it by, "
        "DataTypeDefinition(name='r*') of RawBytesConfiguration"
    )


def test_error_a_conflict_between_definitions_alike_says_they_differ() -> None:
    """Two definitions of the same name that read the same TypedDict but have different rules are distinguished in the message by stating that they differ, since nothing else shows the difference."""
    strict = dataclasses.replace(GZIP_CODEC, rules=lambda configuration, nested: iter(()))
    child = ZarrV3ArrayMetadata(
        {**ARRAY, "codecs": ("bytes", {"name": "gzip", "configuration": {"level": 1}})},
        context=CORE_CONTEXT.copy(update={"codecs": {**CORE_CONTEXT.codecs, "gzip": strict}}),
    )
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(CORE_CONTEXT, a=child)
    (problem,) = raised.value.problems
    assert problem.message == (
        "expected a document read in the context of the consolidated metadata, got a model that "
        "reads the codec 'gzip' by another definition than the one that context reads it by, "
        "BytesBytesCodecDefinition(name='gzip') of GzipCodecConfiguration"
    )


def test_the_input_types_are_types_a_signature_can_hold() -> None:
    """`ZarrV3NodeMetadataInput` and `ZarrV3ConsolidatedMetadataInput` resolve to types, not strings, when a caller's `get_type_hints` reads them as annotations at run time."""

    def take(entry: ZarrV3NodeMetadataInput, member: ZarrV3ConsolidatedMetadataInput) -> None:
        pass

    hints = get_type_hints(take)
    assert {"entry", "member"} <= set(hints)
    assert not isinstance(hints["entry"], str)


def test_error_a_conflict_is_reported_before_what_the_re_read_finds() -> None:
    """A model read with the core `bytes` and an `endian`, given to consolidated metadata whose private `bytes` takes no configuration, is refused first for the conflict and then for the `endian` key that the private `bytes` does not accept. The cause is reported before its symptom."""
    child = ZarrV3ArrayMetadata(
        {**ARRAY, "codecs": ({"name": "bytes", "configuration": {"endian": "little"}},)}
    )
    with pytest.raises(MetadataValidationError) as raised:
        _consolidated(PRIVATE, a=child)
    assert [problem.loc for problem in raised.value.problems] == [
        ("metadata", "a", "codecs", 0),
        ("metadata", "a", "codecs", 0, "configuration", "endian"),
    ]
