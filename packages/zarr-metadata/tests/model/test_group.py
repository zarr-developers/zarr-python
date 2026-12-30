"""Tests for the group and consolidated metadata models in `zarr_metadata.model`."""

import copy
import dataclasses
import json
import pickle
from collections import UserDict
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.model._cases import mutate_nested_containers
from zarr_metadata._json import JSON_DEPTH, arrays_to_tuples, json_text
from zarr_metadata.definition import (
    EmptyConfiguration,
    Nested,
    UnclaimedDeclaration,
    resolve,
)
from zarr_metadata.model import (
    UNSET,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV2GroupMetadataReading,
    ZarrV2GroupMetadataUpdate,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    ZarrV3ArrayMetadataUpdate,
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
    ZarrV3GroupMetadataReading,
    ZarrV3GroupMetadataUpdate,
    ZarrV3UnknownNodeMetadataReading,
    node_metadata_from_json_v3,
    node_metadata_from_key_value_v3,
    read_consolidated_metadata_v3,
    read_group_metadata_v2,
    read_group_metadata_v3,
    read_node_metadata_v3,
)
from zarr_metadata.model._group_v3 import GroupMembersV3
from zarr_metadata.problems import MetadataValidationError, ValidationProblem
from zarr_metadata.v2.group import (
    ZarrV2GroupMetadataJSON,
    ZarrV2ZGroupJSON,
)
from zarr_metadata.v3 import ZarrV3NamedConfigJSON
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.codec.gzip import GZIP_CODEC, GzipCodecConfiguration
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    BytesBytesCodecDefinition,
    CodecDefinition,
    ZarrV3Context,
)
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata.typed_json import JSONValue

_INLINE_ENVELOPE: dict[str, Any] = {"kind": "inline", "must_understand": False}

# --- ZarrV3GroupMetadata ---------------------------------------------------


def test_group_v3_roundtrip() -> None:
    """A v3 group document round-trips through the model unchanged."""
    doc = {"zarr_format": 3, "node_type": "group", "attributes": {"a": (1, 2)}}
    model = ZarrV3GroupMetadata.from_json(doc)
    assert model.to_json() == doc


def test_group_v3_omits_empty_attributes() -> None:
    """to_json omits the attributes key when attributes is empty."""
    model = ZarrV3GroupMetadata.create_default()
    assert "attributes" not in model.to_json()


def test_group_v3_lists_become_tuples() -> None:
    """from_json converts JSON arrays in attributes to tuples."""
    doc = {"zarr_format": 3, "node_type": "group", "attributes": {"a": [1, 2]}}
    model = ZarrV3GroupMetadata.from_json(doc)
    assert model.attributes == {"a": (1, 2)}


def test_group_v3_extra_fields_roundtrip() -> None:
    """Unknown top-level keys land in extra_fields and reappear in to_json."""
    doc = {
        "zarr_format": 3,
        "node_type": "group",
        "my_extension": {"name": "thing", "must_understand": False},
    }
    model = ZarrV3GroupMetadata.from_json(doc)
    assert model.extra_fields["my_extension"].to_json() == {
        "my_extension": {"name": "thing", "must_understand": False}
    }
    assert model.to_json() == doc


def test_group_v3_json_extra_field_roundtrips_as_must_understand() -> None:
    """A non-object extra field is preserved and implicitly requires understanding."""
    doc = {"zarr_format": 3, "node_type": "group", "ext": [1, 2]}
    model = ZarrV3GroupMetadata.from_json(doc)
    assert model.to_json()["ext"] == (1, 2)
    assert model.must_understand_fields == {"ext": (1, 2)}


def test_group_v3_missing_required_key() -> None:
    """`ZarrV3GroupMetadata.from_json` reports each missing required key."""
    with pytest.raises(MetadataValidationError, match="node_type"):
        ZarrV3GroupMetadata.from_json({"zarr_format": 3})


def test_group_v3_bad_attributes() -> None:
    """`ZarrV3GroupMetadata.from_json` rejects a non-mapping attributes value."""
    with pytest.raises(MetadataValidationError, match="attributes"):
        ZarrV3GroupMetadata.from_json({"zarr_format": 3, "node_type": "group", "attributes": 5})


@pytest.mark.parametrize(
    ("document", "read"),
    [
        pytest.param(
            {"zarr_format": 2.0},
            read_group_metadata_v2,
            id="v2",
        ),
        pytest.param(
            {"zarr_format": 3.0, "node_type": "group"},
            read_group_metadata_v3,
            id="v3",
        ),
    ],
)
def test_group_zarr_format_rejects_float(
    document: object,
    read: Callable[[object], ZarrV2GroupMetadataReading | ZarrV3GroupMetadataReading],
) -> None:
    """Integer-valued floats do not satisfy integer format literals. The float is the wrong type, as `4.0` is in `shape` and `1.0` in a codec's integer literal."""
    problems = read(document).problems
    assert [(p.loc, p.kind) for p in problems] == [(("zarr_format",), "invalid_type")]


def _v2_consolidated_problems(document: object) -> list[tuple[tuple[str | int, ...], str]]:
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV2ConsolidatedMetadata.from_json(document)
    return [(p.loc, p.kind) for p in raised.value.problems]


def _v3_declaration_problems(declaration: object) -> list[tuple[tuple[str | int, ...], str]]:
    return [
        (p.loc, p.kind)
        for p in resolve(declaration, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[1]
    ]


@pytest.mark.parametrize(
    ("problems", "expected"),
    [
        (
            lambda: [
                (p.loc, p.kind) for p in read_group_metadata_v2({"zarr_format": 2, "x": 1}).problems
            ],
            [(("x",), "unknown_key")],
        ),
        (
            lambda: _v2_consolidated_problems(
                {"zarr_consolidated_format": 1, "metadata": {}, "x": 1}
            ),
            [(("x",), "unknown_key")],
        ),
        (
            lambda: [
                (p.loc, p.kind)
                for p in read_group_metadata_v3(
                    _group(consolidated_metadata={**_inline(), "x": 1})
                ).problems
            ],
            [(("consolidated_metadata", "x"), "unknown_key")],
        ),
        (
            lambda: _v3_declaration_problems(
                {"name": "gzip", "configuration": {"level": 1}, "x": 1}
            ),
            [(("x",), "unknown_key")],
        ),
        (
            lambda: _v3_declaration_problems(
                {"name": "gzip", "configuration": {"level": 1, "x": 1}}
            ),
            [(("configuration", "x"), "unknown_key")],
        ),
    ],
    ids=["v2-group", "v2-consolidated", "v3-consolidated", "v3-declaration", "v3-configuration"],
)
def test_a_member_a_closed_object_does_not_declare_is_an_unknown_key(
    problems: Callable[[], list[tuple[tuple[str | int, ...], str]]],
    expected: list[tuple[tuple[str | int, ...], str]],
) -> None:
    # This holds at any location, so a reader that tolerates keys another
    # writer added (such as NCZarr's `_nczarr_*` keys) can filter by kind.
    assert problems() == expected


@pytest.mark.parametrize(
    "document_type",
    [ZarrV2ZGroupJSON, ZarrV2GroupMetadataJSON],
    ids=lambda document_type: document_type.__name__,
)
def test_v2_group_document_types_are_closed(document_type: type) -> None:
    """`.zgroup` "Other keys MUST NOT be present": the validator refuses them, and
    the types are closed to match."""
    assert getattr(document_type, "__closed__", None) is True


@pytest.mark.parametrize(
    ("model", "document"),
    [
        pytest.param(ZarrV2GroupMetadata, {"zarr_format": 2}, id="v2"),
        pytest.param(
            ZarrV3GroupMetadata,
            {"zarr_format": 3, "node_type": "group"},
            id="v3",
        ),
    ],
)
def test_group_model_materializes_abstract_mapping(
    model: type[ZarrV2GroupMetadata | ZarrV3GroupMetadata], document: dict[str, object]
) -> None:
    """A group model read from an abstract mapping writes the declared concrete TypedDict shape."""
    written = model.from_json(UserDict(document)).to_json()

    assert type(written) is dict
    assert written == document


def test_group_model_materializes_abstract_nested_json() -> None:
    """A group model reads an abstract sequence nested in its document, and writes it as a tuple."""
    v3 = {"zarr_format": 3, "node_type": "group", "extension": range(2)}
    v2 = {"zarr_format": 2, "attributes": {"values": range(2)}}

    assert ZarrV3GroupMetadata.from_json(v3).to_json()["extension"] == (0, 1)
    assert ZarrV2GroupMetadata.from_json(v2).to_json().get("attributes") == {"values": (0, 1)}


def test_group_v3_extension_fields_are_validated() -> None:
    """Group extension payloads must be JSON values with a must-understand flag."""
    doc = {
        "zarr_format": 3,
        "node_type": "group",
        "ext": {"must_understand": False, "payload": object()},
    }
    assert [(problem.loc, problem.kind) for problem in read_group_metadata_v3(doc).problems] == [
        (("ext", "payload"), "invalid_type")
    ]


def test_group_v3_key_value_roundtrip() -> None:
    """from_key_value(to_key_value()) is the identity for v3 groups."""
    model = ZarrV3GroupMetadata.create_default(attributes={"a": 1})
    assert ZarrV3GroupMetadata.from_key_value(model.to_key_value()) == model


def test_group_v3_replace() -> None:
    """`replace` replaces the given fields and returns a new instance."""
    base = ZarrV3GroupMetadata.create_default()
    updated = base.replace(attributes={"a": 1})
    assert updated.attributes == {"a": 1}
    assert base.attributes == {}


# --- ZarrV2GroupMetadata ---------------------------------------------------


def test_a_v2_group_nested_as_deep_as_a_reader_walks_is_read_and_written() -> None:
    """Previously, the v2 group was copied with `copy.deepcopy`, which uses two stack frames per level, and it overflowed on documents that its validator accepts."""
    attributes: dict[str, object] = {}
    for _ in range(JSON_DEPTH - 2):
        attributes = {"x": attributes}
    document = {"zarr_format": 2, "attributes": attributes}
    assert read_group_metadata_v2(document).problems == ()
    model = ZarrV2GroupMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    assert ZarrV2GroupMetadata.from_key_value(model.to_key_value()) == model
    assert pickle.loads(pickle.dumps(model)) == model
    assert copy.deepcopy(model) == model
    problems = read_group_metadata_v2({**document, "attributes": {"x": attributes}}).problems
    assert [(problem.kind, len(problem.loc)) for problem in problems] == [
        ("invalid_value", JSON_DEPTH)
    ]


def _chain_of_groups(documents: int) -> dict[str, object]:
    """Return a group whose consolidated metadata holds a group, which holds a group, and so on, with `documents` groups below the root. Each group lists only the next one. Each document is three levels below the document that holds it."""
    document: dict[str, object] = {"zarr_format": 3, "node_type": "group"}
    for _ in range(documents):
        document = {
            "zarr_format": 3,
            "node_type": "group",
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": False,
                "metadata": {"a": document},
            },
        }
    return document


def test_a_chain_of_consolidated_groups_is_bounded_by_the_levels_a_reader_walks() -> None:
    """Each document is read from its location in the input document, so a chain is bounded like any other nesting: by a group, which refines its consolidated metadata without reading the documents, and by the consolidated metadata, which reads each document. Previously the reader used three stack frames per document with no bound, and a 20 KB chain overflowed."""
    depth = f"nested deeper than the {JSON_DEPTH} levels a reader walks"
    deepest = (JSON_DEPTH - 1) // 3
    assert read_group_metadata_v3(_chain_of_groups(deepest)).problems == ()
    member = _chain_of_groups(deepest)["consolidated_metadata"]
    problems = read_consolidated_metadata_v3(member).problems
    assert all(len(problem.loc) < JSON_DEPTH - 1 for problem in problems)
    assert {problem.message for problem in problems} == {
        'expected a node the group lists, got "/a/a", which "/a" lists alone'
    }
    for documents in (deepest + 1, 350):
        chain = _chain_of_groups(documents)
        assert [
            (len(problem.loc), problem.message)
            for problem in read_group_metadata_v3(chain).problems
        ] == [(JSON_DEPTH, depth)]
        problems = read_consolidated_metadata_v3(chain["consolidated_metadata"]).problems
        # Located in the member, one level below the group document.
        assert [
            (len(problem.loc) + 1, problem.message)
            for problem in problems
            if len(problem.loc) + 1 >= JSON_DEPTH
        ] == [(JSON_DEPTH, depth)]


def test_a_consolidated_document_is_read_from_where_it_sits() -> None:
    """A consolidated document's levels are counted from the root of the input document. So a document that `read_node_metadata_v3` accepts on its own can be too deep when nested. A group refuses each container past the cap, and so does its consolidated metadata, read on its own, at the same place in each document."""
    depth = f"nested deeper than the {JSON_DEPTH} levels a reader walks"

    def nested(levels: int) -> dict[str, object]:
        value: dict[str, object] = {}
        for _ in range(levels):
            value = {"x": value}
        return value

    # A document is three levels down. Its attribute, or a member of an
    # extra field, is two more levels down.
    group = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"a": nested(JSON_DEPTH - 4)},
        "acme_extra": {"must_understand": False, "a": nested(JSON_DEPTH - 4)},
    }
    array = {
        **ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(),
        "data_type": "acme.deep",
        "fill_value": {"a": nested(JSON_DEPTH - 4)},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "acme.x", "configuration": {"y": nested(JSON_DEPTH - 6)}},
        ],
    }
    assert read_node_metadata_v3(group).problems == ()
    assert read_node_metadata_v3(array).problems == ()
    member = {"kind": "inline", "must_understand": False, "metadata": {"g": group, "h": array}}
    document = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": member}
    assert [
        (len(problem.loc), problem.message) for problem in read_group_metadata_v3(document).problems
    ] == [(JSON_DEPTH, depth)] * 4
    # Located in the member, one level below the group document.
    assert [
        (problem.loc[:4], len(problem.loc) + 1)
        for problem in read_consolidated_metadata_v3(member).problems
    ] == [
        (("metadata", "g", "attributes", "a"), JSON_DEPTH),
        (("metadata", "g", "acme_extra", "a"), JSON_DEPTH),
        (("metadata", "h", "fill_value", "a"), JSON_DEPTH),
        (("metadata", "h", "codecs", 1), JSON_DEPTH),
    ]


def test_a_document_a_level_before_the_cap_holds_its_scalars_and_nothing_else() -> None:
    """Each container member is past the cap. It is checked at its location before it is walked, as `refine_json` of the whole document would check it. The scalars are read."""
    depth = f"nested deeper than the {JSON_DEPTH} levels a reader walks"

    def a_level_before_the_cap(document: dict[str, object]) -> dict[str, object]:
        for _ in range((JSON_DEPTH - 1) // 3):
            document = {
                "zarr_format": 3,
                "node_type": "group",
                "consolidated_metadata": {
                    "kind": "inline",
                    "must_understand": False,
                    "metadata": {"a": document},
                },
            }
        return document

    scalars: dict[str, object] = {"zarr_format": 3, "node_type": "group"}
    problems = read_group_metadata_v3(a_level_before_the_cap(scalars)).problems
    assert all(len(problem.loc) < JSON_DEPTH for problem in problems)
    array = ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json()
    for document in ({**scalars, "attributes": {"a": 1}}, dict(array)):
        containers = sorted(
            key for key, item in document.items() if isinstance(item, (dict, list, tuple))
        )
        assert len(containers) != 0
        problems = read_group_metadata_v3(a_level_before_the_cap(document)).problems
        assert sorted(
            (problem.loc[-1], len(problem.loc), problem.message)
            for problem in problems
            if len(problem.loc) >= JSON_DEPTH
        ) == [(key, JSON_DEPTH, depth) for key in containers]


def test_a_listing_key_too_long_to_write_is_shown_by_its_size(
    interpreter_writes_4300_digits: None,
) -> None:
    member = {"kind": "inline", "must_understand": False, "metadata": {10**5000: 1}}
    (problem,) = read_consolidated_metadata_v3(member).problems
    assert problem.message == f"non-string key an integer of {(10**5000).bit_length()} bits"


def test_a_group_reads_the_documents_it_holds_from_where_they_sit() -> None:
    """A child that is valid on its own, nested to the last level a reader walks, is three levels deeper when a group holds it as a document. The group's read refuses it at the cap, as the validator does. The consolidated member, read on its own, also refuses it, counting from its location under the group's key."""
    # On its own, the innermost object is at the last level a reader walks.
    # As a document held by a group, it is three levels deeper.
    nested: dict[str, object] = {}
    for _ in range(JSON_DEPTH - 3):
        nested = {"x": nested}
    child = ZarrV3GroupMetadata.from_json(
        {"zarr_format": 3, "node_type": "group", "attributes": {"a": nested}}
    )
    written = {
        **ZarrV3GroupMetadata.create_default().to_json(),
        "consolidated_metadata": {**_INLINE_ENVELOPE, "metadata": {"a": child.to_json()}},
    }
    depth = f"nested deeper than the {JSON_DEPTH} levels a reader walks"
    assert [(len(p.loc), p.message) for p in read_group_metadata_v3(written).problems] == [
        (JSON_DEPTH, depth)
    ]
    with pytest.raises(MetadataValidationError):
        ZarrV3GroupMetadata.from_json(written)
    with pytest.raises(MetadataValidationError):
        ZarrV3ConsolidatedMetadata.from_json(written["consolidated_metadata"])


def test_a_v2_consolidated_document_is_read_to_the_levels_a_reader_walks() -> None:
    """An entry past the cap is reported as the depth problem, not as `RecursionError`. Previously, the whole document was normalized first, using one stack frame per level with no bound, before any entry was refined."""

    def nested(levels: int) -> dict[str, object]:
        value: dict[str, object] = {}
        for _ in range(levels):
            value = {"x": value}
        return value

    # An entry is two levels down, and its innermost object is at the last
    # level a reader walks.
    document = {"zarr_consolidated_format": 1, "metadata": {"a/.zattrs": nested(JSON_DEPTH - 3)}}
    model = ZarrV2ConsolidatedMetadata.from_json(document)
    assert json_text(model.to_json()) == json_text(cast("JSONValue", document))
    for levels in (JSON_DEPTH - 2, 2000):
        deeper = {**document, "metadata": {"a/.zattrs": nested(levels)}}
        with pytest.raises(MetadataValidationError) as raised:
            ZarrV2ConsolidatedMetadata.from_json(deeper)
        assert [(len(p.loc), p.kind) for p in raised.value.problems] == [
            (JSON_DEPTH, "invalid_value")
        ]


def test_group_v2_key_value_split() -> None:
    """v2 to_key_value writes .zgroup and .zattrs; from_key_value merges them."""
    model = ZarrV2GroupMetadata.create_default(attributes={"a": 1})
    kv = model.to_key_value()
    assert set(kv) == {".zgroup", ".zattrs"}
    assert json.loads(kv[".zgroup"]) == {"zarr_format": 2}
    assert ZarrV2GroupMetadata.from_key_value(kv) == model


@pytest.mark.parametrize(
    ("extra_key", "kind"), [("attributes", "invalid_value"), ("vendor_extension", "unknown_key")]
)
def test_v2_group_from_key_value_rejects_zgroup_extra_members(extra_key: str, kind: str) -> None:
    """Raw `.zgroup` documents reject every non-spec member. `attributes` is not unknown, but belongs in `.zattrs`."""
    doc: dict[str, object] = {"zarr_format": 2, extra_key: {}}

    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2GroupMetadata.from_key_value({".zgroup": json.dumps(doc).encode()})

    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((".zgroup", extra_key), kind)
    ]


def test_group_v2_zattrs_presence_round_trips() -> None:
    """A v2 group with no .zattrs file has empty attributes and emits no
    .zattrs; an explicit empty .zattrs stays a file, so the stores remain
    distinct through a round-trip. Both mean no attributes, so the models
    are equal, with equal hashes, and refine each other, as a v3 group with
    and without an empty `attributes` do."""
    absent = ZarrV2GroupMetadata.from_key_value({".zgroup": b'{"zarr_format": 2}'})
    assert absent.attributes == {}
    assert ".zattrs" not in absent.to_key_value()
    explicit = ZarrV2GroupMetadata.from_key_value(
        {".zgroup": b'{"zarr_format": 2}', ".zattrs": b"{}"}
    )
    assert explicit.attributes == {}
    assert ".zattrs" in explicit.to_key_value()
    assert absent == explicit
    assert hash(absent) == hash(explicit)
    assert absent.refines(explicit)
    assert explicit.refines(absent)


def test_group_v2_json_roundtrip() -> None:
    """A merged-form v2 group document round-trips through the model unchanged."""
    doc = {"zarr_format": 2, "attributes": {"a": 1}}
    model = ZarrV2GroupMetadata.from_json(doc)
    assert model.to_json() == doc


def test_group_v2_omits_empty_attributes() -> None:
    """to_json omits the attributes key when attributes is empty."""
    assert "attributes" not in ZarrV2GroupMetadata.create_default().to_json()


def test_group_v2_not_a_mapping() -> None:
    """`ZarrV2GroupMetadata.from_json` rejects a non-mapping document."""
    with pytest.raises(MetadataValidationError, match="expected an object"):
        ZarrV2GroupMetadata.from_json([1, 2, 3])


def test_group_v2_missing_required_key() -> None:
    """`ZarrV2GroupMetadata.from_json` reports a missing zarr_format key."""
    with pytest.raises(MetadataValidationError, match="zarr_format"):
        ZarrV2GroupMetadata.from_json({})


# --- Update TypedDict drift guards ------------------------------------------


def test_group_replace_keys_match_settable_model_fields() -> None:
    """The v2 group `Update` TypedDict lists exactly the settable model fields.

    Guards against drift: adding/removing a settable field on the model
    without updating its `Update` TypedDict fails here.
    """
    assert set(ZarrV2GroupMetadataUpdate.__annotations__) == {"attributes"}


def test_replace_takes_every_member_of_the_document_it_may_change() -> None:
    """Each v3 model's `replace` takes every member of its document except `zarr_format` and `node_type`, which it cannot change, and `extra_fields`, which holds the members the spec does not define. A group's `replace` also declares `consolidated_metadata`, which the document type leaves to its extra items, because `replace` accepts node models there."""
    fixed = {"zarr_format", "node_type"}
    for update, document, declared in (
        (ZarrV3ArrayMetadataUpdate, ZarrV3ArrayMetadataJSON, {"extra_fields"}),
        (
            ZarrV3GroupMetadataUpdate,
            ZarrV3GroupMetadataJSON,
            {"consolidated_metadata", "extra_fields"},
        ),
    ):
        assert set(update.__annotations__) == (set(document.__annotations__) - fixed) | declared


# --- ZarrV3ConsolidatedMetadata --------------------------------------------


def test_consolidated_v3_roundtrip() -> None:
    """A v3 group with inline consolidated metadata round-trips, holding the member as written. Read on its own, the member holds an array model and a group model."""
    child = ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json()
    doc = {
        "zarr_format": 3,
        "node_type": "group",
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": False,
            "metadata": {"a": child, "g": {"zarr_format": 3, "node_type": "group"}},
        },
    }
    model = ZarrV3GroupMetadata.from_json(doc)
    assert model.to_json() == doc
    assert model.consolidated_metadata == doc["consolidated_metadata"]
    held = ZarrV3ConsolidatedMetadata(model.consolidated_metadata)
    assert isinstance(held.metadata["a"], ZarrV3ArrayMetadata)
    assert isinstance(held.metadata["g"], ZarrV3GroupMetadata)


def test_error_consolidated_v3_must_understand_is_not_a_member_to_set() -> None:
    """`must_understand` is always `False`, as `kind` is always `"inline"`, so the constructor does not take it as an argument."""
    with pytest.raises(TypeError, match="must_understand"):
        cast("Any", ZarrV3ConsolidatedMetadata)(must_understand=True, metadata={})


def test_consolidated_v3_from_json_must_understand_true_rejected() -> None:
    """from_json rejects a consolidated document carrying must_understand=true."""
    with pytest.raises(MetadataValidationError, match="must_understand"):
        ZarrV3ConsolidatedMetadata.from_json(
            {"kind": "inline", "must_understand": True, "metadata": {}}
        )


def test_consolidated_v3_entry_without_node_type_rejected() -> None:
    """from_json rejects a consolidated entry lacking a recognizable node_type."""
    with pytest.raises(MetadataValidationError, match="node_type"):
        ZarrV3ConsolidatedMetadata.from_json(
            {"kind": "inline", "must_understand": False, "metadata": {"a": {"zarr_format": 3}}}
        )


def test_consolidated_v3_not_a_mapping() -> None:
    """from_json rejects a non-mapping consolidated document."""
    with pytest.raises(MetadataValidationError, match="expected an object"):
        ZarrV3ConsolidatedMetadata.from_json(5)


# --- read_group_metadata_v3 ------------------------------------------------

LITTLE: ZarrV3NamedConfigJSON = {"name": "bytes", "configuration": {"endian": "little"}}
GZIP_99 = {"name": "gzip", "configuration": {"level": 99}}

A: tuple[str, ...] = ("metadata", "a")
"""The location, in a `consolidated_metadata` member, of the document at path `a`."""


def _array(**members: object) -> dict[str, object]:
    return {**ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json(), **members}


def _inline(**documents: object) -> dict[str, object]:
    return {"kind": "inline", "must_understand": False, "metadata": documents}


def _group(**members: object) -> dict[str, object]:
    return {"zarr_format": 3, "node_type": "group", **members}


def test_error_a_consolidated_envelope_reports_the_members_it_lacks_in_its_order() -> None:
    document = _group(consolidated_metadata={"kind": "inline"})
    assert [(p.loc, p.kind) for p in read_group_metadata_v3(document).problems] == [
        (("consolidated_metadata", "must_understand"), "missing_key"),
        (("consolidated_metadata", "metadata"), "missing_key"),
    ]


ACME_X = BytesBytesCodecDefinition(name="acme.x", configuration=EmptyConfiguration, size="dynamic")


def test_group_replace_keeps_the_documents_it_holds() -> None:
    """`replace` does not read the consolidated documents again: a child read in an extended context keeps each declaration as it was read, and the group keeps its context."""
    context = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(codecs=[ACME_X]))
    child = ZarrV3ArrayMetadata.create_default(
        context=context, shape=(4,), codecs=(LITTLE, {"name": "acme.x"})
    )
    group = ZarrV3GroupMetadata.create_default(
        context=context,
        consolidated_metadata={**_INLINE_ENVELOPE, "metadata": {"a": child.to_json()}},
    )
    updated = group.replace(attributes={"k": 1})
    assert updated.attributes == {"k": 1}
    assert updated.context == context
    assert updated.consolidated_metadata == group.consolidated_metadata


def test_group_replace_writes_the_consolidated_metadata_it_is_given() -> None:
    """`replace` takes consolidated metadata as a document writes it, or as a `ZarrV3ConsolidatedMetadata`, whose document it writes; the group holds the same member either way. `UNSET` removes it. `zstd` is an extension, so `CORE_CONTEXT` leaves it unclaimed, and the member read in the group's context holds it as unclaimed."""
    zstd = {"name": "zstd", "configuration": {"level": 3, "checksum": False}}
    member = cast("Any", _inline(a=_array(codecs=[LITTLE, zstd])))
    held = ZarrV3ConsolidatedMetadata(member, context=CORE_CONTEXT)
    child = held.metadata["a"]
    assert isinstance(child, ZarrV3ArrayMetadata)
    assert isinstance(child.codecs[1], UnclaimedDeclaration)
    group = ZarrV3GroupMetadata.create_default(context=CORE_CONTEXT)
    updated = group.replace(consolidated_metadata=held)
    assert updated.consolidated_metadata == held.to_json()
    assert updated == group.replace(consolidated_metadata=member)
    assert ZarrV3ConsolidatedMetadata(updated.consolidated_metadata, context=CORE_CONTEXT) == held
    removed = updated.replace(consolidated_metadata=UNSET)
    assert removed.consolidated_metadata is UNSET


def _declarations_of_an_array(*at: str | int) -> list[tuple[str | int, ...]]:
    """Return the locations of a default array's declarations, under `at`."""
    points = ("data_type", "chunk_grid", "chunk_key_encoding")
    return [*((*at, point) for point in points), (*at, "codecs", 0)]


@pytest.mark.parametrize(
    ("member", "paths", "locs"),
    [
        (_inline(a=_array(), g=_group()), ["a", "g"], _declarations_of_an_array(*A)),
        # Every node below the group, including one below another group, at its path.
        (
            _inline(g=_group(), **{"g/b": _array()}),
            ["g", "g/b"],
            _declarations_of_an_array("metadata", "g/b"),
        ),
        # A group's consolidated metadata inside another group's, listing a node
        # the outer group also lists. The listed group's own listing is
        # checked against the outer one, and its documents are not models
        # of the outer member. The listed group's member is its extra field,
        # which `CORE_CONTEXT` reads as an envelope.
        (
            _inline(g=_group(consolidated_metadata=_inline(b=_array())), **{"g/b": _array()}),
            ["g", "g/b"],
            [
                ("metadata", "g", "consolidated_metadata"),
                *_declarations_of_an_array("metadata", "g/b"),
            ],
        ),
    ],
    ids=["an-array-and-a-group", "paths", "nested"],
)
def test_consolidated_metadata_reads_each_document_it_lists(
    member: dict[str, object], paths: list[str], locs: list[tuple[str | int, ...]]
) -> None:
    """`read_consolidated_metadata_v3` reads each document a member lists as the node its `node_type` declares, and the reading's declarations are each listed array's declarations, located in the member. The model equals the one the constructor builds."""
    reading = read_consolidated_metadata_v3(member)
    assert reading.problems == ()
    assert reading.metadata is not None
    assert list(reading.metadata.metadata) == paths
    assert [loc for loc, _ in reading.declarations()] == locs
    assert reading.metadata == ZarrV3ConsolidatedMetadata(member)


@pytest.mark.parametrize(
    ("path", "fault"),
    [
        ("", "is the group's own"),
        ("/a", 'starts with "/"'),
        ("a/", 'ends with "/"'),
        ("a//b", 'holds an empty name between two "/"'),
        (".", 'holds ".", a name that is periods alone'),
        ("a/../b", 'holds "..", a name that is periods alone'),
        ("__a", 'holds "__a", a name that starts with the reserved "__"'),
        ("zarr.json", 'holds "zarr.json", a name that is the reserved "zarr.json"'),
    ],
)
def test_error_a_document_in_consolidated_metadata_is_at_a_node_s_path_below_the_group(
    path: str, fault: str
) -> None:
    # A path is node names joined by "/", as the reference implementation
    # stores it. The group's own path, "/", and this path make the node's path.
    member = _inline(**{path: _group()})
    message = f"expected the path of a node below the group, got {json.dumps(path)}, which {fault}"
    assert read_consolidated_metadata_v3(member).problems == (
        ValidationProblem(("metadata", path), message, "invalid_value"),
    )


@pytest.mark.parametrize(
    ("documents", "path"),
    [
        ({"a": _array(), "a/b": _group()}, "a/b"),
        # No number of missing groups between them would make this valid.
        ({"a": _array(), "a/b/c": _array()}, "a/b/c"),
    ],
    ids=["child", "descendant"],
)
def test_error_no_document_in_consolidated_metadata_is_below_an_array(
    documents: dict[str, object], path: str
) -> None:
    # "Group nodes may have children but array nodes may not." The message
    # names each node by its path in the hierarchy below the group.
    member = _inline(**documents)
    message = f'expected a node below a group, got "/{path}", below the array "/a"'
    assert read_consolidated_metadata_v3(member).problems == (
        ValidationProblem(("metadata", path), message, "invalid_value"),
    )


def test_a_document_of_no_node_type_is_taken_as_a_group_s() -> None:
    # The document's own problem is reported at its location, and the nodes
    # below it are not refused because of it.
    member = _inline(a={"zarr_format": 3, "node_type": "x"}, **{"a/b": _array()})
    assert [(p.loc, p.kind) for p in read_consolidated_metadata_v3(member).problems] == [
        ((*A, "node_type"), "invalid_value")
    ]


def test_error_consolidated_metadata_holds_the_group_holding_each_document() -> None:
    # The nearest missing group above a node is reported once, with a count
    # of the missing groups above it, up to the group that holds the documents.
    member = _inline(**{"a/b/c": _array(), "a/b/d": _array()})
    assert [(p.loc, p.message, p.kind) for p in read_consolidated_metadata_v3(member).problems] == [
        (
            ("metadata", "a/b"),
            'missing the group holding "/a/b/c", and 1 group above it',
            "missing_key",
        ),
    ]


def test_error_a_consolidated_metadata_key_that_is_not_a_string() -> None:
    listing: dict[object, object] = {"a": _array(), 1: _array()}
    document = _group(consolidated_metadata={**_inline(), "metadata": listing})
    assert [(p.loc, p.kind) for p in read_group_metadata_v3(document).problems] == [
        (("consolidated_metadata", "metadata"), "invalid_type")
    ]


NESTED = ("metadata", "g", "consolidated_metadata", "metadata")
"""The location, in the outer member, of the own listing of the group at `g`."""


@pytest.mark.parametrize(
    ("listed", "flat", "expected"),
    [
        # What a listed group lists itself is also listed by the outer group.
        ({"b": _array()}, {"g/b": _array()}, []),
        # The reference reader keeps the flat listing, so it would drop a
        # node that only the listed group lists.
        (
            {"b": _array()},
            {},
            [
                (
                    (*NESTED, "b"),
                    'expected a node the group lists, got "/g/b", which "/g" lists alone',
                    "invalid_value",
                )
            ],
        ),
        # The two listings also must not disagree on a node's type.
        (
            {"b": _array()},
            {"g/b": _group()},
            [
                (
                    (*NESTED, "b"),
                    'expected a group, as the group lists "/g/b", got an array',
                    "invalid_value",
                )
            ],
        ),
        # A deeper listing is checked against the listing that holds it, when
        # that listing is read. The problem is located in that listing.
        (
            {"h": _group(consolidated_metadata=_inline(x=_array()))},
            {"g/h": _group()},
            [
                (
                    (*NESTED, "h", "consolidated_metadata", "metadata", "x"),
                    'expected a node the group lists, got "/h/x", which "/h" lists alone',
                    "invalid_value",
                )
            ],
        ),
    ],
    ids=["agreeing", "listed-alone", "contradicting", "deeper"],
)
def test_a_listed_group_s_own_listing_lists_what_the_group_lists(
    listed: dict[str, object],
    flat: dict[str, object],
    expected: list[tuple[tuple[str, ...], str, str]],
) -> None:
    """A group listed in consolidated metadata may list nodes of its own, and each must be listed by the outer member too, with the same node type. A group holding the member does not read the listings, so it reads without problems."""
    member = _inline(g=_group(consolidated_metadata=_inline(**listed)), **flat)
    problems = read_consolidated_metadata_v3(member).problems
    assert [(p.loc, p.message, p.kind) for p in problems] == expected
    assert read_group_metadata_v3(_group(consolidated_metadata=member)).problems == ()


def test_each_document_its_consolidated_metadata_holds_is_read_once() -> None:
    """A group does not read the documents its consolidated metadata lists. Reading the member reads each of them once."""
    reads: list[GzipCodecConfiguration] = []

    def counted(
        configuration: GzipCodecConfiguration, nested: Nested
    ) -> Iterator[ValidationProblem]:
        reads.append(configuration)
        yield from ()

    context = CORE_AND_EXTENSIONS_CONTEXT.copy(
        update={
            "codecs": {
                **CORE_AND_EXTENSIONS_CONTEXT.codecs,
                "gzip": dataclasses.replace(GZIP_CODEC, rules=counted),
            }
        }
    )
    array = _array(codecs=[LITTLE, {"name": "gzip", "configuration": {"level": 5}}])
    member = _inline(a=array)
    assert (
        read_group_metadata_v3(_group(consolidated_metadata=member), context=context).problems == ()
    )
    assert reads == []
    assert read_consolidated_metadata_v3(member, context=context).problems == ()
    assert reads == [{"level": 5}]
    ZarrV3ConsolidatedMetadata(member, context=context)
    assert len(reads) == 2


def test_error_a_group_document_that_is_not_an_object_reads_as_nothing() -> None:
    not_an_object = ValidationProblem((), "expected an object", "invalid_type")
    assert read_group_metadata_v3([1]) == ZarrV3GroupMetadataReading(problems=(not_an_object,))


def test_error_a_group_document_with_a_problem_reads_as_no_model() -> None:
    """A group document with a problem of its own reads as its problems and no model."""
    reading = read_group_metadata_v3(
        _group(attributes=5, consolidated_metadata=_inline(a=_array()))
    )
    assert [(p.loc, p.kind) for p in reading.problems] == [(("attributes",), "invalid_type")]
    assert reading.metadata is None


@pytest.mark.parametrize(
    ("member", "problems"),
    [
        (
            _inline(a=_array(codecs=[LITTLE, GZIP_99]), b=_array()),
            [((*A, "codecs", 1, "configuration", "level"), "invalid_value")],
        ),
        # A document with no node type is read as no node, and nothing else in it is read.
        (_inline(a={"zarr_format": 3}), [((*A, "node_type"), "missing_key")]),
    ],
    ids=["a-document", "no-node-type"],
)
def test_error_consolidated_metadata_with_a_problem_reads_as_no_model(
    member: dict[str, object], problems: list[tuple[tuple[str | int, ...], str]]
) -> None:
    """A problem in a listed document is a problem of the member, located at the document's path, and the reading holds no model. The group holding the member has no problem."""
    reading = read_consolidated_metadata_v3(member)
    assert [(p.loc, p.kind) for p in reading.problems] == problems
    assert reading.metadata is None
    assert read_group_metadata_v3(_group(consolidated_metadata=member)).problems == ()


# --- read_node_metadata_v3 -------------------------------------------------


@pytest.mark.parametrize(
    ("document", "reading", "problems"),
    [
        (_array(), ZarrV3ArrayMetadataReading, []),
        (_group(attributes={"a": 1}), ZarrV3GroupMetadataReading, []),
        (_array(fill_value=300), ZarrV3ArrayMetadataReading, [(("fill_value",), "invalid_value")]),
        (_group(attributes=5), ZarrV3GroupMetadataReading, [(("attributes",), "invalid_type")]),
    ],
    ids=["array", "group", "array-with-a-problem", "group-with-a-problem"],
)
def test_a_node_is_read_as_the_node_its_node_type_says(
    document: dict[str, object],
    reading: type[ZarrV3ArrayMetadataReading | ZarrV3GroupMetadataReading],
    problems: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The node is read the same way its own read would read it, and it has a model only when it has no problem."""
    read = read_node_metadata_v3(document)
    assert type(read) is reading
    assert [(p.loc, p.kind) for p in read.problems] == problems
    assert [(p.loc, p.kind) for p in read_node_metadata_v3(document).problems] == problems
    assert (read.metadata is not None) is (len(problems) == 0)


@pytest.mark.parametrize(
    ("node_type", "kind"),
    [("dataset", "invalid_value"), (5, "invalid_type"), (None, "invalid_type")],
    ids=["another-kind", "a-number", "null"],
)
def test_error_a_node_type_the_spec_does_not_define(node_type: object, kind: str) -> None:
    """Only the document's `zarr_format` (3 here) is read, so nothing else is checked."""
    read = read_node_metadata_v3({**_array(), "node_type": node_type, "shape": "not a shape"})
    assert isinstance(read, ZarrV3UnknownNodeMetadataReading)
    assert [(p.loc, p.kind) for p in read.problems] == [(("node_type",), kind)]
    assert read.metadata is None
    assert list(read.declarations()) == []


def test_error_a_document_without_a_node_type() -> None:
    document = {key: value for key, value in _array().items() if key != "node_type"}
    read = read_node_metadata_v3(document)
    assert isinstance(read, ZarrV3UnknownNodeMetadataReading)
    assert [(p.loc, p.kind) for p in read.problems] == [(("node_type",), "missing_key")]


@pytest.mark.parametrize(
    ("document", "problems"),
    [
        # zarr-python 2's draft of v3 (zarr-python#2982): a root `zarr.json`
        # that names its format by URL and has no node type.
        (
            {
                "zarr_format": "https://purl.org/zarr/spec/protocol/core/3.0",
                "metadata_encoding": "https://purl.org/zarr/spec/protocol/core/3.0",
                "metadata_key_suffix": ".json",
                "extensions": [],
            },
            [(("zarr_format",), "invalid_type"), (("node_type",), "missing_key")],
        ),
        (
            {"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "|u1"},
            [(("zarr_format",), "invalid_value"), (("node_type",), "missing_key")],
        ),
        (
            {"node_type": "dataset"},
            [(("zarr_format",), "missing_key"), (("node_type",), "invalid_value")],
        ),
    ],
    ids=["v3-draft", "v2", "no-format"],
)
def test_error_a_document_of_another_format_says_so(
    document: dict[str, object], problems: list[tuple[tuple[str | int, ...], str]]
) -> None:
    read = read_node_metadata_v3(document)
    assert isinstance(read, ZarrV3UnknownNodeMetadataReading)
    assert [(p.loc, p.kind) for p in read.problems] == problems
    # The validator reads a node's type as the reader does.
    assert [(p.loc, p.kind) for p in read_node_metadata_v3(document).problems] == problems


def test_error_a_node_that_is_not_an_object() -> None:
    read = read_node_metadata_v3([_array()])
    assert isinstance(read, ZarrV3UnknownNodeMetadataReading)
    assert [(p.loc, p.kind) for p in read.problems] == [((), "invalid_type")]


@pytest.mark.parametrize(
    "model",
    [
        ZarrV3ArrayMetadata.create_default(shape=(4,)),
        ZarrV3GroupMetadata.create_default(attributes={"a": 1}),
    ],
    ids=["array", "group"],
)
def test_a_node_is_built_as_the_model_its_node_type_says(
    model: ZarrV3ArrayMetadata | ZarrV3GroupMetadata,
) -> None:
    """A node is built from its JSON and from a store's bytes the same way the model's own class builds it."""
    built = node_metadata_from_key_value_v3(model.to_key_value())
    assert type(built) is type(model)
    assert built == model
    assert node_metadata_from_json_v3(model.to_json()) == model


def test_error_a_node_built_from_a_store_without_its_document() -> None:
    with pytest.raises(MetadataValidationError) as raised:
        node_metadata_from_key_value_v3({})
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("zarr.json",), "missing_key")]


def test_error_a_node_built_from_bytes_that_are_not_json() -> None:
    with pytest.raises(MetadataValidationError) as raised:
        node_metadata_from_key_value_v3({"zarr.json": b"{"})
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("zarr.json",), "invalid_json")]


def test_error_a_node_built_from_a_document_of_no_node_type() -> None:
    document = json.dumps({**_array(), "node_type": "dataset"}).encode()
    with pytest.raises(MetadataValidationError) as raised:
        node_metadata_from_key_value_v3({"zarr.json": document})
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("node_type",), "invalid_value")]


def test_error_a_node_built_from_a_document_with_a_problem() -> None:
    """The error holds the problems of the node type that `node_type` names."""
    with pytest.raises(MetadataValidationError) as raised:
        node_metadata_from_json_v3(_array(fill_value=300))
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(("fill_value",), "invalid_value")]


# --- ZarrV2ConsolidatedMetadata --------------------------------------------


def test_consolidated_v2_verbatim_roundtrip() -> None:
    """The v2 .zmetadata model writes the flat file-keyed map verbatim,
    including nodes that have no .zattrs entry."""
    doc = {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            "a/.zarray": {
                "zarr_format": 2,
                "shape": (2,),
                "chunks": (2,),
                "dtype": "|u1",
                "fill_value": 0,
                "order": "C",
                "compressor": None,
                "filters": None,
            },
        },
    }
    model = ZarrV2ConsolidatedMetadata.from_json(doc)
    assert model.to_json() == doc


@pytest.mark.parametrize(("value", "kind"), [("1", "invalid_type"), (2, "invalid_value")])
def test_error_consolidated_v2_format_other_than_1(value: object, kind: str) -> None:
    document = {"zarr_consolidated_format": value, "metadata": {}}
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV2ConsolidatedMetadata.from_json(document)
    assert [(p.loc, p.kind) for p in raised.value.problems] == [
        (("zarr_consolidated_format",), kind)
    ]


def test_consolidated_v2_key_value_roundtrip() -> None:
    """from_key_value(to_key_value()) is the identity for .zmetadata documents."""
    model = ZarrV2ConsolidatedMetadata.from_json(
        {"zarr_consolidated_format": 1, "metadata": {".zgroup": {"zarr_format": 2}}}
    )
    assert ZarrV2ConsolidatedMetadata.from_key_value(model.to_key_value()) == model


def test_consolidated_v2_lists_become_tuples() -> None:
    """from_json converts JSON arrays inside entries to tuples."""
    doc = {
        "zarr_consolidated_format": 1,
        "metadata": {"a/.zattrs": {"shape": [2, 3]}},
    }
    model = ZarrV2ConsolidatedMetadata.from_json(doc)
    assert model.to_json()["metadata"] == {"a/.zattrs": {"shape": (2, 3)}}


def test_consolidated_v2_envelope_validation() -> None:
    """from_json rejects a .zmetadata document missing the metadata key."""
    with pytest.raises(MetadataValidationError, match="metadata"):
        ZarrV2ConsolidatedMetadata.from_json({"zarr_consolidated_format": 1})


def test_consolidated_v2_not_a_mapping() -> None:
    """from_json rejects a non-mapping .zmetadata document."""
    with pytest.raises(MetadataValidationError, match="expected an object"):
        ZarrV2ConsolidatedMetadata.from_json([1])


def test_consolidated_v2_format_literal_enforced() -> None:
    """A .zmetadata document must declare consolidated format 1."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ConsolidatedMetadata.from_json({"zarr_consolidated_format": 2, "metadata": {}})
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        (("zarr_consolidated_format",), "invalid_value")
    ]


def test_consolidated_v2_metadata_values_must_be_json() -> None:
    """Non-JSON values in the flat metadata map are rejected during ingestion."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ConsolidatedMetadata.from_json(
            {"zarr_consolidated_format": 1, "metadata": {".zgroup": object()}}
        )
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        (("metadata", ".zgroup"), "invalid_type")
    ]


@pytest.mark.parametrize(
    "stored",
    [
        '{"zarr_format": 2}',
        None,
        memoryview(b'{"zarr_format": 2}'),
        bytearray(b'{"zarr_format": 2}'),
    ],
    ids=["str", "none", "memoryview", "bytearray"],
)
def test_error_a_store_value_that_is_not_bytes_is_refused(stored: object) -> None:
    """A store maps keys to bytes, and a reader checks that it read bytes."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2GroupMetadata.from_key_value({".zgroup": stored})  # pyright: ignore[reportArgumentType]
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((".zgroup",), "invalid_type")
    ]


def test_group_v2_from_key_value_scalar_root_raises_metadata_error() -> None:
    """A scalar .zgroup document fails through the unified metadata error channel."""
    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2GroupMetadata.from_key_value({".zgroup": b"null"})
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((".zgroup",), "invalid_type")
    ]


# --- Literal-value enforcement -----------------------------------------------


def test_group_v3_literals_enforced() -> None:
    """A v3 group doc with wrong zarr_format or node_type is rejected with invalid_value."""
    base = ZarrV3GroupMetadata.create_default().to_json()
    for key, bad in (("zarr_format", 2), ("node_type", "array")):
        problems = read_group_metadata_v3(dict(base) | {key: bad}).problems
        assert [(p.loc, p.kind) for p in problems] == [((key,), "invalid_value")], key


def test_group_v2_zarr_format_literal_enforced() -> None:
    """A v2 group doc claiming zarr_format 3 is rejected with invalid_value."""
    problems = read_group_metadata_v2({"zarr_format": 3}).problems
    assert [(p.loc, p.kind) for p in problems] == [(("zarr_format",), "invalid_value")]


# --- Consolidated envelope validated by the group reader ---------------------


def test_group_v3_reader_agrees_with_from_json_on_consolidated() -> None:
    """The group reader checks the consolidated envelope, as `from_json` does, so the reader never finds no problem with a document `from_json` would reject."""
    bad_docs = (
        # empty envelope: missing kind/must_understand/metadata
        {"zarr_format": 3, "node_type": "group", "consolidated_metadata": {}},
        # must_understand: true
        {
            "zarr_format": 3,
            "node_type": "group",
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": True,
                "metadata": {},
            },
        },
        # metadata that is not an object
        {
            "zarr_format": 3,
            "node_type": "group",
            "consolidated_metadata": {"kind": "inline", "must_understand": False, "metadata": []},
        },
    )
    for doc in bad_docs:
        assert read_group_metadata_v3(doc).problems != (), doc
        with pytest.raises(MetadataValidationError):
            ZarrV3GroupMetadata.from_json(doc)


@pytest.mark.parametrize(
    "listed",
    [
        ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(),
        {**ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json(), "shape": [-1]},
        {"zarr_format": 3},
    ],
    ids=["an-array", "an-array-with-a-problem", "no-node-type"],
)
def test_group_v3_valid_consolidated_passes_the_reader(listed: dict[str, object]) -> None:
    """A group whose consolidated metadata has the envelope the core spec fixes validates cleanly, whatever the documents it lists hold: the group does not read them."""
    doc = {
        "zarr_format": 3,
        "node_type": "group",
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": False,
            "metadata": {"a": listed, "g": {"zarr_format": 3, "node_type": "group"}},
        },
    }
    assert read_group_metadata_v3(doc).problems == ()
    assert ZarrV3GroupMetadata(doc).to_json() == arrays_to_tuples(doc)


def test_v3_consolidated_rejects_unknown_envelope_member() -> None:
    """The inline consolidated envelope is closed and never drops accepted members."""
    doc = {
        "kind": "inline",
        "must_understand": False,
        "metadata": {},
        "unexpected": 1,
    }

    with pytest.raises(MetadataValidationError, match="unexpected"):
        ZarrV3ConsolidatedMetadata.from_json(doc)


def test_v2_consolidated_rejects_unknown_document_member() -> None:
    """The v2 consolidated document is closed and never drops accepted members."""
    doc = {"zarr_consolidated_format": 1, "metadata": {}, "unexpected": 1}

    with pytest.raises(MetadataValidationError, match="unexpected"):
        ZarrV2ConsolidatedMetadata.from_json(doc)


@pytest.mark.parametrize("key", [1, None], ids=["int", "none"])
def test_v2_consolidated_rejects_non_string_document_key(key: object) -> None:
    """A non-string key is reported as a problem at the document root. It is not
    reported as a member at a location that looks like an index, and it does
    not raise `TypeError`."""
    doc = {"zarr_consolidated_format": 1, "metadata": {}, key: "x"}

    with pytest.raises(MetadataValidationError) as exc_info:
        ZarrV2ConsolidatedMetadata.from_json(doc)
    assert [(problem.loc, problem.kind) for problem in exc_info.value.problems] == [
        ((), "invalid_type")
    ]


# --- must_understand partition ------------------------------------------------


def test_group_must_understand_fields_partition() -> None:
    """The group model partitions extra fields by the spec's implicit-true rule,
    like the array model.

    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1573
    """
    model = ZarrV3GroupMetadata.create_default(
        extra_fields={"waived": {"name": "w", "must_understand": False}, "implicit": {"name": "i"}}
    )
    assert set(model.must_understand_fields) == {"implicit"}


def test_error_a_null_consolidated_metadata_is_a_value_the_document_wrote() -> None:
    """zarr-python 3.0 and 3.1 wrote `consolidated_metadata: null`. The spec requires an object, and the package treats nothing else as valid. A reader of those stores must remove the key first."""
    null_doc = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": None}
    assert [(p.loc, p.kind) for p in read_group_metadata_v3(null_doc).problems] == [
        (("consolidated_metadata",), "invalid_type")
    ]
    with pytest.raises(MetadataValidationError):
        ZarrV3GroupMetadata.from_json(null_doc)
    del null_doc["consolidated_metadata"]
    assert ZarrV3GroupMetadata.from_json(null_doc).consolidated_metadata is UNSET


# --- to_json shares no mutable state with the model ------------------------

TO_JSON_NO_ALIASING_PARAMS = [
    pytest.param(
        ZarrV3GroupMetadata.create_default(
            attributes={"a": {"b": [1]}},
            consolidated_metadata={
                **_INLINE_ENVELOPE,
                "metadata": {
                    "child": ZarrV3ArrayMetadata.create_default(
                        attributes={"x": {"y": 1}}
                    ).to_json(),
                    "grp": ZarrV3GroupMetadata.create_default(attributes={"x": {"y": 1}}).to_json(),
                },
            },
            extra_fields={"ext": {"must_understand": False, "cfg": {"x": [1]}}},
        ),
        id="v3-group",
    ),
    pytest.param(
        ZarrV2GroupMetadata.create_default(attributes={"a": {"b": [1]}}),
        id="v2-group",
    ),
    pytest.param(
        ZarrV3ConsolidatedMetadata(
            {
                **_INLINE_ENVELOPE,
                "metadata": {
                    "child": ZarrV3ArrayMetadata.create_default(
                        attributes={"x": {"y": 1}}
                    ).to_json()
                },
            }
        ),
        id="v3-consolidated",
    ),
    pytest.param(
        # A `.zattrs` entry: user data, whose containers can nest.
        ZarrV2ConsolidatedMetadata(
            {"zarr_consolidated_format": 1, "metadata": {"a/.zattrs": {"nested": {"x": [1]}}}}
        ),
        id="v2-consolidated",
    ),
]


@pytest.mark.parametrize("model", TO_JSON_NO_ALIASING_PARAMS)
def test_to_json_shares_no_mutable_state_with_model(
    model: ZarrV3GroupMetadata
    | ZarrV2GroupMetadata
    | ZarrV3ConsolidatedMetadata
    | ZarrV2ConsolidatedMetadata,
) -> None:
    """Mutating a document returned by to_json leaves the model unchanged."""
    baseline = copy.deepcopy(model.to_json())
    mutate_nested_containers(model.to_json())
    assert model.to_json() == baseline


@pytest.mark.parametrize("model", TO_JSON_NO_ALIASING_PARAMS)
def test_from_json_shares_no_mutable_state_with_its_input(
    model: ZarrV3GroupMetadata
    | ZarrV2GroupMetadata
    | ZarrV3ConsolidatedMetadata
    | ZarrV2ConsolidatedMetadata,
) -> None:
    """Mutating the document a model was read from leaves the model unchanged."""
    # With arrays already as tuples, the reader has nothing to rebuild, so
    # only a copy keeps the model separate from its input.
    document = arrays_to_tuples(model.to_json())
    read = type(model).from_json(document)
    baseline = copy.deepcopy(read.to_json())
    mutate_nested_containers(document)
    assert read.to_json() == baseline


def test_a_group_writes_no_empty_attributes() -> None:
    model = ZarrV3GroupMetadata.create_default()
    assert model.attributes == {}
    assert "attributes" not in model.to_json()
    assert json.loads(model.to_key_value()["zarr.json"]) == {"zarr_format": 3, "node_type": "group"}


def test_error_a_listed_group_s_own_listing_holds_the_documents_the_group_lists() -> None:
    """Each node has one document. A group listed in consolidated metadata may list a node that the outer member also lists, but only with the same document (as read) that the outer member holds at the joined key. A document that reads differently is a problem at the nested entry. The reader, the constructor, and models given as entries all report it the same way."""
    same = _array(shape=(4,), attributes={"a": 1})
    other = _array(shape=(9,), attributes={"a": 1})
    agreed = _inline(b=_group(consolidated_metadata=_inline(c=same)), **{"b/c": same})
    assert read_consolidated_metadata_v3(agreed).problems == ()
    contradicted = _inline(b=_group(consolidated_metadata=_inline(c=other)), **{"b/c": same})
    found = read_consolidated_metadata_v3(contradicted).problems
    at = ("metadata", "b", "consolidated_metadata", "metadata", "c")
    assert [(p.loc, p.kind) for p in found] == [(at, "invalid_value")]
    assert "/b/c" in found[0].message
    with pytest.raises(MetadataValidationError):
        ZarrV3ConsolidatedMetadata(contradicted)
    inner = ZarrV3GroupMetadata(_group(consolidated_metadata=_inline(c=other)))
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV3ConsolidatedMetadata(_inline(b=inner, **{"b/c": ZarrV3ArrayMetadata(same)}))
    assert [(p.loc, p.kind) for p in raised.value.problems] == [(at, "invalid_value")]


@pytest.mark.parametrize(
    ("nested", "outer", "at"),
    [
        (
            {"attributes": 5},
            {},
            ("metadata", "g", "consolidated_metadata", "metadata", "x", "attributes"),
        ),
        ({}, {"attributes": 5}, ("metadata", "g/x", "attributes")),
    ],
    ids=["nested-copy", "outer-copy"],
)
def test_error_a_listed_document_with_its_own_problem_is_reported_for_that_problem_alone(
    nested: dict[str, Any], outer: dict[str, Any], at: tuple[str, ...]
) -> None:
    """A listed group whose attributes are not an object is reported for its attributes, whichever copy of the node is bad, and is not also compared with the other copy, which it would read otherwise than."""
    document = _inline(
        g=_group(consolidated_metadata=_inline(x=_group(**nested))), **{"g/x": _group(**outer)}
    )
    found = read_consolidated_metadata_v3(document).problems
    assert [(p.loc, p.kind) for p in found] == [(at, "invalid_type")]


def test_error_a_listed_document_with_only_an_unknown_key_is_still_compared() -> None:
    """An unknown key leaves the rest of a listed group read, so a copy whose only problem is one is still compared with the other copy, and a difference in attributes is reported alongside it."""
    unknown = {**_inline(), "foo": 1}
    nested = _group(attributes={"a": 1}, consolidated_metadata=unknown)
    document = _inline(
        g=_group(consolidated_metadata=_inline(x=nested)), **{"g/x": _group(attributes={"a": 2})}
    )
    found = read_consolidated_metadata_v3(document).problems
    x = ("metadata", "g", "consolidated_metadata", "metadata", "x")
    assert [(p.loc, p.kind) for p in found] == [
        ((*x, "consolidated_metadata", "foo"), "unknown_key"),
        (x, "invalid_value"),
    ]


def test_error_a_model_inside_consolidated_metadata_is_not_json() -> None:
    """A group holds its consolidated metadata as JSON, so a node model inside the member is a value that is not JSON. `ZarrV3ConsolidatedMetadata` is the place that takes node models as entries."""
    member = _inline(a=ZarrV3ArrayMetadata.create_default())
    problems = read_group_metadata_v3(_group(consolidated_metadata=member)).problems
    assert [(p.loc, p.kind) for p in problems] == [(("consolidated_metadata", *A), "invalid_type")]
    with pytest.raises(MetadataValidationError):
        ZarrV3GroupMetadata.create_default(consolidated_metadata=cast("Any", member))


def test_error_a_model_is_built_only_of_members_a_read_found_nothing_wrong_with() -> None:
    """The members of a group read with a problem hold no document. Building a model from them raises `TypeError` instead of producing an empty model."""
    from zarr_metadata.model._group_v3 import _document_of

    with pytest.raises(TypeError, match="nothing wrong with"):
        _document_of(GroupMembersV3(None, {}, UNSET, None))


def test_error_the_unset_sentinel_at_consolidated_metadata_is_not_an_absent_member() -> None:
    """A reader returns `UNSET` for a key that a document does not hold. If `UNSET` is written as the value of `consolidated_metadata`, it is treated like any other value that is not an object, and it is never written back as null."""
    document = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": UNSET,
    }
    assert [(found.loc, found.kind) for found in read_group_metadata_v3(document).problems] == [
        (("consolidated_metadata",), "invalid_type")
    ]
    with pytest.raises(MetadataValidationError):
        ZarrV3GroupMetadata(document)


def test_a_consolidated_model_given_as_the_member_keeps_the_order_its_document_writes() -> None:
    """A `ZarrV3ConsolidatedMetadata` given to `replace` is written as its document, in the document's key order, so the group writes it the same way the member wrote it."""
    array = ZarrV3ArrayMetadata.create_default(shape=(2,))
    member = ZarrV3ConsolidatedMetadata(
        {"metadata": {"a": array.to_json()}, "kind": "inline", "must_understand": False}
    )
    group = ZarrV3GroupMetadata.create_default().replace(consolidated_metadata=member)
    written = cast("dict[str, Any]", group.to_json())["consolidated_metadata"]
    assert list(written) == ["metadata", "kind", "must_understand"]
    assert group == ZarrV3GroupMetadata(
        {"zarr_format": 3, "node_type": "group", "consolidated_metadata": member.to_json()}
    )


def test_v3_consolidated_canonicalize_succeeds_with_canonicalizable_extra_field() -> None:
    """`ZarrV3ConsolidatedMetadata.canonicalize()` succeeds when a nested listing holds a group with a canonicalizable extra field, and `_read_alike` compares group extra fields canonically."""
    from typing import NotRequired

    from typing_extensions import TypedDict as ExtTypedDict

    from zarr_metadata.v3.definition import CORE_CONTEXT, GroupExtraFieldDefinition, ZarrV3Context

    class _ExtraCfg(ExtTypedDict, closed=True):
        must_understand: NotRequired[bool]
        flag: NotRequired[bool]

    def _canon(cfg: _ExtraCfg) -> _ExtraCfg:
        return cast("_ExtraCfg", {k: v for k, v in cfg.items() if not (k == "flag" and v is False)})

    extra = GroupExtraFieldDefinition(name="acme.extra", configuration=_ExtraCfg, canonical=_canon)
    ctx = CORE_CONTEXT.union(ZarrV3Context(group_extra_fields=(extra,)))
    doc = _inline(
        sub=_group(
            **{
                "acme.extra": {"flag": False},
                "consolidated_metadata": _inline(leaf=_group(**{"acme.extra": {"flag": False}})),
            }
        ),
        **{"sub/leaf": _group(**{"acme.extra": {}})},
    )
    cm = ZarrV3ConsolidatedMetadata.from_json(doc, context=ctx)
    canonical = cm.canonicalize()
    assert canonical == cm


def test_v2_consolidated_rejects_non_object_orphan_zattrs_and_handles_dual_node_without_spurious_child_errors() -> (
    None
):
    """Orphan `.zattrs` entries must be JSON objects, and a path holding both `.zarray` and `.zgroup` does not emit spurious below-an-array errors for its children."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV2ConsolidatedMetadata.from_json(
            {
                "zarr_consolidated_format": 1,
                "metadata": {".zgroup": {"zarr_format": 2}, "orphan/.zattrs": 123},
            }
        )
    assert [(p.loc, p.kind) for p in raised.value.problems] == [
        (("metadata", "orphan/.zattrs"), "invalid_type")
    ]

    from zarr_metadata.model import ZarrV2ArrayMetadata

    zarray = ZarrV2ArrayMetadata.create_default(shape=(2,), chunks=(2,)).to_json()
    with pytest.raises(MetadataValidationError) as dual_raised:
        ZarrV2ConsolidatedMetadata.from_json(
            {
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": {"zarr_format": 2},
                    "both/.zarray": zarray,
                    "both/.zgroup": {"zarr_format": 2},
                    "both/child/.zgroup": {"zarr_format": 2},
                },
            }
        )
    assert [(p.loc, p.kind) for p in dual_raised.value.problems] == [
        (("metadata", "both/.zgroup"), "invalid_value")
    ]
