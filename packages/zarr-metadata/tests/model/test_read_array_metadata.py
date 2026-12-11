"""Tests for reading a v3 array document: each declaration as a scope read it, and its codecs as a pipeline.

`read_array_metadata_v3` returns everything that one read of a document
finds: each declaration with its location, the kind it was read as, and the
scope's result for it; the chunk the codecs receive; each codec with the
chunk it receives; every problem; and the document's model when there are
no problems.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from zarr_metadata._json import arrays_to_tuples
from zarr_metadata.definition import (
    AcceptedDeclaration,
    Definition,
    RefusedDeclaration,
    UnclaimedDeclaration,
    resolve,
    with_problems,
)
from zarr_metadata.definition._definition import declarations_of
from zarr_metadata.model import (
    UNSET,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    read_array_metadata_v3,
)
from zarr_metadata.problems import ValidationProblem
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    StorageTransformerDefinition,
    ZarrV3Context,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from zarr_metadata.definition import ResolvedDeclaration
    from zarr_metadata.typed_json import Loc
    from zarr_metadata.v3.definition import Lengths

LITTLE = {"name": "bytes", "configuration": {"endian": "little"}}
ZSTD = {"name": "zstd", "configuration": {"level": 1}}

POINTS: list[tuple[Loc, type[Definition[Any]], type]] = [
    (("data_type",), DataTypeDefinition, AcceptedDeclaration),
    (("chunk_grid",), ChunkGridDefinition, AcceptedDeclaration),
    (("chunk_key_encoding",), ChunkKeyEncodingDefinition, AcceptedDeclaration),
]
"""The single-valued extension points of a default document, each read at its location."""


def _document(shape: tuple[int, ...] = (4,), **fields: object) -> dict[str, Any]:
    """Return a default v3 array document of `shape` with `fields` added, with arrays as tuples as a reader holds them."""
    document = {**ZarrV3ArrayMetadata.create_default(shape=shape).to_json(), **fields}
    return cast("dict[str, Any]", arrays_to_tuples(document))


def _codec(
    loc: Loc, variant: type = AcceptedDeclaration
) -> tuple[Loc, type[Definition[Any]], type]:
    return (loc, CodecDefinition, variant)


def _shard(chunk_shape: list[int], codecs: list[object] | None = None, **more: object) -> object:
    configuration = {
        "chunk_shape": chunk_shape,
        "codecs": [LITTLE] if codecs is None else codecs,
        "index_codecs": [LITTLE],
        **more,
    }
    return {"name": "sharding_indexed", "configuration": configuration}


@pytest.mark.parametrize(
    ("document", "context", "declarations", "handed"),
    [
        (
            _document(),
            CORE_AND_EXTENSIONS_CONTEXT,
            [*POINTS, _codec(("codecs", 0))],
            [(frozenset({4}),)],
        ),
        # Each codec receives the chunk that the previous codec outputs.
        (
            _document(
                (4, 6), codecs=[{"name": "transpose", "configuration": {"order": [1, 0]}}, "bytes"]
            ),
            CORE_AND_EXTENSIONS_CONTEXT,
            [*POINTS, _codec(("codecs", 0)), _codec(("codecs", 1))],
            [(frozenset({4}), frozenset({6})), (frozenset({6}), frozenset({4}))],
        ),
        # The declarations a shard holds come after it, at their locations in its
        # configuration. In the core spec's scope, an extension inside the
        # shard is unclaimed at its location.
        (
            _document(
                (16, 16),
                chunk_grid={"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                codecs=[_shard([4, 4], codecs=[LITTLE, ZSTD], index_codecs=[LITTLE, "crc32c"])],
            ),
            CORE_CONTEXT,
            [
                *POINTS,
                _codec(("codecs", 0)),
                _codec(("codecs", 0, "configuration", "codecs", 0)),
                _codec(("codecs", 0, "configuration", "codecs", 1), UnclaimedDeclaration),
                _codec(("codecs", 0, "configuration", "index_codecs", 0)),
                _codec(("codecs", 0, "configuration", "index_codecs", 1)),
            ],
            [(frozenset({8}), frozenset({8}))],
        ),
        # A shard within a shard: each declaration comes first, then the declarations it holds.
        (
            _document(
                (16, 16),
                chunk_grid={"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                codecs=[_shard([4, 4], codecs=[_shard([2, 2])])],
            ),
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                *POINTS,
                _codec(("codecs", 0)),
                _codec(("codecs", 0, "configuration", "codecs", 0)),
                _codec(("codecs", 0, "configuration", "codecs", 0, "configuration", "codecs", 0)),
                _codec(
                    ("codecs", 0, "configuration", "codecs", 0, "configuration", "index_codecs", 0)
                ),
                _codec(("codecs", 0, "configuration", "index_codecs", 0)),
            ],
            [(frozenset({8}), frozenset({8}))],
        ),
        # A shard that its check refuses still keeps the declarations it read inside it.
        (
            _document(
                (16, 16),
                chunk_grid={"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                codecs=[_shard([4, 4], index_location="middle", codecs=[LITTLE, ZSTD])],
            ),
            CORE_CONTEXT,
            [
                *POINTS,
                _codec(("codecs", 0), RefusedDeclaration),
                _codec(("codecs", 0, "configuration", "codecs", 0)),
                _codec(("codecs", 0, "configuration", "codecs", 1), UnclaimedDeclaration),
                _codec(("codecs", 0, "configuration", "index_codecs", 0)),
            ],
            [(frozenset({8}), frozenset({8}))],
        ),
        # A struct's field types are read as data types, whether or not a
        # definition in the scope claims them.
        (
            _document(
                data_type={
                    "name": "struct",
                    "configuration": {
                        "fields": [
                            {"name": "a", "data_type": "int8"},
                            {"name": "b", "data_type": "acme.t"},
                        ]
                    },
                },
                fill_value={"a": 0, "b": "anything"},
                codecs=[LITTLE],
            ),
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                POINTS[0],
                (
                    ("data_type", "configuration", "fields", 0, "data_type"),
                    DataTypeDefinition,
                    AcceptedDeclaration,
                ),
                (
                    ("data_type", "configuration", "fields", 1, "data_type"),
                    DataTypeDefinition,
                    UnclaimedDeclaration,
                ),
                *POINTS[1:],
                _codec(("codecs", 0)),
            ],
            [(frozenset({4}),)],
        ),
        # A declaration that its definition refuses, or that nothing claims, is
        # read as the kind of its position. An unclaimed chunk grid gives no
        # lengths, and a codec after the array -> bytes codec receives bytes.
        (
            _document(
                chunk_grid={"name": "acme.grid", "configuration": {}},
                codecs=["bytes", {"name": "gzip", "configuration": {"level": 99}}],
                storage_transformers=[{"name": "acme.transformer"}],
            ),
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                POINTS[0],
                (("chunk_grid",), ChunkGridDefinition, UnclaimedDeclaration),
                POINTS[2],
                _codec(("codecs", 0)),
                _codec(("codecs", 1), RefusedDeclaration),
                (("storage_transformers", 0), StorageTransformerDefinition, UnclaimedDeclaration),
            ],
            [(None,), None],
        ),
        # A data type with a name that the spec does not allow is refused,
        # and the codecs still receive it.
        (
            _document(data_type="BAD NAME"),
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                (("data_type",), DataTypeDefinition, RefusedDeclaration),
                *POINTS[1:],
                _codec(("codecs", 0)),
            ],
            [(frozenset({4}),)],
        ),
    ],
    ids=[
        "default",
        "transposed",
        "a-shard-holding-an-extension-in-the-core-scope",
        "a-shard-within-a-shard",
        "a-shard-its-check-refuses",
        "a-struct-s-field-types",
        "declarations-read-as-nothing",
        "a-data-type-with-a-bad-name",
    ],
)
def test_a_document_reads_as_each_declaration_where_it_sits_and_its_codecs_as_a_pipeline(
    document: dict[str, Any],
    context: ZarrV3Context,
    declarations: list[tuple[Loc, type[Definition[Any]], type]],
    handed: list[Lengths | None],
) -> None:
    reading = read_array_metadata_v3(document, context=context)
    # A model exists only for a document with no problem.
    assert (reading.metadata is None) is (reading.problems != ())
    assert [
        (loc, declaration.read_as, type(declaration)) for loc, declaration in reading.declarations()
    ] == declarations
    # The chunk uses None for a property that nothing declares. The reading
    # uses `UNSET` for a key that the document lacks.
    if reading.data_type is UNSET:
        assert reading.chunk.data_type is None
    else:
        assert reading.chunk.data_type is reading.data_type
    assert reading.pipeline[0].incoming == reading.chunk
    assert [None if s.incoming is None else s.incoming.lengths for s in reading.pipeline] == handed


_INNER_GZIP = {"name": "gzip", "configuration": {"level": 12}}
_WITH_PROBLEMS = _document(
    (4, 4),
    chunk_grid={"name": "regular", "configuration": {"chunk_shape": [4]}},
    fill_value="high",
    codecs=[
        _shard([2, 2], [LITTLE, _INNER_GZIP]),
        ZSTD,
        {"name": "transpose", "configuration": {"order": [1, 0]}},
    ],
)
"""An array document with a problem in each place where a declaration can have one, plus one problem outside any declaration."""


def _array_declarations(
    document: object,
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any], tuple[ValidationProblem, ...]]]:
    reading = read_array_metadata_v3(document)
    return with_problems(reading.declarations(), reading.problems)


def _codec_declarations(
    document: object,
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any], tuple[ValidationProblem, ...]]]:
    resolved, problems = resolve(
        cast("dict[str, Any]", document)["codecs"][0],
        CodecDefinition,
        CORE_AND_EXTENSIONS_CONTEXT,
        ("codecs", 0),
    )
    return with_problems(declarations_of(resolved, ("codecs", 0)), problems)


_INNER_LEVEL = ("codecs", 0, "configuration", "codecs", 1, "configuration", "level")
_EACH_DECLARATION_S = {
    ("data_type",): [],
    ("chunk_grid",): [("chunk_grid", "configuration", "chunk_shape")],
    ("chunk_key_encoding",): [],
    ("codecs", 0): [_INNER_LEVEL],
    ("codecs", 0, "configuration", "codecs", 0): [],
    ("codecs", 0, "configuration", "codecs", 1): [_INNER_LEVEL],
    ("codecs", 0, "configuration", "index_codecs", 0): [],
    ("codecs", 1): [],
    ("codecs", 2): [("codecs", 2)],
}
"""Each declaration of `_WITH_PROBLEMS`, with the location of each of its problems."""


@pytest.mark.parametrize(
    ("declarations", "expected"),
    [
        (_array_declarations, _EACH_DECLARATION_S),
        (
            _codec_declarations,
            {
                loc: problems
                for loc, problems in _EACH_DECLARATION_S.items()
                if loc[:2] == ("codecs", 0)
            },
        ),
    ],
    ids=["an-array", "one-declaration"],
)
def test_each_declaration_comes_with_the_problems_located_in_it(
    declarations: Callable[
        [object], Iterator[tuple[Loc, ResolvedDeclaration[Any], tuple[ValidationProblem, ...]]]
    ],
    expected: dict[Loc, list[Loc]],
) -> None:
    # Each declaration gets the problems found while reading it, plus the problems
    # the document check found at its location: a transpose out of the
    # pipeline's order, at its own position, and a chunk grid that does not
    # match the shape. A declaration also gets the problems of the declarations it
    # holds, so a shard with a bad inner codec has that problem too. A
    # problem outside any declaration (the fill value) belongs to no declaration.
    assert {
        loc: [p.loc for p in problems] for loc, _, problems in declarations(_WITH_PROBLEMS)
    } == expected


def test_a_document_with_no_problem_reads_as_its_model_holding_the_declarations_read() -> None:
    # The model holds the declarations the read produced, not a second reading of them.
    document = _document(codecs=[{"name": "transpose", "configuration": {"order": [0]}}, LITTLE])
    reading = read_array_metadata_v3(document)
    model = reading.metadata
    assert reading.problems == ()
    assert model is not None
    assert model == ZarrV3ArrayMetadata.from_json(document)
    assert model.data_type is reading.data_type
    assert model.chunk_grid is reading.chunk_grid
    assert model.chunk_key_encoding is reading.chunk_key_encoding
    assert all(
        codec is stage.codec for codec, stage in zip(model.codecs, reading.pipeline, strict=True)
    )


def test_error_a_value_that_is_not_a_mapping_reads_as_nothing() -> None:
    reading = read_array_metadata_v3(["not", "a", "document"])
    not_an_object = ValidationProblem((), "expected an object", "invalid_type")
    assert reading == ZarrV3ArrayMetadataReading(problems=(not_an_object,))
    assert list(reading.declarations()) == []


@pytest.mark.parametrize(
    ("member", "attribute"),
    [("codecs", "pipeline"), ("storage_transformers", "storage_transformers")],
)
def test_error_a_list_of_declarations_that_is_not_a_list_reads_as_empty(
    member: str, attribute: str
) -> None:
    document = _document()
    document[member] = "bytes"
    reading = read_array_metadata_v3(document)
    assert getattr(reading, attribute) == ()
    assert [(p.loc, p.kind) for p in reading.problems] == [((member,), "invalid_type")]


@pytest.mark.parametrize("member", ["data_type", "chunk_grid", "chunk_key_encoding"])
def test_error_a_document_without_a_declaration_reads_it_as_unset(member: str) -> None:
    document = _document()
    del document[member]
    reading = read_array_metadata_v3(document)
    assert getattr(reading, member) is UNSET
    assert (member,) not in [loc for loc, _ in reading.declarations()]
    missing = ValidationProblem((member,), f"missing required key {member!r}", "missing_key")
    assert missing in reading.problems


def test_error_a_document_without_a_shape_hands_its_codecs_chunks_of_no_known_rank() -> None:
    document = _document()
    del document["shape"]
    reading = read_array_metadata_v3(document)
    assert reading.chunk.lengths is None
