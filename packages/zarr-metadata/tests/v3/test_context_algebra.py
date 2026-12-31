"""The algebra of contexts: value semantics for `Context`, claims, refinement, disagreements and unions."""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from zarr_metadata.definition import (
    Conflict,
    ContextConflictError,
    Definition,
    EmptyConfiguration,
    RefusedDeclaration,
    ResolvedDeclaration,
    resolve,
)
from zarr_metadata.definition._claims import Disagreements, claims_of, kind_name
from zarr_metadata.definition._context import disagreements
from zarr_metadata.definition._definition import declarations_of
from zarr_metadata.model import ZarrV3ArrayMetadata
from zarr_metadata.v3.codec.bytes import BYTES_CODEC
from zarr_metadata.v3.codec.crc32c import CRC32C_CODEC
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.codec.sharding_indexed import SHARDING_INDEXED_CODEC
from zarr_metadata.v3.codec.zstd import ZSTD_CODEC
from zarr_metadata.v3.data_type.bytes import BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.raw import RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ArrayExtraFieldDefinition,
    BytesBytesCodecDefinition,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    GroupExtraFieldDefinition,
    StorageTransformerDefinition,
    ZarrV3Context,
)

SHARD = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": [1],
        "codecs": ["bytes"],
        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, "crc32c"],
    },
}

MY_GZIP = BytesBytesCodecDefinition(name="gzip", configuration=EmptyConfiguration, size="dynamic")
"""A private definition of the name `gzip`: a second definition under the same name, which takes no configuration.

Definitions compare by their contents, so a definition rebuilt from the
core TypedDict and the core rules would equal the core definition. This
one reads `gzip` differently.
"""


def _read(
    data: object, kind: type[Definition[Any]], context: ZarrV3Context
) -> ResolvedDeclaration[Any]:
    return resolve(data, kind, context)[0]


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        (
            ZarrV3Context(codecs=[GZIP_CODEC, BYTES_CODEC]),
            ZarrV3Context(codecs=[BYTES_CODEC, GZIP_CODEC]),
            True,
        ),
        (CORE_CONTEXT, pickle.loads(pickle.dumps(CORE_CONTEXT)), True),
        (CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT, False),
        (ZarrV3Context(codecs=[GZIP_CODEC]), ZarrV3Context(codecs=[GZIP_CODEC, ZSTD_CODEC]), False),
        (ZarrV3Context(), ZarrV3Context(), True),
    ],
    ids=["order", "pickle", "core-vs-extensions", "subset", "empty"],
)
def test_a_context_is_equal_to_another_by_the_definitions_it_files(
    left: ZarrV3Context, right: ZarrV3Context, equal: bool
) -> None:
    """Two contexts are equal when they file the same definitions under the same names, however they were built. Equal contexts have equal hashes."""
    assert (left == right) is equal
    if equal:
        assert hash(left) == hash(right)


def test_a_context_is_a_set_member() -> None:
    """A context is hashable, so it can be a dict key or a set member. It was not hashable when its tables were mapping proxies."""
    assert (
        len({CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT, pickle.loads(pickle.dumps(CORE_CONTEXT))})
        == 2
    )


def test_error_a_context_conflict_says_each_disagreement() -> None:
    """A context conflict lists each `(kind, name)` with the claimed definition, the found definition, and the location, so a caller can see every disagreement at once."""
    error = ContextConflictError(
        (
            Conflict((CodecDefinition, "bytes"), BYTES_CODEC, None, ("codecs", 0)),
            Conflict((CodecDefinition, "gzip"), None, GZIP_CODEC),
        )
    )
    assert error.conflicts[0].key == (CodecDefinition, "bytes")
    assert str(error) == (
        "codec 'bytes' at ('codecs', 0): claimed ArrayBytesCodecDefinition(name='bytes') of "
        "BytesCodecConfiguration, found no definition; "
        "codec 'gzip': claimed no definition, found BytesBytesCodecDefinition(name='gzip') of "
        "GzipCodecConfiguration"
    )


@pytest.mark.parametrize(
    ("declaration", "claims"),
    [
        (_read("gzip", CodecDefinition, CORE_CONTEXT), {(CodecDefinition, "gzip"): GZIP_CODEC}),
        (_read("zstd", CodecDefinition, CORE_CONTEXT), {(CodecDefinition, "zstd"): None}),
        (
            _read("r16", DataTypeDefinition, CORE_CONTEXT),
            {(DataTypeDefinition, "r*"): RAW_BYTES_DATA_TYPE},
        ),
        (
            _read(SHARD, CodecDefinition, CORE_CONTEXT),
            {
                (CodecDefinition, "sharding_indexed"): SHARDING_INDEXED_CODEC,
                (CodecDefinition, "bytes"): BYTES_CODEC,
                (CodecDefinition, "crc32c"): CRC32C_CODEC,
            },
        ),
        (
            _read({"name": "gzip", "configuration": {"level": 12}}, CodecDefinition, CORE_CONTEXT),
            {(CodecDefinition, "gzip"): GZIP_CODEC},
        ),
        (RefusedDeclaration(json=3, name=None, read_as=CodecDefinition), {}),
    ],
    ids=["read", "unclaimed", "raw-bits", "nested", "refused-claimed", "refused-nameless"],
)
def test_claims_of_says_what_a_reading_claimed_of_each_name(
    declaration: ResolvedDeclaration[Any], claims: dict[object, object]
) -> None:
    """A reading's claims map each name written by the declaration, and by the declarations it holds, to the definition that read it. Each name is keyed as the context files it (raw bits under `r*`), with None where nothing claimed the name. A declaration refused by a definition still claims that definition. A declaration with no name claims nothing."""
    assert claims_of(declarations_of(declaration)) == claims


def test_error_claims_of_refuses_one_name_read_two_ways() -> None:
    """Declarations read in two contexts that give one name two different definitions have no single set of claims. `claims_of` raises a `ContextConflictError` that names the key."""
    declarations = [
        *declarations_of(_read("gzip", CodecDefinition, CORE_CONTEXT), ("codecs", 0)),
        *declarations_of(
            _read("gzip", CodecDefinition, ZarrV3Context(codecs=[MY_GZIP])), ("codecs", 1)
        ),
    ]
    with pytest.raises(ContextConflictError) as raised:
        claims_of(declarations)
    (conflict,) = raised.value.conflicts
    assert (conflict.key, conflict.claimed, conflict.found, conflict.loc) == (
        (CodecDefinition, "gzip"),
        GZIP_CODEC,
        MY_GZIP,
        ("codecs", 1),
    )


ARRAY: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(2,)).to_json())
"""A `uint8` array of one chunk of two values."""
GZIP_DECLARATION = {"name": "gzip", "configuration": {"level": 5}}
GZIP_WITH_AN_UNKNOWN_KEY = {"name": "gzip", "configuration": {"level": 5, "extra": 1}}
"""A gzip that the core definition reads with a problem, and that a context without a gzip accepts as written."""
STATIC_GZIP = dataclasses.replace(GZIP_CODEC, size="static")
"""A second definition under the core gzip's name that reads the same configurations."""
ZSTD_DECLARATION = {"name": "zstd", "configuration": {"level": 3}}
BLOSC = {"cname": "zstd", "shuffle": "noshuffle", "blocksize": 0}
BLOSC_LEVEL_ONE = {"name": "blosc", "configuration": {**BLOSC, "clevel": 1}}
BLOSC_LEVEL_TRUE = {"name": "blosc", "configuration": {**BLOSC, "clevel": True}}
"""Two documents that Python's `==` treats as equal, but that `json_text` tells apart."""
NESTED_ZSTD = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": [1],
        "codecs": ["bytes", ZSTD_DECLARATION],
        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, "crc32c"],
    },
}


def _array(codec: object, context: ZarrV3Context) -> ZarrV3ArrayMetadata:
    """A `uint8` array of one chunk of two values whose pipeline ends in `codec`, read in `context`. A codec that takes bytes follows a `bytes` codec."""
    shard = isinstance(codec, dict) and codec["name"] == "sharding_indexed"
    codecs = [codec] if shard else [{"name": "bytes"}, codec]
    return ZarrV3ArrayMetadata({**ARRAY, "codecs": codecs}, context=context)


@pytest.mark.parametrize(
    ("model", "other", "expected"),
    [
        (_array(GZIP_DECLARATION, CORE_CONTEXT), _array(GZIP_DECLARATION, CORE_CONTEXT), True),
        (_array({"name": "crc32c"}, CORE_CONTEXT), _array("crc32c", CORE_CONTEXT), True),
        (
            _array(ZSTD_DECLARATION, CORE_AND_EXTENSIONS_CONTEXT),
            _array(ZSTD_DECLARATION, CORE_CONTEXT),
            True,
        ),
        (
            _array(ZSTD_DECLARATION, CORE_CONTEXT),
            _array(ZSTD_DECLARATION, CORE_AND_EXTENSIONS_CONTEXT),
            False,
        ),
        (
            _array(GZIP_DECLARATION, CORE_CONTEXT),
            _array(GZIP_DECLARATION, ZarrV3Context(codecs=[STATIC_GZIP])),
            False,
        ),
        (
            _array(NESTED_ZSTD, CORE_AND_EXTENSIONS_CONTEXT),
            _array(NESTED_ZSTD, CORE_CONTEXT),
            True,
        ),
        (
            _array(NESTED_ZSTD, CORE_CONTEXT),
            _array(NESTED_ZSTD, CORE_AND_EXTENSIONS_CONTEXT),
            False,
        ),
        (_array("zstd", CORE_CONTEXT), _array("zstd", CORE_CONTEXT), True),
        (
            _array({"name": "zstd", "configuration": {"level": 1}}, CORE_CONTEXT),
            _array({"name": "zstd", "configuration": {"level": 2}}, CORE_CONTEXT),
            False,
        ),
        (_array("crc32c", CORE_CONTEXT), _array({"name": "crc32c"}, ZarrV3Context()), True),
        (
            _array(BLOSC_LEVEL_ONE, CORE_AND_EXTENSIONS_CONTEXT),
            _array(BLOSC_LEVEL_TRUE, ZarrV3Context()),
            False,
        ),
        (
            _array(GZIP_DECLARATION, CORE_CONTEXT),
            _array(GZIP_WITH_AN_UNKNOWN_KEY, ZarrV3Context()),
            False,
        ),
    ],
    ids=[
        "same",
        "same-spelled-otherwise",
        "gain",
        "loss",
        "conflict",
        "nested-gain",
        "nested-loss",
        "both-unclaimed",
        "unclaimed-differ",
        "gain-over-another-spelling",
        "no-gain-over-true-for-one",
        "no-gain-over-a-problem",
    ],
)
def test_refines_orders_readings_by_information(
    model: ZarrV3ArrayMetadata, other: ZarrV3ArrayMetadata, expected: bool
) -> None:
    """A model refines another when it reads the same where both read, and gains where the other left a name unclaimed, including in the declarations a codec holds. A loss, a conflict, or two unclaimed declarations written differently do not refine. Neither does a document that the refining context reads with a problem: what it wrote is not what the refining model holds."""
    assert model.refines(other) is expected


DOCUMENTS = [
    GZIP_DECLARATION,
    "crc32c",
    {"name": "crc32c"},
    {"name": "crc32c", "configuration": {}},
    ZSTD_DECLARATION,
    NESTED_ZSTD,
    BLOSC_LEVEL_ONE,
]
CONTEXTS = [ZarrV3Context(), CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT]
READINGS = [_array(document, context) for document in DOCUMENTS for context in CONTEXTS]


@given(st.sampled_from(READINGS), st.sampled_from(READINGS), st.sampled_from(READINGS))
def test_refines_is_a_partial_order_whose_bottom_is_equality(
    a: ZarrV3ArrayMetadata, b: ZarrV3ArrayMetadata, c: ZarrV3ArrayMetadata
) -> None:
    """Over readings of documents in several contexts and spellings, `refines` is reflexive and transitive. Two models that refine each other are equal, and equal models are refined by the same models."""
    assert a.refines(a)
    if a.refines(b) and b.refines(c):
        assert a.refines(c)
    assert (a.refines(b) and b.refines(a)) is (a == b)
    if a == b:
        assert c.refines(a) is c.refines(b)


@pytest.mark.parametrize(
    ("context", "claims", "gains", "conflicts"),
    [
        (CORE_CONTEXT, {(CodecDefinition, "gzip"): GZIP_CODEC}, (), ()),
        (
            CORE_AND_EXTENSIONS_CONTEXT,
            {(CodecDefinition, "zstd"): None},
            ((CodecDefinition, "zstd"),),
            (),
        ),
        (
            CORE_CONTEXT,
            {(CodecDefinition, "zstd"): ZSTD_CODEC},
            (),
            (Conflict((CodecDefinition, "zstd"), ZSTD_CODEC, None),),
        ),
        (
            ZarrV3Context(codecs=[MY_GZIP]),
            {(CodecDefinition, "gzip"): GZIP_CODEC},
            (),
            (Conflict((CodecDefinition, "gzip"), GZIP_CODEC, MY_GZIP),),
        ),
        (CORE_CONTEXT, {(CodecDefinition, "acme.x"): None}, (), ()),
        (CORE_CONTEXT, {(DataTypeDefinition, "r*"): RAW_BYTES_DATA_TYPE}, (), ()),
    ],
    ids=["agrees", "gain", "loss", "conflict", "unclaimed-both", "raw-bits"],
)
def test_disagreements_says_where_a_context_reads_claims_otherwise(
    context: ZarrV3Context,
    claims: dict[Any, Any],
    gains: tuple[Any, ...],
    conflicts: tuple[Conflict, ...],
) -> None:
    """A context agrees with claims that it reads the same way. It gains where it claims a name the claims left unclaimed. It conflicts where it reads a name with another definition or with none. Models compare a context they are moved to with their claims this way."""
    found = disagreements(context, claims)
    assert isinstance(found, Disagreements)
    assert (found.gains, found.conflicts) == (gains, conflicts)
    assert found.agrees is (len(gains) == 0 and len(conflicts) == 0)


@pytest.mark.parametrize(
    ("contexts", "united"),
    [
        ((CORE_CONTEXT, CORE_AND_EXTENSIONS_CONTEXT), CORE_AND_EXTENSIONS_CONTEXT),
        (
            (ZarrV3Context(codecs=[GZIP_CODEC]), ZarrV3Context(codecs=[ZSTD_CODEC])),
            ZarrV3Context(codecs=[GZIP_CODEC, ZSTD_CODEC]),
        ),
        ((CORE_CONTEXT,), CORE_CONTEXT),
        ((CORE_CONTEXT, CORE_CONTEXT), CORE_CONTEXT),
        (
            (ZarrV3Context(codecs=[BYTES_CODEC]), ZarrV3Context(data_types=[BYTES_DATA_TYPE])),
            ZarrV3Context(data_types=[BYTES_DATA_TYPE], codecs=[BYTES_CODEC]),
        ),
    ],
    ids=["subset", "disjoint", "alone", "same", "same-name-two-kinds"],
)
def test_union_is_the_least_context_above_each(
    contexts: tuple[ZarrV3Context, ...], united: ZarrV3Context
) -> None:
    """The union of contexts, their join in the order `refines` defines, files every definition that any of them files, once. The same name in two kinds counts as two names."""
    first, *others = contexts
    assert first.union(*others) == united


def test_error_union_refuses_one_name_filed_two_ways() -> None:
    """Contexts that file different definitions under one name have no union. `union` raises a `ContextConflictError` that names the key and both definitions."""
    with pytest.raises(ContextConflictError) as raised:
        CORE_CONTEXT.union(ZarrV3Context(codecs=[MY_GZIP]))
    (conflict,) = raised.value.conflicts
    assert (conflict.key, conflict.claimed, conflict.found) == (
        (CodecDefinition, "gzip"),
        GZIP_CODEC,
        MY_GZIP,
    )


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        (CodecDefinition, "codec"),
        (DataTypeDefinition, "data type"),
        (ChunkGridDefinition, "chunk grid"),
        (ChunkKeyEncodingDefinition, "chunk key encoding"),
        (StorageTransformerDefinition, "storage transformer"),
    ],
    ids=["codec", "data-type", "chunk-grid", "chunk-key-encoding", "storage-transformer"],
)
def test_a_kind_is_named_in_words(kind: type[Definition[Any]], said: str) -> None:
    """`kind_name` names each kind of definition in the words a message uses: `ChunkKeyEncodingDefinition` is "chunk key encoding"."""
    assert kind_name(kind) == said
    assert said in str(Conflict((kind, "x"), None, None))


def test_a_gain_is_judged_by_what_the_definition_reads_not_by_spelling() -> None:
    """A model refines one whose context left a name unclaimed when its own context, reading the other document, reads this model. Two spellings of one configuration count as the same gain, so `refines` is transitive through `==`. A spelling that the definition reads as something else is not a gain."""
    nothing = ZarrV3Context()
    separated = {"name": "default", "configuration": {"separator": "/"}}
    spelled_out = ZarrV3ArrayMetadata({**ARRAY, "chunk_key_encoding": separated})
    bare = ZarrV3ArrayMetadata({**ARRAY, "chunk_key_encoding": {"name": "default"}})
    unclaimed = bare.with_context(nothing)
    assert spelled_out == bare
    assert bare.refines(unclaimed)
    assert spelled_out.refines(unclaimed)
    dotted = {"name": "default", "configuration": {"separator": "."}}
    other = ZarrV3ArrayMetadata({**ARRAY, "chunk_key_encoding": dotted})
    assert not other.refines(unclaimed)
    shard = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, "crc32c"],
            "index_location": "end",
        },
    }
    read = _array(shard, CORE_CONTEXT)
    unread = _array({**shard, "must_understand": True}, nothing)
    assert read.refines(unread)


OTHER_GZIP = BytesBytesCodecDefinition(name="gzip", configuration=EmptyConfiguration, size="static")
"""A second definition under the core gzip's name, which makes a union conflict."""


def test_a_context_conflict_error_pickles_and_copies_with_its_conflicts() -> None:
    """`ContextConflictError` keeps its conflicts and message through pickling and copying, as `MetadataValidationError` does. So a conflict reported in another process reads the same here."""
    import copy

    with pytest.raises(ContextConflictError) as raised:
        CORE_CONTEXT.union(ZarrV3Context(codecs=[OTHER_GZIP]))
    error = raised.value
    error.add_note("seen in a union")
    for again in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
        assert again.conflicts == error.conflicts
        assert str(again) == str(error)
        assert str(again).startswith("codec 'gzip'")
        assert again.__notes__ == ["seen in a union"]


def test_a_conflict_names_the_declaration_as_the_document_writes_it_and_tells_the_definitions_apart() -> (
    None
):
    """A conflict found in a document reports the name the document writes, `r16`, not the name its definition is filed under, `r*`. It tells two definitions of one name apart by the configuration each declares, as the messages for consolidated entries do."""
    import dataclasses

    from zarr_metadata.model import ZarrV3ArrayMetadata
    from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT

    document = dict(
        ZarrV3ArrayMetadata.create_default(shape=(2,), data_type="r16", fill_value=[0, 0]).to_json()
    )
    model = ZarrV3ArrayMetadata(document, CORE_AND_EXTENSIONS_CONTEXT)
    other = dataclasses.replace(RAW_BYTES_DATA_TYPE, configuration=EmptyConfiguration)
    with pytest.raises(ContextConflictError) as raised:
        model.refined_in(
            CORE_AND_EXTENSIONS_CONTEXT.copy(
                update={"data_types": {**CORE_AND_EXTENSIONS_CONTEXT.data_types, "r*": other}}
            )
        )
    message = str(raised.value)
    assert message.startswith("data type 'r16'")
    assert "RawBytesConfiguration" in message
    assert "EmptyConfiguration" in message
    with pytest.raises(ContextConflictError) as united:
        ZarrV3Context(codecs=[GZIP_CODEC]).union(ZarrV3Context(codecs=[OTHER_GZIP]))
    assert str(united.value).count("gzip") >= 2
    assert "EmptyConfiguration" in str(united.value)


def test_each_slot_is_a_read_only_view_by_name() -> None:
    """A v3 context has one slot per kind, as `ZarrV3Context.kinds` lists them: the five extension points, and the extra fields of arrays and of groups. Each slot maps the name each definition is filed under to the definition, and cannot be changed in place."""
    assert dict(ZarrV3Context.kinds) == {
        "data_types": DataTypeDefinition,
        "chunk_grids": ChunkGridDefinition,
        "chunk_key_encodings": ChunkKeyEncodingDefinition,
        "codecs": CodecDefinition,
        "storage_transformers": StorageTransformerDefinition,
        "array_extra_fields": ArrayExtraFieldDefinition,
        "group_extra_fields": GroupExtraFieldDefinition,
    }
    assert CORE_CONTEXT.codecs["gzip"] is GZIP_CODEC
    assert CORE_CONTEXT.data_types["r*"] is RAW_BYTES_DATA_TYPE
    assert dict(CORE_CONTEXT.storage_transformers) == {}
    with pytest.raises(TypeError):
        CORE_CONTEXT.codecs["gzip"] = MY_GZIP  # pyright: ignore[reportIndexIssue]


def test_error_a_slot_refuses_a_definition_of_another_kind() -> None:
    """A definition of another kind than its slot holds raises `TypeError` naming the slot, the definition and its kind, at run time as a type checker does."""
    with pytest.raises(
        TypeError, match="codecs holds codec definitions, got 'bytes', a data type definition"
    ):
        ZarrV3Context(codecs=[BYTES_DATA_TYPE])  # pyright: ignore[reportArgumentType]


def test_error_a_slot_refuses_two_definitions_under_one_name() -> None:
    """Two different definitions under one name in a slot raise `ContextConflictError` naming both, because the context could not tell which one reads the name. `copy(update=...)` is the way to replace a definition."""
    with pytest.raises(ContextConflictError) as raised:
        ZarrV3Context(codecs=[GZIP_CODEC, OTHER_GZIP])
    (conflict,) = raised.value.conflicts
    assert (conflict.key, conflict.claimed, conflict.found) == (
        (CodecDefinition, "gzip"),
        GZIP_CODEC,
        OTHER_GZIP,
    )
