"""Reading one declaration against its definition: type-checked, checked by rules, and read in a context."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import pickle
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Final, NotRequired, cast

import pytest
from annotated_types import Ge, Predicate
from typing_extensions import TypedDict

from zarr_metadata import (
    JSONValue,
    ValidationProblem,
)
from zarr_metadata._json import is_object, refine_json
from zarr_metadata.definition import (
    AcceptedDeclaration,
    Context,
    Definition,
    EmptyConfiguration,
    Nested,
    RefusedDeclaration,
    UnclaimedDeclaration,
    canonical_of,
    configuration_of,
    resolve,
)
from zarr_metadata.definition._definition import (
    canonicalize,
    item_at,
    resolve_refined,
    with_defaults,
    without_defaults,
)
from zarr_metadata.model import (
    UNSET,
    ZarrV3ArrayMetadata,
    read_array_metadata_v3,
)
from zarr_metadata.typed_json import (
    check,
)
from zarr_metadata.v2.definition import (
    CORE_V2_CONTEXT,
    ZarrV2CodecDeclaration,
    ZarrV2CodecDefinition,
    ZarrV2DataTypeDeclaration,
)
from zarr_metadata.v3 import ZarrV3DeclarationJSON, ZarrV3MandatoryDeclarationJSON
from zarr_metadata.v3._envelope import ZarrV3Envelope
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.chunk_grid.regular import REGULAR_CHUNK_GRID
from zarr_metadata.v3.codec.gzip import GZIP_CODEC, GzipCodecConfiguration
from zarr_metadata.v3.data_type.int8 import INT8_DATA_TYPE
from zarr_metadata.v3.data_type.raw import RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.struct import STRUCT_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ArrayArrayCodecDefinition,
    ArrayExtraFieldDefinition,
    BytesBytesCodecDefinition,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    StorageTransformerDefinition,
    ZarrV3CodecDeclaration,
    ZarrV3Context,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from zarr_metadata.definition._envelope import Envelope


class AcmeStackConfiguration(TypedDict, closed=True):
    """A third-party container: a codec that holds a pipeline of codecs."""

    codecs: tuple[ZarrV3CodecDeclaration, ...]


def acme_stack_rules(
    configuration: AcmeStackConfiguration, nested: Nested
) -> Iterator[ValidationProblem]:
    # A rule may read a nested declaration's name, because rules run only on a
    # configuration whose nested envelopes are valid.
    for index, codec in enumerate(configuration["codecs"]):
        if (codec if isinstance(codec, str) else codec["name"]) == "acme.stack":
            yield ValidationProblem(
                ("codecs", index), "a stack does not hold itself", "invalid_value"
            )
        # The rule also uses what the context read: a codec of another kind is
        # refused, and a codec that nothing in the context claims is not checked.
        inner = nested.get(("codecs", index))
        definition = (
            inner.definition
            if isinstance(inner, (AcceptedDeclaration, RefusedDeclaration))
            else None
        )
        if isinstance(definition, CodecDefinition) and definition.kind != "bytes_bytes":
            yield ValidationProblem(
                ("codecs", index), "a stack holds bytes -> bytes codecs", "invalid_value"
            )


ACME_STACK = BytesBytesCodecDefinition(
    name="acme.stack",
    configuration=AcmeStackConfiguration,
    size="dynamic",
    rules=acme_stack_rules,
)


class AcmeLevelConfiguration(TypedDict, closed=True):
    """With postponed annotations, as in this module, `NotRequired` is written as a string."""

    level: NotRequired[int]


class AcmeTotalConfiguration(TypedDict, total=False, closed=True):
    level: int


class AcmeTreeConfiguration(TypedDict, closed=True):
    """A recursive configuration, nested to any depth, as JSON can be."""

    label: str
    children: tuple[AcmeTreeConfiguration, ...]


class ByCodec(TypedDict, closed=True):
    codec: ZarrV3CodecDeclaration
    weight: int


class Raw(TypedDict, closed=True):
    codec: Mapping[str, JSONValue]
    note: str


class AcmeFallbackConfiguration(TypedDict, closed=True):
    """A union whose branches disagree on whether `codec` is a declaration."""

    fallback: ByCodec | Raw


class AcmeRoutesConfiguration(TypedDict, extra_items=ZarrV3CodecDeclaration):
    """Every key is a route, and holds the codec for that route."""


ACME_BOUNDS: Final = {"level": (0, 9), "window": (9, 15)}


class AcmeBoundedConfiguration(TypedDict, closed=True):
    level: int
    window: NotRequired[int]


def acme_bounded_rules(
    configuration: AcmeBoundedConfiguration, nested: Nested
) -> Iterator[ValidationProblem]:
    # Every key the rule sees is declared by its TypedDict.
    for key, value in cast("Mapping[str, int]", configuration).items():
        low, high = ACME_BOUNDS[key]
        if not low <= value <= high:
            yield ValidationProblem((key,), f"expected {low} to {high}", "invalid_value")


class AcmePairedConfiguration(TypedDict, closed=True):
    first: NotRequired[int]
    second: NotRequired[int]


def acme_paired_rules(
    configuration: AcmePairedConfiguration, nested: Nested
) -> Iterator[ValidationProblem]:
    if ("first" in configuration) != ("second" in configuration):
        yield ValidationProblem((), "expected first and second, or neither", "invalid_value")


ACME_LEVEL = BytesBytesCodecDefinition(
    name="acme.level", configuration=AcmeLevelConfiguration, size="dynamic"
)
ACME_TOTAL = BytesBytesCodecDefinition(
    name="acme.total", configuration=AcmeTotalConfiguration, size="dynamic"
)
ACME_TREE = BytesBytesCodecDefinition(
    name="acme.tree", configuration=AcmeTreeConfiguration, size="dynamic"
)
ACME_FALLBACK = BytesBytesCodecDefinition(
    name="acme.fallback",
    configuration=AcmeFallbackConfiguration,
    size="dynamic",
)
ACME_ROUTES = BytesBytesCodecDefinition(
    name="acme.routes", configuration=AcmeRoutesConfiguration, size="dynamic"
)
ACME_BOUNDED = BytesBytesCodecDefinition(
    name="acme.bounded",
    configuration=AcmeBoundedConfiguration,
    size="dynamic",
    rules=acme_bounded_rules,
)
ACME_PAIRED = BytesBytesCodecDefinition(
    name="acme.paired",
    configuration=AcmePairedConfiguration,
    size="dynamic",
    rules=acme_paired_rules,
)

CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.union(
    ZarrV3Context(
        codecs=[
            ACME_STACK,
            ACME_LEVEL,
            ACME_TOTAL,
            ACME_TREE,
            ACME_FALLBACK,
            ACME_ROUTES,
            ACME_BOUNDED,
            ACME_PAIRED,
        ]
    )
)


INT8: Final = AcceptedDeclaration(
    json="int8", name="int8", definition=INT8_DATA_TYPE, configuration={}
)
"""An `int8` declaration as a context reads it: read by its definition, with no nested declarations."""


def _locs(problems: tuple[ValidationProblem, ...]) -> list[tuple[tuple[str | int, ...], str]]:
    return [(found.loc, found.kind) for found in problems]


def test_core_is_a_subset_of_core_and_extensions() -> None:
    """Each slot of `CORE_CONTEXT` files a subset of what the same slot of `CORE_AND_EXTENSIONS_CONTEXT` files."""
    for kind in ZarrV3Context.kinds.values():
        assert (
            CORE_CONTEXT.definitions_of(kind).items()
            <= CORE_AND_EXTENSIONS_CONTEXT.definitions_of(kind).items()
        )


def test_a_read_declaration_keeps_the_declarations_it_read_inside() -> None:
    # Keyed by location in the configuration, as the context read them.
    shard = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2],
            "codecs": ["bytes"],
            "index_codecs": ["bytes", "crc32c"],
        },
    }
    resolved, _ = resolve(shard, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert {loc: inner.json for loc, inner in resolved.nested.items()} == {
        ("codecs", 0): "bytes",
        ("index_codecs", 0): "bytes",
        ("index_codecs", 1): "crc32c",
    }
    cast_value = {"name": "cast_value", "configuration": {"data_type": "int8"}}
    resolved, _ = resolve(cast_value, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert resolved.nested[("data_type",)] == INT8
    # A declaration with no nested declarations has nothing inside. A declaration that nothing
    # in the context claims holds no declarations at all. A declaration refused by its check
    # or rules keeps the nested declarations it read.
    assert resolve("int8", DataTypeDefinition, CORE_CONTEXT)[0] == INT8
    unclaimed = {"name": "acme.cast", "configuration": {"data_type": "int8"}}
    assert isinstance(
        resolve(unclaimed, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[0], UnclaimedDeclaration
    )
    refused = {"name": "cast_value", "configuration": {"data_type": "int8", "rounding": 1}}
    resolved, _ = resolve(refused, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert resolved.nested[("data_type",)] == INT8


@pytest.mark.parametrize(
    ("declaration", "kind", "name"),
    [
        ("int8", DataTypeDefinition, "int8"),
        ({"name": "gzip", "configuration": {"level": 1}}, CodecDefinition, "gzip"),
        # Raw bits: the name as written, not the name its definition is filed under.
        ("r16", DataTypeDefinition, "r16"),
        ({"name": "acme.codec"}, CodecDefinition, "acme.codec"),
        ({"configuration": {}}, CodecDefinition, None),
        (5, CodecDefinition, None),
    ],
    ids=["bare-name", "object", "raw-bits", "unclaimed", "no-name", "not-a-declaration"],
)
def test_a_reading_says_the_name_the_declaration_was_written_with(
    declaration: JSONValue, kind: type[Definition[Any]], name: str | None
) -> None:
    assert resolve(declaration, kind, CORE_AND_EXTENSIONS_CONTEXT)[0].name == name


KINDLESS: Final = Definition(name="acme.kindless", configuration=EmptyConfiguration)
"""A definition with no kind, which no context can file."""


@pytest.mark.parametrize(
    ("built", "read_as"),
    [
        (INT8, DataTypeDefinition),
        # A name read by a definition filed under a different name, as raw bits are.
        (
            AcceptedDeclaration(
                json="r16", name="r16", definition=RAW_BYTES_DATA_TYPE, configuration={"bits": 16}
            ),
            DataTypeDefinition,
        ),
        # Type arguments are dropped, as `resolve` drops them.
        (
            UnclaimedDeclaration(json="acme.t", name="acme.t", read_as=DataTypeDefinition[Any]),
            DataTypeDefinition,
        ),
        (
            RefusedDeclaration(
                json="int8",
                name="int8",
                read_as=DataTypeDefinition[Any],
                definition=INT8_DATA_TYPE,
            ),
            DataTypeDefinition,
        ),
        # Not a declaration, so it has no name and nothing claims it.
        (RefusedDeclaration(json=5, name=None, read_as=CodecDefinition), CodecDefinition),
    ],
    ids=["read", "raw-bits", "unclaimed", "refused", "refused-nameless"],
)
def test_a_declaration_built_by_hand_is_of_the_kind_it_says(
    built: AcceptedDeclaration[Any] | UnclaimedDeclaration | RefusedDeclaration[Any],
    read_as: type[Definition[Any]],
) -> None:
    assert built.read_as is read_as


class _HoldsAV2DataType(TypedDict, closed=True):
    """A v3 configuration with a member that holds a v2 data type declaration."""

    dt: ZarrV2DataTypeDeclaration


class _HoldsAV3Codec(TypedDict, closed=True):
    """A v2 configuration with a member that holds a v3 codec declaration."""

    inner: ZarrV3CodecDeclaration


class _HoldsV2DataTypes(TypedDict, closed=True):
    """A v3 configuration with a member that holds an array of v2 data type declarations."""

    dts: tuple[ZarrV2DataTypeDeclaration, ...]


class _HoldsANestedV2DataType(TypedDict, closed=True):
    """A v3 configuration with a member that holds an object with a v2 data type declaration."""

    nested: _HoldsAV2DataType


class _HoldsAV2Codec(TypedDict, closed=True):
    """A v3 configuration with a member that holds a v2 codec declaration."""

    inner: ZarrV2CodecDeclaration


class _HoldsV3Codecs(TypedDict, closed=True):
    """A v2 configuration with a member that holds an array of v3 codec declarations."""

    inner: tuple[ZarrV3CodecDeclaration, ...]


@pytest.mark.parametrize(
    ("build", "named"),
    [
        (
            lambda: ArrayArrayCodecDefinition(
                name="acme.mix", configuration=_HoldsAV2DataType, size="static"
            ),
            "ZarrV2DataTypeDeclaration",
        ),
        (
            lambda: ZarrV2CodecDefinition(name="acme_mix", configuration=_HoldsAV3Codec),
            "ZarrV3CodecDeclaration",
        ),
        (
            lambda: ArrayArrayCodecDefinition(
                name="acme.mix", configuration=_HoldsV2DataTypes, size="static"
            ),
            "ZarrV2DataTypeDeclaration",
        ),
        (
            lambda: ArrayArrayCodecDefinition(
                name="acme.mix",
                configuration=_HoldsANestedV2DataType,
                size="static",
            ),
            "ZarrV2DataTypeDeclaration",
        ),
        (
            lambda: ZarrV2CodecDefinition(name="acme_mix", configuration=_HoldsV3Codecs),
            "ZarrV3CodecDeclaration",
        ),
        (
            lambda: ArrayArrayCodecDefinition(
                name="acme.mix", configuration=_HoldsAV2Codec, size="static"
            ),
            "ZarrV2CodecDeclaration",
        ),
    ],
    ids=[
        "v3-holding-v2",
        "v2-holding-v3",
        "v3-holding-an-array-of-v2",
        "v3-holding-v2-nested",
        "v2-holding-an-array-of-v3",
        "v3-holding-a-v2-codec",
    ],
)
def test_error_a_configuration_holding_a_declaration_of_the_other_format(
    build: Callable[[], object], named: str
) -> None:
    """A definition reads the declarations of its own format only: a document of one format never holds a declaration of the other. A configuration with a member that holds the other format's declaration alias, directly, as the items of an array, or inside a nested TypedDict, is refused when the definition is built, with a `TypeError` that names the alias, so no read of it fails part way."""
    with pytest.raises(TypeError, match=named):
        build()


@pytest.mark.parametrize("definition", [None, KINDLESS], ids=["none", "kindless"])
def test_error_a_declaration_read_by_hand_by_what_is_not_a_definition_of_a_kind(
    definition: Definition[Any] | None,
) -> None:
    with pytest.raises(TypeError, match="a declaration read is read by a definition of a kind"):
        AcceptedDeclaration(
            json="acme.kindless",
            name="acme.kindless",
            definition=definition,  # pyright: ignore[reportArgumentType]
            configuration={},
        )


@pytest.mark.parametrize("name", ["int16", "r16"])
def test_error_a_declaration_read_by_hand_by_a_definition_filed_under_another_name(
    name: str,
) -> None:
    with pytest.raises(
        TypeError, match=f"a declaration named '{name}' is read by the definition filed under it"
    ):
        AcceptedDeclaration(json=name, name=name, definition=INT8_DATA_TYPE, configuration={})


def test_error_a_declaration_refused_by_hand_by_a_definition_of_another_kind() -> None:
    with pytest.raises(
        TypeError,
        match="read as a DataTypeDefinition is read by one, got BytesBytesCodecDefinition",
    ):
        RefusedDeclaration(
            json="gzip", name="gzip", read_as=DataTypeDefinition, definition=GZIP_CODEC
        )


@pytest.mark.parametrize("name", ["int16", None])
def test_error_a_declaration_refused_by_hand_by_a_definition_filed_under_another_name(
    name: str | None,
) -> None:
    with pytest.raises(
        TypeError, match=f"a declaration named {name!r} is read by the definition filed under it"
    ):
        RefusedDeclaration(
            json=name, name=name, read_as=DataTypeDefinition, definition=INT8_DATA_TYPE
        )


@pytest.mark.parametrize(
    "build",
    [
        lambda: UnclaimedDeclaration(json="acme.t", name="acme.t", read_as=Definition),
        lambda: RefusedDeclaration(json="acme.t", name="acme.t", read_as=Definition),
    ],
    ids=["unclaimed", "refused"],
)
def test_error_a_declaration_built_by_hand_of_no_kind(build: Callable[[], object]) -> None:
    with pytest.raises(TypeError, match="is not a kind of metadata"):
        build()


def test_error_a_declaration_nothing_claims_built_by_hand_without_a_name() -> None:
    with pytest.raises(TypeError, match="a declaration nothing in the context claims is named"):
        UnclaimedDeclaration(json=5, name=None, read_as=CodecDefinition)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("declaration", "kind", "written"),
    [
        # A data type with nothing to configure is written as its bare name,
        # however it was written; every other declaration is written as an object.
        ("int8", DataTypeDefinition, "int8"),
        (
            {"name": "int8", "configuration": {}, "must_understand": True},
            DataTypeDefinition,
            "int8",
        ),
        ("crc32c", CodecDefinition, {"name": "crc32c"}),
        ("default", ChunkKeyEncodingDefinition, {"name": "default"}),
        (
            {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            ChunkGridDefinition,
            {"name": "regular", "configuration": {"chunk_shape": (2, 3)}},
        ),
        # Each declaration held in a configuration is written the same way.
        (
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2],
                    "codecs": ["bytes"],
                    "index_codecs": ["bytes", {"name": "crc32c", "configuration": {}}],
                },
            },
            CodecDefinition,
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": (2,),
                    "codecs": ({"name": "bytes"},),
                    "index_codecs": ({"name": "bytes"}, {"name": "crc32c"}),
                },
            },
        ),
        (
            {"name": "cast_value", "configuration": {"data_type": {"name": "int8"}}},
            CodecDefinition,
            {"name": "cast_value", "configuration": {"data_type": "int8"}},
        ),
        # Inside it, an unclaimed declaration is written the same way, and a
        # refused declaration is written as it was.
        (
            {
                "name": "acme.stack",
                "configuration": {
                    "codecs": [
                        "zfpy",
                        {"name": "gzip", "configuration": {"level": 12}, "must_understand": True},
                    ]
                },
            },
            CodecDefinition,
            {
                "name": "acme.stack",
                "configuration": {
                    "codecs": (
                        {"name": "zfpy"},
                        {"name": "gzip", "configuration": {"level": 12}, "must_understand": True},
                    )
                },
            },
        ),
        # A name that carries its configuration is written on its own.
        ("r16", DataTypeDefinition, "r16"),
        ({"name": "r16", "configuration": {}}, DataTypeDefinition, "r16"),
        # Nothing in the context claims it, so its configuration is kept as written.
        ("zfpy", CodecDefinition, {"name": "zfpy"}),
        (
            {"name": "zfpy", "configuration": {"x": [1]}},
            CodecDefinition,
            {"name": "zfpy", "configuration": {"x": (1,)}},
        ),
        ({"name": "acme.t", "configuration": {}}, DataTypeDefinition, "acme.t"),
    ],
    ids=[
        "data-type",
        "data-type-spelled-out",
        "codec",
        "chunk-key-encoding",
        "configured",
        "nested",
        "nested-data-type",
        "nested-unclaimed-and-refused",
        "raw-bits",
        "raw-bits-spelled-out",
        "unclaimed-codec",
        "unclaimed-configured",
        "unclaimed-data-type",
    ],
)
def test_a_declaration_is_written_as_every_reader_takes_it(
    declaration: JSONValue, kind: type[Definition[Any]], written: JSONValue
) -> None:
    resolved, _ = resolve(declaration, kind, CONTEXT)
    assert isinstance(resolved, (AcceptedDeclaration, UnclaimedDeclaration))
    assert resolved.to_json() == written


@pytest.mark.parametrize(
    ("declaration", "kind", "variant", "configuration", "problems"),
    [
        (
            {"name": "gzip", "configuration": {"level": 5}},
            CodecDefinition,
            AcceptedDeclaration,
            {"level": 5},
            [],
        ),
        ("crc32c", CodecDefinition, AcceptedDeclaration, {}, []),
        ({"name": "crc32c"}, CodecDefinition, AcceptedDeclaration, {}, []),
        ({"name": "crc32c", "configuration": {}}, CodecDefinition, AcceptedDeclaration, {}, []),
        ({"name": "crc32c", "must_understand": True}, CodecDefinition, AcceptedDeclaration, {}, []),
        ("bytes", CodecDefinition, AcceptedDeclaration, {}, []),
        (
            {"name": "bytes", "configuration": {"endian": "big"}},
            CodecDefinition,
            AcceptedDeclaration,
            {"endian": "big"},
            [],
        ),
        (
            {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            ChunkGridDefinition,
            AcceptedDeclaration,
            {"chunk_shape": (2, 3)},
            [],
        ),
        # An unknown key is not fatal: it is reported and left out of the
        # configuration, and the declaration is still read.
        (
            {"name": "gzip", "configuration": {"level": 5, "extra": 1}},
            CodecDefinition,
            AcceptedDeclaration,
            {"level": 5},
            [(("configuration", "extra"), "unknown_key")],
        ),
        # The rules see only keys that the TypedDict declares.
        (
            {"name": "acme.bounded", "configuration": {"level": 5, "windw": 10}},
            CodecDefinition,
            AcceptedDeclaration,
            {"level": 5},
            [(("configuration", "windw"), "unknown_key")],
        ),
        # A key that is not required, written as a string under postponed
        # annotations, and every key of a `total=False` TypedDict.
        ("acme.level", CodecDefinition, AcceptedDeclaration, {}, []),
        ("acme.total", CodecDefinition, AcceptedDeclaration, {}, []),
        # A kind with type arguments is the same kind.
        (
            {"name": "gzip", "configuration": {"level": 5}},
            CodecDefinition[Any],
            AcceptedDeclaration,
            {"level": 5},
            [],
        ),
        (
            {
                "name": "acme.tree",
                "configuration": {"label": "a", "children": [{"label": "b", "children": []}]},
            },
            CodecDefinition,
            AcceptedDeclaration,
            {"label": "a", "children": ({"label": "b", "children": ()},)},
            [],
        ),
        # Only the union branch that matched has its nested declarations read. Here
        # `codec` is plain JSON, not a gzip with a missing configuration.
        (
            {
                "name": "acme.fallback",
                "configuration": {"fallback": {"codec": {"name": "gzip"}, "note": "x"}},
            },
            CodecDefinition,
            AcceptedDeclaration,
            {"fallback": {"codec": {"name": "gzip"}, "note": "x"}},
            [],
        ),
        # `extra_items` is a declaration alias: every other key holds a codec,
        # stored as a document writes it.
        (
            {"name": "acme.routes", "configuration": {"fast": "crc32c"}},
            CodecDefinition,
            AcceptedDeclaration,
            {"fast": {"name": "crc32c"}},
            [],
        ),
        # Nothing in the context claims it, so it is not checked and not refused.
        (
            {"name": "zfpy", "configuration": {"x": 1}},
            CodecDefinition,
            UnclaimedDeclaration,
            None,
            [],
        ),
        # A nested declaration is read in the same context and stored as a document
        # writes it. A nested declaration that nothing in the context claims is not checked.
        (
            {"name": "acme.stack", "configuration": {"codecs": ["crc32c", "zfpy"]}},
            CodecDefinition,
            AcceptedDeclaration,
            {"codecs": ({"name": "crc32c"}, {"name": "zfpy"})},
            [],
        ),
    ],
    ids=[
        "gzip",
        "bare-name",
        "object-without-configuration",
        "empty-configuration",
        "must-understand",
        "bytes-bare",
        "bytes-endian",
        "regular-grid",
        "unknown-key",
        "unknown-key-before-the-rules",
        "not-required-postponed",
        "total-false",
        "kind-with-type-arguments",
        "recursive",
        "union-branch-that-read",
        "extra-items-of-declarations",
        "unclaimed",
        "nested",
    ],
)
def test_a_declaration_is_read_in_a_context(
    declaration: object,
    kind: type[Definition[Any]],
    variant: type,
    configuration: dict[str, object] | None,
    problems: list[tuple[tuple[str | int, ...], str]],
) -> None:
    resolved, found = resolve(declaration, kind, CONTEXT)
    assert type(resolved) is variant
    assert (
        resolved.configuration if isinstance(resolved, AcceptedDeclaration) else None
    ) == configuration
    assert _locs(found) == problems


def test_error_a_rule_refuses_a_value() -> None:
    resolved, found = resolve(
        {"name": "gzip", "configuration": {"level": 12}}, CodecDefinition, CONTEXT
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert resolved.definition is GZIP_CODEC
    assert _locs(found) == [(("configuration", "level"), "invalid_value")]


def test_error_a_member_of_the_wrong_type_is_not_asked_of_the_rules() -> None:
    resolved, found = resolve(
        {"name": "gzip", "configuration": {"level": "5"}}, CodecDefinition, CONTEXT
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "level"), "invalid_type")]


def test_error_a_required_configuration_is_missing() -> None:
    resolved, found = resolve("gzip", CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration",), "missing_key")]


def test_error_the_configuration_is_not_an_object() -> None:
    # The result is a RefusedDeclaration, still claimed by the definition its name refers to.
    resolved, found = resolve({"name": "gzip", "configuration": 5}, CodecDefinition, CONTEXT)
    assert resolved == RefusedDeclaration(
        json={"name": "gzip", "configuration": 5},
        name="gzip",
        read_as=CodecDefinition,
        definition=GZIP_CODEC,
    )
    assert [found.loc for found in found] == [("configuration",)]


def test_error_must_understand_false_is_refused() -> None:
    # The envelope's problem is reported with the declaration. The configuration
    # was read, so a later layer can still check the data type.
    resolved, found = resolve(
        {"name": "int8", "must_understand": False}, DataTypeDefinition, CONTEXT
    )
    assert isinstance(resolved, AcceptedDeclaration)
    assert resolved.must_understand
    assert _locs(found) == [(("must_understand",), "invalid_value")]


def _by_model(member: str, declaration: dict[str, JSONValue]) -> list[object]:
    """The problems the array reader finds in `declaration`, written at `member` of a default array document, located from the declaration."""
    listed = member in ("codecs", "storage_transformers")
    document: dict[str, object] = dict(ZarrV3ArrayMetadata.create_default().to_json())
    document[member] = [declaration] if listed else declaration
    at = (member, 0) if listed else (member,)
    return [
        (problem.loc[len(at) :], problem.kind)
        for problem in read_array_metadata_v3(document).problems
        if problem.loc[: len(at)] == at
    ]


# One interpretation of the spec, applied by two readers: reading a declaration
# here, and the model's validator. If only one of them changes, one of the two
# tests below fails.
@pytest.mark.parametrize(
    ("member", "kind"),
    [("codecs", CodecDefinition), ("storage_transformers", StorageTransformerDefinition)],
)
def test_must_understand_false_is_read_wherever_the_model_reads_it(
    member: str, kind: type[Definition[Any]]
) -> None:
    # The spec supports the member on a codec and on a storage transformer.
    declaration: dict[str, JSONValue] = {"name": "acme.example", "must_understand": False}
    resolved, problems = resolve(declaration, kind, CORE_AND_EXTENSIONS_CONTEXT)
    assert _locs(problems) == _by_model(member, declaration) == []
    assert not resolved.must_understand


@pytest.mark.parametrize(
    ("member", "kind"),
    [
        ("data_type", DataTypeDefinition),
        ("chunk_grid", ChunkGridDefinition),
        ("chunk_key_encoding", ChunkKeyEncodingDefinition),
    ],
)
def test_error_must_understand_false_is_refused_wherever_the_model_refuses_it(
    member: str, kind: type[Definition[Any]]
) -> None:
    # The spec does not support the member on these three kinds.
    declaration: dict[str, JSONValue] = {"name": "acme.example", "must_understand": False}
    resolved, problems = resolve(declaration, kind, CORE_AND_EXTENSIONS_CONTEXT)
    assert _locs(problems) == _by_model(member, declaration)
    assert _locs(problems) == [(("must_understand",), "invalid_value")]
    assert resolved.must_understand


@pytest.mark.parametrize(
    ("declaration", "kind", "must_understand"),
    [
        ({"name": "crc32c", "must_understand": False}, CodecDefinition, False),
        ({"name": "acme.unknown", "must_understand": False}, CodecDefinition, False),
        ({"name": "acme.unknown", "must_understand": False}, StorageTransformerDefinition, False),
        (
            {"name": "gzip", "configuration": {"level": 99}, "must_understand": False},
            CodecDefinition,
            False,
        ),
        ({"name": "crc32c", "must_understand": True}, CodecDefinition, True),
        ({"name": "crc32c"}, CodecDefinition, True),
        ("crc32c", CodecDefinition, True),
        ({"name": "acme.unknown", "must_understand": 0}, CodecDefinition, True),
        ({"name": "int8", "must_understand": False}, DataTypeDefinition, True),
        ({"acme": {"must_understand": False}}, ArrayExtraFieldDefinition, False),
        ({"acme": {"must_understand": True}}, ArrayExtraFieldDefinition, True),
        ({"acme": {"a": 1}}, ArrayExtraFieldDefinition, True),
    ],
    ids=[
        "accepted-codec",
        "unclaimed-codec",
        "unclaimed-storage-transformer",
        "refused-codec",
        "true",
        "absent",
        "bare-name",
        "not-a-boolean",
        "a-kind-that-must-be-understood",
        "extra-field-waived",
        "extra-field-true",
        "extra-field-absent",
    ],
)
def test_a_declaration_says_whether_a_reader_must_understand_it(
    declaration: JSONValue, kind: type[Definition[Any]], must_understand: bool
) -> None:
    # An accepted, an unclaimed and a refused declaration each have
    # `must_understand`. It can be False only for a codec, a storage
    # transformer and an extra field.
    resolved, _ = resolve(declaration, kind, CONTEXT)
    assert resolved.must_understand == must_understand


ACME_CACHE = StorageTransformerDefinition(name="acme.cache", configuration=AcmeLevelConfiguration)
"""A storage transformer with one member, `level`."""
IGNORING = CONTEXT.union(ZarrV3Context(storage_transformers=[ACME_CACHE]))
"""`CONTEXT`, with a definition of the storage transformer `acme.cache`."""
IGNORABLE_SHARD: dict[str, JSONValue] = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": [1],
        "codecs": [
            {"name": "bytes", "must_understand": False},
            {"name": "acme.unknown", "must_understand": False},
        ],
        "index_codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c", "must_understand": False},
        ],
    },
}
"""A shard a reader must understand, that holds three codecs it may ignore: two the context claims and one it does not."""
MAY_BE_IGNORED: Final[tuple[tuple[str, dict[str, JSONValue], type[Definition[Any]]], ...]] = (
    ("claimed-codec", {"name": "crc32c", "must_understand": False}, CodecDefinition),
    (
        "claimed-codec-configured",
        {"name": "gzip", "configuration": {"level": 5}, "must_understand": False},
        CodecDefinition,
    ),
    ("unclaimed-codec", {"name": "acme.unknown", "must_understand": False}, CodecDefinition),
    (
        "claimed-storage-transformer",
        {"name": "acme.cache", "configuration": {"level": 1}, "must_understand": False},
        StorageTransformerDefinition,
    ),
    (
        "unclaimed-storage-transformer",
        {"name": "acme.unknown", "configuration": {"a": 1}, "must_understand": False},
        StorageTransformerDefinition,
    ),
)
"""Declarations that say a reader may ignore them, each in the simplest spelling, with an id and the kind to read it as in `IGNORING`."""


@pytest.mark.parametrize(
    ("declaration", "kind"),
    [case[1:] for case in MAY_BE_IGNORED],
    ids=[case[0] for case in MAY_BE_IGNORED],
)
def test_a_declaration_that_may_be_ignored_is_written_with_the_member(
    declaration: dict[str, JSONValue], kind: type[Definition[Any]]
) -> None:
    # `must_understand: false` changes what a reader that does not know the
    # declaration does, so every spelling keeps it.
    resolved, problems = resolve(declaration, kind, IGNORING)
    assert not isinstance(resolved, RefusedDeclaration)
    assert problems == ()
    assert not resolved.must_understand
    assert resolved.to_json() == declaration
    assert canonical_of(resolved, problems) == declaration
    wordier = {"configuration": {}, **declaration}
    assert canonicalize(wordier, kind, IGNORING) == (declaration, ())


def test_a_declaration_is_written_with_the_member_of_each_declaration_it_holds() -> None:
    # A codec inside another keeps the member too, in the outer
    # declaration's configuration and in each spelling of the outer one.
    resolved, problems = resolve(IGNORABLE_SHARD, CodecDefinition, IGNORING)
    assert isinstance(resolved, AcceptedDeclaration)
    assert problems == ()
    assert resolved.must_understand
    assert [inner.must_understand for inner in resolved.nested.values()] == [
        False,
        False,
        True,
        False,
    ]
    assert json.loads(json.dumps(resolved.to_json())) == IGNORABLE_SHARD
    assert json.loads(json.dumps(canonical_of(resolved, problems))) == IGNORABLE_SHARD
    configuration = cast("Mapping[str, Any]", resolved.configuration)
    assert [codec.get("must_understand") for codec in configuration["codecs"]] == [False, False]
    assert [codec.get("must_understand") for codec in configuration["index_codecs"]] == [
        None,
        False,
    ]


@pytest.mark.parametrize(
    ("declaration", "kind"),
    [case[1:] for case in MAY_BE_IGNORED],
    ids=[case[0] for case in MAY_BE_IGNORED],
)
def test_a_declaration_that_may_be_ignored_is_not_the_one_that_must_be_understood(
    declaration: dict[str, JSONValue], kind: type[Definition[Any]]
) -> None:
    # `must_understand` takes part in equality, in every spelling of the rest
    # of the declaration.
    resolved, _ = resolve(declaration, kind, IGNORING)
    understood = {key: value for key, value in declaration.items() if key != "must_understand"}
    assert resolved != resolve(understood, kind, IGNORING)[0]
    assert resolved != resolve({**declaration, "must_understand": True}, kind, IGNORING)[0]
    again, _ = resolve(dict(reversed(declaration.items())), kind, IGNORING)
    assert resolved == again
    assert hash(resolved) == hash(again)
    assert pickle.loads(pickle.dumps(resolved)) == resolved


def _ruled_by(
    rules: Callable[[GzipCodecConfiguration, Nested], Iterable[ValidationProblem]],
) -> Context:
    lying = replace(GZIP_CODEC, name="acme.gzip", rules=rules)
    return CORE_CONTEXT.union(ZarrV3Context(codecs=[lying]))


def test_error_a_rule_that_yields_something_else() -> None:
    def rules(configuration: GzipCodecConfiguration, nested: Nested) -> Iterator[ValidationProblem]:
        yield "level is too high"  # pyright: ignore[reportReturnType]

    with pytest.raises(TypeError, match="'acme.gzip': its rules yield ValidationProblem values"):
        resolve(
            {"name": "acme.gzip", "configuration": {"level": 1}},
            CodecDefinition,
            _ruled_by(rules),
        )


def test_error_a_rule_that_raises_says_whose_it_is() -> None:
    def rules(configuration: GzipCodecConfiguration, nested: Nested) -> Iterator[ValidationProblem]:
        yield from ({}[configuration["level"]],)

    with pytest.raises(KeyError) as raised:
        resolve(
            {"name": "acme.gzip", "configuration": {"level": 1}},
            CodecDefinition,
            _ruled_by(rules),
        )
    assert raised.value.__notes__ == [
        "raised by the rules of 'acme.gzip', reading ('configuration',)"
    ]


def test_error_a_rule_that_returns_none_says_whose_it_is() -> None:
    # A plain function that forgot to yield returns nothing to iterate.
    def rules(configuration: GzipCodecConfiguration, nested: Nested) -> None:
        return None

    with pytest.raises(TypeError, match="not iterable") as raised:
        resolve(
            {"name": "acme.gzip", "configuration": {"level": 1}},
            CodecDefinition,
            _ruled_by(rules),  # pyright: ignore[reportArgumentType]
        )
    assert raised.value.__notes__ == [
        "raised by the rules of 'acme.gzip', reading ('configuration',)"
    ]


def test_error_null_is_not_a_declaration() -> None:
    # JSON null is valid JSON. Refining it gives `None` with no problem,
    # which is not a usable result. Read as a declaration or checked as a
    # configuration, it is a value of the wrong type.
    resolved, found = resolve(None, CodecDefinition, CONTEXT)
    assert (resolved, _locs(found)) == (
        RefusedDeclaration(json=None, name=None, read_as=CodecDefinition),
        [((), "invalid_type")],
    )
    configuration, found = GZIP_CODEC.read_configuration(None)
    assert (configuration, _locs(found)) == (None, [((), "invalid_type")])


@pytest.mark.parametrize("level", [math.nan, b"9"], ids=["not-finite", "bytes"])
def test_error_a_level_gzip_does_not_read(level: object) -> None:
    # Its name still identifies the definition that claims it, which
    # reports the level. A number that is not finite is JSON, so the
    # refusal holds the declaration as written; a value that is not JSON
    # is stored as `UNSET`, because no document can hold it.
    resolved, found = resolve(
        {"name": "gzip", "configuration": {"level": level}}, CodecDefinition, CONTEXT
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert (resolved.name, resolved.definition) == ("gzip", GZIP_CODEC)
    held = resolved.json
    if isinstance(level, float):
        assert is_object(held)
        configuration = held["configuration"]
        assert is_object(configuration)
        assert (held["name"], set(held), math.isnan(cast("float", configuration["level"]))) == (
            "gzip",
            {"name", "configuration"},
            True,
        )
    else:
        assert held is UNSET
    assert [loc for loc, _ in _locs(found)] == [("configuration", "level")]


def test_error_a_value_that_is_not_a_declaration() -> None:
    resolved, found = resolve(5, CodecDefinition, CONTEXT)
    assert resolved == RefusedDeclaration(json=5, name=None, read_as=CodecDefinition)
    assert len(found) == 1


def test_error_a_regular_grid_extent_is_negative() -> None:
    resolved, found = resolve(
        {"name": "regular", "configuration": {"chunk_shape": [2, -1]}}, ChunkGridDefinition, CONTEXT
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "chunk_shape", 1), "invalid_value")]


def test_error_a_nested_declaration_is_judged_where_it_sits() -> None:
    # The problem belongs to the nested declaration. The declaration that holds it is
    # still read, as a document holding it would be.
    declaration = {
        "name": "acme.stack",
        "configuration": {"codecs": ["crc32c", {"name": "gzip", "configuration": {"level": 12}}]},
    }
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert isinstance(resolved.nested[("codecs", 1)], RefusedDeclaration)
    assert _locs(found) == [
        (("configuration", "codecs", 1, "configuration", "level"), "invalid_value")
    ]


def test_error_a_nested_declaration_in_extra_items_is_judged_where_it_sits() -> None:
    declaration = {
        "name": "acme.routes",
        "configuration": {"slow": {"name": "gzip", "configuration": {"level": 12}}},
    }
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert isinstance(resolved.nested[("slow",)], RefusedDeclaration)
    assert _locs(found) == [(("configuration", "slow", "configuration", "level"), "invalid_value")]


def test_error_a_nested_envelope_s_problem_is_its_own_and_the_rules_are_asked() -> None:
    # A nested envelope member that is not one is reported at its location,
    # as in a document, and the stack is still read.
    unread = {"name": "crc32c", "typo": 1}
    resolved, found = resolve(
        {"name": "acme.stack", "configuration": {"codecs": [unread]}}, CodecDefinition, CONTEXT
    )
    assert isinstance(resolved, AcceptedDeclaration)
    assert _locs(found) == [(("configuration", "codecs", 0, "typo"), "unknown_key")]
    # The stack's rules still run. One rule refuses the array -> bytes
    # codec it holds, which is a problem of the stack itself.
    resolved, found = resolve(
        {"name": "acme.stack", "configuration": {"codecs": [unread, "bytes"]}},
        CodecDefinition,
        CONTEXT,
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [
        (("configuration", "codecs", 1), "invalid_value"),
        (("configuration", "codecs", 0, "typo"), "unknown_key"),
    ]


def test_error_a_container_rule_is_not_asked_of_a_nested_declaration_that_is_not_json() -> None:
    # The stack's rule reads each nested declaration's name. A nested
    # declaration that holds a value of no JSON type is refused at its
    # location, and the rule does not run: it would read a declaration that
    # is not there. So the bytes codec beside it is not reported.
    unread = {"name": "gzip", "configuration": {"level": b"5"}}
    declaration = {"name": "acme.stack", "configuration": {"codecs": [unread, "bytes"]}}
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [
        (("configuration", "codecs", 0, "configuration", "level"), "invalid_type")
    ]


def test_error_a_container_rule_is_asked_of_a_nested_declaration_holding_a_non_finite_number() -> (
    None
):
    # The readers do not check that a number is finite, so the nested
    # declaration is read, and the stack's rule runs: it refuses the bytes codec beside it. The nested
    # codec's kind refuses its level, which is not an integer.
    unread = {"name": "gzip", "configuration": {"level": math.nan}}
    declaration = {"name": "acme.stack", "configuration": {"codecs": [unread, "bytes"]}}
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [
        (("configuration", "codecs", 1), "invalid_value"),
        (("configuration", "codecs", 0, "configuration", "level"), "invalid_type"),
    ]


def test_error_a_container_rule_is_not_asked_of_a_nested_declaration_whose_configuration_is_not_an_object() -> (
    None
):
    # The stack's rule reads each nested declaration's name and
    # configuration, so a nested declaration whose configuration is not an
    # object keeps the rule from running: the bytes codec beside it is not
    # reported.
    declaration = {
        "name": "acme.stack",
        "configuration": {"codecs": [{"name": "gzip", "configuration": 5}, "bytes"]},
    }
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "codecs", 0, "configuration"), "invalid_type")]


def test_error_a_container_rule_is_not_asked_of_a_malformed_nested_declaration() -> None:
    # The stack's rule reads each nested declaration's name. A nested declaration with no
    # name is reported at its location, and the rule does not run, as it
    # would not in `read_configuration`.
    declaration = {"name": "acme.stack", "configuration": {"codecs": [{"configuration": {}}]}}
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "codecs", 0, "name"), "missing_key")]
    assert ACME_STACK.read_configuration(declaration["configuration"])[0] is None


def test_error_a_rule_about_the_whole_configuration_lands_on_it() -> None:
    # A rule reports locations relative to the configuration. An empty
    # location is the configuration, whether it is checked alone or read in
    # a declaration.
    _, judged = ACME_PAIRED.read_configuration({"first": 1})
    _, read = resolve(
        {"name": "acme.paired", "configuration": {"first": 1}}, CodecDefinition, CONTEXT
    )
    assert _locs(judged) == [((), "invalid_value")]
    assert _locs(read) == [(("configuration",), "invalid_value")]


def test_error_a_rule_reads_the_declarations_the_configuration_holds_as_the_context_read_them() -> (
    None
):
    # `bytes` is an array -> bytes codec, which the stack's rule refuses
    # based on what the context read. `read_configuration` reads in no context,
    # so its rule sees no nested readings.
    declaration = {"name": "acme.stack", "configuration": {"codecs": ["crc32c", "bytes"]}}
    resolved, found = resolve(declaration, CodecDefinition, CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "codecs", 1), "invalid_value")]
    assert ACME_STACK.read_configuration(declaration["configuration"])[1] == ()


def test_error_a_nested_member_is_not_a_declaration() -> None:
    resolved, found = resolve(
        {"name": "acme.stack", "configuration": {"codecs": [5]}}, CodecDefinition, CONTEXT
    )
    assert isinstance(resolved, RefusedDeclaration)
    assert _locs(found) == [(("configuration", "codecs", 0), "invalid_type")]


def test_check_needs_nothing_but_the_value_and_a_typeddict() -> None:
    # The first step checks JSON against a TypedDict. A nested declaration is only
    # an envelope here, so no context is needed and no name is checked.
    assert check({"level": 5}, GzipCodecConfiguration) == ({"level": 5}, ())
    stack, problems = check({"codecs": ["gzip", {"name": "anything"}]}, AcmeStackConfiguration)
    assert (stack, problems) == ({"codecs": ("gzip", {"name": "anything"})}, ())
    # The check and the reading agree on which union branch a value matches.
    fallback = {"fallback": {"codec": {"name": "gzip"}, "note": "x"}}
    assert check(fallback, AcmeFallbackConfiguration) == (fallback, ())


def test_check_reads_a_whole_array_document() -> None:
    # A null in `dimension_names`, a top-level key that the document type
    # does not declare (typed by its `extra_items`), and a dimension of
    # length 0.
    document = {
        **ZarrV3ArrayMetadata.create_default(shape=(0, 4)).to_json(),
        "dimension_names": [None, "x"],
        "acme": {"must_understand": False},
    }
    typed, problems = check(document, ZarrV3ArrayMetadataJSON)
    assert problems == ()
    assert typed is not None
    assert typed.get("dimension_names") == (None, "x")


def test_error_check_holds_an_array_document_s_shape_to_its_bound() -> None:
    document = {**ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json(), "shape": [-1]}
    typed, problems = check(document, ZarrV3ArrayMetadataJSON)
    assert typed is None
    assert [(found.loc, found.kind, dict(found.ctx)) for found in problems] == [
        (("shape", 0), "invalid_value", {"ge": 0})
    ]


def test_configuration_of_types_what_its_definition_read() -> None:
    """`configuration_of(declaration, definition)` returns, as a plain `dict`, the configuration of a declaration that `definition` read and accepted. It returns `None` for a declaration another definition read, for a declaration nothing claims, and for a declaration that `definition` claims but refused, whose configuration it did not read."""
    resolved, _ = resolve({"name": "gzip", "configuration": {"level": 5}}, CodecDefinition, CONTEXT)
    assert configuration_of(resolved, GZIP_CODEC) == {"level": 5}
    assert type(configuration_of(resolved, GZIP_CODEC)) is dict
    assert configuration_of(resolved, ACME_LEVEL) is None
    unclaimed, _ = resolve(
        {"name": "acme.x", "configuration": {"level": 1}}, CodecDefinition, CONTEXT
    )
    assert isinstance(unclaimed, UnclaimedDeclaration)
    assert configuration_of(unclaimed, GZIP_CODEC) is None
    refused, _ = resolve({"name": "gzip", "configuration": {"level": 12}}, CodecDefinition, CONTEXT)
    assert isinstance(refused, RefusedDeclaration)
    assert refused.definition is GZIP_CODEC
    assert configuration_of(refused, GZIP_CODEC) is None


class _ClaimsWithNoFormat:
    """A value with a `claimant` but no `zarr_format`."""

    def claimant(self, kind: object, name: str) -> None:
        return None


class _BooleanFormatContext(_ClaimsWithNoFormat):
    """A value whose `zarr_format` is a boolean, which no format is."""

    zarr_format = True


class _ClassWithAFormat:
    """A class, not an instance, that declares a format."""

    zarr_format = 3


class _RaisingClaimant:
    """A value whose `claimant` raises when it is looked up, and whose repr raises."""

    zarr_format = 3

    @property
    def claimant(self) -> object:
        raise RuntimeError

    def __repr__(self) -> str:
        raise RuntimeError


class _HugeFormat(_ClaimsWithNoFormat):
    """A value whose `zarr_format` is an integer too long to write."""

    zarr_format = 10**5000


@pytest.mark.parametrize(
    "context",
    [
        None,
        "CORE_CONTEXT",
        ZarrV3Context,
        _ClaimsWithNoFormat(),
        _BooleanFormatContext(),
        _ClassWithAFormat,
        _RaisingClaimant(),
        _HugeFormat(),
    ],
    ids=[
        "none",
        "a-string",
        "the-context-class",
        "no-format",
        "a-boolean-format",
        "a-class-with-a-format",
        "a-raising-claimant-and-repr",
        "a-huge-format",
    ],
)
def test_error_resolve_refuses_what_is_not_a_context(context: object) -> None:
    """`resolve` reads a declaration in a context, which it takes with no default. `None`, or any other value that is not a context raises `TypeError` naming it, rather than failing part way."""
    with pytest.raises(TypeError, match="a declaration is read in a context"):
        resolve({"name": "bytes"}, CodecDefinition, context)  # pyright: ignore[reportArgumentType]


def test_error_check_locates_what_is_not_the_typeddict() -> None:
    typed, problems = check({"level": "5", "extra": 1}, GzipCodecConfiguration)
    assert typed is None
    assert sorted(_locs(problems)) == [(("extra",), "unknown_key"), (("level",), "invalid_type")]


def test_error_check_judges_a_nested_envelope() -> None:
    typed, problems = check(
        {"codecs": [{"name": "gzip", "configuration": 3}]}, AcmeStackConfiguration
    )
    assert typed is None
    assert [found.loc for found in problems] == [("codecs", 0, "configuration")]


def test_read_configuration_leaves_out_a_member_a_nested_declaration_s_envelope_does_not_declare() -> (
    None
):
    # The member is reported as an unknown key and left out, as the checker
    # leaves out a key that a closed TypedDict does not declare. The
    # configuration is still returned.
    typed, problems = ACME_STACK.read_configuration({"codecs": [{"name": "crc32c", "x": 1}]})
    assert typed == {"codecs": ({"name": "crc32c"},)}
    assert _locs(problems) == [(("codecs", 0, "x"), "unknown_key")]


def test_error_read_configuration_refuses_a_nested_declaration_that_must_be_understood() -> None:
    # A data type must be understood. A `must_understand` of false on one is
    # not an unknown key, so the configuration is not returned.
    typed, problems = STRUCT_DATA_TYPE.read_configuration(
        {"fields": [{"name": "a", "data_type": {"name": "int8", "must_understand": False}}]}
    )
    assert typed is None
    assert _locs(problems) == [(("fields", 0, "data_type", "must_understand"), "invalid_value")]


def test_read_configuration_reads_a_nested_codec_that_may_be_ignored() -> None:
    # A nested codec may say `must_understand: false`, like a codec in a document.
    typed, problems = ACME_STACK.read_configuration(
        {"codecs": [{"name": "crc32c", "must_understand": False}]}
    )
    assert problems == ()
    assert typed == {"codecs": ({"name": "crc32c", "must_understand": False},)}


def test_read_configuration_is_the_check_and_then_the_rules() -> None:
    # For a caller with one configuration, the rules run only on a
    # configuration that passed the type check, so they never see a wrong type.
    assert GZIP_CODEC.read_configuration({"level": 5}) == ({"level": 5}, ())
    refused, problems = GZIP_CODEC.read_configuration({"level": 12})
    assert (refused, _locs(problems)) == (None, [(("level",), "invalid_value")])
    mistyped, problems = GZIP_CODEC.read_configuration({"level": "x"})
    assert (mistyped, _locs(problems)) == (None, [(("level",), "invalid_type")])


def test_a_context_takes_a_name_over() -> None:
    strict = BytesBytesCodecDefinition(
        name="gzip",
        configuration=GzipCodecConfiguration,
        size="dynamic",
        rules=lambda configuration, nested: (
            [ValidationProblem(("level",), "level 0 stores uncompressed", "invalid_value")]
            if configuration["level"] == 0
            else []
        ),
    )
    context = CORE_AND_EXTENSIONS_CONTEXT.copy(
        update={"codecs": {**CORE_AND_EXTENSIONS_CONTEXT.codecs, "gzip": strict}}
    )
    _, found = resolve({"name": "gzip", "configuration": {"level": 0}}, CodecDefinition, context)
    assert _locs(found) == [(("configuration", "level"), "invalid_value")]
    assert context.claimant(ChunkGridDefinition, "regular") is REGULAR_CHUNK_GRID


def test_a_context_is_shown_by_how_many_definitions_it_holds() -> None:
    # Kept short, because `help` shows it as a validator's default argument.
    count = sum(len(CORE_CONTEXT.definitions_of(kind)) for kind in ZarrV3Context.kinds.values())
    assert repr(CORE_CONTEXT) == f"ZarrV3Context(<{count} definitions>)"


def test_a_context_pickles_as_its_definitions_and_copies_as_itself() -> None:
    # A model holds the context it was read in, and takes it along to another process.
    again = pickle.loads(pickle.dumps(CORE_AND_EXTENSIONS_CONTEXT))
    assert again == CORE_AND_EXTENSIONS_CONTEXT
    assert again.codecs == CORE_AND_EXTENSIONS_CONTEXT.codecs
    assert copy.copy(CORE_CONTEXT) is CORE_CONTEXT
    assert copy.deepcopy(CORE_CONTEXT) is CORE_CONTEXT


LE: Final = {"name": "bytes", "configuration": {"endian": "little"}}
SHARD: Final = {"chunk_shape": [2], "codecs": [LE], "index_location": "end"}
NOSHUFFLE: Final = {"cname": "lz4", "clevel": 5, "shuffle": "noshuffle", "blocksize": 0}
CRC32C: Final = {"name": "crc32c"}


def _shard_of(codec: JSONValue, *, index_first: bool = False, chunk_shape: int = 2) -> JSONValue:
    """A shard that holds `codec`, with its `index_codecs` written before its `codecs` when `index_first`."""
    members: dict[str, JSONValue] = {"codecs": [codec], "index_codecs": [LE, CRC32C]}
    if index_first:
        members = dict(reversed(members.items()))
    return {"name": "sharding_indexed", "configuration": {"chunk_shape": [chunk_shape], **members}}


@pytest.mark.parametrize(
    ("one", "other", "kind", "equal"),
    [
        ("uint8", {"name": "uint8"}, DataTypeDefinition, True),
        ({"name": "bytes"}, {"name": "bytes", "configuration": {}}, CodecDefinition, True),
        (
            {"name": "gzip", "configuration": {"level": 1}},
            {"name": "gzip", "configuration": {"level": 1}, "must_understand": True},
            CodecDefinition,
            True,
        ),
        ("acme.codec", {"name": "acme.codec", "configuration": {}}, CodecDefinition, True),
        (
            {
                "name": "sharding_indexed",
                "configuration": {**SHARD, "index_codecs": [LE, "crc32c"]},
            },
            {
                "name": "sharding_indexed",
                "configuration": {**SHARD, "index_codecs": [LE, {"name": "crc32c"}]},
            },
            CodecDefinition,
            True,
        ),
        (
            {"name": "gzip", "configuration": {"level": 1}},
            {"name": "gzip", "configuration": {"level": 2}},
            CodecDefinition,
            False,
        ),
        (
            {"name": "acme.codec", "configuration": {"a": 1}},
            {"name": "acme.codec", "configuration": {"a": 2}},
            CodecDefinition,
            False,
        ),
        ("int8", "uint8", DataTypeDefinition, False),
        # The order of the members of an object means nothing, in a
        # configuration that holds declarations or one that holds none.
        (
            {"name": "sharding_indexed", "configuration": {**SHARD, "index_codecs": [LE]}},
            {
                "configuration": {"index_codecs": [LE], **dict(reversed(SHARD.items()))},
                "name": "sharding_indexed",
            },
            CodecDefinition,
            True,
        ),
        (
            _shard_of(_shard_of(LE)),
            _shard_of(_shard_of(LE, index_first=True), index_first=True),
            CodecDefinition,
            True,
        ),
        (
            {"name": "sharding_indexed", "configuration": {**SHARD, "index_codecs": [LE, CRC32C]}},
            {"name": "sharding_indexed", "configuration": {**SHARD, "index_codecs": [CRC32C, LE]}},
            CodecDefinition,
            False,
        ),
        (
            {"name": "zstd", "configuration": {"level": 1, "checksum": True}},
            {"configuration": {"checksum": True, "level": 1}, "name": "zstd"},
            CodecDefinition,
            True,
        ),
        # The spec's equivalences, which each definition's `canonical`
        # normalizes: a member at its default, a run-length encoding, and
        # leading zeros in a size.
        (
            {"name": "blosc", "configuration": {**NOSHUFFLE}},
            {"name": "blosc", "configuration": {**NOSHUFFLE, "typesize": 4}},
            CodecDefinition,
            True,
        ),
        (
            "default",
            {"name": "default", "configuration": {"separator": "/"}},
            ChunkKeyEncodingDefinition,
            True,
        ),
        (
            "default",
            {"name": "default", "configuration": {"separator": "."}},
            ChunkKeyEncodingDefinition,
            False,
        ),
        (
            {"name": "v2"},
            {"name": "v2", "configuration": {"separator": "."}},
            ChunkKeyEncodingDefinition,
            True,
        ),
        (
            {
                "name": "sharding_indexed",
                "configuration": {**SHARD, "index_codecs": [LE, "crc32c"]},
            },
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2],
                    "codecs": [LE],
                    "index_codecs": [LE, "crc32c"],
                },
            },
            CodecDefinition,
            True,
        ),
        (
            {"name": "zstd", "configuration": {"level": 3}},
            {"name": "zstd", "configuration": {"level": 3, "checksum": False}},
            CodecDefinition,
            True,
        ),
        (
            {"name": "zstd", "configuration": {"level": 3}},
            {"name": "zstd", "configuration": {"level": 3, "checksum": True}},
            CodecDefinition,
            False,
        ),
        (
            {"name": "rectilinear", "configuration": {"kind": "inline", "chunk_shapes": [[2, 2]]}},
            {
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": [[[2, 2]]]},
            },
            ChunkGridDefinition,
            True,
        ),
        ("r008", "r8", DataTypeDefinition, True),
    ],
    ids=[
        "bare-or-object",
        "no-or-empty-configuration",
        "must-understand-true-or-absent",
        "unclaimed-bare-or-object",
        "a-declaration-it-holds-bare-or-object",
        "another-configuration",
        "unclaimed-another-configuration",
        "another-name",
        "members-holding-declarations-in-another-order",
        "members-holding-declarations-in-another-order-two-deep",
        "declarations-in-another-order",
        "members-in-another-order",
        "blosc-typesize-noshuffle",
        "default-separator",
        "default-other-separator",
        "v2-separator",
        "sharding-index-location",
        "zstd-checksum-false",
        "zstd-checksum-true",
        "rectilinear-rle",
        "raw-bits-leading-zeros",
    ],
)
def test_two_declarations_are_equal_when_they_read_the_same(
    one: JSONValue, other: JSONValue, kind: type[Definition[Any]], equal: bool
) -> None:
    """However each declaration was spelled, equal declarations have the same simplest spelling and the same hash, though each is written back as it was read."""
    first, _ = resolve(one, kind, CORE_AND_EXTENSIONS_CONTEXT)
    second, _ = resolve(other, kind, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(first, (AcceptedDeclaration, UnclaimedDeclaration))
    assert isinstance(second, (AcceptedDeclaration, UnclaimedDeclaration))
    assert (first == second) is equal
    assert (canonical_of(first, ()) == canonical_of(second, ())) is equal
    if equal:
        assert hash(first) == hash(second)


def test_two_refused_declarations_are_equal_whatever_order_their_members_are_in() -> None:
    """A refused declaration is compared by what was written and by the declarations it holds, in the order of their locations, not of the members that hold them."""
    # A shard of inner chunks with no elements is refused, and still holds its codecs.
    first, _ = resolve(_shard_of(LE, chunk_shape=0), CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    second, _ = resolve(
        _shard_of(LE, chunk_shape=0, index_first=True), CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT
    )
    assert isinstance(first, RefusedDeclaration)
    assert isinstance(second, RefusedDeclaration)
    assert list(first.nested) != list(second.nested)
    assert first == second
    assert hash(first) == hash(second)


def test_a_declaration_copied_or_pickled_is_read_by_a_definition_equal_to_its_own() -> None:
    declaration, _ = resolve(
        {"name": "gzip", "configuration": {"level": 1}}, CodecDefinition, CORE_CONTEXT
    )
    for again in (pickle.loads(pickle.dumps(declaration)), copy.deepcopy(declaration)):
        assert again == declaration
        assert configuration_of(again, GZIP_CODEC) == {"level": 1}


def test_a_definition_is_shown_by_its_kind_and_name() -> None:
    # Kept short, because a reading that holds the definition shows it this way.
    assert repr(GZIP_CODEC) == "BytesBytesCodecDefinition(name='gzip')"
    assert repr(INT8_DATA_TYPE) == "DataTypeDefinition(name='int8')"


class Unreadable(TypedDict, closed=True):
    members: set[int]


class Loose(TypedDict):
    level: int


class AcmePlainConfiguration(TypedDict, closed=True):
    inner: ZarrV3DeclarationJSON


class AcmePlainMandatoryConfiguration(TypedDict, closed=True):
    inner: ZarrV3MandatoryDeclarationJSON


class AcmeDecimal(TypedDict, closed=True):
    value: Decimal  # noqa: F821 - a name the running module does not define  # pyright: ignore[reportUndefinedVariable]


class AcmeUnresolvedConfiguration(TypedDict, closed=True):
    inner: AcmeDecimal


@dataclass(frozen=True, kw_only=True, slots=True)
class AcmeCodecDefinition(CodecDefinition[Any]):
    """A reader's own codec subclass, under which no context files anything."""


def test_error_a_definition_configuration_is_a_typeddict() -> None:
    with pytest.raises(TypeError, match="give the TypedDict"):
        BytesBytesCodecDefinition(name="acme.bad", configuration=dict, size="dynamic")


def test_error_a_definition_member_is_a_shape_json_takes() -> None:
    with pytest.raises(TypeError, match="Unreadable: members is not a shape JSON takes"):
        BytesBytesCodecDefinition(name="acme.bad", configuration=Unreadable, size="dynamic")


def test_error_a_configuration_says_what_its_other_keys_are() -> None:
    # An open TypedDict would accept a misspelled key without reporting it.
    with pytest.raises(TypeError, match="Loose says nothing of the keys it does not declare"):
        BytesBytesCodecDefinition(name="acme.loose", configuration=Loose, size="dynamic")


class _KindWithNoAlias(Definition[Any], kind=True, format=3):
    _envelope: ClassVar[Envelope] = ZarrV3Envelope(may_be_ignored=False)
    label: ClassVar[str] = "widget"


def test_the_envelope_of_a_kind_with_no_alias_is_checked() -> None:
    """A kind that declares no alias has no JSON type of its own. Its envelope is still checked, and a name that is not an extension name is refused."""
    resolved, problems = resolve("Not A Name", _KindWithNoAlias, CORE_AND_EXTENSIONS_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert [(problem.loc, problem.kind) for problem in problems] == [((), "invalid_value")]


@pytest.mark.parametrize(
    "configuration",
    [AcmePlainConfiguration, AcmePlainMandatoryConfiguration],
    ids=["declaration", "mandatory-declaration"],
)
def test_error_a_member_typed_as_plain_declaration_json_is_refused(configuration: type) -> None:
    # It would be checked only as JSON, and its name would never be matched to a definition.
    with pytest.raises(TypeError, match="annotate it with the declaration alias of its kind"):
        BytesBytesCodecDefinition(name="acme.plain", configuration=configuration, size="dynamic")


def test_error_a_configuration_whose_annotations_do_not_resolve() -> None:
    # The error names the TypedDict that holds the annotation.
    with pytest.raises(TypeError, match="AcmeDecimal: name 'Decimal' is not defined"):
        BytesBytesCodecDefinition(
            name="acme.unresolved",
            configuration=AcmeUnresolvedConfiguration,
            size="dynamic",
        )


class AcmeUncheckedConfiguration(TypedDict, closed=True):
    digits: Annotated[str, Predicate(str.isdigit)]


def test_error_a_configuration_with_a_constraint_the_checker_does_not_read() -> None:
    # A constraint the checker did not enforce would promise something that is not checked.
    with pytest.raises(
        TypeError,
        match=(
            r"AcmeUncheckedConfiguration.digits: Predicate\(str.isdigit\) is not a constraint"
            r".*; check it in the definition's `rules`"
        ),
    ):
        BytesBytesCodecDefinition(
            name="acme.unchecked",
            configuration=AcmeUncheckedConfiguration,
            size="dynamic",
        )


def test_error_a_fill_value_with_a_constraint_its_type_cannot_take() -> None:
    with pytest.raises(TypeError, match="fill_value: ge: a bound is on a number, and a string"):
        DataTypeDefinition(
            name="acme.bounded", configuration=EmptyConfiguration, fill_value=Annotated[str, Ge(0)]
        )


def test_error_a_definition_name_is_a_string() -> None:
    with pytest.raises(TypeError, match="a definition's name is a string"):
        BytesBytesCodecDefinition(
            name=5,  # pyright: ignore[reportArgumentType]
            configuration=EmptyConfiguration,
            size="dynamic",
        )


def test_error_a_codec_is_built_as_one_of_its_kinds() -> None:
    with pytest.raises(TypeError, match="abstract class CodecDefinition"):
        CodecDefinition(  # pyright: ignore[reportAbstractUsage]
            name="acme.k", configuration=EmptyConfiguration, size="dynamic"
        )


def test_error_a_data_type_is_named_as_raw_bits_of_one_size_are_written() -> None:
    # `r16` is read as `r*`, so a definition filed under `r16` would never read anything.
    with pytest.raises(TypeError, match="to read raw bits your own way, define 'r\\*'"):
        DataTypeDefinition(name="r16", configuration=EmptyConfiguration)


def test_error_a_data_type_fill_value_no_checker_reads() -> None:
    with pytest.raises(TypeError, match="'acme.set': fill_value: "):
        DataTypeDefinition(name="acme.set", configuration=EmptyConfiguration, fill_value=set[int])


def test_error_a_data_type_fill_value_holding_a_declaration() -> None:
    # A fill value is a value of the data type, which no context reads as a declaration.
    with pytest.raises(
        TypeError, match="'acme.f': fill_value: ZarrV3CodecDeclaration holds a declaration"
    ):
        DataTypeDefinition(
            name="acme.f",
            configuration=EmptyConfiguration,
            fill_value=tuple[ZarrV3CodecDeclaration, ...],
        )


@pytest.mark.parametrize(
    ("kind", "member"),
    [
        (DataTypeDefinition, "rules"),
        (DataTypeDefinition, "canonical"),
        (DataTypeDefinition, "fill_value_rules"),
        (DataTypeDefinition, "storage"),
        (ChunkGridDefinition, "shape_rules"),
        (ChunkGridDefinition, "chunk_lengths"),
        (ArrayArrayCodecDefinition, "chunk_rules"),
        (ArrayArrayCodecDefinition, "chunk_canonical"),
        (ArrayArrayCodecDefinition, "transition"),
        (ArrayArrayCodecDefinition, "pipelines"),
    ],
)
def test_error_a_function_member_that_is_not_a_function(
    kind: type[Definition[Any]], member: str
) -> None:
    # Each member that the definition's annotations declare as a `Callable`.
    codec = {"size": "static"} if issubclass(kind, CodecDefinition) else {}
    with pytest.raises(TypeError, match=f"'acme.t': {member} is a function, got 'none'"):
        kind(name="acme.t", configuration=EmptyConfiguration, **codec, **{member: "none"})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("kind", [Definition, AcmeCodecDefinition])
def test_error_a_declaration_is_read_as_a_kind_of_metadata(kind: type[Definition[Any]]) -> None:
    # Nothing is filed under either kind, so the declaration would never be checked.
    with pytest.raises(TypeError, match="is not a kind of metadata"):
        resolve({"name": "gzip", "configuration": {"level": 99}}, kind, CONTEXT)


def test_error_a_context_refuses_a_definition_of_no_kind() -> None:
    """A definition that is no kind of v3 declaration has no slot, and a slot refuses it, at run time as a type checker does."""
    kindless = Definition(name="acme.kindless", configuration=EmptyConfiguration)
    with pytest.raises(TypeError, match="a definition of no kind"):
        ZarrV3Context(codecs=[kindless])  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("name", "valid"),
    [
        ("zstd", True),
        ("numcodecs.adler32", True),
        ("vlen-utf8", True),
        ("acme_x", True),
        ("r16", True),
        ("https://example.com/codec", True),
        ("urn:acme:codec", True),
        ("urn:acme:%C3%BC", True),
        ("x:", False),
        ("Int8:", False),
        ("a: b", False),
        ("urn:acme:codec\n", False),
        ("urn:acme:ü", False),
        # Whitespace in Python's `re` but not in ECMA-262, and the reverse.
        # Neither is a URI character, so both dialects reject them.
        ("urn:a\x1c", False),
        ("urn:a﻿", False),
        ("", False),
        (" ", False),
        ("Int8", False),
        ("9x", False),
        ("int8 ", False),
        ("int8\n", False),
        ("foo/bar", False),
        ("-int8", False),
        ("a", False),
        ("r*", False),
    ],
)
def test_an_extension_is_named_as_the_spec_names_one(name: str, valid: bool) -> None:
    """An extension name matches the spec's regex `^[a-z][a-z0-9-_.]+$`, or is a URI, which earlier versions of the spec required. Any other name is refused before any definition is consulted."""
    for declaration, at in ((name, ()), ({"name": name}, ("name",))):
        resolved, problems = resolve(declaration, CodecDefinition, CORE_CONTEXT)
        if valid:
            assert not isinstance(resolved, RefusedDeclaration)
            assert problems == ()
        else:
            assert isinstance(resolved, RefusedDeclaration)
            assert [(p.loc, p.kind) for p in problems] == [(at, "invalid_value")]
            assert "expected an extension name" in problems[0].message


def test_error_a_bad_name_is_a_problem_when_the_declaration_is_not_json_too() -> None:
    # On both paths the name is refused before any definition is consulted.
    # A declaration whose configuration is not JSON reports its name problem as
    # the JSON path does, and no definition is asked to claim it.
    declaration = {"name": "Acme", "configuration": {"x": b"x"}}
    resolved, problems = resolve(declaration, CodecDefinition, CORE_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert resolved.definition is None
    assert [(p.loc, p.kind) for p in problems] == [
        (("name",), "invalid_value"),
        (("configuration", "x"), "invalid_type"),
    ]


class _AnyCase(str):
    """A string that compares and hashes without regard to case."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and str.lower(self) == str.lower(other)

    def __hash__(self) -> int:
        return hash(str.lower(self))


def test_a_name_is_checked_as_it_is_written_not_as_a_string_it_equals() -> None:
    """A name is checked by its own characters. A string of a subclass may equal a string with other characters. One that is not an extension name is refused after an equal name was read. One that is an extension name is read after an equal string was refused."""
    assert resolve("crc32c", CodecDefinition, CORE_CONTEXT)[1] == ()
    shouted, problems = resolve(_AnyCase("CRC32C"), CodecDefinition, CORE_CONTEXT)
    assert isinstance(shouted, RefusedDeclaration)
    assert [(p.loc, p.kind) for p in problems] == [((), "invalid_value")]

    assert len(resolve("BYTES", CodecDefinition, CORE_CONTEXT)[1]) == 1
    assert len(resolve(_AnyCase("BYTES"), CodecDefinition, CORE_CONTEXT)[1]) == 1
    quiet, problems = resolve(_AnyCase("bytes"), CodecDefinition, CORE_CONTEXT)
    assert not isinstance(quiet, RefusedDeclaration)
    assert problems == ()


@pytest.mark.parametrize(
    ("envelope", "name_problem"),
    [({}, "missing_key"), ({"name": 3}, "invalid_type"), ({"name": None}, "invalid_type")],
    ids=["no-name", "a-number", "null"],
)
def test_error_a_declaration_with_no_name_reports_a_configuration_that_is_not_json(
    envelope: dict[str, object], name_problem: str
) -> None:
    """A declaration whose name is missing or not a string is refused for its name, and each value in its configuration that is not JSON is still reported, as for a name that is spelled badly. Otherwise one problem would hide the other."""
    declaration = {**envelope, "configuration": {"x": b"x", "y": 1}}
    resolved, problems = resolve(declaration, CodecDefinition, CORE_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert resolved.name is None
    assert [(p.loc, p.kind) for p in problems] == [
        (("name",), name_problem),
        (("configuration", "x"), "invalid_type"),
    ]


@pytest.mark.parametrize(
    "value",
    [{1: {"x": b"x"}}, {"a": 1, "b": b"x"}, {}, b"x"],
    ids=["a-key-that-is-not-a-string", "two-keys", "no-key", "not-an-object"],
)
def test_error_a_value_that_is_not_an_extension_member_has_one_problem(value: object) -> None:
    """An extension field is an object with one string key. A value of any other shape is refused with that one problem, at the member, whatever else it holds: what it holds is not looked at, because it is not known which part would be the member."""
    resolved, problems = resolve(value, ArrayExtraFieldDefinition, CORE_CONTEXT, ("f",))
    assert isinstance(resolved, RefusedDeclaration)
    assert [(p.loc, p.kind) for p in problems] == [(("f",), "invalid_type")]
    assert "expected a member, as an object with one string key" in problems[0].message


@pytest.mark.parametrize("name", ["Acme", "acme/x", "", "x"])
def test_error_a_definition_is_named_as_the_spec_names_an_extension(name: str) -> None:
    # No document could use this name, so the definition would never read anything.
    with pytest.raises(TypeError, match="so no document names it"):
        BytesBytesCodecDefinition(name=name, configuration=EmptyConfiguration, size="dynamic")


def test_error_a_declaration_built_by_hand_is_named_as_the_spec_names_one() -> None:
    with pytest.raises(TypeError, match="named as a document names a"):
        UnclaimedDeclaration(json="Int8", name="Int8", read_as=CodecDefinition)


def test_error_a_declaration_without_a_name_is_missing_one() -> None:
    resolved, problems = resolve({"configuration": {}}, CodecDefinition, CORE_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert [(p.loc, p.kind, p.message) for p in problems] == [
        (("name",), "missing_key", "missing required key 'name'")
    ]


@pytest.mark.parametrize("digits", [101, 4301])
def test_raw_bits_of_more_than_a_hundred_digits_are_no_size_but_a_name(digits: int) -> None:
    # `int` refuses to convert more than 4,300 digits, and no real size has a
    # hundred digits. Such a name is an extension name, which nothing in the
    # context claims.
    resolved, problems = resolve(
        "r" + "1" * digits, DataTypeDefinition, CORE_AND_EXTENSIONS_CONTEXT
    )
    assert type(resolved) is UnclaimedDeclaration
    assert problems == ()


def test_error_a_rule_that_writes_to_the_configuration_fails_there() -> None:
    # A definition's functions receive a read-only view of the declaration's own
    # configuration, so a function cannot change what a declaration holds.
    def writes(
        configuration: GzipCodecConfiguration, nested: Nested
    ) -> Iterator[ValidationProblem]:
        cast("dict[str, object]", configuration)["level"] = -1
        yield from ()

    context = CORE_CONTEXT.copy(
        update={
            "codecs": {**CORE_CONTEXT.codecs, "gzip": dataclasses.replace(GZIP_CODEC, rules=writes)}
        }
    )
    with pytest.raises(TypeError, match="does not support item assignment") as raised:
        resolve({"name": "gzip", "configuration": {"level": 1}}, CodecDefinition, context)
    assert raised.value.__notes__ == ["raised by the rules of 'gzip', reading ('configuration',)"]


def test_error_a_function_that_writes_to_the_configuration_fails_on_every_path() -> None:
    # `read_configuration` passes the rules the same read-only view that
    # `resolve` does, and `==` and `hash` pass one to `canonical`, as
    # `canonical_of` does.
    def writes(
        configuration: GzipCodecConfiguration, nested: Nested
    ) -> Iterator[ValidationProblem]:
        cast("dict[str, object]", configuration)["level"] = -1
        yield from ()

    with pytest.raises(TypeError, match="does not support item assignment"):
        dataclasses.replace(GZIP_CODEC, rules=writes).read_configuration({"level": 1})

    def folds_in_place(configuration: GzipCodecConfiguration) -> GzipCodecConfiguration:
        cast("dict[str, object]", configuration)["level"] = 0
        return configuration

    context = CORE_CONTEXT.copy(
        update={
            "codecs": {
                **CORE_CONTEXT.codecs,
                "gzip": dataclasses.replace(GZIP_CODEC, canonical=folds_in_place),
            }
        }
    )
    read, _ = resolve({"name": "gzip", "configuration": {"level": 1}}, CodecDefinition, context)
    with pytest.raises(TypeError, match="does not support item assignment"):
        hash(read)


def test_error_a_canonical_that_raises_says_which_definition_raised_it() -> None:
    def refuses(configuration: GzipCodecConfiguration) -> GzipCodecConfiguration:
        raise ValueError("no")

    context = CORE_CONTEXT.copy(
        update={
            "codecs": {
                **CORE_CONTEXT.codecs,
                "gzip": dataclasses.replace(GZIP_CODEC, canonical=refuses),
            }
        }
    )
    read, _ = resolve({"name": "gzip", "configuration": {"level": 1}}, CodecDefinition, context)
    with pytest.raises(ValueError, match="no") as raised:
        canonical_of(read, ())
    assert raised.value.__notes__ == ["raised by the canonical of 'gzip'"]


def test_error_a_declaration_s_configuration_and_nested_declarations_are_read_only() -> None:
    """A declaration's `json`, `configuration` and `nested` attributes are read-only at every level. So a declaration cannot be changed into a state where its key, `==` and `refines` disagree."""
    whole = {**SHARD, "index_codecs": [LE, {"name": "crc32c"}]}
    shard, _ = resolve(
        {"name": "sharding_indexed", "configuration": whole}, CodecDefinition, CORE_CONTEXT
    )
    assert isinstance(shard, AcceptedDeclaration)
    with pytest.raises(TypeError):
        shard.configuration["index_location"] = "start"  # pyright: ignore[reportIndexIssue]
    codecs = shard.configuration["codecs"]
    assert isinstance(codecs, tuple)
    inner = codecs[0]
    assert isinstance(inner, Mapping)
    with pytest.raises(TypeError):
        inner["name"] = "crc32c"  # pyright: ignore[reportIndexIssue]
    with pytest.raises(TypeError):
        del shard.nested[("codecs", 0)]  # pyright: ignore[reportIndexIssue]
    assert isinstance(shard.json, Mapping)
    with pytest.raises(TypeError):
        shard.json["name"] = "gzip"  # pyright: ignore[reportIndexIssue]
    unclaimed, _ = resolve(
        {"name": "acme.x", "configuration": {"a": [1]}}, CodecDefinition, CORE_CONTEXT
    )
    assert isinstance(unclaimed, UnclaimedDeclaration)
    with pytest.raises(TypeError):
        unclaimed.configuration["a"] = 2  # pyright: ignore[reportIndexIssue]
    refused, _ = resolve(
        {"name": "sharding_indexed", "configuration": {**whole, "index_location": "x"}},
        CodecDefinition,
        CORE_CONTEXT,
    )
    assert isinstance(refused, RefusedDeclaration)
    with pytest.raises(TypeError):
        del refused.nested[("codecs", 0)]  # pyright: ignore[reportIndexIssue]


def test_a_declaration_holding_declarations_is_copied_and_pickled_whole() -> None:
    """A declaration pickles and deep-copies together with the declarations it holds, and stays equal to itself, whether it is accepted, refused or unclaimed."""
    whole = {**SHARD, "index_codecs": [LE, {"name": "crc32c"}]}
    declarations = [
        resolve(
            {"name": "sharding_indexed", "configuration": whole}, CodecDefinition, CORE_CONTEXT
        )[0],
        resolve({"name": "acme.x", "configuration": {"a": [1]}}, CodecDefinition, CORE_CONTEXT)[0],
        resolve(
            {"name": "sharding_indexed", "configuration": {**whole, "index_location": "x"}},
            CodecDefinition,
            CORE_CONTEXT,
        )[0],
    ]
    for declaration in declarations:
        for again in (pickle.loads(pickle.dumps(declaration)), copy.deepcopy(declaration)):
            assert again == declaration
            assert type(again) is type(declaration)
            assert again.nested == declaration.nested


@pytest.mark.parametrize(
    "declaration",
    [
        "crc32c",
        {"name": "gzip", "configuration": {"level": 1}},
        {"name": "gzip", "configuration": {"level": 12}},
        {"name": "gzip", "configuration": {"level": 1}, "must_understand": False},
        {"name": "acme.x", "configuration": {"a": [1, {"b": None}]}},
        {"name": "BAD NAME"},
        {"name": "sharding_indexed", "configuration": {**SHARD, "index_location": "x"}},
        {"configuration": {}},
    ],
    ids=[
        "bare",
        "read",
        "refused",
        "may-be-ignored",
        "unclaimed",
        "ill-named",
        "nested-refused",
        "nameless",
    ],
)
def test_a_declaration_its_caller_refined_reads_as_resolve_reads_it(declaration: object) -> None:
    """`resolve_refined` is `resolve` for a caller that has already refined the declaration. It gives the same declaration and the same problems, at the same locations, with the same `input`."""
    refined, problems = refine_json(declaration, ("codecs", 0))
    assert problems == ()
    expected = resolve(declaration, CodecDefinition, CORE_CONTEXT, ("codecs", 0))
    found = resolve_refined(
        declaration, refined, problems, CodecDefinition, CORE_CONTEXT, ("codecs", 0)
    )
    assert found == expected
    assert [(p.loc, p.kind, p.input) for p in found[1]] == [
        (p.loc, p.kind, p.input) for p in expected[1]
    ]


def test_error_a_declaration_its_caller_found_not_to_be_json_is_refused_unread() -> None:
    """The problems `refine_json` found become the declaration's problems. The declaration is refused as not JSON, and its name still identifies the definition that claims it, as with `resolve`."""
    declaration = {"name": "gzip", "configuration": {"level": {1, 2}}}
    refined, problems = refine_json(declaration, ("codecs", 0))
    assert refined is None
    resolved, found = resolve_refined(
        declaration, refined, problems, CodecDefinition, CORE_CONTEXT, ("codecs", 0)
    )
    assert resolved == RefusedDeclaration(
        json=UNSET, name="gzip", read_as=CodecDefinition, definition=GZIP_CODEC
    )
    assert [(p.loc, p.kind) for p in found] == [
        (("codecs", 0, "configuration", "level"), "invalid_type")
    ]
    assert (resolved, found) == resolve(declaration, CodecDefinition, CORE_CONTEXT, ("codecs", 0))


def test_error_a_refined_declaration_is_not_read_in_a_context_of_the_other_format() -> None:
    with pytest.raises(TypeError, match="got a v2 context"):
        resolve_refined("gzip", "gzip", (), CodecDefinition, CORE_V2_CONTEXT)


V2_IN_V3_MESSAGE = "a v2 codec is a declaration of a Zarr v2 document, read in a context of that format, got a v3 context"
V3_IN_V2_MESSAGE = "a codec is a declaration of a Zarr v3 document, read in a context of that format, got a v2 context"


@pytest.mark.parametrize(
    ("declaration", "kind", "context", "message"),
    [
        ({"id": "gzip"}, ZarrV2CodecDefinition, CORE_CONTEXT, V2_IN_V3_MESSAGE),
        (5, ZarrV2CodecDefinition, CORE_CONTEXT, V2_IN_V3_MESSAGE),
        ({"name": "gzip"}, CodecDefinition, CORE_V2_CONTEXT, V3_IN_V2_MESSAGE),
        (5, CodecDefinition, CORE_V2_CONTEXT, V3_IN_V2_MESSAGE),
    ],
    ids=["v2-named", "v2-nameless", "v3-named", "v3-nameless"],
)
def test_error_resolve_refuses_a_kind_of_the_other_format_whatever_the_declaration(
    declaration: object, kind: type[Definition[Any]], context: Context, message: str
) -> None:
    """`resolve` with a kind of one format and a context of the other raises one `TypeError`, before it reads the declaration. So the message is the same for a declaration with a name that a context could look up and for a value with no name."""
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        resolve(declaration, kind, context)


@pytest.mark.parametrize(
    ("canonical", "configuration", "expected"),
    [
        (without_defaults(checksum=False), {"level": 3, "checksum": False}, {"level": 3}),
        (without_defaults(checksum=False), {"level": 3, "checksum": True}, None),
        (without_defaults(checksum=False), {"level": 3}, None),
        (without_defaults(checksum=False), {"level": 3, "checksum": 0}, None),
        (without_defaults(a="x", b=None), {"a": "x", "b": None, "c": 1}, {"c": 1}),
        (without_defaults(a=1), {"a": 1.0}, None),
    ],
    ids=[
        "drops-the-default",
        "keeps-another-value",
        "keeps-absent",
        "zero-is-not-false",
        "drops-each-default",
        "an-integer-is-not-a-float",
    ],
)
def test_without_defaults_drops_each_member_written_with_its_default(
    canonical: Callable[[Mapping[str, JSONValue]], Mapping[str, JSONValue]],
    configuration: dict[str, JSONValue],
    expected: dict[str, JSONValue] | None,
) -> None:
    """`without_defaults` removes each member written with the value its absence means, and leaves every other member as written. It compares a value as JSON, so `0` is not `False` and `1.0` is not `1`. It takes a mapping or the read-only view a definition hands its `canonical`, and changes neither. `expected` is None where the configuration is already canonical."""
    before = copy.deepcopy(configuration)
    for given in (configuration, MappingProxyType(configuration)):
        assert dict(canonical(given)) == (configuration if expected is None else expected)
        assert configuration == before


@pytest.mark.parametrize(
    ("canonical", "configuration", "expected"),
    [
        (with_defaults(level=1), {}, {"level": 1}),
        (with_defaults(level=1), {"level": 5}, {"level": 5}),
        (with_defaults(level=0, preset=None), {"level": 2}, {"level": 2, "preset": None}),
        (with_defaults(level=0, preset=None), {"level": 2, "preset": 1, "x": 0}, None),
        (
            with_defaults(level=0, preset=None),
            {"x": 0, "preset": 1, "level": 2},
            {"level": 2, "preset": 1, "x": 0},
        ),
    ],
    ids=[
        "writes-the-default",
        "keeps-a-written-value",
        "writes-each-absent-default",
        "returns-what-is-already-canonical",
        "orders-the-members",
    ],
)
def test_with_defaults_writes_each_absent_member_with_its_default(
    canonical: Callable[[Mapping[str, JSONValue]], Mapping[str, JSONValue]],
    configuration: dict[str, JSONValue],
    expected: dict[str, JSONValue] | None,
) -> None:
    """`with_defaults` writes each absent member with the value its absence means, and leaves every written member as written. The members with a default come first, in the order of the defaults. It takes a mapping or the read-only view a definition hands its `canonical`, and changes neither. `expected` is None where the configuration is already canonical: it is then returned as it is, which tells the caller that nothing was written."""
    before = copy.deepcopy(configuration)
    for given in (configuration, MappingProxyType(configuration)):
        found = canonical(given)
        if expected is None:
            assert found is given
        else:
            assert dict(found) == expected
            assert list(found) == list(expected)
        assert configuration == before


def test_declared_defaults_are_values() -> None:
    """Two canonical forms built from the same defaults, given in the same order, are equal and hash equal, so two definitions that hold them are the same definition. The order counts because `with_defaults` writes the members in it, so equal forms write a configuration the same way. They survive a pickle, a copy, and `dataclasses.replace`, which keeps the form in step with its new defaults. A canonical form that drops defaults is not one that writes them, and `0` and `False` are two defaults."""
    assert without_defaults(a=0, b="x") == without_defaults(a=0, b="x")
    assert hash(without_defaults(a=0, b="x")) == hash(without_defaults(a=0, b="x"))
    assert without_defaults(a=0) != without_defaults(a=False)
    assert without_defaults(a=0) != with_defaults(a=0)
    assert with_defaults(a=1, b=2) != with_defaults(b=2, a=1)
    assert list(with_defaults(b=2, a=1)({"c": 0, "a": 5})) == ["b", "a", "c"]
    for canonical in (without_defaults(a=0, b="x"), with_defaults(a=None)):
        for again in (pickle.loads(pickle.dumps(canonical)), copy.deepcopy(canonical)):
            assert again == canonical
            assert hash(again) == hash(canonical)
    replaced = dataclasses.replace(cast("Any", without_defaults(a=0)), defaults=(("a", 1),))
    assert replaced == without_defaults(a=1)
    assert replaced({"a": 1}) == {}


@pytest.mark.parametrize("build", [without_defaults, with_defaults])
def test_error_a_declared_default_that_is_not_a_scalar_is_refused(
    build: Callable[..., object],
) -> None:
    """A default is a string, a number, a boolean or null. Any other value raises `TypeError` where the definition is written, because a default that is a list or an object could be changed after the definition is built. The value checks its own defaults, so `dataclasses.replace` raises the same error."""
    refused = r"takes a string, a number, a boolean or null for 'a', got \[1\]"
    with pytest.raises(TypeError, match=refused):
        build(a=cast("Any", [1]))
    with pytest.raises(TypeError, match=refused):
        dataclasses.replace(cast("Any", build(a=0)), defaults=(("a", [1]),))


@pytest.mark.parametrize(
    ("path", "item"),
    [
        ((), {"a": ({"b": 1}, 2)}),
        (("a",), ({"b": 1}, 2)),
        (("a", 0, "b"), 1),
        (("a", 1), 2),
        (("a", 2), UNSET),
        (("a", -1), UNSET),
        (("b",), UNSET),
        (("a", "b"), UNSET),
        ((0,), UNSET),
        (("a", 1, "b"), UNSET),
    ],
)
def test_item_at_follows_a_location_into_json(path: tuple[str | int, ...], item: object) -> None:
    """`item_at` returns the item at a location, and `UNSET` when the location does not lead into the value: a key an object lacks, an index outside an array, or a step into a scalar."""
    assert item_at({"a": ({"b": 1}, 2)}, path) == item


class _CodecWithNested(TypedDict, closed=True):
    codecs: tuple[ZarrV3CodecDeclaration, ...]
    flag: NotRequired[bool]


class _CodecWithOptionalNested(TypedDict, closed=True):
    inner: NotRequired[ZarrV3CodecDeclaration | None]


class _RawBitsNoBits(TypedDict, closed=True):
    width: int


def test_declaration_key_passes_well_typed_nested_declarations_to_canonical() -> None:
    """`declaration_key` (used by `==` and `hash`) passes real nested declarations to `canonical`, not `None`."""

    def inspect_nested(cfg: _CodecWithNested) -> _CodecWithNested:
        assert all(isinstance(c, (str, Mapping)) for c in cfg["codecs"])
        return {"codecs": cfg["codecs"]} if cfg.get("flag") is False else cfg

    defn = BytesBytesCodecDefinition(
        name="acme.wrap",
        configuration=_CodecWithNested,
        size="dynamic",
        canonical=inspect_nested,
    )
    ctx = CORE_CONTEXT.union(ZarrV3Context(codecs=[defn]))
    first, _ = resolve(
        {"name": "acme.wrap", "configuration": {"codecs": [{"name": "crc32c"}], "flag": False}},
        CodecDefinition,
        ctx,
    )
    second, _ = resolve(
        {
            "name": "acme.wrap",
            "configuration": {"codecs": [{"name": "crc32c", "configuration": {}}]},
        },
        CodecDefinition,
        ctx,
    )
    assert first == second
    assert hash(first) == hash(second)

    opt_defn = BytesBytesCodecDefinition(
        name="acme.opt_wrap",
        configuration=_CodecWithOptionalNested,
        size="dynamic",
        canonical=without_defaults(inner=None),
    )
    opt_ctx = CORE_CONTEXT.union(ZarrV3Context(codecs=[opt_defn]))
    with_inner, _ = resolve(
        {"name": "acme.opt_wrap", "configuration": {"inner": {"name": "crc32c"}}},
        CodecDefinition,
        opt_ctx,
    )
    without_inner, _ = resolve(
        {"name": "acme.opt_wrap", "configuration": {"inner": None}},
        CodecDefinition,
        opt_ctx,
    )
    assert with_inner != without_inner


def test_error_canonical_of_enforces_idempotence_and_nested_preservation() -> None:
    """`canonical_of` rejects non-idempotent `canonical` callbacks, nested-declaration mutations, and refines lists to tuples."""
    flip_defn = dataclasses.replace(
        GZIP_CODEC,
        name="acme.flip",
        canonical=lambda cfg: {"level": 1 if cfg["level"] == 2 else 2},
    )
    flip_ctx = CORE_CONTEXT.union(ZarrV3Context(codecs=[flip_defn]))
    flip_decl, _ = resolve(
        {"name": "acme.flip", "configuration": {"level": 1}}, CodecDefinition, flip_ctx
    )
    with pytest.raises(ValueError, match="not the simplest spelling"):
        canonical_of(flip_decl, ())

    drop_defn = BytesBytesCodecDefinition(
        name="acme.drop_nested",
        configuration=_CodecWithOptionalNested,
        size="dynamic",
        canonical=lambda cfg: {},
    )
    drop_ctx = CORE_CONTEXT.union(ZarrV3Context(codecs=[drop_defn]))
    drop_decl, _ = resolve(
        {"name": "acme.drop_nested", "configuration": {"inner": {"name": "crc32c"}}},
        CodecDefinition,
        drop_ctx,
    )
    with pytest.raises(ValueError, match="expected the nested declaration to stay as it is"):
        canonical_of(drop_decl, ())

    list_defn = BytesBytesCodecDefinition(
        name="acme.list_canonical",
        configuration=_CodecWithNested,
        size="dynamic",
        canonical=lambda cfg: cast("_CodecWithNested", {"codecs": list(cfg["codecs"])}),
    )
    list_ctx = CORE_CONTEXT.union(ZarrV3Context(codecs=[list_defn]))
    list_decl, _ = resolve(
        {"name": "acme.list_canonical", "configuration": {"codecs": [{"name": "crc32c"}]}},
        CodecDefinition,
        list_ctx,
    )
    simplest = canonical_of(list_decl, ())
    assert isinstance(simplest, Mapping)
    assert isinstance(cast("Mapping[str, Any]", simplest["configuration"])["codecs"], tuple)


def test_custom_raw_bits_carrying_name_handles_missing_bits_without_key_error() -> None:
    """`_carrying_name` on a custom `r*` definition returns `None` instead of raising `KeyError` when `bits` is absent."""
    defn = DataTypeDefinition(name="r*", configuration=_RawBitsNoBits)
    assert defn._carrying_name({}) is None
