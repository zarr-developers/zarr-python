"""Test that the curated front-door names are accessible from the top-level zarr_metadata package."""

import importlib
import pkgutil
import re
from typing import Literal, get_args, get_origin

import pytest

import zarr_metadata as zm
from zarr_metadata.definition import Definition
from zarr_metadata.v2.definition import ZarrV2Context
from zarr_metadata.v3.definition import ZarrV3Context


def _group_rank(s: str) -> int:
    """RUF022 groups `__all__` as: SCREAMING_SNAKE (0), then TitleCase (1), then dunders (2).

    The exact intra-group ordering is ruff's own natural sort and is enforced by
    ruff itself (pre-commit + CI); this test only asserts the grouping, not the
    fragile tie-breaking, so it can't drift out of sync with ruff's implementation.
    """
    if s.startswith("__") and s.endswith("__"):
        return 2
    stripped = re.sub(r"[\d_]", "", s)
    return 0 if stripped.isupper() else 1


EXPECTED = [
    # Category A — metadata-document types
    "ZarrV2ArrayMetadataJSON",
    "ZarrV2ZArrayJSON",
    "ZarrV2GroupMetadataJSON",
    "ZarrV2ZGroupJSON",
    "ZarrV2ConsolidatedMetadataJSON",
    "ZarrV2ZAttrsJSON",
    "ZarrV2CodecMetadata",
    "ZarrV3ArrayMetadataJSON",
    "ZarrV3ExtensionField",
    "ZarrV3GroupMetadataJSON",
    "ZarrV3ConsolidatedMetadataJSON",
    "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    "ZarrV3NamedConfigJSON",
    "ZarrV3ExtensionName",
    "ZarrV3DeclarationJSON",
    "ZarrV3MandatoryNamedConfigJSON",
    "ZarrV3MandatoryDeclarationJSON",
    "JSONValue",
    # Category A' — metadata models (in-memory dataclasses over the documents)
    "ZarrV2ArrayMetadata",
    "ZarrV2ArrayMetadataUpdate",
    "ZarrV3ArrayMetadata",
    "ZarrV3ArrayMetadataUpdate",
    "ZarrV2GroupMetadata",
    "ZarrV2GroupMetadataUpdate",
    "ZarrV3GroupMetadata",
    "ZarrV3GroupMetadataUpdate",
    "ZarrV3ConsolidatedMetadataInput",
    "ZarrV3NodeMetadataInput",
    "ZarrV2ConsolidatedMetadata",
    "ZarrV3ConsolidatedMetadata",
    "ValidationProblem",
    "MetadataValidationError",
    "ProblemKind",
    "UNSET",
    # How `to_key_value` encodes a document as JSON bytes.
    "JSONWriter",
    "JSONWriterSchema",
    "JSONWriterLike",
    # Store keys — the names the documents are persisted under. Defined in the
    # v2/v3 spec modules, re-exported through `zarr_metadata.model`.
    "ZARR_V2_ARRAY_METADATA_STORE_KEY",
    "ZarrV2ArrayMetadataStoreKey",
    "ZARR_V2_GROUP_METADATA_STORE_KEY",
    "ZarrV2GroupMetadataStoreKey",
    "ZARR_V2_ATTRIBUTES_STORE_KEY",
    "ZarrV2AttributesStoreKey",
    "ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY",
    "ZarrV2ConsolidatedMetadataStoreKey",
    "ZARR_V3_ARRAY_METADATA_STORE_KEY",
    "ZarrV3ArrayMetadataStoreKey",
    "ZARR_V3_GROUP_METADATA_STORE_KEY",
    "ZarrV3GroupMetadataStoreKey",
    # Not a store key: v3 consolidated metadata is embedded in the group's own
    # `zarr.json`, so it has no paired Literal alias.
    "ZARR_V3_CONSOLIDATED_METADATA_KEY",
    # v2 data-type encoding union
    "ZarrV2DataTypeMetadata",
    # Category B — codec canonical unions
    "BloscCodecMetadata",
    "BytesCodecMetadata",
    "CastValueCodecMetadata",
    "Crc32cCodecMetadata",
    "GzipCodecMetadata",
    "ScaleOffsetCodecMetadata",
    "ShardingIndexedCodecMetadata",
    "TransposeCodecMetadata",
    "VlenBytesCodecMetadata",
    "VlenUtf8CodecMetadata",
    "ZstdCodecMetadata",
    # Category C — grid/key canonical unions
    "RegularChunkGridMetadata",
    "RectilinearChunkGridMetadata",
    "DefaultChunkKeyEncodingMetadata",
    "V2ChunkKeyEncodingMetadata",
    # Category D — dtype trios
    # bool
    "BoolDataTypeName",
    "BOOL_DATA_TYPE_NAME",
    "BoolFillValue",
    # int8/16/32/64
    "Int8DataTypeName",
    "INT8_DATA_TYPE_NAME",
    "Int8FillValue",
    "Int16DataTypeName",
    "INT16_DATA_TYPE_NAME",
    "Int16FillValue",
    "Int32DataTypeName",
    "INT32_DATA_TYPE_NAME",
    "Int32FillValue",
    "Int64DataTypeName",
    "INT64_DATA_TYPE_NAME",
    "Int64FillValue",
    # uint8/16/32/64 (actual casing is Uint, not UInt)
    "Uint8DataTypeName",
    "UINT8_DATA_TYPE_NAME",
    "Uint8FillValue",
    "Uint16DataTypeName",
    "UINT16_DATA_TYPE_NAME",
    "Uint16FillValue",
    "Uint32DataTypeName",
    "UINT32_DATA_TYPE_NAME",
    "Uint32FillValue",
    "Uint64DataTypeName",
    "UINT64_DATA_TYPE_NAME",
    "Uint64FillValue",
    # float16/32/64
    "Float16DataTypeName",
    "FLOAT16_DATA_TYPE_NAME",
    "Float16FillValue",
    "Float32DataTypeName",
    "FLOAT32_DATA_TYPE_NAME",
    "Float32FillValue",
    "Float64DataTypeName",
    "FLOAT64_DATA_TYPE_NAME",
    "Float64FillValue",
    # complex64/128
    "Complex64DataTypeName",
    "COMPLEX64_DATA_TYPE_NAME",
    "Complex64FillValue",
    "Complex128DataTypeName",
    "COMPLEX128_DATA_TYPE_NAME",
    "Complex128FillValue",
    # bytes
    "BytesDataTypeName",
    "BYTES_DATA_TYPE_NAME",
    "BytesFillValue",
    # string
    "StringDataTypeName",
    "STRING_DATA_TYPE_NAME",
    "StringFillValue",
    # fixed_length_utf32
    "FixedLengthUtf32DataTypeName",
    "FIXED_LENGTH_UTF32_DATA_TYPE_NAME",
    "FixedLengthUtf32FillValue",
    # numpy_datetime64
    "NumpyDatetime64DataTypeName",
    "NUMPY_DATETIME64_DATA_TYPE_NAME",
    "NumpyDatetime64FillValue",
    # numpy_timedelta64
    "NumpyTimedelta64DataTypeName",
    "NUMPY_TIMEDELTA64_DATA_TYPE_NAME",
    "NumpyTimedelta64FillValue",
    # struct
    "StructDataTypeName",
    "STRUCT_DATA_TYPE_NAME",
    "StructFillValue",
    # raw (no _DATA_TYPE_NAME constant)
    "RawBytesDataTypeName",
    "RawBytesFillValue",
    # Category E — constant+Literal pairs
    "ZARR_V2_ARRAY_ORDER",
    "ZarrV2ArrayOrder",
    "ZARR_V2_ARRAY_DIMENSION_SEPARATOR",
    "ZarrV2ArrayDimensionSeparator",
    "ZARR_V3_NODE_TYPE",
    "ZarrV3NodeType",
    "ENDIANNESS",
    "Endianness",
    "BYTES_CODEC_NAME",
    "BytesCodecName",
    "BLOSC_CODEC_NAME",
    "BloscCodecName",
    "BLOSC_CNAME",
    "BloscCName",
    "BLOSC_SHUFFLE",
    "BloscShuffle",
    "CAST_ROUNDING_MODE",
    "CastRoundingMode",
    "CAST_OUT_OF_RANGE_MODE",
    "CastOutOfRangeMode",
    "CAST_VALUE_CODEC_NAME",
    "CastValueCodecName",
    "CRC32C_CODEC_NAME",
    "Crc32cCodecName",
    "VLEN_BYTES_CODEC_NAME",
    "VlenBytesCodecName",
    "VLEN_UTF8_CODEC_NAME",
    "VlenUtf8CodecName",
    "GZIP_CODEC_NAME",
    "GzipCodecName",
    "SCALE_OFFSET_CODEC_NAME",
    "ScaleOffsetCodecName",
    "SHARDING_INDEX_LOCATION",
    "ShardingIndexLocation",
    "SHARDING_INDEXED_CODEC_NAME",
    "ShardingIndexedCodecName",
    "TRANSPOSE_CODEC_NAME",
    "TransposeCodecName",
    "ZSTD_CODEC_NAME",
    "ZstdCodecName",
    "REGULAR_CHUNK_GRID_NAME",
    "RegularChunkGridName",
    "RECTILINEAR_CHUNK_GRID_NAME",
    "RectilinearChunkGridName",
    "DEFAULT_CHUNK_KEY_ENCODING_NAME",
    "DefaultChunkKeyEncodingName",
    "DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR",
    "DefaultChunkKeyEncodingSeparator",
    "V2_CHUNK_KEY_ENCODING_NAME",
    "V2ChunkKeyEncodingName",
    "V2_CHUNK_KEY_ENCODING_SEPARATOR",
    "V2ChunkKeyEncodingSeparator",
    "NUMPY_TIME_UNIT",
    # Spec defaults: the value an absent member means.
    "ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR",
    "DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "NumpyTimeUnit",
]


def test_front_door_names_public() -> None:
    missing = [n for n in EXPECTED if n not in zm.__all__ or not hasattr(zm, n)]
    assert not missing, f"missing from top-level API: {missing}"


def test_front_door_is_exactly_expected() -> None:
    """`__all__` must contain exactly the curated names (plus `__version__`).

    Guards against a name being promoted to the front door without a
    corresponding, deliberate entry in `EXPECTED` — i.e. an accidental
    addition to the public API surface.
    """
    assert set(zm.__all__) - {"__version__"} == set(EXPECTED)


def test_all_is_grouped_and_unique() -> None:
    ranks = [_group_rank(n) for n in zm.__all__]
    assert ranks == sorted(ranks), "`__all__` groups out of order (SCREAMING, TitleCase, dunder)"
    assert len(zm.__all__) == len(set(zm.__all__))


# --- naming grammar ---------------------------------------------------------

# Core document/model names: the format version comes first (`ZarrV2` /
# `ZarrV3`), then the CamelCase entity, then an optional role suffix
# (`JSON`, `Update`, `Reading`, `StoreKey`) — validated loosely here
# because `JSON` decomposes into single-letter words under any strict
# word-splitting regex.
_CORE_NAME = re.compile(r"^ZarrV[23](?:[A-Z][a-z0-9]*)+$")

# Zarr v3 extension-entity names: the registered entity comes first (`Blosc`,
# `Uint8`, ... — `V2` here is the *entity name* of the v2-compatibility chunk
# key encoding, not a format-version marker, which is always spelled
# `ZarrV2`/`ZarrV3`), followed by exactly one role suffix.
_EXTENSION_ROLES = (
    "CodecConfiguration",
    "CodecMetadata",
    "CodecName",
    "CodecObject",
    "ChunkGridConfiguration",
    "ChunkGridMetadata",
    "ChunkGridName",
    "ChunkGridObject",
    "ChunkKeyEncodingConfiguration",
    "ChunkKeyEncodingMetadata",
    "ChunkKeyEncodingName",
    "ChunkKeyEncodingObject",
    "ChunkKeyEncodingSeparator",
    "DataTypeName",
    "FillValue",
    "Configuration",
    "Component",
    # The definition of one kind of extension metadata as JSON: for example,
    # `CodecDefinition`, which holds a codec's name, configuration TypedDict
    # and rules.
    "Definition",
    # A configuration member that holds a metadata declaration of that kind: for
    # example, `ZarrV3CodecDeclaration`, read in the same context as the declaration that
    # contains it.
    "Declaration",
    # How to draw one kind of definition's configurations, in
    # `zarr_metadata.testing.strategies`: `CodecStrategy`.
    "Strategy",
)
_EXTENSION_NAME = re.compile(r"^(?:[A-Z][a-z0-9]*)+?(?:" + "|".join(_EXTENSION_ROLES) + r")$")

# Standalone vocabulary: scalar Literal aliases, structural helper shapes, and
# the validation diagnostics. Closed by hand — a new name belongs here only if
# it is genuinely role-less; anything document- or entity-shaped must fit the
# grammars above instead.
_STANDALONE_VOCAB = frozenset(
    {
        "Base64Bytes",
        "BloscCName",
        "BloscShuffle",
        "Chunk",
        # The algebra of contexts: the key of a claim, and a conflict between
        # two definitions of one name.
        "ClaimKey",
        "Conflict",
        # What one definition's configurations are drawn from, in
        # `zarr_metadata.testing.strategies`.
        "Configurations",
        "ContextConflictError",
        # A reader's problems, as the signatures of every reader name them.
        "Problems",
        "CodecKind",
        "CodecSize",
        "Context",
        "Definition",
        "Lengths",
        "Loc",
        "Nested",
        "NodeName",
        # What kind of numbers a data type's values are, as `StorageClass` says how they are stored.
        "NumberClass",
        "NodePath",
        # The constraint on a string that `check` reads beside the annotated-types ones.
        "Pattern",
        # The result of reading a declaration in a context: `AcceptedDeclaration` (read by the
        # definition that claims its name), `UnclaimedDeclaration`, or `RefusedDeclaration`.
        # `ResolvedDeclaration` is the union of the three.
        "AcceptedDeclaration",
        "RefusedDeclaration",
        "ResolvedDeclaration",
        "Stage",
        "StorageClass",
        "UnclaimedDeclaration",
        "CastOutOfRangeMode",
        "CastRoundingMode",
        "Endianness",
        "HexFloat16",
        "HexFloat32",
        "HexFloat64",
        "JSONSchema",
        "JSONValue",
        # How `to_key_value` encodes a document as JSON bytes.
        "JSONWriter",
        "JSONWriterSchema",
        "JSONWriterLike",
        # The context a pydantic field is read in, fixed: `Annotated[Model, InContext(CONTEXT)]`.
        "InContext",
        "MetadataValidationError",
        "FixedLengthUtf32",
        "NullTerminatedBytes",
        "ZarrPythonRawBytes",
        "NumpyDatetime64",
        "NumpyTimeUnit",
        "NumpyTimedelta64",
        "ProblemKind",
        "RectilinearDimSpec",
        # What a repair of a writer's bug changed, in the same way that
        # `ValidationProblem` and `ProblemKind` describe what a read found.
        "Repair",
        "RepairKind",
        "ScalarMap",
        "ScalarMapEntry",
        "ShardingIndexLocation",
        "Spellings",
        "Strategies",
        "Struct",
        "StructField",
        "ValidationProblem",
    }
)


def _iter_module_names() -> set[str]:
    """Every public module in the package, including the top-level namespace."""
    module_names = {"zarr_metadata"}
    for info in pkgutil.walk_packages(zm.__path__, prefix="zarr_metadata."):
        if not any(part.startswith("_") for part in info.name.split(".")[1:]):
            module_names.add(info.name)
    return module_names


_ALIAS_PACKAGES = (
    "zarr_metadata.v3.chunk_grid",
    "zarr_metadata.v3.chunk_key_encoding",
    "zarr_metadata.v3.codec",
    "zarr_metadata.v3.data_type",
)
"""The packages that re-export every name their public submodules export, as a convenience. Each name's home stays its submodule."""


def _home_module_names() -> set[str]:
    """Every public module except the alias packages, whose names are already checked in their submodules."""
    return _iter_module_names() - set(_ALIAS_PACKAGES)


def _public_type_names() -> set[tuple[str, str]]:
    """Every (module, CamelCase name) pair exported via a public `__all__`."""
    out: set[tuple[str, str]] = set()
    for module_name in _home_module_names():
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", ()):
            if name.startswith("_") or name.isupper() or name.islower():
                continue
            out.add((module_name, name))
    return out


def test_public_type_names_comply_with_naming_grammar() -> None:
    """Every public type name parses against the package naming grammar:
    version-first core names, entity-plus-role extension names, or the closed
    standalone vocabulary."""
    exported = _public_type_names()
    violations = [
        f"{module}.{name}"
        for module, name in sorted(exported)
        if name not in _STANDALONE_VOCAB
        and not _CORE_NAME.match(name)
        and not _EXTENSION_NAME.match(name)
    ]
    assert not violations, f"names outside the naming grammar: {violations}"


def test_standalone_vocab_is_not_stale() -> None:
    """Every allowlisted vocabulary name is still actually exported."""
    exported_names = {name for _, name in _public_type_names()}
    assert exported_names >= _STANDALONE_VOCAB


def test_promoted_pairs_drift() -> None:
    """Each promoted runtime constant holds exactly the values of the `Literal`
    type it manifests, so the two cannot drift apart."""
    pairs = [
        (zm.ENDIANNESS, zm.Endianness),
        (zm.BLOSC_CNAME, zm.BloscCName),
        (zm.BLOSC_SHUFFLE, zm.BloscShuffle),
        (zm.SHARDING_INDEX_LOCATION, zm.ShardingIndexLocation),
        (zm.NUMPY_TIME_UNIT, zm.NumpyTimeUnit),
        (zm.CAST_ROUNDING_MODE, zm.CastRoundingMode),
        (zm.CAST_OUT_OF_RANGE_MODE, zm.CastOutOfRangeMode),
        (zm.ZARR_V2_ARRAY_ORDER, zm.ZarrV2ArrayOrder),
        (zm.ZARR_V2_ARRAY_DIMENSION_SEPARATOR, zm.ZarrV2ArrayDimensionSeparator),
        (zm.DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR, zm.DefaultChunkKeyEncodingSeparator),
        (zm.V2_CHUNK_KEY_ENCODING_SEPARATOR, zm.V2ChunkKeyEncodingSeparator),
        (zm.ZARR_V3_NODE_TYPE, zm.ZarrV3NodeType),
    ]
    for const, lit in pairs:
        assert set(const) == set(get_args(lit))


def constant_name_for(type_name: str) -> str:
    """Derive a constant's name from the name of the type it manifests.

    The transformation is purely syntactic: split at each lowercase-to-uppercase
    boundary and before an uppercase run that starts a new word, then uppercase.
    Digit runs stay glued to the token they follow (`Uint8` -> `UINT8`,
    `Crc32c` -> `CRC32C`), because a digit boundary in CamelCase does not mark a
    word boundary in the spec vocabulary these names model.

    Consecutive capitals do not split, so acronym-adjacent names derive badly:
    `ZarrV2ZArrayJSON` -> `ZARR_V2ZARRAY_JSON`. Every such name in the package
    today is a `TypedDict` or `TypeAliasType` that backs no constant, so none
    reaches this function — but a future `Literal` spelled that way would
    silently be held to a bad name.
    Splitting acronyms correctly needs a vocabulary, not a regex, so the rule
    stays syntactic and this stays a known limit.
    """
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z][a-z])|(?<=[a-z])(?=[A-Z])", "_", type_name).upper()


def _literal_backed_constants() -> list[tuple[str, str, str]]:
    """Every (module, constant, type) triple where a module-level SCREAMING_SNAKE
    constant holds exactly the values of a `Literal` type in the same module.

    Pairing is by value, not by proximity: a constant manifests the type whose
    members it enumerates. Constants with no such type (extension-field keys,
    key sets, canonical bit patterns) are exempt from the naming rule and are
    simply absent from the result.
    """
    out: list[tuple[str, str, str]] = []
    for module_name in _home_module_names():
        module = importlib.import_module(module_name)
        literals = {
            name: frozenset(get_args(obj))
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and not name.isupper()
            and get_origin(obj) is Literal
            and get_args(obj)
        }
        if not literals:
            continue
        for const_name, value in vars(module).items():
            if const_name.startswith("_") or not const_name.isupper():
                continue
            if isinstance(value, tuple):
                members = frozenset(value)
            elif isinstance(value, str):
                members = frozenset({value})
            else:
                # A value that is not a name -- a definition, a context --
                # backs no Literal type and carries no signal here.
                continue
            if not all(isinstance(m, str) for m in members):
                continue
            matches = [t for t, args in literals.items() if args == members]
            # A single unambiguous type means this constant manifests it. Ties
            # (two Literals with identical members) carry no signal about which
            # name the constant should take, so they are skipped.
            if len(matches) == 1:
                out.append((module_name, const_name, matches[0]))
    return out


def _value_tied_constants() -> set[str]:
    """Constants whose manifested type is ambiguous because two or more `Literal`
    types in the same module share its exact members.

    These are invisible to the derivation check, so they are surfaced here and
    counted, rather than silently dropped inside the pairing helper."""
    tied: set[str] = set()
    for module_name in _home_module_names():
        module = importlib.import_module(module_name)
        literals = [
            frozenset(get_args(obj))
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and not name.isupper()
            and get_origin(obj) is Literal
            and get_args(obj)
        ]
        for const_name, value in vars(module).items():
            if const_name.startswith("_") or not const_name.isupper():
                continue
            if isinstance(value, tuple):
                members = frozenset(value)
            elif isinstance(value, str):
                members = frozenset({value})
            else:
                # A value that is not a name -- a definition, a context --
                # backs no Literal type and carries no signal here.
                continue
            if not all(isinstance(m, str) for m in members):
                continue
            if sum(1 for args in literals if args == members) > 1:
                tied.add(f"{module_name}.{const_name}")
    return tied


# Constants whose `Literal` type cannot be identified by value because another
# `Literal` in the same module has identical members. Pairing is by value, so a
# tie carries no signal about which name the constant should take. These are
# checked by eye; the count below fails if the tied set grows silently.
KNOWN_VALUE_TIES = 7


def test_constant_names_derive_from_their_type_names() -> None:
    """Every `Literal`-backed constant whose type can be identified by value has
    a name that is the mechanical transform of that type's name.

    Constants tied to more than one identically-valued `Literal` are exempt (see
    `KNOWN_VALUE_TIES`), as are constants in private modules and those backing
    no `Literal` at all — so this pins the rule for most of the package, not all
    of it."""
    pairs = _literal_backed_constants()
    assert pairs, "found no Literal-backed constants to check"
    violations = [
        f"{module}: {const} should be {constant_name_for(type_name)} (manifests {type_name})"
        for module, const, type_name in pairs
        if const != constant_name_for(type_name)
    ]
    assert not violations, "constants whose names do not derive from their type:\n" + "\n".join(
        violations
    )


def test_value_tied_constants_are_a_known_set() -> None:
    """The derivation check cannot see constants whose type is ambiguous by
    value. Pin how many there are, so the exempt set cannot grow unnoticed and
    quietly shrink the rule's coverage."""
    tied = _value_tied_constants()
    assert len(tied) == KNOWN_VALUE_TIES, (
        f"value-tied constants changed (expected {KNOWN_VALUE_TIES}, got {len(tied)}); "
        f"these are unchecked by the derivation rule and must be named by hand:\n"
        + "\n".join(sorted(tied))
    )


_FRONT_DOORS = ("zarr_metadata.v2", "zarr_metadata.v3")
"""The module of each format that also exports every definition and context of that format, and the format's context class."""


_CONTEXT_CLASSES = (ZarrV2Context, ZarrV3Context)
"""The class of the context of each format."""


def _builds_contexts(value: object) -> bool:
    """Whether a front door may alias `value`: a definition, a context, or a context class."""
    return isinstance(value, (Definition, *_CONTEXT_CLASSES)) or any(
        value is cls for cls in _CONTEXT_CLASSES
    )


def _homes() -> dict[str, list[str]]:
    """Each public name, and every public submodule that exports it, with a format's front door left out for a definition or context it aliases."""
    homes: dict[str, list[str]] = {}
    for module_name in sorted(_home_module_names() - {"zarr_metadata"}):
        for name in getattr(importlib.import_module(module_name), "__all__", ()):
            homes.setdefault(name, []).append(module_name)
    for name, modules in homes.items():
        others = [module for module in modules if module not in _FRONT_DOORS]
        if len(others) == 1 and len(modules) == 2:
            homes[name] = others
    return homes


def test_every_name_has_one_public_home() -> None:
    """Each public name is exported by exactly one public submodule, its home. The top-level `zarr_metadata` namespace may also export it, as a convenience alias of the same object, and so may the front door of its format (`zarr_metadata.v2` or `zarr_metadata.v3`) when the name is a definition, a context or the context class of that format. An alias package also exports the names of its submodules; `test_an_alias_package_exports_its_submodules_names` pins those."""
    homes = _homes()
    duplicated = {name: modules for name, modules in homes.items() if len(modules) > 1}
    assert duplicated == {}
    homeless = [name for name in zm.__all__ if name not in homes and name != "__version__"]
    assert homeless == [], "a top-level name must also be exported by its home submodule"
    aliases = [
        name
        for name in zm.__all__
        if name in homes
        and getattr(zm, name) is not getattr(importlib.import_module(homes[name][0]), name)
    ]
    assert aliases == [], "a top-level name must be the same object as the name in its home module"
    for door in _FRONT_DOORS:
        module = importlib.import_module(door)
        for name in module.__all__:
            (home,) = homes[name]
            if home == door:
                continue
            value = getattr(importlib.import_module(home), name)
            assert home.startswith(f"{door}."), f"{door} aliases {name} of another format"
            assert _builds_contexts(value), f"{door} aliases {name}"
            assert getattr(module, name) is value, f"{door}.{name} is another object"


@pytest.mark.parametrize("package", _ALIAS_PACKAGES)
def test_an_alias_package_exports_its_submodules_names(package: str) -> None:
    """An alias package exports every name its public submodules export, and nothing else, each the same object as in its submodule, so `from zarr_metadata.v3.data_type import BoolDataTypeName` reads the name that `zarr_metadata.v3.data_type.bool` defines."""
    module = importlib.import_module(package)
    submodules = [
        importlib.import_module(info.name)
        for info in pkgutil.iter_modules(module.__path__, prefix=f"{package}.")
        if not info.name.rsplit(".", 1)[1].startswith("_")
    ]
    expected = {name: submodule for submodule in submodules for name in submodule.__all__}
    assert sorted(module.__all__) == sorted(expected)
    assert [
        name
        for name in module.__all__
        if getattr(module, name) is not getattr(expected[name], name)
    ] == []


@pytest.mark.parametrize("door", _FRONT_DOORS)
def test_a_front_door_exports_every_definition_and_context_of_its_format(door: str) -> None:
    """`zarr_metadata.v2` and `zarr_metadata.v3` each export every definition, context and context class that a submodule of theirs exports, so one import builds or extends a context of that format."""
    exported = set(importlib.import_module(door).__all__)
    missing = sorted(
        name
        for module_name in _home_module_names()
        if module_name.startswith(f"{door}.")
        for name in getattr(importlib.import_module(module_name), "__all__", ())
        if _builds_contexts(getattr(importlib.import_module(module_name), name))
        and name not in exported
    )
    assert missing == []
