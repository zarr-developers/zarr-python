"""The `ZARR_PYTHON_CONTEXT` scope, and the definitions it adds for what zarr-python writes.

`fixed_length_utf32`, `vlen-utf8` and `vlen-bytes` are registered in
zarr-extensions, so they are in `CORE_AND_EXTENSIONS_CONTEXT`.
`null_terminated_bytes`, `variable_length_bytes` and `raw_bytes` are not,
so only `ZARR_PYTHON_CONTEXT` reads them.
"""

from __future__ import annotations

from typing import Any

import pytest

from zarr_metadata.definition import (
    AcceptedDeclaration,
    RefusedDeclaration,
    UnclaimedDeclaration,
    canonical_fill_value,
    fill_value_problems,
    resolve,
)
from zarr_metadata.model import read_array_metadata_v3
from zarr_metadata.v3.codec.vlen_bytes import VLEN_BYTES_CODEC
from zarr_metadata.v3.codec.vlen_utf8 import VLEN_UTF8_CODEC
from zarr_metadata.v3.data_type.fixed_length_utf32 import FIXED_LENGTH_UTF32_DATA_TYPE
from zarr_metadata.v3.data_type.null_terminated_bytes import NULL_TERMINATED_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.variable_length_bytes import VARIABLE_LENGTH_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.zarr_python_raw_bytes import ZARR_PYTHON_RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    ZARR_PYTHON_CONTEXT,
    DataTypeDefinition,
    ZarrV3Context,
)


def _document(data_type: object, fill_value: object, codecs: list[object]) -> dict[str, Any]:
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2],
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": fill_value,
        "codecs": codecs,
        "attributes": {},
    }


_LITTLE = {"name": "bytes", "configuration": {"endian": "little"}}
_UTF32 = {"name": "fixed_length_utf32", "configuration": {"length_bytes": 12}}
_NULL_TERMINATED = {"name": "null_terminated_bytes", "configuration": {"length_bytes": 4}}
_RAW = {"name": "raw_bytes", "configuration": {"length_bytes": 4}}


# The data type, fill value and serializer zarr-python 3.4.2 writes for `<U3`, `S4`, `str`,
# `VariableLengthBytes()` and `V4` arrays; the compressors it adds are left out.
@pytest.mark.parametrize(
    ("document", "in_core_and_extensions"),
    [
        (_document(_UTF32, "ab", [_LITTLE]), True),
        (_document("string", "x", [{"name": "vlen-utf8", "configuration": {}}]), True),
        (_document(_NULL_TERMINATED, "YWI=", [{"name": "bytes"}]), False),
        (
            _document(
                "variable_length_bytes", "eA==", [{"name": "vlen-bytes", "configuration": {}}]
            ),
            False,
        ),
        (_document(_RAW, "AAAAAA==", [{"name": "bytes"}]), False),
    ],
    ids=[
        "fixed_length_utf32",
        "string",
        "null_terminated_bytes",
        "variable_length_bytes",
        "raw_bytes",
    ],
)
def test_what_zarr_python_writes_reads_without_a_problem_in_zarr_python(
    document: dict[str, Any], in_core_and_extensions: bool
) -> None:
    # In `ZARR_PYTHON_CONTEXT` every declaration is read by a definition and has no problem.
    reading = read_array_metadata_v3(document, context=ZARR_PYTHON_CONTEXT)
    assert reading.problems == ()
    assert all(
        isinstance(declaration, AcceptedDeclaration) for _, declaration in reading.declarations()
    )
    # `CORE_AND_EXTENSIONS_CONTEXT` reads the registered extensions, and leaves
    # zarr-python's own data types unclaimed.
    data_type = read_array_metadata_v3(document, context=CORE_AND_EXTENSIONS_CONTEXT).data_type
    assert isinstance(data_type, AcceptedDeclaration) is in_core_and_extensions
    assert isinstance(data_type, UnclaimedDeclaration) is not in_core_and_extensions


def test_core_and_extensions_reads_the_registered_extensions() -> None:
    """zarr-extensions registers `fixed_length_utf32`, `vlen-utf8` and `vlen-bytes`."""
    assert (
        CORE_AND_EXTENSIONS_CONTEXT.data_types[FIXED_LENGTH_UTF32_DATA_TYPE.name]
        is FIXED_LENGTH_UTF32_DATA_TYPE
    )
    assert CORE_AND_EXTENSIONS_CONTEXT.codecs[VLEN_UTF8_CODEC.name] is VLEN_UTF8_CODEC
    assert CORE_AND_EXTENSIONS_CONTEXT.codecs[VLEN_BYTES_CODEC.name] is VLEN_BYTES_CODEC


def test_zarr_python_is_core_and_extensions_with_zarr_python_s_own_data_types() -> None:
    own = CORE_AND_EXTENSIONS_CONTEXT.union(
        ZarrV3Context(
            data_types=[
                NULL_TERMINATED_BYTES_DATA_TYPE,
                VARIABLE_LENGTH_BYTES_DATA_TYPE,
                ZARR_PYTHON_RAW_BYTES_DATA_TYPE,
            ]
        )
    )
    assert own == ZARR_PYTHON_CONTEXT


@pytest.mark.parametrize(
    ("data_type", "value", "canonical"),
    [
        (_UTF32, "", ""),
        (_UTF32, "abc", "abc"),
        # Trailing U+0000 code points are padding, so they are the same value.
        (_UTF32, "a\x00\x00", "a"),
        # A value is padded with null bytes, so trailing ones are the same value.
        (_NULL_TERMINATED, "QQAA", "QQ=="),
        (_NULL_TERMINATED, "QR==", "QQ=="),
        (_NULL_TERMINATED, "", ""),
        # The padding does not count against the size: b"A\x00\x00" fits in 2 bytes.
        ({"name": "null_terminated_bytes", "configuration": {"length_bytes": 2}}, "QQAA", "QQ=="),
        ("variable_length_bytes", "QR==", "QQ=="),
        # zarr-python pads a shorter value with null bytes, and writes it padded.
        (_RAW, "QQ==", "QQAAAA=="),
        (_RAW, "QQAAAA==", "QQAAAA=="),
        # Byte values, one per byte, are the same value as the string of those bytes.
        (_RAW, [65, 0, 0, 0], "QQAAAA=="),
        ("variable_length_bytes", "QQAA", "QQAA"),
        # Byte values are the same value as the string of those bytes, as for `bytes`.
        ("variable_length_bytes", [65, 0], "QQA="),
        ("variable_length_bytes", [], ""),
    ],
)
def test_the_canonical_fill_value(data_type: object, value: object, canonical: str) -> None:
    resolved, problems = resolve(data_type, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    assert problems == ()
    assert fill_value_problems(resolved, value) == ()
    assert canonical_fill_value(resolved, value) == canonical


@pytest.mark.parametrize(
    "data_type",
    [
        {"name": "fixed_length_utf32", "configuration": {"length_bytes": 0}},
        {"name": "fixed_length_utf32", "configuration": {"length_bytes": 6}},
        {"name": "null_terminated_bytes", "configuration": {"length_bytes": 0}},
        {"name": "raw_bytes", "configuration": {"length_bytes": 0}},
    ],
    ids=["utf32-zero", "utf32-not-a-multiple-of-4", "null-terminated-zero", "raw-zero"],
)
def test_error_a_size_that_holds_no_whole_value(data_type: object) -> None:
    resolved, problems = resolve(data_type, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    assert isinstance(resolved, RefusedDeclaration)
    assert [(p.loc, p.kind) for p in problems] == [
        (("configuration", "length_bytes"), "invalid_value")
    ]


@pytest.mark.parametrize(
    ("data_type", "value"),
    [
        (_UTF32, "abcd"),
        # The spec counts trailing U+0000 too, although the value is "abc".
        (_UTF32, "abc\x00"),
        (_NULL_TERMINATED, "YWJjZGU="),
        (_RAW, "YWJjZGU="),
    ],
    ids=[
        "utf32-four-code-points",
        "utf32-padding-past-capacity",
        "null-terminated-five-bytes",
        "raw-five-bytes",
    ],
)
def test_error_a_fill_value_longer_than_the_type(data_type: object, value: str) -> None:
    resolved, _ = resolve(data_type, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in fill_value_problems(resolved, value)] == [
        ((), "invalid_value")
    ]


@pytest.mark.parametrize("value", [[], [65], [65, 66, 67], [65, 66, 67, 68, 69]])
def test_error_raw_bytes_byte_values_that_do_not_number_length_bytes(value: list[int]) -> None:
    resolved, _ = resolve(_RAW, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    problems = fill_value_problems(resolved, value)
    assert [(p.loc, p.kind) for p in problems] == [((), "invalid_value")]
    assert problems[0].message == f"expected 4 byte values, got {len(value)}"


def test_error_null_terminated_bytes_written_as_byte_values() -> None:
    resolved, _ = resolve(_NULL_TERMINATED, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in fill_value_problems(resolved, [65, 66])] == [
        ((), "invalid_type")
    ]


@pytest.mark.parametrize("data_type", [_NULL_TERMINATED, "variable_length_bytes", _RAW])
def test_error_a_fill_value_that_is_not_base64(data_type: object) -> None:
    resolved, _ = resolve(data_type, DataTypeDefinition, ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in fill_value_problems(resolved, "YWI")] == [
        ((), "invalid_value")
    ]


@pytest.mark.parametrize(
    ("data_type", "codec"),
    [
        (_UTF32, "vlen-utf8"),
        (_UTF32, "vlen-bytes"),
        ("bytes", "vlen-utf8"),
        ("variable_length_bytes", "vlen-utf8"),
        ("string", "vlen-bytes"),
    ],
)
def test_error_a_variable_length_codec_for_a_data_type_it_does_not_encode(
    data_type: object, codec: str
) -> None:
    document = _document(data_type, "", [codec])
    reading = read_array_metadata_v3(document, context=ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in reading.problems] == [(("codecs", 0), "invalid_value")]


def test_error_a_bytes_codec_without_an_endian_for_fixed_length_utf32() -> None:
    reading = read_array_metadata_v3(_document(_UTF32, "", ["bytes"]), context=ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in reading.problems] == [
        (("codecs", 0, "configuration"), "missing_key")
    ]


_NOT_NUMBERS = [
    (_UTF32, ""),
    (_NULL_TERMINATED, ""),
    ("variable_length_bytes", ""),
    (_RAW, ""),
]
"""The data types this scope adds, each beside a fill value it takes; none of them holds numbers."""


@pytest.mark.parametrize("data_type", [data_type for data_type, _ in _NOT_NUMBERS])
def test_error_a_cast_to_a_data_type_that_holds_no_numbers(data_type: object) -> None:
    cast_value = {"name": "cast_value", "configuration": {"data_type": data_type}}
    document = _document("int32", 0, [cast_value, _LITTLE])
    reading = read_array_metadata_v3(document, context=ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in reading.problems] == [
        (("codecs", 0, "configuration", "data_type"), "invalid_value")
    ]


@pytest.mark.parametrize(("data_type", "fill_value"), _NOT_NUMBERS)
def test_error_a_cast_from_a_data_type_that_holds_no_numbers(
    data_type: object, fill_value: str
) -> None:
    cast_value = {"name": "cast_value", "configuration": {"data_type": "int32"}}
    document = _document(data_type, fill_value, [cast_value, _LITTLE])
    reading = read_array_metadata_v3(document, context=ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in reading.problems] == [(("codecs", 0), "invalid_value")]


@pytest.mark.parametrize(("data_type", "fill_value"), _NOT_NUMBERS)
def test_error_a_scale_offset_of_a_data_type_that_holds_no_numbers(
    data_type: object, fill_value: str
) -> None:
    serializer = "vlen-bytes" if data_type == "variable_length_bytes" else _LITTLE
    document = _document(data_type, fill_value, ["scale_offset", serializer])
    reading = read_array_metadata_v3(document, context=ZARR_PYTHON_CONTEXT)
    assert [(p.loc, p.kind) for p in reading.problems] == [(("codecs", 0), "invalid_value")]


def test_an_empty_scope_reads_none_of_them() -> None:
    for name in (
        "fixed_length_utf32",
        "null_terminated_bytes",
        "variable_length_bytes",
        "raw_bytes",
    ):
        assert ZarrV3Context().claimant(DataTypeDefinition, name) is None
