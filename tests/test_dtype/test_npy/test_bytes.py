import base64
import json
from typing import Literal

import numpy as np
import pytest

import zarr
from tests.test_dtype.test_wrapper import BaseTestZDType
from zarr.core.buffer import cpu
from zarr.core.common import JSON, ZarrFormat
from zarr.core.dtype.npy.bytes import NullTerminatedBytes, RawBytes, VariableLengthBytes
from zarr.errors import UnstableSpecificationWarning
from zarr.storage import MemoryStore


class TestNullTerminatedBytes(BaseTestZDType):
    test_cls = NullTerminatedBytes
    valid_dtype = (np.dtype("|S10"), np.dtype("|S4"))
    invalid_dtype = (
        np.dtype(np.int8),
        np.dtype(np.float64),
        np.dtype("|U10"),
    )
    valid_json_v2 = (
        {"name": "|S1", "object_codec_id": None},
        {"name": "|S2", "object_codec_id": None},
        {"name": "|S4", "object_codec_id": None},
    )
    valid_json_v3 = ({"name": "null_terminated_bytes", "configuration": {"length_bytes": 10}},)
    invalid_json_v2 = (
        {"name": "|S", "object_codec_id": None},
        {"name": "|U10", "object_codec_id": None},
        {"name": "|f8", "object_codec_id": None},
        {"name": "|S4", "object_codec_id": "vlen-bytes"},
    )
    invalid_json_v3 = (
        {"name": "fixed_length_ascii", "configuration": {"length_bits": 0}},
        {"name": "numpy.fixed_length_ascii", "configuration": {"length_bits": "invalid"}},
    )

    scalar_v2_params = (
        (NullTerminatedBytes(length=1), "MA=="),
        (NullTerminatedBytes(length=2), "YWI="),
        (NullTerminatedBytes(length=4), "YWJjZA=="),
    )
    scalar_v3_params = (
        (NullTerminatedBytes(length=1), "MA=="),
        (NullTerminatedBytes(length=2), "YWI="),
        (NullTerminatedBytes(length=4), "YWJjZA=="),
    )
    cast_value_params = (
        (NullTerminatedBytes(length=1), "", np.bytes_("")),
        (NullTerminatedBytes(length=2), "ab", np.bytes_("ab")),
        (NullTerminatedBytes(length=4), "abcdefg", np.bytes_("abcd")),
    )
    invalid_scalar_params = ((NullTerminatedBytes(length=1), 1.0),)
    item_size_params = (
        NullTerminatedBytes(length=1),
        NullTerminatedBytes(length=4),
        NullTerminatedBytes(length=10),
    )


class TestRawBytes(BaseTestZDType):
    test_cls = RawBytes
    valid_dtype = (np.dtype("|V10"),)
    invalid_dtype = (
        np.dtype(np.int8),
        np.dtype(np.float64),
        np.dtype("|S10"),
    )
    valid_json_v2 = ({"name": "|V10", "object_codec_id": None},)
    valid_json_v3 = (
        {"name": "raw_bytes", "configuration": {"length_bytes": 1}},
        {"name": "raw_bytes", "configuration": {"length_bytes": 8}},
    )

    invalid_json_v2 = (
        {"name": "|V", "object_codec_id": None},
        {"name": "|S10", "object_codec_id": None},
        {"name": "|f8", "object_codec_id": None},
    )
    invalid_json_v3 = (
        {"name": "r10"},
        {"name": "r-80"},
    )

    scalar_v2_params = (
        (RawBytes(length=1), "AA=="),
        (RawBytes(length=2), "YWI="),
        (RawBytes(length=4), "YWJjZA=="),
    )
    scalar_v3_params = (
        (RawBytes(length=1), "AA=="),
        (RawBytes(length=2), "YWI="),
        (RawBytes(length=4), "YWJjZA=="),
    )
    cast_value_params = (
        (RawBytes(length=1), b"\x00", np.void(b"\x00")),
        (RawBytes(length=2), b"ab", np.void(b"ab")),
        (RawBytes(length=4), b"abcd", np.void(b"abcd")),
    )
    invalid_scalar_params = ((RawBytes(length=1), 1.0),)
    item_size_params = (
        RawBytes(length=1),
        RawBytes(length=4),
        RawBytes(length=10),
    )


class TestVariableLengthBytes(BaseTestZDType):
    test_cls = VariableLengthBytes
    valid_dtype = (np.dtype("|O"),)
    invalid_dtype = (
        np.dtype(np.int8),
        np.dtype(np.float64),
        np.dtype("|U10"),
    )
    valid_json_v2 = ({"name": "|O", "object_codec_id": "vlen-bytes"},)
    valid_json_v3 = ("variable_length_bytes",)
    invalid_json_v2 = (
        {"name": "|S", "object_codec_id": None},
        {"name": "|U10", "object_codec_id": None},
        {"name": "|f8", "object_codec_id": None},
        {"name": "|O", "object_codec_id": "vlen-utf8"},
    )
    invalid_json_v3 = (
        {"name": "fixed_length_ascii", "configuration": {"length_bits": 0}},
        {"name": "numpy.fixed_length_ascii", "configuration": {"length_bits": "invalid"}},
    )

    scalar_v2_params = (
        (VariableLengthBytes(), ""),
        (VariableLengthBytes(), "YWI="),
        (VariableLengthBytes(), "YWJjZA=="),
    )
    scalar_v3_params = (
        (VariableLengthBytes(), ""),
        (VariableLengthBytes(), "YWI="),
        (VariableLengthBytes(), "YWJjZA=="),
    )
    cast_value_params = (
        (VariableLengthBytes(), "", b""),
        (VariableLengthBytes(), "ab", b"ab"),
        (VariableLengthBytes(), "abcdefg", b"abcdefg"),
    )
    invalid_scalar_params = ((VariableLengthBytes(), 1.0),)
    item_size_params = (VariableLengthBytes(),)


def test_vlen_bytes_alias() -> None:
    """Test that "bytes" is an accepted alias for "variable_length_bytes" in JSON metadata"""
    a = VariableLengthBytes.from_json("bytes", zarr_format=3)
    b = VariableLengthBytes.from_json("variable_length_bytes", zarr_format=3)
    assert a == b


@pytest.mark.parametrize(
    "zdtype", [NullTerminatedBytes(length=10), RawBytes(length=10), VariableLengthBytes()]
)
def test_unstable_dtype_warning(
    zdtype: NullTerminatedBytes | RawBytes | VariableLengthBytes,
) -> None:
    """
    Test that we get a warning when serializing a dtype without a zarr v3 spec to json
    when zarr_format is 3
    """
    with pytest.warns(UnstableSpecificationWarning):
        zdtype.to_json(zarr_format=3)


@pytest.mark.parametrize("zdtype_cls", [NullTerminatedBytes, RawBytes])
def test_invalid_size(zdtype_cls: type[NullTerminatedBytes] | type[RawBytes]) -> None:
    """
    Test that it's impossible to create a data type that has no length
    """
    length = 0
    msg = f"length must be >= 1, got {length}."
    with pytest.raises(ValueError, match=msg):
        zdtype_cls(length=length)


@pytest.mark.parametrize("data", [[], [97, 98], [0, 255]])
def test_variable_length_bytes_byte_list_fill_value(data: list[int]) -> None:
    """
    Test that `VariableLengthBytes` reads a JSON list of byte values as a Zarr format 3
    fill value, and that the result matches the base64 form of the same bytes.
    """
    zdtype = VariableLengthBytes()
    expected = bytes(data)
    as_base64 = base64.standard_b64encode(expected).decode("ascii")
    assert zdtype.from_json_scalar(data, zarr_format=3) == expected
    assert zdtype.from_json_scalar(as_base64, zarr_format=3) == expected


@pytest.mark.parametrize("data", [[256], [-1], ["a"], [97.0], [True], [[97]]])
def test_variable_length_bytes_byte_list_fill_value_invalid_element(data: JSON) -> None:
    """
    Test that `VariableLengthBytes` rejects a JSON list with an element that is not an
    integer in the range [0, 255].
    """
    with pytest.raises(TypeError, match="byte values"):
        VariableLengthBytes().from_json_scalar(data, zarr_format=3)


def test_variable_length_bytes_byte_list_fill_value_zarr_v2() -> None:
    """
    Test that `VariableLengthBytes` rejects a JSON list of byte values in Zarr format 2,
    where a fill value is a base64 string.
    """
    with pytest.raises(TypeError, match=r"Expected a base64-encoded string\.$"):
        VariableLengthBytes().from_json_scalar([97, 98], zarr_format=2)


@pytest.mark.parametrize("zdtype", [NullTerminatedBytes(length=2), RawBytes(length=2)])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_fixed_length_bytes_byte_list_fill_value(
    zdtype: NullTerminatedBytes | RawBytes, zarr_format: ZarrFormat
) -> None:
    """
    Test that the fixed-length byte data types reject a JSON list of byte values. Their
    fill values are base64 strings in both Zarr formats.
    """
    with pytest.raises(TypeError, match="Invalid type"):
        zdtype.from_json_scalar([97, 98], zarr_format=zarr_format)


@pytest.mark.parametrize("data_type", ["bytes", "variable_length_bytes"])
@pytest.mark.parametrize("fill_value", [[], [104, 105]])
def test_byte_list_fill_value_stored_array(
    data_type: Literal["bytes", "variable_length_bytes"], fill_value: list[int]
) -> None:
    """
    Test that a stored Zarr format 3 array whose fill value is a list of byte values can
    be opened and read, and that its metadata serializes the fill value as base64.
    """
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2],
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": fill_value,
        "codecs": [{"name": "vlen-bytes"}],
    }
    store = MemoryStore({"zarr.json": cpu.Buffer.from_bytes(json.dumps(document).encode())})
    expected = bytes(fill_value)

    arr = zarr.open_array(store, mode="r")

    assert arr.fill_value == expected
    assert np.asarray(arr[:]).tolist() == [expected, expected]
    with pytest.warns(UnstableSpecificationWarning):
        serialized = arr.metadata.to_dict()
    assert serialized["fill_value"] == base64.standard_b64encode(expected).decode("ascii")
