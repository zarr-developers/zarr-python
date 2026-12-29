from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest
from numpy.lib.recfunctions import repack_fields

import zarr
from tests.test_dtype.test_wrapper import BaseTestZDType
from zarr.core.buffer import default_buffer_prototype
from zarr.core.dtype import (
    Float16,
    Float64,
    Int32,
    Int64,
    NullTerminatedBytes,
    Struct,
    Structured,
    UInt8,
    get_data_type_from_json,
)
from zarr.core.dtype.npy.structured import check_native_dtype_layout
from zarr.errors import ZarrUserWarning

if TYPE_CHECKING:
    from zarr.core.common import ZarrFormat


class TestStruct(BaseTestZDType):
    """Test the canonical 'struct' dtype format."""

    test_cls = Struct
    valid_dtype = (
        np.dtype([("field1", np.int32), ("field2", np.float64)]),
        np.dtype([("field1", np.int64), ("field2", np.int32)]),
    )
    invalid_dtype = (
        np.dtype(np.int8),
        np.dtype(np.float64),
        np.dtype("|S10"),
    )
    valid_json_v2 = (
        {"name": [["field1", ">i4"], ["field2", ">f8"]], "object_codec_id": None},
        {"name": [["field1", ">i8"], ["field2", ">i4"]], "object_codec_id": None},
    )
    valid_json_v3 = (
        {
            "name": "struct",
            "configuration": {
                "fields": [
                    {"name": "field1", "data_type": "int32"},
                    {"name": "field2", "data_type": "float64"},
                ]
            },
        },
        {
            "name": "struct",
            "configuration": {
                "fields": [
                    {
                        "name": "field1",
                        "data_type": {
                            "name": "numpy.datetime64",
                            "configuration": {"unit": "s", "scale_factor": 1},
                        },
                    },
                    {
                        "name": "field2",
                        "data_type": {
                            "name": "fixed_length_utf32",
                            "configuration": {"length_bytes": 32},
                        },
                    },
                ]
            },
        },
    )
    invalid_json_v2 = (
        {"name": "|f8", "object_codec_id": None},
        {"name": [["field1", "|i9"], ["field2", "<f8"]], "object_codec_id": None},
        {"name": [["field1", "|i1"], ["field2", "<f8"]], "object_codec_id": "vlen-utf8"},
    )
    invalid_json_v3 = (
        {
            "name": "struct",
            "configuration": {
                "fields": [
                    ("field1", {"name": "int32", "configuration": {"endianness": "invalid"}}),
                    ("field2", {"name": "float64", "configuration": {"endianness": "big"}}),
                ]
            },
        },
        {"name": "invalid_name"},
    )

    scalar_v2_params = (
        (Struct(fields=(("field1", Int32()), ("field2", Float64()))), "AQAAAAAAAAAAAPA/"),
        (Struct(fields=(("field1", Float16()), ("field2", Int32()))), "AQAAAAAA"),
    )
    scalar_v3_params = (
        (
            Struct(fields=(("field1", Int32()), ("field2", Float64()))),
            {"field1": 1, "field2": 1.0},
        ),
        (Struct(fields=(("field1", Int64()), ("field2", Int32()))), {"field1": 1, "field2": 1}),
    )

    cast_value_params = (
        (
            Struct(fields=(("field1", Int32()), ("field2", Float64()))),
            (1, 2.0),
            np.array((1, 2.0), dtype=[("field1", np.int32), ("field2", np.float64)]),
        ),
        (
            Struct(fields=(("field1", Int64()), ("field2", Int32()))),
            (3, 4.5),
            np.array((3, 4.5), dtype=[("field1", np.int64), ("field2", np.int32)]),
        ),
    )

    item_size_params = (
        Struct(fields=(("field1", Int32()), ("field2", Float64()))),
        Struct(fields=(("field1", Int64()), ("field2", Int32()))),
    )

    invalid_scalar_params = (
        (Struct(fields=(("field1", Int32()), ("field2", Float64()))), "i am a string"),
        (Struct(fields=(("field1", Int32()), ("field2", Float64()))), {"type": "dict"}),
    )

    def scalar_equals(self, scalar1: Any, scalar2: Any) -> bool:
        if hasattr(scalar1, "shape") and hasattr(scalar2, "shape"):
            return np.array_equal(scalar1, scalar2)
        return super().scalar_equals(scalar1, scalar2)


class TestStructured:
    """Test the legacy 'structured' dtype format."""

    def test_invalid_size(self) -> None:
        """Test that it's impossible to create a data type that has no fields."""
        fields = ()
        msg = f"must have at least one field. Got {fields!r}"
        with pytest.raises(ValueError, match=msg):
            Structured(fields=fields)

    def test_structured_legacy_name_with_tuple_format(self) -> None:
        """Test that the legacy 'structured' name with tuple field format is accepted."""
        json_v3 = {
            "name": "structured",
            "configuration": {
                "fields": [
                    ["field1", "int32"],
                    ["field2", "float64"],
                ]
            },
        }
        dtype = Structured.from_json(json_v3, zarr_format=3)
        assert dtype.fields[0][0] == "field1"
        assert dtype.fields[1][0] == "field2"

    @pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
    def test_structured_writes_tuple_format(self) -> None:
        """Test that 'structured' writes the tuple field format."""
        dtype = Structured(fields=(("field1", Int32()), ("field2", Float64())))
        json_v3 = dtype.to_json(zarr_format=3)
        assert json_v3["name"] == "structured"
        assert json_v3["configuration"]["fields"][0] == ["field1", "int32"]


def test_invalid_size() -> None:
    """Test that it's impossible to create a data type that has no fields."""
    fields = ()
    msg = f"must have at least one field. Got {fields!r}"
    with pytest.raises(ValueError, match=msg):
        Struct(fields=fields)


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
def test_struct_name_is_primary() -> None:
    """Test that 'struct' is the primary name written to JSON."""
    dtype = Struct(fields=(("field1", Int32()), ("field2", Float64())))
    json_v3 = dtype.to_json(zarr_format=3)
    assert json_v3["name"] == "struct"


def test_struct_reads_legacy_tuple_format() -> None:
    """Test that 'struct' dtype reads the legacy tuple field format."""
    json_v3 = {
        "name": "struct",
        "configuration": {
            "fields": [
                ["field1", "int32"],
                ["field2", "float64"],
            ]
        },
    }
    dtype = Struct.from_json(json_v3, zarr_format=3)
    assert isinstance(dtype, Struct)
    assert dtype.fields[0][0] == "field1"
    assert dtype.fields[1][0] == "field2"


def test_struct_reads_canonical_object_format() -> None:
    """Test that 'struct' dtype reads the new object field format."""
    json_v3 = {
        "name": "struct",
        "configuration": {
            "fields": [
                {"name": "field1", "data_type": "int32"},
                {"name": "field2", "data_type": "float64"},
            ]
        },
    }
    dtype = Struct.from_json(json_v3, zarr_format=3)
    assert isinstance(dtype, Struct)
    assert dtype.fields[0][0] == "field1"
    assert dtype.fields[1][0] == "field2"


def test_fill_value_dict_form() -> None:
    """Test that dict form fill values are properly parsed."""
    dtype = Struct(fields=(("x", Int32()), ("y", Float64())))
    fill_value = dtype.from_json_scalar({"x": 42, "y": 3.14}, zarr_format=3)
    assert fill_value["x"] == 42
    assert fill_value["y"] == 3.14


def test_fill_value_dict_form_missing_fields() -> None:
    """Test that missing fields in dict form fill values use defaults."""
    dtype = Struct(fields=(("x", Int32()), ("y", Float64())))
    fill_value = dtype.from_json_scalar({"x": 42}, zarr_format=3)
    assert fill_value["x"] == 42
    assert fill_value["y"] == 0.0


def test_fill_value_legacy_base64() -> None:
    """Test that legacy base64-encoded fill values are still readable."""
    dtype = Struct(fields=(("field1", Int32()), ("field2", Float64())))
    fill_value = dtype.from_json_scalar("AQAAAAAAAAAAAPA/", zarr_format=3)
    assert fill_value["field1"] == 1
    assert fill_value["field2"] == 1.0


@pytest.mark.parametrize("endianness", ["little", "big"])
def test_v3_base64_fill_value_is_little_endian(endianness: Literal["little", "big"]) -> None:
    """Zarr V3 data type metadata has no byte order, so the bytes of a base64 fill value are
    little-endian whatever byte order the fields have in memory."""
    fields = (("field1", Int32(endianness=endianness)), ("field2", Float64(endianness=endianness)))
    encoded = "AQAAAAAAAAAAAPA/"
    for cls in (Structured, Struct):
        fill_value = cls(fields=fields).from_json_scalar(encoded, zarr_format=3)
        assert (fill_value["field1"], fill_value["field2"]) == (1, 1.0)
    assert Structured(fields=fields).to_json_scalar((1, 1.0), zarr_format=3) == encoded


def test_fill_value_to_json_dict_form() -> None:
    """Test that fill values are serialized as dict form."""
    dtype = Struct(fields=(("x", Int32()), ("y", Float64())))
    scalar = np.array((42, 3.14), dtype=[("x", np.int32), ("y", np.float64)])[()]
    json_val = dtype.to_json_scalar(scalar, zarr_format=3)
    assert isinstance(json_val, dict)
    assert json_val["x"] == 42
    assert json_val["y"] == 3.14


def test_has_multi_byte_fields_true() -> None:
    """Test that has_multi_byte_fields returns True for dtypes with multi-byte fields."""
    dtype = Struct(fields=(("field1", Int32()), ("field2", Float64())))
    assert dtype.has_multi_byte_fields() is True


def test_has_multi_byte_fields_false() -> None:
    """Test that has_multi_byte_fields returns False for dtypes with only single-byte fields."""
    dtype = Struct(fields=(("field1", UInt8()), ("field2", UInt8())))
    assert dtype.has_multi_byte_fields() is False


def test_struct_from_native_dtype() -> None:
    """Test that Struct can be created from native numpy dtype."""
    dtype = np.dtype([("field1", np.int32), ("field2", np.float64)])
    struct = Struct.from_native_dtype(dtype)
    assert struct.fields[0][0] == "field1"
    assert struct.fields[1][0] == "field2"


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(
    "dtype",
    [
        # flat
        np.dtype([("a", "i1"), ("b", "i8")]),
        # one level of nesting
        np.dtype([("a", "i4"), ("nested", [("x", "f4"), ("y", "f8")])]),
        # two levels of nesting
        np.dtype(
            [
                ("a", "i4"),
                ("lvl1", [("b", "i2"), ("lvl2", [("x", "f4"), ("y", "f8")])]),
            ]
        ),
    ],
)
def test_packed_structured_dtype_round_trips(
    dtype: np.dtype[np.void], zarr_format: ZarrFormat
) -> None:
    """
    A packed (default-layout) structured dtype, flat or nested, round-trips unchanged through
    both the JSON form and the native form.

    Nested dtypes are the regression case: `Struct.to_json(zarr_format=2)` emits a nested
    field as `[name, [[sub, dt], ...]]`, and the inner V2 type guard used to reject that form,
    so Zarr wrote V2 metadata it could not read back.
    """
    zdtype = Struct.from_native_dtype(dtype)
    recovered = get_data_type_from_json(
        zdtype.to_json(zarr_format=zarr_format), zarr_format=zarr_format
    )
    assert recovered == zdtype
    assert recovered.to_native_dtype() == dtype
    assert recovered.to_native_dtype().itemsize == dtype.itemsize


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
def test_nested_structured_v2_array_round_trip() -> None:
    """End-to-end test: write and read a Zarr V2 array with a nested structured dtype."""
    dtype = np.dtype([("a", "<i4"), ("nested", [("x", "<f4"), ("y", "<f8")])])
    store = zarr.storage.MemoryStore()
    arr = zarr.create_array(store, shape=(3,), chunks=(2,), dtype=dtype, zarr_format=2)
    data = np.zeros((3,), dtype=dtype)
    data["a"] = [1, 2, 3]
    data["nested"]["x"] = [1.5, 2.5, 3.5]
    data["nested"]["y"] = [10.0, 20.0, 30.0]
    arr[:] = data

    reopened = zarr.open_array(store, zarr_format=2)
    out = np.asarray(reopened[:])
    assert out.dtype == dtype
    assert np.array_equal(out, data)


@pytest.mark.parametrize(
    "dtype",
    [
        # top-level padding from align=True
        np.dtype([("a", "i1"), ("b", "i8")], align=True),
        # outer layout is packed, but a nested field dtype carries padding
        np.dtype([("a", "i8"), ("nested", np.dtype([("x", "i1"), ("y", "i8")], align=True))]),
        # explicit offsets leave a gap without align=True
        np.dtype({"names": ["a", "b"], "formats": ["i1", "i1"], "offsets": [0, 4], "itemsize": 8}),
    ],
)
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
def test_padded_structured_dtype_warns_and_preserves_values(
    dtype: np.dtype[np.void], zarr_format: ZarrFormat
) -> None:
    """
    Preserve the existing conversion of padded records to packed records, with a warning.
    The layout changes, but field values must survive writing and reopening the array.

    The warning is emitted exactly once, even for padding inside a nested field.
    """
    data = np.ones(3, dtype=dtype)
    data["a"] = [1, 2, 3]
    expected = repack_fields(data, recurse=True)
    store = zarr.storage.MemoryStore()
    with pytest.warns(ZarrUserWarning, match="packed.*layout") as record:
        zarr.create_array(store, data=data, chunks=(2,), zarr_format=zarr_format)
    layout_warnings = [w for w in record if issubclass(w.category, ZarrUserWarning)]
    assert len(layout_warnings) == 1
    reopened = zarr.open_array(store)
    assert reopened.dtype == expected.dtype
    assert reopened.dtype.itemsize == expected.dtype.itemsize
    np.testing.assert_array_equal(reopened[:], expected)


def test_titled_structured_dtype_raises() -> None:
    """
    The current conversion rejects titles rather than treating their aliases as extra fields.
    NumPy's `fields` mapping lists a string title as an extra key.
    """
    dtype = np.dtype([(("title", "f0"), "i4"), ("g", "f8")])
    with pytest.raises(ValueError, match="field 'f0' has a title"):
        Struct.from_native_dtype(dtype)


def test_subarray_structured_dtype_raises() -> None:
    """
    The current conversion rejects subarrays rather than resolving them as raw bytes and
    dropping their shape and element type. V2's support for subarray metadata is separate.
    """
    dtype = np.dtype([("f0", "i4", (2,))])
    with pytest.raises(ValueError, match="field 'f0' is a subarray"):
        Struct.from_native_dtype(dtype)


@pytest.mark.parametrize("field_dtype", ["S4", "U4", "V4"])
def test_default_scalar_bytes_field_is_zero(field_dtype: str) -> None:
    """
    The default scalar of a string or bytes field is zero bytes, as for the same dtype outside
    a struct.
    """
    dtype = np.dtype([("a", field_dtype), ("b", "<f4")])
    assert Struct.from_native_dtype(dtype).default_scalar().tobytes() == bytes(dtype.itemsize)


_MAX = 2**31 - 1


@pytest.mark.parametrize(
    "sizes", [(_MAX, _MAX, 10), (_MAX, 1), (2**30, 2**30)], ids=["wraps", "over", "wraps-negative"]
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("name", ["v2", "struct", "structured"])
def test_struct_too_large(sizes: tuple[int, ...], nested: bool, name: str) -> None:
    """
    Test that a structured data type is refused if the sizes of its fields add up to more than
    NumPy can represent. NumPy < 2.6 lets the item size and the field offsets wrap, which leads to
    memory access out of bounds.
    """
    data: Any
    if name == "v2":
        data = [[f"f{i}", f"|S{size}"] for i, size in enumerate(sizes)]
        if nested:
            data = [["outer", data]]
        data = {"name": data, "object_codec_id": None}
    else:

        def to_json(fields: list[tuple[str, Any]]) -> dict[str, Any]:
            if name == "struct":
                items: list[Any] = [{"name": k, "data_type": v} for k, v in fields]
            else:
                items = [[k, v] for k, v in fields]
            return {"name": name, "configuration": {"fields": items}}

        data = to_json(
            [
                (f"f{i}", {"name": "null_terminated_bytes", "configuration": {"length_bytes": n}})
                for i, n in enumerate(sizes)
            ]
        )
        if nested:
            data = to_json([("outer", data)])
    msg = f"at most {_MAX} bytes in total. Got {sum(sizes)} bytes"
    with pytest.raises(ValueError, match=re.escape(msg)):
        get_data_type_from_json(data, zarr_format=2 if name == "v2" else 3)


def test_struct_nested_total_too_large() -> None:
    """Test that the size of a nested structured data type counts towards the total."""
    inner = Struct(fields=(("a", NullTerminatedBytes(length=2**30)),))
    with pytest.raises(ValueError, match="at most"):
        Struct(fields=(("x", inner), ("y", inner)))


def test_struct_largest_size() -> None:
    """Test that a structured data type of exactly the largest size is accepted."""
    dtype = Struct(
        fields=(("a", NullTerminatedBytes(length=_MAX - 1)), ("b", UInt8()))
    ).to_native_dtype()
    assert dtype.itemsize == _MAX
    assert dtype.fields is not None
    assert dtype.fields["b"][1] == _MAX - 1


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_open_struct_too_large(zarr_format: ZarrFormat) -> None:
    """Test that opening an array with a structured data type that is too large raises an error."""
    store: dict[str, Any] = {}
    zarr.create_array(
        store,
        shape=(1,),
        dtype=[("f0", "S5"), ("f1", "S6"), ("f2", "S7")],
        zarr_format=zarr_format,
    )
    key = ".zarray" if zarr_format == 2 else "zarr.json"
    text = store[key].to_bytes().decode()
    for old, new in ((5, _MAX), (6, _MAX), (7, 10)):
        for template in ('"|S{}"', '"length_bytes": {}'):
            text = text.replace(template.format(old), template.format(new))
    assert text.count(str(_MAX)) == 2
    store[key] = default_buffer_prototype().buffer.from_bytes(text.encode())
    with pytest.raises(ValueError, match="at most"):
        zarr.open_array(store, mode="r")


_WRAPPED_DTYPE = np.dtype("S2147483647,S2147483647,S10")


@pytest.mark.parametrize(
    "dtype",
    [
        _WRAPPED_DTYPE,
        np.dtype("S2147483647,S1"),
        np.dtype([("outer", _WRAPPED_DTYPE), ("b", "i4")]),
        np.dtype((_WRAPPED_DTYPE, (3,))),
        np.dtype([("sub", _WRAPPED_DTYPE, (3,))]),
        np.dtype(
            {"names": ["a", "b"], "formats": ["S2147483647", "S10"], "offsets": [0, 2147483647]}
        ),
    ],
    ids=["wraps", "wraps-negative", "nested", "subarray", "subarray-field", "explicit-offsets"],
)
def test_check_native_dtype_layout_invalid(dtype: np.dtype[Any]) -> None:
    """Test that a data type with an item size or a field offset that wrapped is refused."""
    with pytest.raises(ValueError, match=f"at most {_MAX} bytes in total"):
        check_native_dtype_layout(dtype)


@pytest.mark.parametrize(
    "dtype",
    [
        np.dtype("i4"),
        np.dtype("O"),
        np.dtype("S0"),
        np.dtype(f"S{_MAX - 1},S1"),
        np.dtype([("a", "i4", (2, 3)), ("b", [("c", "f8")])]),
        np.dtype("i1,i8", align=True),
        np.dtype({"names": ["a", "b"], "formats": ["i4", "i2"], "offsets": [4, 4], "itemsize": 16}),
    ],
    ids=["plain", "object", "empty", "largest", "nested", "padded", "overlapping"],
)
def test_check_native_dtype_layout_valid(dtype: np.dtype[Any]) -> None:
    """Test that every data type whose fields are inside the item is accepted."""
    check_native_dtype_layout(dtype)
