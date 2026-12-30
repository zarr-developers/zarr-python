"""The types of the v3 data types.

For each data type, this module holds:

- the value and `Literal` type of its name
- its configuration and object form, where it has them
- the JSON form of its fill value
- the constants that spell its permitted values

Only types are defined here, and no definition is imported. A definition of any kind
can therefore import a data type's types at run time. Each data type's submodule of
`zarr_metadata.v3.data_type` re-exports its names. The submodule also holds the data
type's definition and rules.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, NewType, NotRequired, get_args

from annotated_types import Ge, Gt, Interval, MinLen, MultipleOf
from typing_extensions import ReadOnly, TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata._numpy import NUMPY_TIME_UNITS, Base64Bytes, NumpyTimeScaleFactor, NumpyTimeTicks
from zarr_metadata.v3._common import ZarrV3DataTypeDeclaration

# Shared by more than one data type

ByteValue = Annotated[int, Interval(ge=0, le=255)]
"""One byte of a fill value, a JSON integer in `[0, 255]`.

The fill values of raw bits and of `bytes` write each byte this way.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L97-L99
for raw bits, and https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/bytes/README.md?plain=1#L8
for `bytes`.
"""

FloatSpecialFillValue = Literal["NaN", "Infinity", "-Infinity"]
"""The names of the non-finite fill values of every IEEE 754 float data type."""

FLOAT_SPECIAL_FILL_VALUES: Final[tuple[FloatSpecialFillValue, ...]] = get_args(
    FloatSpecialFillValue
)
"""The values of `FloatSpecialFillValue`, as a tuple.

The fill value rules accept one of these strings in place of a number.
"""

NumpyTimeUnit = Literal[
    "Y", "M", "W", "D", "h", "m", "s", "ms", "us", "μs", "ns", "ps", "fs", "as", "generic"
]
"""The unit codes of the NumPy time types, `numpy.datetime64` and `numpy.timedelta64`.

`"us"` and `"μs"` (U+03BC) both mean microseconds. The canonical spelling is `"us"`.
`"generic"` is NumPy's unit-less unit.
"""

NUMPY_TIME_UNIT: Final = NUMPY_TIME_UNITS
"""The values of `NumpyTimeUnit`, as a tuple."""


# bool: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

BOOL_DATA_TYPE_NAME: Final = "bool"
"""The name of the `bool` data type."""

BoolDataTypeName = Literal["bool"]
"""The `Literal` type of the name of the `bool` data type."""

BoolFillValue = bool
"""The JSON form of a `bool` fill value, a JSON boolean."""


# int8: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

INT8_DATA_TYPE_NAME: Final = "int8"
"""The name of the `int8` data type."""

Int8DataTypeName = Literal["int8"]
"""The `Literal` type of the name of the `int8` data type."""

Int8FillValue = Annotated[int, Interval(ge=-(2**7), le=2**7 - 1)]
"""The JSON form of an `int8` fill value, a JSON integer in `[-128, 127]`."""


# int16: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

INT16_DATA_TYPE_NAME: Final = "int16"
"""The name of the `int16` data type."""

Int16DataTypeName = Literal["int16"]
"""The `Literal` type of the name of the `int16` data type."""

Int16FillValue = Annotated[int, Interval(ge=-(2**15), le=2**15 - 1)]
"""The JSON form of an `int16` fill value, a JSON integer in `[-32768, 32767]`."""


# int32: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

INT32_DATA_TYPE_NAME: Final = "int32"
"""The name of the `int32` data type."""

Int32DataTypeName = Literal["int32"]
"""The `Literal` type of the name of the `int32` data type."""

Int32FillValue = Annotated[int, Interval(ge=-(2**31), le=2**31 - 1)]
"""The JSON form of an `int32` fill value, a JSON integer in `[-2**31, 2**31 - 1]`."""


# int64: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

INT64_DATA_TYPE_NAME: Final = "int64"
"""The name of the `int64` data type."""

Int64DataTypeName = Literal["int64"]
"""The `Literal` type of the name of the `int64` data type."""

Int64FillValue = Annotated[int, Interval(ge=-(2**63), le=2**63 - 1)]
"""The JSON form of an `int64` fill value, a JSON integer in `[-2**63, 2**63 - 1]`."""


# uint8: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

UINT8_DATA_TYPE_NAME: Final = "uint8"
"""The name of the `uint8` data type."""

Uint8DataTypeName = Literal["uint8"]
"""The `Literal` type of the name of the `uint8` data type."""

Uint8FillValue = Annotated[int, Interval(ge=0, le=2**8 - 1)]
"""The JSON form of a `uint8` fill value, a JSON integer in `[0, 255]`."""


# uint16: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

UINT16_DATA_TYPE_NAME: Final = "uint16"
"""The name of the `uint16` data type."""

Uint16DataTypeName = Literal["uint16"]
"""The `Literal` type of the name of the `uint16` data type."""

Uint16FillValue = Annotated[int, Interval(ge=0, le=2**16 - 1)]
"""The JSON form of a `uint16` fill value, a JSON integer in `[0, 65535]`."""


# uint32: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

UINT32_DATA_TYPE_NAME: Final = "uint32"
"""The name of the `uint32` data type."""

Uint32DataTypeName = Literal["uint32"]
"""The `Literal` type of the name of the `uint32` data type."""

Uint32FillValue = Annotated[int, Interval(ge=0, le=2**32 - 1)]
"""The JSON form of a `uint32` fill value, a JSON integer in `[0, 2**32 - 1]`."""


# uint64: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

UINT64_DATA_TYPE_NAME: Final = "uint64"
"""The name of the `uint64` data type."""

Uint64DataTypeName = Literal["uint64"]
"""The `Literal` type of the name of the `uint64` data type."""

Uint64FillValue = Annotated[int, Interval(ge=0, le=2**64 - 1)]
"""The JSON form of a `uint64` fill value, a JSON integer in `[0, 2**64 - 1]`."""


# float16: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

FLOAT16_DATA_TYPE_NAME: Final = "float16"
"""The name of the `float16` data type."""

Float16DataTypeName = Literal["float16"]
"""The `Literal` type of the name of the `float16` data type."""

Float16SpecialFillValue = FloatSpecialFillValue
"""The names of the non-finite `float16` fill values.

An alias of `FloatSpecialFillValue`: `"NaN"`, `"Infinity"` or `"-Infinity"`.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79
"""

HexFloat16 = NewType("HexFloat16", str)
"""A hex string that holds the bits of a `float16`.

It is `0x` followed by 4 hex digits of either case, most significant first. The
type is a `NewType` of `str`. `hex_float16` checks a string and returns it as this
type.
"""

Float16FillValue = float | int | Float16SpecialFillValue | HexFloat16
"""The JSON form of a `float16` fill value.

One of:

- a JSON number
- a name: `"NaN"`, `"Infinity"` or `"-Infinity"`
- a `HexFloat16`, which holds the bits of the value

A non-finite number, such as `float("nan")`, is a problem. Write it by name. The
canonical spelling is a number for a finite value, and the name for an infinity or
for the NaN that `"NaN"` names. Any other NaN is spelled as the hex string.
"""

CANONICAL_NAN_HEX_FLOAT16: Final = "0x7e00"
"""The bits of the `float16` that `"NaN"` names, as a hex string.

`"NaN"` names the NaN with sign bit 0, the most significant mantissa bit set and
every other mantissa bit zero (the IEEE 754 default quiet NaN). Any other NaN must be
written as a hex string. The canonical spelling of a fill value with these bits is
`"NaN"`, not this string.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L72-L74
"""

CANONICAL_POSITIVE_INFINITY_HEX_FLOAT16: Final = "0x7c00"
"""The bits of the `float16` that `"Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"Infinity"`, not this
string.
"""

CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT16: Final = "0xfc00"
"""The bits of the `float16` that `"-Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"-Infinity"`, not this
string.
"""


# float32: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

FLOAT32_DATA_TYPE_NAME: Final = "float32"
"""The name of the `float32` data type."""

Float32DataTypeName = Literal["float32"]
"""The `Literal` type of the name of the `float32` data type."""

Float32SpecialFillValue = FloatSpecialFillValue
"""The names of the non-finite `float32` fill values.

An alias of `FloatSpecialFillValue`: `"NaN"`, `"Infinity"` or `"-Infinity"`.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79
"""

HexFloat32 = NewType("HexFloat32", str)
"""A hex string that holds the bits of a `float32`.

It is `0x` followed by 8 hex digits of either case, most significant first. The
type is a `NewType` of `str`. `hex_float32` checks a string and returns it as this
type.
"""

Float32FillValue = float | int | Float32SpecialFillValue | HexFloat32
"""The JSON form of a `float32` fill value.

One of:

- a JSON number
- a name: `"NaN"`, `"Infinity"` or `"-Infinity"`
- a `HexFloat32`, which holds the bits of the value

A non-finite number, such as `float("nan")`, is a problem. Write it by name. The
canonical spelling is a number for a finite value, and the name for an infinity or
for the NaN that `"NaN"` names. Any other NaN is spelled as the hex string.
"""

CANONICAL_NAN_HEX_FLOAT32: Final = "0x7fc00000"
"""The bits of the `float32` that `"NaN"` names, as a hex string.

`"NaN"` names the NaN with sign bit 0, the most significant mantissa bit set and
every other mantissa bit zero (the IEEE 754 default quiet NaN). Any other NaN must be
written as a hex string. The canonical spelling of a fill value with these bits is
`"NaN"`, not this string.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L72-L74
"""

CANONICAL_POSITIVE_INFINITY_HEX_FLOAT32: Final = "0x7f800000"
"""The bits of the `float32` that `"Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"Infinity"`, not this
string.
"""

CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT32: Final = "0xff800000"
"""The bits of the `float32` that `"-Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"-Infinity"`, not this
string.
"""


# float64: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

FLOAT64_DATA_TYPE_NAME: Final = "float64"
"""The name of the `float64` data type."""

Float64DataTypeName = Literal["float64"]
"""The `Literal` type of the name of the `float64` data type."""

Float64SpecialFillValue = FloatSpecialFillValue
"""The names of the non-finite `float64` fill values.

An alias of `FloatSpecialFillValue`: `"NaN"`, `"Infinity"` or `"-Infinity"`.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79
"""

HexFloat64 = NewType("HexFloat64", str)
"""A hex string that holds the bits of a `float64`.

It is `0x` followed by 16 hex digits of either case, most significant first. The
type is a `NewType` of `str`. `hex_float64` checks a string and returns it as this
type.
"""

Float64FillValue = float | int | Float64SpecialFillValue | HexFloat64
"""The JSON form of a `float64` fill value.

One of:

- a JSON number
- a name: `"NaN"`, `"Infinity"` or `"-Infinity"`
- a `HexFloat64`, which holds the bits of the value

A non-finite number, such as `float("nan")`, is a problem. Write it by name. The
canonical spelling is a number for a finite value, and the name for an infinity or
for the NaN that `"NaN"` names. Any other NaN is spelled as the hex string.
"""

CANONICAL_NAN_HEX_FLOAT64: Final = "0x7ff8000000000000"
"""The bits of the `float64` that `"NaN"` names, as a hex string.

`"NaN"` names the NaN with sign bit 0, the most significant mantissa bit set and
every other mantissa bit zero (the IEEE 754 default quiet NaN). Any other NaN must be
written as a hex string. The canonical spelling of a fill value with these bits is
`"NaN"`, not this string.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L72-L74
"""

CANONICAL_POSITIVE_INFINITY_HEX_FLOAT64: Final = "0x7ff0000000000000"
"""The bits of the `float64` that `"Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"Infinity"`, not this
string.
"""

CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT64: Final = "0xfff0000000000000"
"""The bits of the `float64` that `"-Infinity"` names, as a hex string.

The canonical spelling of a fill value with these bits is `"-Infinity"`, not this
string.
"""


# complex64: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

COMPLEX64_DATA_TYPE_NAME: Final = "complex64"
"""The name of the `complex64` data type."""

Complex64DataTypeName = Literal["complex64"]
"""The `Literal` type of the name of the `complex64` data type."""

Complex64Component = Float32FillValue
"""The real or the imaginary component of a `complex64` fill value.

It has the JSON form of a `float32` fill value, `Float32FillValue`.
"""

Complex64FillValue = tuple[Complex64Component, Complex64Component]
"""The JSON form of a `complex64` fill value.

A JSON array of two `Complex64Component` values, `[real, imag]`.
"""


# complex128: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

COMPLEX128_DATA_TYPE_NAME: Final = "complex128"
"""The name of the `complex128` data type."""

Complex128DataTypeName = Literal["complex128"]
"""The `Literal` type of the name of the `complex128` data type."""

Complex128Component = Float64FillValue
"""The real or the imaginary component of a `complex128` fill value.

It has the JSON form of a `float64` fill value, `Float64FillValue`.
"""

Complex128FillValue = tuple[Complex128Component, Complex128Component]
"""The JSON form of a `complex128` fill value.

A JSON array of two `Complex128Component` values, `[real, imag]`.
"""


# raw: https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html

RawBytesDataTypeName = NewType("RawBytesDataTypeName", str)
"""The name of a raw bits data type, `r<N>`, such as `"r8"` or `"r16"`.

`N` is the size in bits, a positive multiple of 8. The spec describes the data type as
"raw bits, variable size given by *, limited to be a multiple of 8". The type is a
`NewType` of `str`. `raw_bytes_dtype_name` checks a string and returns it as this
type.

See https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L46-L47
"""

RawBytesFillValue = tuple[ByteValue, ...]
"""The JSON form of an `r<N>` fill value.

A JSON array of `N / 8` integers in `[0, 255]`, one per byte.
"""


class RawBytesConfiguration(TypedDict, closed=True):
    """The size that a raw bits name carries, such as `{"bits": 16}` for `r16`.

    A document writes the name, never this object. The definition of `r*` reads a name
    into this object. The simplest spelling writes it back as the name.
    """

    bits: Annotated[int, Gt(0), MultipleOf(8)]
    """The size in bits that the name writes, `16` for `r16`.

    A positive multiple of 8. The spec describes the data type as "raw bits, variable
    size given by *, limited to be a multiple of 8". Zero bits is not a valid size.
    """


# bytes: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/bytes/README.md

BYTES_DATA_TYPE_NAME: Final = "bytes"
"""The name of the `bytes` data type, for byte strings of variable length."""

BytesDataTypeName = Literal["bytes"]
"""The `Literal` type of the name of the `bytes` data type."""

BytesFillValue = tuple[ByteValue, ...] | Base64Bytes
"""The JSON form of a `bytes` fill value.

Either a JSON array of integers in `[0, 255]`, one per byte, or a `Base64Bytes`
string. The spec defines both forms. The canonical spelling is the string.
"""


# string: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/string/README.md

STRING_DATA_TYPE_NAME: Final = "string"
"""The name of the `string` data type."""

StringDataTypeName = Literal["string"]
"""The `Literal` type of the name of the `string` data type."""

StringFillValue = str
"""The JSON form of a `string` fill value, a JSON string."""


# variable_length_bytes: https://github.com/zarr-developers/zarr-python/blob/a2f2415c86f7d35212ae8c0d5dc5e4a22a6c6191/src/zarr/core/dtype/npy/bytes.py#L1141-L1143

VARIABLE_LENGTH_BYTES_DATA_TYPE_NAME: Final = "variable_length_bytes"
"""The name of zarr-python's `variable_length_bytes` data type.

No specification registers this name. zarr-extensions registers the same values as
`bytes`.
"""

VariableLengthBytesDataTypeName = Literal["variable_length_bytes"]
"""The `Literal` type of the name of zarr-python's `variable_length_bytes` data type."""

VariableLengthBytesFillValue = tuple[ByteValue, ...] | Base64Bytes
"""The JSON form of a fill value of zarr-python's `variable_length_bytes`.

Either a `Base64Bytes` string, or a JSON array of integers in `[0, 255]`, one per
byte. These are the forms of `BytesFillValue`. zarr-python reads both and writes the
string. The canonical spelling is the string.
"""


# fixed_length_utf32: https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md

FIXED_LENGTH_UTF32_DATA_TYPE_NAME: Final = "fixed_length_utf32"
"""The name of the `fixed_length_utf32` data type."""

FixedLengthUtf32DataTypeName = Literal["fixed_length_utf32"]
"""The `Literal` type of the name of the `fixed_length_utf32` data type."""


class FixedLengthUtf32Configuration(TypedDict, closed=True):
    """The size of every value of a `fixed_length_utf32` data type."""

    length_bytes: ReadOnly[Annotated[int, Gt(0), MultipleOf(4)]]
    """The size in bytes of every value, a positive multiple of 4.

    Each code point takes 4 bytes. The spec requires a "positive integer, multiple of
    `4`".

    See https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md?plain=1#L41
    """


class FixedLengthUtf32(TypedDict, closed=True):
    """The object form of a `fixed_length_utf32` data type declaration."""

    name: FixedLengthUtf32DataTypeName
    """The data type's name, `"fixed_length_utf32"`."""
    configuration: FixedLengthUtf32Configuration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


FixedLengthUtf32FillValue = str
"""The JSON form of a `fixed_length_utf32` fill value.

A JSON string of at most `length_bytes / 4` code points. Trailing `U+0000` code points
count toward the limit. The canonical spelling drops them.
"""


# null_terminated_bytes: https://github.com/zarr-developers/zarr-python/blob/a2f2415c86f7d35212ae8c0d5dc5e4a22a6c6191/src/zarr/core/dtype/npy/bytes.py#L385-L390

NULL_TERMINATED_BYTES_DATA_TYPE_NAME: Final = "null_terminated_bytes"
"""The name of zarr-python's `null_terminated_bytes` data type.

No specification registers this name.
"""

NullTerminatedBytesDataTypeName = Literal["null_terminated_bytes"]
"""The `Literal` type of the name of zarr-python's `null_terminated_bytes` data type."""


class NullTerminatedBytesConfiguration(TypedDict, closed=True):
    """The size of every value of zarr-python's `null_terminated_bytes` data type."""

    length_bytes: ReadOnly[Annotated[int, Ge(1)]]
    """The size in bytes of every value, at least 1.

    zarr-python refuses a length below 1.
    """


class NullTerminatedBytes(TypedDict, closed=True):
    """The object form of zarr-python's `null_terminated_bytes` data type declaration."""

    name: NullTerminatedBytesDataTypeName
    """The data type's name, `"null_terminated_bytes"`."""
    configuration: NullTerminatedBytesConfiguration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


NullTerminatedBytesFillValue = Base64Bytes
"""The JSON form of a fill value of zarr-python's `null_terminated_bytes`.

A `Base64Bytes` string of at most `length_bytes` bytes, not counting trailing null
bytes. The canonical spelling drops the trailing null bytes.
"""


# zarr_python_raw_bytes: https://github.com/zarr-developers/zarr-python/blob/a2f2415c86f7d35212ae8c0d5dc5e4a22a6c6191/src/zarr/core/dtype/npy/bytes.py#L783-L785

ZARR_PYTHON_RAW_BYTES_DATA_TYPE_NAME: Final = "raw_bytes"
"""The name of zarr-python's `raw_bytes` data type.

No specification registers this name.
"""

ZarrPythonRawBytesDataTypeName = Literal["raw_bytes"]
"""The `Literal` type of the name of zarr-python's `raw_bytes` data type."""


class ZarrPythonRawBytesConfiguration(TypedDict, closed=True):
    """The size of every value of zarr-python's `raw_bytes` data type."""

    length_bytes: ReadOnly[Annotated[int, Ge(1)]]
    """The size in bytes of every value, at least 1.

    zarr-python refuses a length below 1.
    """


class ZarrPythonRawBytes(TypedDict, closed=True):
    """The object form of zarr-python's `raw_bytes` data type declaration."""

    name: ZarrPythonRawBytesDataTypeName
    """The data type's name, `"raw_bytes"`."""
    configuration: ZarrPythonRawBytesConfiguration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


ZarrPythonRawBytesFillValue = tuple[ByteValue, ...] | Base64Bytes
"""The JSON form of a fill value of zarr-python's `raw_bytes`.

Either a `Base64Bytes` string of at most `length_bytes` bytes, or a JSON array of
exactly `length_bytes` integers in `[0, 255]`, one per byte. The canonical spelling is
the string, padded with null bytes to `length_bytes`. zarr-python reads both forms and
writes that string.
"""


# numpy_datetime64: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md

NUMPY_DATETIME64_DATA_TYPE_NAME: Final = "numpy.datetime64"
"""The name of the `numpy.datetime64` data type."""

NumpyDatetime64DataTypeName = Literal["numpy.datetime64"]
"""The `Literal` type of the name of the `numpy.datetime64` data type."""


class NumpyDatetime64Configuration(TypedDict, closed=True):
    """The length of one tick of a `numpy.datetime64`, `scale_factor` units of `unit`."""

    unit: ReadOnly[NumpyTimeUnit]
    """The unit of time.

    `"us"` and `"μs"` both mean microseconds. The canonical spelling is `"us"`.
    `"generic"` means that the unit is unspecified.
    """
    scale_factor: ReadOnly[NumpyTimeScaleFactor]
    """The number of units in one tick, an integer in `[1, 2147483647]`."""


class NumpyDatetime64(TypedDict, closed=True):
    """The object form of a `numpy.datetime64` data type declaration."""

    name: NumpyDatetime64DataTypeName
    """The data type's name, `"numpy.datetime64"`."""
    configuration: NumpyDatetime64Configuration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


NumpyDatetime64FillValue = NumpyTimeTicks | Literal["NaT"]
"""The JSON form of a `numpy.datetime64` fill value.

Either a JSON integer or the string `"NaT"`. The integer is the count of ticks
since the epoch. One tick is `scale_factor` units of `unit`. The integer `-2**63`
means the same value as `"NaT"`. The canonical spelling of that value is `"NaT"`.
"""


# numpy_timedelta64: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md

NUMPY_TIMEDELTA64_DATA_TYPE_NAME: Final = "numpy.timedelta64"
"""The name of the `numpy.timedelta64` data type."""

NumpyTimedelta64DataTypeName = Literal["numpy.timedelta64"]
"""The `Literal` type of the name of the `numpy.timedelta64` data type."""


class NumpyTimedelta64Configuration(TypedDict, closed=True):
    """The length of one tick of a `numpy.timedelta64`, `scale_factor` units of `unit`."""

    unit: ReadOnly[NumpyTimeUnit]
    """The unit of time.

    `"us"` and `"μs"` both mean microseconds. The canonical spelling is `"us"`.
    `"generic"` means that the unit is unspecified.
    """
    scale_factor: ReadOnly[NumpyTimeScaleFactor]
    """The number of units in one tick, an integer in `[1, 2147483647]`."""


class NumpyTimedelta64(TypedDict, closed=True):
    """The object form of a `numpy.timedelta64` data type declaration."""

    name: NumpyTimedelta64DataTypeName
    """The data type's name, `"numpy.timedelta64"`."""
    configuration: NumpyTimedelta64Configuration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


NumpyTimedelta64FillValue = NumpyTimeTicks | Literal["NaT"]
"""The JSON form of a `numpy.timedelta64` fill value.

Either a JSON integer or the string `"NaT"`. The integer is a count of ticks.
One tick is `scale_factor` units of `unit`. The integer `-2**63` means the same value
as `"NaT"`. The canonical spelling of that value is `"NaT"`.
"""


# struct: https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md

STRUCT_DATA_TYPE_NAME: Final = "struct"
"""The name of the `struct` data type."""

StructDataTypeName = Literal["struct"]
"""The `Literal` type of the name of the `struct` data type."""


class StructField(TypedDict, closed=True):
    """One field of a `struct` data type, with its name and its data type."""

    name: ReadOnly[Annotated[str, MinLen(1)]]
    """The field's name, non-empty and unique within the struct."""
    data_type: ReadOnly[ZarrV3DataTypeDeclaration]
    """The field's data type, as a declaration.

    The declaration is a bare name or an object, and may be another `struct`. Its
    values must have a fixed size. A data type whose values vary in size, such as
    `string`, is a problem.
    """


class StructConfiguration(TypedDict, closed=True):
    """The fields of a `struct` data type, in order."""

    fields: ReadOnly[Annotated[tuple[StructField, ...], MinLen(1)]]
    """The record's fields, in the order they are encoded.

    At least one. The `bytes` codec packs the fields' values in this order.
    """


class Struct(TypedDict, closed=True):
    """The object form of a `struct` data type declaration."""

    name: StructDataTypeName
    """The data type's name, `"struct"`."""
    configuration: StructConfiguration
    """The data type's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this data type must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a data type
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


StructFillValue = Mapping[str, JSONValue]
"""The JSON form of a `struct` fill value.

A JSON object with one member for each field, and no other member. Each member holds,
under the field's name, the field's fill value in the JSON form of the field's data
type.
"""


__all__ = [
    "BOOL_DATA_TYPE_NAME",
    "BYTES_DATA_TYPE_NAME",
    "CANONICAL_NAN_HEX_FLOAT16",
    "CANONICAL_NAN_HEX_FLOAT32",
    "CANONICAL_NAN_HEX_FLOAT64",
    "CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT16",
    "CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT32",
    "CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT64",
    "CANONICAL_POSITIVE_INFINITY_HEX_FLOAT16",
    "CANONICAL_POSITIVE_INFINITY_HEX_FLOAT32",
    "CANONICAL_POSITIVE_INFINITY_HEX_FLOAT64",
    "COMPLEX64_DATA_TYPE_NAME",
    "COMPLEX128_DATA_TYPE_NAME",
    "FIXED_LENGTH_UTF32_DATA_TYPE_NAME",
    "FLOAT16_DATA_TYPE_NAME",
    "FLOAT32_DATA_TYPE_NAME",
    "FLOAT64_DATA_TYPE_NAME",
    "FLOAT_SPECIAL_FILL_VALUES",
    "INT8_DATA_TYPE_NAME",
    "INT16_DATA_TYPE_NAME",
    "INT32_DATA_TYPE_NAME",
    "INT64_DATA_TYPE_NAME",
    "NULL_TERMINATED_BYTES_DATA_TYPE_NAME",
    "NUMPY_DATETIME64_DATA_TYPE_NAME",
    "NUMPY_TIMEDELTA64_DATA_TYPE_NAME",
    "NUMPY_TIME_UNIT",
    "STRING_DATA_TYPE_NAME",
    "STRUCT_DATA_TYPE_NAME",
    "UINT8_DATA_TYPE_NAME",
    "UINT16_DATA_TYPE_NAME",
    "UINT32_DATA_TYPE_NAME",
    "UINT64_DATA_TYPE_NAME",
    "VARIABLE_LENGTH_BYTES_DATA_TYPE_NAME",
    "ZARR_PYTHON_RAW_BYTES_DATA_TYPE_NAME",
    "BoolDataTypeName",
    "BoolFillValue",
    "ByteValue",
    "BytesDataTypeName",
    "BytesFillValue",
    "Complex64Component",
    "Complex64DataTypeName",
    "Complex64FillValue",
    "Complex128Component",
    "Complex128DataTypeName",
    "Complex128FillValue",
    "FixedLengthUtf32",
    "FixedLengthUtf32Configuration",
    "FixedLengthUtf32DataTypeName",
    "FixedLengthUtf32FillValue",
    "Float16DataTypeName",
    "Float16FillValue",
    "Float16SpecialFillValue",
    "Float32DataTypeName",
    "Float32FillValue",
    "Float32SpecialFillValue",
    "Float64DataTypeName",
    "Float64FillValue",
    "Float64SpecialFillValue",
    "FloatSpecialFillValue",
    "HexFloat16",
    "HexFloat32",
    "HexFloat64",
    "Int8DataTypeName",
    "Int8FillValue",
    "Int16DataTypeName",
    "Int16FillValue",
    "Int32DataTypeName",
    "Int32FillValue",
    "Int64DataTypeName",
    "Int64FillValue",
    "NullTerminatedBytes",
    "NullTerminatedBytesConfiguration",
    "NullTerminatedBytesDataTypeName",
    "NullTerminatedBytesFillValue",
    "NumpyDatetime64",
    "NumpyDatetime64Configuration",
    "NumpyDatetime64DataTypeName",
    "NumpyDatetime64FillValue",
    "NumpyTimeUnit",
    "NumpyTimedelta64",
    "NumpyTimedelta64Configuration",
    "NumpyTimedelta64DataTypeName",
    "NumpyTimedelta64FillValue",
    "RawBytesConfiguration",
    "RawBytesDataTypeName",
    "RawBytesFillValue",
    "StringDataTypeName",
    "StringFillValue",
    "Struct",
    "StructConfiguration",
    "StructDataTypeName",
    "StructField",
    "StructFillValue",
    "Uint8DataTypeName",
    "Uint8FillValue",
    "Uint16DataTypeName",
    "Uint16FillValue",
    "Uint32DataTypeName",
    "Uint32FillValue",
    "Uint64DataTypeName",
    "Uint64FillValue",
    "VariableLengthBytesDataTypeName",
    "VariableLengthBytesFillValue",
    "ZarrPythonRawBytes",
    "ZarrPythonRawBytesConfiguration",
    "ZarrPythonRawBytesDataTypeName",
    "ZarrPythonRawBytesFillValue",
]
