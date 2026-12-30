"""Hypothesis strategies for each data type this package defines.

A fill value is drawn in every spelling that the spec of its data type allows. A float's
fill value is a number, a named non-finite value or a hex string of its bits. A `bytes`
fill value is an array of byte values or a base64 string. A struct's field types are
drawn from the strategies. A struct's fill value has one value for each field, drawn by
that field's data type.
"""

from __future__ import annotations

import base64
import math
import struct
from functools import partial
from typing import TYPE_CHECKING, Any, Final, Literal, cast, get_args

from hypothesis import strategies as st

from zarr_metadata._numpy import NUMPY_TIME_MAX_SCALE_FACTOR
from zarr_metadata.testing._draw import (
    briefly,
    data_type_declarations,
    data_type_names,
    fill_values_of,
    read,
)
from zarr_metadata.testing._strategy import CHARACTERS, EMPTY_CONFIGURATIONS, DataTypeStrategy
from zarr_metadata.v3._definition import DataTypeDefinition, storage_of
from zarr_metadata.v3._types.data_type import NUMPY_TIME_UNIT, FloatSpecialFillValue
from zarr_metadata.v3.data_type.bool import BOOL_DATA_TYPE
from zarr_metadata.v3.data_type.bytes import BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.complex64 import COMPLEX64_DATA_TYPE
from zarr_metadata.v3.data_type.complex128 import COMPLEX128_DATA_TYPE
from zarr_metadata.v3.data_type.fixed_length_utf32 import (
    FIXED_LENGTH_UTF32_DATA_TYPE,
    FixedLengthUtf32Configuration,
)
from zarr_metadata.v3.data_type.float16 import FLOAT16_DATA_TYPE
from zarr_metadata.v3.data_type.float32 import FLOAT32_DATA_TYPE
from zarr_metadata.v3.data_type.float64 import FLOAT64_DATA_TYPE
from zarr_metadata.v3.data_type.int8 import INT8_DATA_TYPE
from zarr_metadata.v3.data_type.int16 import INT16_DATA_TYPE
from zarr_metadata.v3.data_type.int32 import INT32_DATA_TYPE
from zarr_metadata.v3.data_type.int64 import INT64_DATA_TYPE
from zarr_metadata.v3.data_type.null_terminated_bytes import (
    NULL_TERMINATED_BYTES_DATA_TYPE,
    NullTerminatedBytesConfiguration,
)
from zarr_metadata.v3.data_type.numpy_datetime64 import (
    NUMPY_DATETIME64_DATA_TYPE,
    NumpyDatetime64Configuration,
)
from zarr_metadata.v3.data_type.numpy_timedelta64 import (
    NUMPY_TIMEDELTA64_DATA_TYPE,
    NumpyTimedelta64Configuration,
)
from zarr_metadata.v3.data_type.raw import RAW_BYTES_DATA_TYPE, RawBytesConfiguration
from zarr_metadata.v3.data_type.string import STRING_DATA_TYPE
from zarr_metadata.v3.data_type.struct import STRUCT_DATA_TYPE, StructConfiguration, StructField
from zarr_metadata.v3.data_type.uint8 import UINT8_DATA_TYPE
from zarr_metadata.v3.data_type.uint16 import UINT16_DATA_TYPE
from zarr_metadata.v3.data_type.uint32 import UINT32_DATA_TYPE
from zarr_metadata.v3.data_type.uint64 import UINT64_DATA_TYPE
from zarr_metadata.v3.data_type.variable_length_bytes import VARIABLE_LENGTH_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.zarr_python_raw_bytes import (
    ZARR_PYTHON_RAW_BYTES_DATA_TYPE,
    ZarrPythonRawBytesConfiguration,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zarr_metadata._common import JSONValue
    from zarr_metadata.testing._strategy import Strategies
    from zarr_metadata.v3 import ZarrV3MandatoryDeclarationJSON

FloatWidth = Literal[16, 32, 64]

INTEGER_RANGES: Final[Mapping[DataTypeDefinition[Any], tuple[int, int]]] = {
    INT8_DATA_TYPE: (-(2**7), 2**7 - 1),
    INT16_DATA_TYPE: (-(2**15), 2**15 - 1),
    INT32_DATA_TYPE: (-(2**31), 2**31 - 1),
    INT64_DATA_TYPE: (-(2**63), 2**63 - 1),
    UINT8_DATA_TYPE: (0, 2**8 - 1),
    UINT16_DATA_TYPE: (0, 2**16 - 1),
    UINT32_DATA_TYPE: (0, 2**32 - 1),
    UINT64_DATA_TYPE: (0, 2**64 - 1),
}
"""The lowest and highest value of each integer data type, keyed by its definition."""

FLOAT_WIDTHS: Final[Mapping[DataTypeDefinition[Any], FloatWidth]] = {
    FLOAT16_DATA_TYPE: 16,
    FLOAT32_DATA_TYPE: 32,
    FLOAT64_DATA_TYPE: 64,
}
"""The width in bits of each floating-point data type, keyed by its definition."""

COMPLEX_WIDTHS: Final[Mapping[DataTypeDefinition[Any], FloatWidth]] = {
    COMPLEX64_DATA_TYPE: 32,
    COMPLEX128_DATA_TYPE: 64,
}
"""The width in bits of the real and of the imaginary part of each complex data type."""

_MAX_RAW_BYTES: Final = 32
"""The size in bytes of the widest raw bits data type drawn, `r256`."""

_MAX_BYTES: Final = 16
"""The most bytes drawn for a `bytes` fill value or for a `length_bytes`."""

_MAX_STRUCT_FIELDS: Final = 4
"""The most fields drawn for a struct."""

_MAX_STRUCT_DEPTH: Final = 1
"""The depth to which structs are drawn inside a struct.

At 1, a struct can hold a struct, and that inner struct holds none.
"""


_PACKED: Final[Mapping[FloatWidth, str]] = {16: ">e", 32: ">f", 64: ">d"}
"""The `struct` format of a float of each width, most significant byte first."""


def _hex_spellings(digits: str) -> st.SearchStrategy[str]:
    """Return a strategy for `0x` and `digits`, with the letters in either case."""
    return st.sampled_from((f"0x{digits}", f"0x{digits.upper()}"))


_EXACT_INTEGERS: Final[Mapping[FloatWidth, int]] = {16: 2**11, 32: 2**24, 64: 2**53}
"""The magnitude up to which a float of each width holds every integer."""

_MANTISSA_BITS: Final[Mapping[FloatWidth, int]] = {16: 10, 32: 23, 64: 52}
"""The number of low bits of a float of each width that are its mantissa.

The bits above them are the exponent and the sign.
"""


def _bits(value: int, width: FloatWidth) -> str:
    """Return `value`, the `width` bits of a float, as hex digits."""
    return f"{value:0{width // 4}x}"


def _nan_digits(width: FloatWidth) -> st.SearchStrategy[str]:
    """Return a strategy for the hex digits of a NaN of any sign and payload.

    The exponent bits are all ones and the mantissa is not zero.
    """
    mantissa_bits = _MANTISSA_BITS[width]
    exponent = (2 ** (width - 1 - mantissa_bits) - 1) << mantissa_bits
    return st.tuples(st.sampled_from((0, 1)), st.integers(1, 2**mantissa_bits - 1)).map(
        lambda parts: _bits((parts[0] << (width - 1)) | exponent | parts[1], width)
    )


def _float_digits(width: FloatWidth) -> st.SearchStrategy[str]:
    """Return a strategy for the bits of a float of `width` bits, as hex digits.

    The bits are those of a number, an infinity or a NaN, or any bits at all. Bits drawn
    only as an integer are nearly all those of small numbers, because Hypothesis favors
    small integers. A high exponent is then rarely drawn, and a `float64` is subnormal
    four times in five.
    """
    floats = (st.floats(width=width) | st.sampled_from((math.inf, -math.inf))).map(
        lambda value: struct.pack(_PACKED[width], value).hex()
    )
    any_bits = st.integers(0, 2**width - 1).map(lambda value: _bits(value, width))
    return st.one_of(floats, _nan_digits(width), any_bits)


def float_fill_values(width: FloatWidth) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for the fill values of a float data type.

    A float's fill value is a number, a named non-finite value, or a hex string of its
    bits
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79).
    Numbers are drawn only from those the type holds, and none needs rounding. The spec
    also allows a number the type does not hold, such as `1e300` for a `float16`, and
    leaves its reading to the reader. No such number is drawn.

    Parameters
    ----------
    width : {16, 32, 64}
        The width of the data type in bits.

    Returns
    -------
    SearchStrategy of JSONValue
        A strategy that draws one of:

        - a finite float of that width
        - an integer the type holds exactly
        - one of the `FloatSpecialFillValue` names
        - `0x` and the hex digits of the bits, with the letters in either case
    """
    exact = _EXACT_INTEGERS[width]
    numbers = st.floats(width=width, allow_nan=False, allow_infinity=False) | st.integers(
        -exact, exact
    )
    named = st.sampled_from(get_args(FloatSpecialFillValue))
    return st.one_of(numbers, named, _float_digits(width).flatmap(_hex_spellings))


def is_zero_float(value: JSONValue) -> bool:
    """Return whether a float fill value is zero of either sign.

    Parameters
    ----------
    value : JSONValue
        A float fill value.

    Returns
    -------
    bool
        True for a number equal to 0, and for a `0x` hex string of the bits of positive
        or negative zero. False for any other value, including a named non-finite value.
    """
    if isinstance(value, str):
        digits = value.removeprefix("0x")
        # A hex string of zero has no bit set but perhaps the sign, the first.
        return digits != value and int(digits, 16) in (0, 8 * 16 ** (len(digits) - 1))
    return value == 0


def _fill_values_of(values: st.SearchStrategy[JSONValue]) -> DataTypeStrategy:
    """Return the strategy for an unconfigured data type with fill values `values`."""
    return DataTypeStrategy(
        configurations=lambda _strategies: EMPTY_CONFIGURATIONS,
        fill_values=lambda _configuration, _strategies: values,
    )


def _byte_values(size: int) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a JSON array of `size` byte values, each in `[0, 255]`."""
    return st.lists(st.integers(0, 255), min_size=size, max_size=size).map(
        lambda values: cast("JSONValue", tuple(values))
    )


def _raw_bytes_fill_values(
    configuration: Mapping[str, JSONValue], _strategies: Strategies
) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a raw bits fill value, one byte value per 8 bits."""
    return _byte_values(cast("RawBytesConfiguration", configuration)["bits"] // 8)


def _base64(value: bytes) -> JSONValue:
    return base64.b64encode(value).decode("ascii")


def _complex_fill_values(width: FloatWidth) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a complex fill value with parts of `width` bits.

    The fill value is a pair of float fill values, the real part then the imaginary
    part.
    """
    component = float_fill_values(width)
    return st.tuples(component, component).map(lambda pair: cast("JSONValue", pair))


_BYTES_FILL_VALUES: Final = st.integers(0, _MAX_BYTES).flatmap(_byte_values) | st.binary(
    max_size=_MAX_BYTES
).map(_base64)
"""A strategy for a `bytes` or `variable_length_bytes` fill value.

It draws an array of byte values, or the bytes in standard-alphabet base64.
"""

_TEXT: Final = st.text(CHARACTERS, max_size=16)

_LENGTH_BYTES: Final = st.integers(1, _MAX_BYTES)
"""A strategy for the `length_bytes` of zarr-python's fixed-length byte data types."""


def _base64_fill_values(
    configuration: Mapping[str, JSONValue], _strategies: Strategies
) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for at most `length_bytes` bytes in standard-alphabet base64.

    zarr-python's fixed-length byte data types take such a fill value.
    """
    length_bytes = cast("ZarrPythonRawBytesConfiguration", configuration)["length_bytes"]
    return st.binary(max_size=length_bytes).map(_base64)


def _zarr_python_raw_bytes_fill_values(
    configuration: Mapping[str, JSONValue], strategies: Strategies
) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a fill value of zarr-python's `raw_bytes` data type.

    It draws at most `length_bytes` bytes in base64, or exactly `length_bytes` byte
    values.
    """
    length_bytes = cast("ZarrPythonRawBytesConfiguration", configuration)["length_bytes"]
    return _base64_fill_values(configuration, strategies) | _byte_values(length_bytes)


_MAX_CODE_POINTS: Final = 16
"""The most code points a drawn `fixed_length_utf32` data type holds."""


def _fixed_length_utf32_fill_values(
    configuration: Mapping[str, JSONValue], _strategies: Strategies
) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a `fixed_length_utf32` fill value.

    The text has at most one code point for each 4 bytes of `length_bytes`. It can hold
    `U+0000`, the padding character, at any position.
    """
    capacity = cast("FixedLengthUtf32Configuration", configuration)["length_bytes"] // 4
    return st.text(CHARACTERS | st.just("\x00"), max_size=capacity)


_TICKS: Final = st.integers(-(2**63), 2**63 - 1) | st.just("NaT")
"""A strategy for a numpy time fill value, a signed 64-bit count of ticks or `"NaT"`."""

_UNITS: Final = st.sampled_from(NUMPY_TIME_UNIT)
_SCALE_FACTORS: Final = st.integers(1, NUMPY_TIME_MAX_SCALE_FACTOR)

_NUMPY_DATETIME64: Final = DataTypeStrategy(
    configurations=lambda _strategies: st.tuples(_UNITS, _SCALE_FACTORS).map(
        lambda pair: NumpyDatetime64Configuration(unit=pair[0], scale_factor=pair[1])
    ),
    fill_values=lambda _configuration, _strategies: _TICKS,
)
"""The strategy for the `numpy.datetime64` data type.

A configuration has a unit and a scale factor, the number of units in one tick.
"""

_NUMPY_TIMEDELTA64: Final = DataTypeStrategy(
    configurations=lambda _strategies: st.tuples(_UNITS, _SCALE_FACTORS).map(
        lambda pair: NumpyTimedelta64Configuration(unit=pair[0], scale_factor=pair[1])
    ),
    fill_values=lambda _configuration, _strategies: _TICKS,
)
"""The strategy for the `numpy.timedelta64` data type.

A configuration has a unit and a scale factor, the number of units in one tick.
"""


def _fixed_size(strategies: Strategies) -> st.SearchStrategy[ZarrV3MandatoryDeclarationJSON]:
    """Return a strategy for a data type declaration whose values have a fixed size.

    A struct's field types must be such data types. "Variable-length data types (e.g.
    "string") MUST NOT be used as field types"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md?plain=1#L42-L49).
    """
    return data_type_declarations(data_type_names(strategies), strategies).filter(
        lambda declaration: (
            storage_of(read(declaration, DataTypeDefinition, strategies)) != "variable_length"
        )
    )


def _struct(strategies: Strategies, *, depth: int) -> st.SearchStrategy[StructConfiguration]:
    """Return a strategy for a struct configuration.

    It has 1 to `_MAX_STRUCT_FIELDS` fields. Field names are distinct and not empty.
    Each field has a data type of fixed size. Structs are nested at most `depth` deep.

    The field types are drawn from `strategies` with the struct strategy replaced. When
    `depth` is greater than 0, the replacement draws structs one level shallower.
    Otherwise structs are not drawn, which ends the nesting. Any other definition named
    as a struct is removed too. It would otherwise claim the name in the context the
    field types are read in.
    """
    inner = {d: s for d, s in strategies.items() if d.name != STRUCT_DATA_TYPE.name}
    if depth > 0:
        inner[STRUCT_DATA_TYPE] = _structs(depth - 1)
    # The type is drawn before the name: Hypothesis draws the first of many
    # options far more often when a draw of variable length comes before it.
    member = st.tuples(
        _fixed_size(briefly(inner)), st.text(CHARACTERS, min_size=1, max_size=16)
    ).map(lambda pair: StructField(name=pair[1], data_type=pair[0]))
    members = st.lists(
        member, min_size=1, max_size=_MAX_STRUCT_FIELDS, unique_by=lambda entry: entry["name"]
    )
    return members.map(lambda entries: StructConfiguration(fields=tuple(entries)))


def _struct_fill_values(
    configuration: Mapping[str, JSONValue], strategies: Strategies
) -> st.SearchStrategy[JSONValue]:
    """Return a strategy for a struct fill value.

    The fill value is an object with one member for each field, named as the field. Each
    value is drawn by the field's data type.
    """
    members = cast("StructConfiguration", configuration)["fields"]
    return st.fixed_dictionaries(
        {
            member["name"]: fill_values_of(
                read(member["data_type"], DataTypeDefinition, strategies), strategies
            )
            for member in members
        }
    ).map(lambda value: cast("JSONValue", value))


def _structs(depth: int) -> DataTypeStrategy:
    """Return the strategy for structs that hold structs at most `depth` deep."""
    return DataTypeStrategy(
        configurations=partial(_struct, depth=depth), fill_values=_struct_fill_values
    )


DATA_TYPE_STRATEGIES: Final[Mapping[DataTypeDefinition[Any], DataTypeStrategy]] = {
    BOOL_DATA_TYPE: _fill_values_of(st.booleans()),
    **{
        definition: _fill_values_of(st.integers(low, high))
        for definition, (low, high) in INTEGER_RANGES.items()
    },
    **{
        definition: _fill_values_of(float_fill_values(width))
        for definition, width in FLOAT_WIDTHS.items()
    },
    **{
        definition: _fill_values_of(_complex_fill_values(width))
        for definition, width in COMPLEX_WIDTHS.items()
    },
    RAW_BYTES_DATA_TYPE: DataTypeStrategy(
        configurations=lambda _strategies: st.integers(1, _MAX_RAW_BYTES).map(
            lambda size: RawBytesConfiguration(bits=8 * size)
        ),
        fill_values=_raw_bytes_fill_values,
    ),
    BYTES_DATA_TYPE: _fill_values_of(_BYTES_FILL_VALUES),
    STRING_DATA_TYPE: _fill_values_of(_TEXT),
    NULL_TERMINATED_BYTES_DATA_TYPE: DataTypeStrategy(
        configurations=lambda _strategies: _LENGTH_BYTES.map(
            lambda length_bytes: NullTerminatedBytesConfiguration(length_bytes=length_bytes)
        ),
        fill_values=_base64_fill_values,
    ),
    VARIABLE_LENGTH_BYTES_DATA_TYPE: _fill_values_of(_BYTES_FILL_VALUES),
    ZARR_PYTHON_RAW_BYTES_DATA_TYPE: DataTypeStrategy(
        configurations=lambda _strategies: _LENGTH_BYTES.map(
            lambda length_bytes: ZarrPythonRawBytesConfiguration(length_bytes=length_bytes)
        ),
        fill_values=_zarr_python_raw_bytes_fill_values,
    ),
    FIXED_LENGTH_UTF32_DATA_TYPE: DataTypeStrategy(
        configurations=lambda _strategies: st.integers(1, _MAX_CODE_POINTS).map(
            lambda count: FixedLengthUtf32Configuration(length_bytes=4 * count)
        ),
        fill_values=_fixed_length_utf32_fill_values,
    ),
    NUMPY_DATETIME64_DATA_TYPE: _NUMPY_DATETIME64,
    NUMPY_TIMEDELTA64_DATA_TYPE: _NUMPY_TIMEDELTA64,
    STRUCT_DATA_TYPE: _structs(_MAX_STRUCT_DEPTH),
}
"""The strategy for each data type this package defines, keyed by its definition."""

__all__ = [
    "COMPLEX_WIDTHS",
    "DATA_TYPE_STRATEGIES",
    "FLOAT_WIDTHS",
    "INTEGER_RANGES",
    "FloatWidth",
    "float_fill_values",
    "is_zero_float",
]
