"""The v2 scalar data type families.

The families are `bool` (`b`), `int` (`i`), `uint` (`u`), `float` (`f`) and `complex`
(`c`). One definition covers every typestr with its type code.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v2._definition import ZarrV2DataTypeDefinition
from zarr_metadata.v2._types.data_type import (
    ZarrV2ByteOrder,
    ZarrV2ComplexComponent,
    ZarrV2ComplexFillValue,
    ZarrV2FloatFillValue,
    ZarrV2FloatSpecial,
    ZarrV2ScalarConfiguration,
)
from zarr_metadata.v2.data_type._rules import orderless_at, sized

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from zarr_metadata.definition._definition import Nested


_ONE_BYTE: Final = frozenset({1})


@dataclass(frozen=True, slots=True)
class _InRange:
    """The rule that an integer fill value lies in the range of the type's size.

    `signed` selects the range of a signed or an unsigned integer. Null passes.
    """

    signed: bool

    def __call__(
        self, configuration: ZarrV2ScalarConfiguration, nested: Nested, value: int | None
    ) -> Iterator[ValidationProblem]:
        if value is None:
            return
        bits = 8 * configuration["itemsize"]
        if self.signed:
            low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        else:
            low, high = 0, 2**bits - 1
        if not low <= value <= high:
            yield ValidationProblem(
                (), f"expected an integer in [{low}, {high}], got {value}", "invalid_value"
            )


def _float_fill_value_rules(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2FloatFillValue
) -> Iterator[ValidationProblem]:
    """Check that a float fill value that is not finite is written by its name.

    The v2 spec names each non-finite value. A non-finite number is a problem.
    """
    name = _float_named(configuration, nested, value)
    if name is not UNSET:
        yield ValidationProblem(
            (),
            f"expected a non-finite value written by its name, {name!r}, got the number {name}",
            "invalid_value",
        )


def _complex_fill_value_rules(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2ComplexFillValue
) -> Iterator[ValidationProblem]:
    """Check each component of a complex fill value as a float fill value.

    A problem is located under the index of its component.
    """
    if value is None:
        return
    for index, part in enumerate(value):
        for found in _float_fill_value_rules(configuration, nested, part):
            yield dataclasses.replace(found, loc=(index, *found.loc))


def _float_named(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2FloatFillValue
) -> ZarrV2FloatSpecial | UNSET:
    """Return a non-finite float fill value written by the name the v2 spec gives it.

    Returns
    -------
    str or UNSET
        The name when `value` is a number that is not finite. `UNSET` for any other
        value.
    """
    name = _named(value)
    return UNSET if name is None else name


def _complex_named(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2ComplexFillValue
) -> ZarrV2ComplexFillValue | UNSET:
    """Return a complex fill value with each non-finite component written by its name.

    Returns
    -------
    tuple or UNSET
        The pair, with each component that is a non-finite number replaced by its name.
        `UNSET` when the pair has no such component, or `value` is null.
    """
    if value is None:
        return UNSET
    real, imag = value
    real_name, imag_name = _named(real), _named(imag)
    if real_name is None and imag_name is None:
        return UNSET
    return (real if real_name is None else real_name, imag if imag_name is None else imag_name)


def _named(value: ZarrV2FloatFillValue) -> ZarrV2FloatSpecial | None:
    """Return the name the v2 spec gives a number that is not finite.

    The names are `"NaN"`, `"Infinity"` and `"-Infinity"`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L178-L190).
    An integer is finite, and may be too large to convert to a float.

    Returns
    -------
    str or None
        The name, or None when `value` is anything but a non-finite float.
    """
    if not isinstance(value, float) or math.isfinite(value):
        return None
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _float_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2FloatFillValue
) -> ZarrV2FloatFillValue:
    """Return the canonical spelling of a float fill value.

    The canonical spelling is the number as a float of the dtype's width holds it. The
    v2 spec gives the dtype as a NumPy typestr
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L130-L132),
    and NumPy casts a float64 to the dtype. `0` and `0.0` are one value. For `<f4`,
    `0.1` and `0.10000000149011612` are one value. A float64 that rounds past the
    largest float of the dtype's width is the infinity of its sign.

    zarr-python 2 writes this spelling: the value held, as a float64. For the `<f4`
    nearest `0.1` it is `0.10000000149011612`. The v3 float types of this package write
    the shortest number that reads as the value instead.

    An integer past the largest float64 is also read as the infinity of its sign. NumPy
    raises for such an integer, and zarr-python 2 does not read the document. The
    package does not follow NumPy here.
    """
    return None if value is None else _held_in(value, configuration["itemsize"])


def _held_in(value: ZarrV2ComplexComponent, itemsize: int) -> ZarrV2ComplexComponent:
    """Return `value` as a float of `itemsize` bytes holds it.

    The result is the nearest value of that float. If `value` rounds past the largest
    such float, the result is the name of the infinity of its sign. If no float has
    that width, the value is kept as a float64. A value that is not a number is
    returned unchanged.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    try:
        held = float(value)
        narrowed = held
        if itemsize in _FLOAT_CODES:
            # For a value that rounds past the largest float of the size,
            # `struct` raises for a float16. For a float32 it raises on some
            # Python versions and packs an infinity on others.
            code = _FLOAT_CODES[itemsize]
            (narrowed,) = struct.unpack(code, struct.pack(code, held))
    except OverflowError:
        return "-Infinity" if value < 0 else "Infinity"
    if math.isinf(narrowed):
        return "-Infinity" if value < 0 else "Infinity"
    return narrowed


_FLOAT_CODES: Final[Mapping[int, str]] = {2: "e", 4: "f", 8: "d"}
"""The `struct` code for the float of each size in bytes.

Packing with a code rounds a number to the float of that size, and detects a value
past the largest float.
"""


def _complex_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2ComplexFillValue
) -> ZarrV2ComplexFillValue:
    """Return each component in the canonical spelling of its float type.

    Each component is a float of half the item's size. The two components are compared
    as NumPy stores a complex number. zarr-python 2 computes a complex fill value as
    `real + 1j * imag`. That sum turns a negative zero in the imaginary part into zero,
    and gives a NaN real part when the imaginary part is not finite. The package does
    not copy that arithmetic. zarr-python 2 reads `[0.0, -0.0]` and `[0.0, 0.0]` as one
    value, and the package tells them apart.
    """
    if value is None:
        return None
    real, imag = value
    width = configuration["itemsize"] // 2
    return (
        _held_in(real, width),
        _held_in(imag, width),
    )


BOOL_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="bool",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((1,), None),
    canonical=orderless_at(None),
    fill_value=bool | None,
    fill_value_default=ConstantFillValue(False),
)
"""The definition of `|b1`, one byte that is true or false.

`<b1` and `>b1` are also read, and the canonical form is `|b1`. The fill value is
true or false. The default fill value is false.
"""

INT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="int",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((1, 2, 4, 8), _ONE_BYTE),
    canonical=orderless_at(_ONE_BYTE),
    fill_value=int | None,
    fill_value_default=ConstantFillValue(0),
    fill_value_rules=_InRange(True),
)
"""The definition of `i1`, `i2`, `i4` and `i8`, the signed integers.

A byte order of `<` or `>` is required above one byte. The canonical form of a
one-byte type is `|i1`. The fill value must be in the type's range. The default fill
value is 0.
"""

UINT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="uint",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((1, 2, 4, 8), _ONE_BYTE),
    canonical=orderless_at(_ONE_BYTE),
    fill_value=int | None,
    fill_value_default=ConstantFillValue(0),
    fill_value_rules=_InRange(False),
)
"""The definition of `u1`, `u2`, `u4` and `u8`, the unsigned integers.

A byte order of `<` or `>` is required above one byte. The canonical form of a
one-byte type is `|u1`. The fill value must be in the type's range. The default fill
value is 0.
"""

FLOAT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="float",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((2, 4, 8), frozenset()),
    fill_value=ZarrV2FloatFillValue,
    fill_value_rules=_float_fill_value_rules,
    fill_value_default=ConstantFillValue(0.0),
    fill_value_canonical=_float_canonical,
    fill_value_named=_float_named,
)
"""The definition of `f2`, `f4` and `f8`, the IEEE 754 floats.

A byte order of `<` or `>` is required. The fill value is a number, or one of the
names `"NaN"`, `"Infinity"` and `"-Infinity"`. A non-finite number is refused in
favor of its name. The canonical fill value is the number rounded to the float of
the type's size. A number that rounds past the largest such float becomes
`"Infinity"` or `"-Infinity"`. The default fill value is 0.0.
"""

COMPLEX_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="complex",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((8, 16), frozenset()),
    fill_value=ZarrV2ComplexFillValue,
    fill_value_rules=_complex_fill_value_rules,
    fill_value_default=ConstantFillValue((0.0, 0.0)),
    fill_value_canonical=_complex_canonical,
    fill_value_named=_complex_named,
)
"""The definition of `c8` and `c16`, the complex floats.

A byte order of `<` or `>` is required. The fill value is `[real, imag]`, the form
zarr-python 2 writes. Each part is a float fill value: a number, or the name of a
non-finite value. The canonical fill value rounds each part to the float of half the
item's size. The default fill value is `[0.0, 0.0]`.
"""

__all__ = [
    "BOOL_DATA_TYPE_V2",
    "COMPLEX_DATA_TYPE_V2",
    "FLOAT_DATA_TYPE_V2",
    "INT_DATA_TYPE_V2",
    "UINT_DATA_TYPE_V2",
    "ZarrV2ByteOrder",
    "ZarrV2ComplexComponent",
    "ZarrV2ComplexFillValue",
    "ZarrV2FloatFillValue",
    "ZarrV2FloatSpecial",
    "ZarrV2ScalarConfiguration",
]
