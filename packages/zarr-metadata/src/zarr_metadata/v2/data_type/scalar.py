"""The v2 scalar families: `bool`, `int`, `uint`, `float` and `complex`. Each definition is filed under its family and is read for every typestr of the family."""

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
    """The rule that an integer fill value lies in the range of the type's size."""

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
    """The rule for a float fill value: a number that is not finite is written by its name, as the v2 spec spells it."""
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
    """The rule for a complex fill value: each component is checked at its index as a float fill value is."""
    if value is None:
        return
    for index, part in enumerate(value):
        for found in _float_fill_value_rules(configuration, nested, part):
            yield dataclasses.replace(found, loc=(index, *found.loc))


def _float_named(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2FloatFillValue
) -> ZarrV2FloatSpecial | UNSET:
    """Return `value`, a float fill value, written by the name the v2 spec gives it when it is a number that is not finite. `UNSET` for any other value."""
    name = _named(value)
    return UNSET if name is None else name


def _complex_named(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2ComplexFillValue
) -> ZarrV2ComplexFillValue | UNSET:
    """Return `value`, a complex fill value, with each component that is a number that is not finite written by its name. `UNSET` when it has no such component."""
    if value is None:
        return UNSET
    real, imag = value
    real_name, imag_name = _named(real), _named(imag)
    if real_name is None and imag_name is None:
        return UNSET
    return (real if real_name is None else real_name, imag if imag_name is None else imag_name)


def _named(value: ZarrV2FloatFillValue) -> ZarrV2FloatSpecial | None:
    """The name the v2 spec gives `value` when it is a number that is not finite; None for any other value.

    The names are `"NaN"`, `"Infinity"` and `"-Infinity"`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L178-L190).
    An integer is finite, and may be too large to convert to a float.
    """
    if not isinstance(value, float) or math.isfinite(value):
        return None
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _float_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2FloatFillValue
) -> ZarrV2FloatFillValue:
    """Return the canonical spelling of a float fill value. An integer written for a float becomes the float, so `0` and `0.0` are one value. A number past the largest float of the dtype's width becomes the infinity of its sign. This matches how the v3 float types read a number and how NumPy stores it."""
    return None if value is None else _held_in(value, configuration["itemsize"])


def _held_in(value: ZarrV2ComplexComponent, itemsize: int) -> ZarrV2ComplexComponent:
    """Return `value` as a float of `itemsize` bytes holds it: the value as a float, or the infinity of its sign if it is past the largest such float. If no float has that width, the value is kept."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    try:
        held = float(value)
        narrowed = held
        if itemsize in _FLOAT_CODES:
            # `struct` raises for a float16 past the largest value, and packs
            # a float32 past the largest value as an infinity.
            code = _FLOAT_CODES[itemsize]
            (narrowed,) = struct.unpack(code, struct.pack(code, held))
    except OverflowError:
        return "-Infinity" if value < 0 else "Infinity"
    if math.isinf(narrowed):
        return "-Infinity" if value < 0 else "Infinity"
    return held


_FLOAT_CODES: Final[Mapping[int, str]] = {2: "e", 4: "f", 8: "d"}
"""The `struct` code for the float of each size in bytes. Packing with it detects a value past the largest float."""


def _complex_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2ComplexFillValue
) -> ZarrV2ComplexFillValue:
    """Return each component in the canonical spelling of its float type."""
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
"""`|b1`: one byte, true or false."""

INT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="int",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((1, 2, 4, 8), _ONE_BYTE),
    canonical=orderless_at(_ONE_BYTE),
    fill_value=int | None,
    fill_value_default=ConstantFillValue(0),
    fill_value_rules=_InRange(True),
)
"""`i1` to `i8`: signed integers. The fill value must be in the type's range."""

UINT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="uint",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized((1, 2, 4, 8), _ONE_BYTE),
    canonical=orderless_at(_ONE_BYTE),
    fill_value=int | None,
    fill_value_default=ConstantFillValue(0),
    fill_value_rules=_InRange(False),
)
"""`u1` to `u8`: unsigned integers. The fill value must be in the type's range."""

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
"""`f2`, `f4`, `f8`: IEEE 754 floats. The fill value is a number or a named non-finite value."""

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
"""`c8`, `c16`: complex floats. The fill value is `[real, imag]`."""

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
