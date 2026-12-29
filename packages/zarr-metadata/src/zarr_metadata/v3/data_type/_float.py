"""Fill value rules shared by the floating-point types and the complex types.

A float fill value is one of:

- a JSON number, which a reader rounds to the nearest value the type represents
- one of `"NaN"`, `"Infinity"` and `"-Infinity"`
- `"0x"` followed by the hex digits of the value's bytes read as an unsigned integer,
  with as many bytes as the type has

The spec lists these forms at
https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L63-L79.

A complex fill value is a pair of such components. The real part comes first, then the
imaginary part
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L88-L91).
"""

import dataclasses
import math
import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Final, Literal

from zarr_metadata._common import EmptyConfiguration, JSONValue
from zarr_metadata._json import ValidationProblem, choices, shown
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import Nested
from zarr_metadata.v3._types.data_type import FLOAT_SPECIAL_FILL_VALUES, FloatSpecialFillValue


def float_fill_value_rules(
    name: str, hex_form: Callable[[str], str]
) -> Callable[[EmptyConfiguration, Nested, float | str], Iterator[ValidationProblem]]:
    """Return the fill value rules of a floating-point type.

    A finite number may have any value, because a reader rounds it. A number that is not
    finite is a problem. Python's `json` module reads the tokens `NaN`, `Infinity` and
    `-Infinity` as such numbers. The spec writes each by its name.
    `float_fill_value_named` returns that name. A string must be one of the named values
    or a hex string of the type's own width.

    Parameters
    ----------
    name : str
        The name of the data type, used in problem messages.
    hex_form : callable
        A function that takes a string and raises `ValueError` when the string is not a
        hex string of the type, such as `hex_float32`.

    Returns
    -------
    callable
        The rules, to pass as a data type's `fill_value_rules`. Called with the
        configuration, the nested declarations and the fill value, they yield one
        `ValidationProblem` for each rule the fill value breaks.
    """
    return _FloatFillValue(name, hex_form)


@dataclass(frozen=True, slots=True)
class _FloatFillValue:
    """The fill value rules of one floating-point type.

    An instance compares by value. A definition that holds one stays equal to itself
    after a pickle or a deep copy. A closure would not give that.
    """

    name: str
    hex_form: Callable[[str], str]

    def __call__(
        self, configuration: EmptyConfiguration, nested: Nested, value: float | str
    ) -> Iterator[ValidationProblem]:
        if not isinstance(value, str):
            name = float_fill_value_named(configuration, nested, value)
            if name is not UNSET:
                yield ValidationProblem(
                    (),
                    f"expected a non-finite value written by its name, {name!r}, "
                    f"got the number {name}",
                    "invalid_value",
                )
            return
        if value in FLOAT_SPECIAL_FILL_VALUES:
            return
        try:
            self.hex_form(value)
        except ValueError:
            yield ValidationProblem(
                (),
                f"expected a number, {choices(FLOAT_SPECIAL_FILL_VALUES)}, or a "
                f"{self.name} hex string, got {shown(value)}",
                "invalid_value",
            )


def float_fill_value_named(
    configuration: EmptyConfiguration, nested: Nested, value: float | str
) -> FloatSpecialFillValue | UNSET:
    """Return the spec's name for a float fill value that is a non-finite number.

    Parameters
    ----------
    configuration : EmptyConfiguration
        Not used.
    nested : Nested
        Not used.
    value : float or str
        A float fill value.

    Returns
    -------
    "NaN", "Infinity", "-Infinity" or UNSET
        The name of `value` when it is a number that is not finite. `UNSET` for a finite
        number and for a string.
    """
    name = None if isinstance(value, str) else _named(value)
    return UNSET if name is None else name


def _named(value: float) -> FloatSpecialFillValue | None:
    """Return the spec's name for the number `value`, or None when it is finite."""
    if not isinstance(value, float) or math.isfinite(value):
        # An integer is finite, and may be too large to convert to a float.
        return None
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


FloatWidth = Literal[16, 32, 64]
"""The widths, in bits, of the IEEE 754 binary formats the float types store."""

_FORMATS: Final[dict[FloatWidth, tuple[str, int]]] = {16: ("e", 10), 32: ("f", 23), 64: ("d", 52)}
"""The `struct` format character and the number of fraction bits of each width."""


def float_fill_value_canonical(
    width: FloatWidth,
) -> Callable[[EmptyConfiguration, Nested, float | str], float | str]:
    """Return the function that gives a float fill value its canonical spelling.

    A fill value spells a value of the type. `float_bits` reads that value. Its
    canonical spelling is:

    - the name, for an infinity and for the NaN that the spec names `"NaN"`
    - the hex string of its bits in lower case, for any other NaN
    - the shortest number that rounds to the value, for any other value. If several
      numbers are equally short, it is the nearest of them.

    NumPy and `repr` spell a value the same way, for example `0.1` for the `float32`
    nearest `0.1`. `-0.0` is a separate value with its own spelling.

    Parameters
    ----------
    width : {16, 32, 64}
        The width of the type in bits.

    Returns
    -------
    callable
        A function to pass as a data type's `fill_value_canonical`. Called with the
        configuration, the nested declarations and the fill value, it returns the
        canonical spelling.
    """
    return _FloatCanonical(width)


@dataclass(frozen=True, slots=True)
class _FloatCanonical:
    """The canonical spelling of the fill values of one floating-point type.

    An instance compares by value, for the reason `_FloatFillValue` gives.
    """

    width: FloatWidth

    def __call__(
        self, configuration: EmptyConfiguration, nested: Nested, value: float | str
    ) -> float | str:
        return _spelled(float_bits(value, self.width), self.width)


def float_bits(value: float | str, width: FloatWidth) -> int:
    """Return the bits of the value that a float fill value spells.

    A number is read as a float64, the way a JSON parser reads it. An integer with more
    digits than a float64 holds is rounded to a float64. The float64 is then rounded to
    the nearest value the type represents, with ties to even. A float64 past the largest
    value of the type becomes an infinity.

    Other readers do the same. zarrs reads a number with `as_f64` then `as f32`
    (https://github.com/zarrs/zarrs/blob/8d68f8522b382d050b768f84bce64c2935de4523/zarrs_metadata/src/v3/array/fill_value.rs#L160).
    tensorstore reads one with `static_cast<T>` of `get<double>()`
    (https://github.com/google/tensorstore/blob/692d2798c51a76d2eed0b4aee85cad5fd4be950a/tensorstore/driver/zarr3/metadata.cc#L165).
    NumPy casts a float64 this way.

    An integer and a number with a fraction therefore spell the same value if they read
    as the same float64. An integer past 2**53 whose float64 lies halfway between two
    values of the type reads as the even value. For float32, 2**60 + 2**36 + 1 reads as
    2**60, the value those readers store. It does not read as the value nearest the
    integer itself.

    Parameters
    ----------
    value : float or str
        A float fill value that the fill value rules allow: a number, a named value or a
        hex string.
    width : {16, 32, 64}
        The width of the type in bits.

    Returns
    -------
    int
        The bits of the value, as an unsigned integer of `width` bits.
    """
    code, fraction = _FORMATS[width]
    exponent = width - 1 - fraction
    infinity = ((1 << exponent) - 1) << fraction
    sign = 1 << (width - 1)
    if isinstance(value, str):
        named = {
            "NaN": infinity | (1 << (fraction - 1)),
            "Infinity": infinity,
            "-Infinity": sign | infinity,
        }
        return named[value] if value in named else int(value, 16)
    try:
        held = float(value)
    except OverflowError:
        # An integer past the largest float64 reads as an infinity.
        return (sign if value < 0 else 0) | infinity
    try:
        return int.from_bytes(struct.pack(f">{code}", held), "big")
    except OverflowError:
        # `struct` raises for a float64 that rounds past the type's largest value.
        return (sign if held < 0 else 0) | infinity


def _spelled(bits: int, width: FloatWidth) -> float | str:
    """Return the canonical spelling of the `width`-bit value whose bits are `bits`."""
    code, fraction = _FORMATS[width]
    exponent = width - 1 - fraction
    infinity = ((1 << exponent) - 1) << fraction
    sign = 1 << (width - 1)
    if bits & infinity == infinity:
        if bits & ((1 << fraction) - 1) == 0:
            return "-Infinity" if bits & sign else "Infinity"
        if bits == infinity | (1 << (fraction - 1)):
            return "NaN"
        return f"0x{bits:0{width // 4}x}"
    value: float = struct.unpack(f">{code}", bits.to_bytes(width // 8, "big"))[0]
    if width == 64 or value == 0:
        # `repr` already writes the shortest spelling of a float64. A zero
        # of either sign is also already its shortest spelling.
        return value
    return _shortest(value, bits, width)


def _shortest(value: float, bits: int, width: FloatWidth) -> float:
    """Return the shortest number that rounds to `value`.

    Among numbers with the fewest significant digits, the nearest one is returned. For
    each number of digits, the nearest number is tried first, then the next number on
    the other side of `value`. At a power of two, the numbers that round to `value`
    reach twice as far above it as below it. The nearest number can therefore miss when
    the next one does not.

    Parameters
    ----------
    value : float
        A value of the type.
    bits : int
        The bits of `value` in the type.
    width : {16, 32, 64}
        The width of the type in bits.

    Returns
    -------
    float
        The shortest number. `value` itself if no number of up to 17 significant digits
        rounds to it.
    """
    exact = Decimal(value)
    for digits in range(1, 18):
        with localcontext() as context:
            context.prec = digits
            context.rounding = ROUND_HALF_EVEN
            nearest = +exact
        step = Decimal((0, (1,), nearest.adjusted() - digits + 1))
        beyond = nearest + step if nearest < exact else nearest - step
        for candidate in (nearest, beyond):
            if float_bits(float(candidate), width) == bits:
                return float(candidate)
    # Seventeen significant digits are enough to distinguish every float64.
    return value


def complex_fill_value_rules(
    component: Callable[[EmptyConfiguration, Nested, float | str], Iterable[ValidationProblem]],
) -> Callable[
    [EmptyConfiguration, Nested, tuple[float | str, float | str]], Iterator[ValidationProblem]
]:
    """Return the fill value rules of a complex type.

    Parameters
    ----------
    component : callable
        The fill value rules of the component's float type.

    Returns
    -------
    callable
        The rules, to pass as a data type's `fill_value_rules`. They check each
        component with `component`, and locate each problem at the index of its
        component.
    """
    return _ComplexFillValue(component)


@dataclass(frozen=True, slots=True)
class _ComplexFillValue:
    """The fill value rules of one complex type.

    Each component is checked at its index. An instance compares by value, for the
    reason `_FloatFillValue` gives.
    """

    component: Callable[[EmptyConfiguration, Nested, float | str], Iterable[ValidationProblem]]

    def __call__(
        self,
        configuration: EmptyConfiguration,
        nested: Nested,
        value: tuple[float | str, float | str],
    ) -> Iterator[ValidationProblem]:
        for index, part in enumerate(value):
            for found in self.component(configuration, nested, part):
                yield dataclasses.replace(found, loc=(index, *found.loc))


def complex_fill_value_canonical(
    component: Callable[[EmptyConfiguration, Nested, float | str], JSONValue],
) -> Callable[[EmptyConfiguration, Nested, tuple[float | str, float | str]], JSONValue]:
    """Return the function that gives a complex fill value its canonical spelling.

    Parameters
    ----------
    component : callable
        The canonical spelling of the component's float type, a data type's
        `fill_value_canonical`.

    Returns
    -------
    callable
        A function to pass as a data type's `fill_value_canonical`. It returns a tuple
        of the two components, each spelled by `component`.
    """
    return _ComplexCanonical(component)


@dataclass(frozen=True, slots=True)
class _ComplexCanonical:
    """The canonical spelling of the fill values of one complex type.

    An instance compares by value, for the reason `_FloatFillValue` gives.
    """

    component: Callable[[EmptyConfiguration, Nested, float | str], JSONValue]

    def __call__(
        self,
        configuration: EmptyConfiguration,
        nested: Nested,
        value: tuple[float | str, float | str],
    ) -> JSONValue:
        return tuple(self.component(configuration, nested, part) for part in value)


def complex_fill_value_named(
    configuration: EmptyConfiguration, nested: Nested, value: tuple[float | str, float | str]
) -> tuple[float | str, float | str] | UNSET:
    """Return a complex fill value with each non-finite number written by its name.

    Parameters
    ----------
    configuration : EmptyConfiguration
        Not used.
    nested : Nested
        Not used.
    value : tuple of two float or str
        A complex fill value: the real part, then the imaginary part.

    Returns
    -------
    tuple of two float or str, or UNSET
        `value` with each component that is a non-finite number replaced by the name
        `float_fill_value_named` gives it. `UNSET` when no component is such a number.
    """
    real, imag = value
    real_name = float_fill_value_named(configuration, nested, real)
    imag_name = float_fill_value_named(configuration, nested, imag)
    if real_name is UNSET and imag_name is UNSET:
        return UNSET
    return (real if real_name is UNSET else real_name, imag if imag_name is UNSET else imag_name)


__all__ = [
    "FloatWidth",
    "complex_fill_value_canonical",
    "complex_fill_value_named",
    "complex_fill_value_rules",
    "float_bits",
    "float_fill_value_canonical",
    "float_fill_value_named",
    "float_fill_value_rules",
]
