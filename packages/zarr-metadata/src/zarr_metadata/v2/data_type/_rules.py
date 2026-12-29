"""Rules that several v2 data type families share.

The rules cover the sizes and byte orders a family allows, the unit of a time type,
and a base64 fill value of the item's size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from zarr_metadata._json import ValidationProblem
from zarr_metadata._numpy import NUMPY_TIME_UNITS, base64_decoded, base64_problems

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata.definition._definition import Nested
    from zarr_metadata.v2._types.data_type import (
        ZarrV2Base64FillValue,
        ZarrV2ScalarConfiguration,
        ZarrV2TimeConfiguration,
    )


@dataclass(frozen=True, slots=True)
class _Sized:
    """The rules of a family whose types are `sizes` bytes wide.

    It is a dataclass and not a closure, to let a context that holds it be pickled.
    """

    sizes: tuple[int, ...] | None
    orderless: frozenset[int] | None
    unit: int

    def __call__(
        self, configuration: ZarrV2ScalarConfiguration, nested: Nested
    ) -> Iterator[ValidationProblem]:
        size = configuration["itemsize"]
        if self.sizes is not None and size not in self.sizes:
            yield ValidationProblem(
                ("itemsize",),
                f"expected a size of {', '.join(map(str, self.sizes))} bytes, got {size}",
                "invalid_value",
            )
            return
        if (
            configuration["byteorder"] == "|"
            and self.orderless is not None
            and size not in self.orderless
        ):
            yield ValidationProblem(
                ("byteorder",),
                f"expected a byte order '<' or '>' for a type of {size * self.unit} bytes, got '|'",
                "invalid_value",
            )


def sized(
    sizes: tuple[int, ...] | None, orderless: frozenset[int] | None, *, unit: int = 1
) -> _Sized:
    """Return the rules of a family whose types are `sizes` bytes wide.

    Parameters
    ----------
    sizes : tuple of int or None
        The sizes the family allows. None allows any size.
    orderless : frozenset of int or None
        The sizes at which the type has no byte order, which NumPy writes as `|`. None
        means every size. At any other size the typestr must state its byte order, `<`
        or `>`. An integer has no byte order at one byte, bytes and void at every size,
        and a float at no size.
    unit : int, optional
        The number of bytes that one unit of the size takes. Defaults to 1. It is 4 for
        `U`, whose size counts code points.

    Returns
    -------
    _Sized
        The rules. They yield a problem for a size that is not in `sizes`, and for a
        byte order of `|` at a size that is not in `orderless`.
    """
    return _Sized(sizes, orderless, unit)


@dataclass(frozen=True, slots=True)
class _OrderlessAt:
    """The canonical spelling for a family with no byte order at `sizes` bytes."""

    sizes: frozenset[int] | None

    def __call__(self, configuration: ZarrV2ScalarConfiguration) -> ZarrV2ScalarConfiguration:
        orderless = self.sizes is None or configuration["itemsize"] in self.sizes
        if orderless and configuration["byteorder"] != "|":
            return {**configuration, "byteorder": "|"}
        return configuration


def orderless_at(sizes: frozenset[int] | None) -> _OrderlessAt:
    """Return the canonical spelling for a family with no byte order at `sizes` bytes.

    Parameters
    ----------
    sizes : frozenset of int or None
        The sizes at which the type has no byte order. None means every size.

    Returns
    -------
    _OrderlessAt
        A `canonical` that writes the byte order as `|` at those sizes. NumPy writes it
        the same way. Any other configuration is returned unchanged.
    """
    return _OrderlessAt(sizes)


@dataclass(frozen=True, slots=True)
class _TimeRules:
    """The rules that `time_rules` returns.

    It is a dataclass and not a closure, to let a context that holds it be pickled.
    """

    code: Literal["M", "m"]
    unit_required: bool

    def __call__(
        self, configuration: ZarrV2TimeConfiguration, nested: Nested
    ) -> Iterator[ValidationProblem]:
        size = configuration["itemsize"]
        if size != 8:
            yield ValidationProblem(
                ("itemsize",), f"expected a size of 8 bytes, got {size}", "invalid_value"
            )
            return
        if configuration["byteorder"] == "|":
            yield ValidationProblem(
                ("byteorder",),
                "expected a byte order '<' or '>' for a type of 8 bytes, got '|'",
                "invalid_value",
            )
        if "unit" not in configuration:
            if self.unit_required:
                yield ValidationProblem(
                    ("unit",),
                    f"expected a time unit in brackets, '<{self.code}8[ns]': the v2 spec "
                    "requires one",
                    "missing_key",
                )
            return
        if configuration["unit"] not in NUMPY_TIME_UNITS:
            yield ValidationProblem(
                ("unit",),
                f"expected a NumPy time unit -- {', '.join(NUMPY_TIME_UNITS)} -- got {configuration['unit']!r}",
                "invalid_value",
            )


def time_rules(code: Literal["M", "m"], *, unit_required: bool = True) -> _TimeRules:
    """Return the rules of the time family whose type code is `code`.

    A time type is eight bytes wide, with a byte order of `<` or `>` and a NumPy time
    unit in brackets.

    Parameters
    ----------
    code : {"M", "m"}
        The type code of the family.
    unit_required : bool, optional
        Whether the typestr must state a unit. Defaults to True. The v2 spec requires
        the unit of an array's dtype
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L147-L150).
        With False, the unit may be omitted, as in `<M8`. numcodecs writes a codec's
        dtype parameter that way for a NumPy time type without a unit.

    Returns
    -------
    _TimeRules
        The rules.
    """
    return _TimeRules(code, unit_required)


def sized_base64_rules(
    value: ZarrV2Base64FillValue, size: int | None, *, exact: bool
) -> Iterator[ValidationProblem]:
    """Check that a fill value is standard-alphabet base64 of the item's size.

    Parameters
    ----------
    value : str or None
        The fill value. Null passes.
    size : int or None
        The item's size in bytes. None means the size is unknown, and any size passes.
    exact : bool
        If True, the value must decode to exactly `size` bytes. If False, it may decode
        to at most `size` bytes.

    Yields
    ------
    ValidationProblem
        A problem if `value` is not base64, or decodes to a number of bytes that `size`
        does not allow.
    """
    if value is None:
        return
    held = base64_decoded(value)
    if held is None:
        yield from base64_problems(value)
        return
    if size is None:
        return
    if (len(held) != size) if exact else (len(held) > size):
        bound = "" if exact else "at most "
        yield ValidationProblem(
            (),
            f"expected base64 of {bound}{size} bytes, the item's size, got {len(held)} bytes",
            "invalid_value",
        )


__all__ = ["orderless_at", "sized", "sized_base64_rules", "time_rules"]
