"""The v2 families with a fixed width per item, of any size: `bytes` (`S`), `str` (`U`) and `void` (`V`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from zarr_metadata._numpy import (
    base64_respelled,
    base64_spelling,
    null_padded_bytes_spelling,
)
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v2._definition import CODE_POINT_BYTES, ZarrV2DataTypeDefinition
from zarr_metadata.v2._types.data_type import ZarrV2Base64FillValue, ZarrV2ScalarConfiguration
from zarr_metadata.v2.data_type._rules import orderless_at, sized, sized_base64_rules

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata._json import ValidationProblem
    from zarr_metadata.definition._definition import Nested


def _void_fill_value_rules(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> Iterator[ValidationProblem]:
    """Check that the fill value is base64 of exactly the item's size in bytes."""
    yield from sized_base64_rules(value, configuration["itemsize"], exact=True)


def _bytes_fill_value_rules(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> Iterator[ValidationProblem]:
    """Check that the fill value is base64 of at most the item's size in bytes. NumPy pads a shorter byte string with zeros."""
    yield from sized_base64_rules(value, configuration["itemsize"], exact=False)


def _void_fill_value_default(configuration: ZarrV2ScalarConfiguration, nested: Nested) -> str:
    """Return the item's size in null bytes, in base64."""
    return base64_spelling(bytes(configuration["itemsize"]))


def _bytes_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> ZarrV2Base64FillValue:
    """Return the bytes without their trailing null bytes, in base64 again. NumPy pads a value of `S` with null bytes and reads it back without them, so `"QQ=="` and `"QQAA"` are one value. zarr-python 2 writes this spelling."""
    return None if value is None else null_padded_bytes_spelling(value)


def _void_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> ZarrV2Base64FillValue:
    """Return the bytes in base64 again, so `"QR=="` and `"QQ=="`, which decode to the same byte, are one value. zarr-python 2 writes this spelling."""
    return None if value is None else base64_respelled(value)


def _str_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: str | None
) -> str | None:
    """Return the string as NumPy holds it in an item of `U<n>`: its first `n` code points, without trailing `U+0000` code points.

    The v2 spec says nothing about a string fill value, and gives the
    dtype as a NumPy typestr
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L130-L132).
    NumPy pads a shorter string with `U+0000`, so `"a"` and `"a\\u0000"`
    are one value. NumPy cuts a longer string to `n` code points, and
    zarr-python 2 reads such a fill value without complaint, so for
    `<U2`, `"abc"` and `"ab"` are one value. This type has no rule for
    the length of a fill value, so a string that is too long is read and
    compared as the string NumPy stores. The `bytes` and `void` types in
    this module differ: each refuses a fill value of the wrong size,
    though zarr-python 2 cuts or pads one.

    A fill value of `<U0` is read as one of `<U1`. NumPy allocates a new
    array of `U0` as an array of `U1` (`np.empty(2, "<U0").dtype` is
    `<U1`). So where a chunk of a `<U0` array is not stored, zarr-python
    2 reads items of `<U1` that hold the first code point of the fill
    value.
    """
    if value is None:
        return None
    return value[: max(configuration["itemsize"], 1)].rstrip("\x00")


BYTES_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="bytes",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized(None, None),
    canonical=orderless_at(None),
    fill_value=ZarrV2Base64FillValue,
    fill_value_default=ConstantFillValue(""),
    fill_value_rules=_bytes_fill_value_rules,
    fill_value_canonical=_bytes_fill_value_canonical,
)
"""`|S<n>`: byte strings of `n` bytes. The fill value is base64 of at most `n` bytes."""

STR_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="str",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized(None, frozenset(), unit=CODE_POINT_BYTES),
    fill_value=str | None,
    fill_value_default=ConstantFillValue(""),
    fill_value_canonical=_str_fill_value_canonical,
)
"""`<U<n>`: strings of `n` code points. Each code point takes four bytes, in the written byte order. The fill value is a string. An item filled with it holds its first `n` code points. Where `n` is 0, NumPy allocates items of one code point, which hold its first code point."""

VOID_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="void",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized(None, None),
    canonical=orderless_at(None),
    fill_value=ZarrV2Base64FillValue,
    fill_value_default=_void_fill_value_default,
    fill_value_rules=_void_fill_value_rules,
    fill_value_canonical=_void_fill_value_canonical,
)
"""`|V<n>`: `n` untyped bytes. The fill value is base64 of exactly `n` bytes."""

__all__ = [
    "BYTES_DATA_TYPE_V2",
    "STR_DATA_TYPE_V2",
    "VOID_DATA_TYPE_V2",
    "ZarrV2Base64FillValue",
]
