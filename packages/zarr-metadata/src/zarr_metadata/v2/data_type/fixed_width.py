"""The v2 data type families whose items have a fixed width of any size.

The families are `bytes` (`S`), `str` (`U`) and `void` (`V`).
"""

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
    """Check that the fill value is base64 of at most the item's size in bytes.

    NumPy pads a shorter byte string with null bytes.
    """
    yield from sized_base64_rules(value, configuration["itemsize"], exact=False)


def _void_fill_value_default(configuration: ZarrV2ScalarConfiguration, nested: Nested) -> str:
    """Return base64 of as many null bytes as the item's size."""
    return base64_spelling(bytes(configuration["itemsize"]))


def _bytes_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> ZarrV2Base64FillValue:
    """Return the fill value in base64 without its trailing null bytes.

    NumPy pads a value of `S` with null bytes and reads it back without them:
    `"QQ=="` and `"QQAA"` are one value. zarr-python 2 writes this spelling.
    """
    return None if value is None else null_padded_bytes_spelling(value)


def _void_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> ZarrV2Base64FillValue:
    """Return the bytes of the fill value in base64 again.

    `"QR=="` and `"QQ=="` decode to the same byte and are one value. zarr-python 2
    writes this spelling.
    """
    return None if value is None else base64_respelled(value)


def _str_fill_value_canonical(
    configuration: ZarrV2ScalarConfiguration, nested: Nested, value: str | None
) -> str | None:
    """Return the string as NumPy holds it in an item of `U<n>`.

    The result is the first `n` code points of the fill value, without trailing
    `U+0000` code points.

    The v2 spec says nothing about a string fill value. It gives the dtype as a NumPy
    typestr
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L130-L132).
    NumPy pads a shorter string with `U+0000`: `"a"` and `"a\\u0000"` are one value.
    NumPy cuts a longer string to `n` code points, and zarr-python 2 reads such a fill
    value without complaint. For `<U2`, `"abc"` and `"ab"` are one value. This type has
    no rule for the length of a fill value. A string that is too long is read and
    compared as the string NumPy stores. The `bytes` and `void` types in this module
    differ. `bytes` refuses a fill value that is too long and `void` one of any other
    size, though zarr-python 2 cuts or pads one.

    A fill value of `<U0` is read as one of `<U1`. NumPy allocates a new array of `U0`
    as an array of `U1` (`np.empty(2, "<U0").dtype` is `<U1`). Where a chunk of a `<U0`
    array is not stored, zarr-python 2 reads items of `<U1` that hold the first code
    point of the fill value.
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
"""The definition of `|S<n>`, a byte string of `n` bytes.

Any byte order is read, and the canonical byte order is `|`. The fill value is base64
of at most `n` bytes. NumPy pads a shorter value with null bytes: `"QQ=="` and
`"QQAA"` are one fill value. The canonical fill value has no trailing null bytes. The
default fill value is the empty string.
"""

STR_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="str",
    configuration=ZarrV2ScalarConfiguration,
    rules=sized(None, frozenset(), unit=CODE_POINT_BYTES),
    fill_value=str | None,
    fill_value_default=ConstantFillValue(""),
    fill_value_canonical=_str_fill_value_canonical,
)
"""The definition of `<U<n>` and `>U<n>`, a string of `n` code points.

Each code point takes four bytes, in the written byte order. A byte order of `<` or
`>` is required, and `|` is refused. The fill value is a string. It is read as its
first `n` code points. When `n` is 0 it is read as its first code point, because
NumPy allocates `U0` as `U1`. The default fill value is the empty string.
"""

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
"""The definition of `|V<n>`, `n` untyped bytes.

Any byte order is read, and the canonical byte order is `|`. The fill value is base64
of exactly `n` bytes. The default fill value is `n` null bytes.
"""

__all__ = [
    "BYTES_DATA_TYPE_V2",
    "STR_DATA_TYPE_V2",
    "VOID_DATA_TYPE_V2",
    "ZarrV2Base64FillValue",
]
