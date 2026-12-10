"""What NumPy and base64 fix for both Zarr formats: numpy time units, ticks and `NaT`, base64 byte strings, and the padding of a byte string.

Each Zarr format has its own spec, and each definition states its own
rules and cites its own spec. This module holds what both formats take
from NumPy or from base64: which strings are base64 and which bytes they
hold, that NumPy reads `μs` and `us` as one unit, that NumPy stores
not-a-time as the smallest int64, and that NumPy pads a byte string with
null bytes. Which values a format accepts is in the format's own
definition, as is the reason that the format follows NumPy.
"""

import base64
import re
from collections.abc import Iterator, Mapping
from typing import Annotated, Final, Literal, NewType, TypeVar, cast

from annotated_types import Interval

from zarr_metadata._json import ValidationProblem, shown

NUMPY_TIME_UNITS: Final = (
    "Y",
    "M",
    "W",
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us",
    "μs",
    "ns",
    "ps",
    "fs",
    "as",
    "generic",
)
"""The units NumPy accepts for a datetime64 or timedelta64 (https://numpy.org/doc/stable/reference/arrays.datetime.html#datetime-units), and `"generic"`, NumPy's unit-less unit, which NumPy parses in brackets (`<M8[generic]`) though its own `dtype.str` omits it. The v2 spec's unit table does not list `generic`, but zarr-python writes it (zarr-developers/zarr-python#4580)."""

NUMPY_TIME_MAX_SCALE_FACTOR: Final = 2**31 - 1
"""The largest `scale_factor` that numpy stores, because the field is a signed int32."""

NumpyTimeScaleFactor = Annotated[int, Interval(ge=1, le=NUMPY_TIME_MAX_SCALE_FACTOR)]
"""The number of units in one tick: a positive int32."""

NumpyTimeTicks = Annotated[int, Interval(ge=-(2**63), le=2**63 - 1)]
"""A count of ticks, as a fill value writes it: a signed 64-bit integer.

https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md?plain=1#L109-L112
"""

NOT_A_TIME_TICKS: Final = -(2**63)
"""The tick count that stores `NaT`. A fill value may write this count for `NaT`.

"`"fill_value": "NaT"` and `"fill_value": -9223372036854775808` should
be treated as equivalent representations of the same scalar value"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md?plain=1#L114-L116).
The `numpy.timedelta64` spec says the same
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md?plain=1#L117-L119).
"""


_TimeConfiguration = TypeVar("_TimeConfiguration", bound=Mapping[str, object])


def numpy_time_canonical(configuration: _TimeConfiguration) -> _TimeConfiguration:
    """Return the configuration of a numpy time type with the unit `μs` written as `us`, as NumPy writes it.

    NumPy reads both as microseconds: `np.dtype("<M8[μs]") ==
    np.dtype("<M8[us]")`, and the `str` of both is `<M8[us]`
    (https://numpy.org/doc/stable/reference/arrays.datetime.html#datetime-units).
    Each format's definition says why it follows NumPy here.
    """
    if configuration.get("unit") != "μs":
        return configuration
    return cast("_TimeConfiguration", {**configuration, "unit": "us"})


def numpy_time_fill_value_canonical(
    configuration: object, nested: object, value: NumpyTimeTicks | Literal["NaT"]
) -> NumpyTimeTicks | Literal["NaT"]:
    """Return the canonical spelling of a numpy time fill value: `"NaT"` for `NaT` however it is written, and any other count of ticks as written."""
    return "NaT" if value in ("NaT", NOT_A_TIME_TICKS) else value


Base64Bytes = NewType("Base64Bytes", str)
"""A standard-alphabet base64-encoded byte sequence."""

_BASE64_RE: Final = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")


def base64_bytes(value: str) -> Base64Bytes:
    """Validate `value` as a Base64Bytes and brand it.

    Raises ValueError if `value` is not standard-alphabet base64
    (length must be a multiple of 4 once padded; only `A-Z`, `a-z`,
    `0-9`, `+`, `/`, and trailing `=` padding are permitted).
    """
    if len(value) % 4 != 0 or not _BASE64_RE.fullmatch(value):
        raise ValueError(f"Expected standard-alphabet base64, got {value!r}")
    return Base64Bytes(value)


def base64_problems(value: str) -> Iterator[ValidationProblem]:
    """Check that a fill value written as a string is standard-alphabet base64."""
    try:
        base64_bytes(value)
    except ValueError:
        yield ValidationProblem(
            (), f"expected standard-alphabet base64, got {shown(value)}", "invalid_value"
        )


def base64_decoded(value: str) -> bytes | None:
    """The bytes that `value` encodes in standard-alphabet base64; None when it is not such base64."""
    try:
        return base64.b64decode(base64_bytes(value))
    except ValueError:
        return None


def base64_spelling(data: bytes) -> str:
    """`data` in the single spelling of a base64 fill value, standard-alphabet base64: `"QR=="` decodes to the byte that `"QQ=="` spells."""
    return base64.b64encode(data).decode("ascii")


def base64_respelled(value: str) -> str:
    """Return the bytes that the base64 `value` holds, in base64 again: `"QR=="` holds the byte that `"QQ=="` spells, so both become `"QQ=="`."""
    return base64_spelling(base64.b64decode(value))


def null_padded_bytes_spelling(value: str) -> str:
    """Return the bytes that the base64 `value` holds, without their trailing null bytes, in base64 again: one spelling for each value of NumPy's `S`.

    NumPy pads a value of `S` with null bytes to the type's size, and
    reads it back without them, so `"QQ=="` and `"QQAA"` are the same
    value. `"QR=="` decodes to the same byte as `"QQ=="`.
    """
    return base64_spelling(base64.b64decode(value).rstrip(b"\x00"))


__all__ = [
    "NOT_A_TIME_TICKS",
    "NUMPY_TIME_MAX_SCALE_FACTOR",
    "NUMPY_TIME_UNITS",
    "Base64Bytes",
    "NumpyTimeScaleFactor",
    "NumpyTimeTicks",
    "base64_bytes",
    "base64_decoded",
    "base64_problems",
    "base64_respelled",
    "base64_spelling",
    "null_padded_bytes_spelling",
    "numpy_time_canonical",
    "numpy_time_fill_value_canonical",
]
