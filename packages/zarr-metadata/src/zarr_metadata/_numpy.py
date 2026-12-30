"""Facts from NumPy and base64 that both Zarr formats rely on.

Each Zarr format has its own spec, and each definition states its own rules and cites
its own spec. This module holds what both formats take from NumPy or from base64:

- which strings are base64 and which bytes they hold
- that NumPy reads `μs` and `us` as one unit
- that NumPy stores not-a-time as the smallest int64
- that NumPy pads a byte string with null bytes

Which values a format accepts is in the format's own definition. So is the reason that
the format follows NumPy.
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
"""The units NumPy accepts for a datetime64 or timedelta64, and `"generic"`.

NumPy lists the units at
https://numpy.org/doc/stable/reference/arrays.datetime.html#datetime-units. `"generic"`
is NumPy's unit-less unit. NumPy parses it in brackets (`<M8[generic]`), though its own
`dtype.str` omits it. The v2 spec's unit table does not list `generic`, but zarr-python
writes it (zarr-developers/zarr-python#4580).
"""

NUMPY_TIME_MAX_SCALE_FACTOR: Final = 2**31 - 1
"""The largest `scale_factor` that NumPy stores, the maximum of a signed int32."""

NumpyTimeScaleFactor = Annotated[int, Interval(ge=1, le=NUMPY_TIME_MAX_SCALE_FACTOR)]
"""The number of units in one tick, a positive int32."""

NumpyTimeTicks = Annotated[int, Interval(ge=-(2**63), le=2**63 - 1)]
"""A count of ticks as a fill value writes it, a signed 64-bit integer.

https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md?plain=1#L109-L112
"""

NOT_A_TIME_TICKS: Final = -(2**63)
"""The tick count that stores `NaT`.

A fill value may write this count for `NaT`.

"`"fill_value": "NaT"` and `"fill_value": -9223372036854775808` should be treated as
equivalent representations of the same scalar value"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md?plain=1#L114-L116).
The `numpy.timedelta64` spec says the same
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md?plain=1#L117-L119).
"""


_TimeConfiguration = TypeVar("_TimeConfiguration", bound=Mapping[str, object])


def numpy_time_canonical(configuration: _TimeConfiguration) -> _TimeConfiguration:
    """Return the configuration of a NumPy time type with the unit `μs` written as `us`.

    NumPy reads both as microseconds and writes `us`. `np.dtype("<M8[μs]")` equals
    `np.dtype("<M8[us]")`, and the `str` of both is `<M8[us]`
    (https://numpy.org/doc/stable/reference/arrays.datetime.html#datetime-units).
    Each format's definition says why it follows NumPy here.

    Parameters
    ----------
    configuration : Mapping of str to object
        The configuration of a NumPy time type.

    Returns
    -------
    Mapping of str to object
        `configuration` itself when its `unit` is not `μs`, else a copy with the unit
        `us`.
    """
    if configuration.get("unit") != "μs":
        return configuration
    return cast("_TimeConfiguration", {**configuration, "unit": "us"})


def numpy_time_fill_value_canonical(
    configuration: object, nested: object, value: NumpyTimeTicks | Literal["NaT"]
) -> NumpyTimeTicks | Literal["NaT"]:
    """Return the canonical spelling of a NumPy time fill value.

    Parameters
    ----------
    configuration : object
        Not used.
    nested : object
        Not used.
    value : int or "NaT"
        The fill value, as a count of ticks or `"NaT"`.

    Returns
    -------
    int or "NaT"
        `"NaT"` when `value` is `"NaT"` or `NOT_A_TIME_TICKS`. Any other count of ticks
        is returned as written.
    """
    return "NaT" if value in ("NaT", NOT_A_TIME_TICKS) else value


Base64Bytes = NewType("Base64Bytes", str)
"""A `str` that holds bytes as padded, standard-alphabet base64.

`base64_bytes` checks a string and brands it as this type.
"""

_BASE64_RE: Final = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")


def base64_bytes(value: str) -> Base64Bytes:
    """Return `value` as `Base64Bytes` if it is padded standard-alphabet base64.

    Nothing is decoded.

    Parameters
    ----------
    value : str
        The string to check.

    Returns
    -------
    Base64Bytes
        `value`, unchanged.

    Raises
    ------
    ValueError
        If the length of `value` is not a multiple of 4, or if `value` holds anything
        but `A-Z`, `a-z`, `0-9`, `+`, `/` and at most two trailing `=`.
    """
    if len(value) % 4 != 0 or not _BASE64_RE.fullmatch(value):
        raise ValueError(f"Expected standard-alphabet base64, got {value!r}")
    return Base64Bytes(value)


def base64_problems(value: str) -> Iterator[ValidationProblem]:
    """Check that a fill value written as a string is standard-alphabet base64.

    Parameters
    ----------
    value : str
        The fill value.

    Yields
    ------
    ValidationProblem
        One `invalid_value` problem at the root, if `base64_bytes` refuses `value`.
    """
    try:
        base64_bytes(value)
    except ValueError:
        yield ValidationProblem(
            (), f"expected standard-alphabet base64, got {shown(value)}", "invalid_value"
        )


def base64_decoded(value: str) -> bytes | None:
    """Return the bytes that `value` encodes in standard-alphabet base64.

    Parameters
    ----------
    value : str
        The string to decode.

    Returns
    -------
    bytes or None
        The decoded bytes, or None when `base64_bytes` refuses `value`.
    """
    try:
        return base64.b64decode(base64_bytes(value))
    except ValueError:
        return None


def base64_spelling(data: bytes) -> str:
    """Return `data` as standard-alphabet base64.

    This is the single spelling of a base64 fill value.

    More than one string can decode to the same bytes: `"QR=="` decodes to the byte that
    `"QQ=="` spells.

    Parameters
    ----------
    data : bytes
        The bytes to encode.

    Returns
    -------
    str
        The padded base64 text of `data`.
    """
    return base64.b64encode(data).decode("ascii")


def base64_respelled(value: str) -> str:
    """Return the bytes that the base64 `value` holds, encoded as base64 again.

    `"QR=="` holds the byte that `"QQ=="` spells. Both become `"QQ=="`.

    Parameters
    ----------
    value : str
        A base64 string.

    Returns
    -------
    str
        The spelling that `base64_spelling` gives the decoded bytes.
    """
    return base64_spelling(base64.b64decode(value))


def null_padded_bytes_spelling(value: str) -> str:
    """Return the base64 `value` encoded again without its trailing null bytes.

    This gives one spelling for each value of NumPy's `S`. NumPy pads a value of `S`
    with null bytes to the type's size, and reads it back without them. `"QQ=="` and
    `"QQAA"` are therefore the same value. `"QR=="` decodes to the same byte as
    `"QQ=="`.

    Parameters
    ----------
    value : str
        A base64 string.

    Returns
    -------
    str
        The spelling that `base64_spelling` gives the decoded bytes without their
        trailing null bytes.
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
