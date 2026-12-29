"""Zarr v3 raw bits data type, written `r<N>`.

The `data_type` value is a string of the form `r<N>`, where `N` is the size in bits and
a positive multiple of 8 (for example `r8`, `r16`, `r24`). Every such name reads as
`RAW_BYTES_DATA_TYPE`, filed under `r*`, with the configuration `{"bits": N}`.
zarr-python's `raw_bytes` is a different data type, in
`zarr_metadata.v3.data_type.zarr_python_raw_bytes`.

See https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html.
The spec defines the data type at
https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L46-L47
and its fill value at
https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L97-L99.
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import Nested
from zarr_metadata.v3._definition import (
    RAW_BYTES_NAME,
    RAW_BYTES_NAME_PATTERN,
    DataTypeDefinition,
    StorageClass,
)
from zarr_metadata.v3._types.data_type import (
    RawBytesConfiguration,
    RawBytesDataTypeName,
    RawBytesFillValue,
)


def raw_bytes_dtype_name(value: str) -> RawBytesDataTypeName:
    """Return `value` typed as `RawBytesDataTypeName`, after checking it.

    Leading zeros in the size are accepted. `r008` is returned as it is.

    Parameters
    ----------
    value : str
        A raw bits name, such as `r16`.

    Returns
    -------
    RawBytesDataTypeName
        `value` itself.

    Raises
    ------
    ValueError
        If `value` is not `r` followed by 1 to 100 ASCII digits, or if the number they
        write is zero or not a multiple of 8.
    """
    match = RAW_BYTES_NAME_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(f"Expected 'r' followed by 1 to 100 ASCII digits, got {value!r}")
    bits = int(match.group(1))
    if bits == 0 or bits % 8 != 0:
        raise ValueError(f"Expected 'r<N>' where N is a positive multiple of 8, got {value!r}")
    return RawBytesDataTypeName(value)


def _fill_value_rules(
    configuration: RawBytesConfiguration, nested: Nested, value: RawBytesFillValue
) -> Iterator[ValidationProblem]:
    """Check that the fill value has one byte value for each 8 bits of the size.

    The spec text says `N` values for `r<N>`, but `N` counts bits
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L897-L900).
    One value is one byte.
    """
    expected = configuration["bits"] // 8
    if len(value) != expected:
        yield ValidationProblem(
            (), f"expected {expected} byte values, got {len(value)}", "invalid_value"
        )


def _fill_value_default(configuration: RawBytesConfiguration, nested: Nested) -> tuple[int, ...]:
    """Return one zero byte value for each 8 bits of the size."""
    return (0,) * (configuration["bits"] // 8)


def _storage(configuration: RawBytesConfiguration, nested: Nested) -> StorageClass | None:
    """Return the storage of raw bits of the configured size.

    The spec does not say anything about the byte order of raw bits wider than 8 bits.
    "r8, r16, and r24 should be understood as fall-back types of respectively 1, 2, and
    3 byte length". About byte order, the spec says only that it looks for "more
    feedback and prototypes of code using the r*, raw bits, for various endianness"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L897-L908).

    Returns
    -------
    StorageClass or None
        `"single_byte"` for `r8`. None, meaning unknown, for any wider size.
    """
    return "single_byte" if configuration["bits"] == 8 else None


RAW_BYTES_DATA_TYPE: Final = DataTypeDefinition(
    name=RAW_BYTES_NAME,
    configuration=RawBytesConfiguration,
    fill_value=RawBytesFillValue,
    fill_value_default=_fill_value_default,
    fill_value_rules=_fill_value_rules,
    storage=_storage,
    number_class="non_numeric",
)
"""Raw bits, `r*`, a single data type whose name carries its size.

`r16` reads as `r*` with `{"bits": 16}`. A declaration whose size is not a positive
multiple of 8 has a problem. The canonical form writes the size back into the name in
decimal, and `r008` becomes `r8`.

The fill value is a tuple of one byte value for each 8 bits of the size. It defaults to
zeros. Storage is single-byte for `r8` and unknown for wider sizes, because the spec
does not define their byte order.
"""


__all__ = [
    "RAW_BYTES_DATA_TYPE",
    "RawBytesConfiguration",
    "RawBytesDataTypeName",
    "RawBytesFillValue",
    "raw_bytes_dtype_name",
]
