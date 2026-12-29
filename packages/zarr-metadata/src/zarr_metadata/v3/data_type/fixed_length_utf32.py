"""Zarr `fixed_length_utf32` data type (fixed-length UTF-32 strings, zarr-extensions).

See
https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import ConstantFillValue, Nested
from zarr_metadata.v3._definition import DataTypeDefinition, multi_byte
from zarr_metadata.v3._types.data_type import (
    FIXED_LENGTH_UTF32_DATA_TYPE_NAME,
    FixedLengthUtf32,
    FixedLengthUtf32Configuration,
    FixedLengthUtf32DataTypeName,
    FixedLengthUtf32FillValue,
)

_CODE_POINT_BYTES: Final = 4


def _fill_value_rules(
    configuration: FixedLengthUtf32Configuration, nested: Nested, value: FixedLengthUtf32FillValue
) -> Iterator[ValidationProblem]:
    """Check that the fill value has at most `length_bytes / 4` code points.

    The fill value is "a JSON string of at most `length_bytes / 4` code points"
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md?plain=1#L124-L126).
    Trailing `U+0000` code points count, although `_fill_value_canonical` removes them.
    A string "with more than `length_bytes / 4` code points is invalid and MUST be
    rejected"
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md?plain=1#L112-L113).
    `null_terminated_bytes` differs. No specification defines it, and it follows
    zarr-python. zarr-python drops trailing null bytes before it checks the size.
    """
    capacity = configuration["length_bytes"] // _CODE_POINT_BYTES
    if len(value) > capacity:
        yield ValidationProblem(
            (),
            f"expected at most {capacity} code points, got {len(value)}",
            "invalid_value",
        )


def _fill_value_canonical(
    configuration: FixedLengthUtf32Configuration, nested: Nested, value: FixedLengthUtf32FillValue
) -> str:
    """Return the string without its trailing `U+0000` code points.

    A shorter string "decodes to the scalar whose remaining code points are `U+0000`
    padding". A scalar is encoded "with any trailing `U+0000` padding code points
    removed"
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md?plain=1#L107-L116).
    `"a"` and `"a\\u0000"` are therefore the same value.
    """
    return value.rstrip("\x00")


FIXED_LENGTH_UTF32_DATA_TYPE: Final = DataTypeDefinition(
    name=FIXED_LENGTH_UTF32_DATA_TYPE_NAME,
    configuration=FixedLengthUtf32Configuration,
    fill_value=FixedLengthUtf32FillValue,
    fill_value_default=ConstantFillValue(""),
    fill_value_rules=_fill_value_rules,
    fill_value_canonical=_fill_value_canonical,
    storage=multi_byte,
    number_class="non_numeric",
)
"""The `fixed_length_utf32` data type, for NumPy's `<U` and `>U` strings.

Each code point is a 4-byte UTF-32 code unit. The `bytes` codec therefore "MUST be
configured with an explicit `endian` setting"
(https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/data-types/fixed_length_utf32/README.md?plain=1#L100-L103).

The fill value is a string of at most `length_bytes / 4` code points. It defaults to
`""`. Its canonical form drops trailing `U+0000` code points.
"""


__all__ = [
    "FIXED_LENGTH_UTF32_DATA_TYPE",
    "FIXED_LENGTH_UTF32_DATA_TYPE_NAME",
    "FixedLengthUtf32",
    "FixedLengthUtf32Configuration",
    "FixedLengthUtf32DataTypeName",
    "FixedLengthUtf32FillValue",
]
