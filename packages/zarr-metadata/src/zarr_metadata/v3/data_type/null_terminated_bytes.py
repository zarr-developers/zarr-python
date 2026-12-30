"""zarr-python's `null_terminated_bytes` data type (fixed-length, null-padded bytes).

No specification registers this data type. zarr-python writes it for NumPy's `S` data
types, and warns that its spelling may change
(https://github.com/zarr-developers/zarr-python/blob/a2f2415c86f7d35212ae8c0d5dc5e4a22a6c6191/src/zarr/core/dtype/npy/bytes.py#L385-L390).
This module describes what zarr-python writes. `NULL_TERMINATED_BYTES_DATA_TYPE` is in
`ZARR_PYTHON_CONTEXT` only, not in `CORE_AND_EXTENSIONS_CONTEXT`.
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata._numpy import base64_decoded, base64_problems, null_padded_bytes_spelling
from zarr_metadata.definition._definition import ConstantFillValue, Nested
from zarr_metadata.v3._definition import DataTypeDefinition, single_byte
from zarr_metadata.v3._types.data_type import (
    NULL_TERMINATED_BYTES_DATA_TYPE_NAME,
    NullTerminatedBytes,
    NullTerminatedBytesConfiguration,
    NullTerminatedBytesDataTypeName,
    NullTerminatedBytesFillValue,
)


def _fill_value_rules(
    configuration: NullTerminatedBytesConfiguration,
    nested: Nested,
    value: NullTerminatedBytesFillValue,
) -> Iterator[ValidationProblem]:
    """Check that the fill value is base64 and that its bytes fit in `length_bytes`.

    Trailing null bytes are padding and do not count. `"QQAA"` fits in one byte, and so
    does `"QQ=="`.
    """
    yield from base64_problems(value)
    data = base64_decoded(value)
    if data is None:
        return
    size = len(data.rstrip(b"\x00"))
    if size > configuration["length_bytes"]:
        yield ValidationProblem(
            (),
            f"expected at most {configuration['length_bytes']} bytes, got {size}",
            "invalid_value",
        )


def _fill_value_canonical(
    configuration: NullTerminatedBytesConfiguration,
    nested: Nested,
    value: NullTerminatedBytesFillValue,
) -> str:
    """Return the fill value encoded in base64 again without its trailing null bytes.

    A value is padded with null bytes to `length_bytes`. `"QQ=="` and `"QQAA"` are
    therefore the same value. So are `"QR=="` and `"QQ=="`.
    """
    return null_padded_bytes_spelling(value)


NULL_TERMINATED_BYTES_DATA_TYPE: Final = DataTypeDefinition(
    name=NULL_TERMINATED_BYTES_DATA_TYPE_NAME,
    configuration=NullTerminatedBytesConfiguration,
    fill_value=NullTerminatedBytesFillValue,
    fill_value_default=ConstantFillValue(""),
    fill_value_rules=_fill_value_rules,
    fill_value_canonical=_fill_value_canonical,
    storage=single_byte,
    number_class="non_numeric",
)
"""zarr-python's `null_terminated_bytes` data type, for NumPy's `S`.

Each value is `length_bytes` bytes with no byte order. The fill value is a base64
string. It encodes at most `length_bytes` bytes, not counting trailing null bytes. It
defaults to `""`. Its canonical form drops trailing null bytes.
"""


__all__ = [
    "NULL_TERMINATED_BYTES_DATA_TYPE",
    "NULL_TERMINATED_BYTES_DATA_TYPE_NAME",
    "NullTerminatedBytes",
    "NullTerminatedBytesConfiguration",
    "NullTerminatedBytesDataTypeName",
    "NullTerminatedBytesFillValue",
]
