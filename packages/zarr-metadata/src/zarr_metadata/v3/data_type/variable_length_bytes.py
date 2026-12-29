"""zarr-python's `variable_length_bytes` data type (variable-length raw bytes).

No specification registers this name. zarr-python writes it for arrays of Python `bytes`
objects, and warns that its spelling may change
(https://github.com/zarr-developers/zarr-python/blob/a2f2415c86f7d35212ae8c0d5dc5e4a22a6c6191/src/zarr/core/dtype/npy/bytes.py#L1141-L1143).
zarr-extensions registers the same values as `bytes`. This module describes what
zarr-python writes and reads. `VARIABLE_LENGTH_BYTES_DATA_TYPE` is in
`ZARR_PYTHON_CONTEXT` only, not in `CORE_AND_EXTENSIONS_CONTEXT`.
"""

import base64
from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata._numpy import base64_spelling
from zarr_metadata.definition._definition import ConstantFillValue, Nested
from zarr_metadata.v3._definition import DataTypeDefinition, variable_length
from zarr_metadata.v3._types.data_type import (
    VARIABLE_LENGTH_BYTES_DATA_TYPE_NAME,
    VariableLengthBytesDataTypeName,
    VariableLengthBytesFillValue,
)
from zarr_metadata.v3.data_type._byte import base64_fill_value_rules, vlen_bytes_codec


def _fill_value_canonical(
    configuration: EmptyConfiguration, nested: Nested, value: VariableLengthBytesFillValue
) -> str:
    """Return the fill value as the base64 string that encodes its bytes.

    `"QR=="` and `[65]` both become `"QQ=="`.
    """
    data = base64.b64decode(value) if isinstance(value, str) else bytes(value)
    return base64_spelling(data)


VARIABLE_LENGTH_BYTES_DATA_TYPE: Final = DataTypeDefinition(
    name=VARIABLE_LENGTH_BYTES_DATA_TYPE_NAME,
    configuration=EmptyConfiguration,
    fill_value=VariableLengthBytesFillValue,
    fill_value_default=ConstantFillValue(""),
    fill_value_rules=base64_fill_value_rules,
    fill_value_canonical=_fill_value_canonical,
    storage=variable_length,
    array_bytes_codec_default=vlen_bytes_codec,
    number_class="non_numeric",
)
"""zarr-python's `variable_length_bytes` data type.

It has no configuration. Each value is stored in as many bytes as it needs.

The fill value is a standard-alphabet base64 string or a tuple of byte values. It
defaults to `""`. Its canonical form is the base64 string. An array built without codecs
gets the `vlen-bytes` codec.
"""


__all__ = [
    "VARIABLE_LENGTH_BYTES_DATA_TYPE",
    "VARIABLE_LENGTH_BYTES_DATA_TYPE_NAME",
    "VariableLengthBytesDataTypeName",
    "VariableLengthBytesFillValue",
]
