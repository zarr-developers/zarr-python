"""Zarr v3 `uint32` data type.

See https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html
"""

from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v3._definition import (
    DataTypeDefinition,
    multi_byte,
)
from zarr_metadata.v3._types.data_type import (
    UINT32_DATA_TYPE_NAME,
    Uint32DataTypeName,
    Uint32FillValue,
)

UINT32_DATA_TYPE: Final = DataTypeDefinition(
    name=UINT32_DATA_TYPE_NAME,
    configuration=EmptyConfiguration,
    fill_value=Uint32FillValue,
    fill_value_default=ConstantFillValue(0),
    storage=multi_byte,
    number_class="integral",
)
"""The `uint32` data type, an unsigned 32-bit integer.

It has no configuration. Its fill value is an integer from 0 to 2**32 - 1 and defaults
to 0.
"""


__all__ = [
    "UINT32_DATA_TYPE",
    "UINT32_DATA_TYPE_NAME",
    "Uint32DataTypeName",
    "Uint32FillValue",
]
