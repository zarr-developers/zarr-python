"""Zarr v3 `int16` data type.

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
    INT16_DATA_TYPE_NAME,
    Int16DataTypeName,
    Int16FillValue,
)

INT16_DATA_TYPE: Final = DataTypeDefinition(
    name=INT16_DATA_TYPE_NAME,
    configuration=EmptyConfiguration,
    fill_value=Int16FillValue,
    fill_value_default=ConstantFillValue(0),
    storage=multi_byte,
    number_class="integral",
)
"""The `int16` data type, a signed 16-bit integer.

It has no configuration. Its fill value is an integer from -2**15 to 2**15 - 1 and
defaults to 0.
"""


__all__ = [
    "INT16_DATA_TYPE",
    "INT16_DATA_TYPE_NAME",
    "Int16DataTypeName",
    "Int16FillValue",
]
