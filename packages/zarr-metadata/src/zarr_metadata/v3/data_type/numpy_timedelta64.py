"""Zarr `numpy.timedelta64` data type (zarr-extensions).

See
https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md
"""

from typing import Final

from zarr_metadata._numpy import numpy_time_canonical, numpy_time_fill_value_canonical
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v3._definition import DataTypeDefinition
from zarr_metadata.v3._types.data_type import (
    NUMPY_TIMEDELTA64_DATA_TYPE_NAME,
    NumpyTimedelta64,
    NumpyTimedelta64Configuration,
    NumpyTimedelta64DataTypeName,
    NumpyTimedelta64FillValue,
)
from zarr_metadata.v3.data_type._numpy_time import numpy_time_storage

NUMPY_TIMEDELTA64_DATA_TYPE: Final = DataTypeDefinition(
    name=NUMPY_TIMEDELTA64_DATA_TYPE_NAME,
    configuration=NumpyTimedelta64Configuration,
    fill_value=NumpyTimedelta64FillValue,
    fill_value_default=ConstantFillValue("NaT"),
    canonical=numpy_time_canonical,
    fill_value_canonical=numpy_time_fill_value_canonical,
    storage=numpy_time_storage,
    number_class="non_numeric",
)
"""The `numpy.timedelta64` data type.

Its values are durations, and its number class is non-numeric. Neither `cast_value` nor
`scale_offset` names it among the data types it supports.

The fill value is a count of ticks or `"NaT"`, and defaults to `"NaT"`. The canonical
form writes the tick count that stores NaT, -2**63, as `"NaT"`.

A unit of `μs` and a unit of `us` describe the same type. The spec says "as per NumPy,
`"us"` and `"μs"` are equivalent and interchangeable representations of microseconds"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md?plain=1#L90-L91).
The canonical form writes `us`.
"""


__all__ = [
    "NUMPY_TIMEDELTA64_DATA_TYPE",
    "NUMPY_TIMEDELTA64_DATA_TYPE_NAME",
    "NumpyTimedelta64",
    "NumpyTimedelta64Configuration",
    "NumpyTimedelta64DataTypeName",
    "NumpyTimedelta64FillValue",
]
