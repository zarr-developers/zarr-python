"""The v2 time families, `datetime64` (`M`) and `timedelta64` (`m`): eight bytes, in a unit that the typestr gives in brackets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from zarr_metadata._numpy import numpy_time_canonical, numpy_time_fill_value_canonical
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v2._definition import ZarrV2DataTypeDefinition
from zarr_metadata.v2._types.data_type import (
    ZarrV2TimeConfiguration,
    ZarrV2TimeFillValue,
)
from zarr_metadata.v2.data_type._rules import time_rules

if TYPE_CHECKING:
    from zarr_metadata.definition._definition import Nested


def _fill_value_canonical(
    configuration: ZarrV2TimeConfiguration, nested: Nested, value: ZarrV2TimeFillValue
) -> ZarrV2TimeFillValue:
    """Return `NaT` for not-a-time however it is written, and any other value as written. NumPy stores not-a-time as the smallest int64, and zarr-python 2 reads both `"NaT"` and that count of ticks as not-a-time, so the two are one value."""
    if value is None:
        return None
    return numpy_time_fill_value_canonical(configuration, nested, value)


DATETIME64_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="datetime64",
    configuration=ZarrV2TimeConfiguration,
    rules=time_rules("M"),
    canonical=numpy_time_canonical,
    fill_value=ZarrV2TimeFillValue,
    fill_value_default=ConstantFillValue("NaT"),
    fill_value_canonical=_fill_value_canonical,
)
"""`<M8[unit]`: a point in time, as ticks of the unit since the epoch. The v2 spec takes its units from NumPy (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L147-L149), which reads `μs` and `us` as one unit, so `<M8[μs]` and `<M8[us]` are the same type."""

TIMEDELTA64_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name="timedelta64",
    configuration=ZarrV2TimeConfiguration,
    rules=time_rules("m"),
    canonical=numpy_time_canonical,
    fill_value=ZarrV2TimeFillValue,
    fill_value_default=ConstantFillValue("NaT"),
    fill_value_canonical=_fill_value_canonical,
)
"""`<m8[unit]`: a duration, as ticks of the unit. The v2 spec takes its units from NumPy (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L147-L149), which reads `μs` and `us` as one unit, so `<m8[μs]` and `<m8[us]` are the same type."""

__all__ = [
    "DATETIME64_DATA_TYPE_V2",
    "TIMEDELTA64_DATA_TYPE_V2",
    "ZarrV2TimeConfiguration",
    "ZarrV2TimeFillValue",
]
