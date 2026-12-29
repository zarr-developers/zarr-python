"""Zarr v3 `float64` data type.

See https://zarr-specs.readthedocs.io/en/latest/v3/data-types/index.html
"""

import re
from typing import Final

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.definition._definition import ConstantFillValue
from zarr_metadata.v3._definition import (
    DataTypeDefinition,
    multi_byte,
)
from zarr_metadata.v3._types.data_type import (
    CANONICAL_NAN_HEX_FLOAT64,
    CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT64,
    CANONICAL_POSITIVE_INFINITY_HEX_FLOAT64,
    FLOAT64_DATA_TYPE_NAME,
    Float64DataTypeName,
    Float64FillValue,
    Float64SpecialFillValue,
    HexFloat64,
)
from zarr_metadata.v3.data_type._float import (
    float_fill_value_canonical,
    float_fill_value_named,
    float_fill_value_rules,
)

_HEX_FLOAT64_RE: Final = re.compile(r"^0x[0-9a-fA-F]{16}$")


def hex_float64(value: str) -> HexFloat64:
    """Return `value` typed as `HexFloat64`, after checking it.

    Parameters
    ----------
    value : str
        A hex string. Digits of either case are accepted.

    Returns
    -------
    HexFloat64
        `value` itself.

    Raises
    ------
    ValueError
        If `value` is not exactly `0x` followed by 16 hex digits.
    """
    if not _HEX_FLOAT64_RE.fullmatch(value):
        raise ValueError(f"Expected '0x' followed by 16 hex digits, got {value!r}")
    return HexFloat64(value)


FLOAT64_DATA_TYPE: Final = DataTypeDefinition(
    name=FLOAT64_DATA_TYPE_NAME,
    configuration=EmptyConfiguration,
    fill_value=Float64FillValue,
    fill_value_default=ConstantFillValue(0.0),
    fill_value_rules=float_fill_value_rules("float64", hex_float64),
    fill_value_canonical=float_fill_value_canonical(64),
    fill_value_named=float_fill_value_named,
    storage=multi_byte,
    number_class="floating_point",
)
"""The `float64` data type.

It has no configuration. Its fill value is a number, one of `"NaN"`, `"Infinity"` and
`"-Infinity"`, or `0x` followed by 16 hex digits. It defaults to 0.0.
"""


__all__ = [
    "CANONICAL_NAN_HEX_FLOAT64",
    "CANONICAL_NEGATIVE_INFINITY_HEX_FLOAT64",
    "CANONICAL_POSITIVE_INFINITY_HEX_FLOAT64",
    "FLOAT64_DATA_TYPE",
    "FLOAT64_DATA_TYPE_NAME",
    "Float64DataTypeName",
    "Float64FillValue",
    "Float64SpecialFillValue",
    "HexFloat64",
    "hex_float64",
]
