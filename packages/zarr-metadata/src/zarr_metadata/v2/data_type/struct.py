"""The Zarr v2 `struct` data type: an array of field records.

The data type of each record is a nested declaration.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, cast

from zarr_metadata._json import ValidationProblem
from zarr_metadata._numpy import base64_respelled, base64_spelling
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import AcceptedDeclaration
from zarr_metadata.v2._definition import STRUCT_NAME, ZarrV2DataTypeDefinition, item_bytes
from zarr_metadata.v2._types.data_type import (
    ZarrV2Base64FillValue,
    ZarrV2StructConfiguration,
    ZarrV2StructRecord,
)
from zarr_metadata.v2.data_type._rules import sized_base64_rules

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata.definition._definition import Nested


def _rules(configuration: ZarrV2StructConfiguration, nested: Nested) -> Iterator[ValidationProblem]:
    """Check that the field names are distinct.

    The name `""` may repeat. NumPy uses it for the padding of an aligned struct, and
    zarr-python 2.x writes it. A struct with no records is allowed. NumPy's
    `np.dtype([])` takes no bytes, and zarr-python 2.x writes it as `[]` and reads it
    back.
    """
    fields = configuration["fields"]
    seen: dict[str, int] = {}
    for index, record in enumerate(fields):
        name = record[0]
        if name == "":
            continue
        first = seen.setdefault(name, index)
        if first != index:
            yield ValidationProblem(
                ("fields", index, 0),
                f"duplicate field name {name!r}, already used by record {first}",
                "invalid_value",
            )


def _fill_value_rules(
    configuration: ZarrV2StructConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> Iterator[ValidationProblem]:
    """Check that the fill value is base64 of exactly one record.

    A null fill value passes. Any size passes when the size of a field is not known.
    """
    yield from sized_base64_rules(value, _record_size(configuration, nested), exact=True)


def _fill_value_default(configuration: ZarrV2StructConfiguration, nested: Nested) -> str | UNSET:
    """Return one record of null bytes, in base64.

    Returns `UNSET` when the size of a field is not known.
    """
    size = _record_size(configuration, nested)
    return UNSET if size is None else base64_spelling(bytes(size))


def _fill_value_canonical(
    configuration: ZarrV2StructConfiguration, nested: Nested, value: ZarrV2Base64FillValue
) -> ZarrV2Base64FillValue:
    """Return the record's bytes encoded as base64 again, or None for a null fill value.

    `"QR=="` and `"QQ=="` decode to the same byte and become one value. zarr-python 2
    writes this spelling.
    """
    return None if value is None else base64_respelled(value)


def _record_size(configuration: ZarrV2StructConfiguration, nested: Nested) -> int | None:
    """Return the number of bytes that one record of `configuration` takes.

    Each field takes its item size in bytes times the product of its subarray shape. A
    nested struct takes the size of its own record.

    Returns
    -------
    int or None
        The size in bytes. None when the size of a field is not known (as for `|O`) or
        its dtype was not read.
    """
    total = 0
    for index, record in enumerate(configuration["fields"]):
        declaration = nested.get(("fields", index, 1))
        if not isinstance(declaration, AcceptedDeclaration):
            return None
        size = _item_size(declaration)
        if size is None:
            return None
        shape = record[2] if len(record) == 3 else ()
        total += size * math.prod(shape)
    return total


def _item_size(declaration: AcceptedDeclaration[Any]) -> int | None:
    """Return the number of bytes that one item of the dtype read as `declaration` takes.

    A typestr gives the size of its type. For `U` the size counts code points of four
    bytes each. A struct takes the size of its record.

    Returns
    -------
    int or None
        The size in bytes. None when it is not known.
    """
    if declaration.name == STRUCT_NAME or "fields" in declaration.configuration:
        return _record_size(
            cast("ZarrV2StructConfiguration", declaration.configuration), declaration.nested
        )
    return item_bytes(declaration.name)


STRUCT_DATA_TYPE_V2: Final = ZarrV2DataTypeDefinition(
    name=STRUCT_NAME,
    configuration=ZarrV2StructConfiguration,
    rules=_rules,
    fill_value=ZarrV2Base64FillValue,
    fill_value_default=_fill_value_default,
    fill_value_rules=_fill_value_rules,
    fill_value_canonical=_fill_value_canonical,
)
"""The definition of the v2 structured data type: an array of field records.

A record is `[name, dtype]` or `[name, dtype, shape]`. Field names other than `""` must
be distinct. A document writes the records as the `dtype` itself. The definition's name
`struct` and its `fields` configuration member do not appear in a document.

The fill value is base64 of exactly one record, or null
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L192-L194).
It defaults to one record of null bytes. It has no default when the size of a field is
not known.
"""

__all__ = ["STRUCT_DATA_TYPE_V2", "ZarrV2StructConfiguration", "ZarrV2StructRecord"]
