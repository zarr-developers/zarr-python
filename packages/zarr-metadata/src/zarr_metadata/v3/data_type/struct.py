"""Zarr `struct` data type (heterogeneous record, zarr-extensions).

See
https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._common import JSONValue
from zarr_metadata._json import ValidationProblem, shown
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import (
    Nested,
    default_fill_value,
    fill_value_problems,
    named_fill_value,
    spelled_canonically,
)
from zarr_metadata.v3._definition import (
    DataTypeDefinition,
    StorageClass,
    storage_of,
)
from zarr_metadata.v3._types.data_type import (
    STRUCT_DATA_TYPE_NAME,
    Struct,
    StructConfiguration,
    StructDataTypeName,
    StructField,
    StructFillValue,
)


def _rules(configuration: StructConfiguration, nested: Nested) -> Iterator[ValidationProblem]:
    """Check that field names are distinct and that field types have a fixed size.

    Names must be distinct because a fill value addresses fields by name. The spec
    forbids a variable-length data type such as `string` as a field type, because it has
    no fixed encoded size
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md?plain=1#L42-L49).
    The size is checked for each field type that the context read. A field type whose
    storage is unknown is not checked.
    """
    fields = configuration["fields"]
    seen: dict[str, int] = {}
    for index, member in enumerate(fields):
        name = member["name"]
        first = seen.setdefault(name, index)
        if first != index:
            yield ValidationProblem(
                ("fields", index, "name"),
                f"duplicate field name {name!r}, already used by field {first}",
                "invalid_value",
            )
        field_type = nested.get(("fields", index, "data_type"))
        if field_type is not None and storage_of(field_type) == "variable_length":
            yield ValidationProblem(
                ("fields", index, "data_type"),
                f"expected a data type of fixed size, got {shown(field_type.name)}, whose values "
                "vary in size",
                "invalid_value",
            )


def _fill_value_rules(
    configuration: StructConfiguration, nested: Nested, value: StructFillValue
) -> Iterator[ValidationProblem]:
    """Check the fill value against the fields of the struct.

    The fill value needs a member for every field and for nothing else. Each member must
    be a fill value that is valid for the type of its field
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md?plain=1#L221-L224).
    If the context did not read a field type, or the reading of the struct does not hold
    a reading of that field type, the fill value of that field is not checked.
    """
    names = [member["name"] for member in configuration["fields"]]
    declared = set(names)
    for index, name in enumerate(names):
        if name not in value:
            yield ValidationProblem(
                (name,), f"expected a fill value for struct field {name!r}", "missing_key"
            )
            continue
        field_type = nested.get(("fields", index, "data_type"))
        if field_type is not None:
            yield from fill_value_problems(field_type, value[name], (name,))
    for key in value:
        if key not in declared:
            yield ValidationProblem((key,), f"no struct field is named {key!r}", "unknown_key")


def _fill_value_canonical(
    configuration: StructConfiguration, nested: Nested, value: StructFillValue
) -> dict[str, JSONValue]:
    """Return each field's fill value in the canonical spelling of that field's type.

    The members are in the order the fields are declared. If the context did not read a
    field type, or the reading of the struct does not hold a reading of that field type,
    the fill value of that field is kept as written.
    """
    spelled: dict[str, JSONValue] = {}
    for index, member in enumerate(configuration["fields"]):
        name = member["name"]
        field_type = nested.get(("fields", index, "data_type"))
        held = value[name]
        spelled[name] = held if field_type is None else spelled_canonically(field_type, held)
    return spelled


def _fill_value_named(
    configuration: StructConfiguration, nested: Nested, value: StructFillValue
) -> dict[str, JSONValue] | UNSET:
    """Return the fill value with each field's non-finite numbers written by name.

    Each field's fill value is written with `named_fill_value` for the type of that
    field. Members keep their order. A member is kept as written in three cases: it is
    for no field, the reading of the struct does not hold the type of its field, or the
    type of its field accepts it as written.

    Returns
    -------
    dict of str to JSONValue, or UNSET
        The rewritten fill value. `UNSET` when no member is rewritten.
    """
    written: dict[str, JSONValue] = dict(value)
    found = False
    for index, member in enumerate(configuration["fields"]):
        name = member["name"]
        field_type = nested.get(("fields", index, "data_type"))
        if (
            field_type is None
            or name not in value
            or len(fill_value_problems(field_type, value[name])) == 0
        ):
            continue
        named = named_fill_value(field_type, value[name])
        if named is not UNSET:
            written[name] = named
            found = True
    return written if found else UNSET


def _fill_value_default(
    configuration: StructConfiguration, nested: Nested
) -> dict[str, JSONValue] | UNSET:
    """Return each field's default fill value, by field name.

    Returns
    -------
    dict of str to JSONValue, or UNSET
        The defaults. `UNSET` when a field's type has no default, or the reading of the
        struct does not hold a reading of that field type.
    """
    defaults: dict[str, JSONValue] = {}
    for index, member in enumerate(configuration["fields"]):
        field_type = nested.get(("fields", index, "data_type"))
        found = UNSET if field_type is None else default_fill_value(field_type)
        if found is UNSET:
            return UNSET
        defaults[member["name"]] = found
    return defaults


def _storage(configuration: StructConfiguration, nested: Nested) -> StorageClass | None:
    """Return the storage of the packed field values.

    A nested struct "is encoded as the packed concatenation of its own sub-fields,
    recursively"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md?plain=1#L142-L144).
    The `bytes` codec "MUST be configured with an explicit endian" for a struct that
    "contains multi-byte numeric fields". A struct "composed entirely of single-byte
    fields" may omit it
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/struct/README.md?plain=1#L211-L217).
    The rules reject a struct with a field whose values vary in size, and this function
    is never called for such a struct.

    Returns
    -------
    StorageClass or None
        `"multi_byte"` if any field holds multi-byte numbers. `"single_byte"` if every
        field is single-byte. None, meaning unknown, if the storage of a field is
        unknown and no field is multi-byte.
    """
    found = {
        None if field_type is None else storage_of(field_type)
        for field_type in (
            nested.get(("fields", index, "data_type"))
            for index in range(len(configuration["fields"]))
        )
    }
    if "multi_byte" in found:
        return "multi_byte"
    return "single_byte" if found == {"single_byte"} else None


STRUCT_DATA_TYPE: Final = DataTypeDefinition(
    name=STRUCT_DATA_TYPE_NAME,
    configuration=StructConfiguration,
    rules=_rules,
    fill_value=StructFillValue,
    fill_value_default=_fill_value_default,
    fill_value_rules=_fill_value_rules,
    fill_value_canonical=_fill_value_canonical,
    fill_value_named=_fill_value_named,
    storage=_storage,
    number_class="non_numeric",
)
"""The `struct` data type, a record of named fields.

The type of each field is a nested declaration. Field names must be distinct, and no
field type may be variable-length.

The fill value maps every field name, and no other name, to a fill value that is valid
for the type of that field. It defaults to the default fill value of each field. It has
no default when a field type has none. A field type that the context did not read is not
checked.

Storage is multi-byte if any field is multi-byte, single-byte if every field is
single-byte, and unknown otherwise.
"""


__all__ = [
    "STRUCT_DATA_TYPE",
    "STRUCT_DATA_TYPE_NAME",
    "Struct",
    "StructConfiguration",
    "StructDataTypeName",
    "StructField",
    "StructFillValue",
]
