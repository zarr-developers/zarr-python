"""The kinds of declaration in a Zarr v2 array document: a dtype and a codec.

A v2 dtype is written as a NumPy typestr: a byte order, a type code and a size,
such as `<f4`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L127-L150).
A structured type is written as an array of field records
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L152-L174).
The definition of a type is filed under its family, such as `float`. The typestr
carries the rest as configuration. For example, `<f4` reads as `float` with
`{"byteorder": "<", "itemsize": 4}`. An array of field records reads as
`struct`. The records are its configuration, and the type of each record is a
nested declaration.

A v2 codec is a numcodecs configuration, in `compressor` or `filters`. It is an
object whose `id` member names the codec and whose other members are its
parameters
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, cast

from typing_extensions import TypeAliasType, is_typeddict

from zarr_metadata._json import (
    ValidationProblem,
    is_object,
    missing_key,
    refine_json,
    said,
    shown,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition._definition import (
    C,
    Definition,
    WithFillValue,
)
from zarr_metadata.definition._envelope import Envelope
from zarr_metadata.v2._declaration_json import ZarrV2CodecDeclaration, ZarrV2DataTypeDeclaration

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from zarr_metadata._common import JSONValue
    from zarr_metadata._json import Problems
    from zarr_metadata._typed_json import Loc


STRUCT_NAME: Final = "struct"
"""The name that an array of field records reads as.

No typestr has this spelling.
"""

_RECORDS: Final = "fields"
"""The one member of a struct's configuration, which holds the records.

The document writes the records as the dtype itself.
"""

FAMILIES: Final[Mapping[str, str]] = {
    "b": "bool",
    "i": "int",
    "u": "uint",
    "f": "float",
    "c": "complex",
    "m": "timedelta64",
    "M": "datetime64",
    "O": "object",
    "S": "bytes",
    "U": "str",
    "V": "void",
}
"""The family that the definition of each v2 spec type code is filed under, by code."""

# ASCII digits only: `\d` matches every Unicode digit, but NumPy does not read them.
TYPESTR_PATTERN: Final = re.compile(r"([<>|])([A-Za-z])([0-9]*)(?:\[([0-9]*)([A-Za-z\u03bc]+)\])?")
"""The pattern of a typestr.

Its groups are the byte order, the type code, the size in bytes, and the
multiplier and unit of a bracketed time unit. The size, the brackets and the
multiplier are optional.
"""


def parse_typestr(name: str) -> tuple[str, dict[str, JSONValue]] | None:
    """Split `name` into its type code and the values it carries.

    Parameters
    ----------
    name : str
        A dtype string as a document writes it.

    Returns
    -------
    tuple of (str, dict) or None
        The type code and the carried values. The values are `byteorder`,
        `itemsize` when a size is written, and `unit` and `scale_factor` when a
        unit is in brackets. Only the type code `O` may omit the size.
        `scale_factor` is 1 when the brackets write no number. None if `name` is
        not a typestr.
    """
    match = TYPESTR_PATTERN.fullmatch(name)
    if match is None:
        return None
    byteorder, code, size, factor, unit = match.groups()
    if size == "" and code != "O":
        # "An integer specifying the number of bytes": only `|O` omits it.
        return None
    carried: dict[str, JSONValue] = {"byteorder": byteorder}
    if size != "":
        carried["itemsize"] = int(size)
    if unit is not None:
        carried["unit"] = unit
        carried["scale_factor"] = 1 if factor == "" else int(factor)
    return code, carried


CODE_POINT_BYTES: Final = 4
"""The number of bytes that one code point of a `U` type takes.

The size in a `U` typestr counts code points. `<U3` is 12 bytes. NumPy writes
the size that way, and zarr-python writes the typestr NumPy gives. The v2 spec
says the size counts bytes for every type code.
"""


def item_bytes(name: str) -> int | None:
    """Return the number of bytes that one item of the typestr `name` takes.

    Parameters
    ----------
    name : str
        A typestr.

    Returns
    -------
    int or None
        The size the typestr writes, or four bytes per code point for `U`. None if
        `name` is not a typestr with a size, such as `|O`.
    """
    parsed = parse_typestr(name)
    if parsed is None:
        return None
    code, carried = parsed
    size = carried.get("itemsize")
    if not isinstance(size, int):
        return None
    return size * CODE_POINT_BYTES if code == "U" else size


_TYPESTR_PARTS: Final[Mapping[str, str]] = {
    "byteorder": "a byte order",
    "itemsize": "a size",
    "unit": "a unit",
    "scale_factor": "a unit",
}
"""How a message names the part of a typestr behind each configuration member."""


def typestr_problem(name: str, at: Loc) -> ValidationProblem | None:
    """Return the problem with `name` if it is not a typestr.

    Parameters
    ----------
    name : str
        A dtype string as a document writes it.
    at : Loc
        The location to give the problem.

    Returns
    -------
    ValidationProblem or None
        The problem, located at `at`. None if `name` is a typestr.
    """
    if TYPESTR_PATTERN.fullmatch(name) is not None:
        if parse_typestr(name) is not None:
            return None
        # "An integer specifying the number of bytes": a listed code without a size.
        return ValidationProblem(
            at,
            f"expected a size in bytes after the type code, '<f4', got {shown(name)}",
            "invalid_value",
        )
    return ValidationProblem(
        at,
        "expected a NumPy typestr -- a byte order '<', '>' or '|', a type code and a size in "
        f"bytes, '<f4' -- got {shown(name)}",
        "invalid_value",
    )


def _refined_json(data: object, loc: Loc) -> tuple[JSONValue | UNSET, Problems]:
    """Refine `data`, a v2 declaration at `loc`, to JSON, and return why it is not JSON."""
    # A v2 envelope is checked on JSON, so a declaration that is not JSON is
    # not read.
    refined, found = refine_json(data, loc)
    return (UNSET if len(found) != 0 else refined), found


@dataclass(frozen=True, slots=True)
class ZarrV2DataTypeEnvelope(Envelope):
    """The envelope of a v2 dtype: a typestr, or an array of field records."""

    def name_problem(self, name: str, at: Loc) -> ValidationProblem | None:
        # `struct` is the name a records array reads as, never a name a
        # document writes: `named_configuration` gives it only to an array.
        if name == STRUCT_NAME:
            return None
        return typestr_problem(name, at)

    def filed_under(self, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        if name == STRUCT_NAME:
            return name, None
        if name in FAMILIES.values():
            return None, None
        parsed = parse_typestr(name)
        if parsed is None:
            return name, None
        code, carried = parsed
        family = FAMILIES.get(code)
        if family is None:
            return name, None
        return family, carried

    def named_configuration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        if isinstance(value, str):
            # The string `struct` is not a typestr; only records read as a struct.
            return (None, None, ()) if value == STRUCT_NAME else (value, None, ())
        if isinstance(value, (list, tuple)):
            return STRUCT_NAME, {_RECORDS: cast("JSONValue", value)}, ()
        return None, None, ()

    def refined(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        return _refined_json(data, loc)

    def unread(self, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        # `refined` refuses a declaration that is not JSON before any check of it runs.
        return ()

    def problems(self, value: object, loc: Loc = ()) -> Problems:
        if isinstance(value, str):
            bad = typestr_problem(value, ())
            return () if bad is None else (bad,)
        if isinstance(value, (list, tuple)):
            return ()
        return (
            ValidationProblem(
                (),
                "expected a v2 dtype -- a NumPy typestr, or an array of field records -- got "
                f"{shown(value)}",
                "invalid_type",
            ),
        )

    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        if name == STRUCT_NAME and _RECORDS in configuration:
            return configuration[_RECORDS]
        return name

    def undeclared_parts(self, family: str, name: str, keys: Sequence[str]) -> str:
        # Name each part as the typestr spells it. A unit carries its scale
        # factor: `[10ms]` is one part.
        parts = list(dict.fromkeys(_TYPESTR_PARTS[key] for key in keys))
        return f"expected a typestr of the {family} family without {said(parts)}, got {shown(name)}"

    def in_configuration(self, loc: Loc, place: Loc) -> Loc:
        # `named_configuration` gives a v2 dtype a configuration only as a
        # struct's `{_RECORDS: records}`, and every other dtype's
        # configuration is encoded in its name, which is located at the
        # declaration. So a place is the configuration itself, `()`, or starts
        # with `_RECORDS`, which the document does not write: it writes the
        # records as the dtype itself.
        return (*loc, *place[1:])

    def name_loc(self, loc: Loc) -> Loc:
        return loc


@dataclass(frozen=True, slots=True)
class ZarrV2CodecEnvelope(Envelope):
    """The envelope of a v2 codec: an object whose `id` names it, beside its parameters."""

    def name_problem(self, name: str, at: Loc) -> ValidationProblem | None:
        if len(name) != 0:
            return None
        return ValidationProblem(at, "expected a codec id, got ''", "invalid_value")

    def named_configuration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        if not is_object(value):
            return None, None, ()
        name = value.get("id")
        if not isinstance(name, str):
            return None, None, ()
        return (
            name,
            {key: item for key, item in value.items() if isinstance(key, str) and key != "id"},
            (),
        )

    def refined(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        return _refined_json(data, loc)

    def unread(self, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        # `refined` refuses a declaration that is not JSON before any check of it runs.
        return ()

    def problems(self, value: object, loc: Loc = ()) -> Problems:
        if not is_object(value):
            return (
                ValidationProblem(
                    (), "expected a codec configuration with a string 'id'", "invalid_type"
                ),
            )
        entry = value
        if "id" not in entry:
            return (missing_key((), "id"),)
        if not isinstance(entry["id"], str):
            return (
                ValidationProblem(
                    ("id",),
                    f"expected a string codec id, got {shown(entry['id'])}",
                    "invalid_type",
                ),
            )
        bad = self.name_problem(entry["id"], ("id",))
        return () if bad is None else (bad,)

    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        return {"id": name, **{key: value for key, value in configuration.items() if key != "id"}}

    def in_configuration(self, loc: Loc, place: Loc) -> Loc:
        return (*loc, *place)

    def name_loc(self, loc: Loc) -> Loc:
        return (*loc, "id")


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ZarrV2DataTypeDefinition(WithFillValue[C], kind=True, format=2):
    """A v2 data type: a family of NumPy types and the fill value an array of it takes.

    The definition is filed under the family and is read for every typestr of the
    family. The families are the values of `FAMILIES`, such as `float`, and
    `struct`. `name` must be one of them. The set is closed: no definition can claim
    a typestr whose type code is not a key of `FAMILIES`. The byte order, size, unit
    and scale factor of the typestr are the configuration. The rules state which of those the
    family accepts.

    `struct` is read for an array of field records, with the configuration
    `{"fields": records}`. The document writes the records as the dtype itself. A
    problem in a record is therefore located without `fields`, for example at
    `("dtype", 0, 1)` for the type of the first record. A rule receives the nested
    declarations as its second argument, `nested`. There the type of that record is
    at `("fields", 0, 1)`, its place in the configuration.

    Raises
    ------
    TypeError
        If `name` is not a family or `struct`. A name that is itself a typestr,
        such as `<f4`, is refused.
    """

    _envelope: ClassVar[Envelope] = ZarrV2DataTypeEnvelope()
    label: ClassVar[str] = "v2 data type"
    """The name of the kind in error messages, "v2 data type"."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV2DataTypeDeclaration,)
    """The alias that annotates a member holding a v2 dtype.

    It is `ZarrV2DataTypeDeclaration`. A document's `dtype` and the type of each
    struct record are annotated with it.
    """

    def _refusal(self) -> str | None:
        if parse_typestr(self.name) is not None:
            return (
                f"{self.name!r} is how a document writes one type of a family, which reads as "
                "the family; define the family"
            )
        # Use the explicit form, not a bare `super()`, because a dataclass with slots is rebuilt.
        return super(ZarrV2DataTypeDefinition, self)._refusal()

    def _carrying_name(self, configuration: Mapping[str, JSONValue]) -> str | None:
        if self.name == STRUCT_NAME or "byteorder" not in configuration:
            return None
        code = next(code for code, family in FAMILIES.items() if family == self.name)
        name = f"{configuration['byteorder']}{code}{configuration.get('itemsize', '')}"
        if "unit" in configuration:
            factor = configuration.get("scale_factor", 1)
            name += f"[{'' if factor == 1 else factor}{configuration['unit']}]"
        return name


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ZarrV2CodecDefinition(Definition[C], kind=True, format=2):
    """A v2 codec: a numcodecs id and the TypedDict that describes its parameters.

    A document writes `{"id": name, **parameters}`. The id must be a non-empty
    string. A value that is not an object, or has no string `id`, is not a codec
    declaration. The parameters are the configuration of the definition. A document
    writes them beside `id`. A problem in the `clevel` of a compressor is located at
    `("compressor", "clevel")`.
    """

    _envelope: ClassVar[Envelope] = ZarrV2CodecEnvelope()
    label: ClassVar[str] = "v2 codec"
    """The name of the kind in error messages, "v2 codec"."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV2CodecDeclaration,)
    """The alias that annotates a member holding a v2 codec.

    It is `ZarrV2CodecDeclaration`. A document's `compressor` and each entry of its
    `filters` are annotated with it.
    """

    def _refusal(self) -> str | None:
        if is_typeddict(self.configuration):
            keys = typeddict_keys(self.configuration)
            if "id" in keys.members:
                return (
                    f"{self.name!r}: 'id' names the v2 codec in the envelope and cannot be "
                    f"declared in {self.configuration.__name__}"
                )
        return super(ZarrV2CodecDefinition, self)._refusal()


__all__ = [
    "CODE_POINT_BYTES",
    "FAMILIES",
    "STRUCT_NAME",
    "TYPESTR_PATTERN",
    "ZarrV2CodecDefinition",
    "ZarrV2DataTypeDefinition",
    "item_bytes",
    "parse_typestr",
    "typestr_problem",
]
