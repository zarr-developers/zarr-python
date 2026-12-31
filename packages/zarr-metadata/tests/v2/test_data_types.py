"""Reading each v2 data type by its family: which typestrs and which fill values each family accepts."""

from __future__ import annotations

import base64
import json
import math
import struct
from typing import TYPE_CHECKING, Literal, cast

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from zarr_metadata import UNSET
from zarr_metadata._json import value_at
from zarr_metadata.definition import (
    AcceptedDeclaration,
    RefusedDeclaration,
    UnclaimedDeclaration,
    canonical_fill_value,
    canonical_of,
    default_fill_value,
    fill_value_problems,
    named_fill_value,
    resolve,
)
from zarr_metadata.definition._definition import declarations_of
from zarr_metadata.v2.data_type import DATA_TYPES_V2
from zarr_metadata.v2.definition import ZarrV2Context, ZarrV2DataTypeDefinition

if TYPE_CHECKING:
    from zarr_metadata import JSONValue

CONTEXT = ZarrV2Context(data_types=DATA_TYPES_V2)

Loc = tuple[str | int, ...]

_FLOAT_COMPONENTS = st.sampled_from(
    [
        0,
        0.0,
        -0.0,
        0.1,
        0.10000000149011612,
        0.0999755859375,
        16777216,
        16777217,
        65520,
        1e39,
        -1e39,
        10**400,
        -(10**400),
        "NaN",
        "Infinity",
        "-Infinity",
    ]
)
"""A float fill value that is not null, from a few numbers and the named values. Several of them read as the same float of one width or another, so two draws are often one value with two spellings."""

_COMPLEX = cast("st.SearchStrategy[JSONValue]", st.lists(_FLOAT_COMPONENTS, min_size=2, max_size=2))
"""A complex fill value that is not null: a real and an imaginary component."""

_BASE64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def _base64(data: st.SearchStrategy[bytes]) -> st.SearchStrategy[str]:
    """Each byte string `data` draws, in any of its base64 spellings."""
    return st.builds(_spelled, data, st.integers(0, 15))


def _spelled(data: bytes, unused: int) -> str:
    """`data` in base64, with the bits that its padding leaves unused set to `unused`. `b"A"` is `"QQ=="`, and with other unused bits it is `"QR=="`, which decodes to the same byte."""
    text = base64.b64encode(data).decode("ascii")
    padding = text.count("=")
    if padding == 0:
        return text
    at = len(text) - padding - 1
    index = _BASE64_ALPHABET.index(text[at]) | (unused & ((1 << (2 * padding)) - 1))
    return text[:at] + _BASE64_ALPHABET[index] + text[at + 1 :]


def _bytes(least: int, most: int) -> st.SearchStrategy[bytes]:
    """Byte strings of `least` to `most` bytes, each a null byte or `a`."""
    return st.lists(st.sampled_from([0, 97]), min_size=least, max_size=most).map(bytes)


_STRINGS = st.text(st.sampled_from("a\x00"), max_size=4) | st.text(
    st.sampled_from("ab\x00\U0001f600"), max_size=5
)
"""A string fill value. Short strings of `a` and `U+0000` are drawn often, because they are the ones that differ only in padding or past the end of an item."""

_TICKS = st.one_of(st.integers(-(2**63), -(2**63) + 1), st.integers(-2, 2), st.just("NaT"))


def _twice(values: st.SearchStrategy[JSONValue]) -> st.SearchStrategy[tuple[JSONValue, ...]]:
    """Two fill values drawn from `values`, one after the other."""
    return st.tuples(values, values)


def _neighbors(width: Literal[16, 32]) -> st.SearchStrategy[tuple[JSONValue, ...]]:
    """A number that a float of `width` bits holds exactly, and the next float64 above it. Both read as the same float of that width, except `-0.0`, whose next float64 reads as `0.0`."""
    return st.floats(allow_nan=False, allow_infinity=False, width=width).map(_with_next)


def _with_next(number: float) -> tuple[JSONValue, ...]:
    return (number, math.nextafter(number, math.inf))


_FAMILIES: list[tuple[JSONValue, st.SearchStrategy[tuple[JSONValue, ...]]]] = [
    *[(dtype, _twice(_FLOAT_COMPONENTS)) for dtype in ("<f2", "<f4", "<f8", ">f4")],
    ("<f2", _neighbors(16)),
    *[(dtype, _neighbors(32)) for dtype in ("<f4", ">f4")],
    (
        "<f8",
        _twice(st.floats(allow_nan=False, allow_infinity=False) | st.integers(-(2**70), 2**70)),
    ),
    *[(dtype, _twice(_COMPLEX)) for dtype in ("<c8", "<c16", ">c8")],
    *[(f"|S{size}", _twice(_base64(_bytes(0, size)))) for size in range(4)],
    *[(f"|V{size}", _twice(_base64(_bytes(size, size)))) for size in range(4)],
    *[(f"{order}U{size}", _twice(_STRINGS)) for order in "<>" for size in range(4)],
    *[(dtype, _twice(_TICKS)) for dtype in ("<M8[ns]", "<m8[10μs]")],
    ([["x", "|u1"], ["y", "|S1"]], _twice(_base64(_bytes(2, 2)))),
    ([["x", [["y", "<U1"]]], ["z", "|u1", [2]]], _twice(_base64(_bytes(6, 6)))),
    ("<i2", _twice(st.integers(-2, 2))),
    ("|b1", _twice(st.booleans())),
]
"""A v2 dtype of each family that stores a fill value in a known number of bytes, and pairs of fill values it takes that are not null."""


def _drawn_twice(
    family: tuple[JSONValue, st.SearchStrategy[tuple[JSONValue, ...]]],
) -> st.SearchStrategy[tuple[JSONValue, JSONValue, JSONValue]]:
    """A dtype, and two fill values it takes. The second is null one time in ten."""
    dtype, pairs = family
    return st.tuples(st.just(dtype), pairs, st.integers(0, 9)).map(_sometimes_null)


def _sometimes_null(
    drawn: tuple[JSONValue, tuple[JSONValue, ...], int],
) -> tuple[JSONValue, JSONValue, JSONValue]:
    dtype, (one, other), chance = drawn
    return (dtype, one, None if chance == 0 else other)


def _stored(dtype: JSONValue, value: JSONValue) -> object:
    """What NumPy stores in one item of an array of `dtype` for the fill value `value`, written without the package: the bytes of a float, the padded bytes of a byte string, the padded code points of a string, the ticks of a time. Two fill values are one value exactly when this is equal for both.

    zarr-python 2.18.7 with NumPy 1.26.4 stores the same, with two
    exceptions. It reads a complex fill value as `real + 1j * imag`, which
    loses a negative zero and makes the real part NaN when the imaginary
    part is not finite, where this function keeps the two components as
    NumPy stores a complex. And it does not read an integer too large for
    a float64, which this function reads as an infinity, as the package
    does.
    """
    if value is None or not isinstance(dtype, str):
        return value if value is None else base64.b64decode(str(value))
    code, size = dtype[1], dtype[2:]
    if code == "f":
        return _float_stored(value, int(size))
    if code == "c":
        assert isinstance(value, list)
        return tuple(_float_stored(part, int(size) // 2) for part in value)
    if code == "S":
        return base64.b64decode(str(value)).ljust(int(size), b"\x00")
    if code == "V":
        return base64.b64decode(str(value))
    if code == "U":
        # NumPy makes an array of `U0` an array of `U1`.
        held = max(int(size), 1)
        return str(value)[:held].ljust(held, "\x00")
    if code in "Mm":
        return -(2**63) if value == "NaT" else value
    return (type(value), value)


def _float_stored(value: JSONValue, size: int) -> bytes:
    """The bytes of the float of `size` bytes that NumPy casts `value` to. A number that rounds past the largest such float is an infinity. So is an integer too large for a float64, which NumPy refuses and the package reads as an infinity."""
    code = {2: "e", 4: "f", 8: "d"}[size]
    named = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
    if isinstance(value, str):
        return struct.pack(f">{code}", named[value])
    assert isinstance(value, (int, float))
    try:
        return struct.pack(f">{code}", float(value))
    except OverflowError:
        return struct.pack(f">{code}", -math.inf if value < 0 else math.inf)


@given(st.sampled_from(_FAMILIES).flatmap(_drawn_twice))
@settings(max_examples=3000, deadline=None)
def test_two_fill_values_have_one_canonical_spelling_when_numpy_stores_them_alike(
    drawn: tuple[JSONValue, JSONValue, JSONValue],
) -> None:
    """Two fill values of a v2 dtype have the same canonical spelling exactly when NumPy stores the same item for both. The canonical spelling is itself a fill value the dtype takes, so it can be written to a v2 document, and it is its own canonical spelling. This holds for a number that a narrower float rounds, a number past the largest float, a string longer than its item, padded strings and byte strings, and base64 with unused bits set."""
    dtype, one, other = drawn
    resolved, problems = resolve(dtype, ZarrV2DataTypeDefinition, CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert problems == ()
    spellings = []
    for value in (one, other):
        assert fill_value_problems(resolved, value) == ()
        canonical = canonical_fill_value(resolved, value)
        assert fill_value_problems(resolved, canonical) == ()
        assert repr(canonical_fill_value(resolved, canonical)) == repr(canonical)
        spellings.append(repr(canonical))
    alike = _stored(dtype, one) == _stored(dtype, other)
    written_alike = json.dumps(one) == json.dumps(other)
    event(
        f"{resolved.name}: "
        + ("two values" if not alike else "one spelling" if written_alike else "two spellings")
    )
    assert (spellings[0] == spellings[1]) is alike


def _read(value: object) -> tuple[type, list[tuple[Loc, str]]]:
    resolved, problems = resolve(value, ZarrV2DataTypeDefinition, CONTEXT, ("dtype",))
    return type(resolved), [(p.loc, p.kind) for p in problems]


@pytest.mark.parametrize(
    ("value", "family", "canonical"),
    [
        ("|b1", "bool", "|b1"),
        ("<b1", "bool", "|b1"),
        ("|i1", "int", "|i1"),
        ("<i2", "int", "<i2"),
        (">i4", "int", ">i4"),
        ("<i8", "int", "<i8"),
        ("|u1", "uint", "|u1"),
        (">u8", "uint", ">u8"),
        ("<f2", "float", "<f2"),
        ("<f4", "float", "<f4"),
        (">f8", "float", ">f8"),
        ("<c8", "complex", "<c8"),
        (">c16", "complex", ">c16"),
        ("|S0", "bytes", "|S0"),
        ("|S12", "bytes", "|S12"),
        ("<S3", "bytes", "|S3"),
        ("<U5", "str", "<U5"),
        (">U0", "str", ">U0"),
        ("|V8", "void", "|V8"),
        ("|O", "object", "|O"),
        ("<O", "object", "|O"),
        ("<M8[ns]", "datetime64", "<M8[ns]"),
        (">M8[10s]", "datetime64", ">M8[10s]"),
        ("<M8[μs]", "datetime64", "<M8[us]"),
        ("<M8[generic]", "datetime64", "<M8[generic]"),
        ("<m8[D]", "timedelta64", "<m8[D]"),
        (">m8[2generic]", "timedelta64", ">m8[2generic]"),
        ([["x", "<f4"], ["y", "<i4", [2]]], "struct", (("x", "<f4"), ("y", "<i4", (2,)))),
        ([["r", "|u1"], ["s", [["t", "<f4"]]]], "struct", (("r", "|u1"), ("s", (("t", "<f4"),)))),
        # NumPy names the padding fields of an aligned struct "", and zarr 2.x writes them.
        (
            [["a", "|i1"], ["", "|V3"], ["b", "<i4"], ["", "|V3"]],
            "struct",
            (("a", "|i1"), ("", "|V3"), ("b", "<i4"), ("", "|V3")),
        ),
        # `np.dtype([])`, which zarr 2.x writes and reads back.
        ([], "struct", ()),
    ],
)
def test_every_family_reads_its_typestrs(value: object, family: str, canonical: object) -> None:
    """Each typestr of a family is read by the family's definition. Its canonical spelling is the typestr NumPy writes: `|` for a type of one byte or with no byte order, and `us` for a microsecond unit. A records array is read as `struct`, and the type of each record is read too. A records array may be empty."""
    resolved, problems = resolve(value, ZarrV2DataTypeDefinition, CONTEXT)
    assert isinstance(resolved, AcceptedDeclaration)
    assert resolved.definition.name == family
    assert problems == ()
    assert canonical_of(resolved, problems) == canonical


@pytest.mark.parametrize("value", ["<e2", "<T16", "|a1"])
def test_a_type_code_the_spec_does_not_list_is_unclaimed(value: str) -> None:
    """A typestr whose type code is not listed in the v2 spec is filed under its own name, which no definition in the context claims. It is read as `UnclaimedDeclaration` with no problem, and written back unchanged."""
    resolved, problems = resolve(value, ZarrV2DataTypeDefinition, CONTEXT)
    assert isinstance(resolved, UnclaimedDeclaration)
    assert problems == ()
    assert resolved.to_json() == value


@pytest.mark.parametrize(
    ("value", "at"),
    [
        ("float32", ("dtype",)),
        ("<f", ("dtype",)),
        ("|S", ("dtype",)),
        ("<b2", ("dtype",)),
        ("<i3", ("dtype",)),
        ("|i4", ("dtype",)),
        ("<f16", ("dtype",)),
        ("|f4", ("dtype",)),
        ("<c4", ("dtype",)),
        ("<f4[ns]", ("dtype",)),
        ("<M8", ("dtype",)),
        ("<M4[ns]", ("dtype",)),
        ("<M8[ns][s]", ("dtype",)),
        ("<M8[x]", ("dtype",)),
        ("|O4", ("dtype",)),
        ([["x", "<f4"], ["x", "<i4"]], ("dtype", 1, 0)),
        ([["x", "float32"]], ("dtype", 0, 1)),
        ([["x", "<f4", [-1]]], ("dtype", 0, 2, 0)),
        ([["x"]], ("dtype", 0)),
        ([["x", "<f4", [2], 0]], ("dtype", 0)),
        ([["r", "|u1"], ["s", [["t", "float32"]]]], ("dtype", 1, 1, 0, 1)),
        ([[5, "<f4"]], ("dtype", 0, 0)),
        ("struct", ("dtype",)),
        ([["x", "struct"]], ("dtype", 0, 1)),
    ],
    ids=[
        "no-typestr",
        "no-size",
        "no-size-bytes",
        "bool-size",
        "int-size",
        "int-order",
        "float-size",
        "float-order",
        "complex-size",
        "float-unit",
        "time-no-unit",
        "time-size",
        "two-units",
        "bad-unit",
        "object-size",
        "duplicate-name",
        "record-type",
        "record-shape",
        "short-record",
        "long-record",
        "nested-record-type",
        "record-name",
        "struct-string",
        "record-struct-string",
    ],
)
def test_error_a_typestr_the_family_does_not_take_is_a_problem(value: object, at: Loc) -> None:
    """A typestr with a size, byte order or unit that its family does not accept is refused with one `invalid_value` problem, located at the declaration. A struct's problems are located at the record and the position inside it, where the document writes them. If a record's type is refused, the problem is reported there and the struct is still read."""
    kind, problems = _read(value)
    assert kind is RefusedDeclaration or len(at) > 1
    assert next(loc for loc, _ in problems) == at
    if isinstance(value, str):
        # A typestr is one token: one wrong value, never a key a reader may skip.
        assert problems == [(at, "invalid_value")]
    # Each location is in the document, so a tool can point at it.
    assert value_at({"dtype": value}, at) is not UNSET


def test_error_a_str_typestr_without_a_byte_order_states_its_size_in_bytes() -> None:
    """`|U1` is refused, because a `U` type always has a byte order. The size in a `U` typestr counts code points, so the message gives the type's size in bytes, four per code point."""
    _, problems = resolve("|U1", ZarrV2DataTypeDefinition, CONTEXT)
    assert [p.message for p in problems] == [
        "expected a byte order '<' or '>' for a type of 4 bytes, got '|'"
    ]


@pytest.mark.parametrize(("value", "example"), [("<M8", "'<M8[ns]'"), ("<m8", "'<m8[ns]'")])
def test_error_a_time_typestr_without_a_unit_is_refused_with_an_example_of_its_own_family(
    value: str, example: str
) -> None:
    """`<M8` and `<m8` are refused as a dtype, because the v2 spec requires a unit. The unit is a part of the typestr, so the typestr is an `invalid_value`, not a missing key. The message gives an example with a unit of the same family: a datetime for `M`, a timedelta for `m`."""
    _, problems = resolve(value, ZarrV2DataTypeDefinition, CONTEXT)
    assert [(p.kind, example in p.message) for p in problems] == [("invalid_value", True)]


@pytest.mark.parametrize(
    ("dtype", "value", "canonical"),
    [
        ("|b1", True, True),
        ("|b1", None, None),
        ("<i2", -32768, -32768),
        ("<u2", 65535, 65535),
        ("<i8", None, None),
        ("<f4", 0, 0.0),
        ("<f4", 1.5, 1.5),
        # A number is spelled as the float of the dtype's width holds it, as
        # zarr-python 2.18.7 writes it back.
        ("<f4", 0.1, 0.10000000149011612),
        ("<f4", 0.10000000149011612, 0.10000000149011612),
        ("<f4", 16777217, 16777216.0),
        ("<f4", 1e39, "Infinity"),
        ("<f4", -1e39, "-Infinity"),
        (">f4", 0.1, 0.10000000149011612),
        ("<f2", 0.1, 0.0999755859375),
        ("<f2", 1e6, "Infinity"),
        ("<f8", 0.1, 0.1),
        ("<c8", [0.1, 0], (0.10000000149011612, 0.0)),
        ("<f8", "NaN", "NaN"),
        ("<f2", "-Infinity", "-Infinity"),
        ("<c8", [1, "Infinity"], (1.0, "Infinity")),
        ("|S3", "YWJj", "YWJj"),
        ("|S3", None, None),
        # Trailing null bytes are padding, and base64 has one spelling per
        # byte string, as zarr-python 2.18.7 writes both back.
        ("|S3", "YQAA", "YQ=="),
        ("|S3", "YQBi", "YQBi"),
        ("|S1", "QR==", "QQ=="),
        ("<U3", "abc", "abc"),
        # NumPy pads a string with `U+0000` and cuts one that is too long,
        # so these are the strings it stores in an item.
        ("<U3", "a\x00", "a"),
        ("<U2", "abc", "ab"),
        ("<U2", "a\x00b", "a"),
        ("<U3", "\x00a", "\x00a"),
        # NumPy makes an array of `U0` an array of `U1`, so zarr-python
        # 2.18.7 fills a `<U0` array with the first code point.
        ("<U0", "a", "a"),
        ("<U0", "ab", "a"),
        ("<U0", "a\x00", "a"),
        ("<U0", "\x00a", ""),
        ("<U3", None, None),
        ("|V2", "AAA=", "AAA="),
        ("|V2", "AAB=", "AAA="),
        ("|O", {"any": [1, "json"]}, {"any": (1, "json")}),
        ("<M8[ns]", 0, 0),
        ("<M8[ns]", "NaT", "NaT"),
        ("<M8[10μs]", 5, 5),
        ("<m8[s]", -(2**63), "NaT"),
        ([["x", "<f4"]], "AAAAAA==", "AAAAAA=="),
        ([["x", "|u1"]], "QR==", "QQ=="),
    ],
)
def test_every_family_takes_its_fill_values(
    dtype: object, value: object, canonical: object
) -> None:
    """Each family accepts the fill values the v2 spec allows for it, and always accepts `null`: booleans; integers in the type's range; numbers or the named non-finite strings for floats and for each complex component; base64 for bytes, void and struct; a string for str; any JSON for object; and ticks or `NaT` for times. The canonical spelling is one per value, as NumPy stores the value: a number written for a float is the float of the dtype's width that it reads as, base64 is encoded again, the padding of a byte string or a string is dropped, a string is cut to the item's size, and the ticks value of `NaT` is `"NaT"`."""
    resolved, _ = resolve(dtype, ZarrV2DataTypeDefinition, CONTEXT)
    assert fill_value_problems(resolved, value) == ()
    found = canonical_fill_value(resolved, value)
    assert (found, type(found)) == (canonical, type(canonical))


@pytest.mark.parametrize(
    ("dtype", "default"),
    [
        ("|b1", False),
        ("<i2", 0),
        (">u8", 0),
        ("<f4", 0.0),
        ("<c16", (0.0, 0.0)),
        ("|S3", ""),
        ("<U3", ""),
        ("|V3", "AAAA"),
        ("<M8[ns]", "NaT"),
        ("<m8[10s]", "NaT"),
        ([["x", "<f4"], ["y", "|b1"]], "AAAAAAA="),
        ([["x", "<i2", [2]]], "AAAAAA=="),
        ("|O", UNSET),
    ],
)
def test_every_family_has_a_default_fill_value_it_takes(dtype: object, default: object) -> None:
    """Each family's default fill value is the value zarr-python uses for it, and one the family takes: zero, `false`, the empty string, null bytes of the item's size, or `NaT`, which zarr-python writes as the ticks value of not-a-time. `|O` has none, since its values may be of any type: zarr-python writes `""` for one its filter makes strings, which the dtype alone does not say."""
    resolved, _ = resolve(dtype, ZarrV2DataTypeDefinition, CONTEXT)
    found = default_fill_value(resolved)
    assert (found, type(found)) == (default, type(default))
    if found is not UNSET:
        assert fill_value_problems(resolved, found) == ()


@pytest.mark.parametrize(
    ("dtype", "value", "at"),
    [
        ("|b1", 1, ()),
        ("<i2", 32768, ()),
        ("<u1", -1, ()),
        ("<i4", "NaN", ()),
        ("<f4", "nan", ()),
        ("<f4", "0x7fc00000", ()),
        ("<c8", [1, 2, 3], ()),
        ("<c8", ["x", 1], (0,)),
        # A non-finite value is written by its name, not as a number.
        ("<f8", math.nan, ()),
        ("<f2", -math.inf, ()),
        ("<c16", [0.0, math.inf], (1,)),
        ("|S3", "not base64!", ()),
        ("|S3", [1, 2, 3], ()),
        ("<U3", 3, ()),
        ("<M8[ns]", 1.5, ()),
        ("<M8[ns]", "nat", ()),
        ([["x", "<f4"]], {"x": 1.0}, ()),
    ],
)
def test_error_a_fill_value_the_family_does_not_take_is_a_problem(
    dtype: object, value: object, at: Loc
) -> None:
    """A fill value outside the shape or range its family accepts is reported, at the value or at the wrong component. A v2 float does not accept a hex string, and a struct's fill value is the base64 of the record, not an object of fields."""
    resolved, _ = resolve(dtype, ZarrV2DataTypeDefinition, CONTEXT)
    problems = fill_value_problems(resolved, value, ("fill_value",))
    assert len(problems) != 0
    assert problems[0].loc == ("fill_value", *at)


def test_error_a_float_fill_value_string_that_is_not_a_named_value_names_every_choice() -> None:
    """A string fill value for a float dtype that is not a named non-finite value is refused with a message that names every fill value a float takes, numbers and null included, as for a value of another JSON type."""
    resolved, _ = resolve("<f4", ZarrV2DataTypeDefinition, CONTEXT)
    expected = 'expected a number or one of ["-Infinity", "Infinity", "NaN"] or null, got '
    (string,) = fill_value_problems(resolved, "abc")
    (array,) = fill_value_problems(resolved, [1])
    assert string.message == f'{expected}"abc"'
    assert array.message == f"{expected}[1]"


def test_every_family_has_an_example() -> None:
    """Every definition in `DATA_TYPES_V2` has an example above, so no definition goes untested."""
    names = {definition.name for definition in DATA_TYPES_V2}
    assert names == {
        "bool",
        "int",
        "uint",
        "float",
        "complex",
        "bytes",
        "str",
        "void",
        "datetime64",
        "timedelta64",
        "object",
        "struct",
    }


def test_error_a_struct_record_s_problem_holds_the_value_the_document_writes_there() -> None:
    """A problem in a record is located in the document, so it carries the value written there as its `input`."""
    _, problems = resolve([["x", "float32"]], ZarrV2DataTypeDefinition, CONTEXT, ("dtype",))
    assert [(p.loc, p.input) for p in problems] == [(("dtype", 0, 1), "float32")]


def test_a_struct_record_type_sits_where_the_document_writes_it() -> None:
    """`declarations_of` places a record's type where the document writes it, `("dtype", 0, 1)`: under neither a `configuration` key nor a `fields` key, which a v2 document does not have."""
    resolved, _ = resolve(
        [["a", "<i0"], ["b", "<f4"]], ZarrV2DataTypeDefinition, CONTEXT, ("dtype",)
    )
    assert [loc for loc, _ in declarations_of(resolved, ("dtype",))] == [
        ("dtype",),
        ("dtype", 0, 1),
        ("dtype", 1, 1),
    ]


@pytest.mark.parametrize(
    ("dtype", "value", "named"),
    [
        ("<f8", math.nan, "NaN"),
        (">f4", math.inf, "Infinity"),
        ("<f2", -math.inf, "-Infinity"),
        ("<c16", [math.nan, 1.5], ("NaN", 1.5)),
        ("<c8", [0.0, -math.inf], (0.0, "-Infinity")),
        # Nothing to write by name.
        ("<f8", 1.5, UNSET),
        ("<f8", "NaN", UNSET),
        ("<f8", None, UNSET),
        ("<c16", None, UNSET),
        ("<c16", [1.0, "Infinity"], UNSET),
        ("<i4", 1, UNSET),
        ([["a", "<f8"]], None, UNSET),
    ],
)
def test_a_fill_value_s_named_spelling_writes_each_number_its_family_names(
    dtype: JSONValue, value: object, named: object
) -> None:
    resolved, found = resolve(dtype, ZarrV2DataTypeDefinition, CONTEXT)
    assert found == ()
    written = named_fill_value(resolved, value)
    if named is UNSET:
        assert written is UNSET
        return
    assert written == named
    assert fill_value_problems(resolved, written) == ()


def test_a_float_fill_value_past_the_largest_of_its_width_reads_as_an_infinity() -> None:
    """A float fill value that is too large for a float of the dtype's width (`<f4` past float32, `<f2` past float16, written as an integer or a float) becomes the infinity of the same sign. This matches how the v3 float types read it and how NumPy stores it. It applies to a float and to each component of a complex. `read_array_metadata_v2` reads it without problems, and the model equals one written with `"Infinity"`."""
    from zarr_metadata.model import ZarrV2ArrayMetadata, read_array_metadata_v2

    cases: list[tuple[str, JSONValue, JSONValue]] = [
        ("<f8", 10**400, "Infinity"),
        ("<f8", -(10**400), "-Infinity"),
        ("<f4", 10**39, "Infinity"),
        ("<f4", 1e39, "Infinity"),
        ("<f4", -(2**128), "-Infinity"),
        ("<f2", 70000, "Infinity"),
        ("<f2", 10**309, "Infinity"),
        ("<c16", [10**400, 0], ["Infinity", 0.0]),
        ("<c8", [10**39, -1e39], ["Infinity", "-Infinity"]),
    ]
    for dtype, huge, named in cases:
        written = ZarrV2ArrayMetadata.create_default(dtype=dtype, fill_value=huge)
        assert written == ZarrV2ArrayMetadata.create_default(dtype=dtype, fill_value=named)
        assert read_array_metadata_v2(written.to_json()).problems == ()


@pytest.mark.parametrize(
    ("dtype", "fill_value", "accepted"),
    [
        ("|V4", "AQIDBA==", True),
        ("|V4", "AQ==", False),
        ("|S5", "AQID", True),
        ("|S5", "AQIDBAUG", False),
        ([["a", "<i4"], ["b", "<f8"]], "AAAAAAAAAAAAAAAA", True),
        ([["a", "<i4"], ["b", "<f8"]], "AA==", False),
        ([["a", "<i4", [2]], ["b", "<M8[ns]"]], "AAAAAAAAAAAAAAAAAAAAAA==", True),
        ([["a", "<i4", [2]], ["b", "<M8[ns]"]], "AAAAAAAAAAAAAAAA", False),
        ([["a", [["x", "<i2"], ["y", "<i2"]]], ["b", "|V1"]], "AAAAAAA=", True),
        ([["a", "|O"]], "AA==", True),
        # As zarr-python 2.18 writes `('1', True)`: three code points of four bytes, and a bool.
        ([["s", "<U3"], ["v", "|b1"]], "MQAAAAAAAAAAAAAAAQ==", True),
        ([["s", "<U3"], ["v", "|b1"]], "AAAAAA==", False),
        ([["s", ">U2"]], "AAAAMQAAAAA=", True),
        ([["a", [["s", "<U2"]]], ["b", "|u1"]], "AAAAAAAAAAAA", True),
        ([["a", [["s", "<U2"]]], ["b", "|u1"]], "AAAA", False),
        ([["s", "<U1", [3]]], "AAAAAAAAAAAAAAAA", True),
        ([], "", True),
        ([], "AA==", False),
        ([], None, True),
        ([["a", []], ["b", "<i4"]], "AAAAAA==", True),
        ([["a", []], ["b", "<i4"]], "AAAAAAA=", False),
    ],
    ids=[
        "void",
        "void-short",
        "bytes",
        "bytes-long",
        "struct",
        "struct-short",
        "subarray",
        "subarray-short",
        "nested-struct",
        "object-field-unknown",
        "str-field",
        "str-field-counted-in-code-points",
        "big-endian-str-field",
        "nested-str-field",
        "nested-str-field-counted-in-code-points",
        "str-subarray",
        "empty-struct",
        "empty-struct-long",
        "empty-struct-null",
        "empty-struct-field",
        "empty-struct-field-long",
    ],
)
def test_a_base64_fill_value_is_as_long_as_its_item(
    dtype: JSONValue, fill_value: str | None, accepted: bool
) -> None:
    """A void or struct fill value must decode to exactly the item size, or be null. A record's size is the sum of its fields' sizes, each multiplied by the product of its subarray shape, including nested structs. A `U` field's size counts code points, of four bytes each, and a struct with no fields takes no bytes, also as the field of another struct. A byte string's fill value must decode to at most the item size, because NumPy pads a shorter one. A record with a field of no fixed size (`|O`) is not checked. zarr-python 3 fails to open an array whose fill value has a different size."""
    from zarr_metadata.model import ZarrV2ArrayMetadata, read_array_metadata_v2

    document = {
        **ZarrV2ArrayMetadata.create_default(shape=(4,), chunks=(2,)).to_json(),
        "dtype": dtype,
        "fill_value": fill_value,
    }
    found = read_array_metadata_v2(document).problems
    assert (len(found) == 0) is accepted, [p.message for p in found]
    if not accepted:
        assert [(p.loc, p.kind) for p in found] == [(("fill_value",), "invalid_value")]


def test_struct_item_size_ignores_custom_dtype_with_fields_key() -> None:
    """A custom v2 data type whose configuration happens to declare `'fields'` does not crash `struct._item_size`."""
    from typing_extensions import TypedDict

    from zarr_metadata.v2.data_type.struct import _item_size

    class _CustomConfig(TypedDict, closed=True):
        byteorder: str
        fields: int

    custom = ZarrV2DataTypeDefinition(name="float", configuration=_CustomConfig)
    with_fields = AcceptedDeclaration(
        json="<f4",
        name="<f4",
        definition=custom,
        configuration={"byteorder": "<", "fields": 3},
    )
    assert _item_size(with_fields) == 4
