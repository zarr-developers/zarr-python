"""The checker: parsers compiled from annotations for the shapes that JSON values take.

These tests use the checker on its own, without any declaration. A
leaf stands in for whatever a caller adds (the definition layer adds the
shape of a member that holds another declaration), and `no_leaf` adds
nothing.
"""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import json
import math
import pkgutil
import re
import sys
import textwrap
import types
from collections import UserList
from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Generic,
    Literal,
    NewType,
    NotRequired,
    Required,
    TypeVar,
    cast,
)

import pydantic
import pytest
from annotated_types import (
    BaseMetadata,
    Ge,
    Gt,
    Interval,
    Le,
    Len,
    Lt,
    MaxLen,
    MinLen,
    MultipleOf,
    Predicate,
    Timezone,
)
from typing_extensions import Doc, ReadOnly, TypeAliasType, TypedDict, is_typeddict

import zarr_metadata.definition
import zarr_metadata.v2
import zarr_metadata.v3
from zarr_metadata._json import JSON_DEPTH
from zarr_metadata._typed_json import (
    Parsed,
    Parser,
    Unread,
    UnreadConstraintError,
    describe,
    no_leaf,
    parser,
    parser_for,
    shape_of,
    typeddict_keys,
    unread_in,
)
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV3ArrayMetadata,
)
from zarr_metadata.typed_json import (
    JSONValue,
    Loc,
    Pattern,
    check,
)
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.data_type import ZarrV2DataTypeMetadata
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.data_type.float32 import Float32FillValue

if TYPE_CHECKING:
    from _pytest.mark import ParameterSet

Level = NewType("Level", int)
Width = TypeAliasType("Width", int)


class Color(StrEnum):
    RED = "red"


class Size(IntEnum):
    LARGE = 3


class Options(TypedDict, closed=True):
    level: int
    note: NotRequired[str]
    tag: ReadOnly[NotRequired[str]]


class WithExtras(TypedDict, extra_items=int):
    level: int


class Open(TypedDict, closed=False):
    level: int


class Small(TypedDict, closed=True):
    x: int


class Large(TypedDict, closed=True):
    x: int
    y: int


class Tree(TypedDict, closed=True):
    label: str
    children: tuple[Tree, ...]


class GzipLevel(TypedDict, closed=True):
    level: int


class Gzip(TypedDict, closed=True):
    name: Literal["gzip"]
    configuration: GzipLevel


class Blosc(TypedDict, closed=True):
    name: Literal["blosc"]
    configuration: Options


class Pair(TypedDict, closed=True):
    a: int
    b: int


class Triple(TypedDict, closed=True):
    a: str
    b: str
    c: str


class Option1(TypedDict, closed=False):
    one: NotRequired[int]


class Option2(TypedDict, closed=False):
    two: NotRequired[tuple[int, ...]]


def _read(annotation: object, value: object) -> Parsed:
    return parser(annotation, no_leaf)(value, ())


def _found(parsed: Parsed) -> list[tuple[Loc, str]]:
    return [(found.loc, found.kind) for found in parsed[1]]


@pytest.mark.parametrize(
    ("annotation", "value", "parsed"),
    [
        (int, 3, 3),
        (float, 3, 3),
        (float, 2.5, 2.5),
        (bool, True, True),
        (str, "x", "x"),
        (None, None, None),
        (Literal["a", "b"], "a", "a"),
        (Literal[1, 2], 2, 2),
        (tuple[int, ...], [1, 2], (1, 2)),
        (tuple[int, str], (1, "a"), (1, "a")),
        (tuple[str | None, ...], ["a", None], ("a", None)),
        (int | str, "a", "a"),
        (Mapping[str, int], {"k": 1}, {"k": 1}),
        (JSONValue, {"any": [1, None]}, {"any": (1, None)}),
        (Level, 5, 5),
        (Width, 5, 5),
    ],
    ids=[
        "int",
        "number-from-int",
        "number",
        "bool",
        "str",
        "null",
        "literal-str",
        "literal-int",
        "sequence",
        "fixed-tuple",
        "sequence-of-optional",
        "union",
        "mapping",
        "json",
        "newtype",
        "alias",
    ],
)
def test_a_value_of_the_shape_reads_as_itself(
    annotation: object, value: object, parsed: object
) -> None:
    # The shapes JSON values take, and no others, each compiled once from its
    # annotation. An array is returned as a tuple, also inside a JSON value;
    # other values unchanged.
    assert _read(annotation, value) == (parsed, ())


@pytest.mark.parametrize(
    ("annotation", "value", "parsed"),
    [
        (str, Color.RED, "red"),
        (int, Size.LARGE, 3),
        (Literal["red"], Color.RED, "red"),
        (Literal[3], Size.LARGE, 3),
        (tuple[int, ...], UserList([1, 2]), (1, 2)),
        (tuple[str, int], UserList([Color.RED, Size.LARGE]), ("red", 3)),
        (str | tuple[str, ...], UserList([Color.RED]), ("red",)),
        (Mapping[str, int], types.MappingProxyType({"a": Size.LARGE}), {"a": 3}),
        (JSONValue, {"a": UserList([Color.RED])}, {"a": ("red",)}),
        (JSONValue, [math.inf], (math.inf,)),
        (Mapping[str, JSONValue], {"a": math.nan}, {"a": math.nan}),
        (float, -math.inf, -math.inf),
    ],
    ids=[
        "str-enum",
        "int-enum",
        "literal-of-a-str-enum",
        "literal-of-an-int-enum",
        "sequence",
        "fixed-tuple",
        "union",
        "mapping-proxy",
        "json",
        "non-finite",
        "non-finite-in-a-mapping",
        "non-finite-number",
    ],
)
def test_a_value_as_a_document_holds_it_reads_as_its_json(
    annotation: object, value: object, parsed: object
) -> None:
    # A parser refines what it reads: a value that stands for JSON reads as
    # that JSON. A number need not be finite: whether JSON text may hold it
    # is for the routines that write it.
    typed, found = _read(annotation, value)
    assert found == ()
    # Compared as JSON text, so that NaN equals itself and a type is checked.
    assert json.dumps(typed) == json.dumps(parsed)
    assert type(typed) is type(parsed)


def test_error_an_array_past_the_levels_is_refused_where_it_sits() -> None:
    # Counted from the root: the location says how deep the value already is.
    deep = parser(tuple[int, ...], no_leaf)([1], (0,) * JSON_DEPTH)
    assert _found(deep) == [((0,) * JSON_DEPTH, "invalid_value")]


@pytest.mark.parametrize(
    ("annotation", "value", "loc", "kind"),
    [
        (int, True, (), "invalid_type"),
        (int, 2.0, (), "invalid_type"),
        (float, "2", (), "invalid_type"),
        (str, 1, (), "invalid_type"),
        (None, 0, (), "invalid_type"),
        (Literal["a"], "b", (), "invalid_value"),
        (Literal[1], True, (), "invalid_type"),
        (Literal["0.5"], 0.5, (), "invalid_type"),
        (tuple[int, ...], (1, "x"), (1,), "invalid_type"),
        (tuple[int, ...], 5, (), "invalid_type"),
        (int | str, 2.5, (), "invalid_type"),
        (Mapping[str, int], {"k": "v"}, ("k",), "invalid_type"),
        (JSONValue, {"k": object()}, ("k",), "invalid_type"),
        (
            Blosc | Gzip,
            {"name": "gzip", "configuration": {"level": "x"}},
            ("configuration", "level"),
            "invalid_type",
        ),
        (Blosc | Gzip, {"name": "zstd", "configuration": {}}, ("name",), "invalid_value"),
        (Blosc | Gzip, {"name": 5, "configuration": {}}, ("name",), "invalid_type"),
        (Blosc | Gzip, {"configuration": {}}, ("name",), "missing_key"),
        (Triple | Pair, {"a": 1, "b": "x"}, ("b",), "invalid_type"),
    ],
    ids=[
        "bool-is-not-int",
        "float-is-not-int",
        "str-is-not-number",
        "int-is-not-str",
        "zero-is-not-null",
        "literal-other",
        "literal-bool-is-not-int",
        "literal-of-another-type",
        "element",
        "not-a-sequence",
        "no-branch",
        "mapping-value",
        "not-json",
        "a-tag-picks-the-branch-that-reports",
        "a-tag-no-branch-has",
        "a-tag-of-another-type",
        "a-tag-missing",
        "untagged-the-closest-branch-reports",
    ],
)
def test_error_a_value_of_another_shape_is_located(
    annotation: object, value: object, loc: Loc, kind: str
) -> None:
    parsed, problems = _read(annotation, value)
    assert parsed == value
    assert [(problem.loc, problem.kind) for problem in problems] == [(loc, kind)]


@pytest.mark.parametrize(
    ("annotation", "value", "parsed", "found"),
    [
        (Options, {"level": 1}, {"level": 1}, []),
        (Options, {"note": "n", "level": 1}, {"note": "n", "level": 1}, []),
        (Options, {"level": 1, "extra": 2}, {"level": 1}, [(("extra",), "unknown_key")]),
        (WithExtras, {"level": 1, "more": 2}, {"level": 1, "more": 2}, []),
        (
            WithExtras,
            {"level": 1, "more": "two"},
            {"level": 1, "more": "two"},
            [(("more",), "invalid_type")],
        ),
        (Open, {"level": 1, "more": [2]}, {"level": 1, "more": (2,)}, []),
        (Small | Large, {"x": 1, "y": 2}, {"x": 1, "y": 2}, []),
        (Small | Large, {"x": 1, "z": 2}, {"x": 1}, [(("z",), "unknown_key")]),
        (Option1 | Option2, {"two": [1]}, {"two": (1,)}, []),
        (
            Tree,
            {"label": "a", "children": [{"label": "b", "children": []}]},
            {"label": "a", "children": ({"label": "b", "children": ()},)},
            [],
        ),
        (
            Tree,
            {"label": "a", "children": [{"label": 1, "children": []}]},
            {"label": "a", "children": ({"label": 1, "children": ()},)},
            [(("children", 0, "label"), "invalid_type")],
        ),
    ],
    ids=[
        "closed",
        "closed-keeps-the-order-keys-came-in",
        "closed-leaves-an-unknown-key-out",
        "extra-items",
        "extra-items-of-the-wrong-type",
        "open",
        "union-takes-the-branch-that-accepts",
        "union-falls-back-to-the-first-that-tried",
        "union-takes-the-branch-declaring-the-most-keys",
        "recursive",
        "recursive-located",
    ],
)
def test_an_object_reads_as_what_its_typeddict_admits(
    annotation: object, value: object, parsed: dict[str, object], found: list[tuple[Loc, str]]
) -> None:
    # The result is a new dict of the keys the type allows, in input order.
    # A closed TypedDict reports a key it does not declare and leaves it
    # out. `extra_items` gives the type of every other key. An open
    # TypedDict keeps other keys.
    result = _read(annotation, value)
    assert result[0] == parsed
    assert list(cast_dict(result[0])) == list(parsed)
    assert _found(result) == found


def cast_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def test_error_a_typed_dict_misses_a_required_key() -> None:
    value, problems = parser(Options, no_leaf)({"note": "n"}, ())
    assert value == {"note": "n"}
    assert [(problem.loc, problem.kind) for problem in problems] == [(("level",), "missing_key")]


# --- a TypedDict, read as the typing spec defines it -----------------------

_PRELUDE = """\
from typing import Annotated, Generic, NotRequired, Required, TypeVar
from typing_extensions import Never, ReadOnly
from {typeddicts} import TypedDict
V = TypeVar("V")
"""

_modules = itertools.count()

_TYPING_TAKES_PEP_728 = sys.version_info >= (3, 15)
"""Whether `typing.TypedDict` takes `closed=` and `extra_items=`, as `typing_extensions` does."""


def _declared(
    source: str,
    *,
    postponed: bool,
    monkeypatch: pytest.MonkeyPatch,
    typeddicts: str = "typing_extensions",
) -> types.ModuleType:
    """The module defined by `source`, written with or without `from __future__ import annotations`.

    The module is registered in `sys.modules`, because a string annotation
    is resolved in the module where its class was defined. `typeddicts` is
    the module that provides the `TypedDict` used in the declaration.
    """
    name = f"tests._typeddicts_{next(_modules)}"
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    header = "from __future__ import annotations\n" if postponed else ""
    text = header + _PRELUDE.format(typeddicts=typeddicts) + textwrap.dedent(source)
    exec(text, module.__dict__)  # noqa: S102 - the declaration under test
    return module


_DECLARATIONS = [
    pytest.param(
        """
            class T(TypedDict, closed=True):
                a: int
                b: NotRequired[int]
                c: ReadOnly[NotRequired[str]]
                d: Annotated[NotRequired[int], 'meta']
        """,
        {"a", "b", "c", "d"},
        {"a"},
        "Never",
        True,
        id="qualifiers-in-any-order",
    ),
    pytest.param(
        """
            class T(TypedDict, total=False, closed=True):
                a: int
                b: Required[int]
                c: Annotated[Required[int], 'meta']
        """,
        {"a", "b", "c"},
        {"b", "c"},
        "Never",
        True,
        id="total-false-and-required",
    ),
    pytest.param(
        """
            class Base(TypedDict, total=False):
                a: int
                b: Required[int]
            class T(Base, closed=True):
                c: int
                d: NotRequired[int]
        """,
        {"a", "b", "c", "d"},
        {"b", "c"},
        "Never",
        True,
        id="totality-is-per-class",
    ),
    pytest.param(
        """
            class Base(TypedDict):
                a: ReadOnly[NotRequired[int]]
            class T(Base):
                a: ReadOnly[int]
        """,
        {"a"},
        {"a"},
        "object",
        False,
        id="read-only-key-required-by-a-subclass",
    ),
    pytest.param(
        """
            class Base(TypedDict):
                a: ReadOnly[int | str]
                b: ReadOnly[NotRequired[int]]
            class T(Base):
                a: ReadOnly[int]
                b: ReadOnly[Required[int]]
        """,
        {"a", "b"},
        {"a", "b"},
        "object",
        False,
        id="read-only-keys-narrowed",
    ),
    pytest.param(
        """
            class Base(TypedDict, total=False):
                a: int
            class T(Base):
                a: int
        """,
        {"a"},
        {"a"},
        "object",
        False,
        id="redeclared-by-a-total-subclass",
    ),
    pytest.param(
        """
            class T(TypedDict, total=False):
                a: Annotated['Annotated[Required[str], "x"]', "y"]
                b: str
        """,
        {"a", "b"},
        {"a"},
        "object",
        False,
        id="a-qualifier-quoted-inside-annotated",
    ),
    pytest.param(
        """
            T = TypedDict("T", {"class": int, "that's": NotRequired[str], "": ReadOnly[bool]})
        """,
        {"class", "that's", ""},
        {"class", ""},
        "object",
        False,
        id="functional-syntax-with-keys-that-are-not-names",
    ),
    pytest.param(
        "class T(TypedDict):\n    a: int\n",
        {"a"},
        {"a"},
        "object",
        False,
        id="open-by-default",
    ),
    pytest.param(
        "class T(TypedDict, closed=False):\n    a: int\n",
        {"a"},
        {"a"},
        "object",
        True,
        id="open-when-said",
    ),
    pytest.param(
        "class T(TypedDict, extra_items=int):\n    a: int\n",
        {"a"},
        {"a"},
        "int",
        True,
        id="extra-items",
    ),
    pytest.param(
        "class T(TypedDict, extra_items='int'):\n    a: int\n",
        {"a"},
        {"a"},
        "int",
        True,
        id="extra-items-written-as-a-string",
    ),
    pytest.param(
        "class T(TypedDict, extra_items='tuple[T, ...]'):\n    a: int\n",
        {"a"},
        {"a"},
        "tuple[T, ...]",
        True,
        id="extra-items-naming-its-own-class",
    ),
    pytest.param(
        "class T(TypedDict, extra_items=ReadOnly[str]):\n    a: int\n",
        {"a"},
        {"a"},
        "str",
        True,
        id="extra-items-read-only",
    ),
    pytest.param(
        """
            class Base(TypedDict, closed=True):
                a: int
            class T(Base):
                pass
        """,
        {"a"},
        {"a"},
        "Never",
        True,
        id="closed-is-inherited",
    ),
    pytest.param(
        """
            class Base(TypedDict, extra_items=ReadOnly[int]):
                a: int
            class T(Base):
                b: NotRequired[int]
        """,
        {"a", "b"},
        {"a"},
        "int",
        True,
        id="extra-items-are-inherited",
    ),
    pytest.param(
        """
            class Base(TypedDict, extra_items=int):
                a: int
            class Left(Base):
                pass
            class Right(Base):
                pass
            class T(Left, Right):
                pass
        """,
        {"a"},
        {"a"},
        "int",
        True,
        id="a-diamond-over-extra-items",
    ),
    pytest.param(
        """
            class Base(TypedDict):
                a: int
            class T(Base, closed=True):
                pass
        """,
        {"a"},
        {"a"},
        "Never",
        True,
        id="a-subclass-closes-an-open-base",
    ),
    pytest.param(
        """
            class Base(TypedDict, closed=False):
                a: int
            class T(Base):
                pass
        """,
        {"a"},
        {"a"},
        "object",
        True,
        id="open-said-by-a-base",
    ),
    pytest.param(
        """
            class G(TypedDict, Generic[V], closed=True):
                a: int
            class T(G[int]):
                pass
        """,
        {"a"},
        {"a"},
        "Never",
        True,
        id="through-a-generic-base",
    ),
    pytest.param(
        """
            class A(TypedDict, closed=True):
                a: int
            class B(TypedDict, closed=True):
                b: NotRequired[int]
            class T(A, B):
                pass
        """,
        {"a", "b"},
        {"a"},
        "Never",
        True,
        id="bases-that-agree",
    ),
    pytest.param(
        """
            class A(TypedDict, closed=False):
                a: int
            class B(TypedDict, closed=True):
                b: int
            class T(A, B):
                pass
        """,
        {"a", "b"},
        {"a", "b"},
        "Never",
        True,
        id="a-closed-base-beside-an-open-one",
    ),
]


def _under_both_typeddicts(declarations: list[ParameterSet]) -> list[ParameterSet]:
    """Each declaration using `typing_extensions.TypedDict`, and also using `typing.TypedDict` where it can express the declaration."""
    both: list[ParameterSet] = []
    for declaration in declarations:
        source = cast("str", declaration.values[0])
        both.append(pytest.param(*declaration.values, "typing_extensions", id=f"{declaration.id}"))
        if _TYPING_TAKES_PEP_728 or ("closed=" not in source and "extra_items=" not in source):
            both.append(pytest.param(*declaration.values, "typing", id=f"{declaration.id}-typing"))
    return both


@pytest.mark.parametrize(
    ("source", "members", "required", "extra_items", "declared", "typeddicts"),
    _under_both_typeddicts(_DECLARATIONS),
)
@pytest.mark.parametrize("postponed", [False, True], ids=["evaluated", "postponed"])
def test_typeddict_keys_follow_the_typing_spec(
    source: str,
    members: set[str],
    required: set[str],
    extra_items: str,
    declared: bool,
    typeddicts: str,
    postponed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # When annotations are strings, as `from __future__ import annotations`
    # writes every annotation, `__required_keys__` does not see a qualifier.
    # Neither does `typing.TypedDict` on 3.11 under `ReadOnly` or
    # `Annotated`. The evaluated annotations do show it, so every spelling
    # of a declaration is read the same way. Openness is inherited, but the
    # runtime does not record that.
    module = _declared(source, postponed=postponed, monkeypatch=monkeypatch, typeddicts=typeddicts)
    keys = typeddict_keys(module.T)
    assert set(keys.members) == members
    assert keys.required == required
    assert keys.extra_items == eval(extra_items, vars(module))
    assert keys.declared is declared


_WRITTEN_WHERE = """
    class _Hidden(TypedDict):
        x: int
    class Base(TypedDict, total=False):
        nested: tuple['_Hidden', ...]
        top: '_Hidden'
        kept: ReadOnly[int | str]
"""


@pytest.mark.parametrize(
    "child_postponed", [False, True], ids=["child-evaluated", "child-postponed"]
)
@pytest.mark.parametrize("base_postponed", [False, True], ids=["base-evaluated", "base-postponed"])
def test_a_key_reads_where_its_class_was_written(
    base_postponed: bool, child_postponed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The subclass's module never imports `_Hidden`, and the runtime ties a
    # string to its module only at the top level of an annotation. Each key
    # is still resolved in the module of the class that declared it.
    base = _declared(_WRITTEN_WHERE, postponed=base_postponed, monkeypatch=monkeypatch)
    child = _declared(
        f"from {base.__name__} import Base\nclass T(Base):\n    own: int\n    kept: ReadOnly[int]\n",
        postponed=child_postponed,
        monkeypatch=monkeypatch,
    )
    assert typeddict_keys(child.T).required == {"kept", "own"}
    value = {"nested": [{"x": 1}], "top": {"x": 2}, "kept": 3, "own": 4}
    assert parser(child.T, no_leaf)(value, ()) == ({**value, "nested": ({"x": 1},)}, ())


@pytest.mark.parametrize(
    "postponed",
    [
        pytest.param(
            False,
            id="evaluated",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 14), reason="an unquoted later name needs PEP 649"
            ),
        ),
        pytest.param(True, id="postponed"),
    ],
)
def test_a_typeddict_may_name_a_class_written_after_it(
    postponed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _declared(
        """
            class T(TypedDict):
                later: NotRequired[Later]
            class Later(TypedDict):
                x: int
        """,
        postponed=postponed,
        monkeypatch=monkeypatch,
    )
    assert parser(module.T, no_leaf)({"later": {"x": 1}}, ()) == ({"later": {"x": 1}}, ())


@pytest.mark.parametrize(
    ("base_source", "postponed"),
    [
        ("Foo = int\nclass Base(TypedDict):\n    x: Foo\n    items: tuple[Foo, ...]\n", True),
        ("Foo = int\nclass Base(TypedDict):\n    x: 'Foo'\n    items: tuple['Foo', ...]\n", False),
    ],
    ids=["postponed", "quoted-by-hand"],
)
def test_a_name_reads_as_the_module_that_wrote_it_means_it(
    base_source: str, postponed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In the subclass's module, `Foo` means something else. The keys are
    # still read as the base class declared them, at the top level of an
    # annotation or nested inside it.
    base = _declared(base_source, postponed=postponed, monkeypatch=monkeypatch)
    child = _declared(
        f"from {base.__name__} import Base\nFoo = str\nclass T(Base):\n    pass\n",
        postponed=True,
        monkeypatch=monkeypatch,
    )
    read = parser(child.T, no_leaf)
    assert read({"x": 1, "items": [2]}, ())[1] == ()
    assert [(found.loc, found.kind) for found in read({"x": "s", "items": ["t"]}, ())[1]] == [
        (("x",), "invalid_type"),
        (("items", 0), "invalid_type"),
    ]


def test_error_a_key_both_required_and_not_required(monkeypatch: pytest.MonkeyPatch) -> None:
    # The spec allows only one; the runtime and other checkers disagree on which wins.
    module = _declared(
        "class T(TypedDict):\n    a: Required[NotRequired[int]]\n",
        postponed=True,
        monkeypatch=monkeypatch,
    )
    with pytest.raises(TypeError, match="T.a: Required and NotRequired both"):
        typeddict_keys(module.T)


def test_error_a_typeddict_whose_runtime_keys_are_not_its_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # If the two disagreed, a key could stop being required without notice.
    module = _declared(
        "class T(TypedDict):\n    a: int\n", postponed=False, monkeypatch=monkeypatch
    )
    monkeypatch.setattr(module.T, "__required_keys__", frozenset({"a", "b"}))
    with pytest.raises(TypeError, match="T: its annotations declare"):
        typeddict_keys(module.T)


def test_error_a_typeddict_whose_bases_disagree_on_other_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _declared(
        """
            class A(TypedDict, closed=True):
                a: int
            class B(TypedDict, extra_items=int):
                b: int
            class T(A, B):
                pass
        """,
        postponed=False,
        monkeypatch=monkeypatch,
    )
    with pytest.raises(TypeError, match="T: its bases disagree"):
        typeddict_keys(module.T)


@pytest.mark.parametrize("name", ["T", "Outer"])
def test_error_a_typeddict_whose_annotations_do_not_resolve(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The error names the TypedDict that holds the annotation, at any depth,
    # not an outer TypedDict whose parser would contain it.
    module = _declared(
        """
            class T(TypedDict):
                a: Missing
            class Outer(TypedDict):
                inner: T
        """,
        postponed=True,
        monkeypatch=monkeypatch,
    )
    with pytest.raises(TypeError, match="T: name 'Missing' is not defined"):
        parser_for(getattr(module, name), no_leaf)


def test_error_a_key_that_does_not_resolve_where_it_was_written_names_its_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # When asked through a subclass in another module, the error names the
    # class that declared the key.
    base = _declared(
        "class Base(TypedDict):\n    items: tuple['Missing', ...]\n",
        postponed=False,
        monkeypatch=monkeypatch,
    )
    child = _declared(
        f"from {base.__name__} import Base\nclass T(Base):\n    own: int\n",
        postponed=False,
        monkeypatch=monkeypatch,
    )
    with pytest.raises(TypeError, match="Base: name 'Missing' is not defined"):
        typeddict_keys(child.T)


def test_error_a_typeddict_written_in_a_function_resolves_only_in_its_module() -> None:
    # This module postpones annotations, and `Local` is not a module-level name here.
    class Local(TypedDict, closed=True):
        x: int

    class Holder(TypedDict, closed=True):
        local: Local

    with pytest.raises(TypeError, match="Holder: name 'Local' is not defined"):
        typeddict_keys(Holder)


T = TypeVar("T")


class Generic_(TypedDict, Generic[T], closed=True):
    x: T


@pytest.mark.parametrize(
    "annotation",
    [set[int], list[int], Literal[b"x"], Generic_, Generic_[int]],
    ids=["set", "list", "literal-bytes", "generic-typeddict", "generic-alias"],
)
def test_error_an_annotation_outside_the_shapes_has_no_parser(annotation: object) -> None:
    assert parser_for(annotation, no_leaf) is None
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        parser(annotation, no_leaf)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the `type` statement is 3.12 syntax")
def test_error_a_type_statement_alias_that_names_what_is_not_defined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `type` statement evaluates its value when it is read. A name in it that is not defined is a `TypeError` naming the alias, as for an alias made with `TypeAliasType`, not a `NameError`."""
    module = _declared("type Flag = Missing | bool\n", postponed=False, monkeypatch=monkeypatch)
    with pytest.raises(TypeError, match="Flag: name 'Missing' is not defined"):
        parser(module.Flag, no_leaf)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the `type` statement is 3.12 syntax")
def test_a_type_statement_alias_may_hold_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _declared(
        "type Nested = int | tuple[Nested, ...]\n", postponed=False, monkeypatch=monkeypatch
    )
    assert parser(module.Nested, no_leaf)([1, [2, [3]]], ()) == ((1, (2, (3,))), ())


def test_a_leaf_is_asked_first_at_every_depth() -> None:
    # The only hook: a caller's own shapes, checked before the built-in ones,
    # inside an array or an object as well as at the top level.
    class Marker:
        pass

    def leaf(annotation: object) -> Parser | None:
        if annotation is not Marker:
            return None

        def parse(value: object, loc: Loc) -> Parsed:
            if isinstance(value, str) and value.startswith("m:"):
                return value[2:], ()
            return value, ((loc, "expected a marker"),)  # pyright: ignore[reportReturnType]

        return parse

    read = parser(tuple[Marker, ...], leaf)
    assert read(["m:a", "m:b"], ()) == (("a", "b"), ())


@pytest.mark.parametrize(
    ("annotation", "shape"),
    [
        (Literal[True], "bool"),
        (Literal[1, 2], "int"),
        (Literal["a", "b"], "str"),
        (Literal[0, "auto"], None),
        (None, "null"),
        (tuple[int, ...], "tuple"),
        (Options, "mapping"),
        (Width, "int"),
        (JSONValue, None),
    ],
)
def test_a_shape_is_what_a_union_dispatches_on(annotation: object, shape: str | None) -> None:
    assert shape_of(annotation) == shape


@pytest.mark.parametrize(
    ("annotation", "value", "message"),
    [
        (Blosc | Gzip, 3, "expected an object, got 3"),
        (Literal["0.5"], 0.5, 'expected "0.5", got 0.5'),
        (Literal["C", "F"], "Q", 'expected one of ["C", "F"], got "Q"'),
        (tuple[str, ...], "nuclei", 'expected an array, got "nuclei"'),
        (str, None, "expected a string, got null"),
        (
            tuple[str, int, int] | tuple[str, int],
            ["a"],
            'expected an array of 2 or 3 elements, got ["a"]',
        ),
        (tuple[str, int, int] | tuple[str, int], [5, 1], "expected a string, got 5"),
    ],
    ids=[
        "a-union-of-objects",
        "one-value",
        "values",
        "array",
        "null",
        "arrays-of-no-length-given",
        "array-of-a-length-given",
    ],
)
def test_a_message_names_what_was_expected_and_shows_the_json_it_got(
    annotation: object, value: object, message: str
) -> None:
    assert [problem.message for problem in _read(annotation, value)[1]] == [message]


@pytest.mark.parametrize(
    "annotation", [Literal[0, 1, 2], Literal[0, 1, 2] | bool], ids=["alone", "in-a-union"]
)
@pytest.mark.parametrize(
    ("value", "kind"),
    [(1.0, "invalid_type"), (5, "invalid_value"), ("1", "invalid_type")],
    ids=["integral-float", "other-integer", "string"],
)
def test_error_a_value_outside_an_integer_literal_has_one_kind_wherever_the_literal_is(
    annotation: object, value: object, kind: str
) -> None:
    """A float is the wrong type for an integer `Literal`, as it is for an `int`, whether the `Literal` stands alone or in a union. Another integer is the wrong value."""
    assert _found(_read(annotation, value)) == [((), kind)]


def test_a_shape_is_described_as_a_message_would_name_it() -> None:
    assert describe(Literal[0, "auto"]) == 'one of ["auto", 0]'
    assert describe(Literal["0.5"]) == '"0.5"'
    assert describe(int | None) == "an integer or null"
    assert describe(Blosc | Gzip) == "an object"
    assert describe(float | int | None) == "a number or null"
    # An array's elements are named in the plural.
    assert describe(tuple[int, ...]) == "an array of integers"
    assert describe(tuple[int | None, ...]) == "an array of integers or nulls"
    assert describe(tuple[tuple[str, ...], ...]) == "an array of arrays of strings"
    assert describe(tuple[Literal["C", "F"], ...]) == 'an array of values in ["C", "F"]'
    assert describe(int | tuple[int, ...]) == "an integer or an array of integers"
    # Arrays of fixed lengths are named by their lengths.
    assert describe(tuple[str, int, int] | tuple[str, int] | None) == (
        "an array of 2 or 3 elements or null"
    )
    # A broader shape includes a narrower one: "a string" covers the hex
    # string spelling of a float32 and the strings of its non-finite values.
    assert describe(Float32FillValue) == "a number or a string"
    assert describe(Literal["C", "F"] | None) == 'one of ["C", "F"] or null'
    assert describe(Width) == "an integer"
    assert describe(ZarrV2DataTypeMetadata) == "a ZarrV2DataTypeMetadata"


# --- constraints ------------------------------------------------------------

Digit = Annotated[int, Interval(ge=0, le=9)]


class Bounded(TypedDict, extra_items=Annotated[int, Ge(0)]):
    level: Digit
    shape: ReadOnly[NotRequired[tuple[Annotated[int, Ge(1)], ...]]]
    name: Annotated[NotRequired[Annotated[str, "the inner note"]], Doc("the outer note")]


class Noted(TypedDict, extra_items=Annotated[object, "any JSON"]):
    level: int


class _Item(TypedDict, closed=True):
    a: int


@pytest.mark.parametrize(
    ("annotation", "value", "found"),
    [
        (Digit, 9, []),
        (Digit, 10, [((), "expected an integer in [0, 9], got 10", {"ge": 0, "le": 9})]),
        (Digit, -1, [((), "expected an integer in [0, 9], got -1", {"ge": 0, "le": 9})]),
        (Annotated[int, Gt(0)], 0, [((), "expected an integer > 0, got 0", {"gt": 0})]),
        (Annotated[float, Lt(1)], 1, [((), "expected a number < 1, got 1", {"lt": 1})]),
        (Annotated[float, Le(0.5)], 0.5, []),
        (
            Annotated[float, Interval(gt=0, le=0.5)],
            0.0,
            [((), "expected a number in (0, 0.5], got 0.0", {"gt": 0, "le": 0.5})],
        ),
        (
            Annotated[float, Interval(ge=0.0, le=9.0)],
            10,
            [((), "expected a number in [0, 9], got 10", {"ge": 0, "le": 9})],
        ),
        (Annotated[int, Ge(True)], 0, [((), "expected an integer >= 1, got 0", {"ge": 1})]),
        (
            tuple[Digit, ...],
            [0, 10, 9],
            [((1,), "expected an integer in [0, 9], got 10", {"ge": 0, "le": 9})],
        ),
        (Annotated[Width, Le(9)], 10, [((), "expected an integer <= 9, got 10", {"le": 9})]),
        (Digit | str, "ten", []),
        (Digit | str, 10, [((), "expected an integer in [0, 9], got 10", {"ge": 0, "le": 9})]),
        (Digit, "nine", [((), 'expected an integer, got "nine"', {})]),
        (Annotated[int, "a note", Doc("another")], -1, []),
        (Annotated[int, MultipleOf(4)], 8, []),
        (
            Annotated[int, MultipleOf(4)],
            6,
            [((), "expected an integer that is a multiple of 4, got 6", {"multiple_of": 4})],
        ),
        (
            Annotated[int, Gt(0), MultipleOf(4)],
            0,
            [
                (
                    (),
                    "expected an integer > 0 that is a multiple of 4, got 0",
                    {"gt": 0, "multiple_of": 4},
                )
            ],
        ),
        (
            Annotated[int, Interval(ge=0, le=9), MultipleOf(2)],
            3,
            [
                (
                    (),
                    "expected an integer in [0, 9] that is a multiple of 2, got 3",
                    {"ge": 0, "le": 9, "multiple_of": 2},
                )
            ],
        ),
        (Annotated[tuple[int, ...], MinLen(1)], [0], []),
        (
            Annotated[tuple[int, ...], MinLen(1)],
            [],
            [
                (
                    (),
                    "expected an array of integers with at least 1 element, got []",
                    {"min_length": 1},
                )
            ],
        ),
        (
            Annotated[tuple[int, ...], MaxLen(2)],
            [0, 0, 0],
            [
                (
                    (),
                    "expected an array of integers with at most 2 elements, got [0, 0, 0]",
                    {"max_length": 2},
                )
            ],
        ),
        (
            Annotated[tuple[int, ...], Len(1, 3)],
            [],
            [
                (
                    (),
                    "expected an array of integers with 1 to 3 elements, got []",
                    {"min_length": 1, "max_length": 3},
                )
            ],
        ),
        (
            Annotated[tuple[int, ...], Len(2, 2)],
            [0],
            [
                (
                    (),
                    "expected an array of integers with 2 elements, got [0]",
                    {"min_length": 2, "max_length": 2},
                )
            ],
        ),
        (
            Annotated[tuple[int, int], MinLen(1)],
            [0, 0],
            [],
        ),
        (
            Annotated[tuple[Digit, ...], MinLen(1)],
            [10],
            [((0,), "expected an integer in [0, 9], got 10", {"ge": 0, "le": 9})],
        ),
        (
            Digit | Annotated[tuple[Digit, ...], MinLen(1)],
            [],
            [
                (
                    (),
                    "expected an array of integers with at least 1 element, got []",
                    {"min_length": 1},
                )
            ],
        ),
        (Annotated[str, MinLen(1)], "a", []),
        (
            Annotated[str, MinLen(1)],
            "",
            [((), 'expected a string with at least 1 character, got ""', {"min_length": 1})],
        ),
        (
            Annotated[str, Len(2, 2)],
            "abc",
            [
                (
                    (),
                    'expected a string with 2 characters, got "abc"',
                    {"min_length": 2, "max_length": 2},
                )
            ],
        ),
        # A key the element's closed TypedDict does not declare is left out
        # and the value is still returned, so its length is held too.
        (
            Annotated[tuple[_Item, ...], MaxLen(1)],
            [{"a": 1, "zzz": 0}, {"a": 2}],
            [
                ((0, "zzz"), "unexpected key 'zzz'", {}),
                (
                    (),
                    (
                        "expected an array of objects with at most 1 element, got "
                        '[{"a": 1, "zzz": 0}, {"a": 2}]'
                    ),
                    {"max_length": 1},
                ),
            ],
        ),
        # One code point outside the Basic Multilingual Plane is one
        # character, as JSON Schema's `maxLength` counts it.
        (Annotated[str, MaxLen(1)], "\U0001d11e", []),
    ],
    ids=[
        "within",
        "above",
        "below",
        "exclusive-lower",
        "exclusive-upper",
        "inclusive-upper",
        "half-open",
        "an-integral-bound-is-an-integer",
        "a-bool-bound-is-the-integer-it-equals",
        "each-element-at-its-index",
        "on-an-alias",
        "a-branch-it-does-not-bound",
        "the-branch-it-bounds",
        "a-value-of-another-type-is-that-problem-alone",
        "notes",
        "a-multiple",
        "not-a-multiple",
        "a-multiple-out-of-bounds",
        "bounded-and-not-a-multiple",
        "a-length-within",
        "a-length-below",
        "a-length-above",
        "a-length-range",
        "an-exact-length",
        "a-length-on-a-fixed-length-array",
        "a-length-checked-only-once-the-elements-are-read",
        "the-branch-it-bounds-the-length-of",
        "a-string-length-within",
        "a-string-length-below",
        "an-exact-string-length",
        "a-length-held-beside-an-unknown-key",
        "a-string-length-counts-code-points",
    ],
)
def test_a_value_is_held_to_the_bounds_its_type_carries(
    annotation: object, value: object, found: list[tuple[Loc, str, dict[str, JSONValue]]]
) -> None:
    # annotated-types bounds, read as pydantic reads them: on a number's
    # value, on what an integer is a multiple of, or on an array's length. A value outside any bound gives one
    # problem that says what the type allows, with the bounds in the
    # problem's `ctx`, named as pydantic names them. Bounds are checked only
    # for a value of the type. A bound is compared as the number it equals, whichever of
    # the equal values Python's `Annotated` cache returns.
    _, problems = _read(annotation, value)
    assert [(problem.loc, problem.message, dict(problem.ctx)) for problem in problems] == found
    assert all(problem.kind == "invalid_value" for problem in problems if problem.ctx)


def test_a_key_s_type_keeps_the_metadata_its_annotation_carries() -> None:
    # Qualifiers are removed wherever they sit among the `Annotated` layers.
    # The metadata is kept, inner layer first, as `Annotated` flattens
    # nested layers. A note on `object` leaves the type open.
    keys = typeddict_keys(Bounded)
    assert keys.members["level"] == (Digit, True)
    assert keys.members["shape"] == (tuple[Annotated[int, Ge(1)], ...], False)
    assert keys.members["name"] == (
        Annotated[str, "the inner note", Doc("the outer note")],
        False,
    )
    assert keys.extra_items == Annotated[int, Ge(0)]
    typed, problems = check({"level": 3, "shape": [0], "other": -1}, Bounded)
    assert typed is None
    assert [(problem.loc, problem.input, dict(problem.ctx)) for problem in problems] == [
        (("other",), -1, {"ge": 0}),
        (("shape", 0), 0, {"ge": 1}),
    ]
    assert typeddict_keys(Noted).open
    assert check({"level": 1, "more": [None]}, Noted) == ({"level": 1, "more": (None,)}, ())


def test_error_a_bound_on_what_is_not_a_number() -> None:
    with pytest.raises(TypeError, match="ge: a bound is on a number, and a string is not one"):
        parser(Annotated[str, Ge(0)], no_leaf)


@pytest.mark.parametrize(
    ("annotation", "named"),
    [
        (
            Annotated[bool, MinLen(1)],
            "min_length: a bound is on an array or a string, and a boolean is not one",
        ),
        (
            Annotated[Mapping[str, int], MaxLen(1)],
            "max_length: a bound is on an array or a string, and an object is not one",
        ),
        (
            Annotated[int, Len(1, 2)],
            "min_length, max_length: a bound is on an array or a string, and an integer is not one",
        ),
    ],
    ids=["min-len-on-a-boolean", "max-len-on-an-object", "len-on-a-number"],
)
def test_error_a_length_bound_on_what_is_not_an_array_or_a_string(
    annotation: object, named: str
) -> None:
    # pydantic also bounds the number of an object's keys; the checker does
    # not, so the type cannot promise more than it checks.
    with pytest.raises(TypeError, match=re.escape(named)):
        parser(annotation, no_leaf)


def test_error_a_bound_on_the_values_an_open_typeddict_takes() -> None:
    class Loose(TypedDict, extra_items=Annotated[object, Ge(0)]):
        level: int

    with pytest.raises(TypeError, match="ge: a bound is on a number, and a value is not one"):
        parser(Loose, no_leaf)


LowerCase = Annotated[str, Pattern("^[a-z]+$")]
Word = NewType("Word", LowerCase)  # pyright: ignore[reportGeneralTypeIssues]
Lower = TypeAliasType("Lower", LowerCase)
OuterWord = NewType("OuterWord", Word)  # pyright: ignore[reportGeneralTypeIssues]


@pytest.mark.parametrize(
    ("annotation", "value", "found"),
    [
        (LowerCase, "abc", []),
        (
            LowerCase,
            "Abc",
            [
                (
                    (),
                    'expected a string that matches the pattern ^[a-z]+$, got "Abc"',
                    {"pattern": "^[a-z]+$"},
                )
            ],
        ),
        (
            Annotated[str, Pattern("^[a-z]+$", "lower-case letters")],
            "Abc",
            [((), 'expected lower-case letters, got "Abc"', {"pattern": "^[a-z]+$"})],
        ),
        (Annotated[str, Pattern("b")], "abc", []),
        (Annotated[str, Pattern("^b")], "abc", [((), "", {"pattern": "^b"})]),
        (Annotated[str, Pattern("^[a-z]+$")], "abc\n", []),
        (
            Annotated[str, Pattern(r"^[a-z]+(?![\s\S])")],
            "abc\n",
            [((), "", {"pattern": r"^[a-z]+(?![\s\S])"})],
        ),
        (LowerCase, 5, [((), "expected a string, got 5", {})]),
        (tuple[LowerCase, ...], ["a", "B"], [((1,), "", {"pattern": "^[a-z]+$"})]),
        (LowerCase | int, 5, []),
        (LowerCase | int, "B", [((), "", {"pattern": "^[a-z]+$"})]),
        (
            Annotated[str, MinLen(2), Pattern("^[a-z]+$")],
            "A",
            [((), 'expected a string with at least 2 characters, got "A"', {"min_length": 2})],
        ),
        (
            Annotated[str, MinLen(2), Pattern("^[a-z]+$")],
            "AB",
            [((), "", {"pattern": "^[a-z]+$"})],
        ),
        (Annotated[Literal["a", "B"], Pattern("^[a-z]$")], "B", [((), "", {"pattern": "^[a-z]$"})]),
        (Annotated[str, Pattern("^red$")], Color.RED, []),
        (Annotated[str, "a note", Pattern("^a"), Doc("a word")], "a", []),
    ],
    ids=[
        "a-match",
        "no-match",
        "no-match-with-what-the-pattern-expects",
        "a-match-anywhere-in-the-string",
        "anchored-at-the-start",
        "a-dollar-matches-before-a-final-newline",
        "a-look-ahead-matches-the-end-only",
        "a-value-of-another-type-is-that-problem-alone",
        "each-element-at-its-index",
        "a-branch-it-does-not-limit",
        "the-branch-it-limits",
        "a-length-bound-is-reported-first",
        "a-pattern-on-a-string-within-its-length-bounds",
        "on-a-literal-of-strings",
        "an-enum-member-is-matched-as-its-string",
        "beside-notes",
    ],
)
def test_a_string_is_held_to_the_pattern_its_type_carries(
    annotation: object, value: object, found: list[tuple[Loc, str, dict[str, JSONValue]]]
) -> None:
    # `Pattern` means what `pattern` means in JSON Schema and in pydantic:
    # the expression is searched for anywhere in the string. A string it
    # does not match gives one `invalid_value` problem, with the expression
    # in the problem's `ctx`, named as pydantic names it. The message says
    # what the pattern expects when the pattern says it, and gives the
    # expression otherwise. An expected message of "" stands for any
    # message. The pattern is checked only for a string, within its length
    # bounds.
    _, problems = _read(annotation, value)
    assert [(problem.loc, dict(problem.ctx)) for problem in problems] == [
        (loc, ctx) for loc, _, ctx in found
    ]
    for problem, (_, message, _) in zip(problems, found, strict=True):
        assert message in ("", problem.message)
        assert problem.kind == ("invalid_value" if problem.ctx else "invalid_type")


@pytest.mark.parametrize(
    ("annotation", "named"),
    [
        (Annotated[int, Pattern("^a")], "a pattern is on a string, and an integer is not one"),
        (
            Annotated[tuple[str, ...], Pattern("^a")],
            "a pattern is on a string, and an array of strings is not one",
        ),
        (
            Annotated[str | None, Pattern("^a")],
            "a pattern is on a string, and a string or null is not one",
        ),
    ],
    ids=["on-an-integer", "on-an-array", "on-a-union"],
)
def test_error_a_pattern_on_what_is_not_a_string(annotation: object, named: str) -> None:
    with pytest.raises(TypeError, match=re.escape(named)):
        parser(annotation, no_leaf)


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[str, Pattern("^a"), Pattern("b$")],
        Annotated[str, Pattern("^a"), Pattern("^a")],
        Annotated[LowerCase, Pattern("^a")],
        Annotated[Word, Pattern("^a")],
        Annotated[Word, Pattern("^[a-z]+$")],
        Annotated[Lower, Pattern("^a")],
        Annotated[OuterWord, Pattern("^a")],
    ],
    ids=[
        "on-one-type",
        "the-same-twice-on-one-type",
        "on-a-patterned-annotated-type",
        "on-a-patterned-newtype",
        "the-same-on-a-patterned-newtype",
        "on-a-patterned-alias",
        "on-a-newtype-of-a-patterned-newtype",
    ],
)
def test_error_a_second_pattern_on_a_string_type(annotation: object) -> None:
    with pytest.raises(TypeError, match="a string type carries one pattern"):
        parser(annotation, no_leaf)


def test_error_a_pattern_on_the_values_an_open_typeddict_takes() -> None:
    class Loose(TypedDict, extra_items=Annotated[object, Pattern("^a")]):
        level: int

    with pytest.raises(TypeError, match="a pattern is on a string, and a value is not one"):
        parser(Loose, no_leaf)


def test_error_a_pattern_that_is_not_a_string() -> None:
    with pytest.raises(TypeError, match="a pattern is a regular expression as a string"):
        Pattern(re.compile("^a"))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("expression", ["(", "a{4294967296}"], ids=["unbalanced", "too-many"])
def test_error_a_pattern_that_is_not_a_regular_expression(expression: str) -> None:
    # `re` refuses the second with an `OverflowError`, not its own error.
    message = f"a pattern is a regular expression, and {expression!r} is not one"
    with pytest.raises(TypeError, match=re.escape(message)):
        Pattern(expression)


def test_error_a_pattern_whose_expected_is_not_a_string() -> None:
    with pytest.raises(TypeError, match="what a pattern's message expected is a string, got 5"):
        Pattern("^a", 5)  # pyright: ignore[reportArgumentType]


@dataclasses.dataclass(frozen=True)
class Later(BaseMetadata):
    """A constraint that a later release of annotated-types might add."""


@pytest.mark.parametrize(
    "constraint",
    [
        Predicate(str.isdigit),
        Timezone(None),
        Later(),
        pydantic.Field(ge=0),
        pydantic.StringConstraints(pattern="^[a-z]+$"),
    ],
    ids=[
        "predicate",
        "timezone",
        "one-a-later-release-adds",
        "pydantic-field",
        "pydantic-string-constraints",
    ],
)
def test_error_a_constraint_the_checker_does_not_read(constraint: object) -> None:
    # If the checker ignored a constraint, the type would promise something
    # that is not checked, and pydantic and the checker would disagree.
    with pytest.raises(UnreadConstraintError, match="is not a constraint the checker reads"):
        parser(Annotated[str, constraint], no_leaf)


class _ConstrainedMember(TypedDict, closed=True):
    a: Annotated[int, Later()]


class _HoldsAConstrainedMember(TypedDict, closed=True):
    inner: _ConstrainedMember


class _NotAJSONShape(TypedDict, closed=True):
    a: set[int]


class _HoldsAMemberNotAJSONShape(TypedDict, closed=True):
    inner: _NotAJSONShape


class _Readable(TypedDict, closed=True):
    a: int


# `_Missing` is not defined on purpose: the TypedDict cannot be read at all.
class _Unresolvable(TypedDict, closed=True):
    a: "_Missing"  # noqa: F821  # pyright: ignore[reportUndefinedVariable]


class _HoldsAnUnresolvableTypedDict(TypedDict, closed=True):
    inner: _Unresolvable


class _ConstraintOnAReadableMember(TypedDict, closed=True):
    inner: Annotated[_Readable, Later()]


class _ConstraintOnAConstrainedMember(TypedDict, closed=True):
    inner: Annotated[_ConstrainedMember, Later()]


class _SelfReferentialWithAConstraint(TypedDict, closed=True):
    parent: NotRequired[_SelfReferentialWithAConstraint]
    a: Annotated[int, Later()]


class _SelfReferentialNotAJSONShape(TypedDict, closed=True):
    parent: NotRequired[_SelfReferentialNotAJSONShape]
    a: set[int]


class _SelfReferentialConstraintOnItself(TypedDict, closed=True):
    parent: NotRequired[Annotated[_SelfReferentialConstraintOnItself, Later()]]
    a: int


class _CycleOut(TypedDict, closed=True):
    b: _CycleBack


class _CycleBack(TypedDict, closed=True):
    a: NotRequired[_CycleOut]
    x: set[int]


class _OuterWithAConstraintAfterACycle(TypedDict, closed=True):
    inner: _InnerLeadingBackToAConstraint
    a: Annotated[int, Later()]


class _InnerLeadingBackToAConstraint(TypedDict, closed=True):
    back: NotRequired[_OuterWithAConstraintAfterACycle]


class _OuterNotAJSONShapeAfterACycle(TypedDict, closed=True):
    inner: _InnerLeadingBackToAShape
    a: set[int]


class _InnerLeadingBackToAShape(TypedDict, closed=True):
    back: NotRequired[_OuterNotAJSONShapeAfterACycle]


class _OuterWithAConstraintOnTheCycle(TypedDict, closed=True):
    inner: Annotated[_InnerLeadingBackToTheConstraint, Later()]
    a: int


class _InnerLeadingBackToTheConstraint(TypedDict, closed=True):
    back: NotRequired[_OuterWithAConstraintOnTheCycle]


class _SelfReferentialTwiceWithAConstraintOnTheSecond(TypedDict, closed=True):
    plain: NotRequired[_SelfReferentialTwiceWithAConstraintOnTheSecond]
    constrained: NotRequired[Annotated[_SelfReferentialTwiceWithAConstraintOnTheSecond, Later()]]


class _DocumentedThenConstrainedBackReferences(TypedDict, closed=True):
    documented: NotRequired[Annotated[_DocumentedThenConstrainedBackReferences, Doc("parent")]]
    constrained: NotRequired[Annotated[_DocumentedThenConstrainedBackReferences, Later()]]


class _OuterWithAConstraintAfterAnOptionalCycle(TypedDict, closed=True):
    inner: _InnerLeadingBackOptionally
    a: Annotated[int, Later()]


class _InnerLeadingBackOptionally(TypedDict, closed=True):
    back: _OuterWithAConstraintAfterAnOptionalCycle | None


class _HoldsAnOptionalNotAJSONShape(TypedDict, closed=True):
    inner: _NotAJSONShape | None


class _HoldsATupleOfAConstrainedMember(TypedDict, closed=True):
    inner: tuple[_ConstrainedMember, ...]


class _ConstraintOnANotAJSONShapeMember(TypedDict, closed=True):
    inner: Annotated[_NotAJSONShape, Later()]


_Children = TypeAliasType("_Children", "tuple[_SelfReferentialThroughAnAlias, ...]")


class _SelfReferentialThroughAnAlias(TypedDict, closed=True):
    children: NotRequired[_Children]
    a: set[int]


class _BoundOnATupleThatLeadsBack(TypedDict, closed=True):
    children: NotRequired[Annotated[tuple[_BoundOnATupleThatLeadsBack, ...], Ge(0)]]
    a: int


class _BoundOnATupleThatLeadsBackBeforeANotAJSONShape(TypedDict, closed=True):
    children: NotRequired[
        Annotated[tuple[_BoundOnATupleThatLeadsBackBeforeANotAJSONShape, ...], Ge(0)]
    ]
    a: set[int]


class _SelfReferentialThroughANewType(TypedDict, closed=True):
    parent: NotRequired[_ParentOfANode]
    a: set[int]


# A type checker refuses a NewType of a TypedDict, but the checker reads
# one at run time, so `unread_in` must follow it too.
_ParentOfANode = NewType("_ParentOfANode", _SelfReferentialThroughANewType)  # pyright: ignore[reportGeneralTypeIssues]

# `_MissingType` is not defined on purpose: the alias cannot be resolved.
_UndefinedAlias = TypeAliasType("_UndefinedAlias", "_MissingType")  # noqa: F821  # pyright: ignore[reportUndefinedVariable]


class _HoldsAnUndefinedAlias(TypedDict, closed=True):
    a: _UndefinedAlias


class _SelfReferentialReadable(TypedDict, closed=True):
    parent: NotRequired[_SelfReferentialReadable]
    a: int


@pytest.mark.parametrize(
    ("typeddict", "unread"),
    [
        (
            _ConstrainedMember,
            Unread(
                "_ConstrainedMember.a: Later() is not a constraint the checker "
                "reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _HoldsAConstrainedMember,
            Unread(
                "_HoldsAConstrainedMember.inner: _ConstrainedMember.a: Later() is "
                "not a constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _NotAJSONShape,
            Unread(
                "_NotAJSONShape: a is not a shape JSON takes; write it as one -- a number, string, "
                "boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _HoldsAMemberNotAJSONShape,
            Unread(
                "_HoldsAMemberNotAJSONShape.inner: _NotAJSONShape: a is not a shape JSON takes; "
                "write it as one -- a number, string, boolean, null, array, object, or an alias of "
                "one",
                constraint=False,
            ),
        ),
        (
            _HoldsAnUnresolvableTypedDict,
            Unread(
                "_HoldsAnUnresolvableTypedDict.inner: _Unresolvable: name '_Missing' is not "
                "defined; its annotations must resolve in its module",
                constraint=False,
            ),
        ),
        (
            _ConstraintOnAReadableMember,
            Unread(
                "_ConstraintOnAReadableMember.inner: Later() is not a "
                "constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _ConstraintOnAConstrainedMember,
            Unread(
                "_ConstraintOnAConstrainedMember.inner: _ConstrainedMember.a: "
                "Later() is not a constraint the checker reads, which are Gt, "
                "Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _SelfReferentialWithAConstraint,
            Unread(
                "_SelfReferentialWithAConstraint.a: Later() is not a constraint "
                "the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _SelfReferentialNotAJSONShape,
            Unread(
                "_SelfReferentialNotAJSONShape: a is not a shape JSON takes; write it as one -- a "
                "number, string, boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _SelfReferentialConstraintOnItself,
            Unread(
                "_SelfReferentialConstraintOnItself.parent: Later() is not a "
                "constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _CycleOut,
            Unread(
                "_CycleOut.b: _CycleBack: x is not a shape JSON takes; write it as one -- a "
                "number, string, boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _OuterWithAConstraintAfterACycle,
            Unread(
                "_OuterWithAConstraintAfterACycle.a: Later() is not a "
                "constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _OuterNotAJSONShapeAfterACycle,
            Unread(
                "_OuterNotAJSONShapeAfterACycle: a is not a shape JSON takes; write it as one -- a "
                "number, string, boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _OuterWithAConstraintOnTheCycle,
            Unread(
                "_OuterWithAConstraintOnTheCycle.inner: Later() is not a "
                "constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _SelfReferentialTwiceWithAConstraintOnTheSecond,
            Unread(
                "_SelfReferentialTwiceWithAConstraintOnTheSecond.constrained: "
                "Later() is not a constraint the checker reads, which are Gt, "
                "Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _DocumentedThenConstrainedBackReferences,
            Unread(
                "_DocumentedThenConstrainedBackReferences.constrained: Later() "
                "is not a constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _OuterWithAConstraintAfterAnOptionalCycle,
            Unread(
                "_OuterWithAConstraintAfterAnOptionalCycle.a: Later() is not a "
                "constraint the checker reads, which are Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _HoldsAnOptionalNotAJSONShape,
            Unread(
                "_HoldsAnOptionalNotAJSONShape.inner: _NotAJSONShape: a is not a shape JSON takes; "
                "write it as one -- a number, string, boolean, null, array, object, or an alias of "
                "one",
                constraint=False,
            ),
        ),
        (
            _HoldsATupleOfAConstrainedMember,
            Unread(
                "_HoldsATupleOfAConstrainedMember.inner: _ConstrainedMember.a: "
                "Later() is not a constraint the checker reads, which are Gt, "
                "Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern",
                constraint=True,
            ),
        ),
        (
            _ConstraintOnANotAJSONShapeMember,
            Unread(
                "_ConstraintOnANotAJSONShapeMember.inner: _NotAJSONShape: a is not a shape JSON "
                "takes; write it as one -- a number, string, boolean, null, array, object, or an "
                "alias of one",
                constraint=False,
            ),
        ),
        (
            _SelfReferentialThroughAnAlias,
            Unread(
                "_SelfReferentialThroughAnAlias: a is not a shape JSON takes; write it as one -- a "
                "number, string, boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _BoundOnATupleThatLeadsBack,
            Unread(
                "_BoundOnATupleThatLeadsBack.children: ge: a bound is on a number, and an array of "
                "objects is not one",
                constraint=False,
            ),
        ),
        (
            _BoundOnATupleThatLeadsBackBeforeANotAJSONShape,
            Unread(
                "_BoundOnATupleThatLeadsBackBeforeANotAJSONShape.children: ge: a bound is on a "
                "number, and an array of objects is not one",
                constraint=False,
            ),
        ),
        (
            _SelfReferentialThroughANewType,
            Unread(
                "_SelfReferentialThroughANewType: a is not a shape JSON takes; write it as one -- a "
                "number, string, boolean, null, array, object, or an alias of one",
                constraint=False,
            ),
        ),
        (
            _HoldsAnUndefinedAlias,
            Unread(
                "_HoldsAnUndefinedAlias.a: _UndefinedAlias: name '_MissingType' is not defined; "
                "its value must resolve in its module",
                constraint=False,
            ),
        ),
        (_SelfReferentialReadable, None),
        (_Readable, None),
    ],
    ids=[
        "a-constraint",
        "a-constraint-in-a-nested-typeddict",
        "not-a-json-shape",
        "not-a-json-shape-in-a-nested-typeddict",
        "a-nested-typeddict-that-cannot-be-read",
        "a-constraint-on-a-member-that-is-a-typeddict",
        "a-constraint-on-the-member-and-inside-its-typeddict",
        "self-referential-with-a-constraint",
        "self-referential-not-a-json-shape",
        "self-referential-with-a-constraint-on-the-reference",
        "a-cycle-of-two-typeddicts",
        "a-constraint-after-a-member-that-leads-back",
        "not-a-json-shape-after-a-member-that-leads-back",
        "a-constraint-on-a-member-that-leads-back",
        "a-constraint-on-a-second-member-that-leads-back",
        "a-documented-member-that-leads-back-before-a-constrained-one",
        "a-constraint-after-a-member-that-leads-back-optionally",
        "a-typeddict-in-a-union",
        "a-typeddict-in-a-tuple",
        "a-constraint-on-a-member-whose-typeddict-is-not-a-json-shape",
        "self-referential-through-an-alias",
        "a-bound-on-a-tuple-that-leads-back",
        "a-bound-on-a-tuple-that-leads-back-before-a-member-not-a-json-shape",
        "self-referential-through-a-newtype",
        "an-alias-that-does-not-resolve",
        "self-referential-and-readable",
        "readable",
    ],
)
def test_unread_in_names_the_part_without_a_parser_and_whether_it_is_a_constraint(
    typeddict: type, unread: Unread | None
) -> None:
    """`unread_in` names the first part of a TypedDict that the checker has no parser for, down to the TypedDict that contains it, also through a union or a container, and says whether it is a constraint the checker does not read, so a definition can advise checking it in its `rules`. A member that is not a JSON shape is not such a constraint. A nested TypedDict that cannot be read at all is named with the reason. When both a member and the TypedDict it holds have such a part, the one inside is named first, as the checker meets it first. A TypedDict that holds itself, directly or through another, is named where its own members are unread, and a member that leads back, also through a union, is named only when nothing else is, unless metadata of its own, such as a constraint but not a `Doc`, is unread. A TypedDict the checker reads whole has no unread part."""
    assert unread_in(typeddict, no_leaf) == unread


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[Digit, Ge(1)],
        Annotated[int, Ge(0), Gt(0)],
        Annotated[int, Interval(le=9), Lt(5)],
        Annotated[tuple[int, ...], Len(1, 3), MinLen(2)],
        Annotated[int, MultipleOf(2), MultipleOf(3)],
    ],
    ids=["narrowing-an-alias", "gt-and-ge", "interval-and-lt", "len-and-min-len", "two-steps"],
)
def test_error_a_second_bound_from_one_side(annotation: object) -> None:
    # Pydantic uses the last bound given; write only one.
    with pytest.raises(TypeError, match="is a second (bound from below|bound from above|step)"):
        parser(annotation, no_leaf)


@pytest.mark.parametrize(
    "bound", ["0", math.nan, math.inf, None], ids=["string", "nan", "infinity", "null"]
)
def test_error_a_bound_that_is_not_a_finite_number(bound: object) -> None:
    with pytest.raises(TypeError, match="a bound is a finite number"):
        parser(Annotated[int, Ge(bound)], no_leaf)  # pyright: ignore[reportArgumentType]


def test_error_a_step_on_what_is_not_an_integer() -> None:
    # pydantic also takes a step on a float; JSON Schema validators compare
    # floats inexactly, so the checker takes one on an integer only.
    with pytest.raises(
        TypeError, match="multiple_of: a step is on an integer, and a number is not one"
    ):
        parser(Annotated[float, MultipleOf(2)], no_leaf)


@pytest.mark.parametrize("step", [0, -2, 1.5], ids=["zero", "negative", "fractional"])
def test_error_a_step_that_is_not_a_positive_integer(step: object) -> None:
    with pytest.raises(TypeError, match="a step is a positive integer"):
        parser(Annotated[int, MultipleOf(step)], no_leaf)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("length", [-1, 1.5], ids=["negative", "fractional"])
def test_error_a_length_bound_that_is_not_a_non_negative_integer(length: object) -> None:
    with pytest.raises(TypeError, match="a length bound is a non-negative integer"):
        parser(Annotated[tuple[int, ...], MinLen(length)], no_leaf)  # pyright: ignore[reportArgumentType]


# --- check: the public door ------------------------------------------------

_V3_DOCUMENT = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
_V2_DOCUMENT = {
    **ZarrV2ArrayMetadata.create_default(shape=(4,)).to_json(),
    "dtype": [["a", "<f8"], ["b", [["c", "|u1", [2]]]]],
}


class Unreadable(TypedDict, closed=True):
    inner: Options
    members: set[int]


class Holds(TypedDict, closed=True):
    unreadable: Unreadable


@pytest.mark.parametrize(
    ("value", "shape", "found"),
    [
        (_V3_DOCUMENT, ZarrV3ArrayMetadataJSON, []),
        ({**_V3_DOCUMENT, "dimension_names": [None]}, ZarrV3ArrayMetadataJSON, []),
        ({**_V3_DOCUMENT, "acme": {"must_understand": False}}, ZarrV3ArrayMetadataJSON, []),
        (_V2_DOCUMENT, ZarrV2ArrayMetadataJSON, []),
        ({"level": 1, "extra": 2}, Options, [(("extra",), "unknown_key")]),
    ],
    ids=["v3-array", "null-in-a-union", "extra-items", "v2-structured-dtype", "unknown-key"],
)
def test_check_gives_a_value_of_the_typeddict(
    value: dict[str, object], shape: type, found: list[tuple[Loc, str]]
) -> None:
    # For any TypedDict, from the package or not, the result is a value of
    # it, with arrays as tuples, holding only what the TypedDict allows.
    typed, problems = check(value, shape)
    assert [(problem.loc, problem.kind) for problem in problems] == found
    assert typed is not None
    assert parser(shape, no_leaf)(typed, ())[1] == ()
    assert set(typed) == {key for key in value if (key,) not in {loc for loc, _ in found}}


def test_error_check_is_asked_of_a_typeddict() -> None:
    with pytest.raises(TypeError, match="is not a TypedDict"):
        check({}, dict)


def test_error_check_names_what_no_parser_reads() -> None:
    # The error names the path down to the TypedDict that holds it, at any depth.
    with pytest.raises(TypeError, match=r"Holds.unreadable: Unreadable: members is not a shape"):
        check({}, Holds)


@pytest.mark.parametrize(
    ("value", "loc", "kind"),
    [
        ({"level": 1, 2: 3}, (), "invalid_type"),
        ({"level": 1, "note": {1}}, ("note",), "invalid_type"),
        ({"level": 1, "note": {"a": [{3: 1}]}}, ("note",), "invalid_type"),
    ],
    ids=[
        "a-key-that-is-not-a-string",
        "a-set",
        "nested-key-that-is-not-a-string",
    ],
)
def test_error_check_locates_a_value_that_is_not_json(
    value: dict[object, object], loc: Loc, kind: str
) -> None:
    # Each value is refined where the TypedDict reads it: a part that is not
    # JSON is reported where it sits, and a member of the wrong type is
    # reported once, whatever it holds.
    typed, problems = check(value, Options)
    assert typed is None
    assert [(problem.loc, problem.kind) for problem in problems] == [(loc, kind)]


@pytest.mark.parametrize(
    ("junk", "kind"),
    [
        (object(), "invalid_type"),
        (b"x", "invalid_type"),
        ({1: 2}, "invalid_type"),
    ],
    ids=["object", "bytes", "non-string-key"],
)
def test_error_check_refuses_a_value_that_is_not_json_under_an_undeclared_key(
    junk: object, kind: str
) -> None:
    # The key is reported and left out, and what it holds is still checked.
    typed, problems = check({"level": 1, "junk": junk}, Options)
    assert typed is None
    assert [(problem.loc, problem.kind) for problem in problems] == [
        (("junk",), "unknown_key"),
        (("junk",), kind),
    ]


def test_error_check_refuses_null() -> None:
    # JSON null is valid JSON but not an object. Refining it gives `None`
    # with no problem, which would not be a usable result.
    typed, problems = check(None, Options)
    assert typed is None
    assert [(problem.loc, problem.kind) for problem in problems] == [((), "invalid_type")]


def test_error_check_refuses_a_value_of_another_type() -> None:
    typed, problems = check({"level": "high"}, Options)
    assert typed is None
    assert [(problem.loc, problem.kind) for problem in problems] == [(("level",), "invalid_type")]


def test_error_check_refuses_an_array_document_without_codecs() -> None:
    # The document's type says `codecs` is never empty, so `check` refuses
    # an empty list at `codecs`, as the reader and the JSON Schema do.
    typed, problems = check({**_V3_DOCUMENT, "codecs": []}, ZarrV3ArrayMetadataJSON)
    assert typed is None
    assert [(problem.loc, problem.kind, dict(problem.ctx)) for problem in problems] == [
        (("codecs",), "invalid_value", {"min_length": 1})
    ]


_NOT_DOCUMENTS: Final = frozenset({"ZarrV3ContextSlots", "ZarrV2ContextSlots"})
"""TypedDicts that describe no document: the keyword arguments of a context class, which hold definitions, not JSON."""


def _declared_typeddicts() -> list[type]:
    """Every TypedDict that describes a document, exported by a public module of the package's JSON types or of its definitions."""
    found: dict[type, None] = {}
    for package in (zarr_metadata.definition, zarr_metadata.v2, zarr_metadata.v3):
        modules = [package.__name__] + [
            info.name
            for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
            if not any(part.startswith("_") for part in info.name.split("."))
        ]
        for name in modules:
            module = importlib.import_module(name)
            for exported in getattr(module, "__all__", ()):
                value = getattr(module, exported)
                if (
                    isinstance(value, type)
                    and is_typeddict(value)
                    and exported not in _NOT_DOCUMENTS
                ):
                    found[value] = None
    return list(found)


@pytest.mark.parametrize(
    "typeddict", _declared_typeddicts(), ids=lambda typeddict: typeddict.__name__
)
def test_every_typeddict_the_package_declares_compiles(typeddict: type) -> None:
    # A declaration that no parser can read would be a document type that
    # `check` cannot check.
    assert parser_for(typeddict, no_leaf) is not None


def test_a_union_of_a_string_and_another_shape_names_both() -> None:
    # "a string" absorbs only the string Literals, not the other branches.
    assert describe(str | int) == "a string or an integer"
    assert describe(str | None) == "a string or null"
    (problem,) = parser(str | int, no_leaf)(None, ())[1]
    assert problem.message == "expected a string or an integer, got null"


_PQ = TypeAliasType("_PQ", Literal["p", "q"])


@pytest.mark.parametrize(
    ("annotation", "value", "message", "kind", "expected"),
    [
        (
            float | Literal["NaN"] | None,
            "abc",
            'expected a number or "NaN" or null, got "abc"',
            "invalid_value",
            ("NaN",),
        ),
        (
            Literal[-1, 0, 1, 2] | bool,
            3,
            "expected one of [-1, 0, 1, 2] or a boolean, got 3",
            "invalid_value",
            (-1, 0, 1, 2),
        ),
        (
            Literal[1, "a"] | None,
            True,
            'expected one of ["a", 1] or null, got true',
            "invalid_type",
            ("a", 1),
        ),
        (
            _PQ | None,
            "r",
            'expected one of ["p", "q"] or null, got "r"',
            "invalid_value",
            ("p", "q"),
        ),
        (
            _PQ | Literal[3],
            4,
            'expected one of ["p", "q"] or 3, got 4',
            "invalid_value",
            ("p", "q", 3),
        ),
        (
            Literal[3] | _PQ,
            4,
            'expected 3 or one of ["p", "q"], got 4',
            "invalid_value",
            (3, "p", "q"),
        ),
        (_PQ | Literal[3], None, 'expected one of ["p", "q"] or 3, got null', "invalid_type", None),
        (
            Literal[0, 1, 2] | Literal[False, True],  # noqa: PYI030 - two branches on purpose
            5,
            "expected one of [0, 1, 2] or one of [false, true], got 5",
            "invalid_value",
            (0, 1, 2, False, True),
        ),
    ],
    ids=[
        "string-outside-the-literal",
        "number-outside-the-literal",
        "mixed-literal",
        "literal-behind-an-alias",
        "literals-of-two-types",
        "literals-in-the-order-the-message-names-them",
        "a-shape-no-literal-has",
        "numbers-and-booleans",
    ],
)
def test_error_a_value_outside_every_literal_of_a_union_names_the_whole_union(
    annotation: object,
    value: object,
    message: str,
    kind: str,
    expected: tuple[object, ...] | None,
) -> None:
    """A value whose shape only `Literal` branches of a union have, and that none of them holds, is reported against the whole union, as a value of no branch's shape is, also when a `Literal` is behind a type alias. The kind is the one the `Literal` reports: a wrong value when its JSON type matches an entry, and a wrong type otherwise. When only `Literal` branches tried the value, the `ctx` holds every value the `Literal` branches allow under `expected`, in the order the message names them, as one `Literal`'s problem does. A value of a shape no branch has is not refused by a closed set of values, so its problem has no `expected`."""
    (problem,) = parser(annotation, no_leaf)(value, ())[1]
    assert (problem.message, problem.kind) == (message, kind)
    # Compare as JSON, since `0 == False` in Python.
    assert json.dumps(dict(problem.ctx)) == json.dumps(
        {} if expected is None else {"expected": expected}
    )


class _Three(TypedDict, closed=True):
    x: Annotated[Required[Annotated[ReadOnly[Annotated[int, "inner"]], "middle"]], "outer"]


def test_metadata_of_three_annotated_layers_is_kept_in_order() -> None:
    assert typeddict_keys(_Three).members["x"] == (Annotated[int, "inner", "middle", "outer"], True)


class _Color(StrEnum):
    RED = "red"


class _Flag(IntEnum):
    ONE = 1


class _ForwardItem(TypedDict, closed=True):
    x: int


class _CompoundForwardExtra(TypedDict, extra_items=tuple["_ForwardItem", ...]):
    pass


class _ReadOnlyForwardExtra(TypedDict, extra_items=ReadOnly["_ForwardItem"]):
    pass


_SelfLoop = TypeAliasType("_SelfLoop", "_SelfLoop")  # pyright: ignore[reportGeneralTypeIssues]
_MutualA = TypeAliasType("_MutualA", "_MutualB")  # pyright: ignore[reportGeneralTypeIssues]
_MutualB = TypeAliasType("_MutualB", "_MutualA")


class _TaggedA(TypedDict, closed=True):
    kind: Literal["a"]
    a: int


class _TaggedB(TypedDict, closed=True):
    kind: Literal["b"]
    b: str


_AliasTaggedA = TypeAliasType("_AliasTaggedA", _TaggedA)
_AliasTaggedB = TypeAliasType("_AliasTaggedB", _TaggedB)


class _WithBadConstraint(TypedDict, closed=True):
    x: Annotated[str, Ge(0)]


class _WithUnsupportedConstraint(TypedDict, closed=True):
    x: Annotated[int, Predicate(lambda v: v > 0)]


@pytest.mark.parametrize("annotation", [Literal[_Color.RED], Literal[_Flag.ONE]])
def test_error_literal_enum_subclasses_are_rejected(annotation: object) -> None:
    """`StrEnum` and `IntEnum` members are rejected in `Literal` at compile time and in schema generation."""
    from zarr_metadata._typed_json import Schemas

    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        parser(annotation, no_leaf)
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        Schemas().of(annotation)


def test_error_unwritable_int_literal_is_rejected() -> None:
    """A huge integer literal exceeding Python's string conversion limit raises `TypeError`, not `ValueError`."""
    from zarr_metadata._typed_json import Schemas

    huge = 10**5000
    annotation = Literal[huge]
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        parser(annotation, no_leaf)
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        Schemas().of(annotation)


def test_compound_forward_references_in_extra_items_resolve() -> None:
    """Compound annotations containing forward references in `extra_items` resolve cleanly."""
    parsed, problems = check({"k": [{"x": 1}]}, _CompoundForwardExtra)
    assert problems == ()
    assert parsed == {"k": ({"x": 1},)}
    parsed_ro, problems_ro = check({"k": {"x": 2}}, _ReadOnlyForwardExtra)
    assert problems_ro == ()
    assert parsed_ro == {"k": {"x": 2}}


@pytest.mark.parametrize("alias", [_SelfLoop, _MutualA])
def test_error_unguarded_recursive_type_alias_is_refused(alias: object) -> None:
    """Direct or mutually recursive `TypeAliasType` cycles fail compilation with `TypeError`."""
    with pytest.raises(TypeError, match="is not a shape JSON takes"):
        parser(alias, no_leaf)


def test_error_parser_names_typeddict_member_on_constraint_errors() -> None:
    """`parser` formats TypedDict constraint errors through `unread_in`, naming the TypedDict and member."""
    with pytest.raises(TypeError, match=r"_WithBadConstraint\.x:"):
        parser(_WithBadConstraint, no_leaf)
    with pytest.raises(UnreadConstraintError, match=r"_WithUnsupportedConstraint\.x:"):
        parser(_WithUnsupportedConstraint, no_leaf)


def test_tagged_union_unwraps_type_alias_branches() -> None:
    """A discriminated union whose TypedDict branches are wrapped in `TypeAliasType` still dispatches by tag."""
    _, problems = parser(_AliasTaggedA | _AliasTaggedB, no_leaf)({"kind": "a"}, ())
    assert [(p.loc, p.kind) for p in problems] == [(("a",), "missing_key")]


def test_by_tag_enforces_depth_and_reports_non_json_tag() -> None:
    """A discriminated union checks container depth and reports non-JSON tag values as JSON errors."""
    union_parser = parser(_TaggedA | _TaggedB, no_leaf)
    _, deep = union_parser({"kind": "a", "a": 1}, ("x",) * JSON_DEPTH)
    assert len(deep) == 1
    assert "levels" in deep[0].message
    _, non_json = union_parser({"kind": object(), "a": 1}, ())
    assert [(p.loc, p.kind) for p in non_json] == [(("kind",), "invalid_type")]
    assert "not a JSON-serializable value" in non_json[0].message
