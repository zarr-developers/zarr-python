"""JSON values checked against type annotations.

`parser_for` turns an annotation into a parser. A parser takes a JSON value and its
location. It returns the typed value and every problem found with it. Only the
annotations that describe JSON shapes have a parser:

- `int`, `float` (any number), `bool`, `str`, `None` (null) and `JSONValue`
- a `Literal` of JSON scalars
- `tuple[T, ...]`, and a tuple of a fixed length such as `tuple[T1, T2]`
- a union of these
- an object described by a TypedDict, and `Mapping[str, V]`
- a `NewType`, parsed as its supertype
- a type alias, parsed as the type it stands for

A number type may carry bounds. An integer type may carry a step. An array or string
type may carry bounds on its length. They are written with annotated-types, for example
`Annotated[int, Interval(ge=0, le=9)]`, `Annotated[int, MultipleOf(4)]` or
`Annotated[tuple[int, ...], MinLen(1)]`. A value outside the bounds is a problem.
`constraints_of` lists the supported constraints. A string type may also carry a regular
expression that it must match, written with the package's `Pattern`:
`Annotated[str, Pattern("^[a-z]+$")]`. A string that does not match is a problem.

A TypedDict is read as the typing spec defines it. This is not always what its runtime
attributes say. `typeddict_keys` reads which keys the TypedDict declares, the type of
each, whether each is required, and what any other key may hold. A parser returns a
value of its annotation. An array comes back as a tuple. An object comes back as a new
dict of the members its type allows. A member that a closed TypedDict does not declare
is reported as `unknown_key` and left out.

`check` is the entry point for a caller that has a JSON value and a TypedDict. The
public module `zarr_metadata.typed_json` exports it. This module does not know what a
declaration is. A caller with its own shapes passes a `Leaf`. The parser asks the leaf
first for every annotation at every depth, and uses the parser the leaf returns
unchanged. Parsers are compiled once per annotation and are pure functions of the value.
A union branch that did not match leaves no state behind.

`json_schema` writes the same rules as a JSON Schema. `Schemas` writes each shape as the
checker reads it. It asks a caller's `SchemaLeaf` first, the way a parser asks a `Leaf`.
"""

from __future__ import annotations

import functools
import math
import operator
import re
import sys
import types
import typing
import urllib.parse
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    Never,
    NewType,
    NoReturn,
    TypeAlias,
    TypeGuard,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import annotated_types
import typing_extensions
from typing_extensions import NoExtraItems, TypeIs, is_typeddict

from zarr_metadata._common import JSONValue
from zarr_metadata._json import (
    JSON_DEPTH,
    ValidationProblem,
    choices,
    copied,
    is_array,
    is_canonical_json,
    is_list_or_tuple,
    is_object,
    listed,
    missing_key,
    nested_past_the_levels,
    non_string_key,
    outside_of,
    refine_json,
    shown,
    with_input,
)
from zarr_metadata._pattern import Pattern

if TYPE_CHECKING:
    from collections.abc import Sized

    from zarr_metadata._json import ProblemKind


T = TypeVar("T")

Loc: TypeAlias = tuple[str | int, ...]
"""The member names and array indices that lead to a value in a document."""

Parsed: TypeAlias = tuple[object, tuple[ValidationProblem, ...]]
"""The typed value and every problem found with it, returned by a parser."""


class UnreadConstraintError(TypeError):
    """`TypeError` for `Annotated` metadata the checker does not support.

    An example is `Predicate`.
    """


Parser: TypeAlias = Callable[[object, Loc], Parsed]
"""A check of one value against one annotation.

It takes the value and its `Loc`, and returns a `Parsed`. A parser is compiled once and
run many times.
"""

Leaf: TypeAlias = Callable[[object], "Parser | None"]
"""A caller's own shapes, as a function from an annotation to its parser.

It is asked first for every annotation. It returns None to decline.
"""

# The qualifiers a TypedDict key may carry. `typing` and `typing_extensions`
# may each define one, and a TypedDict may be written with either.
_REQUIRED: Final[tuple[object, ...]] = (typing.Required, typing_extensions.Required)
_NOT_REQUIRED: Final[tuple[object, ...]] = (typing.NotRequired, typing_extensions.NotRequired)
_READ_ONLY: Final[tuple[object, ...]] = (
    typing_extensions.ReadOnly,
    getattr(typing, "ReadOnly", typing_extensions.ReadOnly),
)
_QUALIFIERS: Final[tuple[object, ...]] = (*_REQUIRED, *_NOT_REQUIRED, *_READ_ONLY)

# A `type` statement makes a `typing.TypeAliasType`, which is not the
# `typing_extensions` one on every version that has both.
_ALIASES: Final[tuple[type[typing_extensions.TypeAliasType], ...]] = (
    typing_extensions.TypeAliasType,
    cast(
        "type[typing_extensions.TypeAliasType]",
        getattr(typing, "TypeAliasType", typing_extensions.TypeAliasType),
    ),
)


def problem(
    loc: Loc, message: str, kind: ProblemKind = "invalid_type"
) -> tuple[ValidationProblem, ...]:
    """Return one problem as a one-element tuple.

    A parser can return the tuple directly. A caller that collects problems can pass it
    to `list.extend`.

    Parameters
    ----------
    loc : Loc
        The location of the problem.
    message : str
        What is wrong with the value.
    kind : ProblemKind, optional
        The kind of problem. The default, `"invalid_type"`, is a type mismatch. A value
        rule passes `"invalid_value"`.

    Returns
    -------
    tuple of ValidationProblem
        The one problem.
    """
    return (ValidationProblem(loc, message, kind),)


def is_integer(value: object) -> TypeIs[int]:
    """Return whether `value` is a JSON integer.

    A JSON integer is an `int` that is not a `bool`. `True` is an `int` in Python, but
    `true` is not a number in JSON.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is an `int` and not a `bool`.
    """
    return not isinstance(value, bool) and isinstance(value, int)


# --- annotations ---------------------------------------------------------


def strip_annotation(annotation: object) -> tuple[object, tuple[object, ...]]:
    """Split an annotation into its type and its `Annotated` metadata.

    `Required`, `NotRequired` and `ReadOnly` qualify a TypedDict key and are not part of
    the value's type. They are removed together with the `Annotated` layers, in any
    order they were written.

    Parameters
    ----------
    annotation : object
        The annotation to split.

    Returns
    -------
    tuple of (object, tuple of object)
        The type, and the metadata of every `Annotated` layer, inner layers first.
    """
    metadata: list[object] = []
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            inner, *extras = get_args(annotation)
            # Put an inner layer's metadata first, the same way `Annotated`
            # flattens nested layers.
            metadata[:0] = extras
            annotation = inner
        elif origin in _QUALIFIERS:
            (annotation,) = get_args(annotation)
        else:
            return annotation, tuple(metadata)


def unqualified(annotation: object) -> object:
    """Return a TypedDict key's annotation with its qualifiers removed.

    `Annotated` metadata is kept, because it is part of the value's type.

    Parameters
    ----------
    annotation : object
        The annotation of the key.

    Returns
    -------
    object
        The type, wrapped in `Annotated` when the annotation carried metadata.
    """
    inner, metadata = strip_annotation(annotation)
    if len(metadata) == 0:
        return inner
    return Annotated[(inner, *metadata)]


Qualifier: TypeAlias = Literal["Required", "NotRequired", "ReadOnly"]
"""The name of a qualifier on a TypedDict key.

Each name covers the qualifier of `typing` and the one of `typing_extensions`.
"""


def qualifiers(annotation: object) -> frozenset[Qualifier]:
    """Return the qualifiers on a TypedDict key's annotation.

    Qualifiers are found under any `Annotated` layers, in any order.

    Parameters
    ----------
    annotation : object
        The annotation of the key.

    Returns
    -------
    frozenset of Qualifier
        The name of each qualifier found.
    """
    found: set[Qualifier] = set()
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
            continue
        if origin in _REQUIRED:
            found.add("Required")
        elif origin in _NOT_REQUIRED:
            found.add("NotRequired")
        elif origin in _READ_ONLY:
            found.add("ReadOnly")
        else:
            return frozenset(found)
        (annotation,) = get_args(annotation)


def is_union(annotation: object) -> bool:
    return get_origin(annotation) in (typing.Union, types.UnionType)


def is_alias(annotation: object) -> TypeGuard[typing_extensions.TypeAliasType]:
    """Return whether `annotation` is a type alias that takes no type parameters.

    Parameters
    ----------
    annotation : object
        The annotation to test.

    Returns
    -------
    bool
        True for an alias such as `type Level = int`.
    """
    return isinstance(annotation, _ALIASES) and len(annotation.__type_params__) == 0


@functools.cache
def alias_value(alias: typing_extensions.TypeAliasType) -> object:
    """Return the type `alias` stands for, evaluated in the module that defined it.

    Python evaluates the value of a `type` statement on access. An alias made with
    `TypeAliasType` holds the value it was given. An alias that refers to itself, such
    as `TypeAliasType("Dtype", str | tuple[tuple[str, "Dtype"], ...])`, holds that
    reference as a string. The string is resolved in the alias's module.

    Parameters
    ----------
    alias : TypeAliasType
        A type alias.

    Returns
    -------
    object
        The evaluated type, with any `Annotated` metadata kept.

    Raises
    ------
    TypeError
        If a name in the value does not resolve in the alias's module.
    """
    try:
        # A `type` statement evaluates its value here, so a name in it that
        # does not resolve raises here too.
        holder = type(
            "_AliasValue",
            (),
            {"__annotations__": {"value": alias.__value__}, "__module__": alias.__module__},
        )
        return get_type_hints(holder, include_extras=True)["value"]
    except NameError as error:
        msg = f"{alias.__name__}: {error}; its value must resolve in its module"
        raise TypeError(msg) from error


# --- TypedDicts ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TypedDictKeys:
    """The keys a TypedDict defines for an object, read as the typing spec defines them.

    `typeddict_keys` builds one.
    """

    members: Mapping[str, tuple[object, bool]]
    """Each declared key, with the type of its value and whether it is required.

    Keys from bases are included. The type has its qualifiers removed and keeps any
    `Annotated` metadata, since a constraint there is part of the type.
    """
    extra_items: object
    """The type any undeclared key may hold.

    `Never` when the TypedDict is closed, `object` when it is open, and the
    `extra_items` type otherwise.
    """
    declared: bool
    """Whether the TypedDict or a base set `closed=` or `extra_items=`.

    A TypedDict where neither is set anywhere is open.
    """

    @property
    def required(self) -> frozenset[str]:
        """The keys an object of this TypedDict must have."""
        return frozenset(key for key, (_, required) in self.members.items() if required)

    @property
    def closed(self) -> bool:
        """Whether undeclared keys are forbidden.

        True for `closed=True` and for `extra_items=Never`.
        """
        extra_items = strip_annotation(self.extra_items)[0]
        return extra_items is Never or extra_items is NoReturn

    @property
    def open(self) -> bool:
        """Whether an undeclared key may hold any value.

        True by default, for `closed=False` and for `extra_items=object`.
        """
        return strip_annotation(self.extra_items)[0] is object


@functools.cache
def typeddict_keys(typeddict: type) -> TypedDictKeys:
    """Return the keys `typeddict` defines for an object, by the rules of the typing spec.

    A `Required` or `NotRequired` qualifier decides whether a key is required. Without
    one, the `total` setting of the class that declared the key decides. Qualifiers are
    read from the evaluated annotations, each evaluated in the module where its class
    was defined. The runtime's `__required_keys__` does not see a qualifier in an
    annotation written as a string, and `from __future__ import annotations` makes every
    annotation a string.

    `closed=True` closes the TypedDict, `extra_items=` sets the type of every other key,
    and `closed=False` opens it. A TypedDict that sets none of these inherits the
    setting of its bases. It is open when no base sets one.

    Parameters
    ----------
    typeddict : type
        A TypedDict class.

    Returns
    -------
    TypedDictKeys
        The declared keys, and what any other key may hold.

    Raises
    ------
    TypeError
        If an annotation or `extra_items` does not resolve in its module, if the
        evaluated annotations and the runtime disagree on the keys, if a key is both
        `Required` and `NotRequired`, or if the bases disagree on what an undeclared key
        may hold.
    """
    hints = dict(_hints(typeddict))
    required_at_runtime = cast("frozenset[str]", getattr(typeddict, "__required_keys__", ()))
    optional_at_runtime = cast("frozenset[str]", getattr(typeddict, "__optional_keys__", ()))
    if frozenset(hints) != required_at_runtime | optional_at_runtime:
        msg = (
            f"{typeddict.__name__}: its annotations declare {sorted(hints)!r}, and the runtime "
            f"{sorted(required_at_runtime | optional_at_runtime)!r}"
        )
        raise TypeError(msg)
    members: dict[str, tuple[object, bool]] = {}
    for key, hint in hints.items():
        said = qualifiers(hint)
        if "Required" in said and "NotRequired" in said:
            msg = f"{typeddict.__name__}.{key}: Required and NotRequired both; the spec allows one"
            raise TypeError(msg)
        if "Required" in said:
            required = True
        elif "NotRequired" in said:
            required = False
        else:
            required = key in required_at_runtime
        members[key] = (unqualified(hint), required)
    extra_items, declared = _openness(typeddict)
    return TypedDictKeys(types.MappingProxyType(members), extra_items, declared)


@functools.cache
def _hints(typeddict: type) -> Mapping[str, object]:
    """Return each key's annotation, evaluated in the module of its declaring class.

    The typing spec requires this, and `get_type_hints` does not fully do it.
    `get_type_hints` evaluates every inherited annotation in the subclass's module. A
    string inside a base's annotation, such as `tuple["Local", ...]`, is then evaluated
    where `Local` may mean something else, or nothing. `get_type_hints` also looks up
    names in the class's module first. An inherited `x: "Foo"` then resolves to the
    subclass's `Foo` when both modules define one.

    To avoid both problems, a base's keys are taken from the base. The class's own keys
    (those no base provided) are evaluated in its module, with no other namespace.

    On Python 3.11, `typing.TypedDict` does not record a class's bases, and every key is
    evaluated as the class's own. That is correct unless a string nested in a base's
    annotation names something that only the base's module has.

    Parameters
    ----------
    typeddict : type
        A TypedDict class.

    Returns
    -------
    Mapping of str to object
        The evaluated annotation of each key, with qualifiers and `Annotated` metadata
        kept.

    Raises
    ------
    TypeError
        If an annotation does not resolve in its module.
    """
    bases = _typeddict_bases(typeddict)
    hints: dict[str, object] = {}
    for base in bases:
        hints.update(_hints(base))
    written = _written(typeddict)
    inherited = [_written(base) for base in bases]
    own = {
        key: annotation
        for key, annotation in written.items()
        if not any(key in given and given[key] == annotation for given in inherited)
    }
    holder = type("_Own", (), {"__annotations__": own, "__module__": typeddict.__module__})
    try:
        hints.update(get_type_hints(holder, localns={}, include_extras=True))
    except NameError as error:
        msg = f"{typeddict.__name__}: {error}; its annotations must resolve in its module"
        raise TypeError(msg) from error
    return types.MappingProxyType(hints)


def _written(typeddict: type) -> dict[str, object]:
    """Return a TypedDict's annotations, including its bases'.

    Each is evaluated only as far as it evaluates without an exception.
    """
    if sys.version_info >= (3, 14):
        import annotationlib

        return dict(
            annotationlib.get_annotations(typeddict, format=annotationlib.Format.FORWARDREF)
        )
    return dict(vars(typeddict).get("__annotations__", {}))


def _openness(typeddict: type) -> tuple[object, bool]:
    """Return the type an undeclared key of `typeddict` may hold, and whether it is set.

    The second value is False when the type is the default and no base set one.

    Raises
    ------
    TypeError
        If `extra_items` does not resolve, or if the bases disagree and the class sets
        neither `closed=` nor `extra_items=`.
    """
    extra_items = getattr(typeddict, "__extra_items__", NoExtraItems)
    if extra_items is not NoExtraItems:
        return _extra_items_type(typeddict, extra_items), True
    closed = getattr(typeddict, "__closed__", None)
    if closed is not None:
        return (Never if closed else object), True
    inherited = [_openness(base) for base in _typeddict_bases(typeddict)]
    restricted = {extra for extra, _ in inherited if strip_annotation(extra)[0] is not object}
    if len(restricted) > 1:
        msg = (
            f"{typeddict.__name__}: its bases disagree on what a key they do not declare may "
            "hold; say it on the class, with closed= or extra_items="
        )
        raise TypeError(msg)
    if len(restricted) == 1:
        return restricted.pop(), True
    return object, any(declared for _, declared in inherited)


def _extra_items_type(typeddict: type, extra_items: object) -> object:
    """Return the `extra_items` type, evaluated in the module of `typeddict`.

    `ReadOnly` is removed and any `Annotated` metadata is kept.

    Raises
    ------
    TypeError
        If a name in `extra_items` does not resolve in the module.
    """
    holder = type(
        "_ExtraItems",
        (),
        {"__annotations__": {"extra": extra_items}, "__module__": typeddict.__module__},
    )
    try:
        extra_items = get_type_hints(holder, include_extras=True)["extra"]
    except NameError as error:
        msg = f"{typeddict.__name__}: {error}; its extra_items must resolve in its module"
        raise TypeError(msg) from error
    return unqualified(extra_items)


def _typeddict_bases(typeddict: type) -> tuple[type, ...]:
    """Return the TypedDict bases `typeddict` was declared with.

    Type arguments are removed.
    """
    bases: list[type] = []
    for base in getattr(typeddict, "__orig_bases__", ()):
        origin = get_origin(base) or base
        if isinstance(origin, type) and is_typeddict(origin):
            bases.append(origin)
    return tuple(bases)


# --- names of shapes in messages, and the shape of a value -----------------


def describe(annotation: object, seen: frozenset[object] = frozenset()) -> str:
    """Return the name of an annotation in a message, such as "an integer".

    Parameters
    ----------
    annotation : object
        The annotation to name.
    seen : frozenset of object, optional
        The type aliases already being named. An alias in it is named by its own name,
        which ends an alias that refers to itself.

    Returns
    -------
    str
        The singular name, with its article.
    """
    return _named(annotation, seen)[0]


def _named(annotation: object, seen: frozenset[object]) -> tuple[str, str]:
    """Return the singular and plural names of an annotation in a message.

    Examples are "an integer" and "integers".
    """
    inner = strip_annotation(annotation)[0]
    if inner is int:
        return "an integer", "integers"
    if inner is float:
        return "a number", "numbers"
    if inner is bool:
        return "a boolean", "booleans"
    if inner is str:
        return "a string", "strings"
    if inner is None or inner is types.NoneType:
        return "null", "nulls"
    if inner is JSONValue:
        return "a JSON value", "JSON values"
    origin = get_origin(inner)
    if origin is Literal:
        values = get_args(inner)
        listed = ", ".join(sorted(dict.fromkeys(shown(value) for value in values)))
        return choices(values), f"values in [{listed}]"
    if is_union(inner):
        # Name each shape once, since two TypedDicts are both "an object".
        # Arrays of two or more fixed lengths are named by their lengths:
        # a union reports an array against itself only when it has none of
        # them. A broader shape absorbs a narrower one: "a number" absorbs
        # "an integer", and "a string" absorbs a `Literal` of strings.
        branches = get_args(inner)
        lengths = sorted({length for length in map(fixed_length, branches) if length is not None})
        if len(lengths) > 1:
            listed = f"{', '.join(map(str, lengths[:-1]))} or {lengths[-1]}"
            arrays = (f"an array of {listed} elements", f"arrays of {listed} elements")
            rest = [branch for branch in branches if fixed_length(branch) is None]
            named = dict.fromkeys([arrays, *(_named(branch, seen) for branch in rest)])
        else:
            named = dict.fromkeys(_named(branch, seen) for branch in branches)
        if ("a number", "numbers") in named:
            named.pop(("an integer", "integers"), None)
        if ("a string", "strings") in named:
            for branch in filter(_strings_only, branches):
                named.pop(_named(branch, seen), None)
        return " or ".join(one for one, _ in named), " or ".join(many for _, many in named)
    if origin is tuple:
        arguments = get_args(inner)
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            each = _named(arguments[0], seen)[1]
            return f"an array of {each}", f"arrays of {each}"
        if len(arguments) == 2:
            pair = f"[{describe(arguments[0], seen)}, {describe(arguments[1], seen)}] pair"
            return f"a {pair}", f"{pair}s"
        return f"an array of {len(arguments)} elements", f"arrays of {len(arguments)} elements"
    if origin in (Mapping, dict) or (isinstance(inner, type) and is_typeddict(inner)):
        return "an object", "objects"
    if isinstance(inner, NewType):
        return _named(inner.__supertype__, seen)
    if is_alias(inner):
        alias = inner
        if alias in seen or _holds(alias_value(alias), alias, frozenset()):
            return f"a {alias.__name__}", f"{alias.__name__} values"
        return _named(alias_value(alias), seen | {alias})
    return "a value", "values"


def _strings_only(annotation: object) -> bool:
    """Return whether `annotation` is a `Literal` of strings.

    The name "a string" covers such a `Literal`.
    """
    inner = strip_annotation(annotation)[0]
    return get_origin(inner) is Literal and all(isinstance(value, str) for value in get_args(inner))


def _holds(annotation: object, alias: object, seen: frozenset[object]) -> bool:
    """Return whether `alias` occurs in `annotation`, following any aliases in it.

    This tells whether an alias refers to itself.
    """
    inner = strip_annotation(annotation)[0]
    if inner is alias:
        return True
    if is_alias(inner):
        if inner in seen:
            return False
        value = alias_value(inner)
        return _holds(value, alias, seen | {inner})
    return any(_holds(argument, alias, seen) for argument in get_args(inner))


def shape_of(annotation: object) -> str | None:
    """Return the top-level JSON shape an annotation allows.

    A union uses the shape to choose which branches to try. `Annotated` metadata,
    `NewType`s and type aliases are looked through.

    Parameters
    ----------
    annotation : object
        The annotation to classify.

    Returns
    -------
    str or None
        One of `"int"`, `"number"`, `"bool"`, `"str"`, `"null"`, `"tuple"` and
        `"mapping"`. None means any shape: a JSON value, a union, a `Literal` whose
        values differ in shape, or a shape that the caller's `Leaf` parses.
    """
    inner = strip_annotation(annotation)[0]
    seen: set[object] = set()
    while (isinstance(inner, NewType) or is_alias(inner)) and inner not in seen:
        seen.add(inner)
        if isinstance(inner, NewType):
            inner = strip_annotation(inner.__supertype__)[0]
        else:
            inner = strip_annotation(alias_value(inner))[0]
    if inner is int:
        return "int"
    if inner is float:
        return "number"
    if inner is bool:
        return "bool"
    if inner is str:
        return "str"
    if inner is None or inner is types.NoneType:
        return "null"
    origin = get_origin(inner)
    if origin is Literal:
        # `True` counts as a bool, not an int, as in `is_integer`.
        values: tuple[object, ...] = get_args(inner)
        shapes = {shape_of(type(value)) for value in values}
        return shapes.pop() if len(shapes) == 1 else None
    if origin is tuple:
        return "tuple"
    if origin in (Mapping, dict):
        return "mapping"
    if isinstance(inner, type) and is_typeddict(inner):
        return "mapping"
    return None


def fixed_length(annotation: object) -> int | None:
    """Return the length of a fixed-length array annotation such as `tuple[str, int]`.

    Parameters
    ----------
    annotation : object
        The annotation to measure. `Annotated` metadata and type aliases are looked
        through.

    Returns
    -------
    int or None
        The number of elements. None for any other annotation, including `tuple[int,
        ...]`.
    """
    inner = _unaliased(annotation)
    if get_origin(inner) is not tuple:
        return None
    arguments = get_args(inner)
    if len(arguments) == 2 and arguments[1] is Ellipsis:
        return None
    return len(arguments)


def _has_length(length: int | None, value: object) -> bool:
    """Return whether `value` is an array of `length` elements.

    Any value passes when `length` is None, which is a branch that is not an array of a
    fixed length.
    """
    return length is None or (is_array(value) and len(value) == length)


def has_shape(shape: str | None, value: object) -> bool:
    if shape is None:
        return True
    if shape == "int":
        return is_integer(value)
    if shape == "number":
        return not isinstance(value, bool) and isinstance(value, (int, float))
    if shape == "bool":
        return isinstance(value, bool)
    if shape == "str":
        return isinstance(value, str)
    if shape == "null":
        return value is None
    if shape == "tuple":
        return is_array(value)
    return isinstance(value, Mapping)  # "mapping"


# --- the parsers ---------------------------------------------------------
#
# A parser refines what it reads as it checks it, so it takes a value as a
# document holds it, not only canonical JSON: a scalar comes back as the
# JSON value it stands for (a `StrEnum` member as its string), an array of
# any kind of sequence comes back as a tuple, and any mapping as a dict. A
# container must sit within `JSON_DEPTH` levels of the root of the
# document, which `loc` locates it below. So a value that is not JSON is
# reported where it sits, as `refine_json` reports it, and does not hide a
# problem anywhere else in the document.


def _plain(value: object) -> bool:
    """Return whether `value` is a JSON scalar that needs no refining.

    It is one when `json.loads` builds its exact type: a `str`, `bool`, `float` or None,
    or an `int` of at most 64 bits. Nearly every value is one, and this is checked
    first, by type alone.
    """
    cls = type(value)
    if cls is str or cls is bool or cls is float or value is None:
        return True
    return cls is int and cast("int", value).bit_length() <= 64


def _container(value: object) -> bool:
    """Return whether `value` is a JSON container as Python represents one.

    A container is a mapping, or a sequence that is not text.
    """
    return is_object(value) or is_array(value)


def _too_deep(value: object, loc: Loc) -> tuple[ValidationProblem, ...]:
    """Return the problem for `value`, a container at `loc`, if it is nested too deep.

    A container is too deep when `loc` has `JSON_DEPTH` or more levels, counted from the
    root of the document. The tuple is empty otherwise.
    """
    if len(loc) < JSON_DEPTH:
        return ()
    past = nested_past_the_levels(value, loc)
    return () if past is None else (past,)


def _scalar(description: str, admits: Callable[[object], bool]) -> Parser:
    def parse(value: object, loc: Loc) -> Parsed:
        if not _plain(value) and not _container(value):
            refined, found = refine_json(value, loc)
            if len(found) != 0:
                return value, found
            value = refined
        if admits(value):
            return value, ()
        return value, problem(loc, f"expected {description}, got {shown(value)}")

    return parse


_INTEGER: Final = _scalar("an integer", is_integer)
_NUMBER: Final = _scalar(
    "a number", lambda value: not isinstance(value, bool) and isinstance(value, (int, float))
)
_BOOLEAN: Final = _scalar("a boolean", lambda value: isinstance(value, bool))
_STRING: Final = _scalar("a string", lambda value: isinstance(value, str))
_NULL: Final = _scalar("null", lambda value: value is None)


def _json(value: object, loc: Loc) -> Parsed:
    """Parse a member annotated `JSONValue`.

    Returns the value refined as JSON. A value that is not JSON is returned unchanged,
    with every reason it is not JSON, each at its own location.
    """
    refined, found = refine_json(value, loc)
    return (value if len(found) != 0 else refined), found


_JSON: Final[Parser] = _json


def one_of(allowed: tuple[object, ...]) -> Parser:
    """Return a parser for a closed set of values.

    A value matches an entry when it is equal and of the same type. JSON `true` is not
    the integer 1, though `True == 1` in Python. A value whose JSON type matches no
    entry is an `invalid_type` problem. An example is a number where every entry is a
    string. A value of a matching type that equals no entry is an `invalid_value`
    problem.

    Parameters
    ----------
    allowed : tuple of object
        The values the parser accepts.

    Returns
    -------
    Parser
        A parser that returns the value and at most one problem.
    """

    def parse(value: object, loc: Loc) -> Parsed:
        if not _plain(value) and not _container(value):
            refined, found = refine_json(value, loc)
            if len(found) != 0:
                return value, found
            value = refined
        if not any(value == entry and type(value) is type(entry) for entry in allowed):
            return value, (outside_of(loc, value, allowed),)
        return value, ()

    return parse


def sequence_of(element: Parser) -> Parser:
    """Return a parser for an array of one element type.

    Each element is parsed at its index. The parsed array is a tuple.

    Parameters
    ----------
    element : Parser
        The parser of each element.

    Returns
    -------
    Parser
        A parser that returns the tuple and the problems of every element.
    """

    def parse(value: object, loc: Loc) -> Parsed:
        if not is_list_or_tuple(value) and not is_array(value):
            return value, problem(loc, f"expected an array, got {shown(value)}")
        deep = _too_deep(value, loc)
        if len(deep) != 0:
            return value, deep
        entries = value
        parsed: list[object] = []
        found: list[ValidationProblem] = []
        for index, entry in enumerate(entries):
            item, problems = element(entry, (*loc, index))
            parsed.append(item)
            found.extend(problems)
        return tuple(parsed), tuple(found)

    return parse


def fixed_tuple(elements: Sequence[Parser], description: str) -> Parser:
    """Return a parser for an array of a fixed length.

    Each element is parsed by the parser at its position. An array of any other length
    is one problem. The parsed array is a tuple.

    Parameters
    ----------
    elements : Sequence of Parser
        The parser of each position.
    description : str
        The name of the type in a problem message.

    Returns
    -------
    Parser
        A parser that returns the tuple and the problems of every element.
    """

    def parse(value: object, loc: Loc) -> Parsed:
        if not is_list_or_tuple(value) and not is_array(value):
            return value, problem(loc, f"expected {description}, got {shown(value)}")
        deep = _too_deep(value, loc)
        if len(deep) != 0:
            return value, deep
        entries = tuple(value)
        if len(entries) != len(elements):
            return entries, problem(loc, f"expected {description}, got {shown(entries)}")
        parsed: list[object] = []
        found: list[ValidationProblem] = []
        for position, (element, entry) in enumerate(zip(elements, entries, strict=True)):
            item, problems = element(entry, (*loc, position))
            parsed.append(item)
            found.extend(problems)
        return tuple(parsed), tuple(found)

    return parse


Branch: TypeAlias = tuple[str | None, int | None, Parser, frozenset[str] | None]
"""A branch of a union, as a tuple of four parts.

The parts are:

- its top-level shape, from `shape_of`
- its length if it is an array of a fixed length, from `fixed_length`
- its parser
- its keys if it is a TypedDict
"""

Tag: TypeAlias = tuple[str, Mapping[tuple[type, object], int]]
"""A key every branch requires as a `Literal`, and the branch each value selects.

The mapping takes the type and the value of the tag to the index of the branch.
"""


def any_of(
    branches: Sequence[Branch],
    description: str,
    tag: Tag | None = None,
    literals: frozenset[int] = frozenset(),
    allowed: tuple[JSONValue, ...] = (),
) -> Parser:
    """Return a parser for a union, which parses a value by the matching branch.

    Only the branches whose top-level shape matches the value are tried. A branch that
    is an array of a fixed length is tried only on an array of that length. A bad
    element inside an array is then reported at its position, and the whole array is not
    reported as wrong. A value that matches no branch's shape is one problem, with the
    expected shapes.

    With a `tag`, the value of the tag member of an object selects the branch, and the
    problems are that branch's problems. A missing tag, or a tag value no branch has, is
    one problem.

    Otherwise the value is parsed by the first branch that reports no problem. Among
    TypedDict branches, it is the one that declares the most of the value's members. If
    every branch reports problems, the parser returns what the branch with the fewest
    problems returned.

    When only `Literal` branches tried the value, and it is none of their values, it is
    one problem with the expected shapes. Naming one `Literal` would leave out the other
    branches. The problem carries `allowed` under `expected` in its `ctx`.

    Parameters
    ----------
    branches : Sequence of Branch
        The branches, in the order the union lists them.
    description : str
        The name of the union in a problem message.
    tag : Tag, optional
        The key that selects a branch. It applies when every branch is a TypedDict that
        requires the key as a `Literal` of values unique to that branch.
    literals : frozenset of int, optional
        The index of each branch that is a `Literal`.
    allowed : tuple of JSONValue, optional
        The values of every `Literal` branch, in the order the message names them.

    Returns
    -------
    Parser
        A parser that returns what the chosen branch returned.
    """
    ctx: dict[str, JSONValue] = {"expected": allowed}

    def parse(value: object, loc: Loc) -> Parsed:
        present = _keys_of(value)
        if tag is not None and present is not None:
            return _by_tag(branches, tag, value, loc)
        clean: list[tuple[int, int, Parsed]] = []
        failed: list[tuple[int, int, Parsed]] = []
        for index, (shape, length, branch, keys) in enumerate(branches):
            if not has_shape(shape, value) or not _has_length(length, value):
                continue
            result = branch(value, loc)
            if len(result[1]) != 0:
                failed.append((len(result[1]), index, result))
            elif keys is None or present is None:
                return result
            else:
                clean.append((-len(keys & present), index, result))
        if len(clean) != 0:
            return min(clean, key=lambda found: found[:2])[2]
        message = f"expected {description}, got {shown(value)}"
        if len(failed) != 0 and all(index in literals for _, index, _ in failed):
            # A `Literal` reports one problem, of the kind its own check decided.
            kind = min(failed, key=lambda found: found[:2])[2][1][0].kind
            return value, (ValidationProblem(loc, message, kind, ctx=ctx),)
        if len(failed) != 0:
            return min(failed, key=lambda found: found[:2])[2]
        return value, problem(loc, message)

    return parse


def _by_tag(branches: Sequence[Branch], tag: Tag, value: object, loc: Loc) -> Parsed:
    """Parse `value` with the branch its tag selects.

    A missing tag, or a tag value no branch has, is one problem at the tag's location.
    """
    key, picks = tag
    if not is_object(value):
        return value, (missing_key(loc, key),)
    deep = _too_deep(value, loc)
    if len(deep) != 0:
        return value, deep
    if key not in value:
        return value, (missing_key(loc, key),)
    said = value[key]
    if not _plain(said) and not _container(said):
        refined, found = refine_json(said, (*loc, key))
        if len(found) != 0:
            return value, found
        said = refined
    index = picks.get((type(said), said)) if _hashable(said) else None
    if index is None:
        return value, (outside_of((*loc, key), said, tuple(entry for _, entry in picks)),)
    _, _, parse, _ = branches[index]
    return parse(value, loc)


def _keys_of(value: object) -> AbstractSet[str] | None:
    """Return the member names of `value` if it is a JSON object, else None."""
    if is_object(value):
        return {key for key in value if isinstance(key, str)}
    return None


def _hashable(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float))


def object_of(members: Mapping[str, tuple[Parser, bool]], extra: Parser | None) -> Parser:
    """Return a parser for an object with declared members.

    Each declared member is parsed at its own name. A missing required member is a
    `missing_key` problem. A member the object does not declare is parsed by `extra`.
    With no `extra`, such a member is an `unknown_key` problem and is left out of the
    parsed object. A member whose name is not a string is a problem and is left out. The
    parsed object is a new dict, with members in their input order.

    Parameters
    ----------
    members : Mapping of str to (Parser, bool)
        For each declared member, its parser and whether it is required.
    extra : Parser or None
        The parser of every other member. None for a closed TypedDict.

    Returns
    -------
    Parser
        A parser that returns the dict and the problems of every member.
    """

    def parse(value: object, loc: Loc) -> Parsed:
        if not is_object(value):
            return value, problem(loc, f"expected an object, got {shown(value)}")
        deep = _too_deep(value, loc)
        if len(deep) != 0:
            return value, deep
        entries = value
        parsed: dict[str, object] = {}
        found: list[ValidationProblem] = []
        for key, entry in entries.items():
            if not isinstance(key, str):
                found.append(non_string_key(key, loc))
                continue
            if key in members:
                continue
            if extra is None:
                found.extend(problem((*loc, key), f"unexpected key {key!r}", "unknown_key"))
                # Left out, but still refined: a value that is not JSON is
                # a problem whatever key holds it.
                found.extend(refine_json(entry, (*loc, key))[1])
                continue
            parsed[key], problems = extra(entry, (*loc, key))
            found.extend(problems)
        for key, (member, required) in members.items():
            if key in entries:
                parsed[key], problems = member(entries[key], (*loc, key))
                found.extend(problems)
            elif required:
                found.append(missing_key(loc, key))
        return {
            key: parsed[key] for key in entries if isinstance(key, str) and key in parsed
        }, tuple(found)

    return parse


def mapping_of(value: Parser) -> Parser:
    """Return a parser for an object with any member names.

    It is the open counterpart of `object_of`. A `Mapping[str, V]` restricts the type of
    each value and not the names. A member whose name is not a string is a problem and
    is left out.

    Parameters
    ----------
    value : Parser
        The parser of each member's value.

    Returns
    -------
    Parser
        A parser that returns a new dict and the problems of every member.
    """

    def parse(candidate: object, loc: Loc) -> Parsed:
        if not is_object(candidate):
            return candidate, problem(loc, f"expected an object, got {shown(candidate)}")
        deep = _too_deep(candidate, loc)
        if len(deep) != 0:
            return candidate, deep
        entries = candidate
        parsed: dict[str, object] = {}
        found: list[ValidationProblem] = []
        for key, entry in entries.items():
            if not isinstance(key, str):
                found.append(non_string_key(key, loc))
                continue
            item, problems = value(entry, (*loc, key))
            parsed[key] = item
            found.extend(problems)
        return parsed, tuple(found)

    return parse


# --- constraints ---------------------------------------------------------

Constraints: TypeAlias = Mapping[str, int | float]
"""The constraints a type carries, by name.

The names are `gt`, `ge`, `lt`, `le`, `multiple_of`, `min_length` and `max_length`.
Examples are `{"ge": 0, "le": 9}` and `{"min_length": 1}`.
"""


@dataclass(frozen=True, slots=True)
class _Constraint:
    """A constraint the checker supports, with how it is checked and written."""

    marker: type
    """The annotated-types class.

    Its attribute named after the constraint holds the bound.
    """
    keywords: Mapping[str | None, str]
    """The JSON Schema keyword for the constraint, by the shape it is applied to.

    The shapes are those of `shape_of`. The constraint applies to no other shape.
    """
    holds: Callable[[float, float], bool]
    """The test that a measured value satisfies the bound.

    It is called with the measured value and the bound.
    """
    slot: Literal["below", "above", "step"]
    """Which of a type's constraints it is: a lower bound, an upper bound or a step.

    A type takes one of each.
    """
    of: Literal["number", "integer", "length"]
    """What the bound limits: a number, an integer or a length.

    The length is that of an array or a string.
    """


_CONSTRAINTS: Final[Mapping[str, _Constraint]] = {
    "gt": _Constraint(
        annotated_types.Gt,
        {"int": "exclusiveMinimum", "number": "exclusiveMinimum"},
        operator.gt,
        "below",
        "number",
    ),
    "ge": _Constraint(
        annotated_types.Ge, {"int": "minimum", "number": "minimum"}, operator.ge, "below", "number"
    ),
    "lt": _Constraint(
        annotated_types.Lt,
        {"int": "exclusiveMaximum", "number": "exclusiveMaximum"},
        operator.lt,
        "above",
        "number",
    ),
    "le": _Constraint(
        annotated_types.Le, {"int": "maximum", "number": "maximum"}, operator.le, "above", "number"
    ),
    "multiple_of": _Constraint(
        annotated_types.MultipleOf,
        {"int": "multipleOf"},
        lambda value, step: value % step == 0,
        "step",
        "integer",
    ),
    "min_length": _Constraint(
        annotated_types.MinLen,
        {"tuple": "minItems", "str": "minLength"},
        operator.ge,
        "below",
        "length",
    ),
    "max_length": _Constraint(
        annotated_types.MaxLen,
        {"tuple": "maxItems", "str": "maxLength"},
        operator.le,
        "above",
        "length",
    ),
}
"""The annotated-types constraints the checker supports, by name.

The name is also the attribute of the marker that holds the bound.
"""

_NAMES: Final = (*(each.marker.__name__ for each in _CONSTRAINTS.values()), Pattern.__name__)
"""The names of the supported markers: those of `_CONSTRAINTS`, in its order, then `Pattern`."""

_MARKERS: Final = f"{', '.join(_NAMES[:-1])} and {_NAMES[-1]}"
"""The supported markers as a `TypeError` message lists them.

The value is "Gt, Ge, Lt, Le, MultipleOf, MinLen, MaxLen and Pattern".
"""

_MEASURED: Final[Mapping[str, str]] = {
    "number": "a bound is on a number",
    "integer": "a step is on an integer",
    "length": "a bound is on an array or a string",
}
"""What a `TypeError` message says a constraint applies to, by what it limits."""

_SECOND: Final[Mapping[str, str]] = {
    "below": "bound from below",
    "above": "bound from above",
    "step": "step",
}
"""What a `TypeError` message calls a second constraint in a slot, by slot."""

_STRICTER: Final[Mapping[str, Callable[[int | float, int | float], int | float]]] = {
    "below": max,
    "above": min,
    "step": lambda one, other: math.lcm(int(one), int(other)),
}
"""The function that merges two constraints of a slot into one, by slot.

A value meets the merged constraint exactly when it meets both. It is the stricter
bound, or the least common multiple of two steps.
"""

_EXCLUSIVE: Final = frozenset({"gt", "lt"})
"""The names of the exclusive bounds, which a value may not equal."""


def constraints_of(metadata: Sequence[object]) -> dict[str, int | float]:
    """Return the constraints in the metadata of an `Annotated` type, by name.

    The supported constraints are those of annotated-types:

    - `Gt`, `Ge`, `Lt` and `Le` bound a number.
    - `MultipleOf` is a step that an integer is a multiple of.
    - `MinLen` and `MaxLen` bound the length of an array or a string.
    - `Interval` and `Len` unpack to the constraints above.

    A note (a string or a `Doc`) does not constrain the value and is skipped. A `Pattern`
    is skipped too. `patterns_of` reads it.

    A bound is stored as the number it equals, which is an `int` when the number is
    whole. `Ge(True)`, `Ge(1.0)` and `Ge(1)` are the same bound. Python's `Annotated`
    cache treats equal metadata as identical and may return any of them in place of
    another.

    Parameters
    ----------
    metadata : Sequence of object
        The metadata that `strip_annotation` returns.

    Returns
    -------
    dict of str to int or float
        Each bound under the name of its constraint: `gt`, `ge`, `lt`, `le`,
        `multiple_of`, `min_length` or `max_length`. It holds at most one lower bound,
        one upper bound and one step.

    Raises
    ------
    UnreadConstraintError
        If an item is a constraint the checker does not support, such as `Predicate` or
        pydantic's `Field`. The type would otherwise declare a rule that the checker
        does not enforce. It is a `TypeError`.
    TypeError
        If there is a second bound on the same side or a second step, if a bound is not
        a finite number, if a step is not a positive integer, or if a length bound is
        not a non-negative integer.
    """
    said: dict[str, int | float] = {}
    for item in _unpacked(metadata):
        if isinstance(item, (str, typing_extensions.Doc, Pattern)):
            continue
        name = next(
            (name for name, each in _CONSTRAINTS.items() if isinstance(item, each.marker)), None
        )
        if name is None:
            msg = f"{item!r} is not a constraint the checker reads, which are {_MARKERS}"
            raise UnreadConstraintError(msg)
        constraint = _CONSTRAINTS[name]
        if any(
            _CONSTRAINTS[held].slot == constraint.slot and _CONSTRAINTS[held].of == constraint.of
            for held in said
        ):
            msg = f"{item!r} is a second {_SECOND[constraint.slot]}; a type takes one of each"
            raise TypeError(msg)
        said[name] = _read_bound(item, name, constraint.of)
    return said


def _unpacked(metadata: Sequence[object]) -> Iterator[object]:
    """Yield each item of `metadata`, with each group of constraints unpacked.

    An `Interval` is such a group.
    """
    for item in metadata:
        if isinstance(item, annotated_types.GroupedMetadata):
            yield from _unpacked(tuple(cast("Sequence[object]", item)))
        else:
            yield item


def _bound(item: object, name: str) -> int | float:
    """Return the number that `item` holds under `name`, an `int` when it is whole.

    Raises
    ------
    TypeError
        If it is not a finite number.
    """
    bound = cast("object", getattr(item, name))
    if isinstance(bound, int):
        return int(bound)  # a `bool` becomes its integer, as in the `Annotated` cache
    if isinstance(bound, float) and math.isfinite(bound):
        return int(bound) if bound.is_integer() else bound
    msg = f"{item!r}: a bound is a finite number"
    raise TypeError(msg)


def _read_bound(item: object, name: str, of: str) -> int | float:
    """Return the bound that `item` holds under `name`, read as a limit on `of`.

    `of` is `"number"`, `"integer"` or `"length"`.

    Raises
    ------
    TypeError
        If the bound cannot limit `of`.
    """
    if of == "number":
        return _bound(item, name)
    if of == "integer":
        return _step(item, name)
    return _length(item, name)


def _step(item: object, name: str) -> int:
    """Return the step that `item` holds under `name`.

    Raises
    ------
    TypeError
        If it is not a positive integer, which JSON Schema requires of `multipleOf`.
    """
    bound = _bound(item, name)
    if isinstance(bound, int) and bound > 0:
        return bound
    msg = f"{item!r}: a step is a positive integer"
    raise TypeError(msg)


def _length(item: object, name: str) -> int:
    """Return the length bound that `item` holds under `name`.

    Raises
    ------
    TypeError
        If it is not a non-negative integer.
    """
    bound = _bound(item, name)
    if isinstance(bound, int) and bound >= 0:
        return bound
    msg = f"{item!r}: a length bound is a non-negative integer"
    raise TypeError(msg)


def _constrainable(inner: object, said: Constraints) -> None:
    """Check that each constraint in `said` limits the type `inner`.

    Raises
    ------
    TypeError
        If a bound is on a type that is not a number, a step is on a type that is not an
        integer, or a length bound is on a type that is not an array or a string.
    """
    shape = shape_of(inner)
    for of, applies in _MEASURED.items():
        names = [name for name in said if _CONSTRAINTS[name].of == of]
        if any(shape not in _CONSTRAINTS[name].keywords for name in names):
            msg = f"{', '.join(names)}: {applies}, and {describe(inner)} is not one"
            raise TypeError(msg)


def patterns_of(metadata: Sequence[object]) -> tuple[Pattern, ...]:
    """Return each `Pattern` in the metadata of an `Annotated` type, in the order written.

    Parameters
    ----------
    metadata : Sequence of object
        The metadata that `strip_annotation` returns.

    Returns
    -------
    tuple of Pattern
        The patterns.
    """
    return tuple(item for item in _unpacked(metadata) if isinstance(item, Pattern))


def _pattern_within(inner: object) -> Pattern | None:
    """Return the first `Pattern` on a `NewType` or a type alias that `inner` is built from."""
    seen: set[object] = set()
    while (isinstance(inner, NewType) or is_alias(inner)) and inner not in seen:
        seen.add(inner)
        within = inner.__supertype__ if isinstance(inner, NewType) else alias_value(inner)
        inner, metadata = strip_annotation(within)
        patterns = patterns_of(metadata)
        if len(patterns) != 0:
            return patterns[0]
    return None


def _limits(inner: object, metadata: Sequence[object]) -> tuple[Constraints, Pattern | None]:
    """Return the constraints and the pattern in `metadata`, the metadata of the type `inner`.

    Raises
    ------
    TypeError
        If the checker does not support an item of the metadata. If a constraint is on a
        type it does not limit. If a pattern is on a type that is not a string. If the
        type carries two patterns, counting one on a `NewType` or a type alias it is
        built from.
    """
    said = constraints_of(metadata)
    _constrainable(inner, said)
    patterns = patterns_of(metadata)
    if len(patterns) == 0:
        return said, None
    if shape_of(inner) != "str":
        msg = f"{patterns[0]!r}: a pattern is on a string, and {describe(inner)} is not one"
        raise TypeError(msg)
    second = patterns[1] if len(patterns) > 1 else _pattern_within(inner)
    if second is not None:
        msg = (
            f"a string type carries one pattern, and this one carries {patterns[0]!r} and "
            f"{second!r}; write one expression for both"
        )
        raise TypeError(msg)
    return said, patterns[0]


def matching(parse: Parser, description: str, pattern: Pattern) -> Parser:
    """Wrap `parse`, the parser of a string type, to also check `pattern`.

    A string that does not match is one `invalid_value` problem. Its message says what
    `pattern.expected` says, for example 'expected lower-case letters, got "A"'. With no
    `expected` it shows the expression: 'expected a string that matches the pattern
    ^[a-z]+$, got "A"'. The `ctx` of the problem holds the expression as `pattern`, the
    name pydantic uses.

    The pattern is checked only when `parse` reports no problem, the same as a bound.

    Parameters
    ----------
    parse : Parser
        The parser of the string type.
    description : str
        The description of the type that `describe` returns.
    pattern : Pattern
        The pattern to check.

    Returns
    -------
    Parser
        The wrapped parser.
    """
    expected = (
        f"{description} that matches the pattern {pattern.pattern}"
        if pattern.expected is None
        else pattern.expected
    )
    ctx: dict[str, JSONValue] = {"pattern": pattern.pattern}
    search = re.compile(pattern.pattern).search
    return functools.partial(_parse_matching, parse, search, f"expected {expected}", ctx)


def _parse_matching(
    parse: Parser,
    search: Callable[[str], object],
    expected: str,
    ctx: Mapping[str, JSONValue],
    value: object,
    loc: Loc,
) -> Parsed:
    typed, found = parse(value, loc)
    if len(found) != 0 or search(cast("str", typed)) is not None:
        return typed, found
    message = f"{expected}, got {shown(value)}"
    return typed, (ValidationProblem(loc, message, "invalid_value", ctx=ctx),)


def constrained(
    parse: Parser, description: str, said: Constraints, unit: str = "element"
) -> Parser:
    """Wrap `parse` to also check the constraints its type carries.

    A bound limits a number. A step limits what an integer is a multiple of. A length
    bound limits the number of `unit`s in the value: the elements of an array, or the
    characters of a string. Characters are code points, the way JSON Schema counts them.

    A value that fails a constraint is one `invalid_value` problem. Its message states
    what the type allows, for example "expected an integer in [0, 9], got 12", "expected
    an integer > 0 that is a multiple of 4, got 6" or "expected an array of integers
    with at least 1 element, got []". Its `ctx` holds the constraints by name.

    The constraints are checked only on a value of the type: when `parse` reports no
    problem, or only `unknown_key` problems. A member reported as `unknown_key` is left
    out before the constraints are checked.

    Parameters
    ----------
    parse : Parser
        The parser of the type.
    description : str
        The name of the type in the message.
    said : Constraints
        The constraints to check.
    unit : str, optional
        What a length bound counts, in the singular. Defaults to `"element"`.

    Returns
    -------
    Parser
        A parser that returns what `parse` returns, with the problem added.
    """
    expected = f"expected {description} {_admitted(said, unit)}"
    ctx: dict[str, JSONValue] = dict(said)
    checks = tuple(
        (_CONSTRAINTS[name].holds, bound, _CONSTRAINTS[name].of == "length")
        for name, bound in said.items()
    )

    def parse_constrained(value: object, loc: Loc) -> Parsed:
        typed, found = parse(value, loc)
        if any(each.kind != "unknown_key" for each in found):
            return typed, found
        for keeps, bound, length in checks:
            measured = len(cast("Sized", typed)) if length else cast("float", typed)
            if not keeps(measured, bound):
                message = f"{expected}, got {shown(value)}"
                return typed, (*found, ValidationProblem(loc, message, "invalid_value", ctx=ctx))
        return typed, found

    return parse_constrained


def _admitted(said: Constraints, unit: str) -> str:
    """Return the message text for what the constraints allow, to follow the type.

    Examples are "in [0, 9]", ">= 1", "> 0 that is a multiple of 4" and "with at least 1
    element".
    """
    if any(_CONSTRAINTS[name].of == "length" for name in said):
        return _admitted_lengths(said.get("min_length"), said.get("max_length"), unit)
    low = next(
        ((name, bound) for name, bound in said.items() if _CONSTRAINTS[name].slot == "below"), None
    )
    high = next(
        ((name, bound) for name, bound in said.items() if _CONSTRAINTS[name].slot == "above"), None
    )
    bounded = _admitted_range(low, high)
    step = said.get("multiple_of")
    if step is None:
        return bounded
    multiple = f"that is a multiple of {shown(step)}"
    return multiple if bounded == "" else f"{bounded} {multiple}"


def _admitted_range(
    low: tuple[str, int | float] | None, high: tuple[str, int | float] | None
) -> str:
    """Return the message text for the range a lower and an upper bound allow.

    Each bound is given with its name. Examples are "in [0, 9]", "in (0, 1)" and ">= 1".
    The string is empty without either bound.
    """
    if low is not None and high is not None:
        opening = "(" if low[0] in _EXCLUSIVE else "["
        closing = ")" if high[0] in _EXCLUSIVE else "]"
        return f"in {opening}{shown(low[1])}, {shown(high[1])}{closing}"
    if low is not None:
        return f"{'>' if low[0] in _EXCLUSIVE else '>='} {shown(low[1])}"
    if high is not None:
        return f"{'<' if high[0] in _EXCLUSIVE else '<='} {shown(high[1])}"
    return ""


def _admitted_lengths(low: float | None, high: float | None, unit: str) -> str:
    """Return the message text for the lengths that length bounds allow.

    Lengths are counted in `unit`s. Examples are "with at least 1 element" and "with 1
    to 3 characters".
    """
    if low is not None and high is not None:
        if low == high:
            return f"with {_counted(low, unit)}"
        return f"with {shown(low)} to {_counted(high, unit)}"
    if low is not None:
        return f"with at least {_counted(low, unit)}"
    return f"with at most {_counted(cast('float', high), unit)}"


def _counted(count: float, unit: str) -> str:
    """Return a number of `unit`s as a message writes it, such as "3 characters"."""
    return f"{shown(count)} {unit}{'' if count == 1 else 's'}"


# --- the compiler --------------------------------------------------------

_Building: TypeAlias = dict[object, Parser]
"""The parsers of one compilation, keyed by the TypedDict or alias each one parses.

A TypedDict or alias is added before its compilation finishes, as a parser that forwards
to the one being built. A type that refers to itself then compiles to a parser that
calls itself.
"""


def _union(inner: object, leaf: Leaf, building: _Building) -> Parser | None:
    arguments = get_args(inner)
    branches: list[Branch] = []
    for branch in arguments:
        member = _compile(branch, leaf, building)
        if member is None:
            return None
        typeddict = _unaliased(branch)
        keys = (
            frozenset(typeddict_keys(typeddict).members)
            if isinstance(typeddict, type) and is_typeddict(typeddict)
            else None
        )
        branches.append((shape_of(branch), fixed_length(branch), member, keys))
    literals = frozenset(
        index for index, branch in enumerate(arguments) if get_origin(_unaliased(branch)) is Literal
    )
    # Each `Literal` names its values in the order `listed` gives, and the
    # union names its branches in order. A value is kept once, by its JSON
    # text, so `false` and `0` stay two values, as in `listed`.
    allowed: tuple[JSONValue, ...] = tuple(
        {
            shown(value): value
            for index in sorted(literals)
            for value in listed(get_args(_unaliased(arguments[index])))
        }.values()
    )
    return any_of(branches, describe(inner), _tag(arguments), literals, allowed)


def _unaliased(annotation: object) -> object:
    """Return `annotation` without `Annotated` metadata and with type aliases resolved.

    Each alias is replaced by its value until what remains is not an alias.
    """
    inner = strip_annotation(annotation)[0]
    seen: set[object] = set()
    while is_alias(inner) and inner not in seen:
        seen.add(inner)
        inner = strip_annotation(alias_value(inner))[0]
    return inner


def _tag(arguments: Sequence[object]) -> Tag | None:
    """Return the key that tells which of these TypedDicts a value is, or None.

    Every branch must require the key, as a `Literal` whose values no other branch has.
    A union of configurations writes this discriminator as `name`. None when a branch is
    not a TypedDict or no key qualifies.
    """
    typeddicts = [_unaliased(argument) for argument in arguments]
    if not all(isinstance(typed, type) and is_typeddict(typed) for typed in typeddicts):
        return None
    keys = [typeddict_keys(cast("type", typed)) for typed in typeddicts]
    shared = set(keys[0].required)
    for each in keys[1:]:
        shared &= each.required
    for key in sorted(shared):
        picks: dict[tuple[type, object], int] = {}
        for index, each in enumerate(keys):
            annotation = _unaliased(each.members[key][0])
            if get_origin(annotation) is not Literal:
                break
            values: tuple[object, ...] = get_args(annotation)
            if any((type(entry), entry) in picks for entry in values):
                break
            picks.update({(type(entry), entry): index for entry in values})
        else:
            return key, types.MappingProxyType(picks)
    return None


def _tuple(inner: object, leaf: Leaf, building: _Building) -> Parser | None:
    arguments = get_args(inner)
    if len(arguments) == 2 and arguments[1] is Ellipsis:
        element = _compile(arguments[0], leaf, building)
        return None if element is None else sequence_of(element)
    elements: list[Parser] = []
    for argument in arguments:
        element = _compile(argument, leaf, building)
        if element is None:
            return None
        elements.append(element)
    return fixed_tuple(elements, describe(inner))


def _mapping(inner: object, leaf: Leaf, building: _Building) -> Parser | None:
    arguments = get_args(inner)
    if len(arguments) != 2 or arguments[0] is not str:
        return None
    value = _compile(arguments[1], leaf, building)
    return None if value is None else mapping_of(value)


def _recursive(
    key: object, building: _Building, compile_: Callable[[], Parser | None]
) -> Parser | None:
    """Return the parser `compile_` builds for `key`.

    `key` is a TypedDict or alias that may refer to itself. None when `compile_` returns
    None, or when an alias resolves back to itself without passing through a container.
    """
    if key in building:
        return building[key]
    built: list[Parser] = []

    def placeholder(value: object, loc: Loc) -> Parsed:
        return built[0](value, loc)

    building[key] = placeholder
    parser = compile_()
    if parser is None or parser is placeholder:
        building.pop(key, None)
        return None
    built.append(parser)
    building[key] = parser
    return parser


def _object(typeddict: type, leaf: Leaf, building: _Building) -> Parser | None:
    def compile_() -> Parser | None:
        keys = typeddict_keys(typeddict)
        members: dict[str, tuple[Parser, bool]] = {}
        for key, (annotation, required) in keys.members.items():
            member = _compile(annotation, leaf, building)
            if member is None:
                return None
            members[key] = (member, required)
        if keys.closed:
            return object_of(members, None)
        if keys.open:
            # Any JSON value is allowed. A note does not change that, and a
            # bound or a pattern cannot apply, but the metadata is still checked.
            _limits(object, strip_annotation(keys.extra_items)[1])
            return object_of(members, _JSON)
        extra = _compile(keys.extra_items, leaf, building)
        return None if extra is None else object_of(members, extra)

    return _recursive(typeddict, building, compile_)


def _alias(
    alias: typing_extensions.TypeAliasType, leaf: Leaf, building: _Building
) -> Parser | None:
    return _recursive(alias, building, lambda: _compile(alias_value(alias), leaf, building))


_LITERAL_TYPES: Final[frozenset[type]] = frozenset({str, int, bool, types.NoneType})


def _safe_repr(value: object) -> str:
    """Return `repr(value)`, falling back to its type name when `repr` fails (e.g., huge ints)."""
    try:
        return repr(value)
    except ValueError:
        return f"<{type(value).__name__}>"


def _literal_value(value: object) -> bool:
    """Return whether `value` is a plain JSON literal (not an enum, bytes, or huge int)."""
    return type(value) in _LITERAL_TYPES and is_canonical_json(value)


def _literal(inner: object) -> Parser | None:
    values: tuple[object, ...] = get_args(inner)
    if not all(_literal_value(value) for value in values):
        return None  # an enum member, bytes, or unwritable int: JSON cannot hold these
    # Sort the values, because `get_args` may not report them in the order
    # this `Literal` was written in. Two `Literal`s over the same values
    # compare and hash equal, so every later one resolves to the first one
    # built anywhere in the process. The parse is a membership test either
    # way. Sorting keeps the message that lists the values independent of
    # import order.
    return one_of(tuple(sorted(values, key=repr)))


def _compile(annotation: object, leaf: Leaf, building: _Building) -> Parser | None:
    inner, metadata = strip_annotation(annotation)
    parse = _compile_type(inner, leaf, building)
    if parse is None or len(metadata) == 0:
        return parse
    if len(constraints_of(metadata)) == 0 and len(patterns_of(metadata)) == 0:
        return parse
    said, pattern = _limits(inner, metadata)
    if len(said) != 0:
        unit = "character" if shape_of(inner) == "str" else "element"
        parse = constrained(parse, describe(inner), said, unit)
    # A string outside its length bounds is reported once, by the bounds.
    if pattern is not None:
        parse = matching(parse, describe(inner), pattern)
    return parse


def _compile_type(inner: object, leaf: Leaf, building: _Building) -> Parser | None:
    """Return the parser of a type with `Annotated` already removed."""
    found = leaf(inner)
    if found is not None:
        return found
    if inner is int:
        return _INTEGER
    if inner is float:
        return _NUMBER
    if inner is bool:
        return _BOOLEAN
    if inner is str:
        return _STRING
    if inner is None or inner is types.NoneType:
        return _NULL
    if inner is JSONValue:
        return _JSON
    origin = get_origin(inner)
    if origin is Literal:
        return _literal(inner)
    if is_union(inner):
        return _union(inner, leaf, building)
    if origin is tuple:
        return _tuple(inner, leaf, building)
    if origin in (Mapping, dict):
        return _mapping(inner, leaf, building)
    if isinstance(inner, type) and is_typeddict(inner):
        return _object(inner, leaf, building)
    if isinstance(inner, NewType):
        # In a document, a `NewType` is the same as its supertype. The
        # distinction exists only in code, to mark a value the code has
        # already checked.
        return _compile(inner.__supertype__, leaf, building)
    if is_alias(inner):
        return _alias(inner, leaf, building)
    return None


def parser_for(annotation: object, leaf: Leaf) -> Parser | None:
    """Return the parser for an annotation, or None if the annotation has none.

    The module docstring lists the supported annotations. Any other annotation has no
    parser. `leaf` is asked first, for the annotation and at every depth inside a union,
    an array or an object. The parser it returns is used unchanged.

    Parameters
    ----------
    annotation : object
        The annotation to compile.
    leaf : Leaf
        The caller's own shapes. Pass `no_leaf` for none.

    Returns
    -------
    Parser or None
        The parser. None if the annotation, or a part of it, is not supported.

    Raises
    ------
    UnreadConstraintError
        If `Annotated` metadata holds a constraint the checker does not support.
    TypeError
        If a TypedDict's annotations do not resolve, or its bases disagree on what its
        other keys hold. The message names the TypedDict. Also raised for a constraint
        on a type it does not limit.
    """
    return _compile(annotation, leaf, {})


def no_leaf(annotation: object) -> Parser | None:
    """Return None for every annotation.

    It is the `Leaf` for a caller with no shapes of its own.

    Parameters
    ----------
    annotation : object
        Ignored.
    """
    return None


def parser(annotation: object, leaf: Leaf) -> Parser:
    """Return the parser for an annotation, or raise if it has none.

    Parameters
    ----------
    annotation : object
        The annotation to compile.
    leaf : Leaf
        The caller's own shapes. Pass `no_leaf` for none.

    Returns
    -------
    Parser
        The parser.

    Raises
    ------
    UnreadConstraintError
        If the annotation holds a constraint the checker does not support.
    TypeError
        If the annotation, or a part of it, has no parser. For a TypedDict, the message
        names the part.
    """
    try:
        found = parser_for(annotation, leaf)
    except TypeError as error:
        inner = strip_annotation(annotation)[0]
        if isinstance(inner, type) and is_typeddict(inner):
            unread = unread_in(inner, leaf)
            if unread is not None:
                if unread.constraint:
                    raise UnreadConstraintError(unread.message) from error
                raise TypeError(unread.message) from error
        raise
    if found is None:
        inner = strip_annotation(annotation)[0]
        unread = unread_in(inner, leaf) if isinstance(inner, type) and is_typeddict(inner) else None
        if unread is None:
            msg = f"{_safe_repr(annotation)} is not a shape JSON takes"
            raise TypeError(msg)
        if unread.constraint:
            raise UnreadConstraintError(unread.message)
        raise TypeError(unread.message)
    return found


@dataclass(frozen=True, slots=True)
class Unread:
    """The part of a TypedDict that has no parser, as `unread_in` finds it."""

    message: str
    """The part, named down to the TypedDict that contains it, and why it is unread."""
    constraint: bool
    """Whether the part is a constraint the checker does not support.

    A rule can check such a constraint instead.
    """


def unread_in(typeddict: type, leaf: Leaf) -> Unread | None:
    """Return the part of `typeddict` that has no parser.

    Parameters
    ----------
    typeddict : type
        A TypedDict class.
    leaf : Leaf
        The caller's own shapes.

    Returns
    -------
    Unread or None
        The part, named down to the TypedDict that contains it. None if every part has a
        parser.

    Raises
    ------
    TypeError
        If `typeddict_keys` cannot read `typeddict` itself.
    """
    return _unread_in(typeddict, leaf, frozenset({typeddict}))[0]


def _unread_in(
    typeddict: type, leaf: Leaf, visiting: frozenset[type]
) -> tuple[Unread | None, bool]:
    """Return the unread part of `typeddict`, and whether it is surely that part.

    `visiting` holds the TypedDicts being looked inside, `typeddict` included.

    Each TypedDict a member holds is looked inside first, since the checker meets it
    first. A member holds a TypedDict directly, in a union or a container, or through an
    alias or a `NewType`. Then a member that holds a TypedDict is named when the checker
    does not support its own metadata, such as a constraint.

    A member that leads back to one of `visiting` may be unread only because of what is
    unread there. That is found at that TypedDict's own members, and looking inside it
    again would not end. Such a member is named only when nothing else is unread.
    """
    keys = typeddict_keys(typeddict)
    others: list[tuple[str, object]] = []
    if not (keys.closed or keys.open):
        others.append(("extra_items", keys.extra_items))
    fallback: Unread | None = None
    for key, annotation in [*((key, member[0]) for key, member in keys.members.items()), *others]:
        failed: TypeError | None = None
        try:
            member = parser_for(annotation, leaf)
        except TypeError as error:
            failed, member = error, None
        if member is not None:
            continue
        inner, metadata = strip_annotation(annotation)
        held = _typeddicts_in(inner, frozenset())
        leads_back = not visiting.isdisjoint(held)
        for nested in held:
            if nested in visiting:
                continue
            # Name the part inside a TypedDict the member holds, whether
            # the member's parser failed or there is none.
            try:
                deeper, sure = _unread_in(nested, leaf, visiting | {nested})
            except TypeError as error:
                # The nested TypedDict cannot be read at all, which this
                # error says.
                return _unread_member(typeddict, key, error), True
            if deeper is not None:
                named = Unread(f"{typeddict.__name__}.{key}: {deeper.message}", deeper.constraint)
                if sure:
                    return named, True
                if fallback is None:
                    fallback = named
                leads_back = True
        if len(held) != 0:
            own = _metadata_problem(inner, metadata)
            if own is not None:
                return _unread_member(typeddict, key, own), True
        if leads_back:
            if fallback is None:
                fallback = _unread_member(typeddict, key, failed)
            continue
        return _unread_member(typeddict, key, failed), True
    return fallback, False


def _typeddicts_in(annotation: object, seen: frozenset[object]) -> tuple[type, ...]:
    """Return each TypedDict that `annotation` is or holds in its type arguments.

    `Node | None` and `tuple[Node, ...]` hold `Node`. Aliases and `NewType`s are
    followed. Each TypedDict is listed once, in the order written. `seen` holds the
    aliases and `NewType`s being followed, which ends one that refers to itself.
    """
    if isinstance(annotation, type) and is_typeddict(annotation):
        return (annotation,)
    if isinstance(annotation, NewType) or is_alias(annotation):
        if annotation in seen:
            return ()
        try:
            value = (
                annotation.__supertype__
                if isinstance(annotation, NewType)
                else alias_value(annotation)
            )
        except TypeError:
            # An alias that names what is not defined holds no TypedDict
            # this can look inside; the parser's error names it.
            return ()
        return _typeddicts_in(strip_annotation(value)[0], seen | {annotation})
    found: dict[type, None] = {}
    for argument in get_args(annotation):
        found.update(dict.fromkeys(_typeddicts_in(strip_annotation(argument)[0], seen)))
    return tuple(found)


def _metadata_problem(inner: object, metadata: tuple[object, ...]) -> TypeError | None:
    """Return the exception the checker raises for `metadata` on the type `inner`.

    The cause is a constraint the checker does not support, or a constraint on a type it
    does not limit. None when the checker supports the metadata, such as a note.
    """
    try:
        _limits(inner, metadata)
    except TypeError as error:
        return error
    return None


def _unread_member(typeddict: type, key: str, failed: TypeError | None) -> Unread:
    """Return the member `key` of `typeddict` as unread.

    The message holds `failed`, the exception its parser raised. When `failed` is None
    the member has no parser, and the message says it is not a shape JSON takes.
    """
    if failed is not None:
        constraint = isinstance(failed, UnreadConstraintError)
        return Unread(f"{typeddict.__name__}.{key}: {failed}", constraint)
    message = (
        f"{typeddict.__name__}: {key} is not a shape JSON takes; write it as one -- a "
        "number, string, boolean, null, array, object, or an alias of one"
    )
    return Unread(message, constraint=False)


@functools.cache
def _checker(typeddict: type) -> Parser:
    return parser(typeddict, no_leaf)


def check(
    value: object, shape: type[T], loc: Loc = ()
) -> tuple[T | None, tuple[ValidationProblem, ...]]:
    """Type-check `value` as `shape`, a TypedDict.

    The check refines `value` as it goes. A part that is not JSON is a problem at its
    own location, beside the problems of every other member.

    Parameters
    ----------
    value : object
        The value to check.
    shape : type
        A TypedDict class.
    loc : Loc, optional
        The location of `value` in its document. Every problem is located under it.
        Defaults to the root of the document. `value` may nest at most 256 levels of
        containers, counting the length of `loc`.

    Returns
    -------
    tuple of (T or None, tuple of ValidationProblem)
        The typed value and every problem. The typed value holds only what `shape`
        allows, with arrays as tuples and objects as new dicts. A member that a closed
        TypedDict does not declare is an `unknown_key` problem. It is left out and the
        typed value is still returned. With any other problem the typed value is None.
        Each problem's `input` is the JSON found at its location in `value`, when there
        is JSON there.

    Raises
    ------
    TypeError
        If `shape` is not a TypedDict, or contains a type that has no parser.
    """
    if not is_typeddict(shape):
        msg = f"{shape!r} is not a TypedDict"
        raise TypeError(msg)
    typed, found = _checker(shape)(value, loc)
    readable = all(problem.kind == "unknown_key" for problem in found)
    return (cast("T", typed) if readable else None), with_input(found, value, loc)


# --- JSON Schema ---------------------------------------------------------

JSONSchema: TypeAlias = dict[str, JSONValue]
"""A JSON Schema as a JSON object with arrays as lists, the form validators accept."""

SchemaLeaf: TypeAlias = Callable[[object, "Schemas"], "JSONSchema | None"]
"""A function that writes a caller's own shapes into a schema.

It is asked first for every annotation, the way a `Leaf` is, and returns None to
decline. It receives the `Schemas` being written. A caller's shape can then contain
other shapes, written with `of`, or be written once in `$defs` with `defined`.
"""

DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
"""The dialect of every schema, which is JSON Schema draft 2020-12."""


def no_schema_leaf(annotation: object, schemas: Schemas) -> JSONSchema | None:
    """Return None for every annotation.

    It is the `SchemaLeaf` for a caller with no shapes of its own.

    Parameters
    ----------
    annotation : object
        Ignored.
    schemas : Schemas
        Ignored.
    """
    return None


class Schemas:
    """One JSON Schema being written, and the `$defs` it holds so far.

    `of` writes an annotation as the checker reads it. Each TypedDict and type alias is
    written once in `$defs` and referenced wherever it occurs. Its entry has its name,
    or its name plus a number when another entry already has that name. A type that
    refers to itself becomes a schema that refers to itself. `document` returns the
    whole schema.

    Parameters
    ----------
    leaf : SchemaLeaf, optional
        The caller's own shapes. It is asked first at every depth, the way `parser_for`
        asks a `Leaf`. Defaults to `no_schema_leaf`.
    """

    __slots__ = ("_defs", "_leaf", "_names", "_uses")

    def __init__(self, leaf: SchemaLeaf = no_schema_leaf) -> None:
        self._leaf = leaf
        self._defs: dict[str, JSONSchema] = {}
        self._names: dict[object, str] = {}
        self._uses: dict[str, int] = {}

    def of(self, annotation: object) -> JSONSchema:
        """Return the schema of `annotation` as the checker reads it.

        The schema is that of the type, with the constraints and notes from `Annotated`.
        Each constraint becomes the matching JSON Schema keyword. `Ge(0)` becomes
        `minimum`. `MinLen(1)` becomes `minItems` on an array and `minLength` on a
        string. A `Pattern` becomes `pattern`. A `Doc` becomes the `description`.

        The schema keeps both the type's bounds and the bounds of its `NewType`, or of
        the fixed length of its tuple, because the checker applies both. When both set
        the same keyword, the stricter bound is kept.

        Parameters
        ----------
        annotation : object
            The annotation to write.

        Returns
        -------
        JSONSchema
            The schema. A TypedDict or type alias is a reference into `$defs`.

        Raises
        ------
        TypeError
            If the checker does not support the annotation. This cannot happen for an
            annotation that `parser` accepted.
        """
        inner, metadata = strip_annotation(annotation)
        schema = self._type(inner)
        if len(metadata) == 0:
            return schema
        notes = [
            item.documentation
            for item in _unpacked(metadata)
            if isinstance(item, typing_extensions.Doc)
        ]
        if len(notes) != 0:
            schema = {**schema, "description": "\n\n".join(notes)}
        said, pattern = _limits(inner, metadata)
        shape = shape_of(inner)
        for name, bound in said.items():
            constraint = _CONSTRAINTS[name]
            keyword = constraint.keywords[shape]
            held = cast("int | float | None", schema.get(keyword))
            kept = bound if held is None else _STRICTER[constraint.slot](held, bound)
            schema = {**schema, keyword: kept}
        if pattern is not None:
            schema = {**schema, "pattern": pattern.pattern}
        return schema

    def object_of(self, typeddict: type) -> JSONSchema:
        """Return the inline schema of `typeddict`.

        It holds the keys, the required keys, and what any other key may hold.

        Parameters
        ----------
        typeddict : type
            A TypedDict class.

        Returns
        -------
        JSONSchema
            A schema of type `object`.
        """
        keys = typeddict_keys(typeddict)
        schema: JSONSchema = {"type": "object"}
        if len(keys.members) != 0:
            schema["properties"] = {
                key: self.of(annotation) for key, (annotation, _) in keys.members.items()
            }
        required: list[JSONValue] = [key for key in keys.members if key in keys.required]
        if len(required) != 0:
            schema["required"] = required
        if keys.closed:
            schema["additionalProperties"] = False
        elif not keys.open:
            extra = self.of(keys.extra_items)
            if len(extra) != 0:
                schema["additionalProperties"] = extra
        return schema

    def defined(self, key: object, name: str, write: Callable[[], JSONSchema]) -> JSONSchema:
        """Return a reference to the entry in `$defs` for `key`.

        `write` writes the entry the first time `key` is requested. The entry is
        reserved before it is written. A schema that refers to itself then produces a
        reference to itself.

        If `write` raises, the reservation is removed, along with any entries and use
        counts that `write` added. A reference to a reservation left behind would point
        to an empty schema, which accepts anything. The exception propagates.

        Parameters
        ----------
        key : object
            What the entry describes, such as a TypedDict or a type alias. It must be
            hashable.
        name : str
            The name of the entry. A number is appended when another key already has
            that name.
        write : Callable returning JSONSchema
            Called with no arguments to write the entry.

        Returns
        -------
        JSONSchema
            A `$ref` to the entry.
        """
        name_held = self._names.get(key)
        if name_held is None:
            name_held, number = name, 1
            while name_held in self._defs:
                number += 1
                name_held = f"{name}{number}"
            # If the write fails, restore the previous state: the entries it
            # wrote for the types it contains, the uses it counted, and its
            # own name.
            before = (dict(self._defs), dict(self._names), dict(self._uses))
            self._names[key] = name_held
            self._defs[name_held] = {}
            try:
                self._defs[name_held] = write()
            except BaseException:
                self._defs, self._names, self._uses = before
                raise
        self._uses[name_held] = self._uses.get(name_held, 0) + 1
        return {"$ref": _pointer(name_held)}

    def document(self, root: JSONSchema) -> JSONSchema:
        """Return the whole schema: its dialect, `root`, and the `$defs` sorted by name.

        When `root` is a reference to an entry that nothing else refers to, the entry is
        written inline. The returned schema shares no objects with the internal state,
        and no part of it shares objects with another part. A caller may modify it
        freely.

        Parameters
        ----------
        root : JSONSchema
            The schema that `of` returns for the top-level shape.

        Returns
        -------
        JSONSchema
            The schema, with `$schema` first.
        """
        defs = dict(self._defs)
        target = next((name for name in defs if root == {"$ref": _pointer(name)}), None)
        if target is not None and self._uses[target] == 1:
            root = defs.pop(target)
        whole: JSONSchema = {"$schema": DIALECT, **root}
        if len(defs) != 0:
            whole["$defs"] = {name: defs[name] for name in sorted(defs)}
        return cast("JSONSchema", copied(whole))

    def _type(self, inner: object) -> JSONSchema:
        """Return the schema of a type with `Annotated` already removed."""
        found = self._leaf(inner, self)
        if found is not None:
            return found
        if inner is int:
            return {"type": "integer"}
        if inner is float:
            return {"type": "number"}
        if inner is bool:
            return {"type": "boolean"}
        if inner is str:
            return {"type": "string"}
        if inner is None or inner is types.NoneType:
            return {"type": "null"}
        if inner is JSONValue:
            return {}
        origin = get_origin(inner)
        if origin is Literal:
            raw_values: tuple[object, ...] = get_args(inner)
            if not all(_literal_value(entry) for entry in raw_values):
                msg = f"{_safe_repr(inner)} is not a shape JSON takes"
                raise TypeError(msg)
            # Sort the values, as `_literal` does: `get_args` reports a
            # `Literal`'s values in the order of the first equal `Literal`
            # built in the process.
            values: list[JSONValue] = sorted(cast("tuple[JSONValue, ...]", raw_values), key=repr)
            return {"const": values[0]} if len(values) == 1 else {"enum": values}
        if is_union(inner):
            return {"anyOf": [self.of(branch) for branch in get_args(inner)]}
        if origin is tuple:
            return self._tuple(get_args(inner))
        if origin in (Mapping, dict):
            value = self.of(get_args(inner)[1])
            if len(value) == 0:
                return {"type": "object"}
            return {"type": "object", "additionalProperties": value}
        if isinstance(inner, type) and is_typeddict(inner):
            typeddict = inner
            return self.defined(typeddict, typeddict.__name__, lambda: self.object_of(typeddict))
        if isinstance(inner, NewType):
            return self.of(inner.__supertype__)
        if is_alias(inner):
            alias = inner
            return self.defined(alias, alias.__name__, lambda: self.of(alias_value(alias)))
        msg = f"{inner!r} is not a shape JSON takes"
        raise TypeError(msg)

    def _tuple(self, arguments: tuple[object, ...]) -> JSONSchema:
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            items = self.of(arguments[0])
            return {"type": "array"} if len(items) == 0 else {"type": "array", "items": items}
        if len(arguments) == 0:
            return {"type": "array", "maxItems": 0}
        return {
            "type": "array",
            "prefixItems": [self.of(argument) for argument in arguments],
            "items": False,
            "minItems": len(arguments),
        }


def _pointer(name: str) -> str:
    """Return the reference to the entry in `$defs` named `name`.

    It is a JSON pointer, escaped as a URI fragment.
    """
    escaped = name.replace("~", "~0").replace("/", "~1")
    return f"#/$defs/{urllib.parse.quote(escaped, safe='')}"


def json_schema(shape: type) -> JSONSchema:
    """Return the JSON Schema for the JSON that `check` accepts as `shape`, a TypedDict.

    The schema uses draft 2020-12. It is a JSON object, with arrays as lists and
    `$schema` first. It is built as follows:

    - A TypedDict becomes an object with its keys, its required keys, and what any other
      key may hold (nothing, for a closed TypedDict).
    - A constraint becomes the matching JSON Schema keyword. `Ge(0)` becomes `minimum`.
      `MinLen(1)` becomes `minItems` on an array and `minLength` on a string. A
      `Pattern` becomes `pattern`.
    - A `Doc` becomes the `description`. Only a `Doc` produces a description. Docstrings
      are for Python readers and are not used.
    - A `Literal` becomes its values.
    - A union becomes `anyOf` its branches.

    Each TypedDict or type alias is written once in `$defs`, under its name, and
    referenced wherever it occurs. The exception is `shape` itself, which is written
    inline unless it refers to itself.

    JSON Schema accepts a number with no fractional part, such as `1.0`, as an integer.
    `check` requires `1`.

    Parameters
    ----------
    shape : type
        A TypedDict class.

    Returns
    -------
    JSONSchema
        The schema.

    Raises
    ------
    TypeError
        If `shape` is not a TypedDict, or contains a type that has no parser. These are
        the cases in which `check` raises.
    """
    if not is_typeddict(shape):
        msg = f"{shape!r} is not a TypedDict"
        raise TypeError(msg)
    _checker(shape)
    schemas = Schemas()
    return schemas.document(schemas.of(shape))


__all__ = [
    "DIALECT",
    "Branch",
    "Constraints",
    "JSONSchema",
    "Leaf",
    "Loc",
    "Parsed",
    "Parser",
    "Pattern",
    "Qualifier",
    "SchemaLeaf",
    "Schemas",
    "Tag",
    "TypedDictKeys",
    "Unread",
    "UnreadConstraintError",
    "alias_value",
    "any_of",
    "check",
    "constrained",
    "constraints_of",
    "describe",
    "fixed_tuple",
    "has_shape",
    "is_alias",
    "is_integer",
    "is_union",
    "json_schema",
    "mapping_of",
    "matching",
    "no_leaf",
    "no_schema_leaf",
    "object_of",
    "one_of",
    "parser",
    "parser_for",
    "patterns_of",
    "problem",
    "qualifiers",
    "sequence_of",
    "shape_of",
    "strip_annotation",
    "typeddict_keys",
    "unqualified",
    "unread_in",
]
