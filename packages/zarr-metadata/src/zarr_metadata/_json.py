"""JSON values and the problems found in them, the lowest layer of the reader.

`refine_json` is the single walk that both normalizes and checks a value. It does not
check that a number is finite. JSON has no NaN or infinity, but Python's `json` module
reads and writes them. Whether text may hold one is for the code that parses and writes
it to decide. An integer with more digits than the interpreter converts to text is
refused, because no message or comparison could write it. `json.loads` never builds one.

Every layer (the checker, the definitions and the model) reports with
`ValidationProblem` and `MetadataValidationError`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeGuard, TypeVar, cast, get_args, overload

from zarr_metadata._common import JSONValue
from zarr_metadata._sentinel import UNSET

ProblemKind = Literal[
    "missing_key",
    "invalid_type",
    "invalid_value",
    "invalid_json",
    "unknown_key",
    "unclaimed_declaration",
]
"""The machine-readable kind of a `ValidationProblem`.

- `missing_key`: a required member of a document, or a required store key, is absent.
- `invalid_type`: a value has the wrong structural type. For example a string where an
  object is required, or a Python object that is not JSON-serializable.
- `invalid_value`: a value has an acceptable type but invalid content. For example
  `zarr_format: 2` in a v3 document, or `order: "Q"`.
- `invalid_json`: bytes that do not decode as JSON.
- `unknown_key`: a member that a closed object type (such as a closed TypedDict) does
  not declare. Zarr configurations rarely state whether they are closed
  (zarr-developers/zarr-specs#270), and many readers reject such a member. A caller who
  tolerates it can tell it apart from a wrong value. It never hides other problems in
  the same object.
- `unclaimed_declaration`: a declaration that nothing in the context claims. A reader
  must understand it to open the node, or decide whether to omit the optional
  declaration that holds it. Only `read_openable_node_metadata_v3` reports it. The other
  readers accept an unclaimed declaration.
"""


PROBLEM_KINDS: Final[tuple[ProblemKind, ...]] = get_args(ProblemKind)
"""The valid problem kinds.

`ValidationProblem` checks its `kind` against these.
"""


JSON_DEPTH: Final = 256
"""The maximum number of nesting levels a reader walks.

A value nested deeper is a problem at the first level past the limit. The package
refines every value before reading it, and refining stops at this depth. No document
therefore makes a reader exceed the interpreter's recursion limit. Every reader, writer
and comparison uses one stack frame per level, and `copy.deepcopy` (and `pickle` before
Python 3.12) uses two. A document at the limit uses about half of the interpreter's
default limit of a thousand frames. The rest is left for the caller.
"""

_PAST_THE_LEVELS: Final = f"nested deeper than the {JSON_DEPTH} levels a reader walks"
"""The message for a container nested past `JSON_DEPTH`."""


class _Ctx(Mapping[str, JSONValue]):
    """The type of a problem's `ctx`, a read-only private copy with arrays as tuples.

    The copy is checked to be JSON when it is created. A problem built from the `ctx` of
    another problem (by `dataclasses.replace`) recognizes this type and skips the check.
    A mapping of any other type is checked and copied.

    Parameters
    ----------
    held : dict of str to JSONValue
        The checked copy to wrap.
    """

    __slots__ = ("_held",)

    def __init__(self, held: dict[str, JSONValue]) -> None:
        self._held = held

    def __getitem__(self, key: str) -> JSONValue:
        return self._held[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)

    def __repr__(self) -> str:
        return repr(self._held)

    def __reduce__(self) -> tuple[type[_Ctx], tuple[dict[str, JSONValue]]]:
        return _Ctx, (self._held,)


_NO_CTX: Final[Mapping[str, JSONValue]] = _Ctx({})


def _no_ctx() -> Mapping[str, JSONValue]:
    """Return the empty `ctx`, for a problem that states only the expected type."""
    return _NO_CTX


@dataclass(frozen=True, slots=True)
class ValidationProblem:
    """A single problem found in a value.

    Two problems are equal when they have the same `loc`, `message` and `kind`. `input`
    and `ctx` take no part in equality or in the repr. `str(problem)` gives the parts of
    `loc` joined by dots, then a colon and the message. An empty `loc` is written
    `<root>`.

    Every function that returns or raises problems fills `input` from the value its
    caller passed. A rule only needs to give `loc`, `message` and `kind`.

    Raises
    ------
    TypeError
        If `loc` is not a tuple of strings and non-bool integers, `message` is not a
        string, `kind` is not a `ProblemKind`, or `ctx` is not a string-keyed mapping of
        JSON values.
    """

    loc: tuple[str | int, ...]
    """The path from the root of the checked value to the value with the problem.

    Member names and array indices, e.g. `("codecs", 0, "name")` in a document. Empty
    for the root.
    """
    message: str
    """The human-readable description of what is wrong."""
    kind: ProblemKind
    """The kind of problem, for code that handles problems by kind."""
    input: JSONValue | UNSET = dataclasses.field(
        default=UNSET, kw_only=True, compare=False, repr=False
    )
    """The JSON found at `loc`, e.g. `12` for a gzip `level` of 12.

    `UNSET` when nothing is there, or when the value there is not JSON. A value that is
    not JSON is shown in the message. `input` is the object the caller passed in, not a
    copy. If the caller later changes its document, `input` shows the change.
    """
    ctx: Mapping[str, JSONValue] = dataclasses.field(
        default_factory=_no_ctx, kw_only=True, compare=False, repr=False
    )
    """What was expected, when that is more than a type.

    Empty when only a type was expected. Held as a read-only copy, with arrays as
    tuples. Its members are:

    - `gt`, `ge`, `lt`, `le`, `multiple_of`, `min_length` and `max_length`: the
      constraints from the value's type or from a rule. For example `{"ge": 0, "le": 9}`
      for a gzip `level`, whose type is `Annotated[int, Interval(ge=0, le=9)]`, or
      `{"min_length": 1}` for an array document's `codecs`.
    - `expected`: the values of a closed set, in the order the message lists them. For
      example the values of a `Literal`, of `node_type`, or of `zarr_format`.
    - `optional_at`: the locations of optional declarations, outermost first, that the
      caller could omit to resolve an `unclaimed_declaration` problem.
    """

    def __post_init__(self) -> None:
        # Enforce the annotations at runtime. A rule written without a type
        # checker (an extension's rule may be) then fails where it builds
        # the problem, instead of reporting a problem at an invalid location.
        loc = cast("object", self.loc)
        if not isinstance(loc, tuple) or not all(
            isinstance(part, str) or (isinstance(part, int) and not isinstance(part, bool))
            for part in cast("tuple[object, ...]", loc)
        ):
            msg = f"a ValidationProblem's loc is a tuple of keys and indices, got {loc!r}"
            raise TypeError(msg)
        message = cast("object", self.message)
        if not isinstance(message, str):
            msg = f"a ValidationProblem's message is a string, got {message!r}"
            raise TypeError(msg)
        kind = cast("object", self.kind)
        if not isinstance(kind, str) or kind not in PROBLEM_KINDS:
            msg = f"a ValidationProblem's kind is one of {PROBLEM_KINDS!r}, got {kind!r}"
            raise TypeError(msg)
        ctx = cast("object", self.ctx)
        if isinstance(ctx, _Ctx):
            # Another problem's `ctx`, already checked when that problem was
            # created. `replace` passes it to the copy.
            return
        if (
            not isinstance(ctx, Mapping)
            or not all(isinstance(key, str) for key in cast("Mapping[object, object]", ctx))
            or not is_json(dict(cast("Mapping[str, object]", ctx)))
        ):
            msg = f"a ValidationProblem's ctx is an object of JSON values, got {ctx!r}"
            raise TypeError(msg)
        # Store a view of a private deep copy, with arrays as tuples. Then
        # neither this view nor the caller's original mapping can modify a
        # raised error, which is a finished report.
        held = cast(
            "dict[str, JSONValue]",
            copied(cast("JSONValue", arrays_to_tuples(dict(cast("Mapping[str, object]", ctx))))),
        )
        object.__setattr__(self, "ctx", _Ctx(held))

    def __str__(self) -> str:
        location = ".".join(str(part) for part in self.loc) if self.loc else "<root>"
        return f"{location}: {self.message}"

    def __reduce__(
        self,
    ) -> tuple[Callable[..., ValidationProblem], tuple[object, ...]]:
        # Pickle and copy by calling the constructor again. The view that
        # holds `ctx` does not pickle, but the dict it wraps does.
        return (_problem, (self.loc, self.message, self.kind, self.input, dict(self.ctx)))


Problems: TypeAlias = tuple[ValidationProblem, ...]
"""Every problem a reader found, in the order it found them."""


def _problem(
    loc: tuple[str | int, ...],
    message: str,
    kind: ProblemKind,
    found: JSONValue | UNSET,
    ctx: Mapping[str, JSONValue],
) -> ValidationProblem:
    """Rebuild a problem from the values `ValidationProblem.__reduce__` returns."""
    return ValidationProblem(loc, message, kind, input=found, ctx=ctx)


class MetadataValidationError(ValueError):
    """The error raised when a value has problems.

    Functions that cannot return problems raise it, such as the model constructors and
    `parse_json`. Any problem raises, including an `unknown_key`. The message is the
    `str()` of each problem, one per line.

    Parameters
    ----------
    problems : Sequence of ValidationProblem
        Every problem found, in the order found.

    Raises
    ------
    TypeError
        If `problems` holds anything that is not a `ValidationProblem`.
    """

    problems: tuple[ValidationProblem, ...]
    """Every problem found, in the order found, as a tuple."""

    def __init__(self, problems: Sequence[ValidationProblem]) -> None:
        self.problems = tuple(problems)
        for entry in cast("tuple[object, ...]", self.problems):
            # Enforce the annotation at runtime. A caller that is not
            # type-checked and passes something else fails here, instead of
            # later, at the code that reads a `loc` from it.
            if not isinstance(entry, ValidationProblem):
                msg = (
                    "MetadataValidationError takes ValidationProblem values, "
                    f"got {type(entry).__name__}"
                )
                raise TypeError(msg)
        super().__init__("\n".join(str(problem) for problem in self.problems))

    def __reduce__(
        self,
    ) -> tuple[
        type[MetadataValidationError], tuple[tuple[ValidationProblem, ...]], dict[str, object]
    ]:
        # By default an exception pickles and copies by calling its class
        # with its `args`, which here hold the message. This one is rebuilt
        # from its problems instead, and the rest of its state (including
        # its notes) is restored after.
        return (type(self), (self.problems,), self.__dict__)


def prefixed(
    loc_head: str | int, problems: Sequence[ValidationProblem]
) -> tuple[ValidationProblem, ...]:
    """Return `problems` with `loc_head` prepended to the `loc` of each.

    A reader of a nested value uses this to locate its problems in the outer value.

    Parameters
    ----------
    loc_head : str or int
        The member name or array index of the nested value.
    problems : Sequence of ValidationProblem
        The problems found in the nested value.

    Returns
    -------
    tuple of ValidationProblem
        The problems, each located in the outer value.
    """
    return tuple(dataclasses.replace(p, loc=(loc_head, *p.loc)) for p in problems)


def value_at(value: object, loc: tuple[str | int, ...]) -> object:
    """Return the value inside `value` at `loc`.

    Parameters
    ----------
    value : object
        The value to look in.
    loc : tuple of str or int
        The path to follow. A string names an object member and an integer an array
        element.

    Returns
    -------
    object
        The value there, or `UNSET` if nothing is there.
    """
    for part in loc:
        if isinstance(part, str) and is_object(value):
            members = value
            if part not in members:
                return UNSET
            value = members[part]
        elif isinstance(part, int) and is_array(value) and 0 <= part < len(value):
            value = value[part]
        else:
            return UNSET
    return value


def with_input(
    problems: Sequence[ValidationProblem], value: object, loc: tuple[str | int, ...] = ()
) -> tuple[ValidationProblem, ...]:
    """Set the `input` of each problem to the JSON in `value` at the problem's `loc`.

    Every function that checks a value calls this on the problems it found. A rule then
    only gives the location of a problem. The function the caller called applies it
    last. The `input` of a problem therefore comes from the value the caller passed in,
    not from a copy made by an inner reader.

    Parameters
    ----------
    problems : Sequence of ValidationProblem
        The problems to fill.
    value : object
        The value the problems were found in.
    loc : tuple of str or int, optional
        The location of `value` itself. Defaults to the root.

    Returns
    -------
    tuple of ValidationProblem
        The problems, in order. A problem keeps its current `input` if its `loc` points
        to nothing in `value` (a missing member), or to something that is not JSON. That
        `input` is `UNSET` unless an inner reader found JSON there. No problem therefore
        holds a value that might not pickle or copy.
    """
    if len(problems) == 0:
        return ()
    filled: list[ValidationProblem] = []
    for found in problems:
        if found.loc[: len(loc)] == loc:
            there = value_at(value, found.loc[len(loc) :])
            if there is not found.input and _holdable(there):
                found = dataclasses.replace(found, input=cast("JSONValue", there))
        filled.append(found)
    return tuple(filled)


def _holdable(value: object) -> bool:
    """Return whether a problem can hold `value` as its `input`.

    The value must be JSON, nested no deeper than `JSON_DEPTH`. A value the validator
    did not walk (a member it only reports) may be nested deeper.
    """
    return is_canonical_json(value)


def missing_key(loc: tuple[str | int, ...], key: str) -> ValidationProblem:
    """Return the problem for a required member that the object at `loc` lacks.

    Every reader builds the problem here. A missing member is therefore reported the
    same way whichever reader finds it.

    Parameters
    ----------
    loc : tuple of str or int
        The location of the object.
    key : str
        The name of the missing member.

    Returns
    -------
    ValidationProblem
        A `missing_key` problem at `(*loc, key)`.
    """
    return ValidationProblem((*loc, key), f"missing required key {key!r}", "missing_key")


def not_an_object(value: object) -> tuple[ValidationProblem, ...]:
    """Return the problem for a document that is not an object.

    Parameters
    ----------
    value : object
        The document.

    Returns
    -------
    tuple of ValidationProblem
        A single `invalid_type` problem at the root.
    """
    return with_input((ValidationProblem((), "expected an object", "invalid_type"),), value)


def validate_json(value: object, loc: tuple[str | int, ...] = ()) -> tuple[ValidationProblem, ...]:
    """Return every reason that `value` is not JSON, each at its own location.

    Parameters
    ----------
    value : object
        The value to check.
    loc : tuple of str or int, optional
        The location of `value` in its document. Defaults to the root. Nesting is
        counted from the document root above `loc`.

    Returns
    -------
    tuple of ValidationProblem
        One problem for each non-string key, each value of no JSON type, each integer
        with too many digits to write, and each container nested deeper than
        `JSON_DEPTH`. Empty when `value` is JSON.
    """
    return with_input(refine_json(value, loc)[1], value, loc)


def is_object(value: object) -> TypeGuard[Mapping[object, object]]:
    """Return whether `value` is a mapping, the Python form of a JSON object.

    The keys may be of any type. This is the same test as `isinstance(value, Mapping)`,
    but it narrows the type to a mapping of `object`.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is a mapping.
    """
    return type(value) is dict or isinstance(value, Mapping)


def refined_object(value: object) -> dict[str, JSONValue]:
    """Refine `value`, an object that a read found no problems in.

    Parameters
    ----------
    value : object
        The document.

    Returns
    -------
    dict of str to JSONValue
        The refined document.

    Raises
    ------
    TypeError
        If `value` is not a JSON object. This cannot happen after a read that found no
        problems.
    """
    refined, _ = refine_json(value)
    if not isinstance(refined, dict):
        msg = f"expected an object a read found nothing wrong with, got {shown(value)}"
        raise TypeError(msg)
    return refined


def object_at(document: Mapping[str, JSONValue], key: str) -> dict[str, JSONValue]:
    """Return the object at `key` in the refined `document`, where a read found one.

    Parameters
    ----------
    document : Mapping of str to JSONValue
        A refined document.
    key : str
        The name of a member of `document`.

    Returns
    -------
    dict of str to JSONValue
        The object at `key`.

    Raises
    ------
    TypeError
        If the value at `key` is not an object. A read that found an object there rules
        this out.
    """
    value = document[key]
    if not isinstance(value, dict):
        msg = f"expected an object at {key!r}, got {shown(value)}"
        raise TypeError(msg)
    return value


def is_json_object(value: object) -> TypeGuard[Mapping[str, object]]:
    """Return whether `value` is a mapping whose keys are all strings.

    JSON requires string keys of an object.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is a mapping with only string keys.
    """
    return isinstance(value, Mapping) and all(
        isinstance(key, str) for key in cast("Mapping[object, object]", value)
    )


def is_list_or_tuple(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    """Return whether `value` is a list or a tuple.

    These are the containers canonical JSON uses for an array.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is a list or a tuple.
    """
    return isinstance(value, (list, tuple))


def is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    """Return whether `value` is a tuple, narrowed to a tuple of `object`.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is a tuple.
    """
    return isinstance(value, tuple)


def is_array(value: object) -> TypeGuard[Sequence[object]]:
    """Return whether `value` is a sequence other than text or bytes.

    Such a sequence is the Python form of a JSON array.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is a sequence and not a `str`, `bytes` or `bytearray`.
    """
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def refine_json(
    value: object, loc: tuple[str | int, ...] = ()
) -> tuple[JSONValue | None, tuple[ValidationProblem, ...]]:
    """Return `value` as JSON with arrays as tuples, and every reason it is not JSON.

    A single walk both normalizes and checks. A mapping becomes a `dict` with string
    keys, and a sequence becomes a tuple. An instance of a subclass of `str`, `int` or
    `float` becomes the plain value.

    A float is JSON whatever its value. Python's `json` module reads and writes `NaN`,
    `Infinity` and `-Infinity`. Whether a document may hold them is left to the routines
    that read and write its text. Where the spec gives such a number a meaning (a fill
    value), its own rule says how it is written. An integer with more digits than the
    interpreter converts to text is not JSON, because no message, comparison or writer
    could write it.

    Parameters
    ----------
    value : object
        The value to refine.
    loc : tuple of str or int, optional
        The location of `value` in its document. Defaults to the root. Nesting is
        counted from the document root above `loc`.

    Returns
    -------
    tuple of (JSONValue or None, tuple of ValidationProblem)
        The refined value and the problems. For a value that is not JSON, the refined
        value is None and the problems are located at the leaves that are not JSON.
        JSON's `null` is also None, with no problems. `value` is JSON exactly when there
        are no problems.
    """
    return _refine(value, loc)


_Refined = tuple[JSONValue | None, tuple[ValidationProblem, ...]]


def nested_past_the_levels(value: object, loc: tuple[str | int, ...]) -> ValidationProblem | None:
    """Return the problem for `value` if it is a container deeper than `JSON_DEPTH`.

    `refine_json` applies this rule to each container it reaches. A reader also calls
    this for each container it walks without refining (a document's members, or the
    consolidated metadata it descends into). A chain of documents is then bounded like
    any other nesting. Every container is checked at its location.

    Parameters
    ----------
    value : object
        The value found at `loc`.
    loc : tuple of str or int
        The location of `value`, from the document root.

    Returns
    -------
    ValidationProblem or None
        An `invalid_value` problem at `loc`. None for a container (an object or an
        array) within the limit, and for anything that is not a container.
    """
    if len(loc) < JSON_DEPTH or isinstance(value, (str, int, float, bool)) or value is None:
        return None
    if not isinstance(value, (Mapping, Sequence)) or isinstance(value, (bytes, bytearray)):
        return None
    return _past_the_levels(loc)


def _past_the_levels(loc: tuple[str | int, ...]) -> ValidationProblem:
    """Return the problem for a container at `loc` deeper than `JSON_DEPTH`.

    This is what `nested_past_the_levels` returns for a value known to be a container.
    """
    return ValidationProblem(loc, _PAST_THE_LEVELS, "invalid_value")


def within(
    problems: Sequence[ValidationProblem], at: tuple[str | int, ...]
) -> tuple[ValidationProblem, ...]:
    """Make the locations of `problems`, found in the value at `at`, relative to it.

    This is the reverse of `prefixed`. It is for a reader that counts nesting levels
    from the document it was given, but reports locations within the document it reads.

    Parameters
    ----------
    problems : Sequence of ValidationProblem
        Problems located from the outer document.
    at : tuple of str or int
        The location of the value the problems were found in.

    Returns
    -------
    tuple of ValidationProblem
        The problems, each with `at` removed from the start of its `loc`.

    Raises
    ------
    TypeError
        If a problem is not below `at`. A reader that located a problem from the wrong
        root would otherwise report it in the wrong place.
    """
    if len(problems) == 0:
        return ()
    for problem in problems:
        if problem.loc[: len(at)] != at:
            msg = f"a problem at {problem.loc!r} does not sit below {at!r}"
            raise TypeError(msg)
    return tuple(dataclasses.replace(p, loc=p.loc[len(at) :]) for p in problems)


def _refine(value: object, loc: tuple[str | int, ...]) -> _Refined:
    """Return `refine_json` of `value` at `loc`."""
    # Check the exact types `json.loads` builds first, by type alone. Nearly
    # every value is one of these, so only the remaining values reach the
    # subclass checks below (a `StrEnum` member, an `IntEnum` member, a
    # mapping proxy).
    if type(value) is str or type(value) is bool or type(value) is float or value is None:
        return value, ()
    if type(value) is int:
        if _writable(value):
            return value, ()
        return None, (ValidationProblem(loc, _too_many_digits(value), "invalid_value"),)
    cls = type(value)
    if cls is dict:
        mapping = True
    elif cls is list or cls is tuple:
        mapping = False
    else:
        if isinstance(value, float):
            return float(value), ()
        if isinstance(value, int) and not isinstance(value, bool) and not _writable(value):
            return None, (ValidationProblem(loc, _too_many_digits(value), "invalid_value"),)
        if isinstance(value, bool):
            return value, ()
        if isinstance(value, str):
            # A subclass (such as a `StrEnum` member) becomes the string JSON writes for it.
            return str.__str__(value), ()
        if isinstance(value, int):
            return int(value), ()
        mapping = is_object(value)
        if not mapping and not is_array(value):
            return None, (
                ValidationProblem(
                    loc,
                    f"not a JSON-serializable value: {shown_by_python(value)}",
                    "invalid_type",
                ),
            )
    # The value is a container. Check its depth at its location with the
    # rule from `nested_past_the_levels`; only containers reach this point.
    if len(loc) >= JSON_DEPTH:
        return None, (_past_the_levels(loc),)
    if mapping:
        # Walk the members here rather than in a separate function, so that
        # each level of nesting costs one frame, `JSON_DEPTH` at most.
        members: dict[str, JSONValue] = {}
        found_in_members: list[ValidationProblem] = []
        for key, item in cast("Mapping[object, object]", value).items():
            if not isinstance(key, str):
                found_in_members.append(non_string_key(key, loc))
                continue
            member, found = _refine(item, (*loc, key))
            found_in_members.extend(found)
            if len(found) == 0:
                members[key] = member
        return (members if len(found_in_members) == 0 else None), tuple(found_in_members)
    entries: list[JSONValue] = []
    found_in_entries: list[ValidationProblem] = []
    for index, item in enumerate(cast("Sequence[object]", value)):
        entry, found = _refine(item, (*loc, index))
        found_in_entries.extend(found)
        if len(found) == 0:
            entries.append(entry)
    return (tuple(entries) if len(found_in_entries) == 0 else None), tuple(found_in_entries)


def _too_many_digits(value: int) -> str:
    """Return the message for an integer the interpreter will not convert to text.

    The message states the size of the integer in bits.
    """
    return (
        f"an integer of {value.bit_length()} bits has more digits than JSON text holds "
        "here, as sys.get_int_max_str_digits bounds it"
    )


def _writable(value: int) -> bool:
    """Return whether the interpreter can convert `value` to text.

    `json.dumps` and `repr` make this conversion, and `sys.set_int_max_str_digits`
    limits it. An integer past the limit could never be written back.
    """
    if value.bit_length() <= 64:
        return True
    try:
        str(value)
    except ValueError:
        return False
    return True


def json_text(value: JSONValue) -> str:
    """Return `value` as the text `json.dumps` writes for it, with object keys sorted.

    Equality of a JSON value the package does not interpret compares this text. It is
    not Python's `==` on the value, which treats `true` as equal to `1`, `-0.0` as equal
    to `0.0`, and `NaN` as unequal to everything. Two values written the same way are
    the same value to every reader.

    Parameters
    ----------
    value : JSONValue
        The value to write.

    Returns
    -------
    str
        The JSON text, with non-ASCII characters kept as they are.
    """
    return _TEXT_ENCODER.encode(value)


def _as_object(value: object) -> dict[object, object]:
    """Return `value` as a dict if it is a mapping that `json.dumps` does not handle.

    A read-only view is such a mapping. As a dict it is written as an object.

    Raises
    ------
    TypeError
        If `value` is not a mapping. `json.dumps` raises the same exception type for a
        value it cannot write.
    """
    if is_object(value):
        return dict(value)
    msg = f"{value!r} is not JSON"
    raise TypeError(msg)


_TEXT_ENCODER: Final = json.JSONEncoder(sort_keys=True, ensure_ascii=False, default=_as_object)
"""The encoder `json_text` uses, built once.

`json.dumps` would build the same encoder on every call.
"""


def shown(value: object) -> str:
    """Return `value` as text for a problem message.

    Never raises for the size or depth of `value`.

    Parameters
    ----------
    value : object
        The value to show.

    Returns
    -------
    str
        One of:

        - the JSON text of `value` (`null`, `[1, 2]`), with non-ASCII characters kept as
          they are
        - the repr of `value`, when it is not JSON
        - a description of `value`, when the interpreter will not write it (an integer
          with too many digits, or a value nested deeper than `JSON_DEPTH`)
    """
    if isinstance(value, int) and not isinstance(value, bool) and not _writable(value):
        return f"an integer of {value.bit_length()} bits"
    refined, problems = _refine(value, ())
    if any(problem.message == _PAST_THE_LEVELS for problem in problems):
        # Nested deeper than `JSON_DEPTH`. Say so instead of using the repr,
        # which overflows at a depth set by the interpreter and platform.
        return "a value nested too deep to show"
    if len(problems) != 0:
        # Not JSON.
        return shown_by_python(value)
    try:
        return json.dumps(refined, ensure_ascii=False)
    except ValueError:
        # An integer with more digits than the interpreter converts to text.
        # If it is the value itself, show its size. If a container holds it,
        # Python cannot write the container either.
        if isinstance(value, int):
            return f"an integer of {value.bit_length()} bits"
        return shown_by_python(value)


def non_string_key(key: object, loc: tuple[str | int, ...]) -> ValidationProblem:
    """Return the problem for `key`, a key of the object at `loc` that is not a string.

    Every reader reports this one problem for such a key.

    Parameters
    ----------
    key : object
        The key.
    loc : tuple of str or int
        The location of the object.

    Returns
    -------
    ValidationProblem
        An `invalid_type` problem at `loc`.
    """
    return ValidationProblem(loc, f"non-string key {shown_key(key)}", "invalid_type")


def shown_key(key: object) -> str:
    """Return a non-string key as a message shows it.

    Parameters
    ----------
    key : object
        The key.

    Returns
    -------
    str
        The repr of `key`, since JSON has no such key to write. An integer with more
        digits than the interpreter writes is described by its size.
    """
    if isinstance(key, int) and not isinstance(key, bool):
        try:
            return repr(key)
        except ValueError:
            return f"an integer of {key.bit_length()} bits"
    return shown_by_python(key)


def shown_by_python(value: object) -> str:
    """Return the repr of `value`, for a non-JSON value a reader finds.

    Parameters
    ----------
    value : object
        The value to show.

    Returns
    -------
    str
        The repr. If the interpreter cannot write it (because `value` holds an integer
        with too many digits), a description that names the type of `value`.
    """
    try:
        return repr(value)
    except ValueError:
        return f"a value of type {type(value).__name__} the interpreter will not write"


V = TypeVar("V")


def said(faults: Sequence[str]) -> str:
    """Join `faults` into one clause: `a`, `a and b`, `a, b and c`.

    Parameters
    ----------
    faults : Sequence of str
        The reasons to join.

    Returns
    -------
    str
        The clause. Empty when `faults` is empty.
    """
    if len(faults) <= 1:
        return "".join(faults)
    return f"{', '.join(faults[:-1])} and {faults[-1]}"


def choices(allowed: Sequence[object]) -> str:
    """Return a closed set of values as a message names it.

    Parameters
    ----------
    allowed : Sequence of object
        The values of the set.

    Returns
    -------
    str
        `"C"` for a single value, or `one of ["C", "F"]`. The values are those of
        `listed`, each as `shown` writes it.
    """
    values = [shown(value) for value in listed(allowed)]
    return values[0] if len(values) == 1 else f"one of [{', '.join(values)}]"


def listed(allowed: Sequence[V]) -> tuple[V, ...]:
    """Return a closed set of values in the order a message lists them.

    Parameters
    ----------
    allowed : Sequence of V
        The values of the set.

    Returns
    -------
    tuple of V
        The values without duplicates, sorted by the text `shown` writes for each.
    """
    written = {shown(value): value for value in allowed}
    return tuple(written[json_text] for json_text in sorted(written))


def outside_of(
    loc: tuple[str | int, ...], value: object, allowed: Sequence[object]
) -> ValidationProblem:
    """Return the problem for a `value` at `loc` outside the closed set `allowed`.

    Parameters
    ----------
    loc : tuple of str or int
        The location of `value`.
    value : object
        The value found.
    allowed : Sequence of object
        The values of the set.

    Returns
    -------
    ValidationProblem
        A problem whose message lists the set. Its kind is the one `refused_kind` gives.
        Its `ctx` holds the set under `expected`.
    """
    message = f"expected {choices(allowed)}, got {shown(value)}"
    expected = cast("tuple[JSONValue, ...]", listed(allowed))
    return ValidationProblem(loc, message, refused_kind(value, allowed), ctx={"expected": expected})


def json_type(value: object) -> str:
    """Return the JSON type of `value` as a message names it.

    Parameters
    ----------
    value : object
        The value to name the type of.

    Returns
    -------
    str
        `"null"`, `"a boolean"`, `"a number"`, `"a string"`, `"an object"` or `"an
        array"`. `"a value"` for anything else.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, Mapping):
        return "an object"
    if isinstance(value, (list, tuple)):
        return "an array"
    return "a value"


def refused_kind(value: object, allowed: Sequence[object]) -> ProblemKind:
    """Return the kind of problem for `value` outside the closed set `allowed`.

    An integer is a type of its own here. For example `2.0` for `zarr_format` is the
    wrong type.

    Parameters
    ----------
    value : object
        The value found.
    allowed : Sequence of object
        The values of the set.

    Returns
    -------
    ProblemKind
        `invalid_type` when no value of the set has the JSON type of `value`, else
        `invalid_value`.
    """
    same_type = _set_type(value) in {_set_type(entry) for entry in allowed}
    return "invalid_value" if same_type else "invalid_type"


def _set_type(value: object) -> str:
    """Return the type of `value` that `refused_kind` compares.

    This is the JSON type, with an integer told apart from any other number.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return "an integer"
    return json_type(value)


def is_canonical_json(value: object) -> TypeGuard[JSONValue]:
    """Return whether `value` uses only the concrete containers of `JSONValue`.

    An object must be a mapping with string keys, and an array a list or a tuple. A
    container nested deeper than `JSON_DEPTH` is refused, because no reader accepts it
    as JSON. The walk uses one frame per level of nesting.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `value` is canonical JSON nested no deeper than `JSON_DEPTH`.
    """
    return _is_canonical(value, 0)


def _is_canonical(value: object, depth: int) -> bool:
    """Return `is_canonical_json` of `value`, which is `depth` levels deep."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    if depth >= JSON_DEPTH:
        return False
    if is_list_or_tuple(value):
        for item in value:  # noqa: SIM110 - a loop, not a generator, is one frame per level
            if not _is_canonical(item, depth + 1):
                return False
        return True
    if is_object(value):
        for key, item in value.items():
            if not isinstance(key, str) or not _is_canonical(item, depth + 1):
                return False
        return True
    return False


def is_json(value: object) -> TypeGuard[JSONValue]:
    """Return whether `value` is canonical JSON, by the test of `is_canonical_json`.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True if `is_canonical_json` accepts `value`.
    """
    return is_canonical_json(value)


def parse_json(value: object) -> JSONValue:
    """Return `value` as a canonical `JSONValue`.

    Parameters
    ----------
    value : object
        The value to parse.

    Returns
    -------
    JSONValue
        The value `refine_json` gives, with arrays as tuples.

    Raises
    ------
    MetadataValidationError
        If `value` is not JSON.
    """
    refined, problems = refine_json(value)
    if len(problems) != 0:
        raise MetadataValidationError(with_input(problems, value))
    return refined


@overload
def frozen(value: Mapping[str, JSONValue]) -> Mapping[str, JSONValue]: ...
@overload
def frozen(value: JSONValue) -> JSONValue: ...
def frozen(value: JSONValue) -> JSONValue:
    """Return `value` as a read-only view at every level.

    A model uses this to expose its document.

    Parameters
    ----------
    value : JSONValue
        The value to view.

    Returns
    -------
    JSONValue
        The view, with each object a mapping proxy and each array a tuple. It cannot be
        changed in place. It shares the scalars with `value`, and copies only the
        containers the view needs.
    """
    cls = type(value)
    if cls in _SCALARS:
        return value
    if cls is dict or isinstance(value, Mapping):
        members = cast("Mapping[str, JSONValue]", value)
        return cast(
            "JSONValue",
            MappingProxyType(
                {
                    key: item if type(item) in _SCALARS else frozen(item)
                    for key, item in members.items()
                }
            ),
        )
    if cls is tuple or cls is list or isinstance(value, (tuple, list)):
        return tuple(
            item if type(item) in _SCALARS else frozen(item)
            for item in cast("Sequence[JSONValue]", value)
        )
    return value


_SCALARS: Final[frozenset[type]] = frozenset({str, int, float, bool, type(None)})
"""The Python types of JSON scalars.

A read-only view shares these values without copying.
"""


def copied(value: JSONValue) -> JSONValue:
    """Return a deep copy of `value` that shares no containers with it.

    The copy uses one frame for each level of nesting. Any refined value can therefore
    be copied.

    Parameters
    ----------
    value : JSONValue
        The value to copy.

    Returns
    -------
    JSONValue
        The copy, with each object a new `dict` and each array a new list or tuple,
        whichever the original is.
    """
    if isinstance(value, Mapping):
        members: dict[str, JSONValue] = {}
        for key, item in value.items():
            members[key] = copied(item)
        return members
    if isinstance(value, (tuple, list)):
        # Use `map`, not a comprehension. Before Python 3.12 a comprehension
        # uses its own frame; this keeps it to one frame per level.
        entries = list(map(copied, value))
        return entries if isinstance(value, list) else tuple(entries)
    return value


def arrays_to_tuples(obj: object) -> object:
    """Convert array-like values to tuples and mappings to dicts, recursively.

    Parameters
    ----------
    obj : object
        The value to convert.

    Returns
    -------
    object
        The converted value. A tuple or dict whose contents need no conversion is
        returned as is, not copied.
    """
    if is_array(obj):
        sequence = obj
        # Use `map` and loops, not comprehensions. Before Python 3.12 a
        # comprehension uses its own frame; this keeps it to one frame per
        # level, as in `copied`.
        converted_sequence = tuple(map(arrays_to_tuples, sequence))
        if isinstance(obj, tuple) and all(
            converted is original
            for converted, original in zip(converted_sequence, sequence, strict=True)
        ):
            return sequence
        return converted_sequence
    if is_object(obj):
        mapping = obj
        converted: dict[object, object] = {}
        for key, value in mapping.items():
            converted[key] = arrays_to_tuples(value)
        if isinstance(obj, dict) and all(converted[key] is value for key, value in mapping.items()):
            return mapping
        return converted
    return obj


__all__ = [
    "MetadataValidationError",
    "ProblemKind",
    "Problems",
    "ValidationProblem",
    "arrays_to_tuples",
    "choices",
    "copied",
    "frozen",
    "is_canonical_json",
    "is_json",
    "json_type",
    "listed",
    "missing_key",
    "nested_past_the_levels",
    "not_an_object",
    "outside_of",
    "parse_json",
    "prefixed",
    "refine_json",
    "refused_kind",
    "said",
    "shown",
    "shown_key",
    "validate_json",
    "value_at",
    "with_input",
    "within",
]
