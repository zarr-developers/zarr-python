"""Helpers that the Zarr v2 and v3 readers share.

They check the members of a document, refine its members and attributes, build the
documents of `create_default` and `replace`, and decode store JSON.
"""

from __future__ import annotations

import dataclasses
import json
from itertools import repeat
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, TypeVar, cast

from zarr_metadata._json import (
    JSON_DEPTH,
    MetadataValidationError,
    ValidationProblem,
    is_array,
    is_object,
    missing_key,
    non_string_key,
    outside_of,
    refine_json,
    with_input,
    within,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition._definition import (
    RefusedDeclaration,
    UnclaimedDeclaration,
    canonical_of,
    held,
    is_declaration,
)
from zarr_metadata.definition._scope import Conflict, claim_key
from zarr_metadata.v3._definition import ExtraFieldDefinition

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from zarr_metadata._common import JSONValue
    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._definition import ResolvedDeclaration


def missing_keys(
    required: frozenset[str], doc: Mapping[object, object] | Mapping[str, object]
) -> tuple[ValidationProblem, ...]:
    """Return one `missing_key` problem for each required member absent from `doc`.

    Parameters
    ----------
    required : frozenset of str
        The names of the required members.
    doc : Mapping of object to object
        The document.

    Returns
    -------
    tuple of ValidationProblem
        The problems, in sorted order of member name. `()` when no member is absent.
    """
    return tuple(missing_key((), key) for key in sorted(required - doc.keys()))


def unexpected_keys(
    allowed: frozenset[str], doc: Mapping[object, object]
) -> tuple[ValidationProblem, ...]:
    """Return one problem for each member outside a closed document's declared shape.

    Parameters
    ----------
    allowed : frozenset of str
        The names of the members the shape declares.
    doc : Mapping of object to object
        The document.

    Returns
    -------
    tuple of ValidationProblem
        One `unknown_key` problem for each member not in `allowed`, the kind a
        closed `TypedDict`'s checker reports. A caller who tolerates a member
        another writer added can tell it apart from a wrong value. A member whose
        name is not a string is a problem too.
    """
    problems: list[ValidationProblem] = []
    for key in doc:
        if not isinstance(key, str):
            problems.append(non_string_key(key, ()))
        elif key not in allowed:
            problems.append(ValidationProblem((key,), f"unexpected key {key!r}", "unknown_key"))
    return tuple(problems)


def check_literal(
    doc: Mapping[object, object], key: str, expected: object
) -> tuple[ValidationProblem, ...]:
    """Return a problem if `doc[key]` is present and not equal to `expected`.

    The value is refined before it is compared. A `StrEnum` member counts as its
    string.

    Parameters
    ----------
    doc : Mapping of object to object
        The document.
    key : str
        The name of the member to check.
    expected : object
        The only value the member may have.

    Returns
    -------
    tuple of ValidationProblem
        One problem, or `()` when the member is absent or equal to `expected`. The
        problem is about the type when the value is not of `expected`'s JSON type,
        and about the value otherwise.
    """
    if key not in doc:
        return ()
    value, found = refine_json(doc[key], (key,))
    if len(found) != 0 or type(value) is not type(expected) or value != expected:
        return (outside_of((key,), doc[key], (expected,)),)
    return ()


def other_members(
    doc: Mapping[object, object],
    standard_keys: frozenset[str],
    *,
    additional_reserved_keys: frozenset[str] = frozenset(),
    at: Loc = (),
) -> tuple[dict[str, JSONValue], tuple[ValidationProblem, ...]]:
    """Return each member outside `standard_keys`, refined, with every problem found.

    Parameters
    ----------
    doc : Mapping of object to object
        The document.
    standard_keys : frozenset of str
        The names of the members to skip.
    additional_reserved_keys : frozenset of str, optional
        More names to skip. Defaults to none.
    at : Loc, optional
        The location of `doc` within the input document. Nesting depth is counted
        from the root of the input document. Defaults to `()`.

    Returns
    -------
    tuple of (dict of str to JSONValue, tuple of ValidationProblem)
        The members by name, and the problems, located relative to `doc`. A
        member that is not JSON is left out of the members. A member whose name
        is not a string is a problem.
    """
    members: dict[str, JSONValue] = {}
    problems: list[ValidationProblem] = []
    reserved_keys = standard_keys | additional_reserved_keys
    for key, value in doc.items():
        if not isinstance(key, str):
            problems.append(non_string_key(key, ()))
            continue
        if key in reserved_keys:
            continue
        refined, found = refine_json(value, (*at, key))
        problems.extend(within(found, at))
        if len(found) == 0:
            members[key] = refined
    return members, tuple(problems)


def member_changes(
    members: Mapping[str, object], update: type, spec_members: frozenset[str]
) -> dict[str, object]:
    """Return the document members that arguments to `replace` or `create_default` set.

    Parameters
    ----------
    members : Mapping of str to object
        The arguments given to a model's `replace` or `create_default`. A value of
        `UNSET` removes its member.
    update : type
        The model's `Update` `TypedDict`. It declares the members taken by name.
    spec_members : frozenset of str
        The names of the members the spec defines.

    Returns
    -------
    dict of str to object
        Each member of `members` that `update` declares, and each member of its
        `extra_fields`, by name.

    Raises
    ------
    TypeError
        If `update` does not declare a member. If `extra_fields` is not a mapping
        with string keys. If a member of `extra_fields` is one the spec defines or
        one that `replace` takes by name. If a value is a declaration, or an array
        that holds one, instead of the member's JSON.

    Notes
    -----
    A misspelled member is therefore never written as an extra field. A reader
    that must understand every extra field would refuse it.
    """
    declared = typeddict_keys(update).members
    unknown = [key for key in members if key not in declared]
    if len(unknown) != 0:
        names = ", ".join(map(repr, unknown))
        msg = (
            f"unknown member {names}: give each member the spec defines by its name, and any "
            "other member in extra_fields"
            if "extra_fields" in declared
            else f"unknown member {names}"
        )
        raise TypeError(msg)
    changes = {key: value for key, value in members.items() if key != "extra_fields"}
    for key, value in changes.items():
        _refuse_declarations(key, value)
    extra = members.get("extra_fields", {})
    if not is_object(extra):
        msg = f"extra_fields maps members to their values, got {extra!r}"
        raise TypeError(msg)
    for key, value in extra.items():
        if not isinstance(key, str):
            msg = (
                f"extra_fields maps each member's key, a string, to its value, got the key {key!r}"
            )
            raise TypeError(msg)
        # `extra_fields` itself is the mapping, so a member of that name is
        # given in it like any other member the spec does not define.
        if key in declared and key != "extra_fields":
            msg = f"{key!r} is a member that replace takes by name; give it by name, not in extra_fields"
            raise TypeError(msg)
        if key in spec_members:
            msg = f"{key!r} is a member the spec defines, which extra_fields does not hold"
            raise TypeError(msg)
        _refuse_declarations(key, value)
        changes[key] = value
    return changes


X = TypeVar("X")
M = TypeVar("M")


def default_document(
    context: X,
    *,
    fixed: Mapping[str, object],
    defaults: Mapping[str, object],
    derived: Mapping[str, Callable[[Mapping[str, object], X], object]],
    given: Mapping[str, object],
) -> dict[str, object]:
    """Return the document that `create_default` reads.

    The document holds the `fixed` members, then the `given` members over the
    `defaults`, then each derived member. A member is derived, in the order of
    `derived`, when it is not given. A member given as `UNSET` is left out of the
    document and is not derived.

    Parameters
    ----------
    context : X
        The context the members are derived in.
    fixed : Mapping of str to object
        The members every document of the model has.
    defaults : Mapping of str to object
        The value of each member that is not given. It is a document without
        problems in any context.
    derived : Mapping of str to callable
        The function that derives each member from the document's members and
        `context`. A result of `UNSET` leaves the member out.
    given : Mapping of str to object
        The members the caller gave.

    Returns
    -------
    dict of str to object
        The document. It is not read, so it may have a problem.
    """
    document: dict[str, object] = {**defaults, **given}
    for member, derive in derived.items():
        if member not in given:
            document[member] = derive(document, context)
    return {**fixed, **{key: value for key, value in document.items() if value is not UNSET}}


def whole_document(document: Mapping[str, object], required: frozenset[str]) -> dict[str, object]:
    missing = missing_keys(required, document)
    if len(missing) != 0:
        raise MetadataValidationError(missing)
    whole: dict[str, object] = {}
    for key, value in document.items():
        refined, found = refine_json(value, (key,))
        whole[key] = refined if len(found) == 0 else _rebuilt(value, 1)
    return whole


def _rebuilt(value: object, depth: int) -> object:
    # A copy of `value` that keeps each value that is not JSON as given, and any
    # container past the levels a reader walks. A loop and `map`, not
    # comprehensions, so that each level costs one frame.
    if depth >= JSON_DEPTH:
        return value
    if is_object(value):
        members: dict[object, object] = {}
        for key, item in value.items():
            members[key] = _rebuilt(item, depth + 1)
        return members
    if is_array(value):
        return tuple(map(_rebuilt, value, repeat(depth + 1)))
    return value


def created(
    model: Callable[..., M],
    context: object,
    document: Mapping[str, object],
    *,
    fixed: Mapping[str, object],
    given: Mapping[str, object],
) -> M:
    """Return the model of the document that `default_document` returned.

    Parameters
    ----------
    model : callable
        The model class. It is called with the document and `context`.
    context : object
        The context the model is read in.
    document : Mapping of str to object
        The document to read.
    fixed : Mapping of str to object
        The members every document of the model has.
    given : Mapping of str to object
        The members the caller gave.

    Returns
    -------
    M
        The model.

    Raises
    ------
    MetadataValidationError
        If the document has a problem. A note names each member that was not
        given and its value, since a problem may come from a default that does
        not fit a member given.
    """
    try:
        return model(document, context=context)
    except MetadataValidationError as error:
        filled = [key for key in document if key not in given and key not in fixed]
        if len(filled) != 0:
            values = ", ".join(f"{key} = {json.dumps(document[key])}" for key in filled)
            error.add_note(f"create_default filled in the members not given: {values}")
        raise


def simplest(declaration: ResolvedDeclaration[Any] | UNSET) -> JSONValue:
    """Return `declaration` in its simplest equivalent spelling.

    `canonical_of` writes the spelling.

    Parameters
    ----------
    declaration : ResolvedDeclaration or UNSET
        A declaration from a read that found no problems.

    Returns
    -------
    JSONValue
        The declaration as JSON.

    Raises
    ------
    TypeError
        If the declaration has no such spelling. A read that found no problems
        cannot produce one.
    """
    spelled = canonical_of(held(declaration), ())
    if spelled is None:
        msg = f"expected a declaration a read found nothing wrong with, got {declaration!r}"
        raise TypeError(msg)
    return spelled


def simplest_members(extra_fields: Mapping[str, ResolvedDeclaration[Any]]) -> dict[str, JSONValue]:
    """Return the extra fields of a document, each in its simplest equivalent spelling.

    Parameters
    ----------
    extra_fields : Mapping of str to ResolvedDeclaration
        The extra fields of a document that a read found no problems with.

    Returns
    -------
    dict of str to JSONValue
        The value of each extra field, by member name.
    """
    spelled: dict[str, JSONValue] = {}
    for extra in extra_fields.values():
        # An extra field is written as the member it is: its key, and its value.
        spelled.update(cast("Mapping[str, JSONValue]", simplest(extra)))
    return spelled


def canonical_members(
    document: Mapping[str, JSONValue],
    spelled: Mapping[str, JSONValue],
    *,
    empty: Iterable[str] = (),
    defaults: Mapping[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    """Return `document` with its members respelled and its redundant members left out.

    A redundant member says what its absence says.

    Parameters
    ----------
    document : Mapping of str to JSONValue
        The document a model holds.
    spelled : Mapping of str to JSONValue
        The members to write in place of those `document` holds, by name. A
        member that `document` does not write is not added.
    empty : Iterable of str, optional
        The names of the members to leave out when they are an empty array or
        object. Defaults to none.
    defaults : Mapping of str to JSONValue, optional
        The members to leave out when they have the value given here. Defaults
        to none.

    Returns
    -------
    dict of str to JSONValue
        The members, in the order `document` writes them.
    """
    canonical = {key: spelled.get(key, value) for key, value in document.items()}
    for key in empty:
        value = canonical.get(key)
        if (is_array(value) or is_object(value)) and len(value) == 0:
            del canonical[key]
    if defaults is not None:
        for key, default in defaults.items():
            if key in canonical and canonical[key] == default:
                del canonical[key]
    return canonical


@dataclasses.dataclass(frozen=True, slots=True)
class UnresolvedDeclaration:
    """An unclaimed declaration and the optional declarations at or above it."""

    loc: Loc
    declaration: UnclaimedDeclaration
    optional_at: tuple[Loc, ...]
    """The locations marked optional, from the outermost declaration down to this one."""


@dataclasses.dataclass(frozen=True, slots=True)
class MetadataAssessment:
    """The problems of a reading and its unclaimed declarations."""

    problems: tuple[ValidationProblem, ...]
    unresolved: tuple[UnresolvedDeclaration, ...]


def assess_metadata(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]],
    problems: tuple[ValidationProblem, ...],
) -> MetadataAssessment:
    """Return the problems of a reading and its unclaimed declarations.

    Each unclaimed declaration comes with the optional locations at or above it. The
    caller could leave out the declaration at an optional location, and can check the
    result by reading the revised document.

    Parameters
    ----------
    declarations : Iterable of (Loc, ResolvedDeclaration)
        A reading's declarations, at every depth, with their locations.
    problems : tuple of ValidationProblem
        The problems of the reading.

    Returns
    -------
    MetadataAssessment
        The problems and the unclaimed declarations.
    """
    found = tuple(declarations)
    optional = {loc for loc, declaration in found if not declaration.must_understand}
    unresolved = tuple(
        UnresolvedDeclaration(
            loc,
            declaration,
            tuple(loc[:depth] for depth in range(len(loc) + 1) if loc[:depth] in optional),
        )
        for loc, declaration in found
        if isinstance(declaration, UnclaimedDeclaration)
    )
    return MetadataAssessment(problems, unresolved)


def unclaimed_declarations_of(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]],
) -> dict[Loc, UnclaimedDeclaration]:
    """Return each unclaimed declaration a reader must understand, by its location.

    Parameters
    ----------
    declarations : Iterable of (Loc, ResolvedDeclaration)
        A reading's declarations, at every depth, with their locations.

    Returns
    -------
    dict of Loc to UnclaimedDeclaration
        The unclaimed declarations that have no optional declaration at or above their
        location.
    """
    return {
        item.loc: item.declaration
        for item in assess_metadata(declarations, ()).unresolved
        if not item.optional_at
    }


def _refuse_declarations(key: str, value: object) -> None:
    """Raise `TypeError` when `value` is a declaration, or an array holding one.

    `value` is given as the member at `key`, and a member is given as the JSON a
    document writes. The message says what JSON to give instead.
    """
    for item in value if is_array(value) else (value,):
        if not is_declaration(item):
            continue
        if isinstance(item, RefusedDeclaration):
            advice = "a refused declaration has no JSON to write; give the member as JSON"
        elif issubclass(item.read_as, ExtraFieldDefinition):
            # An extra field is read as the member alone, `{key: value}`.
            advice = f"give the member's value, declaration.to_json()[{item.name!r}]"
        else:
            advice = "give the declaration as JSON, declaration.to_json()"
        msg = f"{key}: a member is given as a document writes it, got a declaration; {advice}"
        raise TypeError(msg)


def _is_int_sequence(value: object) -> TypeGuard[Sequence[int]]:
    """Return whether `value` is a JSON array of integers.

    A JSON boolean decodes to `bool`, an `int` subclass in Python that is not an
    integer in a metadata document. Booleans are excluded. The return type is a
    `TypeGuard`, not a `TypeIs`, because the function returns False for `bytes`,
    a `Sequence[int]`.
    """
    return is_array(value) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    )


def dimension_lengths(
    doc: Mapping[object, object] | Mapping[str, object], key: str
) -> tuple[tuple[int, ...] | None, tuple[ValidationProblem, ...]]:
    """Return the dimension lengths `doc` holds at `key`, with every problem in them.

    Dimension lengths are non-negative integers.

    Parameters
    ----------
    doc : Mapping of str to object
        The document.
    key : str
        The name of the member, such as `shape` or `chunks`.

    Returns
    -------
    tuple of (tuple of int or None, tuple of ValidationProblem)
        The lengths and the problems. The lengths are None when `doc` has no
        member `key`, or when its value has a problem.
    """
    if key not in doc:
        return None, ()
    value, found = refine_json(doc[key], (key,))
    if len(found) != 0:
        # An integer too large to write as JSON text, or a value nested
        # too deep.
        return None, found
    if not _is_int_sequence(value):
        return None, (ValidationProblem((key,), "expected an array of integers", "invalid_type"),)
    if any(item < 0 for item in value):
        return None, (ValidationProblem((key,), "expected non-negative integers", "invalid_value"),)
    return tuple(value), ()


def validate_attributes(value: object) -> tuple[ValidationProblem, ...]:
    """Return the problems with the value of a document's `attributes` member.

    Parameters
    ----------
    value : object
        The value of the `attributes` member.

    Returns
    -------
    tuple of ValidationProblem
        The problems `attributes_of` finds, or `()`. A value that is not a mapping
        with string keys is one problem at `("attributes",)`. The locations are
        relative to the document, not to `value`.
    """
    return attributes_of(value)[1]


def attributes_of(
    value: object, at: Loc = ()
) -> tuple[dict[str, JSONValue] | None, tuple[ValidationProblem, ...]]:
    """Return an `attributes` value refined, with every problem found in it.

    Parameters
    ----------
    value : object
        The value of a document's `attributes` member.
    at : Loc, optional
        The location, within the input document, of the document that holds the
        attributes. Nesting depth is counted from the root of the input document.
        Defaults to `()`.

    Returns
    -------
    tuple of (dict of str to JSONValue or None, tuple of ValidationProblem)
        The attributes and the problems. The attributes are None when `value` is
        not a mapping with string keys, or holds a value that is not JSON. The
        problems are located relative to the document that holds the attributes.
    """
    if not is_object(value) or not all(isinstance(k, str) for k in value):
        return None, (
            ValidationProblem(
                ("attributes",), "expected an object with string keys", "invalid_type"
            ),
        )
    attributes: dict[str, JSONValue] = {}
    problems: list[ValidationProblem] = []
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        refined, found = refine_json(item, (*at, "attributes", key))
        problems.extend(found)
        attributes[key] = refined
    return (attributes if len(problems) == 0 else None), within(problems, at)


class _HoldsReading(Protocol):
    """A model: an object that holds the reading it was built from."""

    @property
    def reading(self) -> object: ...


def refined_document(
    written: Mapping[object, object],
    typed: Mapping[str, object],
    extra_fields: Mapping[str, JSONValue],
) -> dict[str, JSONValue]:
    """Return the refined document a model holds.

    The read refined each member where it checked it. The document is built from
    what was read instead of being refined again.

    Parameters
    ----------
    written : Mapping of object to object
        The document as written. It gives the members and their order.
    typed : Mapping of str to object
        The typed document (`TypedDocument.document`), a `TypedDict` whose members
        are JSON.
    extra_fields : Mapping of str to JSONValue
        The members the `TypedDict` does not declare.

    Returns
    -------
    dict of str to JSONValue
        Each member of `written`, with the value that `typed` holds or else the value
        that `extra_fields` holds.
    """
    declared = cast("Mapping[str, JSONValue]", typed)
    return {
        key: declared[key] if key in declared else extra_fields[key]
        for key in cast("Mapping[str, object]", written)
    }


def reading_of(model: _HoldsReading) -> object:
    """Return the reading that `model` holds.

    Unpickling a reading that held a model rebuilds it with this function.

    Parameters
    ----------
    model : _HoldsReading
        A model.

    Returns
    -------
    object
        The model's `reading`.
    """
    return model.reading


StoreKey = TypeVar("StoreKey", bound=str)
"""The key type of a mapping from store keys to bytes.

It is `str`, or the literal keys of one document.
"""


def load_store_json(mapping: Mapping[StoreKey, bytes], key: str) -> object:
    """Decode the JSON document stored at `key` in `mapping`.

    Parameters
    ----------
    mapping : Mapping of str to bytes
        The bytes a store holds, by store key.
    key : str
        The store key of the document.

    Returns
    -------
    object
        The decoded document. The type is `object`, not `Any`, because what a
        store holds is unknown until a reader checks it. Read it with a reader.

    Raises
    ------
    MetadataValidationError
        If `key` is absent (a `missing_key` problem), if its value is not `bytes`
        (`invalid_type`), or if the bytes do not decode as JSON (`invalid_json`).
        No `KeyError`, `TypeError` or `json.JSONDecodeError` reaches the caller.

    Notes
    -----
    Decoding uses Python's `json` module. It reads `NaN`, `Infinity` and
    `-Infinity` as the corresponding floats, the tokens zarr-python writes in
    attributes. The document's reader decides where such values are allowed.
    """
    # Look up by a `str` key, whatever narrower key type the mapping
    # declares. A key the mapping does not have is simply absent.
    stored = cast("Mapping[str, bytes]", mapping)
    if key not in stored:
        raise MetadataValidationError(
            [ValidationProblem((key,), "missing store key", "missing_key")]
        )
    # Check the annotation at runtime: `json.loads` also decodes a `str`,
    # and raises `TypeError` for most other types.
    raw = cast("object", stored[key])
    if not isinstance(raw, bytes):
        refused = ValidationProblem(
            (key,), f"expected bytes, got {type(raw).__name__}", "invalid_type"
        )
        raise MetadataValidationError(with_input((refused,), stored))
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise MetadataValidationError(
            [ValidationProblem((key,), f"invalid JSON: {exc}", "invalid_json")]
        ) from exc


def located_conflicts(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]], conflicts: Sequence[Conflict]
) -> tuple[Conflict, ...]:
    """Locate each conflict in the document.

    Parameters
    ----------
    declarations : Iterable of (Loc, ResolvedDeclaration)
        A reading's declarations with their locations.
    conflicts : Sequence of Conflict
        The conflicts found against the reading's claims.

    Returns
    -------
    tuple of Conflict
        Each conflict, once for each place in `declarations` where its name
        occurs, with that location. A conflict whose name occurs nowhere is
        returned as it is.
    """
    located: list[Conflict] = []
    placed = list(declarations)
    for conflict in conflicts:
        places = [
            (loc, declaration)
            for loc, declaration in placed
            if claim_key(declaration) == conflict.key
        ]
        if len(places) == 0:
            located.append(conflict)
        located.extend(
            dataclasses.replace(conflict, loc=loc, written=declaration.name)
            for loc, declaration in places
        )
    return tuple(located)
