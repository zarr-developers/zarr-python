"""Tables of the definitions a context files, and the functions that work on them.

No global table files definitions. Reading a declaration means deciding which
definition its name refers to. That decision depends on the context the declaration
is read in, not on the definitions themselves. A context is a value built from
definitions. `Context` is the protocol a reader needs from one. `ZarrV3Context` and
`ZarrV2Context`, in each format's `definition` module, are the contexts of each
format. They are separate classes. Each holds its definitions as tables, one per
kind. A table is keyed by the name each definition is filed under. The functions
here file, look up, update and join such tables.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias, cast, get_args, get_origin, get_type_hints

from typing_extensions import TypeIs, TypeVar

from zarr_metadata.definition._claims import (
    Conflict,
    ContextConflictError,
    disagreements_of,
    kind_name,
)
from zarr_metadata.definition._definition import (
    Context,
    Definition,
    as_kind,
    described,
    filed_under,
    format_of,
    kind_of,
)

if TYPE_CHECKING:
    from zarr_metadata.definition._claims import Claims, Disagreements
    from zarr_metadata.definition._definition import D
    from zarr_metadata.v2._context import ZarrV2Context
    from zarr_metadata.v3._context import ZarrV3Context


Tables: TypeAlias = Mapping[type[Definition[Any]], Mapping[str, Definition[Any]]]
"""A context's definitions, as one table for each kind its format has.

Each table is keyed by the name each definition is filed under. A table holds
definitions of one kind only.
"""

Given: TypeAlias = Iterable[Definition[Any]] | Mapping[str, Definition[Any]]
"""The definitions given for one slot of a context.

They are an iterable of definitions, or a mapping from the name each definition is
filed under to that definition. A context's slot is such a mapping.
"""

K = TypeVar("K", bound=Definition[Any])


def slot_kinds(
    slots: type, accepts: Callable[[type[Definition[Any]]], TypeIs[type[K]]]
) -> Mapping[str, type[K]]:
    """Return the kind each slot of a context holds, read from `slots`.

    A context class derives its slots from this mapping. The slots are declared once,
    in `slots`.

    Parameters
    ----------
    slots : type
        The TypedDict a context's constructor takes. Its keys are the slots. Each is
        annotated `Iterable[K] | Mapping[str, K]` for a kind `K`, in that order, with
        `Mapping` from `collections.abc`.
    accepts : callable
        The check that a kind is a kind of the context's format.

    Returns
    -------
    Mapping of str to type
        The kind each slot holds, by slot name. The mapping is read-only.

    Raises
    ------
    TypeError
        If a member of `slots` is annotated any other way, or with a class that is not
        a kind of the format. It is raised when the context class is defined.
    """
    kinds: dict[str, type[K]] = {}
    for slot, annotation in get_type_hints(slots).items():
        held = _held(annotation)
        if held is None:
            msg = f"{slots.__name__}.{slot}: a slot is annotated Iterable[K] | Mapping[str, K] for a kind K, got {annotation!r}"
            raise TypeError(msg)
        kind = as_kind(held)
        if not accepts(kind):
            msg = f"{slots.__name__}.{slot}: {kind.__name__} is not a kind of the context's format"
            raise TypeError(msg)
        kinds[slot] = kind
    return MappingProxyType(kinds)


def _held(annotation: object) -> object:
    """Return the kind `K` that a slot annotated `Iterable[K] | Mapping[str, K]` holds.

    Returns None for any other annotation.
    """
    arms = get_args(annotation)
    if len(arms) != 2 or get_origin(arms[0]) is not Iterable or len(get_args(arms[0])) != 1:
        return None
    (held,) = get_args(arms[0])
    return held if arms[1] == Mapping[str, held] else None


def filed(
    kinds: Mapping[str, type[Definition[Any]]],
    given: Mapping[str, Given],
    zarr_format: int,
) -> Tables:
    """Build the tables of the definitions given for each slot of a context.

    Parameters
    ----------
    kinds : Mapping of str to type
        The kind each slot of the context holds, by slot name.
    given : Mapping of str to Given
        The definitions given for each slot. A slot left out gets an empty table.
    zarr_format : int
        The Zarr format of the context, named in the error for an unknown slot.

    Returns
    -------
    Tables
        One table for each kind in `kinds`. The tables are read-only.

    Raises
    ------
    TypeError
        If `given` has a slot that `kinds` does not, if a slot is given a value that is
        not a definition of the kind it holds, or if a slot given as a mapping has a
        key that is not the name of its definition.
    ContextConflictError
        If two different definitions are given under one name in a slot.
    """
    unknown = sorted(set(given) - set(kinds))
    if len(unknown) != 0:
        msg = f"a v{zarr_format} context has no slot {', '.join(map(repr, unknown))}"
        raise TypeError(msg)
    tables: dict[type[Definition[Any]], Mapping[str, Definition[Any]]] = {}
    conflicts: list[Conflict] = []
    for slot, kind in kinds.items():
        table: dict[str, Definition[Any]] = {}
        definitions = given.get(slot, ())
        if _is_keyed(definitions):
            _refuse_misnamed(slot, definitions)
            definitions = definitions.values()
        for definition in definitions:
            misfiled = _misfiled(slot, kind, definition)
            if misfiled is not None:
                raise TypeError(misfiled)
            held = table.get(definition.name)
            if held is not None and held != definition:
                conflicts.append(Conflict((kind, definition.name), held, definition))
                continue
            table[definition.name] = definition
        tables[kind] = MappingProxyType(table)
    if len(conflicts) != 0:
        raise ContextConflictError(conflicts)
    return MappingProxyType(tables)


def updated(
    tables: Tables,
    kinds: Mapping[str, type[Definition[Any]]],
    given: Mapping[str, Given],
    zarr_format: int,
) -> Tables:
    """Return `tables` with the table of each slot in `given` replaced.

    Parameters
    ----------
    tables : Tables
        The tables to update.
    kinds : Mapping of str to type
        The kind each slot of the context holds, by slot name.
    given : Mapping of str to Given
        The definitions given for each slot to replace.
    zarr_format : int
        The Zarr format of the context, named in the error for an unknown slot.

    Returns
    -------
    Tables
        New tables. Each slot in `given` holds only the definitions given for it. The
        tables of the other slots are kept.

    Raises
    ------
    TypeError
        Under the conditions `filed` documents.
    ContextConflictError
        Under the conditions `filed` documents.
    """
    replacing = filed(kinds, given, zarr_format)
    replaced = {kinds[slot] for slot in given}
    return MappingProxyType(
        {kind: replacing[kind] if kind in replaced else table for kind, table in tables.items()}
    )


def joined_tables(kinds: Mapping[str, type[Definition[Any]]], many: Iterable[Tables]) -> Tables:
    """Return the smallest tables that file everything each of `many` files.

    Parameters
    ----------
    kinds : Mapping of str to type
        The kind each slot of the format holds, by slot name.
    many : iterable of Tables
        Tables of that format.

    Returns
    -------
    Tables
        The join of `many`, with one table for each kind in `kinds`. The tables are
        read-only.

    Raises
    ------
    ContextConflictError
        If two of `many` file different definitions under one name of a kind.
    """
    merged: dict[type[Definition[Any]], dict[str, Definition[Any]]] = {
        kind: {} for kind in kinds.values()
    }
    conflicts: list[Conflict] = []
    for tables in many:
        for kind, table in tables.items():
            for name, definition in table.items():
                held = merged[kind].get(name)
                if held is not None and held != definition:
                    conflicts.append(Conflict((kind, name), held, definition))
                    continue
                merged[kind][name] = definition
    if len(conflicts) != 0:
        raise ContextConflictError(conflicts)
    return MappingProxyType({kind: MappingProxyType(table) for kind, table in merged.items()})


def definitions_in(tables: Tables, kind: type[D]) -> Mapping[str, D]:
    """Return the table of `kind` in `tables`.

    Parameters
    ----------
    tables : Tables
        The tables of a context. They hold every kind of their format.
    kind : type
        A kind, with or without type arguments.

    Returns
    -------
    Mapping of str to Definition
        The definitions of `kind`, by the name each is filed under.

    Raises
    ------
    TypeError
        If `kind` is not a kind, or is a kind of the other format.
    """
    asked = as_kind(kind)
    if asked not in tables:
        msg = (
            f"a v{format_of(next(iter(tables)))} context holds the kinds of its format, "
            f"got {kind_name(asked)} definitions, a kind of v{format_of(asked)}"
        )
        raise TypeError(msg)
    return cast("Mapping[str, D]", tables[asked])


def claimant_in(tables: Tables, kind: type[D], name: str) -> D | None:
    """Return the definition of `kind` in `tables` that claims `name`.

    Parameters
    ----------
    tables : Tables
        The tables of a context.
    kind : type
        A kind, with or without type arguments.
    name : str
        A name as a document uses it. `filed_under` maps it to the name its definition
        is filed under.

    Returns
    -------
    Definition or None
        The definition filed under that name. None when nothing claims `name`.

    Raises
    ------
    TypeError
        If `kind` is not a kind, or is a kind of the other format.
    """
    table = definitions_in(tables, kind)
    filed_name, _ = filed_under(as_kind(kind), name)
    return None if filed_name is None else table.get(filed_name)


def disagreements(context: ZarrV3Context | ZarrV2Context, claims: Claims) -> Disagreements:
    """Return where `context` reads the claims of a reading differently.

    A model calls this to check a context it is moved to.

    Parameters
    ----------
    context : ZarrV3Context or ZarrV2Context
        The context to compare with the claims.
    claims : Claims
        The claims a reading recorded. A claim is keyed by the name its definition is
        filed under, and is looked up in `context` by that name.

    Returns
    -------
    Disagreements
        The names `context` would gain and the names it conflicts with.

    Raises
    ------
    TypeError
        If a claim is of a kind of the other format.
    """
    # This module files, looks up and compares the tables a context holds,
    # so it reads them here.
    tables = context._tables  # pyright: ignore[reportPrivateUsage]
    return disagreements_of(lambda kind, name: definitions_in(tables, kind).get(name), claims)


def slot_contents(
    tables: Tables, kinds: Mapping[str, type[Definition[Any]]]
) -> dict[str, tuple[Definition[Any], ...]]:
    """Return the definitions in `tables`, by the slot each kind is given in.

    The result holds a context's constructor arguments. A context pickles as them.

    Parameters
    ----------
    tables : Tables
        The tables of a context.
    kinds : Mapping of str to type
        The kind each slot of the context holds, by slot name.

    Returns
    -------
    dict of str to tuple of Definition
        The definitions of each slot, by slot name.
    """
    return {slot: tuple(tables[kind].values()) for slot, kind in kinds.items()}


def tables_key(
    tables: Tables,
) -> frozenset[tuple[type[Definition[Any]], frozenset[tuple[str, Definition[Any]]]]]:
    """Return what `tables` file, as a value to hash.

    Parameters
    ----------
    tables : Tables
        The tables of a context.

    Returns
    -------
    frozenset
        Each kind, paired with the frozenset of its names and definitions.
    """
    return frozenset((kind, frozenset(table.items())) for kind, table in tables.items())


def _is_keyed(given: Given) -> TypeIs[Mapping[str, Definition[Any]]]:
    """Return whether the definitions `given` for a slot are a mapping, not an iterable.

    A mapping keyed by something other than each definition's name is caught by
    `_refuse_misnamed`.
    """
    return isinstance(given, Mapping)


def _refuse_misnamed(slot: str, definitions: Mapping[str, object]) -> None:
    """Raise `TypeError` for a key of `definitions` that is not the name of its definition.

    `definitions` is a slot given as a mapping. A value that is not a definition is left
    for `_misfiled` to refuse.
    """
    for key, value in definitions.items():
        if isinstance(value, Definition) and key != value.name:
            msg = f"{slot} files each definition under its name, got {value.name!r} under {key!r}"
            raise TypeError(msg)


def _misfiled(slot: str, kind: type[Definition[Any]], value: object) -> str | None:
    """Return why `value` does not belong in `slot`, or None when it does.

    `slot` holds definitions of `kind`. `value` is checked as a value of any type, for a
    caller without a type checker.
    """
    found = kind_of(value)
    if found is kind:
        return None
    if not isinstance(value, Definition):
        return f"{slot} holds {kind_name(kind)} definitions, got {value!r}"
    of = "a definition of no kind" if found is None else f"a {kind_name(found)} definition"
    return f"{slot} holds {kind_name(kind)} definitions, got {value.name!r}, {of}"


def refuse_others(
    contexts: Iterable[object], context_class: type[ZarrV2Context | ZarrV3Context]
) -> None:
    """Raise `TypeError` unless each of `contexts` is an instance of `context_class`.

    A context's `union` calls this to take only contexts of its own format.

    Parameters
    ----------
    contexts : iterable of object
        The values given as contexts.
    context_class : type
        The class of one format's contexts, `ZarrV3Context` or `ZarrV2Context`.

    Raises
    ------
    TypeError
        If one of `contexts` is not an instance of `context_class`.
    """
    for context in contexts:
        if not isinstance(context, context_class):
            zarr_format = format_of(next(iter(context_class.kinds.values())))
            msg = (
                f"a context reads documents of one Zarr format; a union of v{zarr_format} contexts "
                f"takes v{zarr_format} contexts, got {described(context)}"
            )
            raise TypeError(msg)


C = TypeVar("C", bound=Context)


def require_context(context: object, expected: type[C]) -> C:
    if not isinstance(context, expected):
        msg = f"context: expected a {expected.__name__}, got {described(context)}"
        raise TypeError(msg)
    return context


__all__ = [
    "Given",
    "Tables",
    "claimant_in",
    "definitions_in",
    "disagreements",
    "filed",
    "joined_tables",
    "refuse_others",
    "require_context",
    "slot_contents",
    "slot_kinds",
    "tables_key",
    "updated",
]
