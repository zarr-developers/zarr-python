"""Operations on claims: the definition a reading records for each name.

A model is a document read in a context. The meaning of the document depends only on
its claims: what the context returned for the names the document uses. It does not
depend on anything else the context contains.

Two readings of one document are ordered by how much they know. A name that was
unclaimed and is then read by a definition gains meaning and loses none. A name read
by one definition and then by a different one is a conflict. A model's `refines`
decides that order by reading the other model's document in its own context. Nothing
here compares two readings.

The internal `disagreements` function in `zarr_metadata.definition._context` is built
on these operations. A model uses it to compare a context with its claims. A
context's `union` raises the `ContextConflictError` defined here when two contexts file
different definitions under one name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from zarr_metadata.definition._definition import (
    Definition,
    filed_under,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._definition import ResolvedDeclaration

ClaimKey: TypeAlias = tuple[type[Definition[Any]], str]
"""A kind and the name a definition is filed under.

The filed name is the name a document uses, except where a name encodes
configuration: a document's `r16` is filed under `r*`. `filed_under` maps the name a
document uses to the filed name.
"""

Claims: TypeAlias = Mapping[ClaimKey, Definition[Any] | None]
"""The claims of a reading, by claim key.

Each value is the definition that read the name, or None if the name was unclaimed.
"""


@dataclass(frozen=True, slots=True)
class Conflict:
    """One name of one kind that two sources give different definitions.

    The two sources are one of these pairs:

    - two definitions given to a context, or held by contexts that are joined
    - two declarations of one reading
    - a reading's claims and a context

    `claimed` comes from the earlier or already-held source. `found` comes from the
    later or incoming one. `str()` of a conflict is its message.
    """

    key: ClaimKey
    """The kind, and the name the two definitions are filed under."""
    claimed: Definition[Any] | None
    """The definition already held for the name.

    This is the first definition given, or the one a reading recorded. It is None
    only when an earlier declaration of the same reading left the name unclaimed and
    a later one was read by a definition.
    """
    found: Definition[Any] | None
    """The definition the other source gives the name.

    None when it gives none. The name would then lose its meaning.
    """
    loc: Loc | None = None
    """Where the name occurs in the document, or None when no location is known."""
    written: str | None = None
    """The name the document uses at `loc`, such as `r16` for a name filed under `r*`.

    The message shows this name. When it is None, the message shows the filed name.
    """

    def __str__(self) -> str:
        kind, filed = self.key
        name = filed if self.written is None else self.written
        where = "" if self.loc is None else f" at {self.loc!r}"
        claimed, found = definition_said(self.claimed), definition_said(self.found)
        if claimed == found:
            # Nothing a description shows tells them apart, such as their
            # rules, so say that they differ.
            return f"{kind_name(kind)} {name!r}{where}: two different definitions, each {claimed}"
        return f"{kind_name(kind)} {name!r}{where}: claimed {claimed}, found {found}"


def definition_said(definition: Definition[Any] | None) -> str:
    """Describe a definition for an error message.

    Parameters
    ----------
    definition : Definition or None
        The definition to describe.

    Returns
    -------
    str
        The definition's repr and the qualified name of its configuration TypedDict.
        The TypedDict distinguishes definitions that share a name. `"no definition"`
        for None.
    """
    if definition is None:
        return "no definition"
    return f"{definition!r} of {definition.configuration.__qualname__}"


def kind_name(kind: type[Definition[Any]]) -> str:
    """Return the name of a definition kind for an error message.

    Parameters
    ----------
    kind : type of Definition
        The kind to name.

    Returns
    -------
    str
        The kind's `label`, for example `"codec"` for `CodecDefinition`.
    """
    return kind.label


class ContextConflictError(ValueError):
    """A `ValueError` for names that two sources give different definitions.

    It is raised in three situations:

    - A context is built from, or joined by `union` with, definitions that file
      different definitions under one name.
    - The declarations of one reading read one name with different definitions. No
      single context reads a document that way.
    - A model's `refined_in` is given a context that reads a claimed name with a
      different definition, or with none.

    Parameters
    ----------
    conflicts : sequence of Conflict
        Every conflict found. The message joins the message of each with `"; "`.
    """

    def __init__(self, conflicts: Sequence[Conflict]) -> None:
        self.conflicts: tuple[Conflict, ...] = tuple(conflicts)
        """Every conflict, in the order found."""
        super().__init__("; ".join(str(conflict) for conflict in self.conflicts))

    def __reduce__(
        self,
    ) -> tuple[type[ContextConflictError], tuple[tuple[Conflict, ...]], dict[str, object]]:
        # Pickle and copy the exception as it was raised, keeping its notes
        # and attributes. The default exception reduce calls the constructor
        # with the message, not the conflicts.
        return type(self), (self.conflicts,), dict(self.__dict__)


def claim_key(declaration: ResolvedDeclaration[Any]) -> ClaimKey | None:
    """Return the key `declaration` is claimed under.

    Parameters
    ----------
    declaration : ResolvedDeclaration
        A declaration as a context read it.

    Returns
    -------
    ClaimKey or None
        The kind the declaration was read as, and the name its definition is filed
        under (for example `r*` for `r16`). None for a declaration with no name, or
        with a name that is filed under nothing.
    """
    if declaration.name is None:
        return None
    filed, _ = filed_under(declaration.read_as, declaration.name)
    return None if filed is None else (declaration.read_as, filed)


def claims_of(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]],
) -> dict[ClaimKey, Definition[Any] | None]:
    """Return the claims that `declarations` record for each name.

    Parameters
    ----------
    declarations : iterable of (Loc, ResolvedDeclaration)
        Each declaration, paired with its location. They must come from one reading:
        the output of `declarations_of` or of a reading's `declarations()`. A
        declaration with no claim key is skipped.

    Returns
    -------
    dict of ClaimKey to Definition or None
        For each name, the definition that read it, or None if the name was
        unclaimed.

    Raises
    ------
    ContextConflictError
        If two declarations give one name different definitions. No single context
        could have read both. Each conflict carries the location of the later
        declaration.
    """
    claims: dict[ClaimKey, Definition[Any] | None] = {}
    conflicts: list[Conflict] = []
    for loc, declaration in declarations:
        key = claim_key(declaration)
        if key is None:
            continue
        definition = declaration.definition
        if key in claims and claims[key] != definition:
            conflicts.append(Conflict(key, claims[key], definition, loc))
            continue
        claims[key] = definition
    if len(conflicts) != 0:
        raise ContextConflictError(conflicts)
    return claims


@dataclass(frozen=True, slots=True)
class Disagreements:
    """The places where a context reads a reading's claims differently.

    Attributes
    ----------
    gains : tuple of ClaimKey
        The names the reading left unclaimed and the context reads with a definition.
        Each would gain a meaning.
    conflicts : tuple of Conflict
        The names the reading claimed and the context reads with a different
        definition, or with none. A name read with none would lose its meaning.
    """

    gains: tuple[ClaimKey, ...]
    conflicts: tuple[Conflict, ...]

    @property
    def agrees(self) -> bool:
        """Whether the context reads every claim identically."""
        return len(self.gains) == 0 and len(self.conflicts) == 0


def disagreements_of(
    claimant: Callable[[type[Definition[Any]], str], Definition[Any] | None], claims: Claims
) -> Disagreements:
    """Return the `Disagreements` between `claimant` and `claims`.

    Parameters
    ----------
    claimant : callable
        Returns the definition for a kind and a filed name, or None when there is
        none. A context's tables are looked up this way.
    claims : Claims
        The claims a reading recorded.

    Returns
    -------
    Disagreements
        A gain for each key that `claims` records as unclaimed and `claimant` returns
        a definition for. A conflict for every other key where the two differ, with
        `claimed` taken from `claims` and `found` from `claimant`.
    """
    gains: list[ClaimKey] = []
    conflicts: list[Conflict] = []
    for key, claimed in claims.items():
        kind, name = key
        found = claimant(kind, name)
        if found == claimed:
            continue
        if claimed is None:
            gains.append(key)
        else:
            conflicts.append(Conflict(key, claimed, found))
    return Disagreements(tuple(gains), tuple(conflicts))


__all__ = [
    "ClaimKey",
    "Claims",
    "Conflict",
    "ContextConflictError",
    "Disagreements",
    "claim_key",
    "claims_of",
    "disagreements_of",
    "kind_name",
]
