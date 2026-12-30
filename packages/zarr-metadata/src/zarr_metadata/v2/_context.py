"""The Zarr v2 context, with one slot for each kind of v2 declaration."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    TypeAlias,
    final,
    get_args,
    get_origin,
)

from typing_extensions import TypedDict, TypeIs, TypeVar, Unpack

from zarr_metadata.definition._context import (
    Tables,
    claimant_in,
    definitions_in,
    filed,
    joined_tables,
    refuse_others,
    slot_contents,
    slot_kinds,
    tables_key,
    updated,
)
from zarr_metadata.v2._definition import ZarrV2CodecDefinition, ZarrV2DataTypeDefinition

if TYPE_CHECKING:
    from zarr_metadata.definition._definition import D, Definition

ZarrV2Kind: TypeAlias = ZarrV2DataTypeDefinition[Any] | ZarrV2CodecDefinition[Any]
"""A v2 definition of either kind, a data type definition or a codec definition.

`type[ZarrV2Kind]` is a kind.
"""

_K = TypeVar("_K", bound=ZarrV2Kind)
"""A type variable bound to `ZarrV2Kind`.

A type checker refuses a kind of the other format.
"""

_KINDS: Final[frozenset[type[Definition[Any]]]] = frozenset(
    get_origin(member) for member in get_args(ZarrV2Kind)
)


def is_v2_kind(kind: type[Definition[Any]]) -> TypeIs[type[ZarrV2Kind]]:
    """Return whether `kind` is a kind of v2 definition.

    Parameters
    ----------
    kind : type
        A kind, without type arguments.

    Returns
    -------
    bool
        True if `kind` is the class `ZarrV2DataTypeDefinition` or
        `ZarrV2CodecDefinition`.
    """
    return kind in _KINDS


class ZarrV2ContextSlots(TypedDict, total=False, closed=True):
    """The keyword arguments of `ZarrV2Context` and the keys of its `copy(update=...)`.

    Each key is a slot. Its value is the definitions of the kind that slot holds, as
    an iterable of them or as a mapping from each one's name to it. No other key is
    allowed. `ZarrV2Context.kinds` is derived from these annotations.
    """

    data_types: (
        Iterable[ZarrV2DataTypeDefinition[Any]] | Mapping[str, ZarrV2DataTypeDefinition[Any]]
    )
    """The definitions that read `dtype`."""
    codecs: Iterable[ZarrV2CodecDefinition[Any]] | Mapping[str, ZarrV2CodecDefinition[Any]]
    """The definitions that read `compressor` and each element of `filters`."""


@final
class ZarrV2Context:
    """A context that reads Zarr v2 documents.

    Every v2 reader takes one. It implements `Context`. It has one slot for each
    kind of declaration in a v2 document, declared in `ZarrV2ContextSlots`. Each
    slot is a read-only mapping from name to definition. `ZarrV2Context()` claims
    nothing. To add definitions, use `union`. To replace a definition or a whole
    slot, use `copy`.

    Two contexts are equal when they file the same definitions in each slot. Equal
    contexts have equal hashes.

    Parameters
    ----------
    **slots : ZarrV2ContextSlots
        The definitions for each slot, `data_types` and `codecs`. Each is an
        iterable of definitions, or a mapping from each definition's name to it. A
        slot of another context can be passed. A slot left out is empty. The same
        definition given twice is filed once.

    Raises
    ------
    TypeError
        If a slot is named that the context does not have, if a slot is given a
        value that is not a definition of the kind it holds, or if a slot given as
        a mapping has a key that is not the name of its definition.
    ContextConflictError
        If two different definitions are given under one name in a slot.
    """

    __slots__ = ("_tables",)

    kinds: ClassVar[Mapping[str, type[ZarrV2Kind]]] = slot_kinds(ZarrV2ContextSlots, is_v2_kind)
    """The kind of definition each slot holds, by slot name."""

    _tables: Tables

    def __init__(self, **slots: Unpack[ZarrV2ContextSlots]) -> None:
        self._tables = filed(self.kinds, slots, 2)

    @classmethod
    def _of(cls, tables: Tables) -> ZarrV2Context:
        """Return a context that holds `tables`.

        `tables` must have been filed for this class's slots.
        """
        context = object.__new__(cls)
        context._tables = tables
        return context

    @classmethod
    def _restored(cls, contents: Mapping[str, Iterable[Definition[Any]]]) -> ZarrV2Context:
        """Return a context rebuilt from the definitions in each slot.

        `__reduce__` gives `contents`.
        """
        return cls._of(filed(cls.kinds, contents, 2))

    @property
    def zarr_format(self) -> Literal[2]:
        """The Zarr format of the documents this context reads, 2."""
        return 2

    @property
    def data_types(self) -> Mapping[str, ZarrV2DataTypeDefinition[Any]]:
        """The data type definitions in this context, by the NumPy family each reads."""
        return self.definitions_of(ZarrV2DataTypeDefinition)

    @property
    def codecs(self) -> Mapping[str, ZarrV2CodecDefinition[Any]]:
        """The codec definitions in this context, by numcodecs id."""
        return self.definitions_of(ZarrV2CodecDefinition)

    def definitions_of(self, kind: type[_K]) -> Mapping[str, _K]:
        """Return the definitions of `kind` in this context.

        Parameters
        ----------
        kind : type
            `ZarrV2DataTypeDefinition` or `ZarrV2CodecDefinition`.

        Returns
        -------
        Mapping of str to definition
            The slot that holds `kind`. It maps the name each definition is filed under
            to the definition.

        Raises
        ------
        TypeError
            If `kind` is not a kind, or is a kind of the other format.
        """
        return definitions_in(self._tables, kind)

    def claimant(self, kind: type[D], name: str) -> D | None:
        """Return the definition of `kind` in this context that claims `name`.

        Parameters
        ----------
        kind : type
            `ZarrV2DataTypeDefinition` or `ZarrV2CodecDefinition`.
        name : str
            A name as a document writes it.

        Returns
        -------
        definition or None
            The definition filed under the name that `filed_under` maps `name` to. That
            is `name` itself for a codec id. A typestr such as `<f8` is read by the
            definition of its NumPy family, `float`. None if nothing claims `name`.

        Raises
        ------
        TypeError
            If `kind` is not a kind, or is a kind of the other format.
        """
        return claimant_in(self._tables, kind, name)

    def copy(self, *, update: ZarrV2ContextSlots | None = None) -> ZarrV2Context:
        """Return a copy with each slot named in `update` replaced.

        A slot named is replaced whole: `context.copy(update={"codecs": [MY_CODEC]})`
        is a context whose only codec is `MY_CODEC`. The other slots are kept. To add
        definitions, use `union`: `context.union(ZarrV2Context(codecs=[MY_CODEC]))`.
        A slot can be given as a mapping from each definition's name to it. For example,
        `context.copy(update={"codecs": {**context.codecs, "gzip": MY_GZIP}})`
        replaces the gzip definition and keeps the other codecs.

        Parameters
        ----------
        update : ZarrV2ContextSlots, optional
            The definitions for each slot to replace. Defaults to None, which replaces
            nothing.

        Returns
        -------
        ZarrV2Context
            The new context.

        Raises
        ------
        TypeError
            Under the conditions the class documents.
        ContextConflictError
            If two different definitions are given under one name in a slot.
        """
        return self._of(updated(self._tables, self.kinds, {} if update is None else update, 2))

    def union(self, *others: ZarrV2Context) -> ZarrV2Context:
        """Return a context with the definitions of this context and each of `others`.

        A definition held by several of them is kept once. For example,
        `CORE_V2_CONTEXT.union(ZarrV2Context(codecs=[MY_CODEC]))` keeps every
        definition of `CORE_V2_CONTEXT` and adds `MY_CODEC`. To replace a definition,
        use `copy`.

        Parameters
        ----------
        *others : ZarrV2Context
            The contexts to join with this one.

        Returns
        -------
        ZarrV2Context
            The new context.

        Raises
        ------
        TypeError
            If one of `others` is not a `ZarrV2Context`.
        ContextConflictError
            If two of the contexts file different definitions under one name in a slot.
        """
        refuse_others(others, ZarrV2Context)
        return self._of(
            joined_tables(self.kinds, [self._tables, *(other._tables for other in others)])
        )

    def __repr__(self) -> str:
        # Keep this short, because it appears in signatures as a default
        # argument. A full repr would list every definition, and `help` on a
        # validator would run to pages.
        count = sum(len(table) for table in self._tables.values())
        return f"ZarrV2Context(<{count} definitions>)"

    def __reduce__(self) -> tuple[object, tuple[dict[str, tuple[Definition[Any], ...]]]]:
        # A context is defined by the definitions in its slots, so pickle it as
        # them. This lets a context go to another process along with the
        # documents it will read there.
        return (type(self)._restored, (slot_contents(self._tables, self.kinds),))

    def __copy__(self) -> ZarrV2Context:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> ZarrV2Context:
        # A context is immutable, so a copy can be the same object.
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ZarrV2Context):
            return NotImplemented
        return self._tables == other._tables

    def __hash__(self) -> int:
        return hash((ZarrV2Context, tables_key(self._tables)))


__all__ = ["ZarrV2Context", "ZarrV2ContextSlots", "ZarrV2Kind", "is_v2_kind"]
