"""The context a Zarr v3 document is read in, with a slot for each kind of v3 declaration."""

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
from zarr_metadata.v3._definition import (
    ArrayExtraFieldDefinition,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    GroupExtraFieldDefinition,
    StorageTransformerDefinition,
)

if TYPE_CHECKING:
    from zarr_metadata.definition._definition import D, Definition

ZarrV3Kind: TypeAlias = (
    DataTypeDefinition[Any]
    | ChunkGridDefinition[Any]
    | ChunkKeyEncodingDefinition[Any]
    | CodecDefinition[Any]
    | StorageTransformerDefinition[Any]
    | ArrayExtraFieldDefinition[Any]
    | GroupExtraFieldDefinition[Any]
)
"""Any v3 definition.

A union of the definition classes of the seven v3 kinds: data type, chunk grid, chunk
key encoding, codec, storage transformer, array extra field and group extra field. An
instance is a definition. A kind is `type[ZarrV3Kind]`.
"""

_K = TypeVar("_K", bound=ZarrV3Kind)
"""A type variable for a v3 definition. With it a type checker refuses a v2 kind."""

_KINDS: Final[frozenset[type[Definition[Any]]]] = frozenset(
    get_origin(member) for member in get_args(ZarrV3Kind)
)


def is_v3_kind(kind: type[Definition[Any]]) -> TypeIs[type[ZarrV3Kind]]:
    """Return whether `kind` is a kind of v3 declaration.

    Parameters
    ----------
    kind : type
        A definition class.

    Returns
    -------
    bool
        True when `kind` is one of the classes in `ZarrV3Kind`, without type arguments.
        False for a subclass of one.
    """
    return kind in _KINDS


class ZarrV3ContextSlots(TypedDict, total=False, closed=True):
    """The keyword arguments of `ZarrV3Context`, and the `update` argument of its `copy`.

    Each key is a slot. Every slot is optional, and no other key is allowed. The value
    of a slot is the definitions of the kind that slot holds, as an iterable of them or
    as a mapping from each definition's name to it. A type checker checks every slot a
    caller names, and every definition given in it.

    The slots of a v3 context are declared here. `ZarrV3Context.kinds` is read from
    these annotations.
    """

    data_types: Iterable[DataTypeDefinition[Any]] | Mapping[str, DataTypeDefinition[Any]]
    """The data type definitions, for `data_type`."""
    chunk_grids: Iterable[ChunkGridDefinition[Any]] | Mapping[str, ChunkGridDefinition[Any]]
    """The chunk grid definitions, for `chunk_grid`."""
    chunk_key_encodings: (
        Iterable[ChunkKeyEncodingDefinition[Any]] | Mapping[str, ChunkKeyEncodingDefinition[Any]]
    )
    """The chunk key encoding definitions, for `chunk_key_encoding`."""
    codecs: Iterable[CodecDefinition[Any]] | Mapping[str, CodecDefinition[Any]]
    """The codec definitions, for `codecs` and for the codecs a codec holds."""
    storage_transformers: (
        Iterable[StorageTransformerDefinition[Any]]
        | Mapping[str, StorageTransformerDefinition[Any]]
    )
    """The storage transformer definitions, for `storage_transformers`."""
    array_extra_fields: (
        Iterable[ArrayExtraFieldDefinition[Any]] | Mapping[str, ArrayExtraFieldDefinition[Any]]
    )
    """The definitions of extra fields of an array document, by member name."""
    group_extra_fields: (
        Iterable[GroupExtraFieldDefinition[Any]] | Mapping[str, GroupExtraFieldDefinition[Any]]
    )
    """The definitions of extra fields of a group document, by member name."""


@final
class ZarrV3Context:
    """The context that Zarr v3 documents are read in.

    Every v3 reader takes one. It implements `Context`. The class is final.

    It has one slot for each kind of declaration a v3 document holds, declared in
    `ZarrV3ContextSlots`. The slots for the spec's extension points are named like the
    document member that holds such declarations: `data_types`, `chunk_grids`,
    `chunk_key_encodings`, `codecs` and `storage_transformers`. `array_extra_fields` and
    `group_extra_fields` hold the definitions of extra fields, by member name. Each slot
    is a read-only mapping from the name each definition is filed under (`r*` for raw
    bits) to the definition.

    `ZarrV3Context()` claims nothing. To add definitions, use `union`. To replace a
    definition, or a whole slot, use `copy`.

    A context is immutable. Two contexts are equal when they file the same definitions
    in each slot, and equal contexts have equal hashes. A context can be pickled.
    `copy.copy` and `copy.deepcopy` return the same object.

    Parameters
    ----------
    **slots : ZarrV3ContextSlots
        The definitions of each slot, as an iterable of definitions or as a mapping from
        each definition's name to it. A slot of another context can be given. A slot
        left out is empty. A definition given twice in a slot is accepted.

    Raises
    ------
    TypeError
        If a slot is unknown, if a slot is given a value that is not a definition of the
        kind it holds, or if a slot given as a mapping has a key that is not the name of
        its definition.
    ContextConflictError
        If two different definitions are given under one name in a slot.
    """

    __slots__ = ("_tables",)

    kinds: ClassVar[Mapping[str, type[ZarrV3Kind]]] = slot_kinds(ZarrV3ContextSlots, is_v3_kind)
    """The kind of definition each slot holds, by slot name, read from `ZarrV3ContextSlots`."""

    _tables: Tables

    def __init__(self, **slots: Unpack[ZarrV3ContextSlots]) -> None:
        self._tables = filed(self.kinds, slots, 3)

    @classmethod
    def _of(cls, tables: Tables) -> ZarrV3Context:
        """Return a context that holds `tables`. They must be filed for this class's slots."""
        context = object.__new__(cls)
        context._tables = tables
        return context

    @classmethod
    def _restored(cls, contents: Mapping[str, Iterable[Definition[Any]]]) -> ZarrV3Context:
        """Return a context rebuilt from the definitions of each slot.

        `__reduce__` gives the definitions in this form.
        """
        return cls._of(filed(cls.kinds, contents, 3))

    @property
    def zarr_format(self) -> Literal[3]:
        """The Zarr format of the documents this context reads, always 3."""
        return 3

    @property
    def data_types(self) -> Mapping[str, DataTypeDefinition[Any]]:
        """The data type definitions in the context, by the name each is filed under.

        Raw bits are filed under `r*`.
        """
        return self.definitions_of(DataTypeDefinition)

    @property
    def chunk_grids(self) -> Mapping[str, ChunkGridDefinition[Any]]:
        """The chunk grid definitions in the context, by name."""
        return self.definitions_of(ChunkGridDefinition)

    @property
    def chunk_key_encodings(self) -> Mapping[str, ChunkKeyEncodingDefinition[Any]]:
        """The chunk key encoding definitions in the context, by name."""
        return self.definitions_of(ChunkKeyEncodingDefinition)

    @property
    def codecs(self) -> Mapping[str, CodecDefinition[Any]]:
        """The codec definitions in the context, by name."""
        return self.definitions_of(CodecDefinition)

    @property
    def storage_transformers(self) -> Mapping[str, StorageTransformerDefinition[Any]]:
        """The storage transformer definitions in the context, by name."""
        return self.definitions_of(StorageTransformerDefinition)

    @property
    def array_extra_fields(self) -> Mapping[str, ArrayExtraFieldDefinition[Any]]:
        """The definitions of extra fields of an array document, by member name."""
        return self.definitions_of(ArrayExtraFieldDefinition)

    @property
    def group_extra_fields(self) -> Mapping[str, GroupExtraFieldDefinition[Any]]:
        """The definitions of extra fields of a group document, by member name."""
        return self.definitions_of(GroupExtraFieldDefinition)

    def definitions_of(self, kind: type[_K]) -> Mapping[str, _K]:
        """Return the definitions of `kind` in the context: the slot that holds `kind`.

        Parameters
        ----------
        kind : type
            A kind of v3 declaration, with or without type arguments.

        Returns
        -------
        Mapping of str to definition
            The definitions of `kind`, by the name each is filed under. The mapping is
            read-only.

        Raises
        ------
        TypeError
            If `kind` is not a kind, or is a v2 kind.
        """
        return definitions_in(self._tables, kind)

    def claimant(self, kind: type[D], name: str) -> D | None:
        """Return the definition of `kind` in the context that claims `name`.

        A name is claimed by the definition filed under it, except for raw bits. There
        the result differs from `definitions_of(kind).get(name)`. The data type `r16` is
        claimed by the definition filed under `r*`. `r*` itself claims nothing, because
        no document uses it.

        Parameters
        ----------
        kind : type
            A kind of v3 declaration, with or without type arguments. A type checker
            accepts any definition class here, unlike `definitions_of`.
        name : str
            A name as a document uses it.

        Returns
        -------
        Definition or None
            The definition that claims `name`. None when nothing claims it.

        Raises
        ------
        TypeError
            If `kind` is not a kind, or is a v2 kind.
        """
        return claimant_in(self._tables, kind, name)

    def copy(self, *, update: ZarrV3ContextSlots | None = None) -> ZarrV3Context:
        """Return this context with each slot in `update` replaced.

        A slot given in `update` is replaced whole:
        `context.copy(update={"codecs": [MY_CODEC]})` is a context whose only codec is
        `MY_CODEC`. The other slots are kept. To add definitions to a context, use
        `union`: `context.union(ZarrV3Context(codecs=[MY_CODEC]))`.

        A slot can be given as a mapping from each definition's name to it. A slot of
        this context can therefore be passed back in changed:
        `context.copy(update={"codecs": {**context.codecs, "gzip": MY_GZIP}})`
        replaces the gzip definition and keeps the other codecs.

        Parameters
        ----------
        update : ZarrV3ContextSlots, optional
            The definitions of each slot to replace. With None, the default, no slot is
            replaced and the result equals this context.

        Returns
        -------
        ZarrV3Context
            The new context.

        Raises
        ------
        TypeError
            Under the conditions the class documents for its constructor.
        ContextConflictError
            If two different definitions are given under one name in a slot.
        """
        return self._of(updated(self._tables, self.kinds, {} if update is None else update, 3))

    def union(self, *others: ZarrV3Context) -> ZarrV3Context:
        """Return the smallest context that files everything this context and `others` file.

        This is how to add definitions to a context:
        `CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(codecs=[MY_CODEC]))` keeps
        every definition of `CORE_AND_EXTENSIONS_CONTEXT` and adds `MY_CODEC`. To
        replace a definition on purpose, use `copy`.

        Parameters
        ----------
        *others : ZarrV3Context
            The contexts to join with this one.

        Returns
        -------
        ZarrV3Context
            The join. It equals this context when `others` is empty.

        Raises
        ------
        TypeError
            If one of `others` is not a `ZarrV3Context`.
        ContextConflictError
            If two of the contexts file different definitions under one name in a slot.
        """
        refuse_others(others, ZarrV3Context)
        return self._of(
            joined_tables(self.kinds, [self._tables, *(other._tables for other in others)])
        )

    def __repr__(self) -> str:
        # Keep this short, because it appears in signatures as a default
        # argument. A full repr would list every definition, and `help` on a
        # validator would run to pages.
        count = sum(len(table) for table in self._tables.values())
        return f"ZarrV3Context(<{count} definitions>)"

    def __reduce__(self) -> tuple[object, tuple[dict[str, tuple[Definition[Any], ...]]]]:
        # A context is defined by the definitions in its slots, so pickle it as
        # them. This lets a context go to another process along with the
        # documents it will read there.
        return (type(self)._restored, (slot_contents(self._tables, self.kinds),))

    def __copy__(self) -> ZarrV3Context:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> ZarrV3Context:
        # A context is immutable, so a copy can be the same object.
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ZarrV3Context):
            return NotImplemented
        return self._tables == other._tables

    def __hash__(self) -> int:
        return hash((ZarrV3Context, tables_key(self._tables)))


__all__ = ["ZarrV3Context", "ZarrV3ContextSlots", "ZarrV3Kind", "is_v3_kind"]
