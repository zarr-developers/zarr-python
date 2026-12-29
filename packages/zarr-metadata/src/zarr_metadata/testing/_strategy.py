"""Records that draw the configurations of one definition, one class per kind.

Each record holds functions that take what the configurations of its kind depend on:

- A data type's fill values depend on its configuration.
- A chunk grid's configurations depend on the shape of the array.
- A codec's configurations depend on the chunk it is handed.
- A chunk key encoding's configurations depend on nothing.

Every function a record holds also takes `Strategies`, the strategy of every
definition. A configuration that nests declarations draws them from it. Examples are
a struct's field types and a shard's codecs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, TypeAlias

from hypothesis import strategies as st

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.v3._definition import (
    Chunk,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
)

if TYPE_CHECKING:
    from hypothesis.strategies import SearchStrategy

    from zarr_metadata._common import JSONValue
    from zarr_metadata.definition._definition import Definition

Spellings = Literal["all", "canonical"]
"""The spellings a declaration is drawn in: all the spec allows, or the canonical one.

- `"all"` draws every envelope the spec gives a declaration: a bare name, an object
  without a `configuration`, an object with an empty `configuration`, and an object
  with a `must_understand` of `true`. It also draws configuration members that change
  nothing, such as a `blosc` `typesize` with `noshuffle`.
- `"canonical"` draws only the spelling `canonicalize` returns.
"""

Configurations: TypeAlias = "SearchStrategy[Mapping[str, JSONValue]]"
"""A Hypothesis strategy that draws configurations of one definition.

Each configuration is a mapping of member name to JSON value.
"""

NOTHING_KNOWN: Final = Chunk()
"""A chunk with nothing known about it. Every codec takes it."""

MAX_RANK: Final = 5
"""The largest number of axes drawn when the number of axes is not known."""

CHARACTERS: Final = st.characters(exclude_categories=("Cs",))
"""A strategy for the characters a JSON document can hold.

Lone surrogates are excluded. They are not Unicode scalar values.
"""

EMPTY_CONFIGURATIONS: Final = st.builds(EmptyConfiguration)
"""A strategy that draws a new empty configuration each time.

A test that changes one drawn configuration changes no other.
"""


class DefinitionStrategy(ABC):
    """Base class of the records that draw configurations of one kind of definition."""

    __slots__ = ()

    kind: ClassVar[type[Definition[Any]]]
    """The kind of definition whose configurations the strategy draws."""

    @abstractmethod
    def unconstrained(self, strategies: Strategies) -> Configurations:
        """Return the configurations drawn when nothing is known of what they depend on.

        They are the configurations the definition's rules accept.

        Parameters
        ----------
        strategies : Strategies
            The strategy of every definition in use. A configuration that nests
            declarations of other definitions draws them from it.

        Returns
        -------
        Configurations
            A Hypothesis strategy for the configurations.
        """


@dataclass(frozen=True, kw_only=True, slots=True)
class DataTypeStrategy(DefinitionStrategy):
    """The functions that draw a data type's configurations and its fill values."""

    kind: ClassVar[type[Definition[Any]]] = DataTypeDefinition
    """The kind of definition whose configurations the strategy draws: a data type."""

    configurations: Callable[[Strategies], Configurations]
    """A function that returns a strategy for the configurations the definition accepts.

    It is called with the strategies in use.
    """
    fill_values: Callable[[Mapping[str, JSONValue], Strategies], SearchStrategy[JSONValue]]
    """A function that returns a strategy for the fill values of one data type.

    It is called with a configuration of the data type and the strategies in use.
    """

    def unconstrained(self, strategies: Strategies) -> Configurations:
        """Return the configurations the data type's rules accept.

        Parameters
        ----------
        strategies : Strategies
            The strategy of every definition in use, passed to `configurations`.

        Returns
        -------
        Configurations
            The strategy `configurations` returns.
        """
        return self.configurations(strategies)


@dataclass(frozen=True, kw_only=True, slots=True)
class ChunkGridStrategy(DefinitionStrategy):
    """The function that draws a chunk grid's configurations for an array shape."""

    kind: ClassVar[type[Definition[Any]]] = ChunkGridDefinition
    """The kind of definition whose configurations the strategy draws: a chunk grid."""

    configurations: Callable[[tuple[int, ...] | None, Strategies], Configurations]
    """A function that returns a strategy for the configurations that fit a shape.

    It is called with the shape of the array and the strategies in use. A shape of None
    means that no shape is known. The strategy then draws the configurations the grid's
    rules accept, without regard to a shape.
    """

    def unconstrained(self, strategies: Strategies) -> Configurations:
        """Return the configurations the grid's rules accept when no shape is known.

        Parameters
        ----------
        strategies : Strategies
            The strategy of every definition in use, passed to `configurations`.

        Returns
        -------
        Configurations
            The strategy `configurations` returns for a shape of None.
        """
        return self.configurations(None, strategies)


@dataclass(frozen=True, kw_only=True, slots=True)
class ChunkKeyEncodingStrategy(DefinitionStrategy):
    """The function that draws a chunk key encoding's configurations."""

    kind: ClassVar[type[Definition[Any]]] = ChunkKeyEncodingDefinition
    """The kind of definition whose configurations it draws: a chunk key encoding."""

    configurations: Callable[[Strategies], Configurations]
    """A function that returns a strategy for the configurations the definition accepts.

    It is called with the strategies in use.
    """

    def unconstrained(self, strategies: Strategies) -> Configurations:
        """Return the configurations the chunk key encoding's rules accept.

        Parameters
        ----------
        strategies : Strategies
            The strategy of every definition in use, passed to `configurations`.

        Returns
        -------
        Configurations
            The strategy `configurations` returns.
        """
        return self.configurations(strategies)


@dataclass(frozen=True, kw_only=True, slots=True)
class CodecStrategy(DefinitionStrategy):
    """The function that draws a codec's configurations for the chunk it is handed.

    `configurations` must not return None for `Chunk()`, a chunk with nothing known
    about it. Every codec takes that chunk. `unconstrained` raises `ValueError` if it
    does.
    """

    kind: ClassVar[type[Definition[Any]]] = CodecDefinition
    """The kind of definition whose configurations the strategy draws: a codec."""

    configurations: Callable[[Chunk, Strategies], Configurations | None]
    """A function that returns a strategy for the configurations that take a chunk.

    It is called with the chunk and the strategies in use. It returns None when no
    configuration of the codec takes the chunk. A `bytes` codec handed a `string` chunk
    returns None, because the spec gives that data type a codec of its own.
    """

    def unconstrained(self, strategies: Strategies) -> Configurations:
        """Return the configurations the codec's rules accept when no chunk is known.

        Parameters
        ----------
        strategies : Strategies
            The strategy of every definition in use, passed to `configurations`.

        Returns
        -------
        Configurations
            The strategy `configurations` returns for `NOTHING_KNOWN`.

        Raises
        ------
        ValueError
            If `configurations` returns None for `NOTHING_KNOWN`.
        """
        found = self.configurations(NOTHING_KNOWN, strategies)
        if found is None:
            msg = "a codec strategy draws configurations for Chunk(), a chunk nothing is known of; got None"
            raise ValueError(msg)
        return found


Strategies: TypeAlias = Mapping[Any, DefinitionStrategy]
"""A mapping from each definition to the strategy that draws its configurations.

Each key is a Zarr v3 definition. Each value is a `DefinitionStrategy` of the kind of
its key. A strategy of the wrong kind for its key raises `TypeError` when it is looked
up.

Together the keys form the context that drawn declarations and documents are read in.
Only the definitions in that context are drawn. Of two keys with one name, the later
one is in the context. A key of a kind that `ZarrV3Context` has no slot for, such as a
v2 codec, raises `TypeError` when the context is built.

The key type is `Any`, not `Definition[Any]`. The key type of a mapping is invariant.
`{MY_CODEC: CodecStrategy(...)}` is keyed by a `CodecDefinition` and would not be a
`Mapping[Definition[Any], ...]`.
"""

__all__ = [
    "CHARACTERS",
    "NOTHING_KNOWN",
    "ChunkGridStrategy",
    "ChunkKeyEncodingStrategy",
    "CodecStrategy",
    "Configurations",
    "DataTypeStrategy",
    "DefinitionStrategy",
    "Spellings",
    "Strategies",
]
