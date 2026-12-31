"""Hypothesis strategies for valid Zarr v3 metadata declarations and documents.

Every strategy draws metadata its definition accepts. A reader, writer or converter
can test itself against every configuration of a codec, data type, chunk grid or
chunk key encoding.

Each function draws one thing, for what that thing depends on:

- `data_type_configurations` draws the configurations of a data type.
- `fill_values` draws the fill values of a data type, for its configuration.
- `chunk_grid_configurations` draws the configurations of a chunk grid, for the shape
  of the array.
- `chunk_key_encoding_configurations` draws the configurations of a chunk key
  encoding.
- `codec_configurations` draws the configurations of a codec, for the `Chunk` the
  codec is handed.
- `declarations` wraps configurations in the envelopes a document writes them in.
- `pipelines` draws a whole codec pipeline for a chunk. Each codec is drawn for the
  chunk the codec before it hands on.
- `array_documents`, `group_documents` and `consolidated_group_documents` draw whole
  documents. Each member is drawn for what it depends on.

When the shape or the chunk is left out, nothing is known of it. The strategy then
draws what the rules of the definition accept.

Each function that draws from definitions takes `strategies`, a `Strategies` mapping
from each definition to the `DefinitionStrategy` that draws its configurations. It
defaults to `DEFAULT_STRATEGIES`, which holds one for each v3 data type, chunk grid,
chunk key encoding and codec this package defines. Three of those data types are ones
zarr-python writes and no specification registers: `null_terminated_bytes`,
`raw_bytes` and `variable_length_bytes`.

A configuration that nests declarations draws them from the same mapping. Examples
are the field types of a struct, the data type a `cast_value` casts to, and the
codecs of a shard. They are drawn from every definition the mapping holds, and read
in a context of those definitions.

To draw an extension, pass a mapping that adds its definition and strategy:
`DEFAULT_STRATEGIES | {MY_CODEC: CodecStrategy(...)}`. A definition with the same
name as a default replaces that default when the context is built.

Configurations are drawn at the data level the TypedDicts declare, with JSON arrays
as tuples. `json.dumps` takes them as they are.

Requires the `testing` extra (`pip install zarr-metadata[testing]`).

Examples
--------
```python
from hypothesis import given
from zarr_metadata.testing.strategies import declarations
from zarr_metadata.v3.codec.blosc import BLOSC_CODEC

@given(declarations(BLOSC_CODEC))
def test_my_reader_reads_every_blosc_codec(declaration):
    my_reader.read_codec(declaration)
```
"""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypeVar, cast, overload

from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import Definition, as_kind, canonicalize, kind_of
from zarr_metadata.testing._chunk_grid import CHUNK_GRID_STRATEGIES
from zarr_metadata.testing._chunk_key_encoding import CHUNK_KEY_ENCODING_STRATEGIES
from zarr_metadata.testing._codec import CODEC_STRATEGIES
from zarr_metadata.testing._data_type import DATA_TYPE_STRATEGIES
from zarr_metadata.testing._document import (
    SHAPES,
    array_document,
    check_arrays_can_be_drawn,
    consolidated_group_document,
    group_document,
    spelled_pipeline,
)
from zarr_metadata.testing._draw import (
    any_spelling,
    briefly,
    context_with,
    pipelines_for,
    strategy_for,
)
from zarr_metadata.testing._strategy import (
    NOTHING_KNOWN,
    ChunkGridStrategy,
    ChunkKeyEncodingStrategy,
    CodecStrategy,
    Configurations,
    DataTypeStrategy,
    DefinitionStrategy,
    Spellings,
    Strategies,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hypothesis.strategies import SearchStrategy

    from zarr_metadata._common import JSONValue
    from zarr_metadata.v3 import ZarrV3DeclarationJSON, ZarrV3MandatoryDeclarationJSON
    from zarr_metadata.v3._context import ZarrV3Context
    from zarr_metadata.v3._definition import (
        Chunk,
        ChunkGridDefinition,
        ChunkKeyEncodingDefinition,
        CodecDefinition,
        DataTypeDefinition,
    )
    from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
    from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

C = TypeVar("C")

DEFAULT_STRATEGIES: Final[MappingProxyType[Definition[Any], DefinitionStrategy]] = MappingProxyType(
    {
        **DATA_TYPE_STRATEGIES,
        **CHUNK_GRID_STRATEGIES,
        **CHUNK_KEY_ENCODING_STRATEGIES,
        **CODEC_STRATEGIES,
    }
)
"""The `DefinitionStrategy` of each Zarr v3 definition this package draws for.

A read-only mapping, keyed by the definition. It holds each v3 data type, chunk grid,
chunk key encoding and codec this package defines.
"""


def data_type_configurations(
    definition: DataTypeDefinition[C], *, strategies: Strategies = DEFAULT_STRATEGIES
) -> SearchStrategy[C]:
    """Return a strategy for the configurations of a data type.

    Parameters
    ----------
    definition : DataTypeDefinition
        The definition of the data type.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy
        A Hypothesis strategy for the configurations `definition` accepts.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held for `definition` draws configurations of another kind of
        definition, or a key of `strategies` is of a kind `ZarrV3Context` has no slot
        for.
    """
    strategies = briefly(strategies)
    found = cast("DataTypeStrategy", strategy_for(definition, strategies))
    return cast("SearchStrategy[C]", found.configurations(strategies))


def fill_values(
    definition: DataTypeDefinition[C],
    configuration: C,
    *,
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[JSONValue]:
    """Return a strategy for the fill values of a data type.

    The fill values are drawn in every spelling the spec gives them.

    Parameters
    ----------
    definition : DataTypeDefinition
        The definition of the data type.
    configuration : C
        A configuration of `definition`. Together they describe the data type.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy of JSONValue
        A Hypothesis strategy for the fill values.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held for `definition` draws configurations of another kind of
        definition, or a key of `strategies` is of a kind `ZarrV3Context` has no slot
        for.
    """
    strategies = briefly(strategies)
    found = cast("DataTypeStrategy", strategy_for(definition, strategies))
    return found.fill_values(cast("Mapping[str, JSONValue]", configuration), strategies)


def chunk_grid_configurations(
    definition: ChunkGridDefinition[C],
    shape: tuple[int, ...] | None = None,
    *,
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[C]:
    """Return a strategy for the configurations of a chunk grid.

    Parameters
    ----------
    definition : ChunkGridDefinition
        The definition of the chunk grid.
    shape : tuple of int, optional
        The shape of the array the grids must fit. Defaults to None, for no known
        shape. The strategy then draws what the rules of the grid accept.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy
        A Hypothesis strategy for the configurations.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held for `definition` draws configurations of another kind of
        definition, or a key of `strategies` is of a kind `ZarrV3Context` has no slot
        for.
    """
    strategies = briefly(strategies)
    found = cast("ChunkGridStrategy", strategy_for(definition, strategies))
    return cast("SearchStrategy[C]", found.configurations(shape, strategies))


def chunk_key_encoding_configurations(
    definition: ChunkKeyEncodingDefinition[C], *, strategies: Strategies = DEFAULT_STRATEGIES
) -> SearchStrategy[C]:
    """Return a strategy for the configurations of a chunk key encoding.

    Parameters
    ----------
    definition : ChunkKeyEncodingDefinition
        The definition of the chunk key encoding.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy
        A Hypothesis strategy for the configurations `definition` accepts.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held for `definition` draws configurations of another kind of
        definition, or a key of `strategies` is of a kind `ZarrV3Context` has no slot
        for.
    """
    strategies = briefly(strategies)
    found = cast("ChunkKeyEncodingStrategy", strategy_for(definition, strategies))
    return cast("SearchStrategy[C]", found.configurations(strategies))


def codec_configurations(
    definition: CodecDefinition[C],
    chunk: Chunk = NOTHING_KNOWN,
    *,
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[C] | None:
    """Return a strategy for the configurations of a codec handed `chunk`.

    Parameters
    ----------
    definition : CodecDefinition
        The definition of the codec.
    chunk : Chunk, optional
        The chunk the codec is handed. Defaults to `NOTHING_KNOWN`, a chunk with
        nothing known about it. The strategy then draws what the rules of the codec
        accept.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy or None
        A Hypothesis strategy for the configurations. None when the `CodecStrategy` of
        the codec returns None for `chunk`: no configuration of the codec takes it. A
        `bytes` codec handed a `string` chunk is an example. A `CodecStrategy` must not
        return None for `NOTHING_KNOWN`. If it does, None is returned here, and
        `declarations` raises `ValueError`.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held for `definition` draws configurations of another kind of
        definition, or a key of `strategies` is of a kind `ZarrV3Context` has no slot
        for.
    """
    strategies = briefly(strategies)
    found = cast("CodecStrategy", strategy_for(definition, strategies))
    return cast("SearchStrategy[C] | None", found.configurations(chunk, strategies))


def pipelines(
    chunk: Chunk = NOTHING_KNOWN,
    *,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[tuple[ZarrV3DeclarationJSON, ...]] | None:
    """Return a strategy for codec pipelines handed `chunk`.

    Each pipeline is a tuple of codec declarations, the form the `codecs` member of an
    array document holds. It is array -> array codecs, then one array -> bytes codec,
    then bytes -> bytes codecs. Each codec is drawn for the chunk the codec before it
    hands on. The `transition` of that codec's definition gives the chunk. For example,
    a `transpose` hands on the chunk with its axes permuted, and a `cast_value` hands
    on the data type it casts to.

    A codec that holds pipelines of its own, such as a shard, has each drawn the same
    way. Each is handed the chunk the `pipelines` of its definition gives.

    Parameters
    ----------
    chunk : Chunk, optional
        The chunk the first codec is handed. Defaults to `NOTHING_KNOWN`, a chunk with
        nothing known about it.
    spellings : Spellings, optional
        `"all"`, the default, draws every spelling the spec allows. `"canonical"`
        draws only the canonical one.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy of tuple of ZarrV3DeclarationJSON, or None
        A Hypothesis strategy for the pipelines. None when no array -> bytes codec that
        holds no pipelines takes `chunk`. For example, none takes a `string` chunk when
        `strategies` holds no `vlen-utf8`.

    Raises
    ------
    TypeError
        If a key of `strategies` is of a kind `ZarrV3Context` has no slot for.
    """
    strategies = briefly(strategies)
    drawn = pipelines_for(chunk, strategies)
    if drawn is None:
        return None
    return drawn.map(
        partial(spelled_pipeline, spellings=spellings, strategies=strategies, chunk=chunk)
    )


def array_documents(
    *,
    shapes: SearchStrategy[tuple[int, ...]] = SHAPES,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[ZarrV3ArrayMetadataJSON]:
    """Return a strategy for the array documents of a `zarr.json`.

    The members of each document fit each other. The chunk grid is drawn for a shape
    from `shapes`, the fill value for the data type, and the codecs for the chunks of
    that grid and that data type. An extra field is an object that says
    `must_understand` is `false`.

    A data type that no array -> bytes codec in `strategies` takes is not drawn. If
    that is every data type, Hypothesis reports the strategy as unsatisfiable.

    Parameters
    ----------
    shapes : SearchStrategy of tuple of int, optional
        A strategy for the shape of the array. Defaults to `SHAPES`: 0 to 8 axes, each
        of any length from 0 to `2**63 - 1`.
    spellings : Spellings, optional
        How the declarations are spelled. `"all"`, the default, draws every spelling
        the spec allows. `"canonical"` draws only the canonical one. A fill value is
        drawn in every spelling the spec of its data type gives it, for either value.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy of ZarrV3ArrayMetadataJSON
        A Hypothesis strategy for the documents.

    Raises
    ------
    LookupError
        If `strategies` holds no data type, no chunk grid, no chunk key encoding or no
        array -> bytes codec to draw from.
    TypeError
        If a key of `strategies` is of a kind `ZarrV3Context` has no slot for.
    ValueError
        When a document is drawn that its definitions refuse.
    """
    strategies = briefly(strategies)
    check_arrays_can_be_drawn(strategies)
    return array_document(shapes, spellings, strategies)


def group_documents() -> SearchStrategy[ZarrV3GroupMetadataJSON]:
    """Return a strategy for group documents with no consolidated metadata.

    Each is a document as a `zarr.json` holds it. An extra field is an object that says
    `must_understand` is `false`.

    Returns
    -------
    SearchStrategy of ZarrV3GroupMetadataJSON
        A Hypothesis strategy for the documents.
    """
    return group_document()


def consolidated_group_documents(
    *,
    shapes: SearchStrategy[tuple[int, ...]] = SHAPES,
    max_nodes: int = 4,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[ZarrV3GroupMetadataJSON]:
    """Return a strategy for group documents with `consolidated_metadata`.

    The `consolidated_metadata` lists nodes below the group. It lists every node by its
    path, in one flat listing. The parent of each node is a group it also lists. A
    listed group has no listing of its own, or an empty one. The reference
    implementation writes the empty one. Each array is drawn as `array_documents`
    draws it.

    Parameters
    ----------
    shapes : SearchStrategy of tuple of int, optional
        A strategy for the shape of each listed array. Defaults to `SHAPES`.
    max_nodes : int, optional
        The largest number of nodes listed. Defaults to 4.
    spellings : Spellings, optional
        How the declarations of each listed array are spelled. Defaults to `"all"`.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy of ZarrV3GroupMetadataJSON
        A Hypothesis strategy for the documents.

    Raises
    ------
    LookupError
        If `strategies` holds no data type, no chunk grid, no chunk key encoding or no
        array -> bytes codec to draw from.
    TypeError
        If a key of `strategies` is of a kind `ZarrV3Context` has no slot for.
    ValueError
        When an array or a listing is drawn that its definitions refuse.
    """
    strategies = briefly(strategies)
    check_arrays_can_be_drawn(strategies)
    return consolidated_group_document(shapes, max_nodes, spellings, strategies)


def _checked(
    declaration: ZarrV3DeclarationJSON,
    *,
    definition: Definition[Any],
    kind: type[Definition[Any]],
    context: ZarrV3Context,
    spellings: Spellings,
) -> ZarrV3DeclarationJSON:
    """Return `declaration`, canonicalized when `spellings` is `"canonical"`.

    Raises
    ------
    ValueError
        If reading `declaration` as `kind` in `context` finds a problem.
    """
    canonical, problems = canonicalize(declaration, kind, context)
    if len(problems) != 0:
        msg = f"{declaration!r}, drawn for {definition.name!r}, which is refused: {problems!r}"
        raise ValueError(msg)
    if spellings == "canonical":
        return cast("ZarrV3DeclarationJSON", canonical)
    return declaration


@overload
def declarations(
    definition: DataTypeDefinition[C] | ChunkGridDefinition[C] | ChunkKeyEncodingDefinition[C],
    configurations: SearchStrategy[C] | UNSET = UNSET,
    *,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[ZarrV3MandatoryDeclarationJSON]: ...
@overload
def declarations(
    definition: Definition[C],
    configurations: SearchStrategy[C] | UNSET = UNSET,
    *,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[ZarrV3DeclarationJSON]: ...
def declarations(
    definition: Definition[C],
    configurations: SearchStrategy[C] | UNSET = UNSET,
    *,
    spellings: Spellings = "all",
    strategies: Strategies = DEFAULT_STRATEGIES,
) -> SearchStrategy[ZarrV3DeclarationJSON]:
    """Return a strategy for declarations of `definition`.

    Each declaration is the name of the definition and a configuration, in an envelope
    a document writes.

    Parameters
    ----------
    definition : Definition
        The definition to draw declarations of.
    configurations : SearchStrategy, optional
        The strategy to draw each configuration from. Defaults to the strategy
        `strategies` holds for `definition`, with nothing known of what its
        configurations depend on. For a codec handed a chunk, pass
        `codec_configurations(definition, chunk)` after checking that it is not None.
    spellings : Spellings, optional
        `"all"`, the default, draws every spelling the spec allows. `"canonical"`
        draws only the canonical one.
    strategies : Strategies, optional
        The strategy of each definition. Defaults to `DEFAULT_STRATEGIES`.

    Returns
    -------
    SearchStrategy of ZarrV3DeclarationJSON
        A Hypothesis strategy for the declarations. For a data type, a chunk grid or a
        chunk key encoding, a type checker reads each as
        `ZarrV3MandatoryDeclarationJSON`.

    Raises
    ------
    LookupError
        If `configurations` is not given and `strategies` holds no strategy for
        `definition`.
    TypeError
        If `definition` or a key of `strategies` is of a kind `ZarrV3Context` has no
        slot for, such as a v2 codec. Also if `configurations` is not given and the
        strategy held for `definition` draws configurations of another kind.
    ValueError
        When a declaration is drawn that the rules of `definition` refuse, such as one
        drawn from `configurations` they do not accept. Also if `configurations` is not
        given and the `CodecStrategy` of a codec returns None for `NOTHING_KNOWN`.

    Notes
    -----
    Each declaration is read in the context of `strategies`, with no chunk known.
    `definition` claims its name in that context, whether or not `strategies` holds it.
    The chunk rules of a codec are not checked. `codec_configurations` draws what fits
    a chunk.
    """
    strategies = briefly(strategies)
    drawn: Configurations | SearchStrategy[C] = (
        strategy_for(definition, strategies).unconstrained(strategies)
        if configurations is UNSET
        else configurations
    )
    checked = partial(
        _checked,
        definition=definition,
        kind=as_kind(kind_of(definition)),
        context=context_with(definition, strategies),
        spellings=spellings,
    )
    return any_spelling(definition, drawn).map(checked)


__all__ = [
    "DEFAULT_STRATEGIES",
    "NOTHING_KNOWN",
    "ChunkGridStrategy",
    "ChunkKeyEncodingStrategy",
    "CodecStrategy",
    "Configurations",
    "DataTypeStrategy",
    "DefinitionStrategy",
    "Spellings",
    "Strategies",
    "array_documents",
    "chunk_grid_configurations",
    "chunk_key_encoding_configurations",
    "codec_configurations",
    "consolidated_group_documents",
    "data_type_configurations",
    "declarations",
    "fill_values",
    "group_documents",
    "pipelines",
]
