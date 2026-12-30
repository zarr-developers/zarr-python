"""Strategies for whole Zarr v3 documents.

They draw an array document, a group document, and a group document with consolidated
metadata. The members of an array document depend on each other. Each is drawn for
what it depends on:

- the chunk grid for the shape
- the fill value for the data type
- the codecs for the chunks of that grid and that data type

An extra field is drawn only as one a reader may ignore: an object that says
`must_understand` is `false`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from hypothesis import reject
from hypothesis import strategies as st

from zarr_metadata.definition._definition import canonicalize, resolve
from zarr_metadata.model import read_array_metadata_v3, read_consolidated_metadata_v3
from zarr_metadata.testing._draw import (
    any_spelling,
    context_of,
    data_type_declarations,
    data_type_names,
    fill_values_of,
    pipelines_for,
    read,
    strategy_for,
)
from zarr_metadata.testing._strategy import CHARACTERS, NOTHING_KNOWN
from zarr_metadata.v3._definition import (
    ArrayExtraFieldDefinition,
    Chunk,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    ExtraFieldDefinition,
    GroupExtraFieldDefinition,
    chunk_grid_lengths,
)
from zarr_metadata.v3._hierarchy import name_faults
from zarr_metadata.v3._pipeline import codec_for_chunk, read_pipeline
from zarr_metadata.v3.consolidated import (
    ZARR_V3_CONSOLIDATED_METADATA_KEY,
    ZarrV3ConsolidatedMetadataJSON,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hypothesis.strategies import SearchStrategy

    from zarr_metadata._common import JSONValue
    from zarr_metadata.definition._definition import Definition
    from zarr_metadata.testing._strategy import (
        ChunkGridStrategy,
        ChunkKeyEncodingStrategy,
        Spellings,
        Strategies,
    )
    from zarr_metadata.v3 import ZarrV3DeclarationJSON
    from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
    from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

_MAX_MEMBERS: Final = 3
"""The largest number of members drawn in a JSON object or elements in a JSON array.

It applies to attributes and to the value of an extra field.
"""

_TEXT: Final = st.text(CHARACTERS, max_size=8)

_JSON: Final = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | _TEXT,
    lambda inner: (
        st.lists(inner, max_size=_MAX_MEMBERS).map(tuple)
        | st.dictionaries(_TEXT, inner, max_size=_MAX_MEMBERS)
    ),
    max_leaves=8,
)
"""A strategy for JSON values, with JSON arrays as tuples.

Every number is finite. A strict JSON parser therefore accepts every drawn value.
"""

_ATTRIBUTES: Final = st.dictionaries(_TEXT, _JSON, max_size=_MAX_MEMBERS)

_MAX_SHAPE_RANK: Final = 8
"""The largest number of axes an array is drawn with."""

_AXIS_LENGTHS: Final = st.one_of(st.just(0), st.integers(1, 64), st.integers(65, 2**63 - 1))
"""A strategy for the length of an axis: 0, 1 to 64, or 65 to `2**63 - 1`.

The last range holds lengths that overflow a 32-bit size.
"""

SHAPES: Final = st.integers(0, _MAX_SHAPE_RANK).flatmap(
    lambda rank: st.tuples(*([_AXIS_LENGTHS] * rank))
)
"""A strategy for the shape of an array.

Each number of axes from 0 to 8 is about as likely as any other. Each axis has any
length from 0 to `2**63 - 1`.
"""


def _spelled(
    declaration: ZarrV3DeclarationJSON,
    kind: type[Definition[Any]],
    spellings: Spellings,
    strategies: Strategies,
) -> ZarrV3DeclarationJSON:
    """Return `declaration`, canonicalized when `spellings` is `"canonical"`."""
    if spellings == "all":
        return declaration
    return cast("ZarrV3DeclarationJSON", canonicalize(declaration, kind, context_of(strategies))[0])


def spelled_pipeline(
    pipeline: tuple[ZarrV3DeclarationJSON, ...],
    spellings: Spellings,
    strategies: Strategies,
    chunk: Chunk | None = None,
) -> tuple[ZarrV3DeclarationJSON, ...]:
    """Return each codec of `pipeline`, spelled as `spellings` says.

    Parameters
    ----------
    pipeline : tuple of ZarrV3DeclarationJSON
        The codec declarations of a pipeline, as drawn.
    spellings : Spellings
        `"all"` returns each codec as it is. `"canonical"` returns its canonical
        spelling (including chunk-dependent `chunk_canonical` hooks when `chunk` is
        given).
    strategies : Strategies
        The strategies whose context the codecs are read in.
    chunk : Chunk or None, optional
        The chunk the first codec receives. When provided and `spellings` is
        `"canonical"`, each stage is simplified with `codec_for_chunk`.

    Returns
    -------
    tuple of ZarrV3DeclarationJSON
        The codecs, in the same order.
    """
    if spellings == "all":
        return pipeline
    if chunk is None:
        return tuple(_spelled(codec, CodecDefinition, spellings, strategies) for codec in pipeline)
    context = context_of(strategies)
    resolved = tuple(resolve(codec, CodecDefinition, context)[0] for codec in pipeline)
    stages, _ = read_pipeline(resolved, chunk)
    return tuple(
        cast(
            "ZarrV3DeclarationJSON",
            codec_for_chunk(stage) or _spelled(codec, CodecDefinition, spellings, strategies),
        )
        for codec, stage in zip(pipeline, stages, strict=True)
    )


def _extra_fields(kind: type[ExtraFieldDefinition[Any]]) -> SearchStrategy[dict[str, JSONValue]]:
    """Return a strategy for the extra fields of a document of `kind`.

    It draws at most two. The value of each is an object that says `must_understand` is
    `false`, which lets a reader ignore it. No extra field has a name the spec defines
    for the document. None is named `consolidated_metadata`, a name the core spec
    gives a meaning of its own.
    """
    waived = st.dictionaries(
        _TEXT.filter(lambda key: key != "must_understand"), _JSON, max_size=_MAX_MEMBERS
    ).map(lambda members: {**members, "must_understand": False})
    # The names it must not write are drawn too, so the filter is what keeps them out.
    reserved = sorted({*kind.spec_members, ZARR_V3_CONSOLIDATED_METADATA_KEY})
    names = (st.text(CHARACTERS, min_size=1, max_size=8) | st.sampled_from(reserved)).filter(
        lambda name: name != ZARR_V3_CONSOLIDATED_METADATA_KEY and name not in kind.spec_members
    )
    return st.dictionaries(names, waived, max_size=2)


@st.composite
def _chunk_grid(
    draw: st.DrawFn, shape: tuple[int, ...], spellings: Spellings, strategies: Strategies
) -> tuple[ZarrV3DeclarationJSON, Any]:
    """Draw a chunk grid declaration that fits `shape`, and the chunk lengths it gives.

    The lengths are those along each axis.

    Raises
    ------
    ValueError
        If the drawn grid does not fit `shape`.
    """
    context = context_of(strategies)
    definition = context.chunk_grids[draw(st.sampled_from(sorted(context.chunk_grids)))]
    found = cast("ChunkGridStrategy", strategy_for(definition, strategies))
    declaration = draw(any_spelling(definition, found.configurations(shape, strategies)))
    lengths, problems = chunk_grid_lengths(
        read(declaration, ChunkGridDefinition, strategies), shape
    )
    if len(problems) != 0:
        msg = f"{declaration!r}, drawn over the shape {shape!r}, is refused: {problems!r}"
        raise ValueError(msg)
    return _spelled(declaration, ChunkGridDefinition, spellings, strategies), lengths


@st.composite
def _chunk_key_encoding(
    draw: st.DrawFn, spellings: Spellings, strategies: Strategies
) -> ZarrV3DeclarationJSON:
    context = context_of(strategies)
    definition = context.chunk_key_encodings[
        draw(st.sampled_from(sorted(context.chunk_key_encodings)))
    ]
    found = cast("ChunkKeyEncodingStrategy", strategy_for(definition, strategies))
    declaration = draw(any_spelling(definition, found.configurations(strategies)))
    return _spelled(declaration, ChunkKeyEncodingDefinition, spellings, strategies)


@st.composite
def array_document(
    draw: st.DrawFn,
    shapes: SearchStrategy[tuple[int, ...]],
    spellings: Spellings,
    strategies: Strategies,
) -> ZarrV3ArrayMetadataJSON:
    """Draw an array document whose members fit each other.

    The draw is rejected when no array -> bytes codec in `strategies` takes the drawn
    data type.

    Parameters
    ----------
    draw : DrawFn
        The draw function `st.composite` supplies. Callers omit it.
    shapes : SearchStrategy of tuple of int
        A strategy for the shape of the array.
    spellings : Spellings
        How the declarations are spelled.
    strategies : Strategies
        The strategies to draw the declarations from.

    Returns
    -------
    ZarrV3ArrayMetadataJSON
        The drawn document.

    Raises
    ------
    ValueError
        If reading the document in the context of `strategies` finds a problem.
    """
    # The data type is drawn first: Hypothesis draws the first of many
    # options far more often when a draw of variable length comes before it.
    data_type = draw(data_type_declarations(data_type_names(strategies), strategies))
    read_data_type = read(data_type, DataTypeDefinition, strategies)
    shape = draw(shapes)
    chunk_grid, lengths = draw(_chunk_grid(shape, spellings, strategies))
    chunk = Chunk(lengths, read_data_type)
    pipeline = pipelines_for(chunk, strategies)
    if pipeline is None:
        reject()  # no array -> bytes codec the strategies hold takes this data type
    document: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": _spelled(data_type, DataTypeDefinition, spellings, strategies),
        "chunk_grid": chunk_grid,
        "chunk_key_encoding": draw(_chunk_key_encoding(spellings, strategies)),
        "fill_value": draw(fill_values_of(read_data_type, strategies)),
        "codecs": spelled_pipeline(draw(pipeline), spellings, strategies, chunk),
    }
    if draw(st.booleans()):
        document["attributes"] = draw(_ATTRIBUTES)
    if draw(st.booleans()):
        document["storage_transformers"] = ()
    if draw(st.booleans()):
        document["dimension_names"] = draw(st.tuples(*(st.none() | _TEXT for _ in shape)))
    document.update(draw(_extra_fields(ArrayExtraFieldDefinition)))
    problems = read_array_metadata_v3(document, context=context_of(strategies)).problems
    if len(problems) != 0:
        msg = f"{document!r}, drawn as an array document, is refused: {problems!r}"
        raise ValueError(msg)
    return cast("ZarrV3ArrayMetadataJSON", document)


def check_arrays_can_be_drawn(strategies: Strategies) -> None:
    """Check that `strategies` can draw every member of an array document.

    Parameters
    ----------
    strategies : Strategies
        The strategies to check.

    Raises
    ------
    LookupError
        If `strategies` hold no data type, no chunk grid or no chunk key encoding, or
        no array -> bytes codec that takes a chunk with nothing known about it.
    """
    context = context_of(strategies)
    missing = [
        what
        for what, held in (
            ("data type", context.data_types),
            ("chunk grid", context.chunk_grids),
            ("chunk key encoding", context.chunk_key_encodings),
        )
        if len(held) == 0
    ]
    if pipelines_for(NOTHING_KNOWN, strategies) is None:
        missing.append("array -> bytes codec")
    if len(missing) != 0:
        msg = f"no array document can be drawn: `strategies` hold no {', and no '.join(missing)}"
        raise LookupError(msg)


@st.composite
def group_document(draw: st.DrawFn) -> ZarrV3GroupMetadataJSON:
    """Draw a group document with no consolidated metadata.

    Parameters
    ----------
    draw : DrawFn
        The draw function `st.composite` supplies. Callers omit it.

    Returns
    -------
    ZarrV3GroupMetadataJSON
        The drawn document. It may hold attributes and extra fields.
    """
    document: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}
    if draw(st.booleans()):
        document["attributes"] = draw(_ATTRIBUTES)
    document.update(draw(_extra_fields(GroupExtraFieldDefinition)))
    return cast("ZarrV3GroupMetadataJSON", document)


_NODE_NAMES: Final = (
    st.text(CHARACTERS, min_size=1, max_size=8)
    | st.sampled_from(("_a", "..a", "a.json", "__a", ".", "..", "zarr.json"))
).filter(lambda name: len(name_faults(name)) == 0)
"""A strategy for node names.

It draws any text of 1 to 8 characters, and names equal or close to the ones the spec
reserves. The filter removes every name that `name_faults` finds a fault in.
"""


@st.composite
def _node_paths(draw: st.DrawFn, max_nodes: int) -> list[tuple[str, bool]]:
    """Draw at most `max_nodes` paths below a group.

    Each path is paired with whether the node there is a group. The parent of each path
    is listed before it and is a group.
    """
    paths: dict[str, bool] = {}
    for _ in range(draw(st.integers(0, max_nodes))):
        parent = draw(
            st.sampled_from(["", *(path for path, is_group in paths.items() if is_group)])
        )
        name = draw(_NODE_NAMES)
        path = name if parent == "" else f"{parent}/{name}"
        if path not in paths:
            paths[path] = draw(st.booleans())
    return list(paths.items())


@st.composite
def consolidated_group_document(
    draw: st.DrawFn,
    shapes: SearchStrategy[tuple[int, ...]],
    max_nodes: int,
    spellings: Spellings,
    strategies: Strategies,
) -> ZarrV3GroupMetadataJSON:
    """Draw a group document whose `consolidated_metadata` lists the nodes below it.

    Parameters
    ----------
    draw : DrawFn
        The draw function `st.composite` supplies. Callers omit it.
    shapes : SearchStrategy of tuple of int
        A strategy for the shape of each listed array.
    max_nodes : int
        The largest number of nodes listed.
    spellings : Spellings
        How the declarations of each listed array are spelled.
    strategies : Strategies
        The strategies to draw each listed array from.

    Returns
    -------
    ZarrV3GroupMetadataJSON
        The drawn document.

    Raises
    ------
    ValueError
        If reading the listing in the context of `strategies` finds a problem, or a
        listed array is refused.
    """
    metadata: dict[str, Mapping[str, Any]] = {}
    for path, is_group in draw(_node_paths(max_nodes)):
        metadata[path] = draw(
            group_document() if is_group else array_document(shapes, spellings, strategies)
        )
        if is_group and draw(st.booleans()):
            # The empty listing the reference implementation writes on each group it lists.
            metadata[path] = {
                **metadata[path],
                ZARR_V3_CONSOLIDATED_METADATA_KEY: {
                    "kind": "inline",
                    "must_understand": False,
                    "metadata": {},
                },
            }
    listing: ZarrV3ConsolidatedMetadataJSON = {
        "kind": "inline",
        "must_understand": False,
        "metadata": cast("Any", metadata),
    }
    problems = read_consolidated_metadata_v3(listing, context=context_of(strategies)).problems
    if len(problems) != 0:
        msg = f"{listing!r}, drawn as consolidated metadata, is refused: {problems!r}"
        raise ValueError(msg)
    document = {**draw(group_document()), ZARR_V3_CONSOLIDATED_METADATA_KEY: listing}
    return cast("ZarrV3GroupMetadataJSON", document)


__all__ = [
    "SHAPES",
    "array_document",
    "check_arrays_can_be_drawn",
    "consolidated_group_document",
    "group_document",
    "spelled_pipeline",
]
