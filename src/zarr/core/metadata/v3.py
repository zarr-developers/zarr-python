from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, NotRequired, TypeGuard, cast

from typing_extensions import TypedDict

from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec, Codec
from zarr.abc.metadata import Metadata
from zarr.core._json import json_to_buffer
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer.core import default_buffer_prototype
from zarr.core.chunk_grids import FixedDimension, VaryingDimension
from zarr.core.chunk_key_encodings import (
    ChunkKeyEncoding,
    ChunkKeyEncodingLike,
    parse_chunk_key_encoding,
)
from zarr.core.common import (
    JSON,
    ZARR_JSON,
    DimensionNamesLike,
    NamedConfig,
    NamedRequiredConfig,
    NodeType,
    RunLengthEdges,
    expand_short_hand_name,
    parse_chunk_edge,
    parse_chunk_shape,
    parse_named_configuration,
    parse_rle,
    parse_shapelike,
    validate_rectilinear_edges,
    validate_rectilinear_kind,
)
from zarr.core.config import config
from zarr.core.dtype import VariableLengthUTF8, ZDType, get_data_type_from_json
from zarr.core.dtype.common import check_dtype_spec_v3
from zarr.core.json_parse import parse_field
from zarr.core.metadata.common import parse_attributes
from zarr.core.metadata.repair import (
    mark_repaired,
    repair_array_document,
)
from zarr.errors import MetadataValidationError, NodeTypeValidationError
from zarr.registry import get_codec_class

if TYPE_CHECKING:
    from typing import Self

    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.buffer import Buffer, BufferPrototype
    from zarr.core.chunk_grids import ChunkGrid
    from zarr.core.dtype.wrapper import TBaseDType, TBaseScalar
    from zarr.core.metadata.repair import ArrayDocument


def parse_zarr_format(data: object) -> Literal[3]:
    return cast(
        "Literal[3]", parse_field(data, Literal[3], "zarr_format", error=MetadataValidationError)
    )


def parse_node_type_array(data: object) -> Literal["array"]:
    return cast(
        'Literal["array"]',
        parse_field(data, Literal["array"], "node_type", error=NodeTypeValidationError),
    )


def parse_codecs(data: object) -> tuple[Codec, ...]:
    out: tuple[Codec, ...] = ()

    if not isinstance(data, Iterable):
        raise TypeError(f"Expected iterable, got {type(data)}")

    for c in data:
        if isinstance(
            c, ArrayArrayCodec | ArrayBytesCodec | BytesBytesCodec
        ):  # Can't use Codec here because of mypy limitation
            out += (c,)
        else:
            c = expand_short_hand_name(c)
            name_parsed, _ = parse_named_configuration(c, require_configuration=False)

            codec_cls = get_codec_class(name_parsed)
            try:
                out += (codec_cls.from_dict(c),)
            except KeyError as e:
                # A codec's `from_dict` may index its configuration directly, so a malformed
                # configuration surfaces as a KeyError. Convert it: a bare KeyError escaping
                # metadata parsing is swallowed by the array-then-group fallback in
                # `zarr.api.asynchronous.open`, which then reports an unrelated group error.
                # The KeyError may carry no arguments (`raise KeyError`), and it may come from
                # an internal lookup rather than the configuration mapping itself, so name the
                # key only when there is one and don't claim it was a missing configuration key.
                key_text = f" {e.args[0]!r}" if e.args else ""
                raise MetadataValidationError(
                    f"KeyError{key_text} while parsing the configuration for codec {name_parsed!r}."
                ) from e

    return out


def validate_array_bytes_codec(codecs: tuple[Codec, ...]) -> ArrayBytesCodec:
    # ensure that we have at least one ArrayBytesCodec
    abcs: list[ArrayBytesCodec] = [codec for codec in codecs if isinstance(codec, ArrayBytesCodec)]
    if len(abcs) == 0:
        raise ValueError("At least one ArrayBytesCodec is required.")
    elif len(abcs) > 1:
        raise ValueError("Only one ArrayBytesCodec is allowed.")

    return abcs[0]


def validate_codecs(codecs: tuple[Codec, ...], dtype: ZDType[TBaseDType, TBaseScalar]) -> None:
    """Check that the codecs are valid for the given dtype"""
    from zarr.codecs.sharding import ShardingCodec

    abc = validate_array_bytes_codec(codecs)

    # Recursively resolve array-bytes codecs within sharding codecs
    while isinstance(abc, ShardingCodec):
        abc = validate_array_bytes_codec(abc.codecs)

    # we need to have special codecs if we are decoding vlen strings or bytestrings
    # TODO: use codec ID instead of class name
    codec_class_name = abc.__class__.__name__
    # TODO: Fix typing here
    if isinstance(dtype, VariableLengthUTF8) and not codec_class_name == "VLenUTF8Codec":  # type: ignore[unreachable]
        raise ValueError(
            f"For string dtype, ArrayBytesCodec must be `VLenUTF8Codec`, got `{codec_class_name}`."
        )


def representative_chunk_shape(chunk_grid: ChunkGridMetadata) -> tuple[int, ...]:
    """A single chunk shape standing in for every chunk of `chunk_grid`.

    Regular grids have exactly one chunk shape. Rectilinear grids have many;
    the largest edge along each dimension is used. Every combination of
    per-dimension edges occurs in a rectilinear grid, so this is the shape of
    a chunk the grid declares (possibly past the array's extent, since a grid
    may declare edges beyond it): a codec that rejects it rejects the grid, but
    a codec that accepts it has not thereby accepted every other chunk.
    """
    if isinstance(chunk_grid, RegularChunkGridMetadata):
        return chunk_grid.chunk_shape
    return tuple(s if isinstance(s, int) else max(s) for s in chunk_grid.chunk_shapes)


def _defining_class(cls: type, name: str) -> type:
    return next(klass for klass in cls.__mro__ if name in klass.__dict__)


def _declared_chunk_grid(
    codec: Codec,
    *,
    shape: tuple[int, ...],
    chunk_grid: ChunkGridMetadata,
    resolved_spec: ArraySpec,
) -> tuple[tuple[int, ...], ChunkGridMetadata] | None:
    """The whole-array geometry after `codec`, if the codec declares one we trust.

    A declaration (`BaseCodec.resolve_chunk_grid`) is distrusted, and `None`
    returned, when:

    - `resolve_metadata` is overridden in a subclass of the class that
      declared the grid, since the declaration was written for a different
      resolver (e.g. a subclass of a dtype-only codec that reshapes); or
    - the declared grid's representative chunk shape disagrees with the
      shape `resolve_metadata` produced for the representative chunk, which
      proves the declaration wrong for at least that chunk.
    """
    cls = type(codec)
    grid_owner = _defining_class(cls, "resolve_chunk_grid")
    metadata_owner = _defining_class(cls, "resolve_metadata")
    if metadata_owner is not grid_owner and issubclass(metadata_owner, grid_owner):
        return None
    declared = codec.resolve_chunk_grid(shape=shape, chunk_grid=chunk_grid)
    if declared is None or representative_chunk_shape(declared[1]) != resolved_spec.shape:
        return None
    return declared


def evolve_and_validate_codecs(
    codecs: Iterable[Codec],
    *,
    shape: tuple[int, ...],
    chunk_grid: ChunkGridMetadata,
    chunk_spec: ArraySpec,
) -> tuple[Codec, ...]:
    """Evolve each codec against the chunk spec it sees, and validate it.

    See `_thread_codec_chain`, which also reports whether validation was exact.
    """
    return _thread_codec_chain(codecs, shape=shape, chunk_grid=chunk_grid, chunk_spec=chunk_spec)[0]


def validate_chunk_specs(codecs: Iterable[Codec], chunk_specs: Iterable[ArraySpec]) -> None:
    """Validate `codecs` against each chunk spec, as if it were the only chunk shape.

    This is the exact check that chunk-local validation skips when metadata is
    created. Its cost grows with the number of specs, so callers pass the distinct
    chunk shapes of the region they are about to use.
    """
    chain = tuple(codecs)
    for spec in chunk_specs:
        evolve_and_validate_codecs(
            chain,
            shape=spec.shape,
            chunk_grid=RegularChunkGridMetadata(chunk_shape=spec.shape),
            chunk_spec=spec,
        )


def _thread_codec_chain(
    codecs: Iterable[Codec],
    *,
    shape: tuple[int, ...],
    chunk_grid: ChunkGridMetadata,
    chunk_spec: ArraySpec,
) -> tuple[tuple[Codec, ...], bool]:
    """Evolve and validate a codec chain, and report whether it became chunk-local.

    Every codec is validated against the geometry produced by the codecs
    before it: a sharding codec placed after a transpose must divide the
    transposed chunks, not the array's chunk grid. That geometry is threaded
    as a whole chunk grid, never by enumerating chunks, so the cost is
    proportional to the number of codecs and dimensions regardless of how many
    distinct chunk shapes a rectilinear grid has. The approach mirrors zarrs,
    whose array-to-array codecs map a chunk grid to a chunk grid and fall back
    to "chunk-local" geometry when no whole grid exists.

    After each codec, the grid is carried forward in one of three ways:

    1. **Declared.** The codec's `resolve_chunk_grid` maps the grid (identity
       for codecs that do not change chunk shape, a permutation for
       `TransposeCodec`). Validation stays exact: downstream codecs see every
       chunk size through the grid.
    2. **Regular.** The codec does not declare a grid, but the grid is regular,
       so every chunk has the same shape. Resolving the one representative spec
       is exact, and the result is again a regular grid.
    3. **Chunk-local.** The codec does not declare a grid and the grid is
       rectilinear. The chunks may now have shapes that no single grid
       describes, and determining them would mean resolving every combination
       of per-dimension edges, a cost that grows as the product of the edge
       counts (a 3-d grid with 1000 distinct edges per axis has 10^9). Instead,
       this and every later codec is validated against the representative
       chunk only, and the geometry stays chunk-local to the end of the chain.

    Trade-off of chunk-local validation: a rejection is correct for the grid,
    since the representative is a chunk the grid declares, but an acceptance is
    incomplete. A chain that is invalid for some *other* chunk shape (for
    example, a sharding codec whose inner chunk size divides the largest chunk
    but not a smaller one) is accepted when the metadata is created and fails
    when a chunk with that shape is first encoded or decoded. Codecs whose
    correctness depends on the chunk shape must therefore check it again at
    run time, as `ShardingCodec` does; a codec that skips that check can
    silently corrupt data. A codec author avoids the chunk-local path entirely
    by implementing `resolve_chunk_grid`. Array writes check the chunks they touch
    before any I/O (`validate_chunk_specs`), so a write that includes a bad chunk
    stores nothing.

    Only rectilinear grids can become chunk-local; a chain on a regular grid is
    always validated exactly.

    Validation precedes metadata resolution, whose implementation may require
    the validated dtype and geometry. Evolution uses the representative spec,
    producing one codec chain for all chunks.
    """
    out: list[Codec] = []
    spec = chunk_spec
    grid: ChunkGridMetadata | None = chunk_grid
    for codec in codecs:
        evolved = codec.evolve_from_array_spec(spec)
        if grid is None:
            # chunk-local: see "Chunk-local" above
            evolved.validate(
                shape=spec.shape,
                dtype=spec.dtype,
                chunk_grid=RegularChunkGridMetadata(chunk_shape=spec.shape),
            )
            spec = evolved.resolve_metadata(spec)
        else:
            evolved.validate(shape=shape, dtype=spec.dtype, chunk_grid=grid)
            resolved = evolved.resolve_metadata(spec)
            declared = _declared_chunk_grid(
                evolved, shape=shape, chunk_grid=grid, resolved_spec=resolved
            )
            if declared is not None:
                shape, grid = declared
            elif isinstance(grid, RegularChunkGridMetadata):
                if resolved.shape != spec.shape:
                    shape, grid = (
                        resolved.shape,
                        RegularChunkGridMetadata(chunk_shape=resolved.shape),
                    )
            else:
                grid = None
            spec = resolved
        out.append(evolved)
    return tuple(out), grid is None


def parse_dimension_names(data: object) -> tuple[str | None, ...] | None:
    if data is None:
        return data
    elif isinstance(data, Iterable) and all(isinstance(x, type(None) | str) for x in data):
        return tuple(data)
    else:
        msg = f"Expected either None or an iterable of str, got {type(data)}"
        raise TypeError(msg)


def parse_storage_transformers(data: object) -> tuple[dict[str, JSON], ...]:
    """
    Parse storage_transformers. Zarr python cannot use storage transformers
    at this time, so this function doesn't attempt to validate them.
    """
    if data is None:
        return ()
    if isinstance(data, Iterable) and not isinstance(data, (str, bytes)):
        # Materialise once. The previous implementation called ``len(tuple(data))``
        # and then returned ``data`` itself, which exhausted (and discarded) a
        # one-shot iterable and could return a value typed as a tuple that was not
        # actually a tuple.
        return tuple(expand_short_hand_name(t) for t in data)
    raise TypeError(
        f"Invalid storage_transformers. Expected an iterable of dicts. Got {type(data)} instead."
    )


class AllowedExtraField(TypedDict, extra_items=JSON):  # type: ignore[call-arg]
    """
    This class models allowed extra fields in array or group metadata.
    They must have `must_understand` set to `False`, and may contain
    arbitrary additional JSON data.
    """

    must_understand: Literal[False]


def check_allowed_extra_field(data: object) -> TypeGuard[AllowedExtraField]:
    """
    Check if the extra field is allowed according to the Zarr v3 spec. The object
    must be a mapping with a "must_understand" key set to `False`.
    """
    return isinstance(data, Mapping) and data.get("must_understand") is False


def parse_extra_fields(
    data: Mapping[str, object] | None,
    *,
    reserved_keys: AbstractSet[str],
    node_type: NodeType,
) -> dict[str, AllowedExtraField]:
    """
    Check the extra fields of a Zarr V3 metadata document.

    Raises `ValueError` if a key collides with a key in `reserved_keys`, and
    `MetadataValidationError` if a value is not an object with `"must_understand": false`.
    """
    if data is None:
        return {}
    conflict_keys = reserved_keys & set(data.keys())
    if len(conflict_keys) > 0:
        msg = (
            "Invalid extra fields. "
            "The following keys: "
            f"{sorted(conflict_keys)} "
            "are invalid because they collide with keys reserved for use by the "
            f"{node_type} metadata document."
        )
        raise ValueError(msg)
    allowed_extra_fields: dict[str, AllowedExtraField] = {}
    invalid_extra_fields: list[str] = []
    for key, val in data.items():
        if check_allowed_extra_field(val):
            allowed_extra_fields[key] = val
        else:
            invalid_extra_fields.append(key)
    if len(invalid_extra_fields) > 0:
        msg = (
            f"Got Zarr V3 {node_type} metadata with the following disallowed extra "
            f"fields: {sorted(invalid_extra_fields)}. "
            'Extra fields are not allowed unless they are an object with a "must_understand" '
            "key which is assigned the value `false`."
        )
        raise MetadataValidationError(msg)
    return allowed_extra_fields


# JSON type for a single dimension's rectilinear spec:
# bare int (uniform shorthand), or list of ints / [value, count] RLE pairs.
RectilinearDimSpecJSON = int | list[int | list[int]]


class RegularChunkGridMetadataConfig(TypedDict):
    chunk_shape: Sequence[int]


class RectilinearChunkGridMetadataConfig(TypedDict):
    kind: Literal["inline"]
    chunk_shapes: Sequence[RectilinearDimSpecJSON]


RegularChunkGridMetadataJSON = NamedRequiredConfig[
    Literal["regular"], RegularChunkGridMetadataConfig
]
RectilinearChunkGridMetadataJSON = NamedRequiredConfig[
    Literal["rectilinear"], RectilinearChunkGridMetadataConfig
]


def _validate_chunk_shapes(
    chunk_shapes: Sequence[int | Sequence[int] | RunLengthEdges],
) -> tuple[int | RunLengthEdges, ...]:
    """Validate per-dimension chunk specifications.

    Each element is either a bare ``int`` (regular step size, must be >= 1)
    or a sequence of explicit edge lengths (all must be >= 1, non-empty),
    which is returned run-length encoded. Edges that already are run-length
    encoded are checked one run at a time, not one edge at a time.
    """
    result: list[int | RunLengthEdges] = []
    for dim_idx, dim_spec in enumerate(chunk_shapes):
        match dim_spec:
            case RunLengthEdges():
                for size in dim_spec.sizes:
                    parse_chunk_edge(size, dim_idx)
                if dim_spec.num_edges == 0:
                    raise ValueError(f"Dimension {dim_idx} has no chunk edges.")
                result.append(dim_spec)
            case list() | tuple():
                edges = [parse_chunk_edge(edge, dim_idx) for edge in dim_spec]
                if not edges:
                    raise ValueError(f"Dimension {dim_idx} has no chunk edges.")
                result.append(RunLengthEdges.from_edges(edges))
            case _:
                result.append(parse_chunk_edge(dim_spec, dim_idx))
    return tuple(result)


@dataclass(frozen=True, kw_only=True)
class RegularChunkGridMetadata(Metadata):
    """Metadata-only description of a regular chunk grid.

    Stores just the chunk shape — no array extent, no runtime logic.
    This is what lives on ``ArrayV3Metadata.chunk_grid``.
    """

    chunk_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        chunk_shape_parsed = parse_chunk_shape(self.chunk_shape)
        object.__setattr__(self, "chunk_shape", chunk_shape_parsed)

    @property
    def ndim(self) -> int:
        return len(self.chunk_shape)

    def to_dict(self) -> RegularChunkGridMetadataJSON:  # type: ignore[override]
        return {
            "name": "regular",
            "configuration": {"chunk_shape": self.chunk_shape},
        }

    @classmethod
    def from_dict(cls, data: RegularChunkGridMetadataJSON) -> Self:  # type: ignore[override]
        parse_named_configuration(data, "regular")  # validate name
        configuration = data["configuration"]
        return cls(chunk_shape=parse_chunk_shape(configuration["chunk_shape"]))


@dataclass(frozen=True, kw_only=True, init=False)
class RectilinearChunkGridMetadata(Metadata):
    """Metadata-only description of a rectilinear chunk grid.

    Each element of ``chunk_shapes`` is either:

    - A bare ``int`` — a regular step size that repeats to cover the axis
      (the spec's single-integer shorthand).
    - A `RunLengthEdges` — explicit per-chunk edge lengths. They may be given
      as a ``tuple`` or a ``list`` of ``int``, and are held run-length
      encoded, one entry per run of equal edges, so a grid costs time and
      memory in the size of its run-length encoded form, not in its number
      of chunks. A `RunLengthEdges` is not a sequence: use its ``expand``
      method for one entry per chunk.

    This distinction matters for faithful round-tripping: a bare int
    serializes back as a bare int, while a single explicit edge serializes
    as a list.
    """

    chunk_shapes: tuple[int | RunLengthEdges, ...]

    def __init__(self, *, chunk_shapes: Sequence[int | Sequence[int] | RunLengthEdges]) -> None:
        object.__setattr__(self, "chunk_shapes", _validate_chunk_shapes(chunk_shapes))

    @property
    def ndim(self) -> int:
        return len(self.chunk_shapes)

    def to_dict(self) -> RectilinearChunkGridMetadataJSON:  # type: ignore[override]
        serialized_dims: list[RectilinearDimSpecJSON] = []
        for dim_spec in self.chunk_shapes:
            if isinstance(dim_spec, int):
                # Bare int shorthand — serialize as-is
                serialized_dims.append(dim_spec)
            else:
                # A run of one edge is written as its bare size, so edges without
                # repeats come out as a plain list.
                serialized_dims.append(dim_spec.to_rle())
        return {
            "name": "rectilinear",
            "configuration": {
                "kind": "inline",
                "chunk_shapes": tuple(serialized_dims),
            },
        }

    def update_shape(
        self, old_shape: tuple[int, ...], new_shape: tuple[int, ...]
    ) -> RectilinearChunkGridMetadata:
        """Return a new RectilinearChunkGridMetadata with edges adjusted for *new_shape*.

        - Bare-int dimensions stay as bare ints (they cover any extent).
        - Explicit-edge dimensions: if the new extent exceeds the sum of
          edges, a new chunk is appended to cover the additional extent.
          Otherwise edges are kept as-is (the spec allows trailing edges
          beyond the array extent).
        """
        new_chunk_shapes: list[int | RunLengthEdges] = []
        for dim_spec, new_ext in zip(self.chunk_shapes, new_shape, strict=True):
            if isinstance(dim_spec, int):
                # Bare int covers any extent — no change needed
                new_chunk_shapes.append(dim_spec)
            else:
                if new_ext > dim_spec.total:
                    new_chunk_shapes.append(dim_spec.with_edge(new_ext - dim_spec.total))
                else:
                    new_chunk_shapes.append(dim_spec)
        return RectilinearChunkGridMetadata(chunk_shapes=tuple(new_chunk_shapes))

    @classmethod
    def from_dict(cls, data: RectilinearChunkGridMetadataJSON) -> Self:  # type: ignore[override]
        parse_named_configuration(data, "rectilinear")  # validate name
        configuration = data["configuration"]
        validate_rectilinear_kind(configuration.get("kind"))
        raw_shapes = configuration["chunk_shapes"]
        parsed = [
            parse_rle(dim_spec, axis) if isinstance(dim_spec, list) else dim_spec
            for axis, dim_spec in enumerate(raw_shapes)
        ]
        return cls(chunk_shapes=tuple(parsed))


ChunkGridMetadata = RegularChunkGridMetadata | RectilinearChunkGridMetadata


class RectilinearChunksDisabledError(ValueError):
    """Rectilinear chunk grids are used while the `array.rectilinear_chunks` flag is off."""


def _check_rectilinear_chunks_enabled() -> None:
    """Raise unless rectilinear chunks are enabled.

    The flag gates storing and reading array metadata documents that declare a
    rectilinear chunk grid; the chunk grid metadata classes themselves are not gated.
    """
    if not config.get("array.rectilinear_chunks"):
        raise RectilinearChunksDisabledError(
            "Rectilinear chunk grids are experimental and disabled by default. "
            "Enable them with: zarr.config.set({'array.rectilinear_chunks': True}) "
            "or set the environment variable ZARR_ARRAY__RECTILINEAR_CHUNKS=True"
        )


def check_storable(metadata: ArrayV3Metadata) -> None:
    """Raise if `metadata` may not be stored: a rectilinear chunk grid requires the
    rectilinear chunks flag. `zarr.core.metadata.io.encode_documents` names the node in
    the error.

    Every serialization of array metadata for a store calls this, before the store is
    touched: `ArrayV3Metadata.to_buffer_dict` and, for the arrays in a group's
    consolidated metadata, `GroupMetadata.to_buffer_dict`.
    """
    if isinstance(metadata.chunk_grid, RectilinearChunkGridMetadata):
        _check_rectilinear_chunks_enabled()


def create_chunk_grid_metadata(
    chunks: ChunkGrid,
) -> ChunkGridMetadata:
    """Construct a chunk grid metadata object from a normalized `ChunkGrid`.

    Regular grids produce a `RegularChunkGridMetadata`.
    Rectilinear grids produce a `RectilinearChunkGridMetadata`.

    Parameters
    ----------
    chunks : ChunkGrid
        Normalized chunk grid, as returned by
        `normalize_chunks_nd` or `guess_chunks`.

    See Also
    --------
    parse_chunk_grid : Deserialize a chunk grid from stored JSON metadata.
    """
    if chunks.is_regular:
        return RegularChunkGridMetadata(chunk_shape=chunks.chunk_shape)
    # Uniform dimensions stay bare ints — the rectilinear grid spec treats
    # a bare int as a step size repeating to cover the axis.
    chunk_shapes: list[int | RunLengthEdges] = []
    for dim in chunks.dimensions:
        if isinstance(dim, FixedDimension):
            chunk_shapes.append(dim.size)
        elif isinstance(dim, VaryingDimension):
            chunk_shapes.append(dim.edges)
        else:
            raise TypeError(f"Unknown dimension grid type: {type(dim)}")
    return RectilinearChunkGridMetadata(chunk_shapes=tuple(chunk_shapes))


def parse_chunk_grid(
    data: dict[str, JSON] | ChunkGridMetadata | NamedConfig[str, Any],
) -> ChunkGridMetadata:
    """Deserialize a chunk grid from stored JSON metadata or pass through an existing instance.

    See Also
    --------
    create_chunk_grid_metadata : Construct a chunk grid from user-facing input.
    """
    if isinstance(data, (RegularChunkGridMetadata, RectilinearChunkGridMetadata)):
        return data

    data = expand_short_hand_name(data)
    name, _ = parse_named_configuration(data)
    if name == "regular":
        return RegularChunkGridMetadata.from_dict(data)  # type: ignore[arg-type]
    if name == "rectilinear":
        return RectilinearChunkGridMetadata.from_dict(data)  # type: ignore[arg-type]
    raise ValueError(f"Unknown chunk grid name: {name!r}")


class ArrayMetadataJSON_V3(TypedDict, extra_items=AllowedExtraField):  # type: ignore[call-arg]
    """
    A typed dictionary model for zarr v3 array metadata.

    Extra keys are permitted if they conform to ``AllowedExtraField``
    (i.e. they are mappings with ``must_understand: false``).
    """

    zarr_format: Literal[3]
    node_type: Literal["array"]
    data_type: str | NamedConfig[str, Mapping[str, JSON]]
    shape: tuple[int, ...]
    chunk_grid: str | NamedConfig[str, Mapping[str, JSON]]
    chunk_key_encoding: str | NamedConfig[str, Mapping[str, JSON]]
    fill_value: JSON
    codecs: tuple[str | NamedConfig[str, Mapping[str, JSON]], ...]
    attributes: NotRequired[Mapping[str, JSON]]
    storage_transformers: NotRequired[tuple[str | NamedConfig[str, Mapping[str, JSON]], ...]]
    dimension_names: NotRequired[tuple[str | None, ...]]


"""
The names of the fields of the array metadata document defined in the zarr V3 spec.
"""
ARRAY_METADATA_KEYS: Final[set[str]] = {
    "zarr_format",
    "node_type",
    "data_type",
    "shape",
    "chunk_grid",
    "chunk_key_encoding",
    "fill_value",
    "codecs",
    "attributes",
    "storage_transformers",
    "dimension_names",
}


@dataclass(frozen=True, kw_only=True)
class ArrayV3Metadata(Metadata):
    shape: tuple[int, ...]
    data_type: ZDType[TBaseDType, TBaseScalar]
    chunk_grid: ChunkGridMetadata
    chunk_key_encoding: ChunkKeyEncoding
    fill_value: Any
    codecs: tuple[Codec, ...]
    attributes: dict[str, Any] = field(default_factory=dict)
    dimension_names: tuple[str | None, ...] | None = None
    zarr_format: Literal[3] = field(default=3, init=False)
    node_type: Literal["array"] = field(default="array", init=False)
    storage_transformers: tuple[dict[str, JSON], ...]
    extra_fields: dict[str, AllowedExtraField]
    _chunk_local: ClassVar[bool] = False
    """Whether codec validation saw only one representative chunk (set on the instance
    by `__init__`), so that writes must check the chunks they touch."""
    _stored_document: ClassVar[ArrayDocument | None] = None
    """The stored document `from_dict` read this metadata from, if it had to repair it
    (set on the instance by `mark_repaired`): the store may still hold it."""

    def __init__(
        self,
        *,
        shape: Iterable[int],
        data_type: ZDType[TBaseDType, TBaseScalar],
        chunk_grid: dict[str, JSON] | ChunkGridMetadata | NamedConfig[str, Any],
        chunk_key_encoding: ChunkKeyEncodingLike,
        fill_value: object,
        codecs: Iterable[Codec | dict[str, JSON] | NamedConfig[str, Any] | str],
        attributes: dict[str, JSON] | None,
        dimension_names: DimensionNamesLike,
        storage_transformers: Iterable[dict[str, JSON]] | None = None,
        extra_fields: Mapping[str, AllowedExtraField] | None = None,
    ) -> None:
        """
        Because the class is a frozen dataclass, we set attributes using object.__setattr__
        """

        shape_parsed = parse_shapelike(shape)
        chunk_grid_parsed = parse_chunk_grid(chunk_grid)
        chunk_key_encoding_parsed = parse_chunk_key_encoding(chunk_key_encoding)
        dimension_names_parsed = parse_dimension_names(dimension_names)
        # Note: relying on a type method is numpy-specific
        fill_value_parsed = data_type.cast_scalar(fill_value)
        attributes_parsed = parse_attributes(attributes)
        codecs_parsed_partial = parse_codecs(codecs)
        storage_transformers_parsed = parse_storage_transformers(storage_transformers)
        extra_fields_parsed = parse_extra_fields(
            extra_fields, reserved_keys=ARRAY_METADATA_KEYS, node_type="array"
        )
        if len(shape_parsed) != chunk_grid_parsed.ndim:
            raise ValueError("`chunk_grid` and `shape` need to have the same number of dimensions.")
        # Codecs are evolved and validated against a *chunk* spec, exactly as
        # the codec pipeline does at run time; see evolve_and_validate_codecs.
        chunk_spec = ArraySpec(
            shape=representative_chunk_shape(chunk_grid_parsed),
            dtype=data_type,
            fill_value=fill_value_parsed,
            config=ArrayConfig.from_dict({}),  # TODO: config is not needed here.
            prototype=default_buffer_prototype(),  # TODO: prototype is not needed here.
        )
        codecs_parsed, chunk_local = _thread_codec_chain(
            codecs_parsed_partial,
            shape=shape_parsed,
            chunk_grid=chunk_grid_parsed,
            chunk_spec=chunk_spec,
        )
        validate_codecs(codecs_parsed_partial, data_type)

        if chunk_local:
            object.__setattr__(self, "_chunk_local", True)

        object.__setattr__(self, "shape", shape_parsed)
        object.__setattr__(self, "data_type", data_type)
        object.__setattr__(self, "chunk_grid", chunk_grid_parsed)
        object.__setattr__(self, "chunk_key_encoding", chunk_key_encoding_parsed)
        object.__setattr__(self, "codecs", codecs_parsed)
        object.__setattr__(self, "dimension_names", dimension_names_parsed)
        object.__setattr__(self, "fill_value", fill_value_parsed)
        object.__setattr__(self, "attributes", attributes_parsed)
        object.__setattr__(self, "storage_transformers", storage_transformers_parsed)
        object.__setattr__(self, "extra_fields", extra_fields_parsed)

        self._validate_metadata()

    def _validate_metadata(self) -> None:
        # shape/chunk_grid rank agreement is checked in __init__ before the
        # codecs are validated, so that a chunk spec of the right rank exists.
        if isinstance(self.chunk_grid, RectilinearChunkGridMetadata):
            validate_rectilinear_edges(self.chunk_grid.chunk_shapes, self.shape)
        if self.dimension_names is not None and len(self.shape) != len(self.dimension_names):
            raise ValueError(
                "`dimension_names` and `shape` need to have the same number of dimensions."
            )
        if self.fill_value is None:
            raise ValueError("`fill_value` is required.")
        # Codec validation happens in __init__ (evolve_and_validate_codecs),
        # threaded through the chunk spec; re-validating every codec against
        # the array-level shape here would wrongly reject chains in which an
        # earlier codec changes the chunk's shape or rank.

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> ZDType[TBaseDType, TBaseScalar]:
        return self.data_type

    # TODO: move these properties to the Array class.
    # They require knowledge of codecs (ShardingCodec) and don't belong on a metadata DTO.

    @property
    def sharding_codec(self) -> ShardingCodec | None:
        """The array's sharding codec, or None if the array is not sharded."""
        from zarr.codecs.sharding import ShardingCodec

        if len(self.codecs) == 1 and isinstance(self.codecs[0], ShardingCodec):
            return self.codecs[0]
        return None

    @property
    def chunks(self) -> tuple[int, ...]:
        if (sharding_codec := self.sharding_codec) is not None:
            # Inner chunks are always regular, whatever the shape of the outer
            # (shard) grid.
            return sharding_codec.chunk_shape
        if not isinstance(self.chunk_grid, RegularChunkGridMetadata):
            msg = (
                "The `chunks` attribute is only defined for arrays using regular chunk grids. "
                "This array has a rectilinear chunk grid. Use `read_chunk_sizes` for general access."
            )
            raise NotImplementedError(msg)
        return self.chunk_grid.chunk_shape

    @property
    def shards(self) -> tuple[int, ...] | None:
        if self.sharding_codec is not None:
            if not isinstance(self.chunk_grid, RegularChunkGridMetadata):
                msg = (
                    "The `shards` attribute is only defined for arrays using regular chunk grids. "
                    "This array has a rectilinear chunk grid. Use `write_chunk_sizes` for general access."
                )
                raise NotImplementedError(msg)
            return self.chunk_grid.chunk_shape
        return None

    @property
    def inner_codecs(self) -> tuple[Codec, ...]:
        if (sharding_codec := self.sharding_codec) is not None:
            return sharding_codec.codecs
        return self.codecs

    def encode_chunk_key(self, chunk_coords: tuple[int, ...]) -> str:
        return self.chunk_key_encoding.encode_chunk_key(chunk_coords)

    def to_buffer_dict(self, prototype: BufferPrototype) -> dict[str, Buffer]:
        check_storable(self)
        indent = config.get("json_indent")
        return {ZARR_JSON: json_to_buffer(self.to_dict(), prototype=prototype, indent=indent)}

    @classmethod
    def from_dict(cls, data: dict[str, JSON], *, path: str | None = None) -> Self:
        """Read a stored `zarr.json` array document. An invalid document that
        `zarr.core.metadata.repair` can read is read as repaired; a reading the user
        must act on warns, and a document the rectilinear chunks flag refuses raises,
        naming the array at `path`."""
        # The flag gates what the document declares, so it is checked before repairs.
        chunk_grid = data.get("chunk_grid")
        if isinstance(chunk_grid, Mapping) and chunk_grid.get("name") == "rectilinear":
            try:
                _check_rectilinear_chunks_enabled()
            except ValueError as e:
                if path is not None:
                    e.add_note(f"Array {path!r}: nothing was read.")
                raise
        repaired, readings = repair_array_document(data, 3)
        # a new dict, because we are modifying it
        _data = dict(repaired)

        # check that the zarr_format attribute is correct
        _ = parse_zarr_format(_data.pop("zarr_format"))
        # check that the node_type attribute is correct
        _ = parse_node_type_array(_data.pop("node_type"))

        data_type_json = _data.pop("data_type")
        if not check_dtype_spec_v3(data_type_json):
            raise ValueError(f"Invalid data_type: {data_type_json!r}")
        data_type = get_data_type_from_json(data_type_json, zarr_format=3)

        # check that the fill value is consistent with the data type
        try:
            fill = _data.pop("fill_value")
            fill_value_parsed = data_type.from_json_scalar(fill, zarr_format=3)
        except ValueError as e:
            raise TypeError(f"Invalid fill_value: {fill!r}") from e

        # check if there are extra keys
        allowed_extra_fields = parse_extra_fields(
            {k: v for k, v in _data.items() if k not in ARRAY_METADATA_KEYS},
            reserved_keys=ARRAY_METADATA_KEYS,
            node_type="array",
        )
        # TODO: replace this with a real type check!
        _data_typed = cast(ArrayMetadataJSON_V3, _data)

        metadata = cls(
            shape=_data_typed["shape"],
            chunk_grid=_data_typed["chunk_grid"],  # type: ignore[arg-type]
            chunk_key_encoding=_data_typed["chunk_key_encoding"],
            codecs=_data_typed["codecs"],
            # Attribute values are arbitrary JSON, so they have no field-specific
            # schema to validate. `__init__` checks the outer dict via `parse_attributes`.
            attributes=_data_typed.get("attributes", {}),  # type: ignore[arg-type]
            dimension_names=_data_typed.get("dimension_names", None),
            fill_value=fill_value_parsed,
            data_type=data_type,
            extra_fields=allowed_extra_fields,
            storage_transformers=_data_typed.get("storage_transformers", ()),  # type: ignore[arg-type]
        )
        return mark_repaired(metadata, data, readings, path)

    def to_dict(self) -> dict[str, JSON]:
        out_dict = super().to_dict()
        extra_fields = out_dict.pop("extra_fields")
        out_dict = out_dict | extra_fields  # type: ignore[operator]

        # The chunk grid documents are TypedDicts, which mypy treats as
        # `Mapping[str, object]` rather than as a JSON mapping.
        out_dict["chunk_grid"] = cast("JSON", self.chunk_grid.to_dict())

        out_dict["fill_value"] = self.data_type.to_json_scalar(
            self.fill_value, zarr_format=self.zarr_format
        )
        if not isinstance(out_dict, dict):
            raise TypeError(f"Expected dict. Got {type(out_dict)}.")

        # if `dimension_names` is `None`, we do not include it in
        # the metadata document
        if out_dict["dimension_names"] is None:
            out_dict.pop("dimension_names")

        # TODO: replace the `to_dict` / `from_dict` on the `Metadata`` class with
        # to_json, from_json, and have ZDType inherit from `Metadata`
        # until then, we have this hack here, which relies on the fact that to_dict will pass through
        # any non-`Metadata` fields as-is.
        dtype_meta = out_dict["data_type"]
        if isinstance(dtype_meta, ZDType):
            out_dict["data_type"] = dtype_meta.to_json(zarr_format=3)  # type: ignore[unreachable]
        return out_dict

    def __eq__(self, other: object) -> bool:
        # The default dataclass __eq__ compares fields directly, which is wrong for a NaN
        # fill_value: NaN != NaN under IEEE 754. Comparing the JSON-serialized form instead
        # treats matching NaN (and inf) fill values as equal. See issue #2929.
        if not isinstance(other, ArrayV3Metadata):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        # Hash the JSON-serialized form to stay consistent with __eq__: equal metadata
        # must hash equally, which a field-based hash violates for a NaN fill_value.
        return hash(json.dumps(self.to_dict(), sort_keys=True))

    def update_shape(self, shape: tuple[int, ...]) -> Self:
        chunk_grid = self.chunk_grid
        if isinstance(chunk_grid, RectilinearChunkGridMetadata):
            chunk_grid = chunk_grid.update_shape(self.shape, shape)
        return replace(self, shape=shape, chunk_grid=chunk_grid)

    def update_attributes(self, attributes: dict[str, JSON]) -> Self:
        return replace(self, attributes=attributes)
