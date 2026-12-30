"""The types of the v3 chunk grids.

For each chunk grid: the value and `Literal` type of its name, its configuration and
object forms, and the JSON forms its declaration may take.

The module holds types only and imports no definition. Each chunk grid's submodule of
`zarr_metadata.v3.chunk_grid` re-exports its names, and holds the chunk grid's
definition and rules.
"""

from typing import Annotated, Final, Literal, NotRequired

from annotated_types import Ge, MinLen
from typing_extensions import TypedDict

# regular: https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#regular-grids

REGULAR_CHUNK_GRID_NAME: Final = "regular"
"""The value of the `name` member of the regular chunk grid, `"regular"`."""

RegularChunkGridName = Literal["regular"]
"""Literal type of the `name` member of the regular chunk grid."""


class RegularChunkGridConfiguration(TypedDict, closed=True):
    """Configuration for the regular chunk grid, where every chunk has the same shape.

    Every chunk length is at least 1, even along a dimension of length 0: "Chunk sizes
    must be greater than zero"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-grids/regular-grid/index.rst#L40).
    The core spec states the rule only for dimensions of non-zero length: "The chunk
    shape elements are non-zero when the corresponding dimensions of the arrays have
    non-zero length"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L284-L285).
    """

    chunk_shape: tuple[Annotated[int, Ge(1)], ...]
    """The length of every chunk along each dimension of the array.

    One entry per dimension, each at least 1.
    """


class RegularChunkGridObject(TypedDict, closed=True):
    """A regular chunk grid declaration in object form."""

    name: RegularChunkGridName
    """The chunk grid's name, `"regular"`."""
    configuration: RegularChunkGridConfiguration
    """The chunk grid's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this chunk grid must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a chunk grid
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


RegularChunkGridMetadata = RegularChunkGridObject
"""Every permitted form of a regular chunk grid declaration.

The alias is `RegularChunkGridObject` alone. The spec requires the object form: "must be
an object with the names name and configuration"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L528-L537).
The bare name is not valid, because `chunk_shape` is required and has no default. A bare
name is permitted only when no configuration is required
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
"""


# rectilinear: https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md

RECTILINEAR_CHUNK_GRID_NAME: Final = "rectilinear"
"""The value of the `name` member of the rectilinear chunk grid, `"rectilinear"`."""

RectilinearChunkGridName = Literal["rectilinear"]
"""Literal type of the `name` member of the rectilinear chunk grid."""

_Positive = Annotated[int, Ge(1)]

RectilinearDimSpec = (
    _Positive | Annotated[tuple[_Positive | tuple[_Positive, _Positive], ...], MinLen(1)]
)
"""The chunk lengths along one dimension of a rectilinear chunk grid.

Either a bare integer or a non-empty tuple. A bare integer is a chunk length repeated
until it covers the dimension. Each entry of a tuple is a chunk length or a `[length,
count]` pair. A pair stands for `count` consecutive chunks of that length. Every length
and count is at least 1.

The tuple is never empty, even for a dimension of length 0: "as a non-empty array", and
"For an axis of length 0, the array form still requires at least one edge length"
(https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md?plain=1#L89-L95).
A dimension of length 0 has no chunks only when it is written as a bare integer.
"""


class RectilinearChunkGridConfiguration(TypedDict, closed=True):
    """Configuration for the rectilinear chunk grid."""

    kind: Literal["inline"]
    """The encoding of `chunk_shapes`.

    `"inline"` is the only kind the spec defines.
    """
    chunk_shapes: tuple[RectilinearDimSpec, ...]
    """The chunk lengths along each dimension of the array, one entry per dimension.

    `RectilinearDimSpec` describes an entry. The chunks that a tuple entry lists must
    together cover the dimension's length.
    """


class RectilinearChunkGridObject(TypedDict, closed=True):
    """A rectilinear chunk grid declaration in object form."""

    name: RectilinearChunkGridName
    """The chunk grid's name, `"rectilinear"`."""
    configuration: RectilinearChunkGridConfiguration
    """The chunk grid's parameters."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this chunk grid must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a chunk grid
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


RectilinearChunkGridMetadata = RectilinearChunkGridObject
"""Every permitted form of a rectilinear chunk grid declaration.

The alias is `RectilinearChunkGridObject` alone. The bare name is not valid, because
`kind` and `chunk_shapes` are required
(https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md#L59-L62).
A bare name is permitted only when no configuration is required
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1562-L1564).
"""


__all__ = [
    "RECTILINEAR_CHUNK_GRID_NAME",
    "REGULAR_CHUNK_GRID_NAME",
    "RectilinearChunkGridConfiguration",
    "RectilinearChunkGridMetadata",
    "RectilinearChunkGridName",
    "RectilinearChunkGridObject",
    "RectilinearDimSpec",
    "RegularChunkGridConfiguration",
    "RegularChunkGridMetadata",
    "RegularChunkGridName",
    "RegularChunkGridObject",
]
