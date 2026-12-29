"""Zarr v3 chunk grid metadata types.

Each chunk grid has its own submodule:

- `regular`, from the core v3 spec
- `rectilinear`, from zarr-extensions

Import a grid's names from its submodule or from this package. For a grid `<X>`
they are:

- `<X>_CHUNK_GRID` is the definition.
- `<X>_CHUNK_GRID_NAME` and `<X>ChunkGridName` are the grid's name and its literal
  type.
- `<X>ChunkGridConfiguration` is the type of the `configuration` member.
- `<X>ChunkGridObject` is the type of the object form, with `name` and
  `configuration` members.
- `<X>ChunkGridMetadata` is the type of every JSON form the spec permits. For both
  grids that is the object form only.

`rectilinear` also exports `RectilinearDimSpec`, `canonical_dim_spec` and
`canonical_chunk_shapes`.

See https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-grids
"""

from zarr_metadata.v3.chunk_grid.rectilinear import (
    RECTILINEAR_CHUNK_GRID,
    RECTILINEAR_CHUNK_GRID_NAME,
    RectilinearChunkGridConfiguration,
    RectilinearChunkGridMetadata,
    RectilinearChunkGridName,
    RectilinearChunkGridObject,
    RectilinearDimSpec,
    canonical_chunk_shapes,
    canonical_dim_spec,
)
from zarr_metadata.v3.chunk_grid.regular import (
    REGULAR_CHUNK_GRID,
    REGULAR_CHUNK_GRID_NAME,
    RegularChunkGridConfiguration,
    RegularChunkGridMetadata,
    RegularChunkGridName,
    RegularChunkGridObject,
)

__all__ = [
    "RECTILINEAR_CHUNK_GRID",
    "RECTILINEAR_CHUNK_GRID_NAME",
    "REGULAR_CHUNK_GRID",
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
    "canonical_chunk_shapes",
    "canonical_dim_spec",
]
