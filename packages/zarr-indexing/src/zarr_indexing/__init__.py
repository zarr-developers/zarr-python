"""Composable, lazy coordinate transforms for zarr array indexing.

This package implements TensorStore-inspired index transforms. The core idea:
every indexing operation (slicing, fancy indexing, etc.) produces a coordinate
mapping from user space to storage space. These mappings compose lazily — no
I/O until you explicitly read or write.

Key types:

- `IndexDomain` — a rectangular region of integer coordinates
- `IndexTransform` — maps input coordinates to storage coordinates
- `ConstantMap`, `DimensionMap`, `ArrayMap` — the three ways a single
  output dimension can depend on the input (see `output_map.py`)
- `IndexTransform.compose` — chain two transforms into one

`LazyArray` wraps a system-memory/basic-indexing source and gives it deferred
indexing through `view[...]`, yielding its reads as `Partition`s. Other
backends use an explicit `Reader` adapter.

`iter_values`, `iter_filled` and `read_stacked` read many views at once, loading each
chunk they share once; `iter_by_chunk` orders views so that neighbors share chunks.

`plan_chunks` projects a transform through a caller-selected chunk grid without
coupling the result to a storage backend or scheduler; `ChunkPlan.partition`
exposes the plan's factored, columnar form as a `GridPartition` of
`StridedSet`, `IndexedSet` and `JointSet` tables. Consumers starting from a
NumPy-style selection translate it with `zarr_indexing.boundary`. The
`DimensionGridLike` Protocol describes the narrow grid surface chunk resolution
consumes without importing zarr.
"""

from importlib.metadata import version

from zarr_indexing.chunk_resolution import (
    ChunkCoverage,
    ChunkPlan,
    ChunkProjection,
    GridPartition,
    IndexedSet,
    JointSet,
    StridedSet,
    plan_chunks,
)
from zarr_indexing.domain import IndexDomain
from zarr_indexing.eager import EagerArrayAdapter
from zarr_indexing.errors import BoundsCheckError, VindexInvalidSelectionError
from zarr_indexing.grid import (
    ChunkGrid,
    ChunkSpec,
    DimensionGrid,
    DimensionGridLike,
    EdgeDimensionGrid,
    FixedDimension,
    VaryingDimension,
    dimension_grids_from_chunks,
)
from zarr_indexing.iteration import (
    Selection,
    SelectionPlan,
    iter_by_chunk,
    iter_filled,
    iter_values,
    plan_selection,
    read_stacked,
    select_together,
)
from zarr_indexing.json import (
    IndexDomainJSON,
    IndexTransformJSON,
    OutputIndexMapJSON,
)
from zarr_indexing.lazy_array import LazyArray, Partition
from zarr_indexing.messages import NdselError, normalize_ndsel, parse_ndsel
from zarr_indexing.output_map import (
    ArrayMap,
    ConstantMap,
    DimensionMap,
    OutputIndexMap,
    output_index_map_from_json,
)
from zarr_indexing.reader import (
    BasicReader,
    NumPyReader,
    ReadContext,
    Reader,
    UnitStepReader,
    basic_reader,
    numpy_reader,
    unit_step_reader,
)
from zarr_indexing.transform import (
    IndexTransform,
)

__version__ = version("zarr-indexing")

__all__ = [
    "ArrayMap",
    "BasicReader",
    "BoundsCheckError",
    "ChunkCoverage",
    "ChunkGrid",
    "ChunkPlan",
    "ChunkProjection",
    "ChunkSpec",
    "ConstantMap",
    "DimensionGrid",
    "DimensionGridLike",
    "DimensionMap",
    "EagerArrayAdapter",
    "EdgeDimensionGrid",
    "FixedDimension",
    "GridPartition",
    "IndexDomain",
    "IndexDomainJSON",
    "IndexTransform",
    "IndexTransformJSON",
    "IndexedSet",
    "JointSet",
    "LazyArray",
    "NdselError",
    "NumPyReader",
    "OutputIndexMap",
    "OutputIndexMapJSON",
    "Partition",
    "ReadContext",
    "Reader",
    "Selection",
    "SelectionPlan",
    "StridedSet",
    "UnitStepReader",
    "VaryingDimension",
    "VindexInvalidSelectionError",
    "__version__",
    "basic_reader",
    "dimension_grids_from_chunks",
    "iter_by_chunk",
    "iter_filled",
    "iter_values",
    "normalize_ndsel",
    "numpy_reader",
    "output_index_map_from_json",
    "parse_ndsel",
    "plan_chunks",
    "plan_selection",
    "read_stacked",
    "select_together",
    "unit_step_reader",
]
