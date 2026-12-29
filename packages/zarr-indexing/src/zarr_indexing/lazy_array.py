"""`LazyArray` — TensorStore-style lazy indexing over array-like sources.

`LazyArray` wraps a source with `shape`, `dtype`, and basic integer/slice
`__getitem__`, whose reads can be lowered through NumPy system memory. It adds
indexing operations that build up an
[`IndexTransform`](transform.md) instead of reading data:

```python
view = LazyArray(source)[10:50, ::2].oindex[[3, 1, 1], :]
view.shape          # known without touching the data
values = view.result()
```

Selection construction does not read source values: `result()`, `__array__`,
and scalar conversions perform reads. Source tokenization is delegated to
Dask and may inspect source values. Indexing operations inspect
selection metadata and may copy or process supplied index arrays. Composition
does not accumulate wrapper layers: a view of a view is still a single transform
and retains its reader.

Parts
-----
A `LazyArray` carries a **partitioning** of the array it wraps: a grid of boxes
that a read is broken into. `parts()` walks those boxes as they fall through the
view, yielding a [`Partition`](#zarr_indexing.lazy_array.Partition) per box. Its
paired projection describes the chunk-local read and where its cells land in the
request; `view` carries that partition's transform. `result()` allocates one
fresh output buffer, then reads each partition once through the selected reader
into the final buffer or an owned temporary for fancy placement.

The part view's transform directly addresses its raw wrapped array. The paired
projection deliberately retains the chunk-local frame. Parent materialization
passes both in `ReadContext`. Every view retains the source's partitioning and
plans its own reads, including views obtained from partitions. Calling
`part.view.result()` therefore supplies the reader with the selected chunk's
projection as well. Output placement is relative to the view being executed.

The partitioning is discovered from the wrapped array at construction — first
`read_chunk_sizes` (zarr's clipped per-axis sizes, sharding-aware), then
`chunks`, read as per-axis sizes if its entries are sequences and as a uniform
box shape if they are integers. Those attribute names belong to the wrapped
array; this API refers only to parts. An array that advertises neither gets a
single whole-array part, and resolving it reads the whole view through its
selected reader in one pass.

`with_parts` replaces the partitioning without touching the data or the view:

```python
view.with_parts((64, 64))       # uniform boxes, tail clipped
view.with_parts_per_axis(((3, 3, 1),))   # explicit per-axis sizes
view.unpartitioned()           # one whole-array part; resolve in one shot
```

Repartitioning changes how the read is divided, not what `result()` returns.
Parts that do not align with the source's own boxes are permitted and can be
useful for controlling per-read sizes or batching small reads. They can change
I/O costs; the intended selected values remain the same for an unchanged source
and a conforming reader. The full result buffer is still allocated.

Readers
-------
Every wrapper carries a reader that owns the backend-specific request. The
transform answers **which values?** and is independent of the backend; the
reader answers **how does this backend obtain them?** and must preserve the
complete transform exactly. Readers do not define indexing semantics,
partitioning, scheduling, or result ownership. The conservative
`LazyArray(source)` uses `basic_reader`, which needs only basic slicing.
`LazyArray.from_numpy(array)` explicitly opts into `numpy_reader` for direct
NumPy indexing. `with_reader()` replaces the reader without reading or changing
the view metadata. The reader object is shared by all derived views and their
parts. Consumers may materialize part views concurrently; `LazyArray` does not
serialize calls, so a stateful reader must synchronize its own mutable state.

The built-in readers lower through NumPy system memory using NumPy conversion
of source slices. Device arrays that refuse implicit conversion need a custom
reader that explicitly transfers values into the output buffer.

Boxes and queries
-----------------
`is_box` reports whether the current transform contains only constant and affine
output maps. An index-array gather commonly produces a query, but singleton
indices and later selections can remove its index-array maps and make it a box.
`bounding_box()` gives a coordinate hull, and `strides()` gives stride magnitudes
for a box. These describe storage coordinates, not the full result layout or
traversal order. A query can fill its hull, and a singleton box can fill its hull
even when its recorded stride exceeds one.

Relative keys, absolute domain
------------------------------
**The type of a key decides whether it is relative or absolute.** NumPy keys
(slices, integers, `...`, `None`, index arrays, masks) are positions relative to
the current view. An `IndexDomain` key names absolute coordinates of the view's
domain, and an `IndexTransform` key composes onto the view. No key type has two
readings, and whichever key produced a view, `view.transform.domain` is
absolute. See the guide section "The key's type picks the frame".

Selections with NumPy keys are **positional, NumPy-style**: index 0 is the first
element of the current view, `-1` is the last, boolean masks must match the
view's shape, integer coordinates are bounds-checked, and slices are clipped
to the view's extent.

The dialect governs how a *key* is read, not what a view remembers. A derived
view keeps its **literal domain**, as a TensorStore view does: `a[10:20]` has
domain `[10, 20)` and `a[10:20][2:5]` has domain `[12, 15)`, while `a[10:20][0]`
still names the first element because positional keys are normalized against
the domain's origin. The literal frame is reachable through `view.transform`,
and directly through the two literal keys: an `IndexDomain` restricts the view
to those coordinates, and an `IndexTransform` composes onto it. Dimensions with
labels, read by `from_zarr` or given by `with_dim_names`, match a labeled
`IndexDomain` key by name, and `select_by_name` takes a region by name. A reversed view
carries a negative origin, as in TensorStore, because a reversing map traverses
the source frame backwards. The current main Zarr `Array` does not expose this
wrapper as an `Array.lazy` attribute; use `LazyArray(array)` explicitly.

Scalar integers drop axes. Non-boolean objects implementing `SupportsIndex`
are accepted as scalar indices and in slice bounds; `__int__` alone is not enough.
For orthogonal and vectorized modes this wrapper applies scalar indices first,
then the remaining advanced selection. Orthogonal indices form an outer product.
Vectorized indexing accepts coordinate arrays or a shape-matching boolean mask.
An ellipsis can retain unindexed axes (`[..., i, j]`), but explicit slice entries
in vectorized selections are currently rejected. Scalar-first processing can
also differ from NumPy's advanced-axis placement: for shape `(2, 3, 4)`,
`lazy.vindex[0, ..., [1, 2]]` has shape `(3, 2)`, whereas NumPy's same selection
has shape `(2, 3)`. These modes do not implement every NumPy indexing form.

Materializing on fallback
-------------------------
`LazyArray` implements `__array__` but deliberately implements neither
`__array_ufunc__` nor `__array_function__`. Many NumPy operations therefore materialize through `__array__` and work on
the resulting array: `numpy.sum(view)`,
`numpy.add(view, 1)` and `numpy.stack([view, view])` all do, and so does
`numpy.ones(view.shape) + view`, where the ndarray on the left dispatches.
Metadata queries such as `numpy.shape(view)` and `numpy.ndim(view)` can use the
exposed attributes without materializing; other unsupported operations may fail.

Python's arithmetic *operators* do not: `view + 1` raises `TypeError`, because
the wrapper defines no arithmetic dunders and an `int` has nothing to dispatch
to. Both facts follow from the same intent — laziness here applies to indexing,
not to building a deferred compute graph — and a `LazyArray` is not a drop-in
for arithmetic on a large array either way. Use `[...]` to narrow the view
first, or pass `EagerArrayAdapter(view)` to `dask.array.from_array` so that
Dask owns the compute graph.

Ownership
---------
`result()` always allocates fresh system memory before reading through the
selected reader. A `numpy.ma` source keeps its mask by receiving a masked
output buffer; other source-specific array types do not survive materializing.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, SupportsIndex, cast

import numpy as np

from zarr_indexing._labels import Labels, match_dimensions
from zarr_indexing._selector import is_bool_scalar
from zarr_indexing.boundary import (
    SelectionMode,
    normalize_positional_selection,
    split_scalar_axes,
)
from zarr_indexing.chunk_resolution import (
    ChunkProjection,
    plan_chunks,
)
from zarr_indexing.domain import IndexDomain
from zarr_indexing.errors import BoundsCheckError
from zarr_indexing.grid import DimensionGrid, FixedDimension, dimension_grids_from_chunks
from zarr_indexing.output_map import ArrayMap, ConstantMap, DimensionMap
from zarr_indexing.reader import (
    ReadContext,
    Reader,
    basic_reader,
    numpy_reader,
)
from zarr_indexing.transform import (
    IndexTransform,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import numpy.typing as npt

    SelectFn = Callable[[Any, SelectionMode], "LazyArray"]

__all__ = ["LazyArray", "Partition"]


def _invoke_reader(
    reader: Reader,
    source: Any,
    context: ReadContext,
    out: np.ndarray[Any, Any],
) -> None:
    """Invoke a reader and enforce its in-place return contract."""
    returned = reader.read_into(source, context, out)
    if returned is not None:
        raise TypeError(f"reader.read_into must return None, got {type(returned).__name__}")


def _is_correlated(transform: IndexTransform) -> bool:
    """True when the transform gathers a list of points rather than an outer product."""
    return transform.index_array_structure == "general"


class ArrayLike(Protocol):
    """The surface `LazyArray` needs from the array it wraps."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> Any: ...
    # Positional-only, because sources name this parameter differently: Zarr's
    # arrays call it `selection`.
    def __getitem__(self, key: Any, /) -> Any: ...


class ZarrArrayLike(ArrayLike, Protocol):
    """The surface `LazyArray.from_zarr` needs from a Zarr array."""

    @property
    def metadata(self) -> Any: ...


# --------------------------------------------------------------------------- #
# Partition discovery
# --------------------------------------------------------------------------- #


def _read_source_attribute(array: Any, name: str) -> Any:
    """Read a partition-describing attribute, treating any failure as "absent".

    Discovery inspects an object we did not write. A missing attribute is the
    common case, but zarr raises an `AttributeError` subclass from
    `read_chunk_sizes` on a lazy view, and other backends compute the attribute
    lazily and may fail for their own reasons. Any failure here means "this
    array does not advertise a partitioning", never a hard error.
    """
    try:
        return getattr(array, name, None)
    # Guarded properties (e.g. zarr's LazyViewError) and broken foreign
    # attributes may raise anything; discovery must degrade to None.
    except Exception:
        return None


def _discover_parts(array: Any, shape: tuple[int, ...]) -> tuple[DimensionGrid, ...] | None:
    """Resolve the partitioning advertised by `array`, or None for one whole part.

    Discovery parses external input: an attribute that does not describe a
    partitioning of `shape` means "this object does not advertise one I
    understand", and the array is treated as unpartitioned rather than rejected.
    With a compatible reader, resolving the view without partitioning preserves
    its values, though it may require larger reads. `with_parts` is a public API
    and validates strictly.
    """
    declared = _read_source_attribute(array, "read_chunk_sizes")
    if declared is None:
        declared = _read_source_attribute(array, "chunks")
    if declared is None:
        return None
    try:
        return dimension_grids_from_chunks(declared, shape)
    except (ValueError, TypeError):
        return None


def _discover_write_grid(array: Any, shape: tuple[int, ...]) -> tuple[DimensionGrid, ...] | None:
    """Resolve the grid `array` commits writes in, or None for one whole cell.

    The write grid can be coarser than the read grid: a sharded zarr array
    decodes inner chunks but replaces whole shards, so `write_chunk_sizes` is
    consulted before `chunks`. As with read discovery, anything unusable
    means "no advertised grid" rather than an error.
    """
    declared = _read_source_attribute(array, "write_chunk_sizes")
    if declared is None:
        declared = _read_source_attribute(array, "chunks")
    if declared is None:
        return None
    try:
        return dimension_grids_from_chunks(declared, shape)
    except (ValueError, TypeError):
        return None


def _whole_array_grids(shape: tuple[int, ...]) -> tuple[DimensionGrid, ...]:
    """A partitioning with a single part covering the whole array."""
    return tuple(FixedDimension(size=extent, extent=extent) for extent in shape)


# --------------------------------------------------------------------------- #
# The lowering engine
# --------------------------------------------------------------------------- #


def _pure_translation(transform: IndexTransform) -> tuple[int, ...] | None:
    """The per-axis shift when `transform` only translates its zero-origin domain, else None."""
    if transform.output_rank != transform.input_rank or any(
        transform.domain.inclusive_min[i] != 0 for i in range(transform.input_rank)
    ):
        return None
    shift: list[int] = []
    for axis, m in enumerate(transform.output):
        if not (isinstance(m, DimensionMap) and m.input_dimension == axis and m.stride == 1):
            return None
        shift.append(m.offset)
    return tuple(shift)


def _is_identity_transform(transform: IndexTransform, shape: tuple[int, ...]) -> bool:
    """True when `transform` maps every coordinate of `shape` to itself.

    Structural rather than an `==` against `IndexTransform.from_shape`: an
    `ArrayMap` holds an ndarray, so equality on two transforms that both carry
    one would try to take the truth value of an array.
    """
    domain = transform.domain
    if domain.inclusive_min != (0,) * len(shape) or domain.exclusive_max != shape:
        return False
    if len(transform.output) != len(shape):
        return False
    return all(
        isinstance(m, DimensionMap) and m.input_dimension == i and m.offset == 0 and m.stride == 1
        for i, m in enumerate(transform.output)
    )


# --------------------------------------------------------------------------- #
# Partitions
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True, eq=False)
class _PartOwner:
    """Opaque identity shared only by one view and the parts it prepared."""


def _partition_out_selection(
    cell_transform: IndexTransform,
) -> tuple[Any, ...]:
    """Lower ``cell_transform`` to NumPy selectors on the request buffer."""
    domain = cell_transform.domain
    # A compact cell transform may permute a slice axis and a gather axis.
    # NumPy's mixed basic/advanced selectors would place the gathered block
    # differently from the synthetic domain; broadcast coordinate selectors
    # retain that domain's axis order for scatter.
    dependencies = [
        m.input_dimension if isinstance(m, DimensionMap) else m.dependent_axis
        for m in cell_transform.output
        if not isinstance(m, ConstantMap)
    ]
    permuted = all(d is not None for d in dependencies) and dependencies != sorted(
        d for d in dependencies if d is not None
    )
    if _is_correlated(cell_transform) or permuted:
        correlated_selectors: list[np.ndarray[Any, np.dtype[np.intp]]] = []
        for output_map in cell_transform.output:
            if isinstance(output_map, ConstantMap):
                coordinates = np.full((1,) * domain.ndim, output_map.offset, dtype=np.intp)
            elif isinstance(output_map, DimensionMap):
                input_dimension = output_map.input_dimension
                axis = np.arange(
                    domain.inclusive_min[input_dimension],
                    domain.exclusive_max[input_dimension],
                    dtype=np.intp,
                )
                shape = (
                    (1,) * input_dimension
                    + (axis.size,)
                    + ((1,) * (domain.ndim - input_dimension - 1))
                )
                coordinates = output_map.offset + output_map.stride * axis.reshape(shape)
            else:
                coordinates = output_map.offset + output_map.stride * output_map.index_array
            correlated_selectors.append(np.asarray(coordinates, dtype=np.intp))
        return tuple(correlated_selectors)

    selectors: list[int | slice | np.ndarray[Any, np.dtype[np.intp]]] = []
    n_array_maps = sum(isinstance(output_map, ArrayMap) for output_map in cell_transform.output)
    for output_map in cell_transform.output:
        if isinstance(output_map, ConstantMap):
            selectors.append(output_map.offset)
        elif isinstance(output_map, DimensionMap):
            input_dimension = output_map.input_dimension
            lo = domain.inclusive_min[input_dimension]
            hi = domain.exclusive_max[input_dimension]
            selectors.append(
                slice(
                    output_map.offset + output_map.stride * lo,
                    output_map.offset + output_map.stride * hi,
                    output_map.stride,
                )
            )
        else:
            selectors.append(
                (output_map.offset + output_map.stride * output_map.index_array.ravel()).astype(
                    np.intp
                )
            )
    if n_array_maps > 1:
        axes = [
            np.asarray([selector], dtype=np.intp)
            if isinstance(selector, int)
            else (
                np.arange(selector.start, selector.stop, selector.step, dtype=np.intp)
                if isinstance(selector, slice)
                else selector
            )
            for selector in selectors
        ]
        return np.ix_(*axes)
    return tuple(selectors)


def _out_selection_cell_count(selection: tuple[Any, ...], out_shape: tuple[int, ...]) -> int:
    """How many cells of an array of shape `out_shape` a `Partition.out_selection` writes.

    Counted from the selectors' own shapes, so nothing is read and no index
    array is materialized. The selectors are slices and integer arrays: the
    slices contribute their lengths, and the arrays broadcast against each other
    exactly as NumPy's advanced indexing broadcasts them, whether they arrive as
    an open mesh (`numpy.ix_`) or as parallel coordinates (`unravel_index`).
    """
    total = 1
    array_shapes: list[tuple[int, ...]] = []
    if len(selection) != len(out_shape):
        raise AssertionError(
            f"a partition addressed {len(selection)} of the view's {len(out_shape)} "
            "dimensions; this is a bug in zarr-indexing's partition walk"
        )
    for selector, extent in zip(selection, out_shape, strict=True):
        if isinstance(selector, slice):
            start: Any = selector.start
            stop: Any = selector.stop
            step: Any = selector.step
            if step is None and start is not None and stop is not None and 0 <= start <= stop:
                # The shape a partition walk actually produces: a concrete,
                # forward, in-bounds interval. Sized directly, so the common
                # path allocates neither a tuple nor a range.
                total *= int(stop) - int(start)
            else:
                total *= len(range(*selector.indices(extent)))
        else:
            array_shapes.append(tuple(int(s) for s in np.shape(selector)))
    if len(array_shapes) > 0:
        total *= math.prod(np.broadcast_shapes(*array_shapes))
    return total


@dataclass(frozen=True, kw_only=True)
class Partition:
    """One box of a `LazyArray`'s partitioning, as it falls through the view.

    Yielded by [`LazyArray.parts`][zarr_indexing.lazy_array.LazyArray.parts].
    The parts of a view tile it exactly and disjointly: assembling every
    `part.view.result()` at its `out_selection` reproduces the whole view's
    `result()`. Each view plans its reads using the retained source grid. Parts can be
    resolved concurrently when the source and reader permit it.
    Derived parts retain the same reader object; a shared stateful reader owns
    synchronization for concurrent calls.

    A consumer that needs the plan before materialization can prepare it once
    and reuse the same part records for both scheduling and assembly. The frozen
    records do not snapshot the mutable source or reader:

    ```python
    parts = tuple(view.parts())
    schedule(part.base_coords for part in parts)
    values = view.result(parts=parts)
    ```

    Prepared parts are owned by the exact view that created them and must tile
    it completely. Passing parts from another view, even an equivalent one, is
    rejected without reading; omitting a part is likewise rejected rather than
    returning a partly initialized result.

    Attributes
    ----------
    projection
        The source-independent description of this part. Its paired
        `chunk_transform` and `cell_transform` share one compact synthetic
        domain, mapping each selected cell to chunk-local storage coordinates
        and to positions in this view's zero-origin result buffer respectively.
        (The planner's own projections place cells in the request's literal
        domain; `parts()` re-bases them.) This is the authoritative placement
        model; `base_coords` and `is_complete` are conveniences derived from it.
    base_coords
        Which box of the base partitioning this is, one coordinate per dimension
        of the wrapped array.
    box
        The box itself, in the global storage coordinates of the wrapped
        array: one `[inclusive_min, exclusive_max)` interval per dimension. It
        describes the whole partition cell, while `view.bounding_box()` is the
        global hull of only the selected values in that cell. For a nested or
        repartitioned view this box may be narrower than
        `projection.chunk_domain`.
    view
        A `LazyArray` covering exactly the cells of the view that live in this
        box. Its transform directly addresses its raw wrapped `array`; only the
        projection's `chunk_transform` is chunk-local. A box part keeps the
        request's literal coordinates, so its domain is a sub-domain of the
        parent view's; a part placed by index arrays has a fresh zero-origin
        domain, and `out_selection` is the placement in both cases. The view
        retains the source grid and reader and can be read or indexed like any
        other view. A part dimension has the label of the parent dimension it
        is a subset of, and no label when it flattens several. A part
        placed by index arrays has its own coordinates and can order its dimensions
        differently, so an `IndexDomain` key for the parent view need not select the
        same cells on it. Named `view` rather than
        `array` because `LazyArray.array` is the opposite thing — the raw
        wrapped source — and the two sat next to each other meaning inverses.
    out_selection
        Where `view.result()` belongs in an array of the whole view's shape — a
        NumPy index tuple with one entry per dimension of the view, usable
        directly as `out[part.out_selection] = ...`.
    is_complete
        Whether the view covers the whole box. Useful to a writer deciding
        whether coverage is complete; it does not by itself establish buffer order,
        storage-unit alignment, or concurrent-write safety. Fancy projections
        report `False` because their coverage is deliberately `unknown` until
        duplicate-aware proof is added.

    Examples
    --------
    Assembling every part's result at its `out_selection` reproduces the view:

    >>> import numpy as np
    >>> source = np.arange(12).reshape(3, 4)
    >>> view = LazyArray.from_numpy(source).with_parts((2, 2))
    >>> out = np.empty(view.shape, dtype=view.dtype)
    >>> for part in view.parts():
    ...     out[part.out_selection] = part.view.result()
    >>> bool((out == source).all())
    True
    """

    projection: ChunkProjection
    box: tuple[tuple[int, int], ...]
    view: LazyArray
    out_selection: tuple[Any, ...]
    _owner: _PartOwner | None = field(default=None, repr=False, compare=False)

    @property
    def base_coords(self) -> tuple[int, ...]:
        """Coordinates of this partition in the selected base grid."""
        return self.projection.chunk_coords

    @property
    def is_complete(self) -> bool:
        """Whether the projection proves it covers the entire selected cell."""
        return self.projection.coverage == "full"


def _validate_prepared_parts(parts: Sequence[Partition], out_shape: tuple[int, ...]) -> None:
    """Require `parts` to address every output cell exactly once.

    Prepared parts are caller-supplied input, so a plan that does not tile the
    view is a `ValueError`, not an assertion about this library's own walk.
    """
    coverage = np.zeros(out_shape, dtype=np.bool_)
    addressed = 0
    try:
        for part in parts:
            # Name a rank mismatch explicitly instead of letting NumPy treat
            # omitted selectors as implicit full slices.
            addressed += _out_selection_cell_count(part.out_selection, out_shape)
            if all(isinstance(selector, slice) for selector in part.out_selection):
                # The common box part: plain assignment, no pointwise walk.
                coverage[part.out_selection] = True
            else:
                # `logical_or.at` applies duplicate advanced coordinates one by
                # one instead of buffering them as ordinary advanced indexing
                # would.
                np.logical_or.at(coverage, part.out_selection, True)
    except (AssertionError, IndexError, TypeError, ValueError) as error:
        raise ValueError("prepared parts do not tile the view exactly") from error
    if addressed != math.prod(out_shape) or not np.all(coverage):
        raise ValueError("prepared parts do not tile the view exactly")


# --------------------------------------------------------------------------- #
# The wrapper
# --------------------------------------------------------------------------- #


class LazyArray:
    """A lazily-indexable view over a system-memory/basic-indexing source.

    Wrapping neither copies nor reads the wrapped array at construction time.
    Indexing composes an `IndexTransform` and returns another
    `LazyArray`; `result()` materializes.

    Selections use the **positional NumPy dialect** and reads are broken up
    along a **partitioning** discovered from the wrapped array. Every derived
    view retains its reader; that reader receives the complete projected
    transform once per part. See the module docstring, which also covers how the
    dialect differs from low-level literal transforms and which NumPy operations
    materialize the view.

    Selection is lazy; `result()` reads and `write(values)` writes synchronously.
    Assignment is shorthand for selecting a view and calling its `write` method.
    The source owns storage errors and concurrency; writes are not transactional.

    Parameters
    ----------
    array
        The array to wrap. It must expose `shape`, `dtype`, and `__getitem__`
        with basic (integer/slice) indexing; `__setitem__` is not required, so
        a read-only source wraps as well as a writable one. Its partitioning,
        if it advertises one, is discovered here; use `with_parts` to choose
        a different one. Its dimensions start unnamed; use `from_zarr` to read
        the names a Zarr array stores, or `with_dim_names` to give names.
        This conservative constructor selects `basic_reader`; use `from_numpy`
        for a NumPy array or `with_reader` to select another backend adapter.

    Examples
    --------
    >>> import numpy as np
    >>> source = np.arange(12).reshape(3, 4)
    >>> view = LazyArray.from_numpy(source).with_parts((2, 2))[1:, ::2]
    >>> view.shape
    (2, 2)
    >>> view.result()
    array([[ 4,  6],
           [ 8, 10]])
    """

    __slots__ = ("_array", "_part_owner", "_parts", "_reader", "_transform")

    def __init__(self, array: ArrayLike) -> None:
        """Wrap `array` without reading it; parameters are documented on the class.

        Reject `numpy.matrix`, normalize the shape, and inspect partition metadata.
        Shape conversion and transform construction can also reject invalid input.
        """
        if isinstance(array, np.matrix):
            # `np.matrix` keeps every result two-dimensional, so `m[1]` has shape
            # `(1, n)` where every other array-like gives `(n,)`. A view's shape
            # comes from the transform, which follows NumPy's rule, so the two
            # disagree on every rank-reducing selection. Refused at the door
            # rather than resolved into a shape the view did not promise.
            raise TypeError(
                "numpy.matrix cannot be wrapped: it never reduces rank, so a "
                "view's shape and its result would disagree. Convert it first, "
                "with numpy.asarray(m)."
            )
        shape = tuple(int(s) for s in array.shape)
        self._array = array
        self._transform = IndexTransform.from_shape(shape)
        self._parts = _discover_parts(array, shape)
        self._reader = basic_reader
        self._part_owner = _PartOwner()

    @classmethod
    def from_numpy(cls, array: np.ndarray[Any, Any]) -> LazyArray:
        """Wrap a NumPy array with its explicitly selected NumPy reader."""
        if not isinstance(cast(object, array), np.ndarray):
            raise TypeError(
                f"LazyArray.from_numpy requires a numpy.ndarray, got {type(array).__name__}"
            )
        return cls(array).with_reader(numpy_reader)

    @classmethod
    def from_zarr(cls, array: ZarrArrayLike) -> LazyArray:
        """Wrap a Zarr array and name its dimensions as the array does.

        The names are `array.metadata.dimension_names`, which Zarr v3 metadata may
        store. Zarr v2 metadata stores none, so a v2 array's view is unnamed until
        `with_dim_names` names it. `array` must have the `metadata` attribute that
        Zarr-Python 3 arrays have. This package does not import Zarr.
        """
        return cls(array).with_dim_names(getattr(array.metadata, "dimension_names", None))

    @classmethod
    def _derive(
        cls,
        array: ArrayLike,
        transform: IndexTransform,
        parts: tuple[DimensionGrid, ...] | None,
        reader: Reader,
    ) -> LazyArray:
        """Build a wrapper sharing `array` but carrying a new transform or partitioning."""
        view = cls.__new__(cls)
        view._array = array
        # The domain keeps its literal coordinates, as TensorStore's does: a
        # slice of `[10, 20)` remembers that it is `[10, 20)`. Positional keys
        # are normalized against that origin at selection time instead.
        view._transform = transform
        view._parts = parts
        view._reader = reader
        view._part_owner = _PartOwner()
        return view

    @property
    def _base_shape(self) -> tuple[int, ...]:
        """The shape of what this wrapper treats as its base array."""
        return tuple(int(s) for s in self._array.shape)

    # -- array-like surface -------------------------------------------------

    @property
    def array(self) -> ArrayLike:
        """The wrapped array."""
        return self._array

    @property
    def base_shape(self) -> tuple[int, ...]:
        """The shape the partitioning is expressed in — not this view's shape.

        `with_parts` and `with_parts_per_axis` describe boxes of the array being
        read, not of the view reading it. All derived views, including partition
        views, retain the full source shape as their partitioning frame.
        """
        return self._base_shape

    @property
    def transform(self) -> IndexTransform:
        """The composed transform from this view's coordinates to storage."""
        return self._transform

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of this view — the transform's input domain, not the source's."""
        return self._transform.domain.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions of this view — the transform's input rank."""
        return self._transform.input_rank

    @property
    def dim_names(self) -> tuple[str | None, ...] | None:
        """The name of each dimension of this view, or `None` if none has a name.

        In a tuple, `None` marks a dimension without a name. These are the labels of
        `transform.domain`, spelled as `with_dim_names` accepts them. The attribute is
        not called `dims` because some Xarray operations, such as `where`, broadcast an
        object that has `dims` by name. To use the names in Xarray, pass them with
        `xarray.DataArray(view, dims=view.dim_names)`. Give every dimension its own
        name first: Xarray does not support several unnamed or repeated dimensions.
        """
        labels = self._transform.domain.labels
        if labels is None:
            return None
        return tuple(None if label == "" else label for label in labels)

    @property
    def size(self) -> int:
        """Total number of elements in this view (the product of `shape`)."""
        return math.prod(self.shape)

    @property
    def dtype(self) -> Any:
        """The wrapped array's dtype; views never change it."""
        return self._array.dtype

    @property
    def reader(self) -> Reader:
        """The backend adapter used when this view materializes."""
        return self._reader

    def with_reader(self, reader: Reader) -> LazyArray:
        """Return the same metadata view resolved through `reader`."""
        if not callable(getattr(reader, "read_into", None)):
            raise TypeError(f"reader.read_into must be callable, got {type(reader).__name__}")
        return LazyArray._derive(
            self._array,
            self._transform,
            self._parts,
            reader,
        )

    def with_dim_names(
        self, dim_names: list[str] | list[str | None] | tuple[str | None, ...] | None
    ) -> LazyArray:
        """Return the same view with its dimensions named by `dim_names`, in order.

        `None` or `""` leaves a dimension unlabeled, and `dim_names=None` removes
        every label. `from_zarr` gives a view the names its Zarr v3 array stores,
        and this method replaces them. Zarr v2 stores none, so pass names you know,
        or a convention such as Xarray's `array.attrs["_ARRAY_DIMENSIONS"]`.

        Examples
        --------
        >>> import numpy as np
        >>> from zarr_indexing import IndexDomain
        >>> view = LazyArray.from_numpy(np.arange(6).reshape(2, 3)).with_dim_names(["y", "x"])
        >>> view[IndexDomain((2,), (3,), labels=("x",))].result()
        array([[2],
               [5]])
        """
        domain = self._transform.domain
        domain = replace(domain, labels=cast("Labels", dim_names))
        transform = replace(self._transform, domain=domain)
        return LazyArray._derive(self._array, transform, self._parts, self._reader)

    # -- shape of the selection ---------------------------------------------

    @property
    def is_box(self) -> bool:
        """Whether this view selects a rectangular region rather than a point list.

        True exactly when the composed transform has no `ArrayMap` output maps.
        Basic indexing of a box stays a box. Advanced indexing can introduce
        index arrays, but singleton gathers and later selections may remove them.

        `bounding_box()` and `strides()` describe the touched coordinate region
        and stride magnitudes; use the transform for order, result axes, and
        repetitions. Neither this flag nor the hull alone proves dense coverage.

        Examples
        --------
        >>> import numpy as np
        >>> array = LazyArray.from_numpy(np.arange(12).reshape(3, 4))
        >>> (array[1:, ::2].is_box, array.oindex[[2, 0], :].is_box)
        (True, False)
        """
        return not any(isinstance(m, ArrayMap) for m in self._transform.output)

    def bounding_box(self) -> tuple[tuple[int, int], ...] | None:
        """The storage region this view touches, one interval per storage dimension.

        Defined for any selection, box or not, as the hull: the smallest
        `[inclusive_min, exclusive_max)` interval per dimension of the array
        this view reads from that contains every coordinate the selection
        reaches.

        A strided box can leave gaps, and a query hull can be arbitrarily loose:
        `oindex[[0, 999]]` spans a 1000-wide hull over two selected rows. Conversely,
        a query may cover every coordinate in its hull. Inspect the transform
        when coverage or traversal order matters.

        Returns
        -------
        tuple of (int, int), or None
            One interval per storage dimension, or `None` when the view is
            empty (`size == 0`) and so touches no coordinate at all, leaving no
            interval to report.

        Notes
        -----
        The coordinates directly address the raw `array` this view exposes.
        Consequently, partition views report source-global hulls;
        [`Partition.box`][zarr_indexing.lazy_array.Partition] separately gives
        the whole global partition cell rather than only the selected hull.

        Examples
        --------
        >>> import numpy as np
        >>> array = LazyArray.from_numpy(np.arange(12).reshape(3, 4))
        >>> array[1:, ::2].bounding_box()
        ((1, 3), (0, 3))
        >>> array.oindex[[2, 0], :].bounding_box()
        ((0, 3), (0, 4))
        >>> array[1:1].bounding_box() is None
        True
        """
        if self.size == 0:
            return None
        domain = self._transform.domain
        bounds: list[tuple[int, int]] = []
        for m in self._transform.output:
            if isinstance(m, ConstantMap):
                bounds.append((m.offset, m.offset + 1))
            elif isinstance(m, DimensionMap):
                d = m.input_dimension
                first = m.offset + m.stride * domain.inclusive_min[d]
                last = m.offset + m.stride * (domain.exclusive_max[d] - 1)
                bounds.append((min(first, last), max(first, last) + 1))
            else:
                coords = m.offset + m.stride * m.index_array
                bounds.append((int(coords.min()), int(coords.max()) + 1))
        return tuple(bounds)

    def strides(self) -> tuple[int, ...] | None:
        """The step between selected coordinates, one per storage dimension.

        Together with `bounding_box()`, this describes a box's per-axis coordinates:
        `bounding_box()` gives the interval per dimension, `strides()` gives the
        step per dimension. A stride of 1 means every cell of the hull along
        that dimension is selected; `k` means every `k`-th. Dimensions fixed by
        an integer index report 1 — they span a single coordinate.

        Returns
        -------
        tuple of int, or None
            One positive stride per storage dimension, or `None` when
            [`is_box`][zarr_indexing.lazy_array.LazyArray.is_box] is false: a
            query's coordinates are a lookup table and have no step. An empty
            box still reports its strides even though
            [`bounding_box`][zarr_indexing.lazy_array.LazyArray.bounding_box]
            returns `None`, because the step is a property of the selection's
            shape, not of the (empty) region it touches.

        Notes
        -----
        Magnitudes only. A reversing view (`lazy[::-1]`) selects the same set of
        coordinates as the equivalent forward view, so it reports the same
        bounding box and the same strides. The traversal direction is recorded
        in the transform, not in this description of the region touched. A
        consumer that needs the order reads the transform, or reverses the block
        it gets back.

        Examples
        --------
        >>> import numpy as np
        >>> array = LazyArray.from_numpy(np.arange(24).reshape(4, 6))
        >>> (array[1:, ::2].bounding_box(), array[1:, ::2].strides())
        (((1, 4), (0, 5)), (1, 2))
        >>> array[2, ::3].strides()
        (1, 3)
        >>> array.oindex[[2, 0], :].strides() is None
        True
        """
        if not self.is_box:
            return None
        return tuple(
            1 if isinstance(m, ConstantMap) else abs(m.stride) for m in self._transform.output
        )

    # -- partitioning -------------------------------------------------------

    def with_parts(self, parts: Sequence[int]) -> LazyArray:
        """Return the same view, read in uniform boxes of shape `parts`.

        One integer per dimension of `base_shape`, with the trailing box in each
        dimension clipped to the extent. The transform, the wrapped array, and
        therefore `result()` are all unchanged; only the boxes the read is
        broken into differ. Nothing is copied and nothing is read.

        For per-axis sizes see
        [`with_parts_per_axis`][zarr_indexing.lazy_array.LazyArray.with_parts_per_axis],
        and to read in one pass see
        [`unpartitioned`][zarr_indexing.lazy_array.LazyArray.unpartitioned].

        Parameters
        ----------
        parts
            The box shape, one integer per dimension of `base_shape`.

        Returns
        -------
        LazyArray
            The same view with a new partitioning.

        Raises
        ------
        ValueError
            If `parts` has the wrong length or contains a non-positive extent.
            Uniform part sizes must remain positive even for a zero-length
            axis; use `with_parts_per_axis` for the accepted explicit zero-axis
            spellings.

        Examples
        --------
        >>> import numpy as np
        >>> view = LazyArray.from_numpy(np.arange(12).reshape(3, 4))
        >>> [part.base_coords for part in view.with_parts((2, 3)).parts()]
        [(0, 0), (0, 1), (1, 0), (1, 1)]
        """
        entries = self._part_entries(parts, "with_parts")
        if any(isinstance(entry, Sequence) for entry in entries):
            raise ValueError(
                "with_parts takes one integer per dimension; for per-axis box "
                "sizes use with_parts_per_axis"
            )
        return self._with_grids(dimension_grids_from_chunks(entries, self._base_shape))

    def with_parts_per_axis(self, sizes: Sequence[Sequence[int]]) -> LazyArray:
        """Return the same view, read in boxes of explicitly listed sizes.

        The dask convention: one sequence of box extents per dimension of
        `base_shape`, each summing to that dimension's extent. Use it when the
        boxes are not uniform — a partitioning discovered from a store, or one
        whose last box differs by more than clipping.

        Parameters
        ----------
        sizes
            One sequence of box extents per dimension of `base_shape`.

        Returns
        -------
        LazyArray
            The same view with a new partitioning.

        Raises
        ------
        ValueError
            If `sizes` has the wrong length, contains a negative extent, uses a
            zero extent on a nonempty axis, or declares sizes that do not sum
            to `base_shape`. On a zero-length axis, `()`, `(0,)`, and repeated
            zeros all describe no chunks.

        Examples
        --------
        >>> import numpy as np
        >>> view = LazyArray.from_numpy(np.arange(12).reshape(3, 4))
        >>> [part.box for part in view.with_parts_per_axis(((1, 2), (4,))).parts()]
        [((0, 1), (0, 4)), ((1, 3), (0, 4))]
        """
        entries = self._part_entries(sizes, "with_parts_per_axis")
        return self._with_grids(dimension_grids_from_chunks(entries, self._base_shape))

    @staticmethod
    def _part_entries(parts: Sequence[Any], method: str) -> tuple[Any, ...]:
        """Materialize a partitioning argument, naming a non-iterable a ValueError.

        Both partitioning methods document ValueError for malformed input; a
        bare integer would otherwise surface as a TypeError from iteration.
        """
        try:
            return tuple(parts)
        except TypeError as error:
            raise ValueError(
                f"{method} takes one entry per dimension of base_shape; got {parts!r}"
            ) from error

    def unpartitioned(self) -> LazyArray:
        """Return the same view, read in one pass.

        The source is treated as a single grid cell. Nonempty reads still pass
        its projection to the reader; empty reads make no reader calls.

        Returns
        -------
        LazyArray
            The same view with no partitioning.
        """
        return self._with_grids(None)

    def _with_grids(self, grids: tuple[DimensionGrid, ...] | None) -> LazyArray:
        return LazyArray._derive(self._array, self._transform, grids, self._reader)

    def parts(self) -> Iterator[Partition]:
        """Iterate the base partitioning, projected through this view.

        Single-use: this is a generator, so it is consumed by the first walk and
        a second `for` over the same object yields nothing. Call `parts()` again
        for a fresh walk, or keep a `list` of it if you need to revisit.

        Yields one [`Partition`][zarr_indexing.lazy_array.Partition] per box the
        view actually touches. The parts tile the view exactly and disjointly,
        and each view can be resolved with `part.view.result()`: in another thread,
        in another order, or not at all. Those views share this
        view's reader, and `LazyArray` does not serialize calls, so a stateful
        reader must synchronize its own mutable state.

        A wrapper with no partitioning (see `with_parts`) yields a single part
        covering the whole array.

        Yields
        ------
        Partition
            One per touched box, in the resolver's own order.

        Examples
        --------
        >>> import numpy as np
        >>> view = LazyArray.from_numpy(np.arange(12).reshape(3, 4)).with_parts((2, 2))
        >>> part = next(view[:, 1:].parts())
        >>> (part.base_coords, part.view.shape, part.is_complete)
        ((0, 0), (2, 1), False)
        """
        grids = self._parts if self._parts is not None else _whole_array_grids(self._base_shape)
        to_buffer = tuple(-o for o in self._transform.domain.inclusive_min)
        for planned in plan_chunks(self._transform, grids):
            domain = planned.chunk_domain
            part_transform = planned.chunk_transform.translate(domain.inclusive_min)
            placement = _pure_translation(planned.cell_transform)
            if placement is not None:
                # A box part sits at a fixed offset in the request, so its view
                # keeps the request's literal coordinates: its domain is a
                # sub-domain of this view's, and placement is readable from it.
                part_transform = part_transform.translate_domain_by(placement)
            # The planner places cells in the request's literal domain; the
            # partition places them in this view's zero-origin result buffer.
            projection = replace(
                planned, cell_transform=planned.cell_transform.translate(to_buffer)
            )
            yield Partition(
                projection=projection,
                box=tuple(zip(domain.inclusive_min, domain.exclusive_max, strict=True)),
                view=LazyArray._derive(self._array, part_transform, self._parts, self._reader),
                out_selection=_partition_out_selection(projection.cell_transform),
                _owner=self._part_owner,
            )

    # -- indexing -----------------------------------------------------------

    @property
    def oindex(self) -> _LazyOIndex:
        """Build a view using orthogonal (outer-product) indexing."""
        return _LazyOIndex(self._select)

    @property
    def vindex(self) -> _LazyVIndex:
        """Build a view using vectorized coordinate or mask indexing."""
        return _LazyVIndex(self._select)

    def _select(self, selection: Any, mode: SelectionMode) -> LazyArray:
        transform = self._transform
        if mode != "basic":
            # This frontend applies scalar integers first, dropping their axes,
            # then normalizes its supported advanced-indexing forms.
            scalar_selection, selection = split_scalar_axes(selection, transform.domain, mode)
            if scalar_selection is not None:
                transform = transform.select(scalar_selection, "basic")
        literal = normalize_positional_selection(selection, transform.domain, mode)
        if mode == "basic":
            # IndexTransform's basic path includes NumPy's `None`/newaxis.
            # `selection_to_transform` intentionally exposes a narrower basic
            # selection contract and rejects it.
            composed = transform[literal]
        else:
            composed = transform.select(literal, mode)
        return LazyArray._derive(self._array, composed, self._parts, self._reader)

    def __getitem__(self, selection: Any) -> LazyArray:
        """Build a view without reading source values.

        A NumPy key (integers, slices, ellipsis, `None`) is **positional**:
        `view[0]` is the first element and `view[-1]` the last, whatever
        literal coordinates the view's domain carries. An `IndexDomain` key
        is **literal**, restricting the view to those coordinates of its
        domain, and an `IndexTransform` key composes onto the view, mapping
        the key's domain into the view's domain. These are the two ways
        TensorStore's `__getitem__` addresses a view, offered here without
        changing what a NumPy key means.

        When the view and an `IndexDomain` key both have labels, the key's
        dimensions match the view's by label, so a fully labeled key may list
        them in any order or leave some out. Otherwise they match by position,
        and an unlabeled view takes the key's labels, so name an unlabeled view
        with `with_dim_names` first if its dimension order could differ. The view
        keeps its own dimension order either way, including for assigned values.
        An `IndexTransform` key always composes by position, and the result has
        the labels of the key's domain.
        """
        if isinstance(selection, IndexDomain):
            return self._select_domain(selection)
        if isinstance(selection, IndexTransform):
            return self._select_transform(selection)
        return self._select(selection, "basic")

    def _select_domain(self, domain: IndexDomain) -> LazyArray:
        """Restrict the view to a literal sub-domain, matching dimensions by label."""
        own = self._transform.domain
        literal = [slice(None)] * own.ndim
        for axis, lo, hi in zip(
            match_dimensions(own.labels, own.ndim, domain.labels, domain.ndim),
            domain.inclusive_min,
            domain.exclusive_max,
            strict=True,
        ):
            # Stricter than a literal slice, which admits an empty interval
            # anywhere: a domain key names coordinates of this view's domain.
            if lo < own.inclusive_min[axis] or hi > own.exclusive_max[axis]:
                raise BoundsCheckError(
                    f"domain [{lo}, {hi}) on dimension {axis} is outside the view's domain "
                    f"[{own.inclusive_min[axis]}, {own.exclusive_max[axis]})"
                )
            literal[axis] = slice(lo, hi)
        restricted = LazyArray._derive(
            self._array, self._transform[tuple(literal)], self._parts, self._reader
        )
        if own.labels is None and domain.labels is not None:
            # An unlabeled view takes the key's labels, as in TensorStore.
            return restricted.with_dim_names(domain.labels)
        return restricted

    def _select_transform(self, transform: IndexTransform) -> LazyArray:
        """Compose a literal transform onto the view, as TensorStore's `store[transform]`."""
        return LazyArray._derive(
            self._array, transform.compose(self._transform), self._parts, self._reader
        )

    def select_by_name(self, region: Mapping[str, int | slice | npt.ArrayLike]) -> LazyArray:
        """Build a view of a region given by dimension name, without reading source values.

        Bounds and indices are coordinates of this view's domain, as in an `IndexDomain` key,
        and a missing bound is that of the domain. A positive step counts from a slice's
        start, and a negative one reverses the same region, counting from its last
        coordinate. An integer drops its dimension. An array of indices picks them in order,
        with repeats, and leaves its dimension without a name. A boolean array has one value
        for each coordinate of its dimension, and picks those that are true. Several arrays
        select their outer product. Dimensions that `region` does not name stay whole.

        Examples
        --------
        >>> import numpy as np
        >>> view = LazyArray.from_numpy(np.arange(6).reshape(2, 3)).with_dim_names(["y", "x"])
        >>> view.select_by_name({"x": slice(1, None), "y": 1}).result()
        array([4, 5])
        >>> view.select_by_name({"x": np.arange(-1, 4) % 3, "y": 0}).result()
        array([2, 0, 1, 2, 0])
        """
        names = () if self.dim_names is None else self.dim_names
        domain = self._transform.domain
        gathered: list[Any] = [slice(None)] * self.ndim
        rest: dict[int, int | slice] = {}
        for name, wanted in region.items():
            if names.count(name) != 1:
                raise IndexError(f"{name!r} names {names.count(name)} of the dimensions {names}")
            axis = names.index(name)
            if isinstance(wanted, slice):
                rest[axis] = wanted
            elif is_bool_scalar(wanted):
                raise IndexError(f"dimension {name!r} takes a boolean array, not a boolean scalar")
            elif np.ndim(wanted) == 0:
                rest[axis] = operator.index(cast("SupportsIndex", wanted))
            else:
                indices = np.asarray(wanted)
                if indices.dtype == np.bool_:
                    coordinates = np.arange(domain.inclusive_min[axis], domain.exclusive_max[axis])
                    indices = coordinates[indices]
                # An empty list has no integers to give it an integer dtype.
                gathered[axis] = indices if indices.size > 0 else indices.astype(np.intp)
        transform = self._transform
        if any(isinstance(wanted, np.ndarray) for wanted in gathered):
            transform = transform.select(tuple(gathered), "orthogonal")
        view = LazyArray._derive(self._array, transform, self._parts, self._reader)

        low, high = list(transform.domain.inclusive_min), list(transform.domain.exclusive_max)
        cut: list[int | slice] = [slice(None)] * self.ndim
        for axis, wanted in rest.items():
            if isinstance(wanted, slice):
                low[axis] = low[axis] if wanted.start is None else wanted.start
                high[axis] = high[axis] if wanted.stop is None else wanted.stop
                cut[axis] = slice(None, None, wanted.step)
            else:
                low[axis], high[axis] = wanted, wanted + 1
                cut[axis] = 0
        return view._select_domain(IndexDomain(tuple(low), tuple(high)))[tuple(cut)]

    def __setitem__(self, selection: Any, values: Any) -> None:
        """Select a basic view and synchronously write its values."""
        self[selection].write(values)

    def write(self, values: Any) -> None:
        """Synchronously write broadcastable values through this view.

        The source must support integer/slice assignment. Values are copied
        before mutation, including when they alias the source. A source
        coordinate the view addresses more than once receives one of the values
        written to it, whole, but which one is unspecified; deduplicate the
        selection first to control it.

        Affine selections use one basic assignment. Other selections are
        scattered against the source's **write grid**, discovered from
        `write_chunk_sizes` or `chunks`: each touched cell is read once, updated
        in memory, and written back, so the number of storage round trips is
        bounded by the number of touched cells rather than selected elements.
        A NumPy source receives one fancy assignment instead, and a source with
        no advertised grid is written one element at a time without reading.
        The read-side partitioning (`with_parts`) does not affect writes.

        Writes go to the source directly and bypass the reader. A reader that
        caches source data is not invalidated, so reading after writing through
        such a reader may return stale values. Backend errors propagate and may
        leave a partially written source. This method does not provide
        transactions, concurrency control, or asynchronous execution.
        """
        from zarr_indexing.writer import write_into

        write_into(
            self._array,
            self._transform,
            values,
            write_grid=_discover_write_grid(self._array, self._base_shape),
        )

    def result(self, *, parts: Sequence[Partition] | None = None) -> Any:
        """Materialize this view.

        Every result starts as a fresh system-memory buffer. Each touched
        partition is read through the selected reader directly into its
        rectangular destination, or into an owned dense temporary before fancy
        placement. Empty views allocate without reading the source.
        Every reader call includes a chunk projection, even when the source is
        treated as a single grid cell by `unpartitioned()`.

        Parameters
        ----------
        parts
            A reusable sequence previously returned by this exact view's
            `parts()` method. Supplying it reuses that partition plan instead
            of constructing another one. The parts must tile the view exactly.

        Returns
        -------
        numpy.ndarray
            An array of shape `self.shape`, identical whatever partitioning is
            in force, always in fresh system memory. A view with a zero-rank
            domain returns a zero-dimensional array, not a scalar.

        Raises
        ------
        ValueError
            If supplied parts were prepared by another view, or do not tile
            this view exactly. The output buffer is uninitialized where nothing
            was written, so a bad plan is reported rather than returned.
        AssertionError
            If this library's own partition walk fails to cover the view — a
            bug in zarr-indexing, never a consequence of the caller's input.
        """
        prepared_parts = None if parts is None else tuple(parts)
        if prepared_parts is not None and any(
            # Module-private provenance deliberately crosses the two public
            # wrapper types without becoming part of either public surface.
            part._owner is not self._part_owner  # pyright: ignore[reportPrivateUsage]
            for part in prepared_parts
        ):
            raise ValueError("prepared parts do not belong to this view")

        out_shape = self.shape
        if prepared_parts is not None:
            _validate_prepared_parts(prepared_parts, out_shape)
        out = self._output_buffer(out_shape)
        size = math.prod(out_shape)
        if size == 0:
            return out

        written = 0
        selected_parts = self.parts() if prepared_parts is None else prepared_parts
        for part in selected_parts:
            # Counted before the scatter, so a part addressing the wrong
            # number of axes is named rather than reported as a broadcast
            # failure against the buffer.
            written += _out_selection_cell_count(part.out_selection, out_shape)
            direct = all(isinstance(selector, slice) for selector in part.out_selection)
            if direct:
                destination = out if len(part.out_selection) == 0 else out[part.out_selection]
            else:
                destination = part.view._output_buffer(part.view.shape)
            _invoke_reader(
                self._reader,
                self._array,
                ReadContext(part.view.transform, part.projection),
                destination,
            )
            if not direct:
                out[part.out_selection] = destination
        if written != size:
            # The buffer is uninitialized where no part wrote, so a partition
            # walk that does not tile the view exactly would otherwise hand
            # back process memory dressed as data. The parts are disjoint by
            # contract, so counting the cells each addresses is enough:
            # a gap alone undercounts and an overlap alone overcounts. This
            # count cannot detect a compensating gap and overlap; absence of overlap
            # still relies on the planner contract.
            if prepared_parts is not None:
                raise ValueError(
                    "prepared parts do not tile the view exactly: "
                    f"they addressed {written} of the view's {size} cells"
                )
            raise AssertionError(
                f"the partition walk addressed {written} of the view's {size} "
                "cells; this is a bug in zarr-indexing's partition walk"
            )
        return out

    def _output_buffer(self, out_shape: tuple[int, ...]) -> Any:
        """The buffer `result()` scatters parts into.

        Deliberately uninitialized: every cell is written by exactly one part,
        as required by the planner contract. `result()` checks the total count;
        caller-supplied parts additionally undergo coverage validation. A masked source gets a
        masked buffer so that reader writes preserve the mask; other source-
        specific array types do not survive materializing.
        """
        dtype = np.dtype(self.dtype)
        if isinstance(self._array, np.ma.MaskedArray):
            return np.ma.masked_all(out_shape, dtype=dtype)
        return np.empty(out_shape, dtype=dtype)

    # -- protocols ----------------------------------------------------------

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        """Materialize the view as a NumPy array.

        The result never shares memory with the wrapped array, whatever `copy`
        asks for: `result()` already allocates, so `copy=True` gets an array the
        caller owns. `copy=None` need not copy again when the dtype already
        matches; requesting another dtype can allocate a conversion buffer. `copy=False` is refused, because materializing means reading
        — this API always materializes into its own result buffer.
        """
        if copy is False:
            raise ValueError(
                "a LazyArray cannot be converted to a NumPy array without a "
                "copy: a view is a description of a read, and the values only "
                "exist once the read is made"
            )
        return np.asarray(self.result(), dtype=dtype)

    def __dask_tokenize__(self) -> Any:
        """Tokenize the source and serialized transform.

        The transform contributes a digest of JSON produced by `to_json()`, so
        its JSON is not embedded in the returned token, but is allocated while
        computing the digest. Equal serialized transforms and equal source
        tokens produce equal tokens; arbitrary semantically equivalent mappings
        are not guaranteed to serialize identically.

        Dask tokenizes the wrapped source using its normal dispatch and
        determinism policy. This may read or hash source values. Dask is
        imported only when this method is called and is otherwise optional.
        The reader and partitioning are omitted because they must preserve
        values. Mutating a source does not update keys in existing Dask graphs.
        """
        from dask.base import tokenize  # pyright: ignore[reportMissingImports]

        canonical = json.dumps(self._transform.to_json(), sort_keys=True)
        return (
            type(self).__qualname__,
            tokenize(self._array),
            hashlib.sha256(canonical.encode()).hexdigest(),
        )

    def __len__(self) -> int:
        """The length of the first axis, as for a NumPy array; `TypeError` on a 0-d view."""
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self) -> Iterator[LazyArray]:
        """Iterate over lazy first-axis views without reading source values.

        Each element is a `LazyArray`, not a value: call `result()` or convert
        with NumPy before doing arithmetic on it.

        The rank check happens in `__iter__` itself rather than in the
        generator, so `iter(view)` on a zero-rank view raises immediately as
        NumPy's does, instead of waiting for the first `next`.
        """
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        return (self[position] for position in range(self.shape[0]))

    # NumPy's own conversions decide what a size-1 (or wrong-sized) view means,
    # including which exception it raises, so these delegate rather than
    # reimplement. Each materializes the view first.
    def __bool__(self) -> bool:
        return bool(self.result())

    def __int__(self) -> int:
        return int(self.result())

    def __float__(self) -> float:
        return float(self.result())

    def __index__(self) -> int:
        return operator.index(self.result())

    def __repr__(self) -> str:
        wrapped = type(self._array).__name__
        described = [f"{wrapped} shape={self.shape} dtype={self.dtype} dim_names={self.dim_names}"]
        if not _is_identity_transform(self._transform, self._base_shape):
            described.append(f"view={self._transform.selection_repr}")
        return f"<LazyArray {' '.join(described)}>"


class _LazyOIndex:
    """`view.oindex[...]` — one selection per axis, combined as an outer product."""

    __slots__ = ("_select",)

    def __init__(self, select: SelectFn) -> None:
        self._select = select

    def __getitem__(self, selection: Any) -> LazyArray:
        return self._select(selection, "orthogonal")

    def __setitem__(self, selection: Any, values: Any) -> None:
        self[selection].write(values)


class _LazyVIndex:
    """`view.vindex[...]` — correlated coordinate arrays, or a single mask."""

    __slots__ = ("_select",)

    def __init__(self, select: SelectFn) -> None:
        self._select = select

    def __getitem__(self, selection: Any) -> LazyArray:
        return self._select(selection, "vectorized")

    def __setitem__(self, selection: Any, values: Any) -> None:
        self[selection].write(values)
