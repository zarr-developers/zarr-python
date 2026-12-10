"""Iterate over many declared selections, reading shared chunks once.

A `LazyArray` view is a selection that has been declared but not read, so "many
selections" is any iterable of views. An item can also be a mapping of names to views,
for arrays that are read together:

- `iter_values` yields the values of each selection, in the order given.
- `iter_by_chunk` yields the selections in an order that keeps chunks in use together.
- `iter_filled` fills a destination declared for each selection, one chunk at a time, and
  yields each destination once it is complete.
- `read_stacked` reads a batch of selections into new arrays.

Views share chunks when they derive from one `LazyArray`, so wrap a source once, and
choose its reader and parts before deriving views. `select_together` takes the same
region of several arrays by dimension name.

Batching, shuffling, filtering and pairing are ordinary Python around them:

```python
tiles = [image[y : y + 64, x : x + 64] for y in range(0, 961, 32) for x in range(0, 961, 32)]
batch = read_stacked(tiles)
for tile in iter_values(tiles): ...
for i, tile in iter_by_chunk(tiles): ...  # nothing is read
for sample in iter_values({"x": series[t], "y": series[t + 2]} for t in range(100)): ...
for i, tile in iter_filled(zip(tiles, np.empty((len(tiles), 64, 64)))): ...  # one array
for i, tile in iter_filled(zip(tiles, [np.empty(t.shape) for t in tiles])): ...  # separate
```

Each iterator plans all the selections it is given before it reads, and shares chunks among
all of them. For more selections than that suits, or an endless sampler, iterate over
windows. A larger window loads fewer chunks twice:

```python
for window in itertools.batched(sampler(), 1024):
    batch = read_stacked(window)
```

Planning can cost more than copying, and every function plans what it is given.
`plan_selection` does it once for a selection that is used again, such as a training sample
in every epoch. The iterators and `read_stacked` take its result in place of the selection:

```python
samples = [plan_selection(tile) for tile in tiles]
len(set().union(*(sample.chunks for sample in samples)))  # how many chunks they need
for epoch in range(10):
    batch = read_stacked(random.sample(samples, 64))
```

Iterating a one-dimensional array yields scalars, which cannot be written to. Use
`[out[i, ...] for i in range(len(out))]` for destinations of scalar selections.
"""

# This module works on the internals of `LazyArray` and of its own `SelectionPlan`.
# pyright: reportPrivateUsage=false

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from zarr_indexing.chunk_resolution import plan_chunks
from zarr_indexing.lazy_array import LazyArray
from zarr_indexing.reader import (
    _decompose_basic,
    _lower,
)
from zarr_indexing.transform import IndexTransform

if TYPE_CHECKING:
    from collections.abc import Generator, Hashable, Iterable, Iterator, Sequence
    from concurrent.futures import Executor, Future

    import numpy.typing as npt

    from zarr_indexing.domain import IndexDomain

__all__ = [
    "Selection",
    "SelectionPlan",
    "iter_by_chunk",
    "iter_filled",
    "iter_values",
    "plan_selection",
    "read_stacked",
    "select_together",
]

# The module has three layers. `plan_selection` finds the pieces of a selection without
# reading. `_load` is the only code that reads, and yields chunks in the order they are first
# needed. `_place` copies one piece out of a loaded chunk. An asynchronous version needs a
# loader of its own, and loops that await it and the writes to `LazyArray` destinations.

type Selection = LazyArray | Mapping[str, LazyArray] | SelectionPlan
"""A declared selection: one view, a mapping of names to views, or a plan of either."""


def select_together(
    views: Mapping[str, LazyArray], region: Mapping[str, int | slice | npt.ArrayLike]
) -> dict[str, LazyArray]:
    """Select a region from every view with `LazyArray.select_by_name`, where it applies.

    Each view is selected along the dimensions of `region` it has, and comes back whole if it
    has none of them. A view with dimensions but no names at all raises `ValueError`. The views
    must share a coordinate system: an array at another resolution needs a region of its own.

    Examples
    --------
    >>> import numpy as np
    >>> image = LazyArray(np.zeros((3, 8, 8))).with_dim_names(["c", "y", "x"])
    >>> row = LazyArray(np.arange(8)).with_dim_names(["y"])
    >>> sample = select_together({"image": image, "row": row}, {"c": 0, "y": slice(2, 5)})
    >>> sample["image"].shape, sample["row"].result().tolist()
    ((3, 8), [2, 3, 4])
    """
    selected: dict[str, LazyArray] = {}
    used: set[str] = set()
    for name, view in views.items():
        if view.dim_names is None and view.ndim > 0:
            raise ValueError(f"view {name!r} has no dimension names; use `with_dim_names`")
        own = () if view.dim_names is None else view.dim_names
        applies = {dim: wanted for dim, wanted in region.items() if dim in own}
        used.update(applies)
        selected[name] = view.select_by_name(applies)
    if len(used) < len(region):
        raise ValueError(f"no view has the dimensions {sorted(region.keys() - used)}")
    return selected


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class SelectionPlan:
    """The chunks a selection needs and what it takes from each, made by `plan_selection`.

    It is what `plan_chunks` finds for each view, tied to the view's source, and serves reading
    only. It holds no values and sets no order: the function that takes it decides when to
    load each chunk.
    """

    _single: bool
    """Whether the selection is one view, whose name is then empty, and not a mapping."""

    _views: dict[str, tuple[LazyArray, list[_Piece]]]
    """Each view and its pieces, by name."""

    @property
    def chunks(self) -> set[Hashable]:
        """A key for every chunk the selection needs, equal for a chunk that others need too.

        Views share chunks when they derive from one `LazyArray`, without a reader or parts of
        their own. Keys keep their sources alive. A source without a grid has a key for each view.
        """
        return {piece.key for _, pieces in self._views.values() for piece in pieces}


def plan_selection(selection: Selection) -> SelectionPlan:
    """Plan a selection once, to use it many times. Reads nothing.

    A plan takes memory for each chunk of its selection: 1 to 2 KB for a box, and more with
    index arrays, which grows with their length. That can exceed the values of a small
    selection. For more selections than that suits, pass them unplanned, window by window.
    A mapping is copied, and a selection that is already planned comes back as it is.

    Examples
    --------
    >>> import numpy as np
    >>> view = LazyArray(np.arange(6)).with_parts((2,))
    >>> first, second = plan_selection(view[1:4]), plan_selection(view[3:5])
    >>> len(first.chunks), len(first.chunks | second.chunks)
    (2, 3)
    >>> list(iter_values([first, second]))
    [array([1, 2, 3]), array([3, 4])]
    """
    if isinstance(selection, SelectionPlan):
        return selection
    single = isinstance(selection, LazyArray)
    views = {"": selection} if single else selection
    return SelectionPlan(single, {name: (view, _pieces(view)) for name, view in views.items()})


def iter_by_chunk[S: Selection](selections: Iterable[S]) -> Iterator[tuple[int, S]]:
    """Yield `(position, selection)` so that neighbors share chunks, without reading.

    Selections are sorted by where each of their views starts in the chunk grid, source by
    source. The axis along which the views together cover the most chunks, relative to how
    many one view spans, varies slowest. This is a heuristic: finding the order that keeps
    the fewest chunks in use is a hard problem. Mappings come out as new dictionaries.
    """
    # A mapping is copied as it comes, so that its producer may reuse it and its views live on.
    items = [cast("S", dict(s)) if isinstance(s, Mapping) else s for s in selections]
    sources: dict[Any, _Extent] = {}
    corners = [[_corner(*used, sources) for used in _chunk_coords(item)] for item in items]
    for extent in sources.values():
        extent.rank_axes()
    keys = [sorted(extent.sort_key(low) for extent, low in corner) for corner in corners]
    for i in sorted(range(len(items)), key=keys.__getitem__):
        yield i, items[i]


@dataclass(slots=True, eq=False)
class _Extent:
    """The chunks that the views of one source cover along each axis."""

    number: int
    axes: Any
    """The axes, from the one that varies slowest."""

    lows: list[Any] = field(default_factory=list[Any])
    highs: list[Any] = field(default_factory=list[Any])

    def rank_axes(self) -> None:
        if len(self.lows) > 0:
            lows, highs = np.stack(self.lows), np.stack(self.highs)
            covered = highs.max(axis=0) - lows.min(axis=0) + 1
            self.axes = np.argsort(-covered / (highs - lows + 1).mean(axis=0), kind="stable")

    def sort_key(self, low: Any) -> tuple[int, ...]:
        return (self.number, *low[self.axes].tolist())


def _chunk_coords(selection: Selection) -> list[tuple[LazyArray, Any]]:
    """Each view of a selection and the indices of its chunks, one row for each."""
    if isinstance(selection, SelectionPlan):
        return [
            (
                view,
                np.array([piece.coords for piece in pieces if piece.coords is not None], np.intp),
            )
            for view, pieces in selection._views.values()
        ]
    views = [selection] if isinstance(selection, LazyArray) else selection.values()
    used: list[tuple[LazyArray, Any]] = []
    for view in views:
        grids = view._parts
        coords: Any = (
            [] if grids is None else plan_chunks(view.transform, grids).partition().chunk_coords()
        )
        used.append((view, coords))
    return used


def _corner(view: LazyArray, coords: Any, sources: dict[Any, _Extent]) -> tuple[_Extent, Any]:
    """The lowest chunk index of a view on each axis, noting what its source's views cover."""
    grids = view._parts
    ndim = 0 if grids is None else len(grids)
    extent = sources.setdefault(_Source.of(view), _Extent(len(sources), np.arange(ndim)))
    if len(coords) == 0:
        return extent, np.zeros(ndim, np.intp)
    extent.lows.append(coords.min(axis=0))
    extent.highs.append(coords.max(axis=0))
    return extent, extent.lows[-1]


@dataclass(frozen=True, slots=True, eq=False)
class _Source:
    """What views must have in common to share chunks, by identity.

    Comparing grids by value would cost as much as they have chunks, for every view.
    """

    array: Any
    reader: Any
    grids: Any

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _Source)
            and self.array is other.array
            and self.reader is other.reader
            and self.grids is other.grids
        )

    def __hash__(self) -> int:
        return hash((id(self.array), id(self.reader), id(self.grids)))

    @classmethod
    def of(cls, view: LazyArray) -> _Source:
        return cls(view.array, view.reader, view._parts)


@dataclass(frozen=True, slots=True, eq=False)
class _Piece:
    """The part of a view that comes from one chunk."""

    source: _Source | LazyArray
    """Where the chunk is, or the view itself if its source has no grid."""

    coords: tuple[int, ...] | None
    """The index of the chunk in the grid, or `None` without a grid."""

    chunk_domain: IndexDomain
    """The chunk in coordinates of the source array."""

    crop: tuple[slice, ...]
    """What to cut from the chunk first, to keep the cost to what the piece spans."""

    residual: IndexTransform
    """What to take from that."""

    out: tuple[Any, ...]
    """Where it goes in the view's values."""

    @property
    def key(self) -> Hashable:
        """Equal for pieces that come from the same chunk."""
        return self.source, self.coords

    def chunk(self) -> LazyArray:
        """The chunk as a view, to be read by a loader."""
        if isinstance(self.source, LazyArray):
            return self.source
        return LazyArray._derive(
            self.source.array,
            IndexTransform.identity(self.chunk_domain),
            self.source.grids,
            self.source.reader,
        )


def _pieces(view: LazyArray) -> list[_Piece]:
    """Plan a view: the chunks it needs and what it takes from each, without reading."""
    grids = view._parts
    if grids is None:
        # Without a grid there is nothing smaller than the source to share.
        whole = IndexTransform.from_shape(view.shape)
        return [_Piece(view, None, whole.domain, (), whole, ())]
    source = _Source.of(view)
    pieces: list[_Piece] = []
    for part in view.parts():
        crop, residual = _decompose_basic(part.projection.chunk_transform)
        domain = part.projection.chunk_domain
        pieces.append(_Piece(source, part.base_coords, domain, crop, residual, part.out_selection))
    return pieces


def _place(piece: _Piece, block: Any, out: Any) -> None:
    """Copy a piece from its loaded chunk to the array that collects the view's values."""
    out[(*piece.out, ...)] = _lower(block[(*piece.crop, ...)], piece.residual)


def _load(
    pieces: Iterable[_Piece], prefetch: int, executor: Executor | None
) -> Generator[Any, None, None]:
    """Yield the chunk of each piece, the next `prefetch` of them read early by an executor."""
    if executor is None:
        for piece in pieces:
            yield piece.chunk().result()
        return
    running: deque[Future[Any]] = deque()
    try:
        for piece in pieces:
            running.append(executor.submit(piece.chunk().result))
            if len(running) > prefetch:
                yield running.popleft().result()
        while len(running) > 0:
            yield running.popleft().result()
    finally:
        for future in running:
            future.cancel()


@dataclass(slots=True, eq=False)
class _Chunk:
    """A chunk with pieces still to copy. Its block is `None` until it is loaded."""

    uses: int = 0
    block: Any = None


def iter_values(
    selections: Iterable[Selection], *, prefetch: int = 0, executor: Executor | None = None
) -> Generator[Any, None, None]:
    """Yield the values of each selection, in the order given.

    All selections are planned first, which costs no reads but keeps a plan of each in
    memory. Every chunk is then loaded once, kept while a later selection needs it, and
    dropped as soon as its last piece is copied. An order that scatters the uses of a chunk
    can hold most chunks at once; the order of `iter_by_chunk` usually holds fewer. Sources
    without a grid have no chunks, and each view of one is read by itself.

    An `executor` reads chunks elsewhere, and the next `prefetch` chunks early. Closing the
    iterator cancels what has not started.
    """
    chunks: dict[Any, _Chunk] = {}
    first_uses: list[_Piece] = []
    planned: deque[SelectionPlan] = deque()
    for selection in selections:
        planned.append(plan_selection(selection))
        for _, pieces in planned[-1]._views.values():
            for piece in pieces:
                if piece.key not in chunks:
                    chunks[piece.key] = _Chunk()
                    first_uses.append(piece)
                chunks[piece.key].uses += 1
    blocks = _load(first_uses, prefetch, executor)
    try:
        while len(planned) > 0:
            yield _assemble(planned.popleft(), chunks, blocks)
    finally:
        blocks.close()


def _assemble(planned: SelectionPlan, chunks: dict[Any, _Chunk], blocks: Iterator[Any]) -> Any:
    values: dict[str, Any] = {}
    for name, (view, pieces) in planned._views.items():
        values[name] = view._output_buffer(view.shape)
        for piece in pieces:
            chunk = chunks[piece.key]
            if chunk.block is None:
                # Blocks come in the order in which first pieces come up here.
                chunk.block = next(blocks)
            _place(piece, chunk.block, values[name])
            chunk.uses -= 1
            if chunk.uses == 0:
                del chunks[piece.key]
    return values[""] if planned._single else values


@dataclass(slots=True, eq=False)
class _Target:
    """A view and where its values go."""

    view: LazyArray
    destination: Any
    missing: int
    """How many pieces are still to come."""

    buffer: Any = None
    """Collects the values for a `LazyArray` destination, which is written all at once."""

    def place(self, piece: _Piece, block: Any) -> None:
        lazy = isinstance(self.destination, LazyArray)
        if lazy and self.buffer is None:
            self.buffer = self.view._output_buffer(self.view.shape)
        _place(piece, block, self.buffer if lazy else self.destination)
        self.missing -= 1
        if lazy and self.missing == 0:
            self.destination.write(self.buffer)
            self.buffer = None


def iter_filled(
    pairs: Iterable[tuple[Selection, Any]], *, prefetch: int = 0, executor: Executor | None = None
) -> Generator[tuple[int, Any], None, None]:
    """Fill a destination for each selection, and yield `(position, destination)` when complete.

    The destination of a view is a NumPy array of its shape, which can be a region of a
    larger one, or a writable `LazyArray` view. The destination of a mapping of views is a
    mapping with the same names, one of its own for each selection. Only iterating reads and
    writes, so run it to the end to fill them all.

    Destinations complete in no particular order. That lets every chunk be loaded once,
    copied to all the destinations that need it and dropped. Where destinations overlap,
    which value stays is unspecified. Sources must not change meanwhile, so a destination
    must not share memory with one.

    Pieces go straight into a NumPy destination, converted to its dtype as by assignment. A
    `LazyArray` destination is written once, from a buffer, when it is complete. Regions
    that share a chunk of their array therefore each rewrite it. `prefetch` and `executor`
    are those of `iter_values`.
    """
    given = [(plan_selection(selection), destination) for selection, destination in pairs]
    for position, (planned, destination) in enumerate(given):
        for name, (view, _) in planned._views.items():
            own = destination if planned._single else destination[name]
            if own.shape != view.shape:
                raise ValueError(
                    f"destination {position}{name and f' of {name!r}'} has shape {own.shape}, "
                    f"not {view.shape}"
                )
    return _iter_filled(given, prefetch, executor)


def _iter_filled(
    given: Sequence[tuple[SelectionPlan, Any]], prefetch: int, executor: Executor | None
) -> Generator[tuple[int, Any], None, None]:
    missing = [0] * len(given)
    needed: dict[Any, list[tuple[int, _Target, _Piece]]] = {}
    for position, _ in iter_by_chunk(planned for planned, _ in given):
        planned, destination = given[position]
        for name, (view, pieces) in planned._views.items():
            own = destination if planned._single else destination[name]
            target = _Target(view, own, len(pieces))
            missing[position] += len(pieces)
            for piece in pieces:
                needed.setdefault(piece.key, []).append((position, target, piece))
        if missing[position] == 0:
            yield position, destination
    blocks = _load((pieces[0][2] for pieces in needed.values()), prefetch, executor)
    try:
        for pieces in needed.values():
            block = next(blocks)
            for position, target, piece in pieces:
                target.place(piece, block)
                missing[position] -= 1
                if missing[position] == 0:
                    yield position, given[position][1]
            del block  # not while the next chunk is loaded
    finally:
        blocks.close()


def read_stacked(
    selections: Sequence[Selection], *, prefetch: int = 0, executor: Executor | None = None
) -> Any:
    """Read selections of one shape into one array, stacked along a new first axis.

    Mappings of views give a dictionary with one stacked array for each name. As with
    `numpy.ma.stack`, different dtypes are promoted, and masks are kept. The result is a masked
    array if any source is. Every chunk is loaded once, as by `iter_filled`.

    Examples
    --------
    >>> import numpy as np
    >>> view = LazyArray(np.arange(6)).with_parts((2,))
    >>> read_stacked([view[4:6], view[1:3]])
    array([[4, 5],
           [1, 2]])
    """
    samples = [plan_selection(selection) for selection in selections]
    stacked = {
        name: _stack_buffer([sample._views[name][0] for sample in samples])
        for name in samples[0]._views
    }
    rows = [{name: stacked[name][i, ...] for name in s._views} for i, s in enumerate(samples)]
    pairs = [(s, row[""] if s._single else row) for s, row in zip(samples, rows, strict=True)]
    for _ in iter_filled(pairs, prefetch=prefetch, executor=executor):
        pass
    return stacked[""] if samples[0]._single else stacked


def _stack_buffer(views: list[LazyArray]) -> Any:
    """An array for the stacked values of views, of their common dtype."""
    shape = (len(views), *views[0].shape)
    dtypes = list(dict.fromkeys(np.dtype(view.dtype) for view in views))
    dtype = dtypes[0] if len(dtypes) == 1 else np.result_type(*dtypes)
    if any(isinstance(view.array, np.ma.MaskedArray) for view in views):
        return np.ma.masked_all(shape, dtype)
    return np.empty(shape, dtype)
