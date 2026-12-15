"""The iteration prototype: many views, any selection, shared chunks read once."""

from __future__ import annotations

import itertools
import pickle
import threading
import tracemalloc
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from zarr_indexing import LazyArray, ReadContext, basic_reader, iteration
from zarr_indexing.iteration import (
    iter_by_chunk,
    iter_filled,
    iter_values,
    plan_selection,
    read_stacked,
    select_together,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

ARRAY = np.arange(12 * 10).reshape(12, 10)


class CountingSource:
    """A chunked source that counts reads."""

    def __init__(self, array: np.ndarray[Any, Any], chunks: Any) -> None:
        self._array = array
        self.chunks = chunks
        self.shape = array.shape
        self.dtype = array.dtype
        self.reads = 0

    def __getitem__(self, key: Any) -> Any:
        self.reads += 1
        return self._array[key]


class WritableSource(CountingSource):
    """A source that counts writes too."""

    writes = 0

    def __setitem__(self, key: Any, value: Any) -> None:
        self.writes += 1
        self._array[key] = value


@st.composite
def selections(draw: st.DrawFn, view: LazyArray) -> LazyArray:
    """A basic, orthogonal or vectorized selection, sometimes of an earlier crop."""
    if draw(st.booleans()):
        view = view[draw(st.integers(0, 4)) :, draw(st.integers(0, 4)) :]
    rows, columns = view.shape
    step = draw(st.sampled_from([1, 2, -1]))
    index = st.lists(st.integers(0, rows - 1), min_size=1, max_size=5)
    kind = draw(st.sampled_from(["slice", "integer", "newaxis", "oindex", "vindex"]))
    if kind == "slice":
        return view[:: draw(st.integers(1, 3)), ::step]
    if kind == "integer":
        return view[draw(st.integers(0, rows - 1))]
    if kind == "newaxis":
        return view[None, :, draw(st.integers(0, columns - 1)) :]
    if kind == "oindex":
        return view.oindex[draw(index), ::step]
    points = draw(index)
    return view.vindex[points, [p % columns for p in points]]


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_iter_values_equal_reading_each_view(data: st.DataObject) -> None:
    """Any mix of selections over any sources gives what each view gives alone."""
    sources = [
        LazyArray(CountingSource(ARRAY, (4, 3))),
        LazyArray(CountingSource(ARRAY + 1000, None)),
        LazyArray(ARRAY).with_parts((5, 5)),
        LazyArray(np.ma.masked_equal(ARRAY % 7, 3)).with_parts((4, 5)),
    ]
    views = [
        data.draw(selections(data.draw(st.sampled_from(sources))))
        for _ in range(data.draw(st.integers(0, 8)))
    ]
    expected = [view.result() for view in views]
    for want, values in zip(expected, iter_values(views), strict=True):
        assert_same(values, want)
    ordered = dict(values_by_chunk(views))
    assert len(ordered) == len(views)
    separate = [np.ma.zeros(view.shape, int) for view in views]
    filled = dict(iter_filled(zip(views, separate, strict=True)))
    assert len(filled) == len(views)
    for i, want in enumerate(expected):
        assert_same(ordered[i], want)
        assert filled[i] is separate[i]
        assert_same(filled[i], want)


def values_by_chunk(selections: Any) -> Iterator[tuple[int, Any]]:
    """The values of selections in chunk order, with their positions."""
    ordered = list(iter_by_chunk(selections))
    values = iter_values(selection for _, selection in ordered)
    return zip([i for i, _ in ordered], values, strict=True)


def assert_same(values: Any, expected: Any) -> None:
    np.testing.assert_array_equal(np.ma.getmaskarray(values), np.ma.getmaskarray(expected))
    np.testing.assert_array_equal(np.ma.filled(values, -1), np.ma.filled(expected, -1))


def test_mapping_of_views_is_one_selection() -> None:
    """Arrays read together share chunks with each other, as with an input and a target."""
    source = CountingSource(np.arange(20), (10,))
    series = LazyArray(source)
    samples = iter_values({"input": series[t], "target": series[t + 2]} for t in range(18))
    for t, sample in enumerate(samples):
        assert (int(sample["input"]), int(sample["target"])) == (t, t + 2)
    assert source.reads == 2


def test_a_mapping_may_be_reused_for_the_next_selection() -> None:
    """A selection is taken when it is planned, not when its values are asked for."""
    view = LazyArray(CountingSource(np.arange(3), (1,)))
    assert [list(sample) for sample in iter_values(_reused(view))] == [["k0"], ["k1"], ["k2"]]


def _reused(view: LazyArray) -> Iterator[dict[str, LazyArray]]:
    sample: dict[str, LazyArray] = {}
    for i in range(3):
        sample.clear()
        sample[f"k{i}"] = view[i]
        yield sample


def test_chunks_are_shared_by_all_selections_in_the_order_given() -> None:
    source = CountingSource(np.arange(12), (4,))
    view = LazyArray(source)
    order = [0, 4, 0, 4, 8, 8, 0]
    got = [values.tolist() for values in iter_values(view[i : i + 2] for i in order)]
    assert got == [[i, i + 1] for i in order]
    assert source.reads == 3


@pytest.mark.parametrize("by_chunk", [False, True])
def test_windows_of_an_endless_sampler(by_chunk: bool) -> None:
    """`itertools.batched` windows the selections, and each window loads its chunks once."""
    source = CountingSource(np.arange(8), (4,))
    view = LazyArray(source)
    sampler = (view[i * 3 % 8] for i in itertools.count())
    got: list[tuple[int, int]] = []
    for start, window in zip(range(0, 40, 8), itertools.batched(sampler, 8), strict=False):
        values = values_by_chunk(window) if by_chunk else enumerate(iter_values(window))
        got += [(start + i, int(value)) for i, value in values]
    assert sorted(got) == [(i, i * 3 % 8) for i in range(40)]
    assert source.reads == 10


def test_batches_are_itertools() -> None:
    view = LazyArray(CountingSource(ARRAY, (4, 5)))
    batches = [np.stack(b) for b in itertools.batched(iter_values(view[i] for i in range(12)), 5)]
    np.testing.assert_array_equal(np.concatenate(batches), ARRAY)


def test_views_share_chunks_of_one_source_grid_and_reader() -> None:
    """Views that differ in any of them do not mix up their chunks."""
    source = CountingSource(np.arange(8), (4,))
    view = LazyArray(source)
    other = LazyArray(CountingSource(np.arange(8) + 100, (4,)))
    doubling = view.with_reader(DoublingReader())
    views = [view[:2], view[2:4], other[:2], view.with_parts((2,))[:2], doubling[:2]]
    got = [values.tolist() for values in iter_values(views)]
    assert got == [[0, 1], [2, 3], [100, 101], [0, 1], [0, 2]]
    assert source.reads == 3


def test_zero_dimensional_sources_are_told_apart() -> None:
    """Their empty grids can be one object."""
    views = [LazyArray(CountingSource(np.array(i), ())) for i in range(3)]
    assert [int(value) for value in iter_values(views)] == [0, 1, 2]


class DoublingReader:
    """The basic reader with doubled values, so its use shows."""

    def read_into(self, source: Any, context: ReadContext, out: Any, /) -> None:
        basic_reader.read_into(source, context, out)
        out *= 2


class BlockSource(CountingSource):
    """A source whose blocks are tracked, to tell which are still in memory."""

    def __init__(self, array: np.ndarray[Any, Any], chunks: Any) -> None:
        super().__init__(array, chunks)
        self.most_alive = 0
        self._blocks: list[weakref.ref[Any]] = []

    def track(self, block: Any) -> Any:
        self._blocks.append(weakref.ref(block))
        self.most_alive = max(self.most_alive, sum(b() is not None for b in self._blocks))
        return block


@pytest.mark.parametrize("into", [False, True])
def test_chunks_of_one_selection_are_dropped_as_they_are_copied(
    into: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thin selection across many chunks must not hold them all."""
    source = BlockSource(np.arange(64 * 8).reshape(64, 8), (1, 8))
    place = iteration._place
    monkeypatch.setattr(
        iteration,
        "_place",
        lambda piece, block, out: place(piece, source.track(block), out),
    )
    column = LazyArray(source)[:, 0]
    if into:
        ((_, values),) = iter_filled([(column, np.empty(64, int))])
    else:
        (values,) = iter_values([column])
    np.testing.assert_array_equal(values, np.arange(64) * 8)
    assert source.most_alive == 1


def test_iter_by_chunk_visits_every_selection_once_in_chunk_order() -> None:
    view = LazyArray(CountingSource(np.arange(16), (4,)))
    views = [view[i : i + 1] for i in (12, 1, 8, 0, 13, 5)]
    assert [i for i, _ in iter_by_chunk(views)] == [1, 3, 5, 2, 0, 4]


@pytest.mark.parametrize(
    ("box", "order"),
    [
        ((1, 1), [0, 4, 1, 5, 2, 6, 3, 7]),
        ((2, 1), [0, 4, 1, 5, 2, 6, 3, 7]),
        ((1, 8), [0, 1, 2, 3, 4, 5, 6, 7]),
    ],
)
def test_iter_by_chunk_sweeps_along_the_longest_axis_in_boxes(
    box: tuple[int, int], order: list[int]
) -> None:
    """The slowest axis has the most chunks for each one a selection spans."""
    view = LazyArray(CountingSource(np.zeros((4, 8)), (2, 2)))
    views = [view[y : y + box[0], x : x + box[1]] for y in (0, 2) for x in (0, 2, 4, 6)]
    assert [i for i, _ in iter_by_chunk(views)] == order


@pytest.mark.parametrize("corner", [0, 1800])
@pytest.mark.parametrize("empty", [False, True])
def test_iter_by_chunk_ranks_axes_by_the_region_selected(corner: int, empty: bool) -> None:
    """Chunks that no selection covers do not count, nor does an empty selection."""
    view = LazyArray(CountingSource(np.zeros((8, 2000)), (2, 2)))
    views = [view[y, corner + x] for y in (0, 2, 4, 6) for x in (0, 2)]
    order = [i for i, _ in iter_by_chunk([*views, view[:, 3:3]] if empty else views)]
    assert [i for i in order if i < 8] == list(range(8))


def test_iter_by_chunk_sorts_by_the_start_of_each_selection() -> None:
    view = LazyArray(CountingSource(np.arange(16), (4,)))
    assert [i for i, _ in iter_by_chunk([view[8:9], view[0:16], view[4:5]])] == [1, 2, 0]


def test_iter_by_chunk_ignores_the_order_of_mapping_keys() -> None:
    a, b = (LazyArray(CountingSource(np.arange(16), (4,))) for _ in range(2))
    samples = [{"a": a[i], "b": b[i]} if i % 8 else {"b": b[i], "a": a[i]} for i in (12, 0, 8, 4)]
    assert [i for i, _ in iter_by_chunk(samples)] == [1, 3, 2, 0]


def test_a_mapping_may_be_reused_for_the_next_selection_by_chunk() -> None:
    """Mappings are copied as they come, before any are sorted."""
    view = LazyArray(CountingSource(np.arange(3), (1,)))
    got = values_by_chunk(_reused(view))
    assert [(i, list(sample)) for i, sample in got] == [(0, ["k0"]), (1, ["k1"]), (2, ["k2"])]


def test_iter_by_chunk_keeps_sources_together() -> None:
    a, b = (LazyArray(CountingSource(np.arange(8), (4,))) for _ in range(2))
    assert [i for i, _ in iter_by_chunk([a[0], b[0], a[4], b[4], a[1]])] == [0, 4, 2, 1, 3]


def test_values_in_chunk_order_load_each_chunk_once() -> None:
    source = CountingSource(ARRAY, (4, 5))
    view = LazyArray(source)
    order = np.random.default_rng(0).permutation(120).tolist()
    got = dict(values_by_chunk(view[i // 10, i % 10] for i in order))
    assert [int(got[k]) for k in range(120)] == [int(ARRAY[i // 10, i % 10]) for i in order]
    assert source.reads == 6


class RecordingExecutor(ThreadPoolExecutor):
    """A pool of one thread that counts submitted tasks."""

    def __init__(self) -> None:
        super().__init__(1)
        self.submitted = 0

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        self.submitted += 1
        return super().submit(fn, *args, **kwargs)


@pytest.mark.parametrize("prefetch", [0, 2])
def test_iter_values_prefetch_the_next_selections(prefetch: int) -> None:
    view = LazyArray(CountingSource(np.arange(10), (1,)))
    with RecordingExecutor() as executor:
        values = iter_values([view[i] for i in range(10)], prefetch=prefetch, executor=executor)
        next(values)
        assert executor.submitted == 1 + prefetch
        assert len(list(values)) == 9
        assert executor.submitted == 10


@pytest.mark.parametrize("prefetch", [0, 2])
def test_prefetch_counts_chunks_of_one_selection(
    prefetch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selection across many chunks has at most `prefetch` more of them on the way."""
    view = LazyArray(CountingSource(np.arange(20), (1,)))
    ahead: list[int] = []
    place = iteration._place
    with RecordingExecutor() as executor:
        monkeypatch.setattr(
            iteration,
            "_place",
            lambda *args: (ahead.append(executor.submitted - len(ahead)), place(*args)),
        )
        next(iter_values([view], prefetch=prefetch, executor=executor))
    assert max(ahead) == 1 + prefetch


def test_failed_write_cancels_prefetched_loads() -> None:
    """Even while the error, and with it the failed iteration's frame, is still referenced."""
    gate = threading.Event()
    source = GatedSource(np.arange(40), (4,), gate)
    destination = LazyArray(CountingSource(np.zeros(40), (4,)))  # has no `__setitem__`
    pairs = [(LazyArray(source)[i : i + 4], destination[i : i + 4]) for i in range(0, 40, 4)]
    with ThreadPoolExecutor(1) as executor:
        with pytest.raises(TypeError) as raised:
            list(iter_filled(pairs, prefetch=8, executor=executor))
        gate.set()
    assert raised.tb is not None
    assert source.reads <= 2


@pytest.mark.parametrize("prefetch", [0, 2])
def test_iter_filled_prefetches_the_next_chunks(prefetch: int) -> None:
    view = LazyArray(CountingSource(np.arange(40), (4,)))
    pairs = [(view[i : i + 4], np.empty(4, int)) for i in range(0, 40, 4)]
    with RecordingExecutor() as executor:
        filled = iter_filled(pairs, prefetch=prefetch, executor=executor)
        next(filled)
        assert executor.submitted == 1 + prefetch
        assert len(list(filled)) == 9


@pytest.mark.parametrize("into", [False, True])
def test_an_error_thrown_in_cancels_prefetched_loads(into: bool) -> None:
    """Even while the error, and with it the iteration's frame, is still referenced."""
    gate = threading.Event()
    source = GatedSource(np.arange(40), (4,), gate)
    views = [LazyArray(source)[i : i + 4] for i in range(0, 40, 4)]
    with ThreadPoolExecutor(1) as executor:
        values: Any = (
            iter_filled([(v, np.empty(4, int)) for v in views], prefetch=8, executor=executor)
            if into
            else iter_values(views, prefetch=8, executor=executor)
        )
        next(values)
        with pytest.raises(RuntimeError) as raised:
            values.throw(RuntimeError("stop"))
        gate.set()
    assert raised.tb is not None
    assert source.reads <= 2


@pytest.mark.parametrize("into", [False, True])
def test_closing_cancels_prefetched_loads(into: bool) -> None:
    """After an early stop only what had started keeps running."""
    gate = threading.Event()
    source = GatedSource(np.arange(40), (4,), gate)
    view = LazyArray(source)
    views = [view[i : i + 4] for i in range(0, 40, 4)]
    with ThreadPoolExecutor(1) as executor:
        values: Any = (
            iter_filled([(v, np.empty(4, int)) for v in views], prefetch=8, executor=executor)
            if into
            else iter_values(views, prefetch=8, executor=executor)
        )
        next(values)
        values.close()
        gate.set()
    assert source.reads <= 2


class GatedSource(CountingSource):
    """A source whose reads after the first wait for a gate."""

    def __init__(self, array: Any, chunks: Any, gate: threading.Event) -> None:
        super().__init__(array, chunks)
        self._gate = gate

    def __getitem__(self, key: Any) -> Any:
        if self.reads > 0:
            self._gate.wait(10)
        return super().__getitem__(key)


def test_iter_filled_regions_of_one_array() -> None:
    """Rows of one array are destinations, and each chunk is loaded once whatever the order."""
    source = CountingSource(ARRAY, (4, 5))
    view = LazyArray(source)
    corners = np.random.default_rng(0).integers(0, 6, (30, 2)).tolist()
    out = np.full((30, 4, 4), -1)
    pairs = zip([view[y : y + 4, x : x + 4] for y, x in corners], out, strict=True)
    for i, region in iter_filled(pairs):
        y, x = corners[i]
        np.testing.assert_array_equal(region, ARRAY[y : y + 4, x : x + 4])
        np.testing.assert_array_equal(out[i], region)
    assert source.reads == 6


def test_iter_filled_loads_chunks_in_chunk_order() -> None:
    view = LazyArray(CountingSource(np.arange(16), (4,)))
    pairs = [(view[i : i + 2], np.empty(2, int)) for i in (12, 0, 8, 4)]
    assert [i for i, _ in iter_filled(pairs)] == [1, 3, 2, 0]


def test_iter_filled_yields_empty_selections() -> None:
    view = LazyArray(CountingSource(np.arange(8), (4,)))
    pairs = [(view[2:2], np.empty(0)), (view[0:2], np.empty(2))]
    assert sorted(i for i, _ in iter_filled(pairs)) == [0, 1]


def test_iter_filled_scalar_destinations() -> None:
    """0-d views of an array are destinations for scalar selections."""
    view = LazyArray(CountingSource(np.arange(6), (2,)))
    out = np.zeros(6)
    list(iter_filled((view[i], out[i, ...]) for i in range(6)))
    assert out.tolist() == list(range(6))


@pytest.mark.parametrize("chunks", [(2,), None])
def test_iter_filled_of_scalars_raises(chunks: Any) -> None:
    """The scalars that iterating an array yields cannot take a value."""
    view = LazyArray(CountingSource(np.arange(6), chunks))
    with pytest.raises(TypeError, match="item assignment"):
        list(iter_filled(zip([view[i] for i in range(6)], np.zeros(6), strict=True)))


def test_iter_filled_drops_a_chunk_before_loading_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks: list[weakref.ref[Any]] = []
    alive: list[int] = []
    chunk = iteration._Piece.chunk
    place = iteration._place
    monkeypatch.setattr(
        iteration._Piece,
        "chunk",
        lambda self: (alive.append(sum(b() is not None for b in blocks)), chunk(self))[1],
    )
    monkeypatch.setattr(
        iteration,
        "_place",
        lambda piece, block, out: (blocks.append(weakref.ref(block)), place(piece, block, out)),
    )
    view = LazyArray(CountingSource(np.arange(12), (4,)))
    list(iter_filled([(view[:], np.empty(12))]))
    assert alive == [0, 0, 0]


@pytest.mark.parametrize("key", [np.s_[::-1, 3:5], np.s_[::3, 3:5]])
def test_copying_costs_what_a_piece_spans(key: Any) -> None:
    """A thin selection must not process the whole chunk it comes from."""
    view = LazyArray(CountingSource(np.zeros((4, 1 << 20), "u1"), (4, 1 << 20)))[key]
    (piece,) = iteration._pieces(view)
    block = piece.chunk().result()
    out = np.empty(view.shape, "u1")
    tracemalloc.start()
    iteration._place(piece, block, out)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1 << 16


def test_iter_filled_lazy_destinations() -> None:
    """A region of another array is written once, when all of its values are there."""
    target = WritableSource(np.zeros((12, 10), "i1"), (12, 10))
    view, destination = LazyArray(CountingSource(ARRAY, (4, 5))), LazyArray(target)
    pairs = [(view[y : y + 6, ::-1], destination[y : y + 6]) for y in (0, 6)]
    for _, region in iter_filled(pairs):
        assert isinstance(region, LazyArray)
    np.testing.assert_array_equal(target._array, ARRAY[:, ::-1])
    assert target.writes == 2


def test_iter_filled_frees_the_buffer_of_a_written_destination() -> None:
    """Destinations written earlier take no memory while later ones are filled."""
    n, size = 20, 100_000
    view = LazyArray(CountingSource(np.zeros(n * size), (size,)))
    target = LazyArray(WritableSource(np.zeros(n * size), (size,)))
    regions = [slice(i * size, (i + 1) * size) for i in range(n)]
    tracemalloc.start()
    list(iter_filled([(view[region], target[region]) for region in regions]))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 6 * size * 8


def test_iter_filled_of_mappings() -> None:
    """A sample is complete, and yielded, once all of its arrays are."""
    source = CountingSource(np.arange(20), (10,))
    series = LazyArray(source)
    samples = [{"x": series[t], "y": series[t : t + 2]} for t in range(18)]
    x, y = np.empty(18), np.empty((18, 2))
    rows = [{"x": x[t, ...], "y": y[t]} for t in range(18)]
    for t, row in iter_filled(zip(samples, rows, strict=True)):
        assert row is rows[t]
        assert (row["x"], row["y"].tolist()) == (t, [t, t + 1])
    assert x.tolist() == list(range(18))
    assert source.reads == 2


def test_iter_filled_of_mappings_with_lazy_destinations() -> None:
    target = WritableSource(np.zeros(8), (8,))
    view = LazyArray(CountingSource(np.arange(8), (2,)))
    destinations = {"low": LazyArray(target)[:4], "high": LazyArray(target)[4:]}
    list(iter_filled([({"low": view[:4], "high": view[4:]}, destinations)]))
    assert target._array.tolist() == list(range(8))
    assert target.writes == 2


@pytest.mark.parametrize("masked", [False, True])
def test_read_stacked(masked: bool) -> None:
    """Views give one array and mappings one for each name, with masks and 0-d views."""
    array = np.ma.masked_equal(ARRAY, 25) if masked else ARRAY
    view = LazyArray(array).with_parts((4, 5))
    corners = [(0, 0), (6, 4), (2, 3)]
    boxes = [view[y : y + 4, x : x + 4] for y, x in corners]
    expected = np.ma.stack([np.ma.asarray(box.result()) for box in boxes])
    assert_same(read_stacked(boxes), expected)
    stacked = read_stacked(
        [{"box": view[y : y + 4, x : x + 4], "at": view[y, x]} for y, x in corners]
    )
    assert_same(stacked["box"], expected)
    assert_same(stacked["at"], np.ma.stack([array[y, x] for y, x in corners]))


@pytest.mark.parametrize(
    "arrays",
    [
        [np.array([1, 2]), np.array([0.5, 1.5])],
        [np.array(["a", "b"]), np.array(["ccc", "d"])],
        [np.array([1, 2]), np.ma.array([3, -999], mask=[False, True])],
        [np.ma.array([3, -999], mask=[False, True]), np.array([1, 2])],
        [np.array([1, 2], "u1"), np.array([-1, 300])],
        [np.array([b"ab", b"c"]), np.array(["ab", "c"])],
        [np.array(["2000-01-01"], "M8[D]"), np.array(["2000-01-02"], "M8[ns]")],
    ],
)
def test_read_stacked_promotes_like_stack(arrays: list[Any]) -> None:
    """Nothing is truncated or unmasked, whichever selection comes first."""
    got = read_stacked([LazyArray(array).with_parts((1,)) for array in arrays])
    expected = np.ma.stack(arrays) if any(np.ma.isMA(a) for a in arrays) else np.stack(arrays)
    assert got.dtype == expected.dtype
    assert np.ma.isMA(got) == np.ma.isMA(expected)
    assert got.tolist() == expected.tolist()


@pytest.mark.parametrize("later", [{"a": 0}, {"a": 0, "b": 0, "c": 0}], ids=["fewer", "more"])
def test_read_stacked_of_different_names_raises(later: dict[str, int]) -> None:
    view = LazyArray(ARRAY).with_parts((4, 5))
    samples = [{"a": view[0], "b": view[1]}, {name: view[i] for name, i in later.items()}]
    with pytest.raises(KeyError):
        read_stacked(samples)


@pytest.mark.parametrize("value", [np.array("abc"), np.array(b"ab"), np.array(None, object)])
def test_zero_dimensional_chunks_of_any_dtype(value: Any) -> None:
    view = LazyArray(CountingSource(value, ()))
    assert next(iter_values([view])).tolist() == value.tolist()
    assert read_stacked([view[None], view[None]]).tolist() == [[value.tolist()]] * 2


def test_iter_filled_takes_a_mapping_its_producer_reuses() -> None:
    view = LazyArray(CountingSource(np.arange(3), (1,)))
    out = np.empty(3)
    rows = (dict.fromkeys((f"k{i}",), out[i, ...]) for i in range(3))
    list(iter_filled(zip(_reused(view), rows, strict=True)))
    assert out.tolist() == [0, 1, 2]


def test_read_stacked_loads_each_chunk_once() -> None:
    source = CountingSource(ARRAY, (4, 5))
    view = LazyArray(source)
    with RecordingExecutor() as executor:
        read_stacked([view[i : i + 6, :6] for i in range(6)], prefetch=2, executor=executor)
    assert source.reads == 6
    assert executor.submitted == 6


def test_read_stacked_of_different_shapes_raises() -> None:
    view = LazyArray(ARRAY).with_parts((4, 5))
    with pytest.raises(ValueError, match="destination 1"):
        read_stacked([view[:2], view[:3]])


def test_iter_filled_another_shape_raises() -> None:
    """Raised by the call itself, before any iteration."""
    with pytest.raises(ValueError, match=r"destination 0 has shape \(1,\), not \(4,\)"):
        iter_filled([(LazyArray(np.arange(4)), np.zeros(1))])


def _named(array: Any, *names: str | None) -> LazyArray:
    return LazyArray(array).with_dim_names(names)


def _plannable() -> list[tuple[Any, int]]:
    """Selections of each kind, and how many chunks they need together."""
    view = LazyArray(CountingSource(ARRAY, (4, 5)))
    other = LazyArray(CountingSource(ARRAY, (4, 5)))
    boxes = [view[y : y + 4, x : x + 4] for y, x in [(6, 4), (0, 0), (2, 3)]]
    gathered = [view.oindex[[y, 0, y], [1, x]] for y, x in [(11, 9), (5, 2)]]
    whole = LazyArray(np.arange(6))
    return [
        (boxes, 6),
        (gathered, 5),
        ([{"box": box, "at": view[0, i]} for i, box in enumerate(boxes)], 6),
        ([{"a": view[0], "b": other[5]}, {"a": view[4], "b": other[0]}], 8),
        # Both axes cover two chunks, so the first one must decide the order.
        ([other[y, x] for y, x in [(5, 0), (0, 9)]], 2),
        ([view[3:3], view[3:3]], 0),
        ([whole[:2], whole[2:4]], 2),
    ]


@pytest.mark.parametrize(("selections", "chunks"), _plannable())
def test_planned_selections_act_like_the_selections(selections: Any, chunks: int) -> None:
    """In every function, and after being planned a second time."""
    planned = [plan_selection(plan_selection(selection)) for selection in selections]
    assert len(set().union(*(p.chunks for p in planned))) == chunks
    for got, expected in zip(iter_values(planned), iter_values(selections), strict=True):
        np.testing.assert_equal(got, expected)
    positions = [i for i, _ in iter_by_chunk(selections)]
    assert list(iter_by_chunk(planned)) == [(i, planned[i]) for i in positions]
    np.testing.assert_equal(read_stacked(planned), read_stacked(selections))


def test_planned_selections_are_not_planned_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """And planning them reads nothing, which is what makes them worth keeping."""
    source = CountingSource(np.arange(12), (4,))
    planned = [plan_selection(LazyArray(source)[i : i + 3]) for i in range(9)]
    assert source.reads == 0
    monkeypatch.delattr(iteration, "_pieces")
    monkeypatch.delattr(iteration, "plan_chunks")
    assert read_stacked([sample for _, sample in iter_by_chunk(planned)]).shape == (9, 3)


def test_chunk_keys_keep_their_source() -> None:
    """Otherwise a later source at the same address would pass for an earlier one."""
    source = CountingSource(np.arange(4), (2,))
    reference = weakref.ref(source)
    chunks = plan_selection(LazyArray(source)).chunks
    del source
    assert len(chunks) == 2
    assert reference() is not None


@settings(deadline=None)
@given(data=st.data())
def test_planned_selections_have_the_same_chunk_order(data: st.DataObject) -> None:
    """Whichever axis, view or piece decides the order."""
    views = [LazyArray(CountingSource(ARRAY, chunks)) for chunks in [(4, 5), (3, 2)]]
    n = data.draw(st.integers(1, 5))
    samples = [
        {
            name: view[3:3] if data.draw(st.booleans()) else data.draw(selections(view))
            for name, view in zip("ab", views, strict=True)
        }
        for _ in range(n)
    ]
    order = [i for i, _ in iter_by_chunk(samples)]
    assert [i for i, _ in iter_by_chunk(map(plan_selection, samples))] == order


def test_pickled_plans_share_chunks() -> None:
    """Plans pickled together share their copy of the source, with new views of it too."""
    view = LazyArray(CountingSource(np.arange(12), (4,)))
    planned = pickle.loads(pickle.dumps([plan_selection(view[i : i + 3]) for i in range(9)]))
    assert read_stacked(planned).tolist() == [[i, i + 1, i + 2] for i in range(9)]
    copied = planned[0]._views[""][0]
    assert copied.array.reads == 3
    assert plan_selection(copied).chunks == planned[0].chunks
    assert planned[0].chunks.isdisjoint(plan_selection(view[:3]).chunks)


def test_a_mapping_may_be_reused_after_planning() -> None:
    view = LazyArray(ARRAY).with_parts((4, 5))
    sample = {"a": view[0]}
    planned = plan_selection(sample)
    sample["a"] = view[1]
    (values,) = iter_values([planned])
    np.testing.assert_array_equal(values["a"], ARRAY[0])


IMAGE = np.arange(2 * 6 * 8).reshape(2, 6, 8)


def test_select_together() -> None:
    """Each view is selected along the dimensions it has, in its own order."""
    views = {
        "image": _named(IMAGE, "c", "y", "x"),
        "turned": _named(IMAGE.transpose(2, 0, 1), "x", "c", "y"),
        "row": _named(np.arange(6), "y"),
        "scale": LazyArray(np.array(2.0)),
        "other": _named(np.arange(3), "z"),
    }
    region = {"y": slice(1, 4), "x": slice(2, None), "c": 1}
    sample = {name: view.result() for name, view in select_together(views, region).items()}
    np.testing.assert_array_equal(sample["image"], IMAGE[1, 1:4, 2:])
    np.testing.assert_array_equal(sample["turned"], IMAGE[1, 1:4, 2:].T)
    assert sample["row"].tolist() == [1, 2, 3]
    assert sample["scale"] == 2
    assert sample["other"].tolist() == [0, 1, 2]


def test_select_together_of_an_unnamed_view_raises() -> None:
    with pytest.raises(ValueError, match="'a' has no dimension names"):
        select_together({"a": LazyArray(IMAGE)}, {"y": 0})


def test_select_together_with_a_dimension_no_view_has_raises() -> None:
    """A misspelled name would otherwise select nothing and return whole views."""
    with pytest.raises(ValueError, match=r"no view has the dimensions \['why'\]"):
        select_together({"a": _named(np.arange(6), "y")}, {"why": 0})
