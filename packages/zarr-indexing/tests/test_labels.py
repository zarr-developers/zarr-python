"""Dimension labels: how they enter a `LazyArray`, survive indexing, and match domain keys.

The matching rules are those TensorStore documents for
`IndexDomain.__getitem__(other: IndexDomain)`. Expected values are written out,
and the `*_agrees_with_tensorstore` tests check them against TensorStore when it is installed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from zarr_indexing import (
    ArrayMap,
    BoundsCheckError,
    DimensionMap,
    IndexDomain,
    IndexTransform,
    LazyArray,
    unit_step_reader,
)

if TYPE_CHECKING:
    from collections.abc import Callable

type Labels = tuple[str, ...] | None


class _Name(str):
    """A label whose `str()` is not its text, as for a member of `class E(str, Enum)`."""

    __slots__ = ()

    def __str__(self) -> str:
        return f"_Name.{self.upper()}"


def _view(shape: tuple[int, ...], labels: Labels) -> LazyArray:
    source = np.arange(np.prod(shape), dtype="int64").reshape(shape)
    return LazyArray.from_numpy(source).with_dim_names(labels)


# (id, view labels, key labels, key min, key max, result labels, result min, result max)
MATCH_CASES: list[
    tuple[
        str,
        Labels,
        Labels,
        tuple[int, ...],
        tuple[int, ...],
        Labels,
        tuple[int, ...],
        tuple[int, ...],
    ]
] = [
    ("both unlabeled", None, None, (2, 0), (4, 8), None, (2, 0), (4, 8)),
    ("key unlabeled", ("y", "x"), None, (2, 0), (4, 8), ("y", "x"), (2, 0), (4, 8)),
    ("view unlabeled", None, ("y", "x"), (2, 0), (4, 8), ("y", "x"), (2, 0), (4, 8)),
    ("same order", ("y", "x"), ("y", "x"), (2, 0), (4, 8), ("y", "x"), (2, 0), (4, 8)),
    ("permuted", ("y", "x"), ("x", "y"), (2, 0), (4, 6), ("y", "x"), (0, 2), (6, 4)),
    ("subset", ("y", "x"), ("x",), (2,), (4,), ("y", "x"), (0, 2), (6, 4)),
    ("partly labeled", ("", "x"), ("x", ""), (2, 1), (4, 6), ("", "x"), (1, 2), (6, 4)),
    ("no names at all", ("", ""), ("y", "x"), (2, 0), (4, 8), ("y", "x"), (2, 0), (4, 8)),
]

# (id, view labels, key labels) for keys no matching rule accepts
REJECTED: list[tuple[str, Labels, Labels]] = [
    ("unknown label", ("y", "x"), ("q", "x")),
    ("unpaired unlabeled", ("y", "x"), ("", "x")),
    ("subset with unlabeled", ("", "y", "x"), ("", "x")),
    ("unlabeled rank mismatch", ("y", "x"), None),
    ("more dimensions than the view", ("y", "x"), ("y", "x", "z")),
]

# (one domain's labels, the other's, the intersection's)
MERGE_CASES: list[tuple[Labels, Labels, Labels]] = [
    (("y", "x"), ("y", "x"), ("y", "x")),
    (("y", "x"), None, ("y", "x")),
    (None, ("y", "x"), ("y", "x")),
    (("y", ""), ("", "x"), ("y", "x")),
    (None, None, None),
]


def _ts_labels(labels: Labels, rank: int) -> tuple[str, ...]:
    return ("",) * rank if labels is None else labels


def _ts_domain(ts: Any, lo: tuple[int, ...], hi: tuple[int, ...], labels: Labels) -> Any:
    return ts.IndexDomain(inclusive_min=lo, exclusive_max=hi, labels=_ts_labels(labels, len(lo)))


@pytest.mark.parametrize(
    ("view_labels", "key_labels", "key_lo", "key_hi", "labels", "lo", "hi"),
    [c[1:] for c in MATCH_CASES],
    ids=[c[0] for c in MATCH_CASES],
)
def test_domain_key_matches_axes_by_label(
    view_labels: Labels,
    key_labels: Labels,
    key_lo: tuple[int, ...],
    key_hi: tuple[int, ...],
    labels: Labels,
    lo: tuple[int, ...],
    hi: tuple[int, ...],
) -> None:
    """A domain key restricts the axes its labels name, and the view keeps its axis order."""
    view = _view((6, 8), view_labels)
    result = view[IndexDomain(key_lo, key_hi, labels=key_labels)]
    assert result.transform.domain == IndexDomain(lo, hi, labels=labels)
    expected = np.arange(48).reshape(6, 8)[lo[0] : hi[0], lo[1] : hi[1]]
    np.testing.assert_array_equal(result.result(), expected)


def test_domain_key_accepts_the_views_own_repeated_labels() -> None:
    """Zarr allows repeated dimension names, so a view's own domain must still select it."""
    view = _view((6, 8), ("x", "x"))
    np.testing.assert_array_equal(view[view.transform.domain].result(), view.result())


def test_domain_key_matches_after_slicing() -> None:
    """Slicing keeps labels, so a later domain key still finds its axes by name."""
    view = _view((6, 8), ("y", "x"))[1:5]
    result = view[IndexDomain((2, 1), (4, 3), labels=("x", "y"))]
    assert result.transform.domain == IndexDomain((1, 2), (3, 4), labels=("y", "x"))


def test_domain_key_assignment_matches_by_label() -> None:
    """Assignment through a labeled domain writes the axes the labels name."""
    source = np.zeros((6, 8), dtype=int)
    view = LazyArray.from_numpy(source).with_dim_names(("y", "x"))
    view[IndexDomain((7,), (8,), labels=("x",))] = 1
    expected = np.zeros((6, 8), dtype=int)
    expected[:, 7] = 1
    np.testing.assert_array_equal(source, expected)


def test_domain_key_unknown_label_raises() -> None:
    with pytest.raises(IndexError, match="label 'q' does not match"):
        _view((6, 8), ("y", "x"))[IndexDomain((0, 0), (1, 1), labels=("q", "x"))]


def test_domain_key_ambiguous_label_raises() -> None:
    with pytest.raises(IndexError, match="label 'x' names more than one"):
        _view((6, 8), ("x", "x"))[IndexDomain((0,), (1,), labels=("x",))]


def test_domain_key_repeating_a_label_raises() -> None:
    with pytest.raises(IndexError, match="label 'x' is repeated"):
        _view((6, 8), ("y", "x"))[IndexDomain((0, 0), (1, 1), labels=("x", "x"))]


def test_domain_key_unpaired_unlabeled_axis_raises() -> None:
    with pytest.raises(IndexError, match="more unlabeled dimensions"):
        _view((6, 8), ("y", "x"))[IndexDomain((0, 0), (1, 1), labels=("", "x"))]


def test_domain_key_subset_with_unlabeled_axis_raises() -> None:
    with pytest.raises(ValueError, match="rank 2 does not match view rank 3"):
        _view((2, 3, 4), ("", "y", "x"))[IndexDomain((0, 0), (1, 1), labels=("", "x"))]


def test_domain_key_unlabeled_rank_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="rank 1 does not match view rank 2"):
        _view((6, 8), ("y", "x"))[IndexDomain((0,), (1,))]


def test_domain_key_bounds_are_checked_on_the_matched_axis() -> None:
    """`x` has extent 8 and `y` 6: a range valid for `x` is out of bounds on `y`."""
    key = IndexDomain((0, 7), (6, 8), labels=("x", "y"))
    with pytest.raises(BoundsCheckError, match="dimension 0"):
        _view((6, 8), ("y", "x"))[key]


# (id, selection, resulting labels), applied to a (t, y, x) transform
PROPAGATION_CASES: list[tuple[str, Callable[[Any], Any], Labels]] = [
    ("slice", lambda t: t[1:3, ::2, :], ("t", "y", "x")),
    ("reversed", lambda t: t[:, ::-1], ("t", "y", "x")),
    ("integer", lambda t: t[1], ("y", "x")),
    ("all integers", lambda t: t[1, 2, 3], None),
    ("newaxis", lambda t: t[None, :, 0], ("", "t", "x")),
    ("oindex", lambda t: t.oindex[[0, 1], :, [1, 2]], ("", "y", "")),
    ("oindex everywhere", lambda t: t.oindex[[0, 1], [0, 1], [1, 2]], None),
    ("vindex adjacent", lambda t: t.vindex[:, [0, 1], [1, 2]], ("t", "")),
    ("vindex separated", lambda t: t.vindex[[0, 1], :, [1, 2]], ("", "y")),
    ("vindex grid", lambda t: t.vindex[[[0, 1]], :, [[1, 2]]], ("", "", "y")),
    ("oindex then slice", lambda t: t.oindex[[0, 1], :, :][:, 1:3], ("", "y", "x")),
    ("oindex then oindex", lambda t: t.oindex[[0, 1], :, :].oindex[:, :, [1, 2]], ("", "y", "")),
]


@pytest.mark.parametrize(
    ("select", "labels"), [c[1:] for c in PROPAGATION_CASES], ids=[c[0] for c in PROPAGATION_CASES]
)
def test_indexing_propagates_labels(select: Callable[[Any], Any], labels: Labels) -> None:
    """A kept axis keeps its label; a new or array-indexed axis has none."""
    domain = IndexDomain((0, 0, 0), (4, 8, 8), labels=("t", "y", "x"))
    assert select(IndexTransform.identity(domain)).domain.labels == labels


def test_domain_key_pairs_unlabeled_dimensions_in_order() -> None:
    """With labels `("x", "", "", "y")`, the key's unlabeled dimensions match left to right."""
    view = _view((10, 10, 10, 10), ("x", "", "", "y"))
    result = view[IndexDomain((1, 2, 3, 4), (6, 7, 8, 9), labels=("y", "", "x", ""))]
    expected = IndexDomain((3, 2, 4, 1), (8, 7, 9, 6), labels=("x", "", "", "y"))
    assert result.transform.domain == expected


def _literal(view: LazyArray) -> IndexTransform:
    return IndexTransform.identity(view.transform.domain)


_POINTS = np.array([0, 3, 1])
_GRID = np.array([[0, 3], [1, 2]])

# (id, selection of a (t, y, x) view, labels given to it, labels its parts have)
PART_CASES: list[tuple[str, Callable[[LazyArray], LazyArray], Labels, Labels]] = [
    ("box", lambda v: v[1:, ::2], ("t", "y", "x"), ("t", "y", "x")),
    ("oindex", lambda v: v.oindex[:, [3, 0], :], ("t", "s", "x"), ("t", "s", "x")),
    ("vindex points", lambda v: v[_literal(v).vindex[:, _POINTS, _POINTS]], ("t", "p"), ("p", "t")),
    (
        "vindex grid",
        lambda v: v[_literal(v).vindex[:, _GRID, _GRID]],
        ("t", "a", "b"),
        ("", "t"),
    ),
    ("vindex grid only", lambda v: v[0][_literal(v[0]).vindex[_GRID, _GRID]], ("a", "b"), None),
    (
        "two residual dimensions",
        lambda v: v[None][_literal(v[None]).vindex[:, :, _POINTS, _POINTS]],
        ("n", "t", "p"),
        ("p", "n", "t"),
    ),
]


@pytest.mark.parametrize(
    ("select", "labels", "part_labels"), [c[1:] for c in PART_CASES], ids=[c[0] for c in PART_CASES]
)
def test_parts_keep_labels(
    select: Callable[[LazyArray], LazyArray], labels: Labels, part_labels: Labels
) -> None:
    """A part's dimension keeps the label of the one view dimension it is a subset of."""
    view = select(_view((4, 4, 4), None).with_parts((2, 2, 2)))
    labeled = view.with_dim_names(labels)
    parts = list(labeled.parts())
    assert {part.view.transform.domain.labels for part in parts} == {part_labels}
    for part, plain in zip(parts, view.parts(), strict=True):
        np.testing.assert_array_equal(part.view.result(), plain.view.result())
    np.testing.assert_array_equal(labeled.result(parts=parts), view.result())


def test_domain_key_on_a_part_matches_by_label() -> None:
    view = _view((8, 8), ("y", "x")).with_parts((4, 4))
    key = IndexDomain((0, 2), (1, 4), labels=("x", "y"))
    np.testing.assert_array_equal(next(view.parts()).view[key].result(), view[key].result())


@pytest.mark.parametrize(
    ("selection", "labels"),
    [
        ((slice(1, 3), slice(None), slice(None)), ("t", "y", "x")),
        ((slice(None), _POINTS, _POINTS), ("p", "t")),
        ((slice(None), _GRID, _GRID), ("", "t")),
    ],
)
def test_transform_intersect_carries_labels(selection: Any, labels: Labels) -> None:
    """A collapsed block keeps the label of a single dimension, as a part's does."""
    domain = IndexDomain((0, 0, 0), (4, 4, 4))
    selected = IndexTransform.identity(domain).vindex[selection]
    names = {2: ("t", "p"), 3: ("t", "y", "x")}[selected.input_rank]
    labeled = replace(selected, domain=replace(selected.domain, labels=names))
    result = labeled.intersect(domain)
    assert result is not None
    assert result[0].domain.labels == labels


def test_transform_intersect_without_a_block_dimension_keeps_labels() -> None:
    """An index array that varies over no dimension adds none to the result."""
    transform = IndexTransform(
        IndexDomain((0,), (4,), labels=("t",)), (DimensionMap(0), ArrayMap(np.array([2])))
    )
    result = transform.intersect(IndexDomain((0, 0), (4, 4)))
    assert result is not None
    assert result[0].domain.labels == ("t",)


@pytest.mark.parametrize(("a", "b", "merged"), MERGE_CASES)
def test_intersect_merges_labels(a: Labels, b: Labels, merged: Labels) -> None:
    result = IndexDomain((0, 0), (4, 8), labels=a).intersect(IndexDomain((1, 1), (6, 6), labels=b))
    assert result == IndexDomain((1, 1), (4, 6), labels=merged)


def test_intersect_mismatched_labels_raises() -> None:
    a = IndexDomain((0, 0), (4, 4), labels=("y", "x"))
    with pytest.raises(ValueError, match="dimension labels do not match"):
        a.intersect(IndexDomain((0, 0), (4, 4), labels=("x", "y")))


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        (("", ""), None),
        ((None, None), None),
        (("y", None), ("y", "")),
        (["y", "x"], ("y", "x")),
        ((np.str_("y"), "x"), ("y", "x")),
        ((_Name("y"), _Name("x")), ("y", "x")),
    ],
)
def test_domain_labels_are_canonical(given: Any, stored: Labels) -> None:
    domain = IndexDomain((0, 0), (4, 8), labels=given)
    assert repr(domain.labels) == repr(stored)
    assert hash(domain) == hash(IndexDomain((0, 0), (4, 8), labels=stored))


def test_domain_methods_keep_labels() -> None:
    domain = IndexDomain((0, 0), (4, 8), labels=("y", "x"))
    assert domain.narrow((slice(1, 3),)).labels == ("y", "x")
    assert domain.translate((1, 1)).labels == ("y", "x")


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (("y", "x"), ("y", "x")),
        (["y", None], ("y", "")),
        ((None, None), None),
        (("", ""), None),
        (None, None),
        (("x", "x"), ("x", "x")),
    ],
)
def test_with_dim_names(labels: Any, expected: Labels) -> None:
    """`with_dim_names` names the view's axes in order and changes nothing else."""
    source = np.arange(48, dtype="int64").reshape(6, 8)
    view = LazyArray(source).with_reader(unit_step_reader).with_parts((2, 2))[1:, ::2]
    labeled = view.with_dim_names(labels)
    assert labeled.transform.domain.labels == expected
    assert labeled.transform.output == view.transform.output
    assert labeled.reader is unit_step_reader
    assert view.dim_names is None  # the original view is unchanged
    assert [p.base_coords for p in labeled.parts()] == [p.base_coords for p in view.parts()]
    np.testing.assert_array_equal(labeled.result(), view.result())


def test_with_dim_names_names_an_array_indexed_axis() -> None:
    view = _view((6, 8), ("y", "x")).oindex[[3, 1], :]
    assert view.with_dim_names(("sample", "x")).transform.domain.labels == ("sample", "x")


def test_with_dim_names_wrong_length_raises() -> None:
    with pytest.raises(ValueError, match="same length as dimensions"):
        _view((6, 8), None).with_dim_names(("y",))


def test_with_dim_names_rejects_a_bare_string() -> None:
    with pytest.raises(TypeError, match="list or tuple"):
        _view((6, 8), None).with_dim_names(cast("Any", "yx"))


def test_with_dim_names_rejects_a_set() -> None:
    """A set has no order to pair with dimensions."""
    with pytest.raises(TypeError, match="list or tuple"):
        _view((6, 8), None).with_dim_names(cast("Any", {"y", "x"}))


def test_with_dim_names_rejects_a_non_string_entry() -> None:
    with pytest.raises(TypeError, match="must be a str"):
        _view((6, 8), None).with_dim_names(cast("Any", (0, 1)))


class _Metadata:
    """A foreign metadata object advertising `dimension_names`."""

    def __init__(self, names: object) -> None:
        self.dimension_names = names


class _Source:
    """A NumPy-backed source with arbitrary metadata."""

    def __init__(self, metadata: object) -> None:
        self._array = np.arange(48).reshape(6, 8)
        self.metadata = metadata
        self.shape = self._array.shape
        self.dtype = self._array.dtype

    def __getitem__(self, key: Any) -> Any:
        return self._array[key]


@pytest.mark.parametrize(
    ("metadata", "labels"),
    [
        (_Metadata(("y", "x")), ("y", "x")),
        (_Metadata(["y", None]), ("y", "")),
        (_Metadata(("x", "x")), ("x", "x")),
        (_Metadata((None, None)), None),
        (_Metadata(None), None),
        (None, None),
        ({"dimension_names": ("y", "x")}, None),
        (_Metadata(("y",)), None),
        (_Metadata("yx"), None),
        (_Metadata((0, 1)), None),
    ],
)
def test_source_dimension_names_are_discovered(metadata: object, labels: Labels) -> None:
    """Usable names label the view; names that do not fit leave it unlabeled, never an error."""
    view = LazyArray(_Source(metadata))
    assert view.transform.domain == IndexDomain((0, 0), (6, 8), labels=labels)
    np.testing.assert_array_equal(view.result(), np.arange(48).reshape(6, 8))


class _RaisingMetadata:
    """Metadata whose names cannot be read."""

    @property
    def dimension_names(self) -> object:
        raise OSError("closed")


class _RaisingSource(_Source):
    """A source whose metadata cannot be read."""

    @property
    def metadata(self) -> object:
        raise OSError("closed")

    @metadata.setter
    def metadata(self, value: object) -> None:
        """Ignore the base class's assignment."""


@pytest.mark.parametrize("source", [_Source(_RaisingMetadata()), _RaisingSource(None)])
def test_unreadable_dimension_names_leave_the_view_unlabeled(source: _Source) -> None:
    assert LazyArray(source).transform.domain.labels is None


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_zarr_dimensions_match_by_name(zarr_format: int) -> None:
    """Zarr v3 names are read from the array; Zarr v2 stores none, so `with_dim_names` gives them."""
    zarr = pytest.importorskip("zarr")
    names = {"dimension_names": ("y", "x")} if zarr_format == 3 else {}
    array = zarr.create_array(
        {}, shape=(6, 8), chunks=(2, 2), dtype="i4", zarr_format=zarr_format, **names
    )
    array[:] = np.arange(48).reshape(6, 8)
    view = LazyArray(array)
    if zarr_format == 2:
        assert view.transform.domain.labels is None
        array.attrs["_ARRAY_DIMENSIONS"] = ["y", "x"]
        view = view.with_dim_names(array.attrs["_ARRAY_DIMENSIONS"])
    key = IndexDomain((2, 0), (4, 3), labels=("x", "y"))
    np.testing.assert_array_equal(view[key].result(), array[0:3, 2:4])
    assert view.with_dim_names(None).transform.domain.labels is None


@pytest.mark.parametrize(
    ("view_labels", "key_labels", "key_lo", "key_hi", "labels", "lo", "hi"),
    [c[1:] for c in MATCH_CASES],
    ids=[c[0] for c in MATCH_CASES],
)
def test_domain_matching_agrees_with_tensorstore(
    view_labels: Labels,
    key_labels: Labels,
    key_lo: tuple[int, ...],
    key_hi: tuple[int, ...],
    labels: Labels,
    lo: tuple[int, ...],
    hi: tuple[int, ...],
) -> None:
    ts = pytest.importorskip("tensorstore")
    got = _ts_domain(ts, (0, 0), (6, 8), view_labels)[_ts_domain(ts, key_lo, key_hi, key_labels)]
    assert (got.inclusive_min, got.exclusive_max) == (lo, hi)
    assert got.labels == _ts_labels(labels, 2)


@pytest.mark.parametrize(
    ("view_labels", "key_labels"), [c[1:] for c in REJECTED], ids=[c[0] for c in REJECTED]
)
def test_domain_rejection_agrees_with_tensorstore(view_labels: Labels, key_labels: Labels) -> None:
    """Both packages reject the same keys."""
    ts = pytest.importorskip("tensorstore")
    ndim = 1 if key_labels is None else len(key_labels)
    shape = (6, 8, 4)[: 2 if view_labels is None else len(view_labels)]
    key = IndexDomain((0,) * ndim, (1,) * ndim, labels=key_labels)
    with pytest.raises((IndexError, ValueError)):
        _view(shape, view_labels)[key]
    with pytest.raises((IndexError, ValueError)):
        _ts_domain(ts, (0,) * len(shape), shape, view_labels)[
            _ts_domain(ts, (0,) * ndim, (1,) * ndim, key_labels)
        ]


@pytest.mark.parametrize(
    ("select", "labels"),
    # TensorStore's vindex puts array dimensions first; this package follows NumPy.
    [c[1:] for c in PROPAGATION_CASES if c[0] != "vindex adjacent"],
    ids=[c[0] for c in PROPAGATION_CASES if c[0] != "vindex adjacent"],
)
def test_propagation_agrees_with_tensorstore(select: Callable[[Any], Any], labels: Labels) -> None:
    ts = pytest.importorskip("tensorstore")
    domain = select(ts.IndexTransform(_ts_domain(ts, (0, 0, 0), (4, 8, 8), ("t", "y", "x")))).domain
    assert domain.labels == _ts_labels(labels, domain.rank)


@pytest.mark.parametrize(("a", "b", "merged"), MERGE_CASES)
def test_intersect_agrees_with_tensorstore(a: Labels, b: Labels, merged: Labels) -> None:
    ts = pytest.importorskip("tensorstore")
    got = _ts_domain(ts, (0, 0), (4, 8), a).intersect(_ts_domain(ts, (1, 1), (6, 6), b))
    assert got.labels == _ts_labels(merged, 2)


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        (_view((6, 8), None), "<LazyArray ndarray shape=(6, 8) dtype=int64 dim_names=None>"),
        (
            _view((6, 8), ("y", "")),
            "<LazyArray ndarray shape=(6, 8) dtype=int64 dim_names=('y', None)>",
        ),
        (
            _view((6, 8), ("y", "x"))[1],
            "<LazyArray ndarray shape=(8,) dtype=int64 dim_names=('x',) view={ 1, [0, 8) }>",
        ),
    ],
    ids=["unlabeled", "partly labeled", "derived view"],
)
def test_repr_shows_dim_names(view: LazyArray, expected: str) -> None:
    """The repr names the view's dimensions, not the source's."""
    assert repr(view) == expected


@pytest.mark.parametrize(
    ("shape", "labels", "expected"),
    [
        ((6, 8), ("y", "x"), ("y", "x")),
        ((6, 8), ("y", ""), ("y", None)),
        ((6, 8), None, None),
        ((), None, None),
    ],
)
def test_dim_names(
    shape: tuple[int, ...], labels: Labels, expected: tuple[str | None, ...] | None
) -> None:
    """`dim_names` is `None` without names, and `with_dim_names` accepts it back."""
    view = _view(shape, labels)
    assert view.dim_names == expected
    assert view.with_dim_names(view.dim_names).transform.domain == view.transform.domain


@pytest.mark.parametrize("labels", [("y", "x"), None])
def test_views_do_not_advertise_dims(labels: Labels) -> None:
    """Some Xarray operations broadcast an object with `dims` by name."""
    assert not hasattr(_view((6, 8), labels), "dims")


@pytest.mark.parametrize("labels", [("y", "x"), None])
def test_xarray_combines_views_by_position(labels: Labels) -> None:
    xarray = pytest.importorskip("xarray")
    view = _view((6, 8), labels)
    reference = xarray.DataArray(np.ones((6, 8)), dims=("a", "b"))
    assert reference.where(view).dims == ("a", "b")


@pytest.mark.parametrize(
    ("labels", "expected"), [(("y", "x"), ("y", "x")), (None, ("dim_0", "dim_1"))]
)
def test_dim_names_pass_to_xarray(labels: Labels, expected: tuple[str, ...]) -> None:
    xarray = pytest.importorskip("xarray")
    view = _view((6, 8), labels)
    assert xarray.DataArray(view, dims=view.dim_names).dims == expected
