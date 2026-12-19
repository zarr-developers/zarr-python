"""Rules for dimension labels: validating, carrying, matching and merging them.

Everything here works on plain label tuples, so `IndexDomain`, selection and
chunk planning can share one set of rules. An unlabeled domain has labels
`None`; in a labeled one, `""` marks a dimension without a name. Labels may
repeat, as Zarr dimension names may; only looking a repeated label up fails.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

type Labels = tuple[str, ...] | None


def canonical_labels(labels: Any, ndim: int) -> Labels:
    """Validate `labels` for `ndim` dimensions.

    An entry of `None`, as in Zarr metadata, becomes `""`, and labels that name no
    dimension become `None`.
    """
    if labels is None:
        return None
    if not isinstance(labels, list | tuple):
        raise TypeError(
            "dimension labels must be a list or tuple with one entry per dimension, "
            f"got {type(labels).__name__}"
        )
    given = cast("Sequence[object]", labels)
    entries = tuple("" if entry is None else entry for entry in given)
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"each dimension label must be a str or None, got {entry!r}")
    # Store plain strings. `str(entry)` would call a subclass's own `__str__`, which
    # gives an enum member's name instead of its text.
    names = tuple(str.__str__(entry) for entry in cast("tuple[str, ...]", entries))
    if len(entries) != ndim:
        raise ValueError(
            f"dimension labels must have the same length as dimensions. "
            f"Got {len(entries)} labels for {ndim} dimensions."
        )
    return names if any(names) else None


def carried_labels(labels: Labels, kept: Sequence[int | None]) -> Labels:
    """Labels for a result whose dimension `i` keeps dimension `kept[i]` of the original.

    `None` marks a new or array-indexed dimension, which has no label. This is how
    TensorStore propagates labels.
    """
    if labels is None:
        return None
    carried = tuple("" if d is None else labels[d] for d in kept)
    return carried if any(carried) else None


def flattened_dimension(dimensions: Sequence[int]) -> int | None:
    """The dimension kept when `dimensions` are flattened into one, for `carried_labels`.

    A selection of points along one dimension is a subset of it. Points over
    several dimensions correspond to none of them.
    """
    return dimensions[0] if len(dimensions) == 1 else None


def merge_labels(a: Labels, b: Labels) -> Labels:
    """Combine the labels of two domains matched by position, as TensorStore does.

    An unlabeled dimension takes the other's label. Raises `ValueError` when a
    dimension has two different labels.
    """
    if a is None:
        return b
    if b is None:
        return a
    for dimension, (x, y) in enumerate(zip(a, b, strict=True)):
        if x != y and x != "" and y != "":
            raise ValueError(
                f"dimension labels do not match: dimension {dimension} is {x!r} in {a} "
                f"and {y!r} in {b}"
            )
    return tuple(y if x == "" else x for x, y in zip(a, b, strict=True))


def match_dimensions(own: Labels, own_ndim: int, key: Labels, key_ndim: int) -> tuple[int, ...]:
    """Return the dimension of a view that each dimension of a domain key restricts.

    These are TensorStore's rules for slicing one domain by another. If either
    side is unlabeled, or both have the same labels, dimensions match by
    position. Otherwise a labeled dimension of the key matches the view's
    dimension with that label, and the key's j-th unlabeled dimension matches the
    view's j-th unlabeled dimension. Only a fully labeled key may have a lower
    rank than the view.

    Raises
    ------
    ValueError
        If the ranks differ where they must match.
    IndexError
        If a dimension of the key has no single counterpart in the view.

    References
    ----------
    <https://google.github.io/tensorstore/python/api/tensorstore.IndexDomain.__getitem__-domain.html>
    """
    fully_labeled = key is not None and all(key)
    if key_ndim != own_ndim and (own is None or not fully_labeled):
        raise ValueError(f"domain rank {key_ndim} does not match view rank {own_ndim}")
    if own is None or key is None or own == key:
        return tuple(range(own_ndim))
    unlabeled = iter([i for i, label in enumerate(own) if label == ""])
    matched: list[int] = []
    for label in key:
        if label == "":
            dimension = next(unlabeled, None)
            if dimension is None:
                raise IndexError(
                    f"domain labels {key} have more unlabeled dimensions than "
                    f"the view's labels {own}"
                )
            matched.append(dimension)
            continue
        if key.count(label) > 1:
            raise IndexError(f"label {label!r} is repeated in the domain labels {key}")
        count = own.count(label)
        if count == 0:
            raise IndexError(f"label {label!r} does not match any of the view's labels {own}")
        if count > 1:
            raise IndexError(f"label {label!r} names more than one of the view's labels {own}")
        matched.append(own.index(label))
    return tuple(matched)
