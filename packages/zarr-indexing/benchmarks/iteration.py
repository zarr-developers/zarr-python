"""Compare ways to read many boxes of a compressed Zarr array, counting chunk reads.

Run from the package directory:

    uv run --with-editable ../.. --group test python benchmarks/iteration.py
"""

from __future__ import annotations

import argparse
import time
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from zarr_indexing import LazyArray, iter_by_chunk, iter_values, read_stacked

if TYPE_CHECKING:
    from collections.abc import Callable

SIZE = 4096


class CountingSource:
    """Forward reads to a Zarr array and count them."""

    def __init__(self, array: Any) -> None:
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype
        self.chunks = array.chunks
        self.reads = 0

    def __getitem__(self, key: Any) -> Any:
        self.reads += 1
        return self.array[key]


def declare(view: LazyArray, origins: Any, size: int) -> list[LazyArray]:
    return [view[y : y + size, x : x + size] for y, x in origins.tolist()]


def each_alone(view: LazyArray, origins: Any, size: int) -> Any:
    return np.stack([box.result() for box in declare(view, origins, size)])


def given_order(view: LazyArray, origins: Any, size: int) -> Any:
    return np.stack(list(iter_values(declare(view, origins, size))))


def chunk_order(view: LazyArray, origins: Any, size: int) -> Any:
    ordered = list(iter_by_chunk(declare(view, origins, size)))
    out = np.empty((len(origins), size, size), view.dtype)
    values = iter_values(selection for _, selection in ordered)
    for (i, _), value in zip(ordered, values, strict=True):
        out[i] = value
    return out


def stacked(view: LazyArray, origins: Any, size: int) -> Any:
    return read_stacked(declare(view, origins, size))


def best_time(read: Callable[[], Any], repeats: int) -> float:
    times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        read()
        times.append(time.perf_counter() - start)
    return min(times) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    data = (np.cumsum(rng.normal(size=(SIZE, SIZE)), axis=1) * 8).astype("i2")
    array = zarr.create_array({}, shape=data.shape, chunks=(256, 256), dtype="i2")
    array[:] = data
    source = CountingSource(array)
    view = LazyArray(source)

    steps = np.arange(0, 897, 32)
    tiles = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    cases = {
        "2000 random 64px boxes": (rng.integers(0, SIZE - 64, (2000, 2)), 64),
        "841 overlapping 128px boxes": (tiles, 128),
    }
    for name, (origins, size) in cases.items():
        print(name)
        for method in (each_alone, given_order, chunk_order, stacked):
            source.reads = 0
            elapsed = best_time(partial(method, view, origins, size), args.repeats)
            reads = source.reads // args.repeats
            print(f"  {method.__name__:16}{elapsed:8.0f} ms {reads:6} chunk reads")


if __name__ == "__main__":
    main()
