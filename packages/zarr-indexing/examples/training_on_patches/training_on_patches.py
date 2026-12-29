# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "zarr>=3.1",
#   "zarr-indexing>=0.1",
#   "numpy==2.4.3"
# ]
# ///
#

"""
Train a forecast model on random patches of a Zarr archive, then write its forecast back
"""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr
from zarr.storage import MemoryStore, WrapperStore

from zarr_indexing import (
    LazyArray,
    iter_by_chunk,
    iter_values,
    plan_selection,
    read_stacked,
    select_together,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from zarr_indexing import Selection, SelectionPlan

    Anchor = tuple[int, int, int]

TIMES, SIZE = 96, 128
PATCH = 32  # the model predicts patches of this size
HALO = 1  # and needs this much more on every side, to compute gradients
INPUTS = ("t2m", "u10", "v10")


class CountingStore(WrapperStore[MemoryStore]):
    """A store that counts how many chunks are read from it."""

    reads = 0

    async def get(self, key: str, prototype: Any, byte_range: Any = None) -> Any:
        if "/c/" in key:
            self.reads += 1
        return await self._store.get(key, prototype, byte_range)


# --- The archive: a temperature field carried along by the wind -------------------------


def gradient(field: np.ndarray, axis: int) -> np.ndarray:
    return (np.roll(field, -1, axis) - np.roll(field, 1, axis)) / 2


def write_archive(store: CountingStore) -> zarr.Group:
    """Write temperature and wind, in chunks of different shapes."""
    rng = np.random.default_rng(0)
    y, x = np.meshgrid(*[np.arange(SIZE) * 2 * np.pi / SIZE] * 2, indexing="ij")
    waves = [(*rng.integers(1, 4, 2), *rng.uniform(0, 2 * np.pi, 2)) for _ in range(6)]
    t2m = np.empty((TIMES, SIZE, SIZE), "f4")
    t2m[0] = sum(np.sin(a * y + p) * np.cos(b * x + q) for a, b, p, q in waves)
    hours = np.arange(TIMES)[:, None, None]
    u10 = (0.2 * np.sin(y + hours / 9) + 0.1).astype("f4")
    v10 = (0.3 * np.cos(x - hours / 7)).astype("f4")
    for t in range(TIMES - 1):
        wind = u10[t] * gradient(t2m[t], 1) + v10[t] * gradient(t2m[t], 0)
        neighbors = sum(np.roll(t2m[t], step, axis) for step in (-1, 1) for axis in (0, 1))
        t2m[t + 1] = t2m[t] - wind + 0.1 * (neighbors / 4 - t2m[t])

    group = zarr.create_group(store)
    for name, values, chunks in (
        ("t2m", t2m, (8, 32, 32)),
        ("u10", u10, (4, 64, 64)),
        ("v10", v10, (4, 64, 64)),
    ):
        array = group.create_array(
            name,
            shape=values.shape,
            dtype=values.dtype,
            chunks=chunks,
            dimension_names=("time", "y", "x"),
        )
        array[:] = values
    return group


# --- Samples: what one training example reads ------------------------------------------


def around(first: int, halo: int) -> np.ndarray:
    """The coordinates of a patch and its halo along one axis. The grid wraps around."""
    return np.arange(first - halo, first + PATCH + halo) % SIZE


def declare(arrays: dict[str, LazyArray], anchor: Anchor) -> dict[str, LazyArray]:
    """The inputs around one patch at one time, and the patch one step later. Reads nothing."""
    t, y, x = anchor
    inputs = {"time": t, "y": around(y, HALO), "x": around(x, HALO)}
    target = {"time": t + 1, "y": around(y, 0), "x": around(x, 0)}
    return {**select_together(arrays, inputs), "target": arrays["t2m"].select_by_name(target)}


def random_anchors(times: range, count: int, rng: np.random.Generator) -> list[Anchor]:
    """Times and first corners of patches, drawn from anywhere in the grid."""
    corners = rng.integers((times.start, 0, 0), (times.stop, SIZE, SIZE), (count, 3))
    return [(t, y, x) for t, y, x in corners.tolist()]


# --- An epoch: shuffled batches, each chunk read few times -------------------------------


def runs_by_chunk(samples: list[SelectionPlan], size: int) -> list[tuple[SelectionPlan, ...]]:
    """Cut the samples, in chunk order, into runs. Samples of one run share chunks."""
    return list(itertools.batched((sample for _, sample in iter_by_chunk(samples)), size))


def shuffled(
    runs: list[tuple[SelectionPlan, ...]], rng: np.random.Generator
) -> list[SelectionPlan]:
    """Shuffle whole runs, so that a window of a few runs needs few chunks."""
    return [sample for i in rng.permutation(len(runs)) for sample in runs[i]]


def windows(
    samples: Sequence[Selection], size: int, executor: ThreadPoolExecutor
) -> Iterator[dict[str, np.ndarray]]:
    """Read a window of samples at a time, the next one while the current one is in use.

    A thread of its own waits for the next window, because a task that waits for others in
    its own pool can deadlock. Stopping early waits for the window that is being read.
    """
    groups = itertools.batched(samples, size)
    read = partial(read_stacked, prefetch=8, executor=executor)
    with ThreadPoolExecutor(1) as background:
        coming = background.submit(read, next(groups))
        for group in groups:
            ready, coming = coming, background.submit(read, group)
            yield ready.result()
        yield coming.result()


def batches(
    samples: Sequence[Selection],
    *,
    window: int,
    batch_size: int,
    rng: np.random.Generator,
    executor: ThreadPoolExecutor,
) -> Iterator[dict[str, np.ndarray]]:
    """Shuffle the samples of each window, and hand them out in batches."""
    for values in windows(samples, window, executor):
        order = rng.permutation(len(values["target"]))
        for picked in itertools.batched(order, batch_size):
            yield {name: array[list(picked)] for name, array in values.items()}


# --- The model: learn how much the wind changes the temperature --------------------------


def features(batch: dict[str, np.ndarray]) -> np.ndarray:
    """Wind times temperature gradient, along each axis, without the halo."""
    inner = (slice(HALO, -HALO), slice(HALO, -HALO))
    t2m, u10, v10 = (batch[name] for name in INPUTS)
    along_x = (u10 * gradient(t2m, 2))[:, *inner]
    along_y = (v10 * gradient(t2m, 1))[:, *inner]
    return np.stack([along_x, along_y], axis=-1)


def persistence(batch: dict[str, np.ndarray]) -> np.ndarray:
    """The baseline forecast: nothing changes."""
    return batch["t2m"][:, HALO:-HALO, HALO:-HALO]


def predict(weights: np.ndarray, batch: dict[str, np.ndarray]) -> np.ndarray:
    return persistence(batch) + features(batch) @ weights


def error(forecast: np.ndarray, batch: dict[str, np.ndarray]) -> float:
    return float(np.mean((forecast - batch["target"]) ** 2))


def main() -> None:
    store = CountingStore(MemoryStore())
    group = write_archive(store)
    arrays = {name: LazyArray.from_zarr(group[name]) for name in INPUTS}

    rng = np.random.default_rng(1)
    # The last training target is hour 72, and validation starts after a gap. Training samples
    # are used in every epoch, so they are planned once. For patches this small, the plans
    # take more memory than the values, so a larger set would be better left unplanned.
    train = [
        plan_selection(declare(arrays, anchor)) for anchor in random_anchors(range(72), 1024, rng)
    ]
    validation = [
        declare(arrays, anchor) for anchor in random_anchors(range(80, TIMES - 1), 128, rng)
    ]
    distinct = len(set().union(*(sample.chunks for sample in train)))
    alone = sum(len(sample.chunks) for sample in train)
    print(f"{len(train)} training and {len(validation)} validation samples")
    print(f"an epoch needs {distinct} chunks, and {alone} reads if each sample is read alone")

    runs = runs_by_chunk(train, 64)
    weights = np.zeros(2, "f4")
    with ThreadPoolExecutor(8) as executor:
        for epoch in range(2):
            store.reads = 0
            order = shuffled(runs, rng)
            for batch in batches(order, window=256, batch_size=64, rng=rng, executor=executor):
                x = features(batch)
                wrong = predict(weights, batch) - batch["target"]
                weights -= 0.3 * np.einsum("bhw,bhwf->f", wrong, x) / np.sum(x**2, axis=(0, 1, 2))
            print(f"epoch {epoch}: weights {weights.round(4)}, {store.reads} chunk reads")
            assert distinct <= store.reads < alone / 10

        scores = [
            (error(predict(weights, batch), batch), error(persistence(batch), batch))
            for batch in batches(validation, window=256, batch_size=64, rng=rng, executor=executor)
        ]
    model, baseline = np.mean(scores, axis=0)
    print(f"validation error: {model:.2e}, against {baseline:.2e} if nothing changes")
    assert model < baseline / 10

    # Forecast one step of the whole grid from tiles, and write it as a new variable.
    t = 90
    group.create_array(
        "forecast",
        shape=(SIZE, SIZE),
        dtype="f4",
        chunks=(32, 32),
        fill_value=np.nan,
        dimension_names=("y", "x"),
    )
    forecast = LazyArray.from_zarr(group["forecast"])
    tiles = [(t, y, x) for y in range(0, SIZE, PATCH) for x in range(0, SIZE, PATCH)]
    samples = (declare(arrays, tile) for tile in tiles)
    for (_, y, x), sample in zip(tiles, iter_values(samples), strict=True):
        batch = {name: values[None] for name, values in sample.items()}
        forecast[y : y + PATCH, x : x + PATCH] = predict(weights, batch)[0]
    worst = np.abs(group["forecast"][:] - group["t2m"][t + 1]).max()
    print(f"largest error of the forecast grid: {worst:.2e}")
    assert worst < 0.05


if __name__ == "__main__":
    main()
