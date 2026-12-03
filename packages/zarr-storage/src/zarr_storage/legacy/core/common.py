# Generated from parts of src/zarr/core/common.py by scripts/sync_legacy.py. Change that file, not this one.
"""The parts of `zarr.core.common` that stores use."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


ZARR_JSON = "zarr.json"

ZARRAY_JSON = ".zarray"

ZGROUP_JSON = ".zgroup"

ZATTRS_JSON = ".zattrs"

ZMETADATA_V2_JSON = ".zmetadata"

BytesLike = bytes | bytearray | memoryview

ZarrFormat = Literal[2, 3]

JSON = str | int | float | bool | Mapping[str, "JSON"] | Sequence["JSON"] | None

AccessModeLiteral = Literal["r", "r+", "a", "w", "w-"]

ANY_ACCESS_MODE: Final = "r", "r+", "a", "w", "w-"


def concurrent_iter[T: tuple[Any, ...], V](
    items: Iterable[T],
    func: Callable[..., Awaitable[V]],
    limit: int | None = None,
) -> list[asyncio.Task[V]]:
    """Launch `func(*item)` for each item concurrently, returning the tasks.

    When `limit` is set, no more than `limit` calls are in flight at once.
    Tasks are returned in input order; callers that want completion order
    should wrap the result in `asyncio.as_completed`.

    Every task is scheduled before this function returns, not on first
    iteration of the result. That matters for callers that await the
    returned tasks one at a time — without eager scheduling, each coroutine
    would only start when individually awaited, serializing the work and
    defeating the semaphore. It also makes the return type
    honest (real `Task`s support `.cancel()`, `.done()`, callbacks) rather
    than bare coroutines.

    See https://docs.python.org/3/library/asyncio-task.html#coroutines:
    "Note that simply calling a coroutine will not schedule it to be executed:"
    """
    if limit is None:
        # `func` may return any awaitable, which `create_task` would reject.
        return [asyncio.ensure_future(func(*item)) for item in items]

    sem = asyncio.Semaphore(limit)

    async def run(item: T) -> V:
        async with sem:
            return await func(*item)

    return [asyncio.create_task(run(item)) for item in items]


async def concurrent_map[T: tuple[Any, ...], V](
    items: Iterable[T],
    func: Callable[..., Awaitable[V]],
    limit: int | None = None,
) -> list[V]:
    return await asyncio.gather(*concurrent_iter(items, func, limit))
