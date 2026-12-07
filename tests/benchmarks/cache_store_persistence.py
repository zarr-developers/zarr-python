"""Scale check for persistent CacheStore size accounting (issue #4282).

Run from the repository root, using an editable Zarr installation:

    python tests/benchmarks/cache_store_persistence.py
    python tests/benchmarks/cache_store_persistence.py --entries 40 400 2000

This uses only MemoryStore and temporary LocalStore directories. Each session
requests *different* keys, reproducing the unbounded-growth failure mode.
The "legacy" mode intentionally omits cache-state recovery. The "recovered"
mode uses CacheState.from_store before constructing each later CacheStore.

Timing is a local-disk microbenchmark, NOT a claim about remote S3 speed.
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from zarr.core.buffer.core import default_buffer_prototype
from zarr.experimental.cache_store import CacheState, CacheStore
from zarr.storage import LocalStore, MemoryStore


@dataclass
class Measurement:
    entries: int
    mode: str
    session: int
    restore_ms: float
    read_ms: float
    disk_bytes: int
    tracked_bytes: int
    evictions: int
    max_bytes: int

    def display(self) -> str:
        return (
            f"{self.entries:7d}  {self.mode:9s}  {self.session:7d}"
            f"  {self.restore_ms:10.2f}  {self.read_ms:9.2f}"
            f"  {self.disk_bytes / 1024:9.1f}  {self.tracked_bytes / 1024:11.1f}"
            f"  {self.disk_bytes / self.max_bytes:7.2f}x"
            f"  {self.evictions:9d}"
        )


def directory_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


async def run_mode(
    *,
    entries: int,
    sessions: int,
    payload_bytes: int,
    max_entries: int,
    mode: str,
) -> list[Measurement]:
    max_bytes = max_entries * payload_bytes
    prototype = default_buffer_prototype()
    source = MemoryStore()
    results: list[Measurement] = []

    with tempfile.TemporaryDirectory(prefix="zarr-cache-scale-") as tempdir:
        backend = LocalStore(Path(tempdir) / "persistent-cache")

        for session in range(1, sessions + 1):
            # Source setup is intentionally not included in the timed reads.
            value = prototype.buffer.from_bytes(bytes([session % 251]) * payload_bytes)
            for i in range(entries):
                await source.set(f"session-{session}/chunk-{i}", value)

            restore_ms = 0.0
            state = None
            if mode == "recovered":
                started = perf_counter()
                state = await CacheState.from_store(backend, max_size=max_bytes)
                restore_ms = (perf_counter() - started) * 1000

            cache = CacheStore(
                source,
                cache_store=backend,
                max_size=max_bytes,
                cache_state=state,
            )
            started = perf_counter()
            for i in range(entries):
                result = await cache.get(
                    f"session-{session}/chunk-{i}", prototype
                )
                if result is None or len(result) != payload_bytes:
                    raise AssertionError("Cache read did not return the expected data")
            read_ms = (perf_counter() - started) * 1000

            disk_bytes = directory_bytes(Path(tempdir) / "persistent-cache")
            tracked_bytes = int(cache.cache_info()["current_size"])
            if mode == "recovered":
                if disk_bytes > max_bytes:
                    raise AssertionError(
                        f"Cache exceeded its budget: {disk_bytes} > {max_bytes}"
                    )
                if tracked_bytes != disk_bytes:
                    raise AssertionError(
                        f"Accounting differs from disk: {tracked_bytes} != {disk_bytes}"
                    )

            results.append(
                Measurement(
                    entries=entries,
                    mode=mode,
                    session=session,
                    restore_ms=restore_ms,
                    read_ms=read_ms,
                    disk_bytes=disk_bytes,
                    tracked_bytes=tracked_bytes,
                    evictions=cache.cache_stats()["evictions"],
                    max_bytes=max_bytes,
                )
            )

    return results


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entries",
        type=int,
        nargs="+",
        default=[40, 400],
        help="Distinct cache entries read per simulated process (default: 40 400)",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=3,
        help="Number of simulated process restarts (default: 3)",
    )
    parser.add_argument(
        "--payload-bytes",
        type=int,
        default=4096,
        help="Size of each stored value in bytes (default: 4096)",
    )
    args = parser.parse_args()
    if min(args.entries) <= 0 or args.sessions <= 0 or args.payload_bytes <= 0:
        parser.error("entries, sessions, and payload-bytes must be positive")

    print(
        "entries  mode       session  restore_ms    read_ms"
        "   disk_KiB  tracked_KiB  vs_limit  evictions"
    )
    print("-" * 94)
    for entries in args.entries:
        capacity = max(1, entries // 2)
        for mode in ("legacy", "recovered"):
            measurements = await run_mode(
                entries=entries,
                sessions=args.sessions,
                payload_bytes=args.payload_bytes,
                max_entries=capacity,
                mode=mode,
            )
            for item in measurements:
                print(item.display())

    print(
        "\nLegacy intentionally demonstrates the bug: each new CacheStore starts with "
        "an empty ledger, so disk usage can exceed max_size.\n"
        "Recovered mode scans/evicts persisted entries before each session. "
        "Restore time and local-disk read time are measured separately.\n"
        "For stable timing comparisons, repeat runs on an idle machine; "
        "these do not model remote-store latency."
    )


if __name__ == "__main__":
    asyncio.run(main())
