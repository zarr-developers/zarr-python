"""The store state machine, which zarr runs in its slow Hypothesis job."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, settings
from hypothesis.stateful import run_state_machine_as_test

from zarr_storage.legacy import LoggingStore, ManagedMemoryStore, MemoryStore, Store
from zarr_storage.legacy.testing.stateful import ZarrStoreStateMachine


@pytest.mark.parametrize(
    "store",
    [MemoryStore(), ManagedMemoryStore(), LoggingStore(MemoryStore(), log_level="ERROR")],
    ids=["memory", "managed", "logging"],
)
def test_zarr_store(store: Store) -> None:
    run_state_machine_as_test(
        lambda: ZarrStoreStateMachine(store),
        settings=settings(
            max_examples=30,
            deadline=None,
            suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
        ),
    )
