"""What `zarr_storage.legacy` promises as a package: zarr can depend on it."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from zarr_storage import legacy
from zarr_storage.legacy import storage
from zarr_storage.legacy.abc import store
from zarr_storage.legacy.core import sync
from zarr_storage.legacy.experimental import cache_store
from zarr_storage.legacy.storage import _memory

if TYPE_CHECKING:
    from types import ModuleType

WITHOUT_ZARR = """
import sys
sys.modules["zarr"] = None  # an import of zarr now raises
import zarr_storage
assert "zarr_storage.legacy" not in sys.modules
import zarr_storage.legacy.experimental.cache_store
import zarr_storage.legacy.testing.stateful
"""


def test_imports_without_zarr() -> None:
    """Zarr will depend on this package, so nothing here may import zarr, and importing
    `zarr_storage` alone doesn't import the legacy API."""
    subprocess.run([sys.executable, "-c", WITHOUT_ZARR], check=True)


def test_pytest_plugin_registers_the_suites_marker(pytestconfig: pytest.Config) -> None:
    """The conformance suite uses `gpu`, which `--strict-markers` refuses unless a plugin has it."""
    assert any(line.startswith("gpu:") for line in pytestconfig.getini("markers"))


@pytest.mark.parametrize("module", [store, storage])
def test_exports_the_public_names(module: object) -> None:
    names: list[str] = module.__all__  # type: ignore[attr-defined]
    assert set(names) <= set(legacy.__all__)
    for name in names:
        assert getattr(legacy, name) is getattr(module, name)


@pytest.mark.parametrize("module", [sync, _memory, cache_store])
def test_logs_under_zarr(module: ModuleType) -> None:
    """Settings on the `zarr` logger reach this code, as they do in zarr."""
    assert module.logger.name == "zarr." + module.__name__.removeprefix("zarr_storage.legacy.")
