"""Registers the markers of `zarr_storage.legacy.testing`, as zarr's plugin does for `zarr.testing`,
so a project that runs the conformance suite can use `--strict-markers`.

Pytest loads this at startup wherever the package is installed, so it must not import the stores.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: mark a test as requiring CuPy and GPU")
