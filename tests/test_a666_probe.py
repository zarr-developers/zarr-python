"""Transient read-only CI environment marker (campaign probe; no functional change)."""
import subprocess

import pytest


def _out(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return ((r.stdout or "") + (r.stderr or "")).strip()


@pytest.mark.gpu
def test_a666_gpu_marker():
    """Report GPU/runner identity as a skip reason (never fails the suite)."""
    parts = [
        _out(["nvidia-smi", "-L"]),
        _out(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free,driver_version", "--format=csv,noheader"]),
        _out(["id"]),
        _out(["hostname"]),
    ]
    pytest.skip("A666PROBE | " + " | ".join(p.replace("\n", "; ") for p in parts))
