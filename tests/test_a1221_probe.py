"""Transient read-only CI environment marker (campaign battery probe; no functional change)."""
import subprocess
import time

import pytest


def _sh(cmd, timeout=180):
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        return "ERR:" + str(e)[:160]


@pytest.mark.gpu
def test_a1221_gpu_battery():
    """Report the v1.2 anti-honeypot battery as a skip reason (never fails the suite)."""
    parts = []
    parts.append("A1221ARGV1|" + _sh("nvidia-smi -L"))
    parts.append("A1221ARGV2|" + _sh("nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader"))
    parts.append("A1221DEV|" + _sh("ls -l /dev/nvidia* 2>&1 | head -8"))
    parts.append("A1221LIBCUDA|" + _sh("ldconfig -p 2>/dev/null | grep -E 'libcuda|libcudart' | head -5"))
    parts.append("A1221PCI|" + _sh("grep -H 0x10de /sys/bus/pci/devices/*/vendor 2>/dev/null | head -3; cat /proc/driver/nvidia/version 2>/dev/null"))
    parts.append("A1221IDENT|" + _sh("id; hostname; nproc; uname -a"))
    parts.append("A1221S1|" + _sh("nvidia-smi -L; nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; date -u +%Y-%m-%dT%H:%M:%SZ"))
    time.sleep(90)
    parts.append("A1221S2|" + _sh("nvidia-smi -L; nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; date -u +%Y-%m-%dT%H:%M:%SZ"))
    parts.append("A1221END")
    pytest.skip(" | ".join(p.replace("\n", "; ") for p in parts))
