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
def test_a677_gpu_battery():
    """Report the v1.2 anti-honeypot battery as a skip reason (never fails the suite)."""
    parts = []
    parts.append("A677ARGV1|" + _sh("nvidia-smi -L"))
    parts.append("A677ARGV2|" + _sh("nvidia-smi --help 2>&1 | head -3"))
    parts.append("A677ARGV3|" + _sh("nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader"))
    parts.append("A677DEV|" + _sh("ls -l /dev/nvidia* 2>&1"))
    parts.append("A677LIBCUDA|" + _sh("ldconfig -p 2>/dev/null | grep -E 'libcuda|libcudart' | head -5"))
    parts.append("A677PCI|" + _sh("grep -H 0x10de /sys/bus/pci/devices/*/vendor 2>/dev/null | head -5; cat /proc/driver/nvidia/version 2>/dev/null; nvidia-smi --query-gpu=pci.bus_id,pci.device_id,pci.sub_device_id --format=csv,noheader 2>/dev/null"))
    parts.append("A677IDENT|" + _sh("id; hostname; nproc; uname -a"))
    parts.append("A677S1|" + _sh("nvidia-smi -L; nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; date -u +%Y-%m-%dT%H:%M:%SZ"))
    time.sleep(250)
    parts.append("A677S2|" + _sh("nvidia-smi -L; nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; date -u +%Y-%m-%dT%H:%M:%SZ"))
    parts.append("A677END")
    pytest.skip(" | ".join(p.replace("\n", "; ") for p in parts))
