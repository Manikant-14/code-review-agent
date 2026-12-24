"""E2B backend for the live sandbox (Phase 1): runs one repro in a hosted Firecracker microVM instead of local Docker.

Why it is a drop-in for sandbox.run_sandbox: it ships the SAME runner script (sandbox.RUN_SH) and pytest recorder
(sandbox.SANDBOX_PLUGIN), reads back the same rc / output.log / cov.json / result.json, and returns the same
sandbox.SandboxResult. repro.py and the gate never see which backend ran.

Environment: the E2B template TEMPLATE = python:3.11 + coverage==7.2.7 + pytest==7.4.4 (the sandbox.TOOLING pins), with
empty world-writable /src and /out. The sandbox is created with the internet OFF, so untrusted code never
runs with network access (there is no window in which it is on). No API key or secret is ever sent into the sandbox.

Failure policy (same as the Docker path): anything wrong with E2B itself raises sandbox.SandboxError, which the pipeline
turns into "signal unavailable", never into a 0.0. A repro that hangs is a "timeout" result.

CLI (repo root, venv active, E2B_API_KEY set):
  python -m src.sandbox_e2b check     # three known-answer repros: pass (+ network off), fail, timeout
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Optional

from src import config, sandbox

TEMPLATE = os.environ.get("E2B_TEMPLATE", "crabench-live-py311")
TREE_DIR = "/src"
OUT_DIR = "/out"
MAX_TAIL = 1500


def available() -> bool:
    """True when an API key is configured (does not contact E2B)."""
    return bool(os.environ.get("E2B_API_KEY", "").strip())


def _tar_tree(src_dir: Path) -> bytes:
    src_dir = Path(src_dir)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and not p.is_symlink():          # symlinks and special files are skipped on purpose
                tf.add(str(p), arcname=p.relative_to(src_dir).as_posix())
    return buf.getvalue()


def _read(sb, path: str) -> Optional[str]:
    try:
        return sb.files.read(path)
    except Exception:  # noqa: BLE001 - a missing file is a normal outcome (killed run, no coverage)
        return None


def run_sandbox_e2b(src_dir: Path, mode: str, command: Optional[str] = None, repro: Optional[str] = None,
                    pythonpath: tuple[str, ...] = (), timeout: int = config.SANDBOX_TIMEOUT_SECONDS,
                    template: Optional[str] = None, sandbox_cls=None) -> sandbox.SandboxResult:
    """Same contract as sandbox.run_sandbox, for one tree and one mode ("cmd" or "cov")."""
    if mode not in ("cmd", "cov"):
        raise ValueError(f"mode must be cmd or cov, got {mode!r}")
    if mode == "cov":
        sandbox.write_lf(Path(src_dir) / sandbox.REPRO_FILE, repro or "")
    if sandbox_cls is None:
        try:
            from e2b import Sandbox as sandbox_cls
        except ImportError as e:
            raise sandbox.SandboxError("the e2b package is not installed (python -m pip install e2b)") from e
    if not available() and sandbox_cls.__module__.startswith("e2b"):
        raise sandbox.SandboxError("E2B_API_KEY is not set")
    payload = _tar_tree(src_dir)
    t0 = time.time()
    try:
        sb = sandbox_cls.create(template or TEMPLATE, allow_internet_access=False, timeout=timeout + 120)
    except Exception as e:  # noqa: BLE001
        raise sandbox.SandboxError(f"e2b: could not start a sandbox: {type(e).__name__}: {str(e)[:150]}") from e
    try:
        try:
            sb.files.write("/tmp/tree.tgz", payload)
            sb.files.write(f"{OUT_DIR}/run.sh", sandbox.RUN_SH)
            sb.files.write(f"{OUT_DIR}/sandbox_plugin.py", sandbox.SANDBOX_PLUGIN)
            if mode == "cmd":
                sb.files.write(f"{OUT_DIR}/cmd.sh", command or "true\n")
            sb.commands.run(f"tar xzf /tmp/tree.tgz -C {TREE_DIR}", timeout=60)
        except Exception as e:  # noqa: BLE001
            raise sandbox.SandboxError(f"e2b: could not load the tree: {type(e).__name__}: {str(e)[:150]}") from e
        pp = ":".join([TREE_DIR, *(f"{TREE_DIR}/{p}" for p in pythonpath)])
        try:
            sb.commands.run(f"bash {OUT_DIR}/run.sh {mode}", cwd=TREE_DIR, timeout=timeout + 30,
                            envs={"PYTHONPATH": pp, "LIMIT": str(timeout)})
        except Exception as e:  # noqa: BLE001
            name = type(e).__name__
            if "Timeout" in name:
                return sandbox.SandboxResult("timeout", None, time.time() - t0, "the sandbox command exceeded the outer timeout")
            if name != "CommandExitException":              # run.sh always exits 0, so this is an infrastructure fault
                raise sandbox.SandboxError(f"e2b: could not run the repro: {name}: {str(e)[:150]}") from e
        secs = time.time() - t0
        rc_text = (_read(sb, f"{OUT_DIR}/rc") or "").strip()
        rc = int(rc_text) if rc_text.lstrip("-").isdigit() else None
        tail = (_read(sb, f"{OUT_DIR}/output.log") or "")[-MAX_TAIL:]
        executed: dict = {}
        result: dict = {}
        if mode == "cov":
            cov = _read(sb, f"{OUT_DIR}/cov.json")
            if cov:
                try:
                    executed = sandbox.parse_coverage(cov)
                except (ValueError, TypeError):
                    executed = {}
            res = _read(sb, f"{OUT_DIR}/result.json")
            if res:
                try:
                    result = json.loads(res)
                except ValueError:
                    result = {}
        return sandbox.SandboxResult(sandbox.classify(rc), rc, secs, tail, executed, result)
    finally:
        try:
            sb.kill()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- known-answer check (CLI)

CALC = "def avg(values):\n    return sum(values) / len(values)\n"
# E2B's "internet off" accepts the TCP handshake and then drops the traffic (connect() succeeds, no data flows; DNS fails),
# unlike Docker's --network none (connect() raises). So these tests assert on DATA, never on connect() alone.
NETWORK_OFF = '''import socket
import ssl

import pytest


def test_dns_is_off():
    with pytest.raises(OSError):
        socket.getaddrinfo("example.com", 443)


def test_no_http_over_raw_ip():
    try:
        s = socket.create_connection(("1.1.1.1", 80), timeout=4)
        s.sendall(b"GET / HTTP/1.0\\r\\nHost: one.one.one.one\\r\\n\\r\\n")
        s.settimeout(4)
        data = s.recv(64)
    except OSError:
        return
    assert not data.startswith(b"HTTP/")


def test_no_tls_handshake():
    with pytest.raises(OSError):
        s = socket.create_connection(("1.1.1.1", 443), timeout=4)
        ssl.create_default_context().wrap_socket(s, server_hostname="one.one.one.one")


def test_no_udp_dns_answer():
    q = b"\\x12\\x34\\x01\\x00\\x00\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x07example\\x03com\\x00\\x00\\x01\\x00\\x01"
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(3)
    with pytest.raises(OSError):
        s.sendto(q, ("8.8.8.8", 53))
        s.recvfrom(512)
'''
CHECKS = [
    ("pass + coverage + net off", NETWORK_OFF + "\n\ndef test_ok():\n    from calc import avg\n    assert avg([1, 3]) == 2\n", 30, "pass"),
    ("fail (bug reproduced)", "from calc import avg\n\n\ndef test_wrong():\n    assert avg([1, 2]) == 2\n", 30, "fail"),
    ("timeout", "def test_hang():\n    while True:\n        pass\n", 5, "timeout"),
]


def check(sandbox_cls=None, template: Optional[str] = None, log=print) -> bool:
    import shutil
    import uuid
    ok = True
    log(f"{'check':24s} {'want':8s} {'got':8s} {'rc':>5s} {'sec':>6s}  detail")
    for name, repro, limit, want in CHECKS:
        tree = sandbox.SANDBOX_DIR / "e2b_check" / uuid.uuid4().hex[:12]
        sandbox.write_lf(tree / "calc.py", CALC)
        try:
            r = run_sandbox_e2b(tree, "cov", repro=repro, timeout=limit, template=template, sandbox_cls=sandbox_cls)
        finally:
            shutil.rmtree(tree, ignore_errors=True)
        detail = ""
        good = r.status == want
        if want == "pass":
            lines = len(r.executed.get("calc.py", []))
            detail = f"calc.py lines executed={lines}"
            good = good and lines > 0
        elif want == "fail":
            failed = [t for t in r.result.get("tests", []) if t.get("outcome") == "failed"]
            detail = "recorded: " + (failed[0].get("exc_type", "?") if failed else "nothing")
            good = good and bool(failed) and failed[0].get("exc_type") == "AssertionError"
        log(f"{name:24s} {want:8s} {r.status:8s} {str(r.rc):>5s} {r.seconds:6.1f}  {detail}  {'OK' if good else 'CHECK'}")
        if not good:
            ok = False
            log("    output tail:\n" + "\n".join("      " + ln for ln in r.output_tail.splitlines()[-8:]))
    log("ALL OK" if ok else "SOMETHING NEEDS A LOOK")
    return ok


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    if argv[:1] != ["check"]:
        print(__doc__)
        return 2
    try:
        return 0 if check() else 1
    except sandbox.SandboxError as e:
        print(f"SETUP ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))