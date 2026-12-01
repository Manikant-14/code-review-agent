import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import llm, nodes, repro, sandbox as sb
from src.state import Finding

try:
    import coverage  # noqa: F401
    HAS_COV = True
except ImportError:
    HAS_COV = False
CAN_RUN = sys.platform != "win32" and shutil.which("bash") is not None and HAS_COV

GOOD = "from pkg.m import parse\n\n\ndef test_repro():\n    parse('abc')\n"


@pytest.fixture(autouse=True)
def sandbox_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "SANDBOX_DIR", tmp_path / "sandbox")


def finding(fid, expected="IndexError", line=3):
    return Finding(id=fid, file="pkg/m.py", line=line, category="logic", severity="medium",
                   message="IndexError on strings without a comma", expected_failure=expected)


def state(findings, errors=()):
    return {"pr_ref": "demo", "diff": "", "files": {}, "static_issues": [], "findings": findings,
            "errors": list(errors)}


def local_docker(args, timeout, check_timeout_kill=None):
    mounts, env = {}, dict(os.environ)
    for i, a in enumerate(args):
        if a == "-v":
            host, _, cont = args[i + 1].rpartition(":")
            mounts[cont] = host
        if a == "-e":
            k, _, v = args[i + 1].partition("=")
            env[k] = v
    src, out = mounts["/src"], mounts["/out"]
    env.update(SRC=src, OUT=out, PYTHON=sys.executable, PYTHONPATH=env["PYTHONPATH"].replace("/src", src))
    subprocess.run(["bash", str(Path(out) / "run.sh"), args[-1]], env=env, capture_output=True, timeout=120)
    return subprocess.CompletedProcess(args, 0, b"", b"")


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.n = list(replies), 0

    def __call__(self, role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        self.n += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return schema(test_code=r)


def ctx_for(tmp_path):
    return nodes.EnvContext("img", repro.selftest_tree(tmp_path), "Review this change.\n\n=== pkg/m.py\n")


def test_no_environment_leaves_everything_unavailable_and_says_so():
    f = finding("a:f0")
    out = nodes.sandbox_node(state([f]), lambda s: None)
    assert out["findings"][0].sandbox_verified is None and out["errors"] == ["sandbox: no environment for this review"]


def test_provider_failure_is_recorded_not_raised():
    def boom(s):
        raise sb.SandboxError("docker is not reachable (is Docker Desktop running?)")
    out = nodes.sandbox_node(state([finding("a:f0")], errors=["earlier"]), boom)
    assert out["errors"] == ["earlier", "sandbox: docker is not reachable (is Docker Desktop running?)"]
    assert out["findings"][0].sandbox_verified is None


def test_finding_without_expected_failure_costs_nothing(monkeypatch, tmp_path):
    fake = FakeLLM([])
    monkeypatch.setattr(llm, "call_llm", fake)
    out = nodes.sandbox_node(state([finding("a:f0", expected=None)]), lambda s: ctx_for(tmp_path))
    f = out["findings"][0]
    assert fake.n == 0 and f.sandbox_verified is None and f.sandbox_log.startswith("no_expected_failure")


def test_quota_exhaustion_stops_the_rest_and_keeps_what_is_done(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "call_llm", FakeLLM([llm.DailyQuotaExhausted("quota")]))
    fs = [finding("a:f0"), finding("a:f1")]
    out = nodes.sandbox_node(state(fs), lambda s: ctx_for(tmp_path))
    assert [f.sandbox_verified for f in out["findings"]] == [None, None]
    assert len(out["errors"]) == 1 and "quota exhausted at a:f0" in out["errors"][0]


def test_an_ordinary_failure_only_affects_that_finding(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "call_llm", FakeLLM([ValueError("junk"), ""]))
    out = nodes.sandbox_node(state([finding("a:f0"), finding("a:f1")]), lambda s: ctx_for(tmp_path), docker=None)
    assert "a:f0: ValueError" in out["errors"][0]
    assert out["findings"][1].sandbox_log.startswith("no_repro")      # the second finding was still processed


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_verified_finding_gets_signal_code_and_log(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "call_llm", FakeLLM([GOOD]))
    f = finding("a:f0")
    out = nodes.sandbox_node(state([f]), lambda s: ctx_for(tmp_path), docker=local_docker)
    g = out["findings"][0]
    assert g.sandbox_verified == 1.0 and g.repro_code == GOOD and g.sandbox_log.startswith("matched")
    assert f.sandbox_verified is None and out["errors"] == []        # the input finding is not mutated