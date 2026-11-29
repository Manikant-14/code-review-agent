import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark import sandbox_bakeoff as bo
from benchmark.judge import JUDGE_PROMPT_VERSION
from src import config, llm, repro_gen as rg, sandbox as sb

try:
    import coverage  # noqa: F401
    HAS_COV = True
except ImportError:
    HAS_COV = False
HAS_GIT = shutil.which("git") is not None
CAN_RUN = sys.platform != "win32" and shutil.which("bash") is not None and HAS_COV and HAS_GIT

FIXED_SRC = 'def parse(s):\n    parts = s.split(",")\n    return parts[1] if len(parts) > 1 else None\n'
BUGGY_SRC = 'def parse(s):\n    parts = s.split(",")\n    return parts[1]\n'
IMPORT_ERR = "from pkg.m import parse\n\n\ndef test_repro():\n    parse('abc')\n"
FALSE_ASSERT = "from pkg.m import parse\n\n\ndef test_repro():\n    assert parse('a,b') == 'zzz'\n"


# ---- pure pieces

def test_slug():
    assert bo.slug("gemini:gemini-3.5-flash-lite") == "gemini-gemini-3-5-flash-lite"


def rec(fid, value, reason="matched", detail="", oracle=None):
    return {"finding_id": fid, "value": value, "reason": reason, "detail": detail, "oracle_status": oracle}


def test_report_counts_false_verifications_and_wrong_vetoes():
    signals = {
        "t1": rec("t1", 1.0, oracle="pass"), "t2": rec("t2", 0.0, "clean_and_covered"),
        "t3": rec("t3", None, "line_not_covered"), "f1": rec("f1", 1.0, detail="AssertionError: x"),
        "f2": rec("f2", None, "no_assertion"), "p1": rec("p1", 1.0),
    }
    labels = {"t1": True, "t2": True, "t3": True, "f1": False, "f2": False, "p1": None}
    text = "\n".join(bo.report(signals, labels))
    assert "FALSE VERIFICATIONS (false finding, sandbox_verified = 1.0): 1 of 2" in text
    assert "WRONGLY VETOED (true finding, sandbox_verified = 0.0): 1 of 3" in text
    assert "true findings verified 1.0: 1; of those the same repro passes on the fixed tree: 1" in text
    assert "line_not_covered=1" in text and "no_assertion=1" in text
    assert any(line.startswith("pending") for line in text.splitlines())


def test_load_signals_filters_model_and_version_and_keeps_the_last(tmp_path):
    p = tmp_path / "s.jsonl"
    rows = [
        {"finding_id": "a", "model": "m1", "prompt_version": rg.PROMPT_VERSION, "value": None, "reason": "error"},
        {"finding_id": "a", "model": "m1", "prompt_version": rg.PROMPT_VERSION, "value": 1.0, "reason": "matched"},
        {"finding_id": "b", "model": "m2", "prompt_version": rg.PROMPT_VERSION, "value": 1.0, "reason": "matched"},
        {"finding_id": "c", "model": "m1", "prompt_version": "old", "value": 1.0, "reason": "matched"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    assert {k: v["reason"] for k, v in bo.load_signals(p, "m1").items()} == {"a": "matched"}


# ---- the whole replay on a synthetic project: fake model, real run.sh/pytest/coverage, docker stand-in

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


def make_world(tmp_path, monkeypatch):
    def git(repo, *a):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", *a],
                              check=True, capture_output=True, text=True).stdout
    repo = tmp_path / "repos" / "demo"
    (repo / "pkg").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "m.py").write_text(FIXED_SRC, encoding="utf-8")
    git(repo, "add", "."); git(repo, "commit", "-qm", "fixed")
    fixed = git(repo, "rev-parse", "HEAD").strip()
    (repo / "pkg" / "m.py").write_text(BUGGY_SRC, encoding="utf-8")
    git(repo, "commit", "-qam", "buggy")
    buggy = git(repo, "rev-parse", "HEAD").strip()
    bug = tmp_path / "bi" / "demo" / "bugs" / "1"
    bug.mkdir(parents=True)
    (bug / "bug.info").write_text('python_version="3.7.0"\n', encoding="utf-8")
    (bug / "run_test.sh").write_text("true\n", encoding="utf-8")
    case = tmp_path / "cases" / "demo-1"
    case.mkdir(parents=True)
    (case / "meta.json").write_text(json.dumps({
        "case_id": "demo-1", "project": "demo", "split": "dev", "buggy_commit": buggy, "fixed_commit": fixed,
        "files": ["pkg/m.py"], "bug_locations": [{"file": "pkg/m.py", "start": 2, "end": 3}]}), encoding="utf-8")
    (case / "positive.diff").write_text(git(repo, "diff", fixed, buggy), encoding="utf-8")
    (case / "negative.diff").write_text(git(repo, "diff", buggy, fixed), encoding="utf-8")
    monkeypatch.setattr(sb, "BUGSINPY", tmp_path / "bi")
    monkeypatch.setattr(sb, "REPOS", tmp_path / "repos")
    monkeypatch.setattr(sb, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(sb, "SANDBOX_DIR", tmp_path / "sandbox")
    monkeypatch.setattr(sb, "ensure_image", lambda spec, docker=None, log=print: ("img", []))
    monkeypatch.setattr(bo.review_input, "REPOS_DIR", tmp_path / "repos")

    def f(fid, line, msg, ef):
        return {"id": fid, "file": "pkg/m.py", "line": line, "category": "logic", "severity": "medium",
                "message": msg, "expected_failure": ef, "self_confidence": 0.8}
    runs = [
        {"run_id": "demo-1:positive:s0", "case_id": "demo-1", "kind": "positive", "sample": 0, "status": "ok",
         "findings": [f("demo-1:positive:s0:f0", 3, "IndexError when there is no comma", "IndexError"),
                      f("demo-1:positive:s0:f1", 40, "style nit", None)]},
        {"run_id": "demo-1:negative:s0", "case_id": "demo-1", "kind": "negative", "sample": 0, "status": "ok",
         "findings": [f("demo-1:negative:s0:f0", 3, "IndexError when there is no comma", "IndexError"),
                      f("demo-1:negative:s0:f1", 3, "FALSEASSERT parse returns the wrong value", "returns the wrong value")]},
        {"run_id": "demo-1:positive:s9", "case_id": "demo-1", "kind": "positive", "sample": 9, "status": "error",
         "findings": []},
    ]
    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text("\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"finding_id": "demo-1:positive:s0:f0", "status": "ok", "verdict": "yes",
                                  "prompt_version": JUDGE_PROMPT_VERSION}) + "\n", encoding="utf-8")
    return runs_path, labels, tmp_path / "cases"


@pytest.mark.skipif(not CAN_RUN, reason="needs bash, git and coverage (skipped on Windows)")
def test_replay_end_to_end_with_oracle_labels_and_resume(tmp_path, monkeypatch):
    runs, labels, cases = make_world(tmp_path, monkeypatch)
    calls = []

    def fake(role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        calls.append(prompt)
        return schema(test_code=FALSE_ASSERT if "FALSEASSERT" in prompt else IMPORT_ERR)
    monkeypatch.setattr(llm, "call_llm", fake)
    out = tmp_path / "sig" / "s.jsonl"
    seen = []
    stats = bo.replay(runs, out, "gemini:test-model", oracle=True, cases_dir=cases, docker=local_docker,
                      on_record=seen.append)
    assert stats == {"processed": 4, "skipped": 0, "stopped": None}
    got = {r["finding_id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    tp = got["demo-1:positive:s0:f0"]
    assert (tp["value"], tp["reason"], tp["oracle_status"]) == (1.0, "matched", "pass")   # fails on buggy, passes on fixed
    assert "parse('abc')" in tp["repro_code"] and tp["kind"] == "positive" and tp["attempts"] == 1
    assert got["demo-1:positive:s0:f1"]["reason"] == "no_expected_failure"
    neg0 = got["demo-1:negative:s0:f0"]
    assert (neg0["value"], neg0["reason"]) == (None, "no_assertion")          # clean on the fixed tree, asserts nothing
    neg1 = got["demo-1:negative:s0:f1"]
    assert (neg1["value"], neg1["reason"]) == (1.0, "matched")                # a FALSE finding verified: must be reported
    assert len(calls) == 3                                                    # none for the finding without expected_failure
    assert b"\r\n" not in out.read_bytes()

    stats2 = bo.replay(runs, out, "gemini:test-model", oracle=True, cases_dir=cases, docker=local_docker)
    assert stats2["processed"] == 0 and stats2["skipped"] == 4 and len(calls) == 3   # resume: nothing redone

    is_tp = bo.build_labels(runs, labels, cases)
    assert is_tp["demo-1:positive:s0:f0"] is True and is_tp["demo-1:negative:s0:f1"] is False
    text = "\n".join(bo.report(bo.load_signals(out, "gemini:test-model"), is_tp))
    assert "FALSE VERIFICATIONS (false finding, sandbox_verified = 1.0): 1 of 3" in text
    assert "WRONGLY VETOED (true finding, sandbox_verified = 0.0): 0 of 1" in text
    assert "passes on the fixed tree: 1" in text


@pytest.mark.skipif(not CAN_RUN, reason="needs bash, git and coverage (skipped on Windows)")
def test_replay_stops_cleanly_on_quota_and_retries_errors(tmp_path, monkeypatch):
    runs, labels, cases = make_world(tmp_path, monkeypatch)
    state = {"n": 0}

    def fake(role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        state["n"] += 1
        if state["n"] == 1:
            raise ValueError("model returned junk")           # an ordinary failure: recorded as an error
        if state["n"] == 2:
            raise llm.DailyQuotaExhausted("quota")            # stop, keep what is done
        return schema(test_code=IMPORT_ERR)
    monkeypatch.setattr(llm, "call_llm", fake)
    out = tmp_path / "s.jsonl"
    stats = bo.replay(runs, out, "m", cases_dir=cases, docker=local_docker)
    assert "daily quota exhausted" in stats["stopped"]
    first = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["reason"] for r in first] == ["error"]
    stats = bo.replay(runs, out, "m", cases_dir=cases, docker=local_docker)      # the error is retried, the rest runs
    assert stats["stopped"] is None
    last = bo.load_signals(out, "m")
    assert last["demo-1:positive:s0:f0"]["reason"] != "error" and len(last) == 4


def test_replay_stops_when_the_sandbox_is_unavailable(tmp_path, monkeypatch):
    if not HAS_GIT:
        pytest.skip("git not available")
    runs, labels, cases = make_world(tmp_path, monkeypatch)

    def down(spec, docker=None, log=print):
        raise sb.SandboxError("docker is not reachable (is Docker Desktop running?)")
    monkeypatch.setattr(sb, "ensure_image", down)
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: pytest.fail("no model call without a sandbox"))
    stats = bo.replay(runs, tmp_path / "s.jsonl", "m", cases_dir=cases)
    assert "sandbox unavailable" in stats["stopped"] and stats["processed"] == 0


def test_main_rejects_a_model_that_is_not_distinct(capsys):
    assert bo.main(["x.jsonl", "--model", config.MODELS["judge"]]) == 2
    assert bo.main(["x.jsonl", "--model", "nonsense"]) == 2
    assert "differ from the reviewer" in capsys.readouterr().out