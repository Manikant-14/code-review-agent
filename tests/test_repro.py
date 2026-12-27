import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import repro, sandbox as sb

try:
    import coverage  # noqa: F401
    HAS_COV = True
except ImportError:
    HAS_COV = False
CAN_RUN = sys.platform != "win32" and shutil.which("bash") is not None and HAS_COV


@pytest.fixture(autouse=True)
def sandbox_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "SANDBOX_DIR", tmp_path / "sandbox")
    return tmp_path / "sandbox"


# ---- parse_expected

@pytest.mark.parametrize("text,want", [
    (None, ("none", "")), ("", ("none", "")), ("null", ("none", "")), ("N/A", ("none", "")),
    ("KeyError", ("exception", "KeyError")), ("requests.TooManyRedirects", ("exception", "TooManyRedirects")),
    ("requests.TooManyRedirects not raised when redirects exceed args.max", ("behaviour", "")),
    ("returns an empty list", ("behaviour", "")), ("HTTP 416 expected but receives HTTP 206", ("behaviour", "")),
    ("StopIteration", ("exception", "StopIteration")), ("crash", ("behaviour", "")),
])
def test_parse_expected(text, want):
    assert repro.parse_expected(text) == want


# ---- statement_line

SRC = '''import os


def f(a,
      b):
    """doc"""
    x = (a +
         b)
    # a comment
    if x:
        return 1
    else:
        return 2
'''


@pytest.mark.parametrize("line,want", [
    (1, 1),      # simple statement
    (4, 4),      # function header owns its header lines
    (5, 4),
    (7, 7),      # multi-line statement starts on its first line ...
    (8, 7),      # ... and its continuation line maps back to it
    (9, 10),     # a comment line maps to the next statement
    (10, 10), (11, 11),
    (12, 13),    # 'else:' maps to the next statement
    (13, 13),
])
def test_statement_line(line, want):
    assert repro.statement_line(SRC, line) == want


def test_statement_line_far_from_any_statement_is_none():
    assert repro.statement_line("x = 1\n\n\n\n\n\n", 6) is None


def test_statement_line_bad_source_raises():
    with pytest.raises(SyntaxError):
        repro.statement_line("def (:\n", 1)


def test_has_assertion():
    assert repro.has_assertion("def test_x():\n    assert f() == 1\n")
    assert repro.has_assertion("def test_x():\n    with pytest.raises(KeyError):\n        f()\n")
    assert repro.has_assertion("def test_x(self):\n    self.assertEqual(f(), 1)\n")
    assert not repro.has_assertion("def test_x():\n    f()\n")
    assert not repro.has_assertion("def (:\n")


# ---- judge_repro on recorded runs (no Docker)

FILE = "pkg/m.py"
SRC_M = "def parse(s):\n    parts = s.split(',')\n    return parts[1]\n"


def run_of(tests=None, executed=(3,), collect=None, status="fail", rc=1, result=True):
    res = {"tests": tests if tests is not None else [], "collect_errors": collect or [], "exitstatus": rc}
    return sb.SandboxResult(status, rc, 1.0, "tail", {FILE: list(executed)}, res if result else {})


def fail(typ="IndexError", frames=(("/src/pkg/m.py", 3), ("/src/sandbox_repro_test.py", 9))):
    return {"nodeid": "t", "when": "call", "outcome": "failed", "exc_type": typ, "exc_msg": "boom",
            "frames": [list(f) for f in frames]}


PASS = {"nodeid": "t", "when": "call", "outcome": "passed"}
ASSERTING = "def test_x():\n    assert parse('a,b') == 'b'\n"


def judge(expected, run, code=ASSERTING, line=3):
    return repro.judge_repro(FILE, line, expected, SRC_M, code, run)


def test_judge_exception_match():
    v = judge("IndexError", run_of([fail()]))
    assert (v.value, v.reason) == (1.0, "matched")


def test_judge_exception_dotted_name_matches_last_component():
    v = judge("requests.TooManyRedirects", run_of([fail("TooManyRedirects")]))
    assert v.value == 1.0


def test_judge_wrong_type_and_outside_project_are_unavailable():
    assert judge("KeyError", run_of([fail()])).reason == "wrong_failure_type"
    outside = fail("IndexError", frames=(("/src/sandbox_repro_test.py", 9),))
    assert judge("IndexError", run_of([outside])).reason == "failure_outside_project"


def test_judge_behaviour_accepts_assertion_and_failed_only():
    assert judge("returns nothing", run_of([fail("AssertionError", (("/src/t.py", 5),))])).value == 1.0
    assert judge("not raised", run_of([fail("Failed", (("/src/t.py", 5),))])).value == 1.0
    v = judge("returns nothing", run_of([fail("TypeError")]))
    assert (v.value, v.reason) == (None, "wrong_failure_type")


def test_judge_failure_without_coverage_is_unavailable_even_if_type_matches():
    v = judge("IndexError", run_of([fail()], executed=(1, 2)))
    assert (v.value, v.reason) == (None, "line_not_covered")


def test_judge_clean_and_covered_is_the_veto():
    v = judge("returns nothing", run_of([PASS], status="pass", rc=0))
    assert (v.value, v.reason) == (0.0, "clean_and_covered")


def test_judge_clean_but_uncovered_or_unasserted_is_unavailable():
    assert judge("x y", run_of([PASS], executed=(1,), status="pass", rc=0)).reason == "line_not_covered"
    v = judge("x y", run_of([PASS], status="pass", rc=0), code="def test_x():\n    parse('a,b')\n")
    assert (v.value, v.reason) == (None, "no_assertion")


def test_judge_execution_problems_are_unavailable():
    assert judge("IndexError", run_of([], status="timeout", rc=137)).reason == "timeout"
    assert judge("IndexError", run_of([], result=False, status="error", rc=None)).reason == "setup_error"
    assert judge("IndexError", run_of([], collect=[{"nodeid": "t", "msg": "ImportError"}], status="error", rc=2)).reason == "collect_error"
    assert judge("IndexError", run_of([{"nodeid": "t", "when": "setup", "outcome": "failed"}])).reason == "setup_error"
    assert judge("IndexError", run_of([])).reason == "no_tests"
    skipped = {"nodeid": "t", "when": "call", "outcome": "skipped"}
    assert judge("IndexError", run_of([skipped], status="pass", rc=0)).reason == "skipped"
    assert judge(None, run_of([fail()])).reason == "no_expected_failure"
    assert repro.judge_repro(FILE, 3, "IndexError", "def (:\n", ASSERTING, run_of([fail()])).reason == "unparseable_source"


def test_judge_never_returns_zero_by_default():
    for run in (run_of([], status="timeout", rc=137), run_of([], result=False, status="error", rc=None),
                run_of([fail("Weird")])):
        assert judge("IndexError", run).value != 0.0


# ---- verify_repro short circuits

def test_verify_repro_makes_no_docker_call_without_expected_failure(tmp_path):
    def boom(*a, **k):
        raise AssertionError("docker must not be called")
    v, run = repro.verify_repro("img", tmp_path, FILE, 3, None, ASSERTING, docker=boom)
    assert (v.reason, run) == ("no_expected_failure", None)


def test_verify_repro_missing_source_is_unavailable(tmp_path):
    v, run = repro.verify_repro("img", tmp_path, FILE, 3, "IndexError", ASSERTING, docker=lambda *a, **k: None)
    assert (v.reason, run) == ("source_missing", None)


# ---- the whole pipeline with a stand-in for `docker run`: real run.sh, real pytest, real coverage, real plugin

NO_NETWORK = """import socket


def _refuse(*args, **kwargs):
    raise OSError("network is unreachable (stand-in for --network none)")


socket.socket.connect = _refuse
"""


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
    if args[args.index("--network") + 1] == "none":   # honour the flag: this runs on the host, which may be online
        Path(out, "sitecustomize.py").write_text(NO_NETWORK, encoding="utf-8")
        env["PYTHONPATH"] = out + os.pathsep + env["PYTHONPATH"]
    subprocess.run(["bash", str(Path(out) / "run.sh"), args[-1]], env=env, capture_output=True, timeout=120)
    return subprocess.CompletedProcess(args, 0, b"", b"")


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_every_selftest_scenario_gives_its_expected_verdict(tmp_path):
    rows = repro.run_scenarios("img", repro.selftest_tree(tmp_path), docker=local_docker)
    bad = [(r["name"], r["want"], r["got"], r["detail"]) for r in rows if not r["ok"]]
    assert not bad, bad
    assert len(rows) == len(repro.SCENARIOS) >= 10


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_plugin_records_type_and_traceback_files(tmp_path):
    tree = repro.selftest_tree(tmp_path)
    v, run = repro.verify_repro("img", tree, "pkg/m.py", 3, "IndexError",
                                repro.HEAD + "def test_x():\n    parse('abc')\n", docker=local_docker)
    rec = run.result["tests"][-1] if run.result["tests"][-1]["when"] == "call" else run.result["tests"][-2]
    assert rec["exc_type"] == "IndexError" and rec["outcome"] == "failed"
    assert any(f[0].endswith("pkg/m.py") for f in rec["frames"])
    assert run.executed["pkg/m.py"] and v.value == 1.0


# ---- pilot finding (2026-12-01): a TypeError caused by the test's own Mock must not verify a finding

@pytest.mark.parametrize("msg,blocked", [
    ("'Mock' object is not iterable", True), ("'MagicMock' object is not subscriptable", True),
    ("'Mock' object has no attribute 'x'", True), ("'AsyncMock' object is not callable", True),
    ("'NoneType' object is not iterable", False), ("list index out of range", False),
])
def test_judge_rejects_exceptions_caused_by_the_tests_own_mock(msg, blocked):
    t = {**fail("TypeError"), "exc_msg": msg}
    v = judge("TypeError", run_of([t]))
    assert (v.value, v.reason) == ((None, "mock_artifact") if blocked else (1.0, "matched"))


def test_mock_guard_does_not_touch_behaviour_claims():
    t = {**fail("AssertionError", (("/src/t.py", 5),)), "exc_msg": "assert <Mock id='1'> == 2"}
    assert judge("returns two", run_of([t])).value == 1.0