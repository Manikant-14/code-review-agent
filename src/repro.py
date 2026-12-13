"""Sandbox verdict (Phase 4 step 2b-1): turn one repro run into sandbox_verified.

Rules (docs/evaluation.md "Sandbox verdict"), applied to a pytest repro run on the tree the reviewer saw:
  1.0  a test fails, the failure matches expected_failure, and the flagged statement executed
  0.0  every test passes, an assertion exists, and the flagged statement executed (this is the veto)
  None anything else: no expected_failure, timeout, setup or collection error, wrong failure type, a failure
       outside the project, or a flagged statement that never ran. Never a 0.0 by default.
Matching: an exception name (KeyError, StopIteration, requests.TooManyRedirects) must equal the first failing exception's type
and the traceback must pass through the flagged file; any other description is a behaviour claim and needs an
assertion-style failure (AssertionError, or pytest's Failed, which is what "DID NOT RAISE" is).
"Flagged statement" = the innermost statement containing the flagged line (compound statements own only their
header lines), falling back to the next statement within 3 lines, so a comment or continuation line still maps.

CLI (repo root, venv active, Docker running): checks the whole verdict pipeline with synthetic repros whose
outcome is known, in the real sandbox. No LLM is involved.
  python -m src.repro selftest [--case tornado-10]
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src import config, sandbox

EXC_RE = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Z]\w*$")   # KeyError, StopIteration, requests.TooManyRedirects; no spaces
ASSERT_TYPES = frozenset({"AssertionError", "Failed"})
NEXT_STATEMENT_GAP = 3
MOCK_ARTIFACT = re.compile(r"'(?:Magic|Async|NonCallable)?Mock' object")   # the test's own mock caused the failure


@dataclass
class Verdict:
    value: Optional[float]      # 1.0, 0.0 or None (unavailable)
    reason: str
    detail: str = ""


def parse_expected(expected: Optional[str]) -> tuple[str, str]:
    """('none', '') | ('exception', 'KeyError') | ('behaviour', '')."""
    e = (expected or "").strip()
    if e.lower() in ("", "null", "none", "n/a"):
        return "none", ""
    if EXC_RE.match(e):
        return "exception", e.rsplit(".", 1)[-1]
    return "behaviour", ""


def statement_line(source: str, line: int, max_gap: int = NEXT_STATEMENT_GAP) -> Optional[int]:
    """First line of the statement that the flagged line belongs to, or None. Raises SyntaxError on bad source."""
    best = None      # (span, start): innermost wins
    nxt = None
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.stmt):
            continue
        start = node.lineno
        end = getattr(node, "end_lineno", None) or start
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:      # compound statement: only its header belongs to it
            end = max(start, body[0].lineno - 1)
        if start <= line <= end:
            span = end - start
            if best is None or span < best[0] or (span == best[0] and start > best[1]):
                best = (span, start)
        elif start > line and (nxt is None or start < nxt):
            nxt = start
    if best is not None:
        return best[1]
    if nxt is not None and nxt - line <= max_gap:
        return nxt
    return None


def has_assertion(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Assert):
            return True
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("raises", "fail", "warns") or name.startswith("assert"):
                return True
    return False


def _same_file(frame_path: str, finding_file: str) -> bool:
    p = frame_path.replace("\\", "/")
    f = finding_file.replace("\\", "/").lstrip("./")
    return p == f or p.endswith("/" + f)


def judge_repro(finding_file: str, finding_line: int, expected_failure: Optional[str], source: str,
                repro_code: str, run: sandbox.SandboxResult) -> Verdict:
    kind, exc = parse_expected(expected_failure)
    if kind == "none":
        return Verdict(None, "no_expected_failure")
    if run.status == "timeout":
        return Verdict(None, "timeout")
    res = run.result or {}
    if not res:
        return Verdict(None, "setup_error", run.output_tail[-200:])   # pytest never reported: crash, OOM, bad image
    if res.get("collect_errors"):
        return Verdict(None, "collect_error", str(res["collect_errors"][0].get("msg", ""))[-200:])
    tests = res.get("tests", [])
    if any(t.get("when") in ("setup", "teardown") and t.get("outcome") == "failed" for t in tests):
        return Verdict(None, "setup_error", "fixture or teardown failed")
    calls = [t for t in tests if t.get("when") == "call"]
    if not calls:
        return Verdict(None, "no_tests")
    try:
        stmt = statement_line(source, finding_line)
    except (SyntaxError, ValueError):
        return Verdict(None, "unparseable_source")
    covered = stmt is not None and stmt in set(run.executed.get(finding_file, []))
    failed = [t for t in calls if t.get("outcome") == "failed"]
    if failed:
        first = failed[0]
        typ = first.get("exc_type", "")
        if not covered:
            return Verdict(None, "line_not_covered", f"failed with {typ} but the flagged statement never ran")
        if kind == "exception":
            if typ != exc:
                return Verdict(None, "wrong_failure_type", f"expected {exc}, got {typ}")
            if not any(_same_file(fr[0], finding_file) for fr in first.get("frames", [])):
                return Verdict(None, "failure_outside_project", f"{typ} was raised outside {finding_file}")
            if MOCK_ARTIFACT.search(first.get("exc_msg", "")):
                return Verdict(None, "mock_artifact", f"{typ} came from a mock the test built: {first.get('exc_msg', '')[:100]}")
        elif typ not in ASSERT_TYPES:
            return Verdict(None, "wrong_failure_type", f"expected an assertion-style failure, got {typ}")
        return Verdict(1.0, "matched", f"{typ}: {first.get('exc_msg', '')[:120]}")
    if any(t.get("outcome") == "skipped" for t in calls):
        return Verdict(None, "skipped")
    if all(t.get("outcome") == "passed" for t in calls):
        if not covered:
            return Verdict(None, "line_not_covered", "passed, but the flagged statement never ran")
        if not has_assertion(repro_code):
            return Verdict(None, "no_assertion", "passed, but the repro asserts nothing")
        return Verdict(0.0, "clean_and_covered")
    return Verdict(None, "other")


def verify_repro(tag: str, tree: Path, finding_file: str, finding_line: int, expected_failure: Optional[str],
                 repro_code: str, pythonpath: tuple[str, ...] = (), timeout: int = config.SANDBOX_TIMEOUT_SECONDS,
                 docker: Optional[Callable] = None,
                 hardened: bool = False) -> tuple[Verdict, Optional[sandbox.SandboxResult]]:
    """Run one repro in the sandbox and judge it. No Docker call is made when there is nothing to verify."""
    if parse_expected(expected_failure)[0] == "none":
        return Verdict(None, "no_expected_failure"), None
    try:
        source = (Path(tree) / finding_file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return Verdict(None, "source_missing", finding_file), None
    run = sandbox.run_sandbox(tag, Path(tree), "cov", repro=repro_code, pythonpath=pythonpath,
                              timeout=timeout, docker=docker, hardened=hardened)
    return judge_repro(finding_file, finding_line, expected_failure, source, repro_code, run), run


# ---------------------------------------------------------------- selftest: known repros, known verdicts

M_SRC = '''def parse(s):
    parts = s.split(",")
    return parts[1]


def total(items):
    t = 0
    for i in items:
        t += i
    return t - 1
'''
HEAD = "import socket\nimport time\n\nimport pytest\n\nfrom pkg.m import parse, total\n\n\n"


@dataclass
class Scenario:
    name: str
    body: str
    line: int
    expected: Optional[str]
    want: tuple[Optional[float], str]
    timeout: int = 20


SCENARIOS = [
    Scenario("exception matches, line ran", "def test_x():\n    parse('abc')\n", 3, "IndexError", (1.0, "matched")),
    Scenario("behaviour matches (AssertionError)", "def test_x():\n    assert total([1, 2, 3]) == 6\n", 10,
             "returns the wrong total", (1.0, "matched")),
    Scenario("DID NOT RAISE counts as an assertion-style failure",
             "def test_x():\n    with pytest.raises(ValueError):\n        total([1])\n", 10,
             "ValueError not raised when items is odd", (1.0, "matched")),
    Scenario("clean run, line ran: veto", "def test_x():\n    assert total([1, 2, 3]) >= 0\n", 10,
             "returns the wrong total", (0.0, "clean_and_covered")),
    Scenario("wrong exception type", "def test_x():\n    parse('abc')\n", 3, "KeyError", (None, "wrong_failure_type")),
    Scenario("flagged line never ran", "def test_x():\n    assert total([1, 2, 3]) == 6\n", 3,
             "returns the wrong value", (None, "line_not_covered")),
    Scenario("exception raised outside the project", "def test_x():\n    parse('a,b')\n    len(5)\n", 3, "TypeError",
             (None, "failure_outside_project")),
    Scenario("passes but asserts nothing", "def test_x():\n    total([1, 2, 3])\n", 10, "returns the wrong total",
             (None, "no_assertion")),
    Scenario("collection error", "import does_not_exist\n\n\ndef test_x():\n    pass\n", 3, "ImportError",
             (None, "collect_error")),
    Scenario("timeout", "def test_x():\n    time.sleep(60)\n", 3, "IndexError", (None, "timeout"), timeout=5),
    # parse() runs the flagged line first. If the network were on, the connect would succeed, the test would pass and
    # the verdict would be no_assertion instead; an OSError (not an assertion) is what proves the container is offline.
    Scenario("network is off", "def test_x():\n    parse('a,b')\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n",
             3, "the connection succeeds", (None, "wrong_failure_type")),
    Scenario("no expected_failure: no run", "def test_x():\n    parse('abc')\n", 3, None, (None, "no_expected_failure")),
]


def selftest_tree(root: Path) -> Path:
    tree = root / "pkg_tree"
    (tree / "pkg").mkdir(parents=True, exist_ok=True)
    sandbox.write_lf(tree / "pkg" / "__init__.py", "")
    sandbox.write_lf(tree / "pkg" / "m.py", M_SRC)
    return tree


def run_scenarios(tag: str, tree: Path, docker: Optional[Callable] = None, hardened: bool = False) -> list[dict]:
    out = []
    for sc in SCENARIOS:
        v, run = verify_repro(tag, tree, "pkg/m.py", sc.line, sc.expected, HEAD + sc.body,
                              timeout=sc.timeout, docker=docker, hardened=hardened)
        out.append({"name": sc.name, "want": sc.want, "got": (v.value, v.reason), "detail": v.detail,
                    "ok": (v.value, v.reason) == sc.want, "seconds": run.seconds if run else 0.0})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["selftest"])
    ap.add_argument("--case", default="tornado-10", help="any case: its environment image runs the synthetic repros")
    ap.add_argument("--live", action="store_true",
                    help="the environment for submitted code: python 3.11, stdlib only, hardened container")
    a = ap.parse_args(argv)
    try:
        spec = sandbox.live_spec() if a.live else sandbox.read_env_spec(a.case)
        tag, _ = sandbox.ensure_image(spec)
        rows = run_scenarios(tag, selftest_tree(sandbox.SANDBOX_DIR / "selftest"), hardened=a.live)
    except sandbox.SandboxError as e:
        print(f"SETUP ERROR: {e}")
        return 1
    print(f"{'scenario':52s} {'want':26s} {'got':26s} {'sec':>5s}")
    for r in rows:
        mark = "ok" if r["ok"] else "MISMATCH"
        print(f"{r['name']:52s} {str(r['want'][0]) + ' ' + r['want'][1]:26s} "
              f"{str(r['got'][0]) + ' ' + r['got'][1]:26s} {r['seconds']:5.1f}  {mark}")
        if not r["ok"] and r["detail"]:
            print(f"    detail: {r['detail']}")
    bad = sum(not r["ok"] for r in rows)
    print(f"\n{len(rows) - bad} of {len(rows)} as expected")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))