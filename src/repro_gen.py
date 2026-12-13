"""Repro generation (Phase 4 step 2b-2): one pytest test per executable finding, run in the sandbox, judged.

The writer model (config.MODELS["repro"]) sees only what the reviewer saw (diff plus enclosing function) and the
finding. It never sees the fixed commit, BugsInPy's tests or labels. At most REPRO_MAX_ATTEMPTS attempts: a second
attempt happens only when the first test is invalid for the project's version, expects the bug instead of testing
against it (pytest.raises of the expected failure), fails at collection, or never reaches the flagged statement;
a test that reaches it and then fails for the wrong reason is judged as it is, not retried.
Verdict rules live in src/repro.py. Pre-registered in docs/evaluation.md ("Repro generation").
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel

from src import config, llm, repro, sandbox
from src.review_input import PROMPT_HEAD

PROMPT_VERSION = "repro-v2"
REPAIRABLE = frozenset({"collect_error", "line_not_covered"})

SYSTEM = (
    "You write one small pytest test that checks whether a suspected bug in a Python project is real. You are "
    "given a code change, one suspected bug in it, and the failure the reviewer expects. Rules: "
    "1) The test must assert the CORRECT behaviour, so that it fails when the suspected bug is present and passes "
    "when the code is right. "
    "2) Import the code under test from the project package using the module path given; the project root is "
    "already on sys.path. "
    "3) The test must be offline and deterministic: no network, no sleeping, no subprocesses, no files outside "
    "pytest's tmp_path; replace collaborators with unittest.mock when needed. "
    "4) It must run on the project's Python version (3.7 for most projects): no walrus operator, no match "
    "statement, no X | Y type unions. "
    "5) One test function named test_repro, at most 40 lines, imports at the top. "
    "6) The expected failure is what goes wrong when the bug is present. If it is an exception, the test must let "
    "that exception propagate on buggy code and pass on correct code: do NOT wrap the call in pytest.raises for "
    "that exception, because that would pass on the bug and fail on the fix. Use pytest.raises only when the claim "
    "is that an exception is NOT raised. "
    "7) If you cannot build a meaningful test, return an empty test_code. "
    'Reply with only a JSON object like {"test_code": "..."}'
)


class ReproOut(BaseModel):
    test_code: str


def build_prompt(review_text: str, finding: dict, module: str) -> str:
    head = review_text.replace(PROMPT_HEAD, "The change under review:\n\n", 1)
    return (f"{head}\n\n---\nSuspected bug to check (reported by a reviewer of the change above):\n"
            f"  file: {finding['file']}   module path: {module}\n"
            f"  line: {finding['line']}   (new-file line numbers, as in the listing above)\n"
            f"  claim: {finding['message']}\n"
            f"  expected failure: {finding['expected_failure']}\n\nWrite the test.")


def build_repair_prompt(base: str, previous: str, error_tail: str) -> str:
    return (f"{base}\n\nYour previous test could not run.\n\nPrevious test:\n```python\n{previous.strip()}\n```\n\n"
            f"What went wrong:\n```\n{error_tail.strip()}\n```\n\nReturn the complete corrected test.")


def clean_code(text: str, py_minor: str = "3.7") -> tuple[str, str]:
    """-> (code, "") or ("", reason). Strips a markdown fence; checks the code parses for the project's Python."""
    t = (text or "").strip()
    m = re.match(r"^```(?:python|py)?[ \t]*\n(.*?)\n```\s*$", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t:
        return "", "empty"
    try:
        fv = tuple(int(x) for x in py_minor.split(".")[:2])
        try:
            tree = ast.parse(t, feature_version=fv)
        except ValueError:                    # a version this interpreter cannot emulate: plain parse
            tree = ast.parse(t)
    except SyntaxError as e:
        return "", f"syntax error for python {py_minor}: {e.msg} (line {e.lineno})"
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
               for n in ast.walk(tree)):
        return "", "no test function (a function whose name starts with test_)"
    return t + "\n", ""


def expects_the_bug(code: str, expected: Optional[str]) -> bool:
    """True when the test wraps the call in pytest.raises(<the expected failure>): that checks FOR the bug."""
    kind, exc = repro.parse_expected(expected)
    if kind != "exception":
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and n.args:
            f = n.func
            if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) == "raises":
                for a in ast.walk(n.args[0]):
                    if (a.attr if isinstance(a, ast.Attribute) else getattr(a, "id", None)) == exc:
                        return True
    return False


def repair_note(verdict: repro.Verdict, run: Optional[sandbox.SandboxResult], finding: dict) -> str:
    """What the writer is shown on a repair attempt: the run output, or why the flagged code never ran."""
    tail = (run.output_tail if run else verdict.detail)[-config.REPRO_OUTPUT_TAIL_CHARS:]
    if verdict.reason != "line_not_covered":
        return tail
    where = f"{finding['file']} line {finding['line']}"
    if run is not None and run.status == "fail":
        return (f"{tail}\n\nThe test failed before the code at {where} ran, so it proves nothing about it. Fix the "
                "test (for example the call signature, or the objects it builds) so that execution reaches that line.")
    return (f"The test ran but the code at {where} never executed. Change the inputs or the call so that execution "
            "reaches it.")


@dataclass
class Generated:
    verdict: repro.Verdict
    code: str = ""
    attempts: int = 0
    run: Optional[sandbox.SandboxResult] = None
    notes: list[str] = field(default_factory=list)


def generate_and_verify(finding: dict, review_text: str, tag: str, tree: Path, pythonpath: tuple[str, ...] = (),
                        py_minor: str = "3.7", docker: Optional[Callable] = None,
                        max_attempts: Optional[int] = None, hardened: bool = False) -> Generated:
    """One finding -> a repro, run and judged. No model call and no Docker call for a finding without expected_failure."""
    max_attempts = max_attempts or config.REPRO_MAX_ATTEMPTS
    if repro.parse_expected(finding.get("expected_failure"))[0] == "none":
        return Generated(repro.Verdict(None, "no_expected_failure"))
    base = build_prompt(review_text, finding, sandbox.module_name(finding["file"]))
    prompt = base
    out = Generated(repro.Verdict(None, "generation_failed"))
    for attempt in range(1, max_attempts + 1):
        reply = llm.call_llm("repro", prompt, system=SYSTEM, schema=ReproOut, sample=attempt - 1)
        out.attempts = attempt
        code, why = clean_code(reply.test_code, py_minor)
        if not code:
            if why == "empty":
                out.verdict = repro.Verdict(None, "no_repro", "the model declined to write a test")
                break
            out.verdict = repro.Verdict(None, "invalid_code", why)
            out.notes.append(f"attempt {attempt}: {why}")
            prompt = build_repair_prompt(base, reply.test_code, why)
            continue
        if expects_the_bug(code, finding["expected_failure"]):
            why = ("the test wraps the call in pytest.raises for the expected failure, which passes when the bug is "
                   "present and fails on correct code. Let the exception propagate instead and assert the correct behaviour")
            out.verdict = repro.Verdict(None, "invalid_code", why)
            out.notes.append(f"attempt {attempt}: inverted expectation")
            prompt = build_repair_prompt(base, code, why)
            continue
        verdict, run = repro.verify_repro(tag, tree, finding["file"], finding["line"], finding["expected_failure"],
                                          code, pythonpath, docker=docker, hardened=hardened)
        out.verdict, out.code, out.run = verdict, code, run
        if verdict.reason in REPAIRABLE and attempt < max_attempts:
            out.notes.append(f"attempt {attempt}: {verdict.reason}")
            prompt = build_repair_prompt(base, code, repair_note(verdict, run, finding))
            continue
        break
    return out