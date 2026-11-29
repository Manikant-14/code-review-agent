"""Repro generation (Phase 4 step 2b-2): one pytest test per executable finding, run in the sandbox, judged.

The writer model (config.MODELS["repro"]) sees only what the reviewer saw (diff plus enclosing function) and the
finding. It never sees the fixed commit, BugsInPy's tests or labels. At most REPRO_MAX_ATTEMPTS attempts: a second
attempt happens only when the first test is not valid Python for the project's version or fails at collection
(an import or syntax problem); a test that runs and fails for the wrong reason is judged as it is, not retried.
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

PROMPT_VERSION = "repro-v1"
REPAIRABLE = frozenset({"collect_error"})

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
    "6) If the expected failure is an exception, call the code so that the exception propagates and do not catch "
    "it, unless the correct behaviour is to raise, in which case use pytest.raises. "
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


@dataclass
class Generated:
    verdict: repro.Verdict
    code: str = ""
    attempts: int = 0
    run: Optional[sandbox.SandboxResult] = None
    notes: list[str] = field(default_factory=list)


def generate_and_verify(finding: dict, review_text: str, tag: str, tree: Path, pythonpath: tuple[str, ...] = (),
                        py_minor: str = "3.7", docker: Optional[Callable] = None,
                        max_attempts: Optional[int] = None) -> Generated:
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
        verdict, run = repro.verify_repro(tag, tree, finding["file"], finding["line"], finding["expected_failure"],
                                          code, pythonpath, docker=docker)
        out.verdict, out.code, out.run = verdict, code, run
        if verdict.reason in REPAIRABLE and attempt < max_attempts:
            out.notes.append(f"attempt {attempt}: {verdict.reason}")
            prompt = build_repair_prompt(base, code, (run.output_tail if run else verdict.detail)[-config.REPRO_OUTPUT_TAIL_CHARS:])
            continue
        break
    return out