import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import llm, repro, repro_gen as rg, sandbox as sb

try:
    import coverage  # noqa: F401
    HAS_COV = True
except ImportError:
    HAS_COV = False
CAN_RUN = sys.platform != "win32" and shutil.which("bash") is not None and HAS_COV

FINDING = {"file": "pkg/m.py", "line": 3, "message": "IndexError on strings without a comma",
           "expected_failure": "IndexError"}
GOOD = "from pkg.m import parse\n\n\ndef test_repro():\n    parse('abc')\n"
BAD_IMPORT = "import does_not_exist\n\n\ndef test_repro():\n    pass\n"
TYPE_ERROR = "from pkg.m import parse\n\n\ndef test_repro():\n    parse('a,b')\n    len(5)\n"
REVIEW = "Review this change.\n\n=== pkg/m.py\n@@ new lines 1-3 @@\n    3+|     return parts[1]\n"


@pytest.fixture(autouse=True)
def sandbox_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "SANDBOX_DIR", tmp_path / "sandbox")


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        assert role == "repro" and schema is rg.ReproOut and system == rg.SYSTEM
        self.prompts.append(prompt)
        return schema(test_code=self.replies.pop(0))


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


def never_docker(*a, **k):
    raise AssertionError("the sandbox must not be used here")


def gen(monkeypatch, tmp_path, replies, finding=FINDING, docker=local_docker, **kw):
    fake = FakeLLM(replies)
    monkeypatch.setattr(llm, "call_llm", fake)
    out = rg.generate_and_verify(finding, REVIEW, "img", repro.selftest_tree(tmp_path), docker=docker, **kw)
    return out, fake


# ---- prompt

def test_prompt_carries_the_finding_and_only_that():
    p = rg.build_prompt(REVIEW, FINDING, "pkg.m")
    assert "module path: pkg.m" in p and "expected failure: IndexError" in p and FINDING["message"] in p
    assert "The change under review:" in p and "Review this change." not in p and "line: 3" in p
    assert "fixed" not in p.lower()      # nothing about a fix is passed in


def test_repair_prompt_shows_previous_code_and_error():
    p = rg.build_repair_prompt("BASE", "x = 1\n", "ModuleNotFoundError: nope")
    assert p.startswith("BASE") and "x = 1" in p and "ModuleNotFoundError: nope" in p


# ---- clean_code

def test_clean_code_variants():
    assert rg.clean_code("```python\n" + GOOD + "```") == (GOOD, "")
    assert rg.clean_code(GOOD)[0] == GOOD
    assert rg.clean_code("") == ("", "empty") and rg.clean_code("```python\n\n```")[1] == "empty"
    assert "syntax error" in rg.clean_code("def (:")[1]
    assert "no test function" in rg.clean_code("x = 1\n")[1]


def test_clean_code_rejects_syntax_newer_than_the_projects_python():
    walrus = "def test_repro():\n    if (n := 3):\n        assert n\n"
    assert "syntax error for python 3.7" in rg.clean_code(walrus, "3.7")[1]
    assert rg.clean_code(walrus, "3.9")[1] == ""


# ---- generate_and_verify

def test_no_expected_failure_makes_no_model_or_docker_call(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, [], finding={**FINDING, "expected_failure": None}, docker=never_docker)
    assert (out.verdict.reason, out.attempts, fake.prompts) == ("no_expected_failure", 0, [])


def test_model_declining_is_final(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, [""], docker=never_docker)
    assert (out.verdict.reason, out.attempts, len(fake.prompts)) == ("no_repro", 1, 1)


def test_invalid_code_gets_one_repair_attempt_then_stops(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, ["def (:", "def (:"], docker=never_docker)
    assert (out.verdict.reason, out.attempts) == ("invalid_code", 2)
    assert "Your previous test could not run" in fake.prompts[1] and "syntax error" in fake.prompts[1]


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_first_attempt_success(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, [GOOD])
    assert (out.verdict.value, out.verdict.reason, out.attempts, len(fake.prompts)) == (1.0, "matched", 1, 1)
    assert out.code == GOOD and out.run.status == "fail"


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_collection_error_is_repaired_once_with_the_error_shown(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, [BAD_IMPORT, GOOD])
    assert (out.verdict.value, out.attempts) == (1.0, 2)
    assert "does_not_exist" in fake.prompts[1] and BAD_IMPORT.strip() in fake.prompts[1]


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_a_failure_for_the_wrong_reason_is_judged_not_retried(monkeypatch, tmp_path):
    out, fake = gen(monkeypatch, tmp_path, [TYPE_ERROR, GOOD])
    assert (out.verdict.value, out.attempts, len(fake.prompts)) == (None, 1, 1)
    assert out.verdict.reason == "wrong_failure_type" and len(fake.replies) == 1


@pytest.mark.skipif(not CAN_RUN, reason="needs bash and coverage (skipped on Windows)")
def test_py37_incompatible_code_is_repaired_before_any_run(monkeypatch, tmp_path):
    walrus = "from pkg.m import parse\n\n\ndef test_repro():\n    if (n := 1):\n        parse('abc')\n"
    out, fake = gen(monkeypatch, tmp_path, [walrus, GOOD], py_minor="3.7")
    assert (out.verdict.value, out.attempts) == (1.0, 2) and "python 3.7" in fake.prompts[1]