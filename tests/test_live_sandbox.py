import subprocess
from pathlib import Path

from src import config, repro, repro_gen, review, sandbox as sb
from src.config import Category, Severity
from src.state import Decision, Finding

OLD = "def f(x):\n    return x + 1\n"
NEW = "def f(x):\n    return x + 2\n"


def recording_docker(rec, rc=0):
    def run(args, timeout, check_timeout_kill=None):
        rec.append(args)
        out = next(Path(a.rsplit(":/out", 1)[0]) for a in args if a.endswith(":/out"))
        (out / "rc").write_text(f"{rc}\n")
        (out / "output.log").write_text("ok")
        return subprocess.CompletedProcess(args, 0, b"", b"")
    return run


def image_present(args, timeout, check_timeout_kill=None):
    return subprocess.CompletedProcess(args, 0, b"", b"")      # `docker image inspect` succeeds


def _finding(fid="live:f0", line=2):
    return Finding(id=fid, file="snippet.py", line=line, category=Category.LOGIC, severity=Severity.LOW,
                   message="m", expected_failure="AssertionError", self_confidence=0.9)


def test_hardened_run_adds_the_untrusted_code_flags(tmp_path):
    rec = []
    sb.run_sandbox("img", tmp_path, "cmd", command="true\n", docker=recording_docker(rec), hardened=True)
    j = " ".join(rec[0])
    for flag in ("--read-only", "--cap-drop ALL", "--security-opt no-new-privileges", "--user 65534:65534",
                 f"--memory-swap {config.SANDBOX_MEMORY}", "--network none", f"{tmp_path}:/src:ro"):
        assert flag in j, flag
    assert rec[0].index("--read-only") < rec[0].index("img")        # flags go before the image name


def test_default_run_is_unchanged(tmp_path):
    rec = []
    sb.run_sandbox("img", tmp_path, "cmd", command="true\n", docker=recording_docker(rec))
    j = " ".join(rec[0])
    assert "--read-only" not in j and "--user" not in j and ":ro" not in j and f"{tmp_path}:/src " in j


def test_hardened_flag_reaches_the_sandbox_through_verify_repro(tmp_path):
    rec = []
    repro.verify_repro("img", repro.selftest_tree(tmp_path), "pkg/m.py", 3, "IndexError",
                       "def test_x():\n    pass\n", docker=recording_docker(rec), hardened=True)
    assert "--cap-drop" in rec[0]


def test_live_spec_is_stdlib_only_python_311():
    spec = sb.live_spec()
    assert spec.python_minor == "3.11" and spec.requirements == []


def test_live_provider_writes_the_new_files_and_marks_the_context_hardened():
    trees = []
    ctx = review.live_env_provider({"pkg/a.py": NEW}, "TEXT", image_present, trees)({})
    try:
        assert ctx.hardened and ctx.py_minor == "3.11" and ctx.review_text == "TEXT" and ctx.tree == trees[0]
        assert (ctx.tree / "pkg" / "a.py").read_text() == NEW
    finally:
        import shutil
        shutil.rmtree(ctx.tree, ignore_errors=True)


def test_review_change_with_sandbox_verifies_hardens_and_cleans_up(monkeypatch):
    seen = {}

    def gen(finding, review_text, tag, tree, pythonpath=(), py_minor="3.7", docker=None, max_attempts=None,
            hardened=False):
        seen.update(hardened=hardened, tree=Path(tree), existed=(Path(tree) / "snippet.py").exists(), py=py_minor)
        return repro_gen.Generated(repro.Verdict(1.0, "verified", "x"), code="def test_x():\n    pass\n")

    monkeypatch.setattr(repro_gen, "generate_and_verify", gen)
    res = review.review_change(OLD, NEW, review_fn=lambda s: [_finding()], use_critic=False, static=False,
                               use_sandbox=True, docker=image_present)
    f = res.findings[0]
    assert res.stages == ["sandbox", "gate"] and f.sandbox_verified == 1.0 and f.decision == Decision.AUTO_POST
    assert seen["hardened"] is True and seen["existed"] and seen["py"] == "3.11"
    assert not seen["tree"].exists()                                  # the submitted code does not stay on disk


def test_sandbox_failure_leaves_the_signal_unavailable_and_still_cleans_up(monkeypatch):
    def broken(args, timeout, check_timeout_kill=None):
        return subprocess.CompletedProcess(args, 1, b"", b"Cannot connect to the Docker daemon")
    res = review.review_change(OLD, NEW, review_fn=lambda s: [_finding()], use_critic=False, static=False,
                               use_sandbox=True, docker=broken)
    f = res.findings[0]
    assert f.sandbox_verified is None and f.decision == Decision.ESCALATE
    assert any(e.startswith("sandbox:") for e in res.errors)