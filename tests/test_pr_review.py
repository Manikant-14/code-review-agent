import subprocess

import pytest

from src import pr_review, review
from src.config import Category, Severity
from src.state import Finding

G = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false"]


def git(repo, *args):
    r = subprocess.run([*G, "-C", str(repo), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def commit(repo, files, msg="c", delete=()):
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text if isinstance(text, bytes) else text.encode())
    for rel in delete:
        (repo / rel).unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    return r


def _finding(path, line, fid="pr:f0"):
    return Finding(id=fid, file=path, line=line, category=Category.LOGIC, severity=Severity.HIGH,
                   message="Bad <b>thing</b> by @someone | x", expected_failure=None, self_confidence=0.9)


def test_collects_changed_python_files_and_skips_the_rest(repo):
    base = commit(repo, {"a.py": "x = 1\n", "c.py": "y = 1\n", "tests/test_a.py": "t = 1\n", "README.md": "hi\n"})
    head = commit(repo, {"a.py": "x = 2\n", "b.py": "z = 1\n", "tests/test_a.py": "t = 2\n", "README.md": "ho\n"},
                  delete=["c.py"])
    ch = pr_review.collect_changes(repo, base, head)
    assert ch.reviewed == ["a.py", "b.py"] and ch.old == {"a.py": "x = 1\n"} and ch.new["b.py"] == "z = 1\n"
    assert dict(ch.skipped) == {"c.py": "deleted file", "tests/test_a.py": "test file"}
    assert "tests/test_a.py" in pr_review.collect_changes(repo, base, head, include_tests=True).reviewed


def test_diff_is_taken_from_the_merge_base_like_a_pull_request(repo):
    base = commit(repo, {"a.py": "x = 1\n"})
    git(repo, "checkout", "-q", "-b", "feature")
    head = commit(repo, {"f.py": "f = 1\n"})
    git(repo, "checkout", "-q", "main")
    main_tip = commit(repo, {"m.py": "m = 1\n"})
    ch = pr_review.collect_changes(repo, main_tip, head)
    assert ch.reviewed == ["f.py"] and base != main_tip


def test_file_count_size_and_encoding_limits_are_reported_not_silent(repo):
    base = commit(repo, {"keep.py": "k = 1\n"})
    files = {f"f{i}.py": "v = 1\n" + "w = 2\n" * i for i in range(1, 6)}
    files["huge.py"] = "x = 1\n" * 10_000
    files["bad.py"] = b"s = '\xff\xfe'\n"
    head = commit(repo, files)
    ch = pr_review.collect_changes(repo, base, head)
    assert len(ch.new) == review.MAX_FILES
    why = dict(ch.skipped)
    assert "too large" in why["huge.py"] and "UTF-8" in why["bad.py"]
    assert sum("limit of 3 files" in w for w in why.values()) == 2          # 5 small files, 3 fit
    assert "huge.py" not in ch.new and "bad.py" not in ch.new


def test_empty_pull_request_renders_a_plain_message(repo):
    base = commit(repo, {"a.py": "x = 1\n"})
    head = commit(repo, {"README.md": "docs\n"})
    ch, res = pr_review.review_pr(repo, base, head, review_fn=lambda s: [])
    assert res is None and ch.new == {}
    md = pr_review.render_markdown(ch, res)
    assert md.startswith(pr_review.MARKER) and "No reviewable Python changes" in md


def test_review_pr_end_to_end_with_a_fake_reviewer(repo):
    base = commit(repo, {"pkg/m.py": "def f(x):\n    return x + 1\n"})
    head = commit(repo, {"pkg/m.py": "def f(x):\n    return x + 2\n", "tests/test_m.py": "t = 1\n"})
    seen = {}

    def fake(state):
        seen["called"] = True
        return [_finding("pkg/m.py", 2)]

    ch, res = pr_review.review_pr(repo, base, head, review_fn=fake, use_critic=False)
    assert seen and res.findings[0].file == "pkg/m.py"
    md = pr_review.render_markdown(ch, res)
    assert md.count(pr_review.MARKER) == 1 and "#### Needs your check (1)" in md and "High confidence (" not in md
    assert "`pkg/m.py:2`" in md and "tests/test_m.py" in md and "test file" in md
    assert "&lt;b&gt;" in md and "<b>" not in md and "&#64;someone" in md and "@someone" not in md and "&#124;" in md


def test_report_lists_high_confidence_first_and_fences_repro_code_safely():
    f = {"file": "a.py", "line": 3, "category": "logic", "severity": "high", "message": "m", "decision": "auto_post",
         "signals": {"sandbox": 1.0, "critic": 1.0, "static": None}, "sandbox_reason": None,
         "repro_code": "def test_x():\n    s = '```'\n    assert False\n"}
    g = dict(f, decision="escalate", repro_code=None, signals={"sandbox": None, "critic": 0.0, "static": None},
             sandbox_reason="no_assertion", message="other")
    text = pr_review._finding_md(f)
    assert "````python" in text and "failed in the sandbox as predicted" in text
    assert "no executed test (no assertion)" in pr_review._finding_md(g) and "does not agree" in pr_review._finding_md(g)


def test_sandbox_factory_is_used_and_cleaned_up(repo, monkeypatch):
    base = commit(repo, {"m.py": "def f():\n    return 1\n"})
    head = commit(repo, {"m.py": "def f():\n    return 2\n"})

    def image_present(args, timeout, check_timeout_kill=None):
        return subprocess.CompletedProcess(args, 0, b"", b"")

    from src import repro, repro_gen
    seen = {}

    def gen(finding, review_text, tag, tree, pythonpath=(), py_minor="3.7", docker=None, max_attempts=None, hardened=False):
        seen.update(hardened=hardened, tree=tree, has_file=(tree / "m.py").exists())
        return repro_gen.Generated(repro.Verdict(1.0, "verified", "x"), code="def test_x():\n    pass\n")

    monkeypatch.setattr(repro_gen, "generate_and_verify", gen)
    f = _finding("m.py", 2)
    f.expected_failure = "AssertionError"
    ch, res = pr_review.review_pr(repo, base, head, review_fn=lambda s: [f], use_critic=False, use_sandbox=True,
                                  docker=image_present)
    assert res.stages == ["static", "sandbox", "gate"] and res.findings[0].sandbox_verified == 1.0
    assert seen["hardened"] is True and seen["has_file"] and not seen["tree"].exists()


def test_git_failure_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError):
        pr_review._git(tmp_path, "rev-parse", "HEAD")