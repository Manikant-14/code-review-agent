from pathlib import Path

from src import jobs, pr_review, review
from src.config import Category, Severity
from src.state import Decision, Finding


def _args(tmp_path, limit=2):
    return ["--repo", "x", "--base", "a", "--head", "b", "--quota-limit", str(limit), "--out", str(tmp_path / "report.md")]


def _setup(monkeypatch, store, reviewable=True, result=None):
    ch = pr_review.PRChange(new={"a.py": "x = 1\n"} if reviewable else {})
    monkeypatch.setattr(pr_review, "collect_changes", lambda *a, **k: ch)
    monkeypatch.setattr(jobs, "get_store", lambda: store)
    calls = []

    def fake_review_pr(*a, **k):
        calls.append(1)
        return ch, result

    monkeypatch.setattr(pr_review, "review_pr", fake_review_pr)
    return calls


def _res(errors=()):
    f = Finding(id="r:f0", file="a.py", line=1, category=Category.LOGIC, severity=Severity.HIGH, message="m",
                confidence=0.5, decision=Decision.ESCALATE, reason="no_signals")
    return review.ReviewResult("r", [] if errors else [f], list(errors), ["gate"], "", {})


def test_used_up_budget_skips_the_review_and_says_so(tmp_path, monkeypatch):
    s = jobs.MemoryStore()
    s.take_quota(jobs._day(jobs.utcnow()), 2)
    s.take_quota(jobs._day(jobs.utcnow()), 2)
    calls = _setup(monkeypatch, s)
    assert pr_review.main(_args(tmp_path)) == 0 and not calls
    md = (tmp_path / "report.md").read_text()
    assert md.startswith(pr_review.MARKER) and "budget is used up" in md and "00:00 UTC" in md


def test_unreachable_budget_store_skips_the_review(tmp_path, monkeypatch):
    calls = _setup(monkeypatch, None)
    monkeypatch.setattr(jobs, "get_store", lambda: (_ for _ in ()).throw(RuntimeError("MONGODB_URI is not set")))
    assert pr_review.main(_args(tmp_path)) == 0 and not calls
    md = (tmp_path / "report.md").read_text()
    assert "could not be checked" in md and "MONGODB_URI" not in md


def test_a_finished_review_keeps_its_budget_unit(tmp_path, monkeypatch):
    s = jobs.MemoryStore()
    calls = _setup(monkeypatch, s, result=_res())
    assert pr_review.main(_args(tmp_path)) == 0 and calls
    assert s.quota_used(jobs._day(jobs.utcnow())) == 1
    assert "Needs your check (1)" in (tmp_path / "report.md").read_text()


def test_models_down_refunds_the_unit_and_never_reports_a_clean_review(tmp_path, monkeypatch):
    s = jobs.MemoryStore()
    _setup(monkeypatch, s, result=_res(["review: quota exhausted: groq"]))
    assert pr_review.main(_args(tmp_path)) == 3
    assert s.quota_used(jobs._day(jobs.utcnow())) == 0
    md = (tmp_path / "report.md").read_text()
    assert "**not** reviewed" in md and "nothing to flag" not in md and "finding(s)" not in md


def test_a_pull_request_with_nothing_to_review_uses_no_budget(tmp_path, monkeypatch):
    s = jobs.MemoryStore()
    _setup(monkeypatch, s, reviewable=False, result=None)
    assert pr_review.main(_args(tmp_path)) == 0
    assert s.quota_used(jobs._day(jobs.utcnow())) == 0
    assert "No reviewable Python changes" in (tmp_path / "report.md").read_text()


def test_without_a_quota_limit_the_store_is_never_touched(tmp_path, monkeypatch):
    calls = _setup(monkeypatch, None, result=_res())
    monkeypatch.setattr(jobs, "get_store", lambda: (_ for _ in ()).throw(AssertionError("store must not be used")))
    assert pr_review.main(["--repo", "x", "--base", "a", "--head", "b", "--out", str(tmp_path / "r.md")]) == 0 and calls
    assert Path(tmp_path / "r.md").exists()