import datetime as dt

import pytest

from src import jobs, review, worker
from src.config import Category, Severity
from src.state import Decision, Finding

T0 = dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)
DAY = "2026-12-13"


def _finding(decision=Decision.ESCALATE):
    return Finding(id="r:f0", file="snippet.py", line=2, category=Category.LOGIC, severity=Severity.HIGH,
                   message="bad", confidence=0.5, decision=decision, reason="no_non_llm_support")


def _result(findings=(), errors=()):
    findings = list(findings)
    return review.ReviewResult("r", findings, list(errors), ["static", "gate"], "DIFF", {},
                               auto_posted=[f for f in findings if f.decision == Decision.AUTO_POST],
                               escalated=[f for f in findings if f.decision == Decision.ESCALATE])


def _queued(store, new="a = 2\n", old="a = 1\n", minute=0):
    return jobs.submit(store, old, new, now=T0 + dt.timedelta(minutes=minute)).job_id


def test_nothing_to_do_returns_false():
    assert worker.run_once(jobs.MemoryStore(), "w", lambda *a, **k: _result()) is False


def test_a_job_is_processed_and_the_code_is_removed():
    s = jobs.MemoryStore()
    jid = _queued(s)
    seen = {}

    def fake(old, new, **kw):
        seen.update(old=old, new=new, kw=kw)
        return _result([_finding()])

    assert worker.run_once(s, "w", fake) is True
    j = s.get(jid)
    assert j["status"] == jobs.DONE and j["result"]["findings"][0]["label"] == "needs your check"
    assert "old" not in j and "new" not in j
    assert seen["old"] == "a = 1\n" and seen["new"] == "a = 2\n" and seen["kw"]["use_sandbox"] is True
    assert seen["kw"]["default_path"] == "snippet.py"
    assert s.quota_used(DAY) == 1                      # a finished review keeps its quota unit


def test_jobs_are_processed_oldest_first():
    s = jobs.MemoryStore()
    a, b = _queued(s, "a = 2\n", minute=0), _queued(s, "b = 2\n", "b = 1\n", minute=1)
    worker.run_once(s, "w", lambda *x, **k: _result())
    assert s.get(a)["status"] == jobs.DONE and s.get(b)["status"] == jobs.QUEUED


def test_refused_request_fails_the_job_and_refunds_quota():
    s = jobs.MemoryStore()
    jid = _queued(s)

    def fake(*a, **k):
        raise review.ReviewRequestError("the change is too large to review in one pass; send a smaller diff")

    worker.run_once(s, "w", fake)
    j = s.get(jid)
    assert j["status"] == jobs.FAILED and "too large" in j["error"] and s.quota_used(DAY) == 0


def test_a_crash_is_hidden_from_the_visitor_and_refunded():
    s = jobs.MemoryStore()
    jid = _queued(s)

    def fake(*a, **k):
        raise RuntimeError("secret internal detail C:\\dev\\x")

    worker.run_once(s, "w", fake)
    j = s.get(jid)
    assert j["status"] == jobs.FAILED and j["error"] == worker.INTERNAL and s.quota_used(DAY) == 0


def test_reviewer_failure_is_never_shown_as_no_issues():
    s = jobs.MemoryStore()
    jid = _queued(s)
    worker.run_once(s, "w", lambda *a, **k: _result([], ["review: quota exhausted: groq"]))
    j = s.get(jid)
    assert j["status"] == jobs.FAILED and j["error"] == worker.MODELS_DOWN and "result" not in j
    assert s.quota_used(DAY) == 0


def test_a_sandbox_problem_still_gives_a_result_and_names_the_stage():
    s = jobs.MemoryStore()
    jid = _queued(s)
    worker.run_once(s, "w", lambda *a, **k: _result([_finding()], ["sandbox: docker is not reachable"]))
    j = s.get(jid)
    assert j["status"] == jobs.DONE and j["result"]["problem_stages"] == ["sandbox"]


def test_ctrl_c_mid_review_fails_the_job_and_reraises():
    s = jobs.MemoryStore()
    jid = _queued(s)

    def fake(*a, **k):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        worker.run_once(s, "w", fake)
    j = s.get(jid)
    assert j["status"] == jobs.FAILED and "stopped" in j["error"] and "new" not in j and s.quota_used(DAY) == 0


def test_refund_never_goes_below_zero_and_stale_reaping_refunds():
    s = jobs.MemoryStore()
    s.refund_quota(DAY)
    assert s.quota_used(DAY) == 0
    jid = _queued(s)
    jobs.claim(s, "w", T0)
    assert jobs.reap_stale(s, now=T0 + dt.timedelta(hours=1)) == 1
    assert s.get(jid)["status"] == jobs.FAILED and s.quota_used(DAY) == 0