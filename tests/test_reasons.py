from pathlib import Path

import pytest

from src import jobs
from src.config import Category, Severity
from src.review import ReviewResult
from src.state import Decision, Finding

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _finding(log):
    return Finding(id="r:f0", file="snippet.py", line=5, category=Category.LOGIC, severity=Severity.HIGH, message="m",
                   sandbox_log=log, confidence=0.5, decision=Decision.ESCALATE, reason="no_non_llm_support")


def test_payload_carries_only_the_reason_token_not_the_detail():
    res = ReviewResult("r", [_finding("wrong_failure_type: expected IndexError, got KeyError secretdetail")], [], [], "", {})
    f = jobs.result_payload(res)["findings"][0]
    assert f["sandbox_reason"] == "wrong_failure_type" and "secretdetail" not in str(f)
    for log in (None, "", "free text without a token", "Has Capitals: x"):
        assert jobs.result_payload(ReviewResult("r", [_finding(log)], [], [], "", {}))["findings"][0]["sandbox_reason"] is None


def test_site_explains_why_there_was_no_executed_test(monkeypatch):
    s = jobs.MemoryStore()
    s.beat("w", jobs.utcnow())
    monkeypatch.setattr(jobs, "get_store", lambda: s)
    st.cache_resource.clear()
    res = ReviewResult("r", [_finding("line_not_covered: passed, but the flagged statement never ran")], [], ["gate"], "", {})
    sub = jobs.submit(s, "a = 1\n", "a = 2\n")
    jobs.claim(s, "w")
    jobs.finish(s, sub.job_id, result=jobs.result_payload(res))
    at = AppTest.from_file(APP, default_timeout=20)
    at.session_state["job_id"] = sub.job_id
    at.run()
    assert not at.exception
    assert any("never reached the flagged line" in c.value for c in at.caption)
    st.cache_resource.clear()