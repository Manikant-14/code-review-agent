import datetime as dt

from src import jobs
from src.config import Category, Severity
from src.review import ReviewResult
from src.state import Decision, Finding

T0 = dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)


def at(minutes):
    return T0 + dt.timedelta(minutes=minutes)


def test_submit_queues_a_job_and_takes_quota():
    s = jobs.MemoryStore()
    r = jobs.submit(s, "a = 1\n", "a = 2\n", now=T0)
    assert r.ok and s.get(r.job_id)["status"] == jobs.QUEUED and s.quota_used("2026-12-13") == 1


def test_submit_refuses_bad_requests_without_using_quota():
    s = jobs.MemoryStore()
    for old, new in [("a = 1\n", "a = 1\n"), (None, "   \n"), (None, "x" * 40_000)]:
        assert not jobs.submit(s, old, new, now=T0).ok
    assert not jobs.submit(s, None, "x = 1\n", filename="../evil.py", now=T0).ok
    assert s.quota_used("2026-12-13") == 0 and not s.jobs


def test_daily_quota_and_next_day_reset():
    s = jobs.MemoryStore()
    for i in range(jobs.DAILY_REVIEW_LIMIT):
        assert jobs.submit(s, None, f"v = {i}\n", now=T0 + dt.timedelta(seconds=i)).ok
        for j in s.jobs.values():
            j["status"] = jobs.DONE                      # keep the queue short so only the daily limit can refuse
    r = jobs.submit(s, None, "v = 99\n", now=at(30))
    assert not r.ok and "limit" in r.reason
    assert jobs.submit(s, None, "v = 99\n", now=T0 + dt.timedelta(days=1)).ok


def test_busy_queue_is_refused_before_quota_is_spent():
    s = jobs.MemoryStore()
    for i in range(jobs.MAX_QUEUED_JOBS):
        assert jobs.submit(s, None, f"v = {i}\n", now=at(i)).ok
    used = s.quota_used("2026-12-13")
    r = jobs.submit(s, None, "v = 99\n", now=at(30))
    assert not r.ok and "busy" in r.reason and s.quota_used("2026-12-13") == used


def test_claim_is_fifo_and_exclusive():
    s = jobs.MemoryStore()
    a = jobs.submit(s, None, "a = 1\n", now=at(0)).job_id
    b = jobs.submit(s, None, "b = 1\n", now=at(1)).job_id
    assert s.position(b) == 2
    assert jobs.claim(s, "w1", at(2))["_id"] == a and jobs.claim(s, "w2", at(2))["_id"] == b
    assert jobs.claim(s, "w3", at(2)) is None


def test_finish_stores_the_result_and_removes_the_code():
    s = jobs.MemoryStore()
    jid = jobs.submit(s, "a = 1\n", "a = 2\n", now=at(0)).job_id
    jobs.claim(s, "w", at(1))
    jobs.finish(s, jid, result={"findings": []}, now=at(2))
    j = s.get(jid)
    assert j["status"] == jobs.DONE and j["result"] == {"findings": []} and "old" not in j and "new" not in j
    jid2 = jobs.submit(s, None, "b = 1\n", now=at(3)).job_id
    jobs.finish(s, jid2, error="boom " * 100, now=at(4))
    assert s.get(jid2)["status"] == jobs.FAILED and len(s.get(jid2)["error"]) <= 300 and "new" not in s.get(jid2)


def test_reap_stale_fails_jobs_of_a_dead_worker_only():
    s = jobs.MemoryStore()
    old = jobs.submit(s, None, "a = 1\n", now=at(0)).job_id
    fresh = jobs.submit(s, None, "b = 1\n", now=at(1)).job_id
    jobs.claim(s, "w", at(0))
    jobs.claim(s, "w", at(20))
    assert jobs.reap_stale(s, now=at(25), max_age=600) == 1
    assert s.get(old)["status"] == jobs.FAILED and s.get(fresh)["status"] == jobs.RUNNING
    assert "new" not in s.get(old)


def _finding(decision, sandbox=None):
    return Finding(id="r:f0", file="snippet.py", line=3, category=Category.LOGIC, severity=Severity.HIGH,
                   message="bad", sandbox_verified=sandbox, repro_code="def test_x():\n    pass\n",
                   sandbox_log="secret internal log", confidence=0.9, decision=decision, reason="why")


def test_result_payload_is_labelled_and_leaks_neither_code_nor_internals():
    res = ReviewResult("r", [_finding(Decision.AUTO_POST, 1.0), _finding(Decision.ESCALATE, None)],
                       ["sandbox: docker is not reachable at C:\\dev\\x", "critic: boom"], ["sandbox", "gate"], "DIFFTEXT", {})
    p = jobs.result_payload(res)
    a, b = p["findings"]
    assert (a["label"], b["label"]) == ("high confidence", "needs your check")
    assert a["repro_code"] and b["repro_code"] is None
    assert p["problem_stages"] == ["critic", "sandbox"]
    text = str(p)
    assert "DIFFTEXT" not in text and "secret internal log" not in text and "C:\\dev" not in text