from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import jobs  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def store(monkeypatch):
    s = jobs.MemoryStore()
    s.beat("w", jobs.utcnow())
    monkeypatch.setattr(jobs, "get_store", lambda: s)
    st.cache_resource.clear()
    yield s
    st.cache_resource.clear()


def _run():
    at = AppTest.from_file(APP, default_timeout=20)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
    parts += [w.value for w in at.warning] + [e.value for e in at.error] + [s.value for s in at.success]
    return "\n".join(parts)


def test_page_loads_with_the_notice_and_an_enabled_button(store):
    at = _run()
    assert "Free demo" in _texts(at) and "Reviews used today: 0 of 50" in _texts(at)
    assert at.button(key="submit").disabled is False


def test_offline_worker_disables_submit(monkeypatch):
    s = jobs.MemoryStore()
    monkeypatch.setattr(jobs, "get_store", lambda: s)
    st.cache_resource.clear()
    at = _run()
    assert at.button(key="submit").disabled is True and "offline" in _texts(at)


def test_example_then_submit_queues_a_job_and_shows_waiting(store):
    at = _run()
    at.button(key="example").click().run()
    assert "def average" in at.text_area(key="new_code").value
    at.button(key="submit").click().run()
    assert not at.exception
    assert store.count(jobs.QUEUED) == 1 and "Waiting in line" in _texts(at)
    j = next(iter(store.jobs.values()))
    assert j["new"].startswith("def average") and j["old"].startswith("def average")


def test_bad_input_shows_the_reason_and_queues_nothing(store):
    at = _run()
    at.button(key="submit").click().run()
    assert "empty" in _texts(at) and not store.jobs
    at.text_area(key="new_code").set_value("a = 1\n").run()
    at.text_area(key="old_code").set_value("a = 1\n").run()
    at.button(key="submit").click().run()
    assert "No changes" in _texts(at) and not store.jobs


def test_second_submit_within_the_cooldown_is_refused(store):
    at = _run()
    at.text_area(key="new_code").set_value("a = 2\n").run()
    at.button(key="submit").click().run()
    at.button(key="submit").click().run()
    assert store.count(jobs.QUEUED) == 1 and "Please wait" in _texts(at)


def _done_job(store, result):
    sub = jobs.submit(store, "a = 1\n", "a = 2\n")
    jobs.claim(store, "w")
    jobs.finish(store, sub.job_id, result=result)
    return sub.job_id


def test_done_job_renders_both_labels_and_the_repro_test(store):
    result = {"run_id": "r", "stages": ["sandbox", "gate"], "skipped": None, "problem_stages": [], "findings": [
        {"file": "snippet.py", "line": 5, "category": "logic", "severity": "high", "message": "Removed the balance check.",
         "label": "high confidence", "decision": "auto_post", "reason": "passed_gate", "confidence": 1.0,
         "signals": {"static": None, "sandbox": 1.0, "critic": 1.0}, "repro_code": "def test_x():\n    assert False\n"},
        {"file": "snippet.py", "line": 9, "category": "style", "severity": "low", "message": "Odd name.",
         "label": "needs your check", "decision": "escalate", "reason": "no_non_llm_support", "confidence": 0.4,
         "signals": {"static": None, "sandbox": None, "critic": 0.0}, "repro_code": None}]}
    at = AppTest.from_file(APP, default_timeout=20)
    at.session_state["job_id"] = _done_job(store, result)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    t = _texts(at)
    assert "HIGH CONFIDENCE" in t and "NEEDS YOUR CHECK" in t and "Removed the balance check." in t
    assert "failed as predicted" in t and "does not agree" in t
    assert t.index("HIGH CONFIDENCE") < t.index("NEEDS YOUR CHECK")
    assert any("assert False" in c.value for c in at.code)


def test_empty_result_does_not_claim_the_code_is_correct(store):
    at = AppTest.from_file(APP, default_timeout=20)
    at.session_state["job_id"] = _done_job(store, {"run_id": "r", "stages": [], "skipped": None, "problem_stages": [],
                                                   "findings": []})
    at.run()
    assert "not a guarantee" in _texts(at)


def test_failed_job_shows_its_message_and_an_unknown_job_is_handled(store):
    sub = jobs.submit(store, None, "a = 2\n")
    jobs.claim(store, "w")
    jobs.finish(store, sub.job_id, error="the review models are unavailable right now (free-tier limits); please try again later")
    at = AppTest.from_file(APP, default_timeout=20)
    at.session_state["job_id"] = sub.job_id
    at.run()
    assert "models are unavailable" in _texts(at)
    at2 = AppTest.from_file(APP, default_timeout=20)
    at2.session_state["job_id"] = "does-not-exist"
    at2.run()
    assert "no longer available" in _texts(at2)


def test_unconfigured_service_shows_a_friendly_error(monkeypatch):
    def boom():
        raise RuntimeError("MONGODB_URI is not set")
    monkeypatch.setattr(jobs, "get_store", boom)
    st.cache_resource.clear()
    at = _run()
    assert "not configured" in _texts(at) and "MONGODB_URI" not in _texts(at)

def test_the_example_menu_loads_the_chosen_example(store):
    at = _run()
    names = list(at.selectbox(key="example_choice").options)
    assert len(names) == 2 and "crash" in names[0] and "missing check" in names[1]
    at.selectbox(key="example_choice").select(names[1]).run()
    at.button(key="example").click().run()
    assert "InsufficientFunds" in at.text_area(key="new_code").value
    assert "InsufficientFunds" in at.text_area(key="old_code").value
