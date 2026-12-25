"""The deployed setup: the app starts its own worker thread and says honestly where submitted code goes."""
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import jobs, worker  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _texts(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
    parts += [w.value for w in at.warning] + [e.value for e in at.error] + [s.value for s in at.success]
    return "\n".join(parts)


def _run(monkeypatch, store, **env):
    monkeypatch.setattr(jobs, "get_store", lambda: store)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=20)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_embedded_worker_is_started_and_the_page_is_online(monkeypatch):
    s = jobs.MemoryStore()                                   # no heartbeat yet: offline unless the app starts a worker
    started = []

    def fake_start(store, *a, **k):
        started.append(store)
        store.beat("app", jobs.utcnow())
        return True

    monkeypatch.setattr(worker, "start_background", fake_start)
    at = _run(monkeypatch, s, EMBEDDED_WORKER="1")
    assert started and started[0] is s
    assert at.button(key="submit").disabled is False and "offline" not in _texts(at)
    st.cache_resource.clear()


def test_embedded_worker_that_cannot_start_says_so_and_disables_submit(monkeypatch):
    monkeypatch.setattr(worker, "start_background", lambda store, *a, **k: False)
    at = _run(monkeypatch, jobs.MemoryStore(), EMBEDDED_WORKER="1")
    assert at.button(key="submit").disabled is True and "could not start" in _texts(at)
    st.cache_resource.clear()


def test_without_the_flag_no_worker_is_started(monkeypatch):
    called = []
    monkeypatch.setattr(worker, "start_background", lambda *a, **k: called.append(1))
    monkeypatch.delenv("EMBEDDED_WORKER", raising=False)
    s = jobs.MemoryStore()
    s.beat("w", jobs.utcnow())
    _run(monkeypatch, s)
    assert called == []
    st.cache_resource.clear()


def test_notice_names_e2b_when_the_hosted_sandbox_is_used(monkeypatch):
    s = jobs.MemoryStore()
    s.beat("w", jobs.utcnow())
    at = _run(monkeypatch, s, SANDBOX_BACKEND="e2b")
    t = _texts(at)
    assert "E2B" in t and "no internet access" in t and "author's computer" not in t
    st.cache_resource.clear()


def test_notice_is_unchanged_for_the_local_docker_setup(monkeypatch):
    s = jobs.MemoryStore()
    s.beat("w", jobs.utcnow())
    monkeypatch.delenv("SANDBOX_BACKEND", raising=False)
    at = _run(monkeypatch, s)
    assert "locked-down container on the author's computer" in _texts(at)
    st.cache_resource.clear()