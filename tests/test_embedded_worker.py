"""Embedded worker (the deployed site runs the worker loop inside the Streamlit process) and the SANDBOX_BACKEND switch."""
from __future__ import annotations

import time

import pytest

from src import jobs, review, sandbox, worker


def _result():
    return review.ReviewResult("r", [], [], ["static", "gate"], "DIFF", {}, auto_posted=[], escalated=[])


@pytest.fixture(autouse=True)
def _stop_worker_after():
    yield
    worker.stop_background()


def _wait(cond, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_backend_defaults_to_docker_and_e2b_is_opt_in(monkeypatch):
    monkeypatch.delenv("SANDBOX_BACKEND", raising=False)
    assert review.live_backend() == "docker"
    monkeypatch.setenv("SANDBOX_BACKEND", " E2B ")
    assert review.live_backend() == "e2b"
    monkeypatch.setenv("SANDBOX_BACKEND", "docker")
    assert review.live_backend() == "docker"
    monkeypatch.setenv("SANDBOX_BACKEND", "something-else")
    assert review.live_backend() == "docker"


def test_e2b_provider_never_touches_docker(monkeypatch, tmp_path):
    monkeypatch.setenv("SANDBOX_BACKEND", "e2b")
    monkeypatch.setattr(sandbox, "SANDBOX_DIR", tmp_path)

    def boom(*a, **k):
        raise AssertionError("docker must not be used when SANDBOX_BACKEND=e2b")

    monkeypatch.setattr(sandbox, "ensure_image", boom)
    ctx = review.live_env_provider({"snippet.py": "a = 1\n"}, "review text")({})
    assert ctx.tag == "e2b:live" and ctx.hardened is True
    assert (ctx.tree / "snippet.py").read_text(encoding="utf-8") == "a = 1\n"


def test_default_provider_still_builds_the_docker_image(monkeypatch, tmp_path):
    monkeypatch.delenv("SANDBOX_BACKEND", raising=False)
    monkeypatch.setattr(sandbox, "SANDBOX_DIR", tmp_path)
    monkeypatch.setattr(sandbox, "ensure_image", lambda spec, docker=None: ("img:live", None))
    ctx = review.live_env_provider({"snippet.py": "a = 1\n"}, "t")({})
    assert ctx.tag == "img:live"


def test_background_worker_processes_a_job_and_is_idempotent():
    s = jobs.MemoryStore()
    jid = jobs.submit(s, "a = 1\n", "a = 2\n").job_id
    assert worker.start_background(s, lambda *a, **k: _result(), poll=0.02) is True
    assert worker.start_background(s, lambda *a, **k: _result(), poll=0.02) is False      # already running
    assert _wait(lambda: s.get(jid)["status"] == jobs.DONE)
    assert "new" not in s.get(jid)                                                         # code removed after the review


def test_background_worker_survives_a_failed_poll(monkeypatch):
    calls = {"n": 0}

    def flaky(store, name, review_fn=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database blip")
        return False

    monkeypatch.setattr(worker, "run_once", flaky)
    assert worker.start_background(jobs.MemoryStore(), poll=0.01) is True
    assert _wait(lambda: calls["n"] >= 3)                  # kept polling after the first poll blew up
    assert worker._bg["thread"].is_alive()


def test_stop_background_ends_the_loop():
    assert worker.start_background(jobs.MemoryStore(), lambda *a, **k: _result(), poll=0.01) is True
    t = worker._bg["thread"]
    worker.stop_background()
    assert not t.is_alive()
    assert worker.start_background(jobs.MemoryStore(), lambda *a, **k: _result(), poll=0.01) is True      # can start again


def test_background_worker_beats_before_returning():
    s = jobs.MemoryStore()
    assert s.last_beat() is None
    assert worker.start_background(s, lambda *a, **k: _result(), poll=0.5) is True
    assert s.last_beat() is not None and jobs.worker_online(s)      # the page that started it is not shown "offline"
