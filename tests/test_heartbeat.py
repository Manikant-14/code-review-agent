import datetime as dt

from src import jobs, worker

T0 = dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)


def at(seconds):
    return T0 + dt.timedelta(seconds=seconds)


def test_no_beat_ever_means_offline():
    assert jobs.worker_online(jobs.MemoryStore(), now=T0) is False


def test_recent_beat_is_online_and_an_old_one_is_not():
    s = jobs.MemoryStore()
    s.beat("w", T0)
    assert jobs.worker_online(s, now=at(60)) is True
    assert jobs.worker_online(s, now=at(jobs.HEARTBEAT_STALE_SECONDS + 5)) is False


def test_a_long_review_in_progress_keeps_the_worker_online():
    s = jobs.MemoryStore()
    s.beat("w", T0)
    jobs.submit(s, None, "a = 1\n", now=T0)
    jobs.claim(s, "w", at(5))
    assert jobs.worker_online(s, now=at(400)) is True            # no beat for a while, but a live job is running


def test_a_stuck_job_of_a_dead_worker_does_not_count_as_online():
    s = jobs.MemoryStore()
    jobs.submit(s, None, "a = 1\n", now=T0)
    jobs.claim(s, "w", at(5))
    assert jobs.worker_online(s, now=at(jobs.JOB_STALE_SECONDS + 600)) is False


def test_run_once_beats_but_not_on_every_poll():
    s = jobs.MemoryStore()
    worker._last_beat[0] = 0.0
    worker.run_once(s, "w1")
    worker.run_once(s, "w1")
    assert len(s.beats) == 1 and jobs.worker_online(s) is True


def test_quota_status_reports_used_and_limit():
    s = jobs.MemoryStore()
    jobs.submit(s, None, "a = 1\n", now=T0)
    assert jobs.quota_status(s, now=T0) == (1, jobs.DAILY_REVIEW_LIMIT)