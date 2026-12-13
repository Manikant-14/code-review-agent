"""Worker (deployment step 3b): claims jobs from the queue and runs each review in the hardened sandbox.

One job at a time (the free-tier rate limits are the bottleneck anyway). Keep it running in a terminal:

  python -m src.worker            # run until Ctrl+C
  python -m src.worker --once     # drain the queue, then exit

A review that failed because of us (models unavailable, internal error) is marked failed with a plain message and the
visitor's daily quota unit is given back; it is never shown as "no issues found". The log (data/worker.log and the
console) holds job ids, durations and counts, never submitted code.
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from src import config, jobs, review, sandbox

log = logging.getLogger("worker")
POLL_SECONDS = 5
BEAT_EVERY_SECONDS = 20
_last_beat = [0.0]
MODELS_DOWN = "the review models are unavailable right now (free-tier limits); please try again later"
INTERNAL = "something went wrong on our side; please try again"


def process_job(store, job: dict, review_fn: Optional[Callable] = None) -> str:
    """Run one claimed job and store the outcome. Returns "done", "refused" or "failed"."""
    review_fn = review_fn or review.review_change
    t0 = time.time()
    jid = job["_id"]
    try:
        res = review_fn(job.get("old"), job["new"], default_path=job.get("filename") or review.DEFAULT_PATH,
                        use_sandbox=True)
    except review.ReviewRequestError as e:
        jobs.finish(store, jid, error=str(e))
        jobs.refund(store, job)
        log.info("job %s refused: %s", jid[:8], e)
        return "refused"
    except Exception as e:  # noqa: BLE001  (never show internals to the visitor)
        jobs.finish(store, jid, error=INTERNAL)
        jobs.refund(store, job)
        log.exception("job %s crashed (%s)", jid[:8], type(e).__name__)
        return "failed"
    if any(e.startswith("review:") for e in res.errors):
        jobs.finish(store, jid, error=MODELS_DOWN)
        jobs.refund(store, job)
        log.warning("job %s: reviewer failed: %s", jid[:8], "; ".join(e[:120] for e in res.errors if e.startswith("review:")))
        return "failed"
    payload = jobs.result_payload(res)
    jobs.finish(store, jid, result=payload)
    for f in payload["findings"]:
        log.info("job %s finding %s:%s -> %s (sandbox=%s, reason=%s, critic=%s, static=%s)", jid[:8], f["file"], f["line"],
                 f["decision"], f["signals"]["sandbox"], f["sandbox_reason"], f["signals"]["critic"],
                 f["signals"]["static"])
    log.info("job %s done in %.0fs: %d findings (%d high confidence), problem stages: %s", jid[:8], time.time() - t0,
             len(res.findings), len(res.auto_posted), payload["problem_stages"] or "-")
    return "done"


def run_once(store, worker: str, review_fn: Optional[Callable] = None) -> bool:
    """Reap stale jobs, claim the oldest queued job and process it. False if there was nothing to do."""
    if time.time() - _last_beat[0] >= BEAT_EVERY_SECONDS:
        store.beat(worker, jobs.utcnow())
        _last_beat[0] = time.time()
    reaped = jobs.reap_stale(store)
    if reaped:
        log.warning("reaped %d stale job(s)", reaped)
    job = jobs.claim(store, worker)
    if not job:
        return False
    try:
        process_job(store, job, review_fn)
    except BaseException:  # Ctrl+C or a kill in the middle of a review: do not leave the visitor waiting
        jobs.finish(store, job["_id"], error="the worker was stopped before finishing this review; please submit again")
        jobs.refund(store, job)
        raise
    return True


def _setup_logging() -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    Path("data").mkdir(exist_ok=True)
    fileh = logging.handlers.RotatingFileHandler("data/worker.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    fileh.setFormatter(fmt)
    root.addHandler(fileh)


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--once", action="store_true", help="drain the queue, then exit")
    a = ap.parse_args(argv)
    _setup_logging()
    # Groq's 8K tokens/min binds before its request limit (see reviewer.main).
    config.RPM_LIMITS[config.MODELS["reviewer"]] = min(config.RPM_LIMITS.get(config.MODELS["reviewer"], 2), 2)
    store = jobs.get_store()
    worker = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
    try:
        tag, _ = sandbox.ensure_image(sandbox.live_spec())
        log.info("worker %s up; sandbox image %s ready", worker, tag)
    except Exception as e:  # noqa: BLE001
        log.warning("worker %s up, but the sandbox is not available (%s: %s): reviews will run without verification",
                    worker, type(e).__name__, str(e)[:120])
    try:
        while True:
            if not run_once(store, worker):
                if a.once:
                    return 0
                time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        log.info("worker stopped")
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))