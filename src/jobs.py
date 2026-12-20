"""Job queue for the public website (deployment step 3a): the site submits, the worker claims, the site polls.

  submit()      validates, takes one unit of the daily quota, stores a queued job
  claim()       worker side: atomically takes the oldest queued job
  finish()      stores the result (or the error) and DELETES the submitted code from the job
  reap_stale()  jobs a dead worker left in "running" are marked failed

Two stores with the same methods: MongoStore (MongoDB Atlas free tier, env MONGODB_URI) and MemoryStore (tests).
Privacy: the submitted code lives in the job only until it is processed; every job also expires on its own
(TTL index on created_utc), so nothing outlives JOB_TTL_SECONDS. The result never contains the submitted code.

  python -m src.jobs ping                  # checks the Atlas connection, indexes and the quota counter
  python -m src.jobs submit OLD.py NEW.py  # queue a review from the command line (OLD.py may be - for a new file)
  python -m src.jobs status JOB_ID         # where a job stands, and its result once done
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Optional

from src import review
from src.state import Decision

# Whole site, per UTC day. Free limits (AI Studio / Groq, 2026-12-13): 500 requests/day per Gemini flash-lite model;
# one review uses at most 3 critic + 6 repro calls, so ~80 reviews/day at worst; 50 leaves room for own testing.
DAILY_REVIEW_LIMIT = 50
MAX_QUEUED_JOBS = 10
JOB_TTL_SECONDS = 24 * 3600
JOB_STALE_SECONDS = 15 * 60
HEARTBEAT_STALE_SECONDS = 120    # the site calls the reviewer offline when the worker has been silent this long
DB_NAME = "crab"

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _day(now: dt.datetime) -> str:
    return now.strftime("%Y-%m-%d")


def _aware(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------- stores

class MemoryStore:
    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.quota: dict[str, int] = {}
        self.beats: list = []

    def insert(self, job: dict) -> None:
        self.jobs[job["_id"]] = dict(job)

    def get(self, job_id: str) -> Optional[dict]:
        j = self.jobs.get(job_id)
        return dict(j) if j else None

    def count(self, status: str) -> int:
        return sum(1 for j in self.jobs.values() if j["status"] == status)

    def position(self, job_id: str) -> int:
        j = self.jobs.get(job_id)
        if not j or j["status"] != QUEUED:
            return 0
        return 1 + sum(1 for o in self.jobs.values() if o["status"] == QUEUED and o["created_utc"] < j["created_utc"])

    def claim(self, worker: str, now: dt.datetime) -> Optional[dict]:
        queued = sorted((j for j in self.jobs.values() if j["status"] == QUEUED), key=lambda j: j["created_utc"])
        if not queued:
            return None
        queued[0].update(status=RUNNING, claimed_utc=now, worker=worker)
        return dict(queued[0])

    def update(self, job_id: str, set_fields: dict, unset_fields: tuple = ()) -> None:
        j = self.jobs[job_id]
        j.update(set_fields)
        for k in unset_fields:
            j.pop(k, None)

    def stale(self, before: dt.datetime) -> list[str]:
        return [j["_id"] for j in self.jobs.values() if j["status"] == RUNNING and _aware(j["claimed_utc"]) < before]

    def take_quota(self, day: str, limit: int) -> bool:
        if self.quota.get(day, 0) >= limit:
            return False
        self.quota[day] = self.quota.get(day, 0) + 1
        return True

    def beat(self, worker: str, now: dt.datetime) -> None:
        self.beats.append((worker, now))

    def last_beat(self) -> Optional[dt.datetime]:
        return max((t for _, t in self.beats), default=None)

    def refund_quota(self, day: str) -> None:
        if self.quota.get(day, 0) > 0:
            self.quota[day] -= 1

    def quota_used(self, day: str) -> int:
        return self.quota.get(day, 0)


class MongoStore:
    def __init__(self, uri: str, db_name: str = DB_NAME):
        from pymongo import MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=8000, tz_aware=True)
        self.db = self.client[db_name]
        self.jobs = self.db["jobs"]
        self.quota = self.db["quota"]
        self.meta = self.db["meta"]

    def ensure_indexes(self) -> None:
        self.jobs.create_index("created_utc", expireAfterSeconds=JOB_TTL_SECONDS, name="ttl_created")
        self.jobs.create_index([("status", 1), ("created_utc", 1)], name="status_created")

    def insert(self, job: dict) -> None:
        self.jobs.insert_one(dict(job))

    def get(self, job_id: str) -> Optional[dict]:
        return self.jobs.find_one({"_id": job_id})

    def count(self, status: str) -> int:
        return self.jobs.count_documents({"status": status})

    def position(self, job_id: str) -> int:
        j = self.jobs.find_one({"_id": job_id}, {"status": 1, "created_utc": 1})
        if not j or j["status"] != QUEUED:
            return 0
        return 1 + self.jobs.count_documents({"status": QUEUED, "created_utc": {"$lt": j["created_utc"]}})

    def claim(self, worker: str, now: dt.datetime) -> Optional[dict]:
        from pymongo import ReturnDocument

        return self.jobs.find_one_and_update({"status": QUEUED},
                                             {"$set": {"status": RUNNING, "claimed_utc": now, "worker": worker}},
                                             sort=[("created_utc", 1)], return_document=ReturnDocument.AFTER)

    def update(self, job_id: str, set_fields: dict, unset_fields: tuple = ()) -> None:
        op: dict = {"$set": set_fields}
        if unset_fields:
            op["$unset"] = {k: "" for k in unset_fields}
        self.jobs.update_one({"_id": job_id}, op)

    def stale(self, before: dt.datetime) -> list[str]:
        return [j["_id"] for j in self.jobs.find({"status": RUNNING, "claimed_utc": {"$lt": before}}, {"_id": 1})]

    def take_quota(self, day: str, limit: int) -> bool:
        from pymongo import ReturnDocument
        from pymongo.errors import DuplicateKeyError

        try:  # the filter fails once n reached the limit; the upsert then collides with the existing _id
            self.quota.find_one_and_update({"_id": day, "n": {"$lt": limit}}, {"$inc": {"n": 1}}, upsert=True,
                                           return_document=ReturnDocument.AFTER)
            return True
        except DuplicateKeyError:
            return False

    def beat(self, worker: str, now: dt.datetime) -> None:
        self.meta.update_one({"_id": "worker"}, {"$set": {"at": now, "worker": worker}}, upsert=True)

    def last_beat(self) -> Optional[dt.datetime]:
        d = self.meta.find_one({"_id": "worker"})
        return d["at"] if d else None

    def refund_quota(self, day: str) -> None:
        self.quota.update_one({"_id": day, "n": {"$gt": 0}}, {"$inc": {"n": -1}})

    def quota_used(self, day: str) -> int:
        d = self.quota.find_one({"_id": day})
        return int(d["n"]) if d else 0


def get_store():
    uri = os.environ.get("MONGODB_URI", "").strip()
    if not uri:
        raise RuntimeError("MONGODB_URI is not set (put it in .env locally, or in the host's secrets)")
    store = MongoStore(uri, os.environ.get("MONGODB_DB", DB_NAME))
    store.ensure_indexes()
    return store


# ---------------------------------------------------------------- site side

@dataclass
class Submission:
    ok: bool
    job_id: Optional[str] = None
    reason: str = ""          # safe to show to the visitor


def submit(store, old: Optional[str], new: str, filename: str = review.DEFAULT_PATH,
           now: Optional[dt.datetime] = None) -> Submission:
    now = now or utcnow()
    try:
        old_f = review.normalize_files(old or None, filename)
        new_f = review.normalize_files(new, filename)
        review.check_limits(old_f, new_f)
    except review.ReviewRequestError as e:
        return Submission(False, reason=str(e))
    if not new_f.get(next(iter(new_f), ""), "").strip():
        return Submission(False, reason="the new code is empty")
    if not review.make_diff(old_f, new_f):
        return Submission(False, reason="no changes between old and new")
    if store.count(QUEUED) >= MAX_QUEUED_JOBS:
        return Submission(False, reason="the reviewer is busy, please try again in a few minutes")
    if not store.take_quota(_day(now), DAILY_REVIEW_LIMIT):
        return Submission(False, reason="today's free review limit is used up; it resets at 00:00 UTC")
    job_id = uuid.uuid4().hex
    store.insert({"_id": job_id, "status": QUEUED, "created_utc": now, "filename": next(iter(new_f)),
                  "old": old or None, "new": new})
    return Submission(True, job_id)


def worker_online(store, now: Optional[dt.datetime] = None) -> bool:
    """True if the worker beat recently, or is in the middle of a review that has not gone stale."""
    now = now or utcnow()
    last = store.last_beat()
    if last is not None and (now - _aware(last)).total_seconds() <= HEARTBEAT_STALE_SECONDS:
        return True
    stale = len(store.stale(now - dt.timedelta(seconds=JOB_STALE_SECONDS)))
    return store.count(RUNNING) > stale


def quota_status(store, now: Optional[dt.datetime] = None) -> tuple[int, int]:
    """(reviews used today, daily limit), UTC day."""
    return store.quota_used(_day(now or utcnow())), DAILY_REVIEW_LIMIT


def take_review_unit(store, limit: int, now: Optional[dt.datetime] = None) -> bool:
    """One unit of the shared daily budget (site and PR bot use the same API keys). False once `limit` is reached."""
    return store.take_quota(_day(now or utcnow()), limit)


def refund_review_unit(store, now: Optional[dt.datetime] = None) -> None:
    store.refund_quota(_day(now or utcnow()))


def public_label(decision: Optional[str]) -> str:
    return "high confidence" if decision == Decision.AUTO_POST.value else "needs your check"


def _sandbox_reason(log: Optional[str]) -> Optional[str]:
    """The verdict reason token (like wrong_failure_type) from a sandbox log line; never free text."""
    tok = (log or "").split(":")[0].strip()
    return tok if tok and tok.replace("_", "").isalpha() and tok.islower() else None


def result_payload(res: review.ReviewResult) -> dict:
    """What the site may show. Never the submitted code; internal errors are reduced to the stage that had a problem."""
    findings = []
    for f in res.findings:
        d = f.decision.value if f.decision else None
        findings.append({"file": f.file, "line": f.line, "category": f.category.value, "severity": f.severity.value,
                         "message": f.message, "label": public_label(d), "decision": d, "reason": f.reason,
                         "confidence": f.confidence,
                         "sandbox_reason": _sandbox_reason(f.sandbox_log),
                         "signals": {"static": f.static_overlap, "sandbox": f.sandbox_verified,
                                     "critic": f.self_critique_agree},
                         "repro_code": f.repro_code if f.sandbox_verified == 1.0 else None})
    return {"run_id": res.run_id, "stages": res.stages, "skipped": res.skipped, "findings": findings,
            "problem_stages": sorted({e.split(":")[0] for e in res.errors})}


# ---------------------------------------------------------------- worker side

def claim(store, worker: str, now: Optional[dt.datetime] = None) -> Optional[dict]:
    return store.claim(worker, now or utcnow())


def finish(store, job_id: str, result: Optional[dict] = None, error: Optional[str] = None,
           now: Optional[dt.datetime] = None) -> None:
    """Store the outcome and drop the submitted code from the job."""
    fields = {"status": DONE if error is None else FAILED, "finished_utc": now or utcnow()}
    if result is not None:
        fields["result"] = result
    if error is not None:
        fields["error"] = error[:300]
    store.update(job_id, fields, unset_fields=("old", "new"))


def reap_stale(store, now: Optional[dt.datetime] = None, max_age: int = JOB_STALE_SECONDS) -> int:
    now = now or utcnow()
    ids = store.stale(now - dt.timedelta(seconds=max_age))
    for jid in ids:
        job = store.get(jid)
        finish(store, jid, error="the worker stopped before finishing this review; please submit again", now=now)
        if job:
            refund(store, job)
    return len(ids)


def refund(store, job: dict) -> None:
    """Give the daily quota unit back when a review produced nothing because of us, not because of the submission."""
    created = job.get("created_utc")
    if created is not None:
        store.refund_quota(_day(_aware(created)))


# ---------------------------------------------------------------- CLI

def _ping() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    try:
        store = get_store()
        store.client.admin.command("ping")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {type(e).__name__}: {str(e)[:200]}")
        return 1
    day = "ping-" + uuid.uuid4().hex[:8]
    q = (store.take_quota(day, 2), store.take_quota(day, 2), store.take_quota(day, 2))
    store.quota.delete_one({"_id": day})
    jid = "ping-" + uuid.uuid4().hex[:8]
    store.insert({"_id": jid, "status": "ping", "created_utc": utcnow()})   # never "queued": a real worker ignores it
    stored = store.get(jid) is not None
    store.jobs.delete_one({"_id": jid})
    good = q == (True, True, False) and stored
    print(f"connected; indexes ok; quota counter {'ok' if q == (True, True, False) else 'WRONG'}; "
          f"insert/read/delete {'ok' if stored else 'WRONG'}")
    return 0 if good else 1


def _store_from_env():
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return get_store()


def _submit_cli(old_path: str, new_path: str) -> int:
    from pathlib import Path

    old = None if old_path == "-" else Path(old_path).read_text(encoding="utf-8")
    sub = submit(_store_from_env(), old, Path(new_path).read_text(encoding="utf-8"), filename=Path(new_path).name)
    print(f"queued: {sub.job_id}" if sub.ok else f"refused: {sub.reason}")
    return 0 if sub.ok else 1


def _status_cli(job_id: str) -> int:
    store = _store_from_env()
    j = store.get(job_id)
    if not j:
        print("no such job (jobs expire after 24 hours)")
        return 1
    print(f"{j['status']}" + (f"  (position {store.position(job_id)})" if j["status"] == QUEUED else ""))
    if j.get("error"):
        print("error:", j["error"])
    res = j.get("result")
    if res:
        print(f"stages: {' > '.join(res['stages'])}   problem stages: {res['problem_stages'] or '-'}")
        for f in res["findings"]:
            print(f"\n{f['label']:16s} {f['file']}:{f['line']} [{f['category']}/{f['severity']}]  conf={f['confidence']}")
            print(f"  {f['message']}")
            print(f"  signals: {f['signals']}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["ping"]:
        sys.exit(_ping())
    if len(a) == 3 and a[0] == "submit":
        sys.exit(_submit_cli(a[1], a[2]))
    if len(a) == 2 and a[0] == "status":
        sys.exit(_status_cli(a[1]))
    print(__doc__)
