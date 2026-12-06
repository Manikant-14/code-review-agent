"""Variant e (critic-v2, evidence-aware): a second critic look at the findings the sandbox verified.

Why only those: the critic can change a gate decision only where a finding has non-LLM support and is not vetoed, and on the
dev pass that is exactly the sandbox-verified set (support rate 30 of 88). critic-v2 sees what critic-v1 saw plus the repro test
and what happened when it ran, and judges whether the test shows a real defect under realistic use (entry point and inputs,
oracle, intent, harm). Same model as the frozen critic, temperature 0. For every other finding the v1 verdict is kept.
Signals go to data/signals/criticv2_<model>.jsonl under prompt version critic-v2; the frozen signals are never touched.
The report replays the real gate offline and checks the adoption rule fixed in docs/evaluation.md before this ran.

  python -m benchmark.critic_v2 data\\pipeline\\dev-live.jsonl data\\runs\\dev.jsonl [--limit N] [--report-only]
Re-running resumes: findings already judged are skipped, errors are retried.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from benchmark import critic_bakeoff
from benchmark.sandbox_bakeoff import LABELS_PATH, SIGNALS_DIR, _append, build_labels, slug
from src import config, critic, gate, llm, pipeline, review_input
from src.state import Finding

VERSION = critic.PROMPT_VERSION_V2
MAX_CONSECUTIVE_ERRORS = 3


def out_path_for(model: str) -> Path:
    return SIGNALS_DIR / f"criticv2_{slug(model)}.jsonl"


def outcome_text(f: dict) -> str:
    log = f.get("sandbox_log") or ""
    reason, _, detail = log.partition(": ")
    if reason == "matched":
        return f"the test FAILED with {detail} (the flagged statement ran)"
    if reason == "clean_and_covered":
        return "the test PASSED (the flagged statement ran)"
    return log or "no result"


def select(records: list[dict]) -> list[tuple[dict, dict]]:
    """(run record, finding) pairs where critic-v2 can matter: sandbox-verified and a repro test is stored."""
    out = []
    for r in sorted(records, key=lambda r: r["run_id"]):
        if r.get("status") != "ok":
            continue
        for f in r["findings"]:
            if f["sandbox_verified"] == 1.0 and f.get("repro_code"):
                out.append((r, f))
    return out


def run(records_path: Path, out_path: Path, model: str, limit: Optional[int] = None, cases_dir: Optional[Path] = None,
        on_record: Optional[Callable[[dict], None]] = None, text_for: Optional[Callable[[str, str], str]] = None) -> dict:
    pairs = select(pipeline.load_records(records_path))
    done = {fid for fid, r in critic_bakeoff.load_signals(out_path, model, VERSION).items() if r.get("reason") != "error"}
    stats = {"selected": len(pairs), "processed": 0, "skipped": 0, "stopped": None}
    text_for = text_for or (lambda c, k: review_input.build_review_input(c, k, cases_dir=cases_dir).text)
    texts: dict = {}
    streak = 0
    for rec, f in pairs:
        if f["id"] in done:
            stats["skipped"] += 1
            continue
        if limit is not None and stats["processed"] >= limit:
            break
        key = (rec["case_id"], rec["kind"])
        t0 = time.time()
        try:
            if key not in texts:
                texts[key] = text_for(*key)
            c = critic.critique_finding_v2(f, texts[key], f["repro_code"], outcome_text(f))
            value, reason, text = c.value, c.reason, c.rebuttal
            streak = 0
        except llm.DailyQuotaExhausted as e:
            stats["stopped"] = f"daily quota exhausted at {f['id']}: {str(e)[:100]}"
            return stats
        except Exception as e:  # noqa: BLE001  (recorded; "error" is retried on the next run)
            value, reason, text = None, "error", f"{type(e).__name__}: {str(e)[:200]}"
            streak += 1
        out = {"finding_id": f["id"], "run_id": rec["run_id"], "model": model, "prompt_version": VERSION, "value": value,
               "reason": reason, "text": text, "seconds": round(time.time() - t0, 1),
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _append(out_path, out)
        stats["processed"] += 1
        if on_record:
            on_record(out)
        if streak >= MAX_CONSECUTIVE_ERRORS:
            stats["stopped"] = f"{streak} errors in a row (last: {text}); check the model id and the key"
            return stats
    return stats


def _decide(rows: list[dict]) -> list[Finding]:
    fs = [Finding(**f).model_copy(update={"decision": None, "reason": None, "confidence": None, "effective_severity": None})
          for f in rows]
    return gate.gate_all(fs)


def apply_v2(f: dict, sig: dict) -> dict:
    r = sig.get(f["id"])
    if r is None or r.get("value") is None:
        return f                                              # no v2 verdict: the v1 verdict stays
    g = dict(f)
    g["self_critique_agree"] = r["value"]
    g["critic_confidence"] = None
    return g


def report(records_path: Path, runs_path: Path, model: str, labels_path: Path = LABELS_PATH,
           cases_dir: Optional[Path] = None) -> list[str]:
    recs = [r for r in pipeline.load_records(records_path) if r.get("status") == "ok"]
    is_tp = build_labels(runs_path, labels_path, cases_dir)
    rows = [(is_tp[f["id"]], f) for r in recs for f in r["findings"] if is_tp.get(f["id"]) is not None]
    sig = critic_bakeoff.load_signals(out_path_for(model), model, VERSION)
    chosen = {f["id"] for _r, f in select(recs)}
    judged = [(tp, f) for tp, f in rows if f["id"] in chosen]
    with_v2 = [(tp, f) for tp, f in judged if sig.get(f["id"], {}).get("value") is not None]
    L = [f"CRITIC-V2 on the sandbox-verified findings: {len(with_v2)} of {len(judged)} have a v2 verdict "
         f"(findings without one keep their v1 verdict)"]
    for name, want in (("true", True), ("false", False)):
        g = [f for tp, f in with_v2 if tp is want]
        v1 = Counter({1.0: "agree", 0.0: "rebut"}.get(f["self_critique_agree"], "none") for f in g)
        v2 = Counter("defect" if sig[f["id"]]["value"] == 1.0 else "not_defect" for f in g)
        L.append(f"  {name:5s} n={len(g):2d}   v1: agree {v1['agree']:2d} rebut {v1['rebut']:2d}   "
                 f"v2: defect {v2['defect']:2d} not_defect {v2['not_defect']:2d}")
    t_rows = [f for tp, f in rows if tp]
    f_rows = [f for tp, f in rows if not tp]

    def counts(transform):
        dt, df = _decide([transform(f) for f in t_rows]), _decide([transform(f) for f in f_rows])
        return dt, df, sum(x.decision.value == "auto_post" for x in dt), sum(x.decision.value == "auto_post" for x in df)
    dt0, df0, ft, ff = counts(lambda f: f)
    dt1, df1, vt, vf = counts(lambda f: apply_v2(f, sig))
    esc = lambda a, b: len(rows) - a - b                                    # noqa: E731
    prec = lambda a, b: f"{a / (a + b):.2f}" if a + b else "n/a"            # noqa: E731
    L += ["", "OFFLINE REPLAY WITH THE REAL GATE (no calls)",
          f"{'frozen (critic-v1)':26s} auto-posts true {ft:2d} false {ff:2d}  precision {prec(ft, ff)}  "
          f"escalation {esc(ft, ff) / len(rows):.2f} ({esc(ft, ff)} of {len(rows)})",
          f"{'variant e (critic-v2)':26s} auto-posts true {vt:2d} false {vf:2d}  precision {prec(vt, vf)}  "
          f"escalation {esc(vt, vf) / len(rows):.2f} ({esc(vt, vf)} of {len(rows)})"]
    changed = []
    for tp, before, after in [(True, a, b) for a, b in zip(dt0, dt1)] + [(False, a, b) for a, b in zip(df0, df1)]:
        if before.decision != after.decision:
            v2 = sig[before.id]["value"]
            changed.append(f"  {before.id}  [{'true' if tp else 'false'}]  critic {before.self_critique_agree} -> {v2}  "
                           f"{before.decision.value} -> {after.decision.value}")
    L.append(f"decisions that changed: {len(changed)}")
    L += changed
    c1, c2, c3 = vf <= ff, vt >= ft - 2, (vf < ff or vt > ft)
    L += ["", "ADOPTION RULE (evaluation.md, fixed before this run): false auto-posts <= frozen, true auto-posts >= frozen - 2, "
              "and one of them strictly better",
          f"  (1) false {vf} <= {ff}: {'yes' if c1 else 'no'}   (2) true {vt} >= {ft - 2}: {'yes' if c2 else 'no'}   "
          f"(3) strictly better: {'yes' if c3 else 'no'}   ->  variant e {'PASSES' if c1 and c2 and c3 else 'FAILS'} on dev",
          "(a pass on dev is a development result: the held-out test run decides)"]
    return L


def _print_record(r: dict) -> None:
    v = {1.0: "defect", 0.0: "not_defect"}.get(r["value"], "none")
    print(f"  {r['finding_id']:34s} {v:10s} {r['seconds']}s  {(r['text'] or '')[:90]}")


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("records", type=Path, help="pipeline JSONL, e.g. data\\pipeline\\dev-live.jsonl")
    ap.add_argument("runs", type=Path, help="reviewer JSONL, e.g. data\\runs\\dev.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    a = ap.parse_args(argv)
    if not a.records.exists():
        print(f"no such file: {a.records}")
        return 1
    model = config.MODELS["critic"]
    out = out_path_for(model)
    if not a.report_only:
        print(f"critic-v2 {model}  rpm {llm.RPM_LIMITS.get(model, config.DEFAULT_RPM)}  out {out}")
        s = run(a.records, out, model, a.limit, on_record=_print_record)
        print(f"selected={s['selected']} processed={s['processed']} skipped={s['skipped']}"
              + (f"  STOPPED: {s['stopped']}" if s["stopped"] else ""))
        print()
    for line in report(a.records, a.runs, model, a.labels):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
