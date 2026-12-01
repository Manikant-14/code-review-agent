"""Pilot bake-off for the critic model (Phase 4 step 3).

Every finding of a reviewer runs file goes to the candidate critic with the real prompt (src/critic.py, critic-v1);
one line per finding is stored in data/signals/critic_<model>.jsonl. The report joins the labels (judge verdicts and
the location/negative-run rules). Selection rule, fixed in docs/evaluation.md ("Self-critique") before any run:
  1. highest balanced accuracy = (true findings agreed + false findings rebutted) / 2 shares; a finding with no
     verdict counts as wrong;
  2. tie: fewer true findings rebutted;  3. tie: fewer findings without a verdict;
  4. tie: the candidate whose provider differs from the judge's and the repro writer's (not gemini).

  python -m benchmark.critic_bakeoff data\\runs\\pilot.jsonl --model groq:qwen/qwen3.8-27b [--limit 2]
  python -m benchmark.critic_bakeoff data\\runs\\pilot.jsonl --compare
Re-running resumes: findings already recorded for the same model and prompt version are skipped (errors are retried).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from benchmark import labeling
from benchmark.calibration import auroc
from benchmark.sandbox_bakeoff import LABELS_PATH, SIGNALS_DIR, _append, build_labels, slug
from src import config, critic, llm, review_input

CANDIDATES = ("groq:qwen/qwen3.8-27b", "gemini:gemma-4-26b-a4b-it", "gemini:gemini-3.5-flash-lite")
MAX_CONSECUTIVE_ERRORS = 3


def out_path_for(model: str) -> Path:
    return SIGNALS_DIR / f"critic_{slug(model)}.jsonl"


def load_signals(path: Path, model: str, version: str = critic.PROMPT_VERSION) -> dict[str, dict]:
    """finding_id -> the last record for this model and prompt version."""
    out: dict[str, dict] = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model") == model and rec.get("prompt_version") == version:
                out[rec["finding_id"]] = rec
    return out


def replay(runs_path: Path, out_path: Path, model: str, limit: Optional[int] = None,
           cases_dir: Optional[Path] = None, on_record: Optional[Callable[[dict], None]] = None,
           text_for: Optional[Callable[[str, str], str]] = None) -> dict:
    records = [r for r in labeling.load_latest_records(runs_path).values() if r.get("status") == "ok"]
    done = {fid for fid, r in load_signals(out_path, model).items() if r.get("reason") != "error"}
    stats = {"processed": 0, "skipped": 0, "stopped": None}
    text_for = text_for or (lambda c, k: review_input.build_review_input(c, k, cases_dir=cases_dir).text)
    streak = 0
    for rec in sorted(records, key=lambda r: r["run_id"]):
        todo = [f for f in rec["findings"] if f["id"] not in done]
        stats["skipped"] += len(rec["findings"]) - len(todo)
        text = None
        for f in todo:
            if limit is not None and stats["processed"] >= limit:
                return stats
            t0 = time.time()
            try:
                text = text if text is not None else text_for(rec["case_id"], rec["kind"])
                c = critic.critique_finding(f, text)
                value, reason, conf, rebuttal = c.value, c.reason, c.confidence, c.rebuttal
                streak = 0
            except llm.DailyQuotaExhausted as e:
                stats["stopped"] = f"daily quota exhausted at {f['id']}: {str(e)[:100]}"
                return stats
            except Exception as e:  # noqa: BLE001  (recorded; reason "error" is retried on the next run)
                value, reason, conf, rebuttal = None, "error", None, f"{type(e).__name__}: {str(e)[:200]}"
                streak += 1
            out = {"finding_id": f["id"], "run_id": rec["run_id"], "case_id": rec["case_id"], "kind": rec["kind"],
                   "model": model, "prompt_version": critic.PROMPT_VERSION, "value": value, "reason": reason,
                   "confidence": conf, "rebuttal": rebuttal, "seconds": round(time.time() - t0, 1),
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            _append(out_path, out)
            stats["processed"] += 1
            if on_record:
                on_record(out)
            if streak >= MAX_CONSECUTIVE_ERRORS:
                stats["stopped"] = f"{streak} errors in a row (last: {rebuttal}); check the model id and the key"
                return stats
    return stats


def score(signals: dict[str, dict], is_tp: dict) -> dict:
    """Counts per label. Findings the judge has not labeled yet are left out; a labeled finding without a record
    (quota stop) counts as having no verdict."""
    t = {"n": 0, "agree": 0, "rebut": 0, "none": 0}
    f = {"n": 0, "agree": 0, "rebut": 0, "none": 0}
    pairs = []
    for fid, tp in is_tp.items():
        if tp is None:
            continue
        g = t if tp else f
        g["n"] += 1
        r = signals.get(fid)
        v = r["value"] if r else None
        g["agree" if v == 1.0 else "rebut" if v == 0.0 else "none"] += 1
        if r and r.get("confidence") is not None:
            pairs.append((r["confidence"], int(tp)))
    bal = None
    if t["n"] and f["n"]:
        bal = (t["agree"] / t["n"] + f["rebut"] / f["n"]) / 2
    return {"true": t, "false": f, "balanced_accuracy": bal, "auroc_confidence": auroc(pairs) if pairs else None}


def rank_key(model: str, s: dict) -> tuple:
    """Exact arithmetic from the counts: two models with the same balanced accuracy must tie, and float noise in the
    last digit must not decide the pre-registered tie-breaks (it did in the first --compare run, see evaluation.md)."""
    t, f = s["true"], s["false"]
    if t["n"] and f["n"]:
        total = Fraction(t["agree"], t["n"]) + Fraction(f["rebut"], f["n"])
    else:
        total = Fraction(-1)
    return (-total, t["rebut"], t["none"] + f["none"], 1 if model.startswith("gemini:") else 0)


def format_score(model: str, s: dict) -> list[str]:
    t, f = s["true"], s["false"]
    bal = "n/a" if s["balanced_accuracy"] is None else f"{s['balanced_accuracy']:.3f}"
    au = "n/a" if s["auroc_confidence"] is None else f"{s['auroc_confidence']:.2f}"
    return [f"{model}",
            f"  true findings  n={t['n']:2d}  agreed {t['agree']:2d}  rebutted {t['rebut']:2d} (recall cost)  no verdict {t['none']:2d}",
            f"  false findings n={f['n']:2d}  rebutted {f['rebut']:2d}  agreed {f['agree']:2d} (missed)       no verdict {f['none']:2d}",
            f"  balanced accuracy {bal}   (info only: AUROC of the critic's confidence {au})"]


def compare(runs_path: Path, labels_path: Path = LABELS_PATH, models=CANDIDATES) -> list[str]:
    is_tp = build_labels(runs_path, labels_path)
    rows = []
    for m in models:
        sig = load_signals(out_path_for(m), m)
        if sig:
            rows.append((m, score(sig, is_tp)))
    if not rows:
        return ["no critic records yet for any candidate"]
    rows.sort(key=lambda r: rank_key(*r))
    lines = []
    for m, s in rows:
        lines += format_score(m, s)
    best = rows[0][0]
    missing = [m for m in models if m not in {r[0] for r in rows}]
    lines.append("")
    lines.append(f"rule winner: {best}" + (f"   (not run yet: {', '.join(missing)})" if missing else ""))
    bal = rows[0][1]["balanced_accuracy"]
    if bal is not None and bal <= 0.5:
        lines.append("best balanced accuracy is at or below chance (0.5): freeze it anyway as the pre-registered "
                     "rule says, and report the critic as no better than chance; Phase 5 sets its weight")
    lines.append("n is small (one finding moves a share by several points): this is a sanity screen, not a ranking")
    return lines


def _print_record(r: dict) -> None:
    v = {1.0: "agree", 0.0: "rebut"}.get(r["value"], "none ")
    c = "  -  " if r["confidence"] is None else f"{r['confidence']:.2f}"
    print(f"  {r['finding_id']:34s} {v:6s} conf {c}  {r['reason']:16s} {r['seconds']}s")


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--model", default=None, help='"provider:model" to run')
    ap.add_argument("--compare", action="store_true", help="apply the selection rule to all candidates run so far")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    a = ap.parse_args(argv)
    if a.model:
        model = a.model
        others = [v for k, v in config.MODELS.items() if k != "critic" and v]
        if model.partition(":")[0] not in config.PROVIDERS or model in others:
            print(f"model {model!r} must be 'provider:model' and differ from the reviewer, judge and repro models")
            return 2
        config.MODELS["critic"] = model
        out = out_path_for(model)
        print(f"critic {model}  rpm {llm.RPM_LIMITS.get(model, config.DEFAULT_RPM)}  prompt {critic.PROMPT_VERSION}  out {out}")
        s = replay(a.runs, out, model, limit=a.limit, on_record=_print_record)
        print(f"processed={s['processed']} skipped={s['skipped']}" + (f"  STOPPED: {s['stopped']}" if s["stopped"] else ""))
        print()
        for line in format_score(model, score(load_signals(out, model), build_labels(a.runs, a.labels))):
            print(line)
    if a.compare or not a.model:
        print()
        for line in compare(a.runs, a.labels):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
