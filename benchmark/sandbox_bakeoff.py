"""Pilot bake-off for the repro generator (Phase 4 step 2b-2).

For every finding of a reviewer runs file that has an expected_failure: the writer model produces a pytest repro,
it runs in the sandbox on the tree the reviewer saw, and the verdict is recorded (data/signals/sandbox_<model>.jsonl,
one line per finding, with the repro code). With --oracle the same repro also runs on the OTHER commit's tree
(the fixed one for a positive run): that is used only to measure the generator and never changes a verdict.
The report joins the labels (judge verdicts and the location/negative-run rules) and answers the two questions that
matter for the gate: how often a TRUE finding gets 1.0, and how often a FALSE finding does.

  python -m benchmark.sandbox_bakeoff data\\runs\\pilot.jsonl [--model gemini:gemini-3.1-flash-lite] [--oracle]
  python -m benchmark.sandbox_bakeoff data\\runs\\pilot.jsonl --report-only
Re-running resumes: findings already recorded for the same model and prompt version are skipped (errors are retried).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from benchmark import labeling
from benchmark.judge import load_verdicts
from src import config, llm, repro, repro_gen, review_input, sandbox

ROOT = Path(__file__).resolve().parent.parent
SIGNALS_DIR = ROOT / "data" / "signals"
LABELS_PATH = ROOT / "data" / "runs" / "labels.jsonl"


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")


def load_signals(path: Path, model: str, version: str = repro_gen.PROMPT_VERSION) -> dict[str, dict]:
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


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def replay(runs_path: Path, out_path: Path, model: str, oracle: bool = False, limit: Optional[int] = None,
           cases_dir: Optional[Path] = None, docker: Optional[Callable] = None,
           on_record: Optional[Callable[[dict], None]] = None) -> dict:
    records = [r for r in labeling.load_latest_records(runs_path).values() if r.get("status") == "ok"]
    done = {fid for fid, r in load_signals(out_path, model).items() if r.get("reason") != "error"}
    stats = {"processed": 0, "skipped": 0, "stopped": None}
    cdir = cases_dir or sandbox.CASES_DIR
    for rec in sorted(records, key=lambda r: r["run_id"]):
        todo = [f for f in rec["findings"] if f["id"] not in done]
        stats["skipped"] += len(rec["findings"]) - len(todo)
        if not todo:
            continue
        case_id, kind = rec["case_id"], rec["kind"]
        ctx: dict = {}

        def context():
            if not ctx:
                spec = sandbox.read_env_spec(case_id)
                tag, _ = sandbox.ensure_image(spec, docker)
                meta = json.loads((cdir / case_id / "meta.json").read_text(encoding="utf-8"))
                repo = sandbox.REPOS / meta["project"]
                seen, other = ((meta["buggy_commit"], meta["fixed_commit"]) if kind == "positive"
                               else (meta["fixed_commit"], meta["buggy_commit"]))
                trees = sandbox.SANDBOX_DIR / "trees"
                ctx.update(spec=spec, tag=tag,
                           tree=sandbox.extract_tree(repo, seen, trees / f"{case_id}-{kind}-reviewed"),
                           other=(sandbox.extract_tree(repo, other, trees / f"{case_id}-{kind}-other")
                                  if oracle else None),
                           text=review_input.build_review_input(case_id, kind, cases_dir=cases_dir).text)
            return ctx

        for f in todo:
            if limit is not None and stats["processed"] >= limit:
                return stats
            t0 = time.time()
            try:
                if repro.parse_expected(f.get("expected_failure"))[0] == "none":
                    gen = repro_gen.Generated(repro.Verdict(None, "no_expected_failure"))
                else:
                    c = context()
                    pp = tuple(c["spec"].pythonpath)
                    gen = repro_gen.generate_and_verify(f, c["text"], c["tag"], c["tree"], pp,
                                                        c["spec"].python_minor, docker)
            except llm.DailyQuotaExhausted as e:
                stats["stopped"] = f"daily quota exhausted at {f['id']}: {str(e)[:100]}"
                return stats
            except sandbox.SandboxError as e:
                stats["stopped"] = f"sandbox unavailable at {f['id']}: {e}"
                return stats
            except Exception as e:  # noqa: BLE001  (record it and carry on; reason "error" is retried on the next run)
                gen = repro_gen.Generated(repro.Verdict(None, "error", f"{type(e).__name__}: {str(e)[:160]}"))
            o_status = o_reason = None
            if oracle and gen.code:
                c = context()
                v2, run2 = repro.verify_repro(c["tag"], c["other"], f["file"], f["line"], f["expected_failure"],
                                              gen.code, tuple(c["spec"].pythonpath), docker=docker)
                o_status, o_reason = (run2.status if run2 else None), v2.reason
            out = {"finding_id": f["id"], "run_id": rec["run_id"], "case_id": case_id, "kind": kind,
                   "file": f["file"], "line": f["line"], "model": model, "prompt_version": repro_gen.PROMPT_VERSION,
                   "expected_failure": f.get("expected_failure"), "attempts": gen.attempts,
                   "value": gen.verdict.value, "reason": gen.verdict.reason, "detail": gen.verdict.detail,
                   "run_status": gen.run.status if gen.run else None, "repro_code": gen.code,
                   "oracle_status": o_status, "oracle_reason": o_reason, "seconds": round(time.time() - t0, 1),
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            _append(out_path, out)
            stats["processed"] += 1
            if on_record:
                on_record(out)
    return stats


def build_labels(runs_path: Path, labels_path: Path = LABELS_PATH, cases_dir: Optional[Path] = None) -> dict:
    """finding_id -> True (true finding) | False | None (still waiting for the judge)."""
    _, findings, _ = labeling.build_dataset(labeling.load_latest_records(runs_path), labeling.load_cases(cases_dir),
                                            load_verdicts(labels_path))
    return {f.id: f.is_tp for f in findings}


def report(signals: dict[str, dict], is_tp: dict) -> list[str]:
    groups = {"true": [], "false": [], "pending": []}
    for fid, s in signals.items():
        tp = is_tp.get(fid)
        groups["pending" if tp is None else "true" if tp else "false"].append(s)
    lines = [f"{'label':8s} {'n':>3s} {'verified 1.0':>13s} {'vetoed 0.0':>11s} {'unavailable':>12s}"]
    for name, rows in groups.items():
        if not rows:
            continue
        c = Counter("1.0" if r["value"] == 1.0 else "0.0" if r["value"] == 0.0 else "none" for r in rows)
        lines.append(f"{name:8s} {len(rows):3d} {c['1.0']:13d} {c['0.0']:11d} {c['none']:12d}")
    for name in ("true", "false"):
        rows = groups[name]
        if rows:
            why = Counter(r["reason"] for r in rows if r["value"] is None)
            if why:
                lines.append(f"  unavailable among {name}: " + ", ".join(f"{k}={n}" for k, n in why.most_common()))
    tp_rows = groups["true"]
    ver = [r for r in tp_rows if r["value"] == 1.0]
    if any(r.get("oracle_status") for r in tp_rows):
        ok = sum(1 for r in ver if r.get("oracle_status") == "pass")
        lines.append(f"  true findings verified 1.0: {len(ver)}; of those the same repro passes on the fixed tree: {ok}")
    fv = [r for r in groups["false"] if r["value"] == 1.0]
    lines.append(f"FALSE VERIFICATIONS (false finding, sandbox_verified = 1.0): {len(fv)} of {len(groups['false'])}")
    for r in fv:
        lines.append(f"    {r['finding_id']}  {r['reason']}: {r['detail'][:90]}")
    wv = [r for r in tp_rows if r["value"] == 0.0]
    lines.append(f"WRONGLY VETOED (true finding, sandbox_verified = 0.0): {len(wv)} of {len(tp_rows)}")
    for r in wv:
        lines.append(f"    {r['finding_id']}  {r['reason']}")
    return lines


def _print_record(r: dict) -> None:
    v = {1.0: "1.0 ", 0.0: "0.0 "}.get(r["value"], "none")
    extra = f"  oracle={r['oracle_status']}" if r.get("oracle_status") else ""
    print(f"  {r['finding_id']:34s} {v} {r['reason']:22s} attempts={r['attempts']}{extra}  {r['seconds']}s")


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--model", default=config.MODELS["repro"], help='"provider:model"; default config.MODELS["repro"]')
    ap.add_argument("--oracle", action="store_true", help="also run each repro on the other commit's tree (bake-off only)")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many findings (a cheap first try)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    model = a.model
    others = [v for k, v in config.MODELS.items() if k != "repro" and v]
    if model.partition(":")[0] not in config.PROVIDERS or model in others:
        print(f"model {model!r} must be 'provider:model' and differ from the reviewer, critic and judge models")
        return 2
    config.MODELS["repro"] = model        # llm.call_llm reads the same dict
    out = a.out or SIGNALS_DIR / f"sandbox_{slug(model)}.jsonl"
    print(f"repro writer {model}  rpm {llm.RPM_LIMITS.get(model, config.DEFAULT_RPM)}  prompt {repro_gen.PROMPT_VERSION}  out {out}")
    if not a.report_only:
        s = replay(a.runs, out, model, oracle=a.oracle, limit=a.limit, on_record=_print_record)
        print(f"processed={s['processed']} skipped={s['skipped']}" + (f"  STOPPED: {s['stopped']}" if s["stopped"] else ""))
    signals = load_signals(out, model)
    if not signals:
        print("no signal records yet")
        return 0
    print()
    for line in report(signals, build_labels(a.runs, a.labels)):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))