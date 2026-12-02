"""Pilot end-to-end replay (Phase 4 step 5): saved reviewer findings through the real LangGraph pipeline.

Each ok run of a reviewer JSONL is replayed through src.pipeline: ingest (the diff and the new-version files at the
reviewed commit), review (the SAVED findings, so no reviewer quota), static (real ruff), sandbox, critic, gate, persist.
Records go to a pipeline JSONL that benchmark.evaluate reads directly (run_id, case_id, kind, sample, status and the
findings with their gate decisions and confidence are all in it).

  cached  the sandbox and critic stages are filled from the stored bake-off results (data/signals, frozen models and
          prompt versions): free, fast, deterministic; it tests the wiring, the persistence and the gate on real data.
  live    the real sandbox (Docker, repro writer) and critic nodes run: use --limit or --only, it spends quota.

A run is "error" when ingest or review failed, and "incomplete" when a stage hit a stop condition (daily quota,
Docker unreachable); the evaluation harness skips both and lists them, and a re-run retries them. Re-running skips runs
already recorded as ok; --redo deletes the output file first.

  python -m benchmark.pipeline_run data\\runs\\pilot.jsonl --mode cached
  python -m benchmark.pipeline_run data\\runs\\pilot.jsonl --mode live --only httpie-2:positive:s0
  python -m benchmark.pipeline_run data\\runs\\pilot.jsonl --report-only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from benchmark import critic_bakeoff, labeling, sandbox_bakeoff
from benchmark.sandbox_bakeoff import LABELS_PATH, SIGNALS_DIR, build_labels, slug
from src import config, nodes, pipeline, review_input, sandbox, static_analysis
from src.state import Finding

RESET = dict(static_overlap=None, sandbox_verified=None, self_critique_agree=None, critic_confidence=None,
             critic_rebuttal=None, repro_code=None, sandbox_log=None, confidence=None, effective_severity=None,
             decision=None, reason=None)
RUN_ERRORS = ("ingest:", "review:")
STOP_MARKERS = ("quota exhausted", "docker is not reachable")


def out_path_for(mode: str) -> Path:
    return pipeline.PIPELINE_DIR / f"pilot-{mode}.jsonl"


def stored_findings(saved: dict) -> list[Finding]:
    """The reviewer's findings of a saved run with every signal and gate field cleared, as the review stage emits them."""
    return [Finding(**f).model_copy(update=RESET) for f in saved.get("findings", [])]


# ---------------------------------------------------------------- cached stages

def cached_sandbox_node(signals: dict[str, dict]) -> Callable:
    def node(state):
        errors, out = list(state.get("errors", [])), []
        for f in state["findings"]:
            r = signals.get(f.id)
            if r is None or r.get("reason") == "error":
                errors.append(f"sandbox: no cached signal for {f.id}")
                out.append(f)
                continue
            out.append(f.model_copy(update={"sandbox_verified": r["value"], "repro_code": r.get("repro_code") or None,
                                            "sandbox_log": f"{r['reason']}: {r.get('detail') or ''}"[:500]}))
        return {"findings": out, "errors": errors}
    return node


def cached_critic_node(signals: dict[str, dict]) -> Callable:
    def node(state):
        errors, out = list(state.get("errors", [])), []
        for f in state["findings"]:
            r = signals.get(f.id)
            if r is None or r.get("reason") == "error":
                errors.append(f"critic: no cached signal for {f.id}")
                out.append(f)
                continue
            if r["value"] is None:
                errors.append(f"critic: {f.id}: {r['reason']}")
            out.append(f.model_copy(update={"self_critique_agree": r["value"], "critic_confidence": r.get("confidence"),
                                            "critic_rebuttal": r.get("rebuttal") or None}))
        return {"findings": out, "errors": errors}
    return node


def load_cached() -> dict:
    s_model, c_model = config.MODELS["repro"], config.MODELS["critic"]
    return {"sandbox": sandbox_bakeoff.load_signals(SIGNALS_DIR / f"sandbox_{slug(s_model)}.jsonl", s_model),
            "critic": critic_bakeoff.load_signals(critic_bakeoff.out_path_for(c_model), c_model)}


# ---------------------------------------------------------------- live providers

def env_provider_for(saved: dict, cases_dir: Optional[Path] = None, docker: Optional[Callable] = None) -> Callable:
    """Sandbox environment for one run: the project's image and the tree the reviewer saw. Built on first use."""
    cache: dict = {}

    def provider(state):
        if not cache:
            case_id, kind = saved["case_id"], saved["kind"]
            spec = sandbox.read_env_spec(case_id)
            tag, _ = sandbox.ensure_image(spec, docker)
            meta = json.loads(((cases_dir or sandbox.CASES_DIR) / case_id / "meta.json").read_text(encoding="utf-8"))
            seen = meta["buggy_commit"] if kind == "positive" else meta["fixed_commit"]
            tree = sandbox.extract_tree(sandbox.REPOS / meta["project"], seen,
                                        sandbox.SANDBOX_DIR / "trees" / f"{case_id}-{kind}-reviewed")
            text = review_input.build_review_input(case_id, kind, cases_dir=cases_dir).text
            cache["ctx"] = nodes.EnvContext(tag, tree, text, tuple(spec.pythonpath), spec.python_minor)
        return cache["ctx"]
    return provider


def text_provider_for(saved: dict, cases_dir: Optional[Path] = None) -> Callable:
    cache: dict = {}

    def provider(state):
        if "t" not in cache:
            cache["t"] = review_input.build_review_input(saved["case_id"], saved["kind"], cases_dir=cases_dir).text
        return cache["t"]
    return provider


# ---------------------------------------------------------------- replay

def with_meta(saved: dict, mode: str, sink: Callable[[dict], None], seen: list) -> Callable[[dict], None]:
    def write(record: dict) -> None:
        run_errors = [e for e in record["errors"] if e.startswith(RUN_ERRORS)]
        stops = [e for e in record["errors"] if any(m in e for m in STOP_MARKERS)]
        status = "error" if run_errors else "incomplete" if stops else "ok"
        rec = {**record, "case_id": saved["case_id"], "kind": saved["kind"], "sample": saved["sample"],
               "status": status, "error": "; ".join(run_errors or stops) or None, "mode": mode,
               "reviewer_run": {k: saved.get(k) for k in ("model", "temperature", "prompt_version", "created_utc")}}
        seen.append(rec)
        sink(rec)
    return write


def deps_for(saved: dict, mode: str, sink: Callable[[dict], None], cases_dir: Optional[Path] = None,
             show: Optional[Callable] = None, docker: Optional[Callable] = None,
             cached: Optional[dict] = None) -> pipeline.Deps:
    def ingest(state):
        st = (static_analysis.state_for_run(saved, cases_dir, show) if show
              else static_analysis.state_for_run(saved, cases_dir))
        return {"diff": st["diff"], "files": st["files"]}

    d = pipeline.Deps(ingest=ingest, review=lambda state: stored_findings(saved), sink=sink, docker=docker)
    if mode == "cached":
        d.sandbox_node = cached_sandbox_node(cached["sandbox"])
        d.critic_node = cached_critic_node(cached["critic"])
    else:
        d.env_provider = env_provider_for(saved, cases_dir, docker)
        d.critic_text = text_provider_for(saved, cases_dir)
    return d


def replay(runs_path: Path, out_path: Path, mode: str = "cached", limit: Optional[int] = None, only=(),
           redo: bool = False, cases_dir: Optional[Path] = None, show: Optional[Callable] = None,
           docker: Optional[Callable] = None, cached: Optional[dict] = None,
           on_run: Optional[Callable[[dict], None]] = None) -> dict:
    if mode not in ("cached", "live"):
        raise ValueError(f"mode must be cached or live, got {mode!r}")
    saved_runs = [r for r in labeling.load_latest_records(runs_path).values() if r.get("status") == "ok"]
    if only:
        wanted = set(only)
        unknown = wanted - {r["run_id"] for r in saved_runs}
        if unknown:
            raise ValueError(f"not an ok run in {runs_path}: {sorted(unknown)}")
        saved_runs = [r for r in saved_runs if r["run_id"] in wanted]
    if redo and out_path.exists():
        out_path.unlink()
    done = ({r["run_id"] for r in pipeline.load_records(out_path) if r.get("status") == "ok"}
            if out_path.exists() else set())
    if mode == "cached" and cached is None:
        cached = load_cached()
    stats = {"processed": 0, "skipped": 0, "stopped": None, "ok": 0, "error": 0, "incomplete": 0}
    base_sink = pipeline.append_jsonl(out_path)
    for saved in sorted(saved_runs, key=lambda r: r["run_id"]):
        if saved["run_id"] in done:
            stats["skipped"] += 1
            continue
        if limit is not None and stats["processed"] >= limit:
            break
        seen: list = []
        d = deps_for(saved, mode, with_meta(saved, mode, base_sink, seen), cases_dir, show, docker, cached)
        pipeline.build_graph(d).invoke(pipeline.initial_state(saved["run_id"]))
        rec = seen[0] if seen else None
        stats["processed"] += 1
        if rec is None:
            stats["error"] += 1
            stats["stopped"] = f"{saved['run_id']}: the pipeline wrote no record"
            break
        stats[rec["status"]] += 1
        if on_run:
            on_run(rec)
        if rec["status"] == "incomplete":
            stats["stopped"] = f"{saved['run_id']}: {rec['error'][:160]}"
            break
    return stats


# ---------------------------------------------------------------- report

def _share(k: int, n: int) -> str:
    return f"{k} of {n}"


def report(out_path: Path, runs_path: Path, labels_path: Path = LABELS_PATH,
           cases_dir: Optional[Path] = None) -> list[str]:
    recs = pipeline.load_records(out_path)
    is_tp = build_labels(runs_path, labels_path, cases_dir)
    ok = [r for r in recs if r.get("status") == "ok"]
    rows = [(is_tp.get(f["id"]), f) for r in ok for f in r["findings"] if is_tp.get(f["id"]) is not None]
    lines = [f"{out_path.name}: runs ok {len(ok)}, error {sum(r.get('status') == 'error' for r in recs)}, "
             f"incomplete {sum(r.get('status') == 'incomplete' for r in recs)}; labeled findings {len(rows)}"]
    if not rows:
        return lines + ["no labeled findings to report"]
    t = [f for tp, f in rows if tp]
    f_ = [f for tp, f in rows if not tp]
    lines.append("")
    lines.append(f"{'label':7s} {'n':>3s} {'auto_post':>10s} {'escalate':>9s}")
    for name, grp in (("true", t), ("false", f_)):
        c = Counter(f["decision"] for f in grp)
        lines.append(f"{name:7s} {len(grp):3d} {c['auto_post']:10d} {c['escalate']:9d}")
    for name, grp in (("true", t), ("false", f_)):
        c = Counter((f.get("reason") or "none").split("(")[0] for f in grp)
        lines.append(f"reasons, {name} findings: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    lines.append("")
    lines.append(f"sandbox_verified = 1.0 on false findings: {_share(sum(f['sandbox_verified'] == 1.0 for f in f_), len(f_))}"
                 f"   (false verification)")
    lines.append(f"sandbox_verified = 0.0 on true findings:  {_share(sum(f['sandbox_verified'] == 0.0 for f in t), len(t))}"
                 f"   (wrongly vetoed)")
    verified_true = [f for f in t if f["sandbox_verified"] == 1.0]
    rebutted = [f for f in verified_true if f["self_critique_agree"] == 0.0]
    lines.append(f"critic veto cost: of {len(verified_true)} true findings verified by the sandbox, the critic rebutted "
                 f"{len(rebutted)}" + (f" ({', '.join(f['id'] for f in rebutted)})" if rebutted else ""))
    verified_false = [f for f in f_ if f["sandbox_verified"] == 1.0]
    caught = [f for f in verified_false if f["self_critique_agree"] == 0.0]
    lines.append(f"critic catch: of {len(verified_false)} false findings verified by the sandbox, the critic rebutted "
                 f"{len(caught)}")
    errs = Counter(e.split(":")[0] for r in recs for e in r.get("errors", []))
    if errs:
        lines.append("errors by stage: " + ", ".join(f"{k}={v}" for k, v in errs.most_common()))
    lines.append("")
    lines.append(f"metrics with intervals: python -m benchmark.evaluate {out_path} --policy decisions "
                 f"--score-key confidence --calibration")
    lines.append(f"baseline for comparison: python -m benchmark.evaluate {out_path} --policy score --param 0.85 --curve")
    return lines


def _print_run(rec: dict) -> None:
    c = Counter(f["decision"] for f in rec["findings"])
    extra = f"  [{rec['error'][:90]}]" if rec["error"] else ""
    print(f"  {rec['run_id']:28s} {rec['status']:10s} findings {len(rec['findings'])}  "
          f"auto_post {c['auto_post']} escalate {c['escalate']}{extra}")


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path, help="reviewer JSONL, e.g. data\\runs\\pilot.jsonl")
    ap.add_argument("--mode", choices=["cached", "live"], default="cached")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", action="append", default=[], help="run_id to replay (repeatable)")
    ap.add_argument("--redo", action="store_true", help="delete the output file first")
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or out_path_for(a.mode)
    if not a.report_only:
        print(f"mode {a.mode}  out {out}  reviewer runs {a.runs}")
        try:
            s = replay(a.runs, out, a.mode, a.limit, a.only, a.redo, on_run=_print_run)
        except (ValueError, sandbox.SandboxError) as e:
            print(f"error: {e}")
            return 2
        print(f"processed={s['processed']} skipped={s['skipped']} ok={s['ok']} error={s['error']} "
              f"incomplete={s['incomplete']}" + (f"  STOPPED: {s['stopped']}" if s["stopped"] else ""))
        print()
    if not out.exists():
        print(f"no output file {out}")
        return 1
    for line in report(out, a.runs, a.labels):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
