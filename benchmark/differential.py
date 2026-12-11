"""Variant g, differential oracle (docs/evaluation.md): a repro that verified a finding must also pass on the base tree.

Reads the frozen pipeline records (never writes them), runs each stored repro with sandbox_verified = 1.0 on the base
tree of the reviewed change, turns 1.0 into unavailable unless every test passes there, and replays the real gate.
The head tree is run too, only to show whether the stored failure still happens; it does not change any value.

  python -m benchmark.differential
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional

from benchmark.sandbox_bakeoff import LABELS_PATH, build_labels
from src import pipeline, sandbox

RECORDS = pipeline.PIPELINE_DIR / "dev-live.jsonl"
OUT = pipeline.PIPELINE_DIR / "dev-variant-g.jsonl"
RUNS = sandbox.ROOT / "data" / "runs" / "dev.jsonl"


def commits(meta: dict, kind: str) -> tuple[str, str]:
    """(base, head) of the reviewed change: a positive run reviews fixed -> buggy, a negative run buggy -> fixed."""
    if kind == "positive":
        return meta["fixed_commit"], meta["buggy_commit"]
    return meta["buggy_commit"], meta["fixed_commit"]


def all_passed(res: sandbox.SandboxResult) -> bool:
    tests = res.result.get("tests", [])
    return res.status == "pass" and bool(tests) and all(t["outcome"] == "passed" for t in tests)


def run_repro(case_id: str, kind: str, code: str) -> tuple[sandbox.SandboxResult, sandbox.SandboxResult]:
    spec = sandbox.read_env_spec(case_id)
    tag, _ = sandbox.ensure_image(spec)
    meta = json.loads((sandbox.CASES_DIR / case_id / "meta.json").read_text(encoding="utf-8"))
    results = []
    for name, commit in zip(("base", "head"), commits(meta, kind)):
        tree = sandbox.extract_tree(sandbox.REPOS / meta["project"], commit,
                                    sandbox.SANDBOX_DIR / "trees" / f"{case_id}-{kind}-diff-{name}")
        res = sandbox.run_sandbox(tag, tree, "cov", repro=code, pythonpath=tuple(spec.pythonpath))
        if res.status == "error" and res.rc is None:
            raise sandbox.SandboxError(f"docker did not run {case_id}: {res.output_tail[-200:]}")
        results.append(res)
    return results[0], results[1]


def apply_oracle(records: list[dict], run: Callable = run_repro, log: Callable = print) -> list[dict]:
    out = []
    for rec in records:
        findings = []
        for f in rec["findings"]:
            if f.get("sandbox_verified") == 1.0:
                if not f.get("repro_code"):
                    raise ValueError(f"{f['id']}: verified but no stored repro")
                base, head = run(rec["case_id"], rec["kind"], f["repro_code"])
                keep = all_passed(base)
                log(f"  {f['id']:32s} base={base.status:7s} head={head.status:7s} {'kept' if keep else 'demoted'}")
                if not keep:
                    f = {**f, "sandbox_verified": None,
                         "sandbox_log": f"differential_base_not_passing: base {base.status}"}
            findings.append(f)
        out.append(pipeline.regate({**rec, "findings": findings}))
    return out


def counts(records: list[dict], is_tp: dict) -> tuple[int, int, list[str]]:
    posted = [f["id"] for r in records for f in r["findings"] if f["decision"] == "auto_post"]
    return (sum(is_tp.get(i) is True for i in posted), sum(is_tp.get(i) is False for i in posted),
            [i for i in posted if is_tp.get(i) is False])


def adopted(frozen: tuple[int, int], new: tuple[int, int]) -> bool:
    """The rule used for d and e, on (true, false) auto-posts."""
    return new[1] <= 4 and new[0] >= 15 and (new[1] < frozen[1] or new[0] > frozen[0])


def main(records_path: Path = RECORDS, out_path: Path = OUT) -> int:
    records = [r for r in pipeline.load_records(records_path) if r.get("status") == "ok"]
    is_tp = build_labels(RUNS, LABELS_PATH, None)
    try:
        new = apply_oracle(records)
    except sandbox.SandboxError as e:
        print(f"error: {e}\nnothing written")
        return 2
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8", newline="\n")
    results = {}
    for name, recs in (("frozen", [pipeline.regate(r) for r in records]), ("variant g", new)):
        t, f, false_ids = counts(recs, is_tp)
        results[name] = (t, f)
        prec = f"{t / (t + f):.2f}" if t + f else "n/a"
        print(f"{name:10s} auto-posts true {t}, false {f}, precision {prec}   false: {', '.join(false_ids) or 'none'}")
    print("adoption rule: " + ("PASSED" if adopted(results["frozen"], results["variant g"]) else "FAILED"))
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
