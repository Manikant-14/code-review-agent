"""Review pipeline (Phase 4 step 4): the LangGraph that wires the stages and persists every run.

    ingest -> review -> static -> sandbox -> critic -> gate -> persist

Order note: static runs after review because static_overlap is a property of a finding (a ruff issue within +/-3
lines of it). The stages after review are optional: a stage whose provider is not configured is left out of the graph
and the record's "stages" says so. A run with no diff, or with no findings, goes straight to persist.

Everything the stages need from the outside (where the diff and files come from, the reviewer, the sandbox
environment, the critic's input text) is injected through Deps, so the same graph serves the benchmark replay and,
later, a live pull request. Nodes never raise: a failure is recorded in state["errors"] and the affected signal stays
unavailable (None).

Persistence: one JSON line per run with every signal, the gate outputs, the errors, the version tags (prompt versions,
models, ruff) and the gate configuration with its hash. regate() recomputes the decisions from the stored signals with
the current gate and reports drift, so gate.py can be replayed offline without spending any quota.

  python -m src.pipeline regate data\\pipeline\\pilot.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from src import config, critic, gate, llm, nodes, repro_gen, reviewer, static_analysis
from src.state import Finding, ReviewState

SCHEMA = 1
ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT / "data" / "pipeline"


@dataclass
class Deps:
    ingest: Callable[[ReviewState], dict]                 # -> {"diff": str, "files": {path: source}} (+ optional "errors")
    review: Callable[[ReviewState], list]                 # -> list[Finding]
    env_provider: Optional[Callable[[ReviewState], Optional[nodes.EnvContext]]] = None   # None: no sandbox stage
    critic_text: Optional[Callable[[ReviewState], Optional[str]]] = None                 # None: no critic stage
    docker: Optional[Callable] = None
    sink: Optional[Callable[[dict], None]] = None         # receives the run record
    static: bool = True
    # A ready-made node for the stage (state -> partial state) replaces the default one built from the provider. The
    # benchmark replay uses it to fill the signals from stored bake-off results instead of calling a model.
    sandbox_node: Optional[Callable[[ReviewState], dict]] = None
    critic_node: Optional[Callable[[ReviewState], dict]] = None


# ---------------------------------------------------------------- version tags and gate configuration

def gate_config() -> dict:
    return {"weights": dict(config.SIGNAL_WEIGHTS), "non_llm_signals": list(config.NON_LLM_SIGNALS),
            "thresholds": {s.value: v for s, v in config.AUTO_POST_THRESHOLDS.items()},
            "high_severity_categories": sorted(c.value for c in config.HIGH_SEVERITY_CATEGORIES)}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def versions() -> dict:
    return {"reviewer_prompt": reviewer.PROMPT_VERSION, "critic_prompt": critic.PROMPT_VERSION,
            "repro_prompt": repro_gen.PROMPT_VERSION, "ruff": static_analysis.ruff_version(),
            "models": dict(config.MODELS), "temperatures": dict(config.TEMPERATURES)}


def run_record(state: ReviewState, stages: list[str]) -> dict:
    cfg = gate_config()
    return {"schema": SCHEMA, "run_id": state["pr_ref"],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": list(stages),
            "versions": versions(), "gate_config": cfg, "gate_config_hash": config_hash(cfg),
            "findings": [f.model_dump(mode="json") for f in state["findings"]], "errors": list(state["errors"])}


# ---------------------------------------------------------------- nodes

def _fail(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e)[:150]}"


def _ingest_node(deps: Deps):
    def node(state: ReviewState) -> dict:
        errors = list(state.get("errors", []))
        try:
            got = deps.ingest(state) or {}
        except Exception as e:  # noqa: BLE001
            errors.append(f"ingest: {_fail(e)}")
            return {"errors": errors}
        return {"diff": got.get("diff", ""), "files": got.get("files", {}),
                "errors": errors + list(got.get("errors", []))}
    return node


def _review_node(deps: Deps):
    def node(state: ReviewState) -> dict:
        errors = list(state.get("errors", []))
        try:
            findings = list(deps.review(state))
        except llm.DailyQuotaExhausted as e:
            errors.append(f"review: quota exhausted: {str(e)[:100]}")
            findings = []
        except Exception as e:  # noqa: BLE001
            errors.append(f"review: {_fail(e)}")
            findings = []
        return {"findings": findings, "errors": errors}
    return node


def _gate_node(state: ReviewState) -> dict:
    return {"findings": gate.gate_all(state["findings"])}


def _persist_node(deps: Deps, stages: list[str]):
    def node(state: ReviewState) -> dict:
        errors = list(state.get("errors", []))
        if deps.sink is not None:
            try:
                deps.sink(run_record(state, stages))
            except Exception as e:  # noqa: BLE001  (the review itself is not lost because the log failed)
                errors.append(f"persist: {_fail(e)}")
        return {"errors": errors}
    return node


def build_graph(deps: Deps):
    """Compiled LangGraph. Input state: {"pr_ref": ..., "diff": "", "files": {}, "static_issues": [],
    "findings": [], "errors": []}; ingest fills diff and files."""
    after_review: list[tuple[str, Callable]] = []
    if deps.static:
        after_review.append(("static", static_analysis.static_node))
    if deps.sandbox_node is not None:
        after_review.append(("sandbox", deps.sandbox_node))
    elif deps.env_provider is not None:
        after_review.append(("sandbox", partial(nodes.sandbox_node, provider=deps.env_provider, docker=deps.docker)))
    if deps.critic_node is not None:
        after_review.append(("critic", deps.critic_node))
    elif deps.critic_text is not None:
        after_review.append(("critic", partial(critic.critic_node, provider=deps.critic_text)))
    after_review.append(("gate", _gate_node))
    stages = [name for name, _ in after_review]

    g = StateGraph(ReviewState)
    g.add_node("ingest", _ingest_node(deps))
    g.add_node("review", _review_node(deps))
    for name, fn in after_review:
        g.add_node(name, fn)
    g.add_node("persist", _persist_node(deps, stages))

    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", lambda s: "review" if s.get("diff") else "persist", ["review", "persist"])
    first = after_review[0][0]
    g.add_conditional_edges("review", lambda s: first if s["findings"] else "persist", [first, "persist"])
    for (a, _), (b, _) in zip(after_review, after_review[1:]):
        g.add_edge(a, b)
    g.add_edge(after_review[-1][0], "persist")
    g.add_edge("persist", END)
    return g.compile()


def initial_state(pr_ref: str) -> ReviewState:
    return {"pr_ref": pr_ref, "diff": "", "files": {}, "static_issues": [], "findings": [], "errors": []}


def append_jsonl(path: Path) -> Callable[[dict], None]:
    """A sink that appends one line per run."""
    def sink(rec: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    return sink


# ---------------------------------------------------------------- offline gate replay

def load_records(path: Path) -> list[dict]:
    """Run records of a pipeline JSONL; the last record per run_id wins; a broken line is skipped."""
    latest: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("schema") == SCHEMA and "run_id" in rec:
            latest[rec["run_id"]] = rec
    return list(latest.values())


def regate(rec: dict) -> dict:
    """Recompute the gate outputs from the stored signals with the current gate. Pure; no model or sandbox call."""
    findings = [Finding(**f) for f in rec["findings"]]
    out = [f.model_dump(mode="json") for f in gate.gate_all(findings)]
    h = config_hash(gate_config())
    changed = [{"id": a["id"], "was": [a.get("decision"), a.get("reason")], "now": [b["decision"], b["reason"]]}
               for a, b in zip(rec["findings"], out)
               if (a.get("decision"), a.get("reason")) != (b["decision"], b["reason"])]
    return {**rec, "findings": out,
            "regated": {"gate_config_hash": h, "config_changed": h != rec.get("gate_config_hash"), "changed": changed}}


def _reason_family(reason: str) -> str:
    return reason.split("(")[0]


def summarize(records: list[dict]) -> list[str]:
    decisions: Counter = Counter()
    reasons: Counter = Counter()
    for r in records:
        for f in r["findings"]:
            decisions[f.get("decision")] += 1
            reasons[_reason_family(f.get("reason") or "none")] += 1
    n = sum(decisions.values())
    lines = [f"runs={len(records)} findings={n}  " + "  ".join(f"{k}={v}" for k, v in sorted(decisions.items(), key=str)),
             "reasons: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common())]
    errs = Counter(e.split(":")[0] for r in records for e in r.get("errors", []))
    if errs:
        lines.append("errors by stage: " + ", ".join(f"{k}={v}" for k, v in errs.most_common()))
    return lines


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rg = sub.add_parser("regate", help="recompute decisions from stored signals with the current gate")
    rg.add_argument("records", type=Path)
    a = ap.parse_args(argv)
    if not a.records.exists():
        print(f"no such file: {a.records}")
        return 1
    recs = load_records(a.records)
    if not recs:
        print(f"no pipeline records in {a.records}")
        return 1
    out = [regate(r) for r in recs]
    print("stored:    " + summarize(recs)[0])
    print("recomputed: " + summarize(out)[0])
    print(summarize(out)[1])
    drift = [c for r in out for c in r["regated"]["changed"]]
    cfg_changed = sum(r["regated"]["config_changed"] for r in out)
    print(f"gate configuration differs from the stored one in {cfg_changed} of {len(out)} runs; "
          f"{len(drift)} decisions changed on replay")
    for c in drift:
        print(f"  {c['id']}: {c['was']} -> {c['now']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
