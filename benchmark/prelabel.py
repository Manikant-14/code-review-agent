"""LLM pre-labels for the hand-audit sheet, with a short human review step.

The audit sheet (benchmark.handlabel sample) has two kinds of item:
  judged  does the finding describe the defect that the patch fixes?          (yes / no)
  latent  a negative-run finding on the FIXED code: a real defect or risk?     (yes / no / unsure)
A rater model that took no part in producing the findings or the labels (default groq:qwen/qwen3.8-27b, temperature 0) answers
both questions. It sees the claim, the patch and, for the latent question, the fixed code in context; it never sees the sandbox
result, the repro test, the critic, the judge's verdict or the gate decision. You then read review.md, where the rater's label and
reasoning are printed for every item, and change the ones you disagree with. Every final label records who it came from.

  python -m benchmark.prelabel run   --dir data\\runs\\handlabel-dev --runs data\\runs\\dev.jsonl [--limit N]
  python -m benchmark.prelabel apply --dir data\\runs\\handlabel-dev [--changes "3=no,7=unsure"]
This is NOT an independent human audit (see docs/evaluation.md): the final labels say whether each one is the rater's or yours.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, field_validator

from benchmark import handlabel, judge, labeling
from src import config, llm, review_input

DEFAULT_MODEL = "groq:qwen/qwen3.8-27b"
ROLE = "rater"
MAX_CONSECUTIVE_ERRORS = 3
PATCH_LINES_IN_REVIEW = 60

SYSTEM_JUDGED = (
    "You check whether a code reviewer's finding describes the defect that a patch fixes. You are given the patch (buggy version "
    "to fixed version) and one finding. Answer yes if the finding identifies the same underlying defect that the patch fixes: "
    "same place, same cause, a consistent explanation. A finding that names the right defect but predicts a slightly different "
    "symptom is a yes. The reviewer saw the change reversed (fixed to buggy), so its wording may say 'removed' where the patch "
    "adds code. Answer no if the finding is about something else, touches the same lines for a different reason, or its "
    "explanation does not match what the patch changes.\n"
    'Reply with only a JSON object, reason first: {"reason": "one or two sentences", "verdict": "yes"} where verdict is "yes" or "no".'
)

SYSTEM_LATENT = (
    "A code reviewer flagged something while reviewing a change. The change is the FIX of a known bug, so the code you see after "
    "the change is the fixed version. Decide whether the finding points to a real defect or a real risk in that fixed code that a "
    "maintainer would want to know about. It is NOT a real issue if it merely restates what the fix does, is a style or naming "
    "preference, describes a behaviour change that the change clearly intends, or depends on an input that callers of this code "
    "cannot produce. It IS a real issue if, in the code as shown, ordinary or plausible use can produce wrong, crashing or unsafe "
    "behaviour. If the answer depends on code you cannot see, answer unsure.\n"
    'Reply with only a JSON object, reason first: {"reason": "one or two sentences naming the code you relied on", '
    '"real_issue": "no"} where real_issue is "yes", "no" or "unsure".'
)


def _text(v) -> str:
    if v is None:
        return ""
    return " ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


class JudgedOut(BaseModel):
    reason: str = ""
    verdict: Literal["yes", "no"]

    @field_validator("reason", mode="before")
    @classmethod
    def _r(cls, v):
        return _text(v)

    @field_validator("verdict", mode="before")
    @classmethod
    def _v(cls, v):
        s = v.strip().lower().rstrip(".") if isinstance(v, str) else v
        return s


class LatentOut(BaseModel):
    reason: str = ""
    real_issue: Literal["yes", "no", "unsure"]

    @field_validator("reason", mode="before")
    @classmethod
    def _r(cls, v):
        return _text(v)

    @field_validator("real_issue", mode="before")
    @classmethod
    def _v(cls, v):
        s = v.strip().lower().rstrip(".") if isinstance(v, str) else v
        return s


@contextlib.contextmanager
def rater_role(model: str):
    """Registers the rater role for this process only and restores config afterwards."""
    had_m, old_m = ROLE in config.MODELS, config.MODELS.get(ROLE)
    had_t, old_t = ROLE in config.TEMPERATURES, config.TEMPERATURES.get(ROLE)
    config.MODELS[ROLE] = model
    config.TEMPERATURES[ROLE] = 0.0
    try:
        yield
    finally:
        for d, had, old in ((config.MODELS, had_m, old_m), (config.TEMPERATURES, had_t, old_t)):
            if had:
                d[ROLE] = old
            else:
                d.pop(ROLE, None)


def build_prompt_judged(finding: dict, patch: str) -> str:
    return (f"Finding at {finding['file']} line {finding['line']}:\n> {finding['message']}\n"
            f"> expected failure: {finding.get('expected_failure') or 'none given'}\n\n"
            f"Patch (buggy -> fixed):\n```diff\n{patch.rstrip()}\n```\n\nDoes the finding describe the defect this patch fixes?")


def build_prompt_latent(finding: dict, review_text: str) -> str:
    head = review_text.replace(review_input.PROMPT_HEAD, "The change under review (it is the fix of a known bug):\n\n", 1)
    return (f"{head}\n\n---\nFinding at {finding['file']} line {finding['line']}:\n> {finding['message']}\n"
            f"> expected failure: {finding.get('expected_failure') or 'none given'}\n\n"
            "Is this a real defect or risk in the fixed code?")


def items_of(dir_: Path) -> list[tuple[str, str]]:
    """(finding_id, kind) for every row of the sheet's two CSVs, judged first."""
    out = []
    for name, kind in (("handlabel.csv", "judged"), ("negatives.csv", "latent")):
        path = dir_ / name
        if path.exists():
            with path.open(encoding="utf-8", newline="") as fh:
                out += [(row["finding_id"], kind) for row in csv.DictReader(fh)]
    return out


def find_finding(records: dict, finding_id: str) -> Optional[dict]:
    rec = records.get(finding_id.rsplit(":", 1)[0])
    return next((f for f in (rec or {}).get("findings", []) if f["id"] == finding_id), None)


def load_prelabels(path: Path, model: Optional[str] = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if model is None or r.get("model") == model:
                out[r["finding_id"]] = r
    return out


def run(dir_: Path, runs_path: Path, model: str = DEFAULT_MODEL, limit: Optional[int] = None, cases_dir: Optional[Path] = None,
        labels_path: Optional[Path] = None, text_for: Optional[Callable[[str, str], str]] = None,
        on_record: Optional[Callable[[dict], None]] = None) -> dict:
    cases_dir = cases_dir or labeling.CASES_DIR
    records = labeling.load_latest_records(runs_path)
    verdicts = judge.load_verdicts(labels_path or judge.LABELS_PATH)
    out_path = dir_ / "prelabels.jsonl"
    done = {fid for fid, r in load_prelabels(out_path, model).items() if r.get("label")}
    items = items_of(dir_)
    stats = {"items": len(items), "processed": 0, "skipped": 0, "stopped": None}
    text_for = text_for or (lambda case, kind: review_input.build_review_input(case, kind, cases_dir=cases_dir).text)
    streak = 0
    with rater_role(model):
        for fid, kind in items:
            if fid in done:
                stats["skipped"] += 1
                continue
            if limit is not None and stats["processed"] >= limit:
                break
            f = find_finding(records, fid)
            if f is None:
                stats["stopped"] = f"{fid} is not in {runs_path}; use the reviewer file the sheet was made from"
                return stats
            case_id = fid.split(":")[0]
            t0 = time.time()
            try:
                if kind == "judged":
                    patch = (cases_dir / case_id / "negative.diff").read_text(encoding="utf-8")
                    o = llm.call_llm(ROLE, build_prompt_judged(f, patch), system=SYSTEM_JUDGED, schema=JudgedOut)
                    label = o.verdict
                else:
                    o = llm.call_llm(ROLE, build_prompt_latent(f, text_for(case_id, "negative")), system=SYSTEM_LATENT,
                                     schema=LatentOut)
                    label = o.real_issue
                reason, err, streak = o.reason.strip(), None, 0
            except llm.DailyQuotaExhausted as e:
                stats["stopped"] = f"daily quota exhausted at {fid}: {str(e)[:100]}"
                return stats
            except Exception as e:  # noqa: BLE001  (recorded; retried on the next run)
                label, reason, err, streak = None, "", f"{type(e).__name__}: {str(e)[:200]}", streak + 1
            rec = {"finding_id": fid, "kind": kind, "model": model, "label": label, "reason": reason, "error": err,
                   "judge": verdicts.get(fid) if kind == "judged" else None, "seconds": round(time.time() - t0, 1),
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with out_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["processed"] += 1
            if on_record:
                on_record(rec)
            if streak >= MAX_CONSECUTIVE_ERRORS:
                stats["stopped"] = f"{streak} errors in a row (last: {err}); check the model id and the key"
                return stats
    return stats


# ---------------------------------------------------------------- the review sheet

def ordered(dir_: Path, model: Optional[str] = None) -> list[dict]:
    """Review order: judged items where rater and judge disagree, then latent items, then judged items that agree."""
    pre = load_prelabels(dir_ / "prelabels.jsonl", model)
    rows = [pre[fid] for fid, _k in items_of(dir_) if fid in pre and pre[fid].get("label")]
    disagree = [r for r in rows if r["kind"] == "judged" and r.get("judge") and r["judge"] != r["label"]]
    latent = [r for r in rows if r["kind"] == "latent"]
    agree = [r for r in rows if r["kind"] == "judged" and r not in disagree]
    return disagree + latent + agree


def write_review(dir_: Path, runs_path: Path, cases_dir: Optional[Path] = None, model: Optional[str] = None) -> tuple[Path, Path]:
    cases_dir = cases_dir or labeling.CASES_DIR
    records = labeling.load_latest_records(runs_path)
    rows = ordered(dir_, model)
    L = [f"# Review of the pre-labels ({len(rows)} items)", "",
         "A model that took no part in producing these findings or their labels answered each question. Read its answer and",
         "reason; if you agree, do nothing; if you disagree, tell the assistant the item number and your answer,",
         'for example: 3=no, 7=unsure. Part 1 answers are yes or no, part 2 answers are yes, no or unsure.', ""]
    index = []
    for n, r in enumerate(rows, 1):
        f = find_finding(records, r["finding_id"]) or {}
        index.append({"n": n, "finding_id": r["finding_id"], "kind": r["kind"], "label": r["label"], "model": r["model"]})
        patch = (cases_dir / r["finding_id"].split(":")[0] / "negative.diff").read_text(encoding="utf-8").rstrip().splitlines()
        shown = patch[:PATCH_LINES_IN_REVIEW] + ([f"... ({len(patch) - PATCH_LINES_IN_REVIEW} more lines)"]
                                                if len(patch) > PATCH_LINES_IN_REVIEW else [])
        body = ["Patch (buggy -> fixed):", "```diff", *shown, "```"]
        if r["kind"] == "judged":
            q = "Part 1: does the finding describe the defect this patch fixes?"
            extra = [f"judge said: {r['judge']}   rater said: {r['label']}" + ("   <- they disagree" if r.get("judge") != r["label"] else "")]
        else:
            q = "Part 2: is this a real defect or risk in the FIXED code (the code after the patch), not a restatement of the fix?"
            extra = [f"rater said: {r['label']}"]
        L += [f"## {n}. {r['finding_id']}", f"*{q}*", "", f"Finding at {f.get('file')} line {f.get('line')}:",
              f"> {f.get('message')}", f"> expected failure: {f.get('expected_failure') or 'none given'}", "", *body, "",
              *extra, f"rater's reason: {r['reason']}", ""]
    md, js = dir_ / "review.md", dir_ / "review.json"
    md.write_text("\n".join(L), encoding="utf-8", newline="\n")
    js.write_text(json.dumps(index, indent=1), encoding="utf-8", newline="\n")
    return md, js


# ---------------------------------------------------------------- apply the answers

def parse_changes(text: str, index: list[dict]) -> dict[int, str]:
    by_n = {i["n"]: i for i in index}
    out: dict[int, str] = {}
    for part in (p.strip() for p in (text or "").replace(";", ",").split(",")):
        if not part:
            continue
        n_s, _, val = part.partition("=")
        if not n_s.strip().isdigit() or int(n_s) not in by_n:
            raise ValueError(f"{part!r}: no item with that number (1 to {len(index)})")
        allowed = ("yes", "no") if by_n[int(n_s)]["kind"] == "judged" else ("yes", "no", "unsure")
        if val.strip().lower() not in allowed:
            raise ValueError(f"{part!r}: item {n_s} accepts {', '.join(allowed)}")
        out[int(n_s)] = val.strip().lower()
    return out


def _has_human_labels(path: Path, column: str) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return bool(rows) and "source" not in rows[0] and any((r.get(column) or "").strip() for r in rows)


def apply(dir_: Path, changes: str = "", force: bool = False) -> dict:
    index_path = dir_ / "review.json"
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found: run `prelabel run` first")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    ch = parse_changes(changes, index)
    targets = {"judged": (dir_ / "handlabel.csv", "human_label"), "latent": (dir_ / "negatives.csv", "real_issue")}
    for path, col in targets.values():
        if not force and _has_human_labels(path, col):
            raise FileExistsError(f"{path} already holds labels typed by a person; refusing to overwrite (use --force)")
    rows: dict[str, list] = {"judged": [], "latent": []}
    for it in index:
        final = ch.get(it["n"], it["label"])
        source = "human" if it["n"] in ch and ch[it["n"]] != it["label"] else f"rater:{it['model']}"
        rows[it["kind"]].append((it["finding_id"], final, source))
    for kind, (path, col) in targets.items():
        if rows[kind] or path.exists():
            with path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["finding_id", col, "source"])
                w.writerows(rows[kind])
    changed = sum(1 for it in index if it["n"] in ch and ch[it["n"]] != it["label"])
    judged = [(it, ch.get(it["n"], it["label"])) for it in index if it["kind"] == "judged"]
    pre = load_prelabels(dir_ / "prelabels.jsonl")
    both = [(lab, pre[it["finding_id"]]["judge"]) for it, lab in judged if pre.get(it["finding_id"], {}).get("judge")]
    latent = [ch.get(it["n"], it["label"]) for it in index if it["kind"] == "latent"]
    return {"items": len(index), "changed": changed, "judged": len(judged), "agree_with_judge": sum(a == b for a, b in both),
            "compared": len(both), "latent": {k: latent.count(k) for k in ("yes", "no", "unsure")}}


def _print_record(r: dict) -> None:
    print(f"  {r['finding_id']:34s} {r['kind']:7s} {r['label'] or 'ERROR':7s} {(r['reason'] or r['error'] or '')[:80]}")


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="pre-label every item of the sheet and write review.md")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--labels", type=Path, default=None, help="judge labels file (default: data/runs/labels.jsonl)")
    ap_ = sub.add_parser("apply", help="write the final labels, with your changes")
    ap_.add_argument("--dir", type=Path, required=True)
    ap_.add_argument("--changes", default="", help='item=answer pairs, e.g. "3=no,7=unsure"')
    ap_.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.model.partition(":")[0] not in config.PROVIDERS:
            print(f"model {a.model!r} must be 'provider:model'")
            return 2
        print(f"rater {a.model}  rpm {llm.RPM_LIMITS.get(a.model, config.DEFAULT_RPM)}  sheet {a.dir}")
        try:
            s = run(a.dir, a.runs, a.model, a.limit, labels_path=a.labels, on_record=_print_record)
        except FileNotFoundError as e:
            print(f"error: {e}")
            return 2
        print(f"items={s['items']} processed={s['processed']} skipped={s['skipped']}" + (f"  STOPPED: {s['stopped']}" if s["stopped"] else ""))
        md, _ = write_review(a.dir, a.runs, model=a.model)
        print(f"\nread: {md}")
        return 1 if s["stopped"] else 0
    try:
        res = apply(a.dir, a.changes, a.force)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}")
        return 2
    lat = res["latent"]
    print(f"final labels written: {res['items']} items, {res['changed']} changed by you")
    print(f"part 1: {res['agree_with_judge']} of {res['compared']} final labels agree with the judge")
    print(f"part 2: real issue yes {lat['yes']}, no {lat['no']}, unsure {lat['unsure']}")
    print("next: python -m benchmark.handlabel agreement --csv <dir>\\handlabel.csv ; python -m benchmark.handlabel latent --csv <dir>\\negatives.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
