import csv
import json

import pytest

from benchmark import handlabel, judge, labeling, prelabel as pl
from src import config, llm

MODEL = "groq:qwen/qwen3.8-27b"
CASES = labeling.CASES_DIR


def finding(fid, **kw):
    base = dict(id=fid, file="httpie/cli.py", line=43, category="logic", severity="medium",
                message="the regex fails at the start of the string", expected_failure="ArgumentTypeError", self_confidence=0.9)
    base.update(kw)
    return base


IDS = {"judged": ["httpie-4:positive:s0:f0", "httpie-4:positive:s0:f1", "httpie-2:positive:s0:f0"],
       "latent": ["httpie-4:negative:s0:f0", "httpie-2:negative:s0:f0"]}


@pytest.fixture
def sheet(tmp_path):
    runs = {}
    for fid in IDS["judged"] + IDS["latent"]:
        runs.setdefault(fid.rsplit(":", 1)[0], []).append(finding(fid))
    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text("".join(json.dumps({"run_id": rid, "case_id": rid.split(":")[0], "kind": rid.split(":")[1], "sample": 0,
                                             "status": "ok", "findings": fs, "created_utc": "2026-11-21T00:00:00Z"}) + "\n"
                                 for rid, fs in runs.items()))
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"status": "ok", "prompt_version": judge.JUDGE_PROMPT_VERSION, "finding_id": fid,
                                          "verdict": "yes", "reason": "r"}) + "\n" for fid in IDS["judged"]))
    d = tmp_path / "sheet"
    d.mkdir()
    for name, col, ids in (("handlabel.csv", "human_label", IDS["judged"]), ("negatives.csv", "real_issue", IDS["latent"])):
        with (d / name).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["finding_id", col])
            w.writerows([[i, ""] for i in ids])
    return {"dir": d, "runs": runs_path, "labels": labels}


TEXT = lambda case, kind: "Review this change.\n\n=== httpie/cli.py\n@@ new lines 40-46 @@\n   43+|     fixed code\n"      # noqa: E731


def fake(monkeypatch, answers):
    calls = []

    def f(role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        calls.append((role, system, schema, prompt))
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return schema(**a)
    monkeypatch.setattr(llm, "call_llm", f)
    return calls


J = lambda v: {"verdict": v, "reason": "the same regex defect"}          # noqa: E731
L = lambda v: {"real_issue": v, "reason": "empty input raises"}          # noqa: E731


def run_all(sheet, monkeypatch, answers=None, **kw):
    fake(monkeypatch, answers if answers is not None else [J("yes"), J("no"), J("yes"), L("yes"), L("unsure")])
    return pl.run(sheet["dir"], sheet["runs"], MODEL, text_for=TEXT, labels_path=sheet["labels"], **kw)


# ---------------------------------------------------------------- prompts, parsing, role

def test_prompts_carry_the_claim_and_never_the_other_signals():
    f = finding("a:positive:s0:f0")
    pj = pl.build_prompt_judged(f, "diff --git a/x b/x\n-old\n+new\n")
    assert "the regex fails at the start" in pj and "+new" in pj and "ArgumentTypeError" in pj
    pn = pl.build_prompt_latent(f, "Review this change.\n\n=== httpie/cli.py\n   43+|     fixed code\n")
    assert "The change under review (it is the fix of a known bug):" in pn and "fixed code" in pn
    for text in (pj, pn, pl.SYSTEM_JUDGED, pl.SYSTEM_LATENT):
        for leaked in ("sandbox", "critic", "verified", "gate", "repro", "judge said"):
            assert leaked not in text.lower()


def test_answers_are_normalised():
    assert pl.JudgedOut(verdict=" Yes. ", reason=["a", "b"]).reason == "a b" and pl.JudgedOut(verdict="No").verdict == "no"
    assert pl.LatentOut(real_issue="UNSURE").real_issue == "unsure"
    with pytest.raises(Exception):
        pl.JudgedOut(verdict="maybe")
    with pytest.raises(Exception):
        pl.LatentOut(real_issue="probably")


def test_rater_role_is_registered_only_inside_the_context():
    assert pl.ROLE not in config.MODELS
    with pl.rater_role(MODEL):
        assert config.MODELS[pl.ROLE] == MODEL and config.TEMPERATURES[pl.ROLE] == 0.0
    assert pl.ROLE not in config.MODELS and pl.ROLE not in config.TEMPERATURES
    with pytest.raises(RuntimeError):
        with pl.rater_role(MODEL):
            raise RuntimeError("boom")
    assert pl.ROLE not in config.MODELS


# ---------------------------------------------------------------- the run

def test_run_labels_every_item_with_the_right_question_and_records_the_judge(sheet, monkeypatch):
    got = []
    calls = []
    fake(monkeypatch, [J("yes"), J("no"), J("yes"), L("yes"), L("unsure")])
    s = pl.run(sheet["dir"], sheet["runs"], MODEL, text_for=TEXT, labels_path=sheet["labels"], on_record=got.append)
    assert (s["items"], s["processed"], s["stopped"]) == (5, 5, None)
    pre = pl.load_prelabels(sheet["dir"] / "prelabels.jsonl")
    assert {k: v["label"] for k, v in pre.items()} == dict(zip(IDS["judged"] + IDS["latent"], ["yes", "no", "yes", "yes", "unsure"]))
    assert pre["httpie-4:positive:s0:f1"]["judge"] == "yes" and pre["httpie-4:negative:s0:f0"]["judge"] is None
    assert pre["httpie-4:negative:s0:f0"]["kind"] == "latent" and len(got) == 5


def test_run_uses_the_rater_role_the_right_system_prompt_and_patch(sheet, monkeypatch):
    calls = fake(monkeypatch, [J("yes")] * 3 + [L("no")] * 2)
    pl.run(sheet["dir"], sheet["runs"], MODEL, text_for=TEXT, labels_path=sheet["labels"])
    assert {c[0] for c in calls} == {"rater"}
    assert [c[1] for c in calls] == [pl.SYSTEM_JUDGED] * 3 + [pl.SYSTEM_LATENT] * 2
    patch = (CASES / "httpie-4" / "negative.diff").read_text(encoding="utf-8").strip().splitlines()[0]
    assert patch in calls[0][3] and "fixed code" in calls[3][3]


def test_run_resumes_retries_errors_and_stops_on_repeated_errors_or_quota(sheet, monkeypatch):
    s = run_all(sheet, monkeypatch, [J("yes"), llm.DailyQuotaExhausted("per day")])
    assert s["processed"] == 1 and "daily quota" in s["stopped"]
    s = run_all(sheet, monkeypatch, [J("no"), J("no"), L("yes"), L("no")])
    assert (s["processed"], s["skipped"]) == (4, 1)
    pre = pl.load_prelabels(sheet["dir"] / "prelabels.jsonl")
    assert pre["httpie-4:positive:s0:f0"]["label"] == "yes"                          # the first answer was kept
    other = sheet["dir"].with_name("sheet2")
    other.mkdir()
    for name in ("handlabel.csv", "negatives.csv"):
        (other / name).write_text((sheet["dir"] / name).read_text())
    fake(monkeypatch, [ValueError("bad json")] * 3)
    s = pl.run(other, sheet["runs"], MODEL, text_for=TEXT, labels_path=sheet["labels"])
    assert s["processed"] == pl.MAX_CONSECUTIVE_ERRORS and "errors in a row" in s["stopped"]
    fake(monkeypatch, [J("yes")] * 3 + [L("no")] * 2)
    s = pl.run(other, sheet["runs"], MODEL, text_for=TEXT, labels_path=sheet["labels"])
    assert s["processed"] == 5 and s["skipped"] == 0                                   # errors were retried


def test_run_stops_politely_when_the_sheet_does_not_match_the_reviewer_file(sheet, monkeypatch, tmp_path):
    other_runs = tmp_path / "other.jsonl"
    other_runs.write_text("")
    fake(monkeypatch, [])
    s = pl.run(sheet["dir"], other_runs, MODEL, text_for=TEXT, labels_path=sheet["labels"])
    assert s["processed"] == 0 and "is not in" in s["stopped"]


# ---------------------------------------------------------------- the review sheet and the answers

def test_review_puts_disagreements_first_then_latent_then_agreements(sheet, monkeypatch):
    run_all(sheet, monkeypatch)                     # judge said yes for all three; the rater said yes, no, yes
    rows = pl.ordered(sheet["dir"])
    assert [r["finding_id"] for r in rows] == ["httpie-4:positive:s0:f1", "httpie-4:negative:s0:f0", "httpie-2:negative:s0:f0",
                                              "httpie-4:positive:s0:f0", "httpie-2:positive:s0:f0"]
    md, js = pl.write_review(sheet["dir"], sheet["runs"])
    text = md.read_text(encoding="utf-8")
    assert "# Review of the pre-labels (5 items)" in text and "## 1. httpie-4:positive:s0:f1" in text
    assert "judge said: yes   rater said: no   <- they disagree" in text and "rater's reason: empty input raises" in text
    assert "Part 2: is this a real defect or risk in the FIXED code" in text and "for example: 3=no, 7=unsure" in text
    assert text.count("Patch (buggy -> fixed):") == 5                              # the patch is shown for every item
    index = json.loads(js.read_text())
    assert [(i["n"], i["kind"], i["label"]) for i in index][:3] == [(1, "judged", "no"), (2, "latent", "yes"), (3, "latent", "unsure")]


def test_parse_changes_validates_numbers_and_the_allowed_answers():
    index = [{"n": 1, "kind": "judged"}, {"n": 2, "kind": "latent"}]
    assert pl.parse_changes("1=no, 2=unsure", index) == {1: "no", 2: "unsure"}
    assert pl.parse_changes("1=YES;2=No", index) == {1: "yes", 2: "no"} and pl.parse_changes("", index) == {}
    for bad, text in (("3=yes", "no item with that number"), ("x=yes", "no item"), ("1=unsure", "accepts yes, no"), ("2=maybe", "accepts")):
        with pytest.raises(ValueError, match=text):
            pl.parse_changes(bad, index)


def test_apply_records_who_each_label_came_from_and_the_readers_still_work(sheet, monkeypatch):
    run_all(sheet, monkeypatch)
    pl.write_review(sheet["dir"], sheet["runs"])
    res = pl.apply(sheet["dir"], "1=yes,3=no")
    assert res["items"] == 5 and res["changed"] == 2 and res["judged"] == 3
    assert res["agree_with_judge"] == 3 and res["compared"] == 3 and res["latent"] == {"yes": 1, "no": 1, "unsure": 0}
    rows = list(csv.DictReader((sheet["dir"] / "handlabel.csv").open()))
    assert {r["finding_id"]: (r["human_label"], r["source"]) for r in rows} == {
        "httpie-4:positive:s0:f1": ("yes", "human"), "httpie-4:positive:s0:f0": ("yes", f"rater:{MODEL}"),
        "httpie-2:positive:s0:f0": ("yes", f"rater:{MODEL}")}
    neg = {r["finding_id"]: (r["real_issue"], r["source"]) for r in csv.DictReader((sheet["dir"] / "negatives.csv").open())}
    assert neg["httpie-2:negative:s0:f0"] == ("no", "human") and neg["httpie-4:negative:s0:f0"][1] == f"rater:{MODEL}"
    assert handlabel.read_labels(sheet["dir"] / "handlabel.csv", "human_label", ("yes", "no"))["httpie-4:positive:s0:f1"] == "yes"
    assert handlabel.read_labels(sheet["dir"] / "negatives.csv", "real_issue", ("yes", "no", "unsure"))["httpie-2:negative:s0:f0"] == "no"


def test_a_change_to_the_same_answer_is_not_counted_as_a_change(sheet, monkeypatch):
    run_all(sheet, monkeypatch)
    pl.write_review(sheet["dir"], sheet["runs"])
    res = pl.apply(sheet["dir"], "1=no")                 # item 1 was already "no"
    assert res["changed"] == 0
    assert all(r["source"] == f"rater:{MODEL}" for r in csv.DictReader((sheet["dir"] / "handlabel.csv").open()))


def test_apply_never_overwrites_labels_a_person_typed_and_can_be_rerun(sheet, monkeypatch):
    run_all(sheet, monkeypatch)
    pl.write_review(sheet["dir"], sheet["runs"])
    typed = sheet["dir"] / "handlabel.csv"
    typed.write_text("finding_id,human_label\nhttpie-4:positive:s0:f0,no\nhttpie-4:positive:s0:f1,\nhttpie-2:positive:s0:f0,\n")
    with pytest.raises(FileExistsError, match="typed by a person"):
        pl.apply(sheet["dir"], "")
    assert "f0,no" in typed.read_text()
    pl.apply(sheet["dir"], "", force=True)
    assert "source" in typed.read_text()
    pl.apply(sheet["dir"], "2=no")                       # tool-written files may be rewritten without --force
    assert pl.apply(sheet["dir"], "")["changed"] == 0
    with pytest.raises(FileNotFoundError):
        pl.apply(sheet["dir"].with_name("nowhere"), "")


def test_cli_run_then_apply(sheet, monkeypatch, capsys):
    fake(monkeypatch, [J("yes"), J("no"), J("yes"), L("yes"), L("no")])
    monkeypatch.setattr(pl.review_input, "build_review_input",
                        lambda c, k, cases_dir=None: type("RI", (), {"text": "Review this change.\n\nX"})())
    assert pl.main(["run", "--dir", str(sheet["dir"]), "--runs", str(sheet["runs"]), "--labels", str(sheet["labels"])]) == 0
    out = capsys.readouterr().out
    assert "items=5 processed=5 skipped=0" in out and "read:" in out and (sheet["dir"] / "review.md").exists()
    assert pl.main(["apply", "--dir", str(sheet["dir"]), "--changes", "1=yes"]) == 0
    out = capsys.readouterr().out
    assert "final labels written: 5 items, 1 changed by you" in out and "part 2: real issue yes 1, no 1, unsure 0" in out
    assert pl.main(["apply", "--dir", str(sheet["dir"]), "--changes", "9=yes"]) == 2 and "no item with that number" in capsys.readouterr().out
    assert pl.main(["run", "--dir", str(sheet["dir"]), "--runs", str(sheet["runs"]), "--model", "nonsense"]) == 2
