import json

import pytest

from benchmark import critic_bakeoff, critic_v2 as cv2, judge, sandbox_bakeoff
from src import critic, gate, llm
from src.state import Finding

REVIEW = "Review this change.\n\n=== pkg/m.py\n@@ new lines 1-3 @@\n    3+|     return parts[1]\n"
FINDING = {"file": "pkg/m.py", "line": 3, "message": "IndexError when there is no comma", "expected_failure": "IndexError"}
MODEL = "gemini:gemini-3.5-flash-lite"


# ---------------------------------------------------------------- prompt, parsing, verdict rules

def test_prompt_shows_the_test_and_the_outcome_but_nothing_the_other_signals_know():
    p = critic.build_prompt_v2(REVIEW, {**FINDING, "self_confidence": 0.91, "severity": "high", "category": "logic"},
                               "def test_x():\n    assert f() == 1\n", "the test FAILED with AssertionError: boom")
    assert "The change under review:" in p and "Review this change." not in p
    assert "def test_x():" in p and "the test FAILED with AssertionError: boom" in p and "IndexError when there is no comma" in p
    for leaked in ("0.91", "severity", "category", "self_confidence", "verified", "sandbox_verified"):
        assert leaked not in p


def test_long_tests_are_truncated():
    p = critic.build_prompt_v2(REVIEW, FINDING, "x = 1\n" * 2000, "passed")
    assert "# ... (test truncated)" in p and len(p) < critic.MAX_TEST_CHARS + len(REVIEW) + 1200


def test_verdict_normalised_and_reason_kept_as_text():
    for raw, want in ((" Defect ", "defect"), ("not_defect", "not_defect"), ("not defect", "not_defect"), ("Not-Defect.", "not_defect"),
                      ("no_defect", "not_defect"), ("nodefect", "not_defect"), ("defect.", "defect")):
        assert critic.CriticV2Out(verdict=raw).verdict == want, raw
    with pytest.raises(Exception):
        critic.CriticV2Out(verdict="maybe")
    assert critic.CriticV2Out(verdict="defect", reason=["a", "b"]).reason == "a b"
    assert critic.CriticV2Out(verdict="defect", reason=None).reason == ""


def test_verdict_rules():
    assert critic.judge_reply_v2(critic.CriticV2Out(verdict="defect", reason="the test reaches the code")).value == 1.0
    c = critic.judge_reply_v2(critic.CriticV2Out(verdict="not_defect", reason="the input cannot reach this function"))
    assert (c.value, c.reason) == (0.0, "not_defect") and "input" in c.rebuttal
    c = critic.judge_reply_v2(critic.CriticV2Out(verdict="not_defect", reason="no"))
    assert c.value is None and c.reason == "empty_reason"


def test_critique_finding_v2_uses_the_critic_role_and_the_v2_schema(monkeypatch):
    seen = {}

    def fake(role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        seen.update(role=role, system=system, schema=schema, prompt=prompt)
        return critic.CriticV2Out(verdict="defect", reason="the failure is reachable")
    monkeypatch.setattr(llm, "call_llm", fake)
    c = critic.critique_finding_v2(FINDING, REVIEW, "def test_x(): pass", "the test PASSED")
    assert c.value == 1.0 and seen["role"] == "critic" and seen["system"] is critic.SYSTEM_V2 and seen["schema"] is critic.CriticV2Out
    assert "the test PASSED" in seen["prompt"]


# ---------------------------------------------------------------- the variant-e runner and report

def finding(fid, **kw):
    base = dict(id=fid, file="pkg/m.py", line=1, category="logic", severity="medium", message="m",
                expected_failure="IndexError", self_confidence=0.9)
    base.update(kw)
    return base


@pytest.fixture
def world(tmp_path):
    cases = tmp_path / "cases" / "demo-1"
    cases.mkdir(parents=True)
    (cases / "meta.json").write_text(json.dumps({"case_id": "demo-1", "project": "demo", "split": "dev", "buggy_commit": "b",
                                                 "fixed_commit": "f", "bug_locations": [{"file": "pkg/m.py", "start": 1, "end": 1}]}))
    diff = "diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1,1 +1,2 @@\n+import os\n x = 1\n"
    for k in ("positive", "negative"):
        (cases / f"{k}.diff").write_text(diff)
    runs = [{"run_id": "demo-1:positive:s0", "case_id": "demo-1", "kind": "positive", "sample": 0, "status": "ok",
             "findings": [finding("demo-1:positive:s0:f0"), finding("demo-1:positive:s0:f1")], "created_utc": "2026-11-21T00:00:00Z"},
            {"run_id": "demo-1:negative:s0", "case_id": "demo-1", "kind": "negative", "sample": 0, "status": "ok",
             "findings": [finding("demo-1:negative:s0:f0")], "created_utc": "2026-11-21T00:00:00Z"}]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    lab = [{"status": "ok", "prompt_version": judge.JUDGE_PROMPT_VERSION, "finding_id": f"demo-1:positive:s0:f{i}", "verdict": "yes"}
           for i in (0, 1)]
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lab))
    ver = dict(sandbox_verified=1.0, sandbox_log="matched: AssertionError: assert 1 == 2", repro_code="def test_r():\n    assert f() == 2\n")
    fs = gate.gate_all([
        Finding(**finding("demo-1:positive:s0:f0"), **ver, self_critique_agree=0.0, critic_confidence=0.2),      # true, v1 blocks it
        Finding(**finding("demo-1:positive:s0:f1"), **ver, self_critique_agree=1.0, critic_confidence=0.9),      # true, v1 agrees
        Finding(**finding("demo-1:negative:s0:f0"), **ver, self_critique_agree=1.0, critic_confidence=0.9)])     # false, v1 agrees
    rows = [f.model_dump(mode="json") for f in fs]
    recs = [{"schema": 1, "run_id": "demo-1:positive:s0", "case_id": "demo-1", "kind": "positive", "status": "ok",
             "findings": rows[:2], "errors": []},
            {"schema": 1, "run_id": "demo-1:negative:s0", "case_id": "demo-1", "kind": "negative", "status": "ok",
             "findings": rows[2:], "errors": []}]
    out = tmp_path / "dev.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return {"records": out, "runs": tmp_path / "runs.jsonl", "labels": tmp_path / "labels.jsonl", "cases": tmp_path / "cases",
            "sig": tmp_path / "signals" / "criticv2.jsonl", "fs": fs}


def fake_llm(monkeypatch, verdicts):
    calls = []

    def fake(role, prompt, **kw):
        calls.append(prompt)
        v = verdicts.pop(0)
        if isinstance(v, Exception):
            raise v
        return critic.CriticV2Out(verdict=v, reason="the test goes through a path callers cannot reach")
    monkeypatch.setattr(llm, "call_llm", fake)
    return calls


TEXT = lambda c, k: "Review this change.\n\nX"      # noqa: E731


def test_outcome_text_and_selection(world):
    assert cv2.outcome_text({"sandbox_log": "matched: IndexError: list index out of range"}) == \
        "the test FAILED with IndexError: list index out of range (the flagged statement ran)"
    assert cv2.outcome_text({"sandbox_log": "clean_and_covered: x"}) == "the test PASSED (the flagged statement ran)"
    assert cv2.outcome_text({"sandbox_log": ""}) == "no result"
    recs = [json.loads(l) for l in world["records"].read_text().splitlines()]
    # sorted by run id: the negative run comes first
    assert [f["id"] for _r, f in cv2.select(recs)] == ["demo-1:negative:s0:f0", "demo-1:positive:s0:f0", "demo-1:positive:s0:f1"]
    recs[0]["findings"][0]["sandbox_verified"] = 0.0
    recs[0]["findings"][1]["repro_code"] = ""
    recs[1]["status"] = "error"
    assert cv2.select(recs) == []


def test_run_resumes_stops_on_errors_and_quota(world, monkeypatch):
    calls = fake_llm(monkeypatch, ["defect", "not_defect", "not_defect"])      # in call order: neg f0, pos f0, pos f1
    got = []
    s = cv2.run(world["records"], world["sig"], MODEL, limit=2, text_for=TEXT, on_record=got.append)
    assert (s["selected"], s["processed"]) == (3, 2) and len(got) == 2
    s = cv2.run(world["records"], world["sig"], MODEL, text_for=TEXT)
    assert (s["processed"], s["skipped"]) == (1, 2) and len(calls) == 3
    sig = critic_bakeoff.load_signals(world["sig"], MODEL, cv2.VERSION)
    assert {k: v["value"] for k, v in sig.items()} == {"demo-1:negative:s0:f0": 1.0, "demo-1:positive:s0:f0": 0.0,
                                                       "demo-1:positive:s0:f1": 0.0}
    assert critic_bakeoff.load_signals(world["sig"], MODEL, "critic-v1") == {}          # the frozen signals are another version
    fake_llm(monkeypatch, [ValueError("bad json")] * 3)
    s = cv2.run(world["records"], world["sig"].with_name("e2.jsonl"), MODEL, text_for=TEXT)
    assert s["processed"] == cv2.MAX_CONSECUTIVE_ERRORS and "errors in a row" in s["stopped"]
    assert all(r["reason"] == "error" for r in critic_bakeoff.load_signals(world["sig"].with_name("e2.jsonl"), MODEL, cv2.VERSION).values())
    fake_llm(monkeypatch, [llm.DailyQuotaExhausted("per day")])
    s = cv2.run(world["records"], world["sig"].with_name("e3.jsonl"), MODEL, text_for=TEXT)
    assert s["processed"] == 0 and "daily quota" in s["stopped"]


def test_report_passes_the_rule_when_v2_recovers_a_true_finding_and_blocks_the_false_one(world, monkeypatch):
    assert [f.decision.value for f in world["fs"]] == ["escalate", "auto_post", "auto_post"]       # frozen: true 1, false 1
    fake_llm(monkeypatch, ["not_defect", "defect", "defect"])                # in call order: neg f0, pos f0, pos f1
    cv2.run(world["records"], world["sig"], MODEL, text_for=TEXT)
    monkeypatch.setattr(cv2, "out_path_for", lambda m: world["sig"])
    text = "\n".join(cv2.report(world["records"], world["runs"], MODEL, world["labels"], world["cases"]))
    assert "3 of 3 have a v2 verdict" in text
    assert "frozen (critic-v1)" in text and "auto-posts true  1 false  1" in text
    assert "variant e (critic-v2)" in text and "auto-posts true  2 false  0" in text
    assert "decisions that changed: 2" in text
    assert "demo-1:positive:s0:f0  [true]  critic 0.0 -> 1.0  escalate -> auto_post" in text
    assert "demo-1:negative:s0:f0  [false]  critic 1.0 -> 0.0  auto_post -> escalate" in text
    assert "(1) false 0 <= 1: yes   (2) true 2 >= -1: yes   (3) strictly better: yes   ->  variant e PASSES on dev" in text


def test_report_fails_the_rule_when_v2_blocks_true_findings_and_keeps_the_false_one(world, monkeypatch):
    fake_llm(monkeypatch, ["defect", "not_defect", "not_defect"])            # in call order: neg f0, pos f0, pos f1
    cv2.run(world["records"], world["sig"], MODEL, text_for=TEXT)
    monkeypatch.setattr(cv2, "out_path_for", lambda m: world["sig"])
    text = "\n".join(cv2.report(world["records"], world["runs"], MODEL, world["labels"], world["cases"]))
    assert "auto-posts true  0 false  1" in text and "variant e FAILS on dev" in text


def test_report_keeps_v1_for_findings_without_a_v2_verdict(world, monkeypatch):
    monkeypatch.setattr(cv2, "out_path_for", lambda m: world["sig"])
    text = "\n".join(cv2.report(world["records"], world["runs"], MODEL, world["labels"], world["cases"]))
    assert "0 of 3 have a v2 verdict" in text and "decisions that changed: 0" in text
    assert "frozen (critic-v1)" in text and "variant e (critic-v2)" in text


def test_main_report_only_and_missing_file(world, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cv2, "out_path_for", lambda m: world["sig"])
    assert cv2.main([str(tmp_path / "none.jsonl"), str(world["runs"])]) == 1 and "no such file" in capsys.readouterr().out
    monkeypatch.setattr(cv2, "build_labels", lambda r, l, c=None: sandbox_bakeoff.build_labels(r, l, world["cases"]))
    assert cv2.main([str(world["records"]), str(world["runs"]), "--report-only", "--labels", str(world["labels"])]) == 0
    assert "CRITIC-V2 on the sandbox-verified findings" in capsys.readouterr().out
