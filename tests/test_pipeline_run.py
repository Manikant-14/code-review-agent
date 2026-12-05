import json

import pytest

from benchmark import judge, labeling, pipeline_run as pr
from src import critic, llm, nodes, pipeline, review_input, sandbox, static_analysis
from src.state import Finding

needs_ruff = pytest.mark.skipif(static_analysis.ruff_version() is None, reason="ruff does not run here")

DIFF = ("diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1,1 +1,2 @@\n+import os\n x = 1\n")
SOURCE = "import os\nx = 1\n"                     # ruff F401 on the added line 1


def finding(fid, **kw):
    base = dict(id=fid, file="pkg/m.py", line=1, category="logic", severity="medium", message="m",
                expected_failure="IndexError", self_confidence=0.9)
    base.update(kw)
    return base


def saved_run(case, kind, findings, status="ok"):
    return {"run_id": f"{case}:{kind}:s0", "case_id": case, "kind": kind, "sample": 0, "status": status,
            "error": None, "model": "m", "temperature": 0.2, "prompt_version": "v1", "created_utc": "2026-11-21T00:00:00Z",
            "findings": findings}


@pytest.fixture
def world(tmp_path):
    cases = tmp_path / "cases"
    d = cases / "demo-1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({
        "case_id": "demo-1", "project": "demo", "split": "dev", "buggy_commit": "bbbb", "fixed_commit": "ffff",
        "bug_locations": [{"file": "pkg/m.py", "start": 1, "end": 1}]}), encoding="utf-8")
    for kind in ("positive", "negative"):
        (d / f"{kind}.diff").write_text(DIFF, encoding="utf-8")
    runs = tmp_path / "runs.jsonl"
    recs = [saved_run("demo-1", "positive", [finding("demo-1:positive:s0:f0"), finding("demo-1:positive:s0:f1", line=40)]),
            saved_run("demo-1", "negative", [finding("demo-1:negative:s0:f0", line=40)])]
    runs.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    cached = {"sandbox": {"demo-1:positive:s0:f0": {"value": 1.0, "reason": "verified", "detail": "ok", "repro_code": "def test_x(): pass"},
                          "demo-1:positive:s0:f1": {"value": 0.0, "reason": "vetoed", "detail": "x", "repro_code": "y"},
                          "demo-1:negative:s0:f0": {"value": None, "reason": "no_repro", "detail": "", "repro_code": ""}},
              "critic": {"demo-1:positive:s0:f0": {"value": 1.0, "reason": "agree", "confidence": 0.8, "rebuttal": ""},
                         "demo-1:positive:s0:f1": {"value": 0.0, "reason": "rebut", "confidence": 0.2, "rebuttal": "guard on line 2"},
                         "demo-1:negative:s0:f0": {"value": 1.0, "reason": "agree", "confidence": 0.5, "rebuttal": ""}}}
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"status": "ok", "prompt_version": judge.JUDGE_PROMPT_VERSION,
                                  "finding_id": "demo-1:positive:s0:f0", "verdict": "yes"}) + "\n", encoding="utf-8")
    return {"cases": cases, "runs": runs, "out": tmp_path / "pipe" / "out.jsonl", "cached": cached, "labels": labels,
            "show": lambda project, commit, path: SOURCE}


def go(w, **kw):
    args = dict(mode="cached", cases_dir=w["cases"], show=w["show"], cached=w["cached"])
    args.update(kw)
    return pr.replay(w["runs"], w["out"], **args)


def test_stored_findings_clear_every_signal_and_gate_field():
    f = finding("a", static_overlap=1.0, sandbox_verified=1.0, self_critique_agree=0.0, critic_confidence=0.3,
                critic_rebuttal="x", repro_code="c", sandbox_log="l", confidence=0.9, decision="auto_post", reason="r",
                effective_severity="high")
    (g,) = pr.stored_findings({"findings": [f]})
    assert g.self_confidence == 0.9 and g.expected_failure == "IndexError"
    for k in pr.RESET:
        assert getattr(g, k) is None, k


@needs_ruff
def test_cached_replay_records_signals_gate_and_harness_fields(world):
    seen = []
    s = go(world, on_run=seen.append)
    assert (s["processed"], s["ok"], s["stopped"]) == (2, 2, None)
    recs = {r["run_id"]: r for r in pipeline.load_records(world["out"])}
    pos = recs["demo-1:positive:s0"]
    assert (pos["case_id"], pos["kind"], pos["sample"], pos["status"], pos["mode"]) == ("demo-1", "positive", 0, "ok", "cached")
    assert pos["stages"] == ["static", "sandbox", "critic", "gate"] and pos["reviewer_run"]["prompt_version"] == "v1"
    a, b = pos["findings"]
    assert (a["static_overlap"], a["sandbox_verified"], a["self_critique_agree"]) == (1.0, 1.0, 1.0)
    assert a["decision"] == "auto_post" and a["repro_code"] == "def test_x(): pass" and a["sandbox_log"] == "verified: ok"
    assert (b["decision"], b["reason"]) == ("escalate", "sandbox_veto") and b["critic_rebuttal"] == "guard on line 2"
    assert recs["demo-1:negative:s0"]["findings"][0]["decision"] == "escalate"
    # the evaluation harness reads the file as it is
    runs, findings, skipped = labeling.build_dataset(labeling.load_latest_records(world["out"]),
                                                     labeling.load_cases(world["cases"]), {"demo-1:positive:s0:f0": "yes"},
                                                     score_key="confidence")
    assert len(runs) == 2 and skipped == [] and {f.id: f.decision for f in findings}["demo-1:positive:s0:f0"] == "auto_post"
    assert [f.score for f in findings if f.id.endswith("f0") and "positive" in f.id] == [a["confidence"]]


@needs_ruff
def test_resume_redo_limit_and_only(world):
    assert go(world, limit=1)["processed"] == 1
    s = go(world)
    assert (s["processed"], s["skipped"]) == (1, 1)
    assert len(world["out"].read_text().splitlines()) == 2
    s = go(world, redo=True, only=["demo-1:negative:s0"])
    assert s["processed"] == 1 and len(world["out"].read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="not an ok run"):
        go(world, only=["nope:positive:s0"])
    with pytest.raises(ValueError, match="mode must be"):
        go(world, mode="warm")


def test_failed_reviewer_runs_are_not_replayed(world):
    recs = [saved_run("demo-1", "positive", [], status="error"), saved_run("demo-1", "negative", [finding("x")])]
    world["runs"].write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    s = go(world, show=lambda *a: SOURCE)
    assert s["processed"] == 1 and [r["run_id"] for r in pipeline.load_records(world["out"])] == ["demo-1:negative:s0"]


def test_ingest_failure_makes_an_error_run_and_the_replay_goes_on(world, tmp_path):
    s = go(world, cases_dir=tmp_path / "no-cases")
    assert (s["processed"], s["error"], s["ok"], s["stopped"]) == (2, 2, 0, None)
    rec = pipeline.load_records(world["out"])[0]
    assert rec["status"] == "error" and rec["error"].startswith("ingest: FileNotFoundError")


def test_live_mode_stops_at_the_first_incomplete_run(world, monkeypatch):
    def no_docker(case_id):
        raise sandbox.SandboxError("docker is not reachable (is Docker Desktop running?): x")
    monkeypatch.setattr(sandbox, "read_env_spec", no_docker)
    monkeypatch.setattr(review_input, "git_show", lambda *a, **k: None)
    monkeypatch.setattr(llm, "call_llm", lambda role, prompt, **kw: critic.CriticOut(verdict="agree"))
    s = go(world, mode="live", cached=None)
    assert (s["processed"], s["incomplete"], s["ok"]) == (1, 1, 0) and "docker is not reachable" in s["stopped"]
    (rec,) = pipeline.load_records(world["out"])
    assert rec["status"] == "incomplete" and rec["mode"] == "live" and rec["stages"] == ["static", "sandbox", "critic", "gate"]
    # an incomplete run is retried on the next replay, not skipped
    assert go(world, mode="live", cached=None)["processed"] == 1


def test_live_mode_builds_the_environment_once_per_run(monkeypatch, tmp_path):
    calls = []
    spec = type("Spec", (), {"pythonpath": ["lib"], "python_minor": "3.7"})()
    monkeypatch.setattr(sandbox, "read_env_spec", lambda c: calls.append("spec") or spec)
    monkeypatch.setattr(sandbox, "ensure_image", lambda s, d=None: calls.append("image") or ("img:1", []))
    monkeypatch.setattr(sandbox, "extract_tree", lambda repo, commit, dest: calls.append((commit, dest.name)) or dest)
    monkeypatch.setattr(review_input, "build_review_input",
                        lambda c, k, cases_dir=None: type("RI", (), {"text": f"text {c} {k}"})())
    cases = tmp_path / "cases"
    (cases / "demo-1").mkdir(parents=True)
    (cases / "demo-1" / "meta.json").write_text(json.dumps({"project": "demo", "buggy_commit": "bbbb",
                                                            "fixed_commit": "ffff"}), encoding="utf-8")
    saved = {"case_id": "demo-1", "kind": "negative"}
    p = pr.env_provider_for(saved, cases)
    c1, c2 = p({}), p({})
    assert c1 is c2 and isinstance(c1, nodes.EnvContext)
    assert (c1.tag, c1.review_text, c1.pythonpath, c1.py_minor) == ("img:1", "text demo-1 negative", ("lib",), "3.7")
    assert calls == ["spec", "image", ("ffff", "demo-1-negative-reviewed")]      # negative run: the fixed commit
    t = pr.text_provider_for(saved, cases)
    assert t({}) == t({}) == "text demo-1 negative"


def test_cached_nodes_apply_missing_and_error_rules():
    state = {"findings": [Finding(**finding("a")), Finding(**finding("b")), Finding(**finding("c"))], "errors": []}
    out = pr.cached_sandbox_node({"a": {"value": 1.0, "reason": "verified", "detail": None, "repro_code": ""},
                                  "b": {"value": None, "reason": "error"}})(state)
    a, b, c = out["findings"]
    assert (a.sandbox_verified, a.sandbox_log, a.repro_code) == (1.0, "verified: ", None)
    assert b.sandbox_verified is None and c.sandbox_verified is None
    assert out["errors"] == ["sandbox: no cached signal for b", "sandbox: no cached signal for c"]
    out = pr.cached_critic_node({"a": {"value": 0.0, "reason": "rebut", "confidence": 0.1, "rebuttal": "no"},
                                 "b": {"value": None, "reason": "empty_rebuttal", "confidence": None, "rebuttal": ""}})(state)
    a, b, c = out["findings"]
    assert (a.self_critique_agree, a.critic_confidence, a.critic_rebuttal) == (0.0, 0.1, "no")
    assert b.self_critique_agree is None and c.self_critique_agree is None
    assert out["errors"] == ["critic: b: empty_rebuttal", "critic: no cached signal for c"]


@needs_ruff
def test_report_counts_labels_decisions_and_signal_rates(world):
    go(world)
    lines = "\n".join(pr.report(world["out"], world["runs"], world["labels"], world["cases"]))
    assert "runs ok 2, error 0, incomplete 0; labeled findings 3" in lines
    import re
    assert re.search(r"^true\s+1\s+1\s+0$", lines, re.M) and re.search(r"^false\s+2\s+0\s+2$", lines, re.M)
    assert "sandbox_verified = 1.0 on false findings: 0 of 2" in lines
    assert "sandbox_verified = 0.0 on true findings:  0 of 1" in lines
    assert "critic veto cost: of 1 true findings verified by the sandbox, the critic rebutted 0" in lines
    assert "python -m benchmark.evaluate" in lines and "--policy decisions --score-key confidence" in lines


def test_report_with_only_failed_runs_has_nothing_to_report(world, tmp_path):
    out = tmp_path / "bad.jsonl"
    out.write_text(json.dumps({"schema": 1, "run_id": "demo-1:positive:s0", "status": "error", "findings": [],
                               "errors": ["ingest: boom"]}) + "\n", encoding="utf-8")
    assert pr.report(out, world["runs"], world["labels"], world["cases"]) == [
        "bad.jsonl: runs ok 0, error 1, incomplete 0; labeled findings 0", "no labeled findings to report"]


@needs_ruff
def test_main_cached_report_and_errors(world, capsys):
    out = str(world["out"])
    assert pr.main([str(world["runs"]), "--out", out, "--labels", str(world["labels"]), "--report-only"]) == 1
    assert "no output file" in capsys.readouterr().out
    go(world)
    assert pr.main([str(world["runs"]), "--out", out, "--labels", str(world["labels"]), "--report-only"]) == 0
    assert "labeled findings" in capsys.readouterr().out
    assert pr.main([str(world["runs"]), "--out", out, "--only", "nope:positive:s0"]) == 2
    assert "error: not an ok run" in capsys.readouterr().out


def dev_like_out(world, tmp_path):
    """Three labeled findings with chosen signals, decided by the real gate: f0 true (sandbox 1.0, critic rebuts),
    f1 false in a positive run (sandbox 1.0, critic agrees: auto-posted), negative f0 false (no sandbox result)."""
    from src import gate
    def mk(fid, **kw):
        return Finding(**finding(fid), **kw)
    fs = gate.gate_all([
        mk("demo-1:positive:s0:f0", sandbox_verified=1.0, self_critique_agree=0.0, critic_confidence=0.2,
           critic_rebuttal="the guard on line 2 covers it", sandbox_log="matched: ok", repro_code="def test_a():\n    pass\n"),
        mk("demo-1:positive:s0:f1", sandbox_verified=1.0, self_critique_agree=1.0, critic_confidence=0.9,
           sandbox_log="matched: ok", repro_code="\n".join(f"line{i}" for i in range(30)) + "\n"),
        mk("demo-1:negative:s0:f0", sandbox_verified=None, self_critique_agree=1.0, critic_confidence=0.5,
           sandbox_log="line_not_covered: never reached")])
    rows = [f.model_dump(mode="json") for f in fs]
    out = tmp_path / "dev_like.jsonl"
    recs = [{"schema": 1, "run_id": "demo-1:positive:s0", "status": "ok", "findings": rows[:2], "errors": ["sandbox: boom"]},
            {"schema": 1, "run_id": "demo-1:negative:s0", "status": "ok", "findings": rows[2:], "errors": []}]
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return out, fs


def test_report_adds_support_rate_outcomes_and_the_critic_counterfactual(world, tmp_path):
    out, fs = dev_like_out(world, tmp_path)
    assert [f.decision.value for f in fs] == ["escalate", "auto_post", "escalate"]
    text = "\n".join(pr.report(out, world["runs"], world["labels"], world["cases"]))
    assert "support rate (a non-LLM signal): 2 of 3   (true 1 of 1, false 1 of 2)" in text
    assert "false findings: 1 in negative runs (false by rule), 1 in positive runs (judge said no, or the location missed)" in text
    assert "sandbox outcome, true findings: matched=1" in text
    assert "sandbox outcome, false findings: matched=1, line_not_covered=1" in text or \
        "sandbox outcome, false findings: line_not_covered=1, matched=1" in text
    # the real gate without the critic would also post the true finding that the critic rebutted
    assert "auto-posts true 1, false 1 (precision 0.50); with it: true 0, false 1 (precision 0.00)" in text
    assert "errors by stage: sandbox=1" in text


def test_inspect_prints_the_findings_behind_a_number(world, tmp_path, capsys, monkeypatch):
    out, _ = dev_like_out(world, tmp_path)
    args = [str(world["runs"]), "--out", str(out), "--labels", str(world["labels"])]
    lines = pr.inspect_lines(out, world["runs"], "false-verified", world["labels"], world["cases"], code_lines=25)
    text = "\n".join(lines)
    assert lines[0] == "false-verified: 1 findings"
    assert "=== demo-1:positive:s0:f1  [false finding, positive run]  auto_post / passed_gate" in text
    assert "claim: m" in text and "expected failure: IndexError" in text and "sandbox: 1.0  matched: ok" in text
    assert "line24" in text and "line25" not in text and "... (5 more lines)" in text      # repro truncated at 25 lines
    rebut = "\n".join(pr.inspect_lines(out, world["runs"], "critic-rebutted-true", world["labels"], world["cases"]))
    assert "critic-rebutted-true: 1 findings" in rebut and "the guard on line 2 covers it" in rebut
    assert pr.inspect_lines(out, world["runs"], "true-vetoed", world["labels"], world["cases"])[0] == "true-vetoed: 0 findings"
    assert pr.inspect_lines(out, world["runs"], "false-autoposted", world["labels"], world["cases"])[0] == "false-autoposted: 1 findings"
    from benchmark import sandbox_bakeoff
    monkeypatch.setattr(pr, "build_labels", lambda r, l, c=None: sandbox_bakeoff.build_labels(r, l, world["cases"]))
    assert pr.main([*args, "--inspect", "false-verified"]) == 0
    assert "false-verified: 1 findings" in capsys.readouterr().out
    assert pr.main([str(world["runs"]), "--out", str(tmp_path / "none.jsonl"), "--inspect", "false-verified"]) == 1
    assert "no output file" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pr.main([*args, "--inspect", "nonsense"])
