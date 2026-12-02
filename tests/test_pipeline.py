import json
import os
import time

import pytest

from src import config, critic, llm, nodes, pipeline, repro, repro_gen, sandbox as sb, static_analysis
from src.state import Finding

needs_ruff = pytest.mark.skipif(static_analysis.ruff_version() is None, reason="ruff does not run here")

DIFF = ("diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1,1 +1,2 @@\n+import os\n x = 1\n")
FILES = {"pkg/m.py": "import os\nx = 1\n"}          # ruff F401 (unused import) on the added line 1


def finding(fid, line=1, category="logic", severity="medium"):
    return Finding(id=fid, file="pkg/m.py", line=line, category=category, severity=severity,
                   message="unused import hides a failure", expected_failure="IndexError", self_confidence=0.9)


class Collect:
    def __init__(self):
        self.records = []

    def __call__(self, rec):
        self.records.append(rec)


def deps(findings, sink, **kw):
    base = dict(ingest=lambda s: {"diff": DIFF, "files": FILES}, review=lambda s: list(findings), sink=sink)
    base.update(kw)
    return pipeline.Deps(**base)


def run(d, ref="demo:positive:s0"):
    return pipeline.build_graph(d).invoke(pipeline.initial_state(ref))


@pytest.fixture
def fake_models(monkeypatch):
    """Sandbox writer: f0 verified, f1 vetoed. Critic: agrees with everything."""
    def gen(finding, review_text, tag, tree, pythonpath=(), py_minor="3.7", docker=None, max_attempts=None):
        ok = finding["id"].endswith("f0")
        return repro_gen.Generated(repro.Verdict(1.0 if ok else 0.0, "verified" if ok else "vetoed", "x"),
                                   code="def test_repro():\n    pass\n")
    monkeypatch.setattr(repro_gen, "generate_and_verify", gen)
    monkeypatch.setattr(llm, "call_llm", lambda role, prompt, **kw: critic.CriticOut(verdict="agree", confidence=0.8))


ENV = lambda s: nodes.EnvContext("img", None, "Review this change.\n\nX")      # noqa: E731
TEXT = lambda s: "Review this change.\n\nX"                                      # noqa: E731


@needs_ruff
def test_full_graph_signals_gate_and_record(fake_models):
    sink = Collect()
    final = run(deps([finding("demo:positive:s0:f0"), finding("demo:positive:s0:f1")], sink,
                     env_provider=ENV, critic_text=TEXT))
    a, b = final["findings"]
    assert (a.static_overlap, a.sandbox_verified, a.self_critique_agree) == (1.0, 1.0, 1.0)
    assert a.decision.value == "auto_post" and a.reason == "passed_gate" and a.confidence == 1.0
    assert (b.sandbox_verified, b.decision.value, b.reason) == (0.0, "escalate", "sandbox_veto")
    assert final["errors"] == []
    (rec,) = sink.records
    assert rec["run_id"] == "demo:positive:s0" and rec["schema"] == pipeline.SCHEMA
    assert rec["stages"] == ["static", "sandbox", "critic", "gate"]
    assert rec["versions"]["critic_prompt"] == critic.PROMPT_VERSION and rec["versions"]["models"]["critic"]
    assert rec["gate_config_hash"] == pipeline.config_hash(pipeline.gate_config())
    assert [f["decision"] for f in rec["findings"]] == ["auto_post", "escalate"]
    assert rec["findings"][0]["repro_code"].startswith("def test_repro")
    json.dumps(rec)                                     # the record is plain JSON


@needs_ruff
def test_optional_stages_are_left_out_and_recorded(fake_models):
    sink = Collect()
    final = run(deps([finding("demo:positive:s0:f0")], sink))
    f = final["findings"][0]
    assert f.sandbox_verified is None and f.self_critique_agree is None and f.static_overlap == 1.0
    assert sink.records[0]["stages"] == ["static", "gate"]
    assert (f.decision.value, f.reason) == ("auto_post", "passed_gate")      # static alone: 1.0 >= 0.75, non-LLM support


def test_no_diff_goes_straight_to_persist(monkeypatch):
    sink, called = Collect(), []
    d = deps([], sink, ingest=lambda s: {"diff": "", "files": {}, "errors": ["ingest: pull request not found"]},
             review=lambda s: called.append(1) or [])
    final = run(d)
    assert called == [] and final["findings"] == [] and final["errors"] == ["ingest: pull request not found"]
    assert len(sink.records) == 1 and sink.records[0]["findings"] == []


def test_ingest_failure_is_recorded_not_raised():
    sink = Collect()

    def boom(s):
        raise FileNotFoundError("repo missing")
    final = run(deps([], sink, ingest=boom))
    assert final["errors"][0].startswith("ingest: FileNotFoundError") and len(sink.records) == 1


def test_review_failure_and_quota_end_the_run_cleanly():
    for exc, text in ((ValueError("junk"), "review: ValueError: junk"),
                      (llm.DailyQuotaExhausted("per day"), "review: quota exhausted: per day")):
        sink = Collect()

        def bad(s, exc=exc):
            raise exc
        final = run(deps([], sink, review=bad))
        assert final["errors"] == [text] and final["findings"] == [] and len(sink.records) == 1


def test_no_findings_skips_the_later_stages(monkeypatch):
    sink = Collect()
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: pytest.fail("no stage should run without findings"))
    final = run(deps([], sink, env_provider=lambda s: pytest.fail("sandbox provider called"),
                     critic_text=lambda s: pytest.fail("critic provider called")))
    assert final["findings"] == [] and sink.records[0]["findings"] == []


def test_sink_failure_is_an_error_not_a_crash():
    def bad_sink(rec):
        raise OSError("disk full")
    final = run(deps([finding("demo:positive:s0:f0")], bad_sink, static=False))
    assert final["errors"] == ["persist: OSError: disk full"] and final["findings"][0].decision is not None


def test_sandbox_stage_failure_keeps_going(monkeypatch):
    sink = Collect()
    monkeypatch.setattr(llm, "call_llm", lambda role, prompt, **kw: critic.CriticOut(verdict="agree"))

    def no_docker(s):
        raise sb.SandboxError("docker is not reachable (is Docker Desktop running?)")
    final = run(deps([finding("demo:positive:s0:f0")], sink, static=False, env_provider=no_docker, critic_text=TEXT))
    f = final["findings"][0]
    assert f.sandbox_verified is None and f.self_critique_agree == 1.0
    assert final["errors"] == ["sandbox: docker is not reachable (is Docker Desktop running?)"]
    assert (f.decision.value, f.reason) == ("escalate", "no_non_llm_support")      # the critic alone never posts


def test_jsonl_sink_appends_and_load_records_keeps_the_last(tmp_path):
    path = tmp_path / "out" / "p.jsonl"
    d = deps([finding("demo:positive:s0:f0")], pipeline.append_jsonl(path), static=False)
    run(d)
    run(d)
    path.write_text(path.read_text() + "{broken\n", encoding="utf-8")
    recs = pipeline.load_records(path)
    assert len(recs) == 1 and recs[0]["run_id"] == "demo:positive:s0"
    assert len(path.read_text().splitlines()) == 3


def test_gate_config_hash_follows_the_configuration(monkeypatch):
    h = pipeline.config_hash(pipeline.gate_config())
    monkeypatch.setitem(config.SIGNAL_WEIGHTS, "static_overlap", 0.25)
    assert pipeline.config_hash(pipeline.gate_config()) != h


def record_with(findings, h=None):
    return {"schema": 1, "run_id": "r", "gate_config_hash": h or pipeline.config_hash(pipeline.gate_config()),
            "findings": [f.model_dump(mode="json") for f in findings], "errors": []}


def test_regate_reproduces_stored_decisions_and_flags_drift():
    from src import gate
    fs = gate.gate_all([finding("r:f0").model_copy(update={"sandbox_verified": 1.0, "self_critique_agree": 1.0}),
                        finding("r:f1").model_copy(update={"sandbox_verified": 0.0})])
    same = pipeline.regate(record_with(fs))
    assert same["regated"] == {"gate_config_hash": pipeline.config_hash(pipeline.gate_config()),
                               "config_changed": False, "changed": []}
    old = pipeline.regate(record_with(fs, h="000000000000"))
    assert old["regated"]["config_changed"] is True and old["regated"]["changed"] == []
    edited = record_with(fs)
    edited["findings"][0]["sandbox_verified"] = None            # edit a stored signal: the decision must follow it
    out = pipeline.regate(edited)
    assert [c["id"] for c in out["regated"]["changed"]] == ["r:f0"]
    assert out["findings"][0]["decision"] == "escalate" and out["findings"][0]["reason"] == "no_non_llm_support"


def test_summarize_counts_decisions_reasons_and_errors():
    from src import gate
    fs = gate.gate_all([finding("r:f0").model_copy(update={"sandbox_verified": 1.0, "self_critique_agree": 1.0}),
                        finding("r:f1").model_copy(update={"sandbox_verified": 0.0}), finding("r:f2")])
    rec = record_with(fs)
    rec["errors"] = ["sandbox: boom", "critic: x"]
    lines = pipeline.summarize([pipeline.regate(rec)])
    assert "findings=3" in lines[0] and "auto_post=1" in lines[0] and "escalate=2" in lines[0]
    assert "sandbox_veto=1" in lines[1] and "no_signals=1" in lines[1]
    assert lines[2] == "errors by stage: sandbox=1, critic=1"


def test_regate_cli(tmp_path, capsys):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(record_with([finding("r:f0")])) + "\n", encoding="utf-8")
    assert pipeline.main(["regate", str(path)]) == 0
    assert "decisions changed on replay" in capsys.readouterr().out
    assert pipeline.main(["regate", str(tmp_path / "missing_runs.jsonl")]) == 1
    assert "no such file" in capsys.readouterr().out
    empty = tmp_path / "empty.jsonl"
    empty.write_text("{broken\n", encoding="utf-8")
    assert pipeline.main(["regate", str(empty)]) == 1 and "no pipeline records" in capsys.readouterr().out


# ---------------------------------------------------------------- sandbox cleanup

def test_cleanup_runs_only_removes_old_run_directories(tmp_path):
    runs = tmp_path / "runs"
    old, new, odd = runs / "0123456789ab", runs / "ba9876543210", runs / "keep-me"
    for d in (old, new, odd):
        d.mkdir(parents=True)
        (d / "output.log").write_text("x" * 100, encoding="utf-8")
    t = time.time()
    for d, age_h in ((old, 48), (odd, 48), (new, 1)):
        os.utime(d, (t - age_h * 3600, t - age_h * 3600))
    (runs / "0123456789ff").write_text("a file, not a directory", encoding="utf-8")
    os.utime(runs / "0123456789ff", (t - 99 * 3600, t - 99 * 3600))
    removed, freed = sb.cleanup_runs(24, now=t, root=runs)
    assert (removed, freed) == (1, 100)
    assert not old.exists() and new.exists() and odd.exists() and (runs / "0123456789ff").exists()


def test_cleanup_runs_without_a_runs_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "SANDBOX_DIR", tmp_path / "nothing")
    assert sb.cleanup_runs() == (0, 0)
    assert sb.main(["cleanup", "1"]) == 0
