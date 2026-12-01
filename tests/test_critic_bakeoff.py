import json

from benchmark import critic_bakeoff as cb
from src import critic, llm

M1, M2 = "groq:qwen/qwen3.8-27b", "gemini:gemma-4-26b-a4b-it"


def rec(fid, model, value, conf=None, version=critic.PROMPT_VERSION, reason="x"):
    return {"finding_id": fid, "model": model, "prompt_version": version, "value": value, "confidence": conf,
            "reason": reason}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_signals_filters_model_and_version_and_keeps_the_last(tmp_path):
    p = tmp_path / "s.jsonl"
    write(p, [rec("a", M1, 1.0), rec("a", M1, 0.0), rec("b", M2, 1.0), rec("c", M1, 1.0, version="old")])
    p.write_text(p.read_text() + "{broken\n")
    assert {k: v["value"] for k, v in cb.load_signals(p, M1).items()} == {"a": 0.0}


def test_score_balanced_accuracy_and_no_verdict_counts_wrong():
    is_tp = {"t1": True, "t2": True, "f1": False, "f2": False, "p": None}
    sig = {"t1": rec("t1", M1, 1.0, 0.9), "t2": rec("t2", M1, 0.0, 0.4), "f1": rec("f1", M1, 0.0, 0.2)}
    s = cb.score(sig, is_tp)
    assert s["true"] == {"n": 2, "agree": 1, "rebut": 1, "none": 0}
    assert s["false"] == {"n": 2, "agree": 0, "rebut": 1, "none": 1}      # f2 has no record
    assert s["balanced_accuracy"] == (0.5 + 0.5) / 2
    assert s["auroc_confidence"] == 1.0


def counts(t_agree, t_rebut, t_none, f_rebut, f_agree, f_none, t_n=12, f_n=6):
    return {"true": {"n": t_n, "agree": t_agree, "rebut": t_rebut, "none": t_none},
            "false": {"n": f_n, "agree": f_agree, "rebut": f_rebut, "none": f_none}, "auroc_confidence": None}


def test_rank_key_order_and_tie_breaks():
    base = counts(7, 4, 1, 5, 1, 0)
    assert cb.rank_key(M2, counts(8, 4, 0, 5, 1, 0)) < cb.rank_key(M1, base)           # accuracy first
    # same accuracy, different second-rule values: fewer true findings rebutted wins
    assert cb.rank_key(M2, counts(9, 3, 0, 4, 2, 0)) < cb.rank_key(M1, base)
    # same accuracy and same true rebutted: fewer findings without a verdict wins
    assert cb.rank_key(M1, base) < cb.rank_key(M1, counts(7, 4, 1, 5, 0, 1))
    # last: the non-gemini provider wins an otherwise equal tie
    assert cb.rank_key(M1, base) < cb.rank_key(M2, base)


def test_rank_key_exact_tie_is_not_decided_by_float_noise():
    # the first real --compare: both are exactly 17/12, but 7/12 + 5/6 and 9/12 + 4/6 differ in the last float digit
    qwen, lite = counts(7, 4, 1, 5, 1, 0), counts(9, 3, 0, 4, 2, 0)
    assert (7 / 12 + 5 / 6) / 2 != (9 / 12 + 4 / 6) / 2
    assert cb.rank_key("groq:qwen/qwen3.8-27b", qwen)[0] == cb.rank_key("gemini:gemini-3.5-flash-lite", lite)[0]
    assert cb.rank_key("gemini:gemini-3.5-flash-lite", lite) < cb.rank_key("groq:qwen/qwen3.8-27b", qwen)


def test_rank_key_without_both_classes_ranks_last():
    assert cb.rank_key(M1, counts(0, 0, 0, 0, 0, 0, t_n=0, f_n=0)) > cb.rank_key(M2, counts(1, 11, 0, 0, 6, 0))


def test_replay_resumes_stops_on_errors_and_quota(tmp_path, monkeypatch):
    runs = tmp_path / "runs.jsonl"
    findings = [{"id": f"r:positive:s0:f{i}", "file": "a.py", "line": 1, "message": "m", "expected_failure": None}
                for i in range(5)]
    runs.write_text(json.dumps({"run_id": "r:positive:s0", "case_id": "c", "kind": "positive", "sample": 0,
                                "status": "ok", "findings": findings, "created_utc": "2026-12-01T00:00:00Z"}) + "\n",
                    encoding="utf-8")
    out = tmp_path / "out.jsonl"
    calls = []

    def fake(role, prompt, **kw):
        calls.append(prompt)
        return critic.CriticOut(verdict="agree", confidence=0.7)
    monkeypatch.setattr(llm, "call_llm", fake)
    got = []
    s = cb.replay(runs, out, M1, limit=2, text_for=lambda c, k: "Review this change.\n\nX", on_record=got.append)
    assert s["processed"] == 2 and len(got) == 2
    s = cb.replay(runs, out, M1, text_for=lambda c, k: "Review this change.\n\nX")
    assert (s["processed"], s["skipped"]) == (3, 2) and len(calls) == 5

    out2 = tmp_path / "out2.jsonl"
    def boom(role, prompt, **kw):
        raise ValueError("404 model not found")
    monkeypatch.setattr(llm, "call_llm", boom)
    s = cb.replay(runs, out2, M1, text_for=lambda c, k: "t")
    assert s["processed"] == cb.MAX_CONSECUTIVE_ERRORS and "errors in a row" in s["stopped"]
    assert all(r["reason"] == "error" for r in cb.load_signals(out2, M1).values())

    def quota(role, prompt, **kw):
        raise llm.DailyQuotaExhausted("per day")
    monkeypatch.setattr(llm, "call_llm", quota)
    s = cb.replay(runs, tmp_path / "out3.jsonl", M1, text_for=lambda c, k: "t")
    assert s["processed"] == 0 and "daily quota" in s["stopped"]
