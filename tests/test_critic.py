import pytest

from src import critic, llm
from src.state import Finding

REVIEW = "Review this change.\n\n=== pkg/m.py\n@@ new lines 1-3 @@\n    3+|     return parts[1]\n"
FINDING = {"file": "pkg/m.py", "line": 3, "message": "IndexError when there is no comma", "expected_failure": "IndexError"}


def finding(i="r:positive:s0:f0", **kw):
    base = dict(id=i, file="pkg/m.py", line=3, category="logic", severity="high", message="IndexError when no comma",
                expected_failure="IndexError", self_confidence=0.93)
    base.update(kw)
    return Finding(**base)


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, role, prompt, *, system=None, schema=None, sample=0, use_cache=True):
        assert role == "critic" and schema is critic.CriticOut and system == critic.SYSTEM
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def out(verdict="agree", rebuttal="", confidence=None):
    return critic.CriticOut(verdict=verdict, rebuttal=rebuttal, confidence=confidence)


# ---- prompt

def test_prompt_has_the_claim_and_nothing_the_other_signals_know():
    p = critic.build_prompt(REVIEW, {**FINDING, "self_confidence": 0.91, "severity": "high", "category": "logic"})
    assert "IndexError when there is no comma" in p and "pkg/m.py" in p and "line: 3" in p
    assert "The change under review:" in p and "Review this change." not in p
    for leaked in ("0.91", "severity", "category", "self_confidence", "sandbox"):
        assert leaked not in p


def test_prompt_without_expected_failure():
    assert "(none stated)" in critic.build_prompt(REVIEW, {**FINDING, "expected_failure": None})


# ---- parsing

def test_verdict_normalised():
    assert critic.CriticOut(verdict=" Rebut ", rebuttal="x").verdict == "rebut"
    assert critic.CriticOut(verdict="Agree.").verdict == "agree"
    with pytest.raises(Exception):
        critic.CriticOut(verdict="maybe")


def test_confidence_percent_clamped_and_garbage_dropped():
    assert critic.CriticOut(verdict="agree", confidence=85).confidence == 0.85
    assert critic.CriticOut(verdict="agree", confidence=7.5 * 100).confidence == 1.0
    assert critic.CriticOut(verdict="agree", confidence="high").confidence is None
    assert critic.CriticOut(verdict="agree").confidence is None


def test_rebuttal_list_or_null_kept_as_text():
    assert critic.CriticOut(verdict="rebut", rebuttal=["a", "b"]).rebuttal == "a b"
    assert critic.CriticOut(verdict="agree", rebuttal=None).rebuttal == ""


# ---- verdict rules

def test_agree_is_one_even_with_a_rebuttal_text():
    c = critic.judge_reply(out("agree", "could not find one", 0.9))
    assert (c.value, c.reason, c.confidence) == (1.0, "agree", 0.9)


def test_concrete_rebuttal_is_zero():
    c = critic.judge_reply(out("rebut", "line 2 already checks for a comma", 0.2))
    assert (c.value, c.reason) == (0.0, "rebut") and c.rebuttal.startswith("line 2")


def test_rebut_without_a_rebuttal_is_unavailable_not_zero():
    for text in ("", "   ", "no"):
        c = critic.judge_reply(out("rebut", text))
        assert c.value is None and c.reason == "empty_rebuttal"


# ---- node

def run_node(monkeypatch, replies, findings, provider=lambda s: REVIEW):
    fake = FakeLLM(replies)
    monkeypatch.setattr(llm, "call_llm", fake)
    state = {"pr_ref": "x", "diff": "", "files": {}, "static_issues": [], "findings": findings, "errors": []}
    return critic.critic_node(state, provider), fake


def test_node_fills_the_three_fields(monkeypatch):
    res, fake = run_node(monkeypatch, [out("agree", "", 0.8), out("rebut", "the guard on line 2 covers it", 0.1)],
                         [finding("a"), finding("b")])
    a, b = res["findings"]
    assert (a.self_critique_agree, a.critic_confidence, a.critic_rebuttal) == (1.0, 0.8, None)
    assert (b.self_critique_agree, b.critic_confidence) == (0.0, 0.1) and "guard" in b.critic_rebuttal
    assert res["errors"] == [] and len(fake.prompts) == 2
    assert a.self_confidence == 0.93          # reviewer fields untouched


def test_node_error_leaves_one_finding_unavailable_and_continues(monkeypatch):
    res, _ = run_node(monkeypatch, [ValueError("bad json"), out("agree")], [finding("a"), finding("b")])
    a, b = res["findings"]
    assert a.self_critique_agree is None and b.self_critique_agree == 1.0
    assert res["errors"] == ["critic: a: ValueError: bad json"]


def test_node_quota_stops_and_leaves_the_rest(monkeypatch):
    res, fake = run_node(monkeypatch, [out("agree"), llm.DailyQuotaExhausted("per day"), out("agree")],
                         [finding("a"), finding("b"), finding("c")])
    assert [f.self_critique_agree for f in res["findings"]] == [1.0, None, None]
    assert len(fake.prompts) == 2 and res["errors"][0].startswith("critic: quota exhausted at b")


def test_node_empty_rebuttal_is_logged(monkeypatch):
    res, _ = run_node(monkeypatch, [out("rebut", "")], [finding("a")])
    assert res["findings"][0].self_critique_agree is None and "critic: a: empty_rebuttal" in res["errors"]


def test_node_without_review_text_makes_no_call(monkeypatch):
    res, fake = run_node(monkeypatch, [], [finding("a")], provider=lambda s: None)
    assert fake.prompts == [] and res["findings"][0].self_critique_agree is None
    assert res["errors"] == ["critic: no review text for this review"]


def test_node_provider_failure_is_an_error_not_a_crash(monkeypatch):
    def boom(s):
        raise FileNotFoundError("repo missing")
    res, fake = run_node(monkeypatch, [], [finding("a")], provider=boom)
    assert fake.prompts == [] and res["errors"][0].startswith("critic: no review text: FileNotFoundError")
