"""Self-critique node (Phase 4 step 3): a second model tries to refute each finding.

The critic (config.MODELS["critic"], a model that is none of the reviewer, judge or repro writer) sees exactly what the
reviewer saw (annotated diff plus enclosing function) and ONE claimed defect: file, line, claim, expected failure. It
never sees the reviewer's self_confidence, severity or category, the sandbox result or any label, so its verdict is
independent of the other signals. Rules, pre-registered in docs/evaluation.md ("Self-critique"):
  self_critique_agree = 1.0   verdict "agree": no concrete rebuttal found
  self_critique_agree = 0.0   verdict "rebut" with a non-empty rebuttal
  unavailable (None)          a rebut without a rebuttal, an unparseable reply, or a failed call; never a guess
The critic's own confidence and its rebuttal text are logged on the finding (critic_confidence, critic_rebuttal) as
features and baselines only; the gate formula uses the binary verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal, Optional

from pydantic import BaseModel, field_validator

from src import llm
from src.review_input import PROMPT_HEAD
from src.state import ReviewState

PROMPT_VERSION = "critic-v1"
MIN_REBUTTAL_CHARS = 10   # a "rebut" with less than this is not a concrete rebuttal

SYSTEM = (
    "You are a skeptical senior engineer checking another reviewer's claim about a code change. You are shown the "
    "change (context and added lines carry their line number in the NEW version of the file; removed lines are "
    "marked '-'; 'context' blocks show the surrounding code) and ONE claimed defect. Look for the strongest concrete "
    "reason the claim is wrong: the reviewer misread the diff, assumed something the code does not do (check the "
    "code shown for guards, defaults and callers), or the behaviour does not actually change or break. Rebut only "
    "with a concrete reason you can point to in the code shown. Do not rebut just because a counterargument is "
    "imaginable, and do not rebut because the defect seems minor. If you cannot find a concrete rebuttal, the claim "
    "stands.\n"
    'Reply with only a JSON object like {"rebuttal": "one or two sentences", "verdict": "agree", "confidence": 0.8} '
    'where verdict is "rebut" if you found a concrete rebuttal, otherwise "agree", and confidence is your honest '
    "probability from 0 to 1 that the claimed defect is real."
)


def _as_text(v) -> str:
    """Some models return null or a list for a free-text field: keep the verdict, not the format."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return v if isinstance(v, str) else str(v)


class CriticOut(BaseModel):
    rebuttal: str = ""
    verdict: Literal["agree", "rebut"]
    confidence: Optional[float] = None

    @field_validator("rebuttal", mode="before")
    @classmethod
    def _text(cls, v):
        return _as_text(v)

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict(cls, v):
        s = v.strip().lower() if isinstance(v, str) else v
        if isinstance(s, str):
            if s.startswith("rebut"):
                return "rebut"
            if s.startswith("agree"):
                return "agree"
        return s

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v):
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None            # a garbled confidence must not cost the verdict
        if 1 < x <= 100:           # the model answered in percent
            x /= 100
        return min(1.0, max(0.0, x))


@dataclass
class Critique:
    value: Optional[float]         # self_critique_agree: 1.0, 0.0 or None
    reason: str                    # agree | rebut | empty_rebuttal
    confidence: Optional[float] = None
    rebuttal: str = ""


def build_prompt(review_text: str, finding: dict) -> str:
    head = review_text.replace(PROMPT_HEAD, "The change under review:\n\n", 1)
    expected = (finding.get("expected_failure") or "").strip() or "(none stated)"
    return (f"{head}\n\n---\nClaimed defect (reported by another reviewer of the change above):\n"
            f"  file: {finding['file']}\n"
            f"  line: {finding['line']}   (new-file line numbers, as in the listing above)\n"
            f"  claim: {finding['message']}\n"
            f"  failure the reviewer expects: {expected}\n\nIs the claim wrong? Give your verdict.")


def judge_reply(out: CriticOut) -> Critique:
    rebuttal = out.rebuttal.strip()
    if out.verdict == "agree":
        return Critique(1.0, "agree", out.confidence, rebuttal)
    if len(rebuttal) >= MIN_REBUTTAL_CHARS:
        return Critique(0.0, "rebut", out.confidence, rebuttal)
    return Critique(None, "empty_rebuttal", out.confidence, rebuttal)


def critique_finding(finding: dict, review_text: str, sample: int = 0) -> Critique:
    out = llm.call_llm("critic", build_prompt(review_text, finding), system=SYSTEM, schema=CriticOut, sample=sample)
    return judge_reply(out)


# ---------------------------------------------------------------- critic-v2 (variant e, evidence-aware)

PROMPT_VERSION_V2 = "critic-v2"
MAX_TEST_CHARS = 3500

SYSTEM_V2 = (
    "You are a skeptical senior engineer. Another reviewer claims a defect in a code change, and an automated test was written to "
    "demonstrate it. You are shown the change, the claim, the test and what happened when it ran. Decide whether the claim is a "
    "real defect that this test demonstrates. Check four things. (1) Entry point and inputs: does the test reach the code the way "
    "real callers do, with inputs they can produce? A test that calls an internal function in a state the surrounding code "
    "prevents, or invents an input the project never uses, shows nothing. (2) Oracle: does the test assert what the code is meant "
    "to do (from docstrings, comments, other call sites, the purpose of the change), or does it only restate the claim? A failed "
    "assertion that merely repeats the claim shows nothing. (3) Intent: if a comment or the shape of the change shows the old "
    "behaviour was removed or relaxed on purpose, the difference is not a defect. (4) Harm: a real failure is a defect only if it "
    "means wrong, crashing or unsafe behaviour in realistic use, not merely different behaviour.\n"
    'Reply with only a JSON object, verdict first and reason second, like {"verdict": "defect", "reason": "one to three '
    'sentences that cite the code or the test"}. Use "defect" only if the test shows a real defect, otherwise "not_defect".'
)


class CriticV2Out(BaseModel):
    verdict: Literal["defect", "not_defect"]
    reason: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict(cls, v):
        s = v.strip().lower().replace("-", "_").replace(" ", "_") if isinstance(v, str) else v
        if isinstance(s, str):
            if s.startswith("not") or s.startswith("no_") or s == "nodefect":
                return "not_defect"
            if s.startswith("defect"):
                return "defect"
        return s

    @field_validator("reason", mode="before")
    @classmethod
    def _text(cls, v):
        return _as_text(v)


def build_prompt_v2(review_text: str, finding: dict, repro_code: str, outcome: str) -> str:
    head = review_text.replace(PROMPT_HEAD, "The change under review:\n\n", 1)
    test = repro_code.strip()
    if len(test) > MAX_TEST_CHARS:
        test = test[:MAX_TEST_CHARS] + "\n# ... (test truncated)"
    expected = (finding.get("expected_failure") or "").strip() or "(none stated)"
    return (f"{head}\n\n---\nClaimed defect (reported by another reviewer of the change above):\n"
            f"  file: {finding['file']}\n"
            f"  line: {finding['line']}   (new-file line numbers, as in the listing above)\n"
            f"  claim: {finding['message']}\n"
            f"  failure the reviewer expects: {expected}\n\n"
            f"Automated test written to demonstrate it:\n```python\n{test}\n```\n\n"
            f"What happened when the test ran: {outcome}\n\n"
            "Is this a real defect that the test demonstrates? Give your verdict.")


def judge_reply_v2(out: CriticV2Out) -> Critique:
    reason = out.reason.strip()
    if out.verdict == "defect":
        return Critique(1.0, "defect", None, reason)
    if len(reason) >= MIN_REBUTTAL_CHARS:
        return Critique(0.0, "not_defect", None, reason)
    return Critique(None, "empty_reason", None, reason)


def critique_finding_v2(finding: dict, review_text: str, repro_code: str, outcome: str, sample: int = 0) -> Critique:
    prompt = build_prompt_v2(review_text, finding, repro_code, outcome)
    return judge_reply_v2(llm.call_llm("critic", prompt, system=SYSTEM_V2, schema=CriticV2Out, sample=sample))


def critic_node(state: ReviewState, provider: Callable[[ReviewState], Optional[str]]) -> dict:
    """Fills self_critique_agree, critic_confidence and critic_rebuttal. `provider` returns the reviewer's input text.

    A failed call leaves that finding unavailable (None) and is recorded in state["errors"]; an exhausted daily
    quota stops the node and leaves the remaining findings untouched. Never a 0.0 by default."""
    errors = list(state.get("errors", []))
    findings = list(state["findings"])
    try:
        text = provider(state)
    except Exception as e:  # noqa: BLE001
        text = None
        errors.append(f"critic: no review text: {type(e).__name__}: {str(e)[:150]}")
    if not text:
        if not any(e.startswith("critic:") for e in errors):
            errors.append("critic: no review text for this review")
        return {"findings": findings, "errors": errors}
    out, stopped = [], False
    for f in findings:
        if stopped:
            out.append(f)
            continue
        try:
            c = critique_finding(f.model_dump(mode="json"), text)
        except llm.DailyQuotaExhausted as e:
            errors.append(f"critic: quota exhausted at {f.id}: {str(e)[:100]}")
            stopped = True
            out.append(f)
            continue
        except Exception as e:  # noqa: BLE001  (one bad finding must not sink the review)
            errors.append(f"critic: {f.id}: {type(e).__name__}: {str(e)[:150]}")
            out.append(f)
            continue
        if c.value is None:
            errors.append(f"critic: {f.id}: {c.reason}")
        out.append(f.model_copy(update={"self_critique_agree": c.value, "critic_confidence": c.confidence,
                                        "critic_rebuttal": c.rebuttal or None}))
    return {"findings": out, "errors": errors}
