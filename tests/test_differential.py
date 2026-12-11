from benchmark import differential as d
from src import sandbox


def res(status, outcomes=("passed",)):
    return sandbox.SandboxResult(status, 0, 0.1, result={"tests": [{"outcome": o} for o in outcomes]})


def record():
    f = {"id": "x-1:positive:s0:f0", "file": "a.py", "line": 1, "category": "logic", "severity": "low",
         "message": "m", "sandbox_verified": 1.0, "self_critique_agree": 1.0, "repro_code": "def test_a(): pass"}
    return {"case_id": "x-1", "kind": "positive", "findings": [f]}


def run_with(base):
    return d.apply_oracle([record()], run=lambda *a: (base, res("fail")), log=lambda s: None)[0]["findings"][0]


def test_base_pass_keeps_verification():
    f = run_with(res("pass"))
    assert f["sandbox_verified"] == 1.0 and f["decision"] == "auto_post"


def test_base_failure_or_skip_demotes():
    for base in (res("fail", ("failed",)), res("error", ()), res("pass", ("skipped",))):
        f = run_with(base)
        assert f["sandbox_verified"] is None and f["decision"] == "escalate"


def test_base_and_head_commits():
    meta = {"buggy_commit": "b", "fixed_commit": "f"}
    assert d.commits(meta, "positive") == ("f", "b")
    assert d.commits(meta, "negative") == ("b", "f")


def test_adoption_rule():
    assert d.adopted((17, 4), (17, 3))
    assert not d.adopted((17, 4), (14, 0))
    assert not d.adopted((17, 4), (17, 4))
    assert not d.adopted((17, 4), (19, 5))
