import pytest

from src import review, static_analysis
from src.config import Category, Severity
from src.review_input import build_from_diff
from src.state import Decision, Finding

OLD = "def f(x):\n    return x + 1\n"
NEW = "import os\n\n\ndef f(x):\n    return x + 2\n"


def _finding(line, severity=Severity.LOW, fid="live:f0"):
    return Finding(id=fid, file="snippet.py", line=line, category=Category.LOGIC, severity=severity,
                   message="m", expected_failure=None, self_confidence=0.9)


def test_make_diff_modified_added_deleted_and_identical():
    d = review.make_diff({"a.py": OLD, "gone.py": "x = 1\n", "same.py": "y = 2\n"},
                         {"a.py": NEW, "new.py": "z = 3\n", "same.py": "y = 2\n"})
    assert "--- a/a.py\n+++ b/a.py" in d
    assert "--- /dev/null\n+++ b/new.py" in d
    assert "--- a/gone.py\n+++ /dev/null" in d
    assert "same.py" not in d
    assert review.make_diff({"a.py": OLD}, {"a.py": OLD}) == ""


def test_diff_feeds_the_frozen_review_input_builder():
    old, new = review.normalize_files(OLD), review.normalize_files(NEW)
    ri = build_from_diff(review.make_diff(old, new), new.get, True)
    assert ri.with_context and "snippet.py" in ri.text and "+| import os" in ri.text and not ri.over_budget


def test_line_endings_and_bom_are_normalized():
    assert review.normalize_files("\ufeffa = 1\r\nb = 2")["snippet.py"] == "a = 1\nb = 2\n"
    assert review.make_diff(review.normalize_files({"s.py": "a = 1\r\n"}), review.normalize_files({"s.py": "a = 1\n"})) == ""


@pytest.mark.parametrize("path", ["../x.py", "/etc/p.py", "C:\\a\\..\\b.py", "notes.txt", "", "a/../../b.py"])
def test_bad_paths_are_refused(path):
    with pytest.raises(review.ReviewRequestError):
        review.normalize_files({path: "x = 1\n"})


def test_limits_are_refused_before_any_model_call():
    def boom(state):
        raise AssertionError("the reviewer must not be called")
    with pytest.raises(review.ReviewRequestError):
        review.review_change(None, "x" * (review.MAX_FILE_CHARS + 1), review_fn=boom)
    with pytest.raises(review.ReviewRequestError):
        review.review_change({}, {f"f{i}.py": "x = 1\n" for i in range(review.MAX_FILES + 1)}, review_fn=boom)


def test_too_large_a_diff_is_refused():
    big = "".join(f"value_{i} = {i}\n" for i in range(2500))
    with pytest.raises(review.ReviewRequestError, match="too large"):
        review.review_change(None, big, review_fn=lambda s: [])


def test_no_changes_returns_an_empty_result_without_a_review():
    def boom(state):
        raise AssertionError("the reviewer must not be called")
    res = review.review_change(OLD, OLD, review_fn=boom)
    assert res.skipped and res.findings == []


def test_end_to_end_with_a_fake_reviewer_and_no_model_calls():
    got = []
    res = review.review_change(OLD, NEW, review_fn=lambda s: [_finding(5), _finding(2, fid="live:f1")],
                               use_critic=False, static=False, sink=got.append, run_id="t1")
    assert res.run_id == "t1" and res.stages == ["gate"] and len(res.findings) == 2
    # no signal at all: the frozen gate escalates, with no score
    assert all(f.decision == Decision.ESCALATE and f.reason.startswith("no_signals") for f in res.findings)
    assert res.escalated == res.findings and res.auto_posted == []
    assert got and got[0]["run_id"] == "t1" and "diff" not in got[0] and "x + 2" not in str(got[0])


@pytest.mark.skipif(static_analysis.ruff_version() is None, reason="ruff not available")
def test_static_signal_reaches_the_gate():
    res = review.review_change(OLD, NEW, review_fn=lambda s: [_finding(1)], use_critic=False)
    f = res.findings[0]
    assert res.stages == ["static", "gate"] and f.static_overlap == 1.0  # F401 unused import on the added line 1
    assert f.confidence == 1.0 and f.decision == Decision.AUTO_POST


def test_reviewer_failure_is_an_error_not_a_crash():
    def broken(state):
        raise RuntimeError("provider down")
    res = review.review_change(OLD, NEW, review_fn=broken, use_critic=False, static=False)
    assert res.findings == [] and any(e.startswith("review:") for e in res.errors)