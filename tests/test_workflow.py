from pathlib import Path

WORKFLOW = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "pr-review.yml").read_text(encoding="utf-8")


def test_never_uses_pull_request_target():
    assert "pull_request_target" not in WORKFLOW.replace("Do not switch this workflow to pull_request_target", "")
    assert "pull_request:" in WORKFLOW


def test_forks_and_drafts_are_skipped_before_any_secret_is_used():
    assert "github.event.pull_request.head.repo.full_name == github.repository" in WORKFLOW
    assert "!github.event.pull_request.draft" in WORKFLOW
    assert WORKFLOW.index("head.repo.full_name") < WORKFLOW.index("secrets.GROQ_API_KEY")


def test_token_is_least_privilege_and_not_left_in_the_checkout():
    assert "contents: read" in WORKFLOW and "pull-requests: write" in WORKFLOW
    assert "write-all" not in WORKFLOW and "contents: write" not in WORKFLOW
    assert "persist-credentials: false" in WORKFLOW


def test_untrusted_pull_request_text_is_never_interpolated_into_a_shell():
    for risky in ("pull_request.title", "pull_request.body", "head.ref", "head_ref", "comment.body"):
        assert risky not in WORKFLOW


def test_the_review_has_a_budget_a_timeout_and_cancels_superseded_runs():
    assert "--quota-limit" in WORKFLOW and "timeout-minutes" in WORKFLOW and "cancel-in-progress: true" in WORKFLOW


def test_secrets_are_only_passed_as_step_environment_variables():
    assert "secrets.GROQ_API_KEY" in WORKFLOW and "secrets.GEMINI_API_KEY" in WORKFLOW
    assert "echo" not in WORKFLOW