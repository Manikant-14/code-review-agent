import httpx

from src import gh_comment
from src.pr_review import MARKER

BODY = MARKER + "\n### Automated code review\n"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _comment(cid, body, kind="Bot"):
    return {"id": cid, "body": body, "user": {"type": kind}}


def test_creates_a_comment_when_there_is_none():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path))
        if req.method == "GET":
            return httpx.Response(200, json=[_comment(1, "unrelated")])
        return httpx.Response(201, json={})

    assert gh_comment.post_or_update("o/r", 7, BODY, "t", _client(handler)) == "created"
    assert seen == [("GET", "/repos/o/r/issues/7/comments"), ("POST", "/repos/o/r/issues/7/comments")]


def test_updates_its_own_earlier_comment_in_place():
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path))
        if req.method == "GET":
            return httpx.Response(200, json=[_comment(1, "x"), _comment(42, BODY + "old")])
        return httpx.Response(200, json={})

    assert gh_comment.post_or_update("o/r", 7, BODY, "t", _client(handler)) == "updated"
    assert seen[-1] == ("PATCH", "/repos/o/r/issues/comments/42")


def test_a_persons_comment_containing_the_marker_is_never_edited():
    seen = []

    def handler(req):
        seen.append(req.method)
        if req.method == "GET":
            return httpx.Response(200, json=[_comment(5, BODY, kind="User")])
        return httpx.Response(201, json={})

    assert gh_comment.post_or_update("o/r", 7, BODY, "t", _client(handler)) == "created"
    assert "PATCH" not in seen


def test_finds_its_comment_on_a_later_page():
    pages = []

    def handler(req):
        if req.method == "GET":
            page = int(req.url.params["page"])
            pages.append(page)
            items = [_comment(i, "x") for i in range(100)] if page == 1 else [_comment(900, BODY)]
            return httpx.Response(200, json=items)
        return httpx.Response(200, json={})

    assert gh_comment.post_or_update("o/r", 7, BODY, "t", _client(handler)) == "updated" and pages == [1, 2]


def test_long_reports_are_cut_below_the_github_limit():
    out = gh_comment.truncate("x" * 70000)
    assert len(out) < 65536 and out.endswith("comment)_\n")
    assert gh_comment.truncate("short") == "short"


def test_http_errors_surface_without_the_token(monkeypatch, tmp_path, capsys):
    def handler(req):
        return httpx.Response(403, json={"message": "Resource not accessible by integration"})

    monkeypatch.setenv("GITHUB_TOKEN", "super-secret-token")
    real = httpx.Client
    monkeypatch.setattr(gh_comment.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler)))
    f = tmp_path / "r.md"
    f.write_text(BODY)
    assert gh_comment.main(["--repo", "o/r", "--pr", "7", "--file", str(f)]) == 1
    err = capsys.readouterr().err
    assert "HTTP 403" in err and "super-secret-token" not in err


def test_missing_token_is_reported(monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    f = tmp_path / "r.md"
    f.write_text(BODY)
    assert gh_comment.main(["--repo", "o/r", "--pr", "7", "--file", str(f)]) == 2