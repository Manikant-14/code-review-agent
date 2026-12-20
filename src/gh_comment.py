"""Post or update the PR review comment (deployment step 4b).

  python -m src.gh_comment --repo owner/name --pr 12 --file report.md      (env GITHUB_TOKEN)

One comment per pull request: an existing comment that carries the report marker AND was written by a bot is updated in
place, anything else (including a comment by a person that happens to contain the marker) is left alone and a new
comment is created.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import httpx

from src.pr_review import MARKER

API = "https://api.github.com"
MAX_BODY = 60000            # GitHub's limit is 65536 characters


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def truncate(body: str, limit: int = MAX_BODY) -> str:
    if len(body) <= limit:
        return body
    return body[:limit - 120].rstrip() + "\n\n_(the report was cut because it is too long for a comment)_\n"


def find_comment(client: httpx.Client, repo: str, pr: int, marker: str = MARKER) -> Optional[int]:
    for page in range(1, 11):
        r = client.get(f"{API}/repos/{repo}/issues/{pr}/comments", params={"per_page": 100, "page": page})
        r.raise_for_status()
        items = r.json()
        for c in items:
            if marker in (c.get("body") or "") and (c.get("user") or {}).get("type") == "Bot":
                return c["id"]
        if len(items) < 100:
            return None
    return None


def post_or_update(repo: str, pr: int, body: str, token: str, client: Optional[httpx.Client] = None) -> str:
    own = client is None
    client = client or httpx.Client(headers=_headers(token), timeout=20)
    try:
        body = truncate(body)
        cid = find_comment(client, repo, pr)
        if cid is not None:
            client.patch(f"{API}/repos/{repo}/issues/comments/{cid}", json={"body": body}).raise_for_status()
            return "updated"
        client.post(f"{API}/repos/{repo}/issues/{pr}/comments", json={"body": body}).raise_for_status()
        return "created"
    finally:
        if own:
            client.close()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", required=True, type=int)
    ap.add_argument("--file", required=True)
    a = ap.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("GITHUB_TOKEN is not set", file=sys.stderr)
        return 2
    try:
        what = post_or_update(a.repo, a.pr, Path(a.file).read_text(encoding="utf-8"), token)
    except httpx.HTTPStatusError as e:
        print(f"GitHub refused the request: HTTP {e.response.status_code}", file=sys.stderr)
        return 1
    except httpx.HTTPError as e:
        print(f"could not reach GitHub: {type(e).__name__}", file=sys.stderr)
        return 1
    print(f"comment {what} on {a.repo}#{a.pr}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))