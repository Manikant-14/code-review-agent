"""PR review (deployment step 4a): review the Python changes of a pull request with the shared core, as Markdown.

  python -m src.pr_review --base <sha> --head <sha> [--repo .] [--sandbox] [--no-critic] [--include-tests] [--out report.md]

Reads the changed .py files from git (merge-base of base and head -> head, the same diff a pull request shows), runs
review_change() once over them and renders a report. Test files, deleted files, files over the limits and anything that
is not valid UTF-8 are skipped and listed in the report, so nobody is told a file was reviewed when it was not.
With --sandbox, repro tests of the findings run in the hardened sandbox against the WHOLE repository at `head`
(so imports between the repository's own modules work); third-party packages are not installed, so findings in code
that needs them stay at "needs your check".

Posting the report as a PR comment is step 4b (the GitHub Action); this module only produces the text.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from src import config, jobs, nodes, review, sandbox

MARKER = "<!-- code-review-agent -->"          # lets the Action find and update its own comment
SITE_URL = "https://code-review-agent-14.streamlit.app"
MAX_TREE_BYTES = 30 * 1024 * 1024


@dataclass
class PRChange:
    old: dict[str, str] = field(default_factory=dict)       # path -> source at the merge base (absent for new files)
    new: dict[str, str] = field(default_factory=dict)       # path -> source at head
    skipped: list[tuple[str, str]] = field(default_factory=list)   # (path, reason)

    @property
    def reviewed(self) -> list[str]:
        return sorted(self.new)


def _git(repo, *args: str, check: bool = True) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=false", "-c", "core.autocrlf=false",
                        "-c", "core.eol=lf", *args], capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout if r.returncode == 0 else b""


def is_test_file(path: str) -> bool:
    p = PurePosixPath(path)
    return (p.parts[0] in ("tests", "test") if p.parts else False) or p.name.startswith("test_") \
        or p.name.endswith("_test.py") or p.name == "conftest.py"


def _show(repo, rev: str, path: str) -> Optional[str]:
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "show", f"{rev}:{path}"], capture_output=True)
    if r.returncode != 0:
        return None
    try:
        return r.stdout.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("not valid UTF-8")


def collect_changes(repo, base: str, head: str, include_tests: bool = False,
                    max_files: int = review.MAX_FILES) -> PRChange:
    mb = _git(repo, "merge-base", base, head, check=False).decode().strip() or base
    status = _git(repo, "diff", "--name-status", "--no-renames", "-z", mb, head, "--", "*.py").decode("utf-8").split("\0")
    entries = [(status[i], status[i + 1]) for i in range(0, len(status) - 1, 2)]
    churn: dict[str, int] = {}
    nums = _git(repo, "diff", "--numstat", "--no-renames", "-z", mb, head, "--", "*.py").decode("utf-8").split("\0")
    for rec in nums:
        parts = rec.split("\t")
        if len(parts) == 3:
            churn[parts[2]] = (int(parts[0]) if parts[0].isdigit() else 0) + (int(parts[1]) if parts[1].isdigit() else 0)
    ch = PRChange()
    candidates = []
    for st, path in entries:
        if st.startswith("D"):
            ch.skipped.append((path, "deleted file"))
        elif not include_tests and is_test_file(path):
            ch.skipped.append((path, "test file"))
        else:
            candidates.append(path)
    candidates.sort(key=lambda p: (-churn.get(p, 0), p))
    total = 0
    for path in candidates:
        try:
            new = _show(repo, head, path)
            old = _show(repo, mb, path)
        except ValueError as e:
            ch.skipped.append((path, str(e)))
            continue
        if new is None:
            ch.skipped.append((path, "could not be read at head"))
        elif len(ch.new) >= max_files:
            ch.skipped.append((path, f"over the limit of {max_files} files per review"))
        elif len(new) > review.MAX_FILE_CHARS or (old is not None and len(old) > review.MAX_FILE_CHARS):
            ch.skipped.append((path, f"too large (over {review.MAX_FILE_CHARS} characters)"))
        elif total + len(new) + len(old or "") > review.MAX_TOTAL_CHARS:
            ch.skipped.append((path, "over the total size limit for one review"))
        else:
            ch.new[path] = new
            if old is not None:
                ch.old[path] = old
            total += len(new) + len(old or "")
    return ch


def repo_env_factory(repo, head: str, docker: Optional[Callable] = None, trees: Optional[list] = None) -> Callable:
    """env_factory for review_change: the sandbox tree is the whole repository at `head`, hardened, stdlib-only image."""
    def factory(new_files: dict, review_text: str) -> Callable:
        def provider(state) -> nodes.EnvContext:
            tag, _ = sandbox.ensure_image(sandbox.live_spec(), docker)
            tree = sandbox.SANDBOX_DIR / "live" / ("pr-" + uuid.uuid4().hex[:12])
            if trees is not None:
                trees.append(tree)
            sandbox.extract_tree(Path(repo), head, tree)
            if sandbox._tree_size(tree) > MAX_TREE_BYTES:
                raise sandbox.SandboxError("the repository is too large for the sandbox")
            return nodes.EnvContext(tag, tree, review_text, (), config.LIVE_PYTHON_MINOR, True)
        return provider
    return factory


def review_pr(repo, base: str, head: str, *, use_sandbox: bool = False, use_critic: bool = True,
              include_tests: bool = False, review_fn: Optional[Callable] = None,
              docker: Optional[Callable] = None) -> tuple[PRChange, Optional[review.ReviewResult]]:
    ch = collect_changes(repo, base, head, include_tests)
    if not ch.new:
        return ch, None
    trees: list = []
    try:
        res = review.review_change(ch.old, ch.new, review_fn=review_fn, use_critic=use_critic,
                                   env_factory=repo_env_factory(repo, head, docker, trees) if use_sandbox else None,
                                   docker=docker)
    finally:
        for t in trees:
            shutil.rmtree(t, ignore_errors=True)
    return ch, res


# ---------------------------------------------------------------- rendering

def _clean(text: str, limit: int = 600) -> str:
    """LLM text into one safe Markdown line: no HTML, no mentions, no layout tricks."""
    t = " ".join(str(text).split())[:limit]
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("@", "&#64;").replace("|", "&#124;")


def _fence(code: str) -> str:
    longest, run = 0, 0
    for c in code:
        run = run + 1 if c == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def _signals(sig: dict, reason: Optional[str]) -> str:
    bits = []
    if sig.get("sandbox") == 1.0:
        bits.append("a generated test failed in the sandbox as predicted")
    elif sig.get("sandbox") == 0.0:
        bits.append("a generated test ran clean, which counts against it")
    else:
        bits.append("no executed test" + (f" ({reason.replace('_', ' ')})" if reason else ""))
    if sig.get("static") == 1.0:
        bits.append("ruff flagged the same line")
    if sig.get("critic") is not None:
        bits.append("a second model " + ("agrees" if sig["critic"] >= 0.5 else "does not agree"))
    return "; ".join(bits)


def _finding_md(f: dict) -> str:
    out = [f"- **`{f['file']}:{f['line']}`** _({_clean(f['category'], 40)}, {_clean(f['severity'], 20)} severity)_: "
           f"{_clean(f['message'])}", f"  <sub>{_signals(f['signals'], f.get('sandbox_reason'))}</sub>"]
    if f.get("repro_code"):
        fence = _fence(f["repro_code"])
        out += ["  <details><summary>The test that reproduced it</summary>", "", f"  {fence}python",
                *("  " + line for line in f["repro_code"].splitlines()), f"  {fence}", "  </details>"]
    return "\n".join(out)


def render_markdown(ch: PRChange, res: Optional[review.ReviewResult], site_url: str = SITE_URL) -> str:
    lines = [MARKER, "### Automated code review", ""]
    if res is None:
        lines.append("No reviewable Python changes in this pull request.")
    elif any(e.startswith("review:") for e in res.errors):
        lines.append("The review models were unavailable (free-tier limits), so this pull request was **not** reviewed. "
                     "Push again later to retry.")
    else:
        payload = jobs.result_payload(res)
        high = [f for f in payload["findings"] if f["decision"] == "auto_post"]
        rest = [f for f in payload["findings"] if f["decision"] != "auto_post"]
        lines.append(f"Reviewed {len(ch.new)} changed Python file(s): " + ", ".join(f"`{p}`" for p in ch.reviewed) +
                     f". {len(payload['findings'])} finding(s): {len(high)} high confidence, {len(rest)} need your check.")
        if payload["problem_stages"]:
            lines += ["", "> Some checks could not run (" + ", ".join(payload["problem_stages"]) +
                      "), so findings are less certain than usual."]
        if not payload["findings"]:
            lines += ["", "The reviewer found nothing to flag. That is not a guarantee that the code is correct."]
        if high:
            lines += ["", f"#### High confidence ({len(high)})", *(_finding_md(f) for f in high)]
        if rest:
            lines += ["", f"#### Needs your check ({len(rest)})", *(_finding_md(f) for f in rest)]
    if ch.skipped:
        lines += ["", "<details><summary>Not reviewed (" + str(len(ch.skipped)) + ")</summary>", ""]
        lines += [f"- `{p}`: {_clean(why, 80)}" for p, why in ch.skipped] + ["", "</details>"]
    lines += ["", "<sub>High confidence means a check that does not depend on the reviewing model confirmed the finding, "
              "usually a generated test that failed in a sandbox. Everything else is a lead for you to verify. On the "
              "project's development benchmark about 81 in 100 high-confidence findings were real bugs (95% interval 60 to 92); the held-out "
              f"evaluation has not been run yet. Try it on your own code: {site_url}</sub>"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI

def skip_markdown(reason: str, site_url: str = SITE_URL) -> str:
    return (f"{MARKER}\n### Automated code review\n\nSkipped: {reason}\n\n"
            f"<sub>You can still try the reviewer on your own code: {site_url}</sub>\n")


def _emit(md: str, out: Optional[str]) -> None:
    if out:
        Path(out).write_text(md, encoding="utf-8", newline="\n")
        print(f"report written to {out} ({len(md)} characters)")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(md)


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--base", required=True, help="the pull request's base commit (or branch)")
    ap.add_argument("--head", required=True, help="the pull request's head commit")
    ap.add_argument("--sandbox", action="store_true", help="verify findings in the hardened sandbox (Docker)")
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--quota-limit", type=int, default=0,
                    help="take one unit of the shared daily budget (MONGODB_URI) and skip the review once this many are used")
    ap.add_argument("--out", help="write the report here instead of printing it")
    a = ap.parse_args(argv)
    # Groq's 8K tokens/min binds before its request limit (see reviewer.main).
    config.RPM_LIMITS[config.MODELS["reviewer"]] = min(config.RPM_LIMITS.get(config.MODELS["reviewer"], 2), 2)
    store = None
    try:
        if a.quota_limit and collect_changes(a.repo, a.base, a.head, a.include_tests).new:   # no budget for empty PRs
            try:
                store = jobs.get_store()
                allowed = jobs.take_review_unit(store, a.quota_limit)
            except Exception as e:  # noqa: BLE001
                print(f"budget check unavailable ({type(e).__name__})", file=sys.stderr)
                _emit(skip_markdown("the daily review budget could not be checked right now; push again to retry."), a.out)
                return 0
            if not allowed:
                _emit(skip_markdown("today's free review budget is used up (it resets at 00:00 UTC); the next push after "
                                    "that will be reviewed."), a.out)
                return 0
        ch, res = review_pr(a.repo, a.base, a.head, use_sandbox=a.sandbox, use_critic=not a.no_critic,
                            include_tests=a.include_tests)
    except (RuntimeError, review.ReviewRequestError) as e:
        print(f"cannot review: {e}", file=sys.stderr)
        return 2
    models_down = res is not None and any(e.startswith("review:") for e in res.errors)
    if models_down and store is not None:
        try:
            jobs.refund_review_unit(store)
        except Exception:  # noqa: BLE001
            pass
    _emit(render_markdown(ch, res), a.out)
    if models_down:
        print("the reviewer model was unavailable; the report says the pull request was not reviewed", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))