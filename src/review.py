"""Core review function (deployment step 1): old code + new code -> findings with gate decisions.

One entry point, review_change(old, new), shared by the website worker and the PR bot. It only adds the input side
(files -> diff -> the reviewer's text) around the frozen pipeline in src/pipeline.py; models, prompts and the gate are
untouched. The sandbox stage is an injectable provider (env_provider): until the hardened sandbox exists the stage is
left out, the record's "stages" says so, and the gate then works from static_overlap and the critic alone.

  old / new: {path: source} dicts, or a plain string for a single file (then path defaults to "snippet.py").
  Python files only. Limits are checked before any model call and raise ReviewRequestError with a message that is
  safe to show to a user.

Try it (spends free-tier quota: 1 reviewer call + 1 critic call per finding):
  python -m src.review --old old.py --new new.py
"""
from __future__ import annotations

import argparse
import difflib
import os
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional, Union

from src import config, llm, nodes, pipeline, reviewer, sandbox
from src.review_input import build_from_diff
from src.state import Decision, Finding

MAX_FILES = 3
MAX_FILE_CHARS = 30_000
MAX_TOTAL_CHARS = 60_000
DEFAULT_PATH = "snippet.py"

Files = Union[str, dict, None]


class ReviewRequestError(ValueError):
    """The request itself is unusable (limits, paths, not Python). The message is safe to show to the user."""


@dataclass
class ReviewResult:
    run_id: str
    findings: list[Finding]
    errors: list[str]
    stages: list[str]
    diff: str
    review_input: dict                      # est_tokens, context_lines, notes: how the reviewer's text was built
    record: Optional[dict] = None           # the persisted pipeline run record (no source code in it)
    skipped: Optional[str] = None           # set when nothing was reviewed (for example: no changes)
    auto_posted: list[Finding] = field(default_factory=list)
    escalated: list[Finding] = field(default_factory=list)


def _norm_text(text: str) -> str:
    t = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return t if t == "" or t.endswith("\n") else t + "\n"


def _norm_path(p: str) -> str:
    q = p.strip().replace("\\", "/").removeprefix("./")
    pp = PurePosixPath(q)
    if not q or pp.is_absolute() or ".." in pp.parts or len(q) > 200 or "\x00" in q:
        raise ReviewRequestError(f"unusable file path: {p[:60]!r}")
    if not q.endswith(".py"):
        raise ReviewRequestError(f"only Python (.py) files are supported, got {q[:60]!r}")
    return q


def normalize_files(files: Files, default_path: str = DEFAULT_PATH) -> dict[str, str]:
    if files is None:
        return {}
    if isinstance(files, str):
        files = {default_path: files}
    out: dict[str, str] = {}
    for path, text in files.items():
        if not isinstance(text, str):
            raise ReviewRequestError("file contents must be text")
        out[_norm_path(path)] = _norm_text(text)
    return out


def check_limits(old: dict[str, str], new: dict[str, str]) -> None:
    paths = set(old) | set(new)
    if len(paths) > MAX_FILES:
        raise ReviewRequestError(f"too many files: {len(paths)} (limit {MAX_FILES})")
    for side in (old, new):
        for path, text in side.items():
            if len(text) > MAX_FILE_CHARS:
                raise ReviewRequestError(f"{path} is too large: {len(text)} characters (limit {MAX_FILE_CHARS})")
    total = sum(len(t) for t in old.values()) + sum(len(t) for t in new.values())
    if total > MAX_TOTAL_CHARS:
        raise ReviewRequestError(f"input is too large: {total} characters (limit {MAX_TOTAL_CHARS})")


def make_diff(old: dict[str, str], new: dict[str, str]) -> str:
    """Git-style unified diff, old -> new, 3 lines of context. A file only in `new` is added, only in `old` deleted."""
    chunks = []
    for path in sorted(set(old) | set(new)):
        a, b = old.get(path), new.get(path)
        if a == b:
            continue
        chunks += difflib.unified_diff((a or "").splitlines(keepends=True), (b or "").splitlines(keepends=True),
                                       f"a/{path}" if a is not None else "/dev/null",
                                       f"b/{path}" if b is not None else "/dev/null", n=3)
    return "".join(chunks)


def _live_review(review_text: str) -> Callable:
    def review(state) -> list[Finding]:
        out = llm.call_llm("reviewer", review_text, system=reviewer.SYSTEM, schema=reviewer.Review, sample=0)
        return reviewer.to_findings(state["pr_ref"], out.findings)
    return review


def live_backend() -> str:
    """Which sandbox runs submitted code. SANDBOX_BACKEND=e2b selects the hosted microVM (the deployed site); anything
    else, including unset, is the local hardened Docker container, exactly as before."""
    return "e2b" if os.environ.get("SANDBOX_BACKEND", "").strip().lower() == "e2b" else "docker"


def _live_tag(docker: Optional[Callable]) -> str:
    if live_backend() == "e2b":
        return "e2b:live"
    tag, _ = sandbox.ensure_image(sandbox.live_spec(), docker)
    return tag


def live_env_provider(new_files: dict[str, str], review_text: str, docker: Optional[Callable] = None,
                      trees: Optional[list] = None) -> Callable:
    """Sandbox environment for submitted code: the stdlib-only image, the new files as the tree, hardened container.
    Every tree it creates is appended to `trees` so the caller can delete it."""
    def provider(state) -> nodes.EnvContext:
        tag = _live_tag(docker)
        tree = sandbox.SANDBOX_DIR / "live" / uuid.uuid4().hex[:12]
        if trees is not None:
            trees.append(tree)
        for path, text in new_files.items():
            sandbox.write_lf(tree / path, text)
        return nodes.EnvContext(tag, tree, review_text, (), config.LIVE_PYTHON_MINOR, True)
    return provider


def review_change(old: Files, new: Files, *, default_path: str = DEFAULT_PATH, run_id: Optional[str] = None,
                  review_fn: Optional[Callable] = None,
                  env_provider: Optional[Callable] = None, env_factory: Optional[Callable] = None,
                  docker: Optional[Callable] = None,
                  use_critic: bool = True, static: bool = True, use_sandbox: bool = False,
                  sink: Optional[Callable[[dict], None]] = None) -> ReviewResult:
    """Review the change old -> new and return the findings with their gate decisions.

    review_fn(state) -> list[Finding] replaces the live reviewer (tests, replays). env_provider(state) ->
    nodes.EnvContext enables the sandbox stage. Never raises for a model, Docker or ruff failure: those land in
    result.errors and the affected signal stays unavailable. use_sandbox=True runs repros of the findings in the
    hardened live sandbox (needs Docker; the first use builds the image). Raises ReviewRequestError for an unusable request.
    """
    old_f, new_f = normalize_files(old, default_path), normalize_files(new, default_path)
    check_limits(old_f, new_f)
    run_id = run_id or "live-" + uuid.uuid4().hex[:12]
    diff = make_diff(old_f, new_f)
    if not diff:
        return ReviewResult(run_id, [], [], [], "", {}, skipped="no changes between old and new")
    ri = build_from_diff(diff, new_f.get, True, case_id=run_id, kind="live", source_label="new version")
    if ri.over_budget:
        raise ReviewRequestError("the change is too large to review in one pass; send a smaller diff")

    captured: list[dict] = []

    def _sink(rec: dict) -> None:
        captured.append(rec)
        if sink is not None:
            sink(rec)

    trees: list = []
    if env_provider is None and use_sandbox:
        env_provider = live_env_provider(new_f, ri.text, docker, trees)
    if env_provider is None and env_factory is not None:
        env_provider = env_factory(new_f, ri.text)       # for callers with their own tree (the PR bot)
    deps = pipeline.Deps(ingest=lambda state: {"diff": diff, "files": new_f},
                         review=review_fn or _live_review(ri.text),
                         env_provider=env_provider,
                         critic_text=(lambda state: ri.text) if use_critic else None,
                         docker=docker, sink=_sink, static=static)
    try:
        final = pipeline.build_graph(deps).invoke(pipeline.initial_state(run_id))
    finally:
        for t in trees:
            shutil.rmtree(t, ignore_errors=True)
    findings = list(final["findings"])
    rec = captured[-1] if captured else None
    return ReviewResult(run_id, findings, list(final["errors"]), list(rec["stages"]) if rec else [], diff,
                        {"est_tokens": ri.est_tokens, "context_lines": ri.context_lines, "notes": list(ri.notes)}, rec,
                        auto_posted=[f for f in findings if f.decision == Decision.AUTO_POST],
                        escalated=[f for f in findings if f.decision == Decision.ESCALATE])


def main(argv: list[str]) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", type=Path, help="old version (omit for a new file)")
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--sandbox", action="store_true", help="verify findings in the hardened sandbox (Docker)")
    ap.add_argument("--show-repro", action="store_true", help="also print the sandbox verdict and the generated test")
    a = ap.parse_args(argv)
    # Groq's 8K tokens/min binds before its request limit (see reviewer.main).
    config.RPM_LIMITS[config.MODELS["reviewer"]] = min(config.RPM_LIMITS.get(config.MODELS["reviewer"], 2), 2)
    read = lambda p: p.read_text(encoding="utf-8") if p else None  # noqa: E731
    try:
        res = review_change(read(a.old), read(a.new), default_path=a.new.name, use_critic=not a.no_critic,
                            use_sandbox=a.sandbox)
    except ReviewRequestError as e:
        print(f"request refused: {e}")
        return 2
    print(f"run {res.run_id}  stages: {' > '.join(res.stages) or '-'}  ~{res.review_input.get('est_tokens')} tokens")
    if res.skipped:
        print(res.skipped)
    for f in res.findings:
        print(f"\n{f.decision.value if f.decision else '?':9s} conf={f.confidence if f.confidence is not None else '-'}  "
              f"{f.file}:{f.line} [{f.category.value}/{f.severity.value}]  ({f.reason})")
        print(f"  {f.message}")
        print(f"  signals: static={f.static_overlap} sandbox={f.sandbox_verified} critic={f.self_critique_agree}")
        if a.show_repro:
            print(f"  sandbox verdict: {f.sandbox_log}")
            print("  generated test:")
            print("\n".join("    " + line for line in (f.repro_code or "(none)").splitlines()))
    for e in res.errors:
        print(f"error: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))