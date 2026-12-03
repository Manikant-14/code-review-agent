"""Quarantine-based clean-up of the regenerable parts of the project folder.

`plan` changes nothing. `apply` MOVES whole folders into data/_quarantine/<batch>/ (same drive: an instant rename, fully
reversible with `restore`). Disk space is freed only by `purge`, a separate explicit step. Docker images are never touched.

  python scripts/erase.py plan                          # what would be moved, with sizes (nothing changes)
  python scripts/erase.py plan --classes safe           # only the safe class (caches, old sandbox runs)
  python scripts/erase.py plan --include demo_results.py --include sample_repo
  python scripts/erase.py apply                         # asks you to type MOVE; --yes skips the question
  python scripts/erase.py batches                       # what is in quarantine
  python scripts/erase.py restore 20261203-153000       # put a batch back where it came from
  python scripts/erase.py purge --all                   # dry run; add --apply (and type DELETE) to free the space

What it can move (rules, not the candidates list, because whole folders include their nested .git copies):
  safe         Python and tool caches (__pycache__, .pytest_cache, .ruff_cache, .mypy_cache, .hypothesis, htmlcov),
               sandbox run folders older than --min-age-days (default 1), stray .coverage, Thumbs.db, *.tmp, *.swp
  rebuildable  every folder directly inside data/work, data/sandbox/trees and data/sandbox/build
  --include    a file or an EMPTY folder you name; refused if git tracks it or it is in a protected place
Never touched: .git, .venv, .env, src, tests, benchmark, docs, scripts, requirements/pytest/gitignore files, and in data/ the
runs, signals, pipeline, llm_cache, llm_log.jsonl, BugsInPy and repos folders (only cache folders inside repos), sandbox env specs.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory as inv   # noqa: E402

QUAR = "data/_quarantine"
LOG = "_moved.jsonl"
SKIP_DIRS = {".git", ".venv", "venv", "node_modules"}
NO_DESCEND = {"data/runs", "data/signals", "data/pipeline", "data/llm_cache", "data/BugsInPy"}
CACHE_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".hypothesis", "htmlcov"}
JUNK_FILES = {"thumbs.db", "desktop.ini", ".ds_store", ".coverage"}
JUNK_SUFFIXES = (".swp", ".swo", ".tmp", ".temp")
PROTECTED = (".git", ".venv", "venv", ".env", "src", "tests", "benchmark", "docs", "scripts", "requirements.txt", "pytest.ini",
             ".gitignore", "data/runs", "data/signals", "data/pipeline", "data/llm_cache", "data/llm_log.jsonl",
             "data/BugsInPy", "data/repos", "data/_quarantine", "data/sandbox/env_")
ORDER = {"safe": 0, "rebuildable": 1, "review": 2}


class PlanError(Exception):
    pass


@dataclass
class Unit:
    rel: str
    is_dir: bool
    cls: str
    category: str
    reason: str
    files: int = 0
    bytes: int = 0


# ---------------------------------------------------------------- measuring

def _stats(p: Path) -> tuple[int, int]:
    try:
        st = os.lstat(p)
    except OSError:
        return 0, 0
    if not stat.S_ISDIR(st.st_mode):
        return 1, st.st_size
    n = b = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                b += os.lstat(os.path.join(dp, f)).st_size
                n += 1
            except OSError:
                pass
    return n, b


def _newest_mtime(p: Path) -> float:
    newest = os.lstat(p).st_mtime
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                newest = max(newest, os.lstat(os.path.join(dp, f)).st_mtime)
            except OSError:
                pass
    return newest


def is_protected(rel: str) -> bool:
    return any(rel == p or rel.startswith(p + "/") or (p.endswith("_") and rel.startswith(p)) for p in PROTECTED)


# ---------------------------------------------------------------- finding units

def _dir_rule(rel: str, name: str, parent: str, path: Path, min_age_days: float, now: float):
    """-> (cls, category, reason) | "skip" | None"""
    if name in CACHE_NAMES:
        return "safe", "python/tool cache", "regenerated on demand"
    if parent == "data/work":
        return "rebuildable", "verify_repro scratch", "benchmark.verify_repro recreates it; its results are kept in benchmark/repro_results"
    if parent == "data/sandbox/trees":
        return "rebuildable", "sandbox trees", "re-extracted by git archive on the next sandbox run"
    if parent == "data/sandbox/build":
        return "rebuildable", "sandbox build contexts", "recreated by ensure_image"
    if parent == "data/sandbox/runs" and inv._is_run_dir(name):
        age_d = (now - _newest_mtime(path)) / 86400
        if age_d >= min_age_days:
            return "safe", "old sandbox runs", f"finished run folders (this one {age_d:.0f} d old); results live in the signal files"
        return "skip"
    return None


def find_units(root: Path, classes=("safe", "rebuildable"), min_age_days: float = 1.0, now: Optional[float] = None) -> list[Unit]:
    now = time.time() if now is None else now
    units: list[Unit] = []
    stack = [root]
    while stack:
        d = stack.pop()
        drel = "" if d == root else d.relative_to(root).as_posix()
        try:
            children = sorted(os.scandir(d), key=lambda c: c.name)
        except OSError:
            continue
        for c in children:
            rel = f"{drel}/{c.name}" if drel else c.name
            try:
                if c.is_symlink():
                    continue
                if c.is_dir(follow_symlinks=False):
                    if c.name in SKIP_DIRS or rel == QUAR or rel in NO_DESCEND:
                        continue
                    rule = _dir_rule(rel, c.name, drel, Path(c.path), min_age_days, now)
                    if rule == "skip":
                        continue
                    if rule:
                        units.append(Unit(rel, True, *rule))
                        continue
                    stack.append(Path(c.path))
                elif c.is_file(follow_symlinks=False) and not rel.startswith("data/"):
                    low = c.name.lower()
                    if low in JUNK_FILES or low.endswith(JUNK_SUFFIXES) or low.endswith("~"):
                        units.append(Unit(rel, False, "safe", "junk file", "editor, OS or coverage temp file"))
            except OSError:
                continue
    units = [u for u in units if u.cls in classes]
    for u in units:
        u.files, u.bytes = _stats(root / u.rel)
    return sorted(units, key=lambda u: (ORDER[u.cls], u.category, u.rel))


def resolve_includes(root: Path, paths: list[str]) -> list[Unit]:
    tracked, _ = inv.git_state(root)
    out: list[Unit] = []
    for raw in paths:
        p = (root / raw).resolve()
        try:
            rel = p.relative_to(root.resolve()).as_posix()
        except ValueError:
            raise PlanError(f"{raw}: outside the project folder")
        if rel in ("", "."):
            raise PlanError(f"{raw}: that is the project folder itself")
        if not os.path.lexists(p):
            raise PlanError(f"{raw}: does not exist")
        if is_protected(rel):
            raise PlanError(f"{raw}: protected path, never moved by this tool")
        if tracked is not None and (rel in tracked or any(t.startswith(rel + "/") for t in tracked)):
            raise PlanError(f"{raw}: tracked by git (commit or git rm it yourself)")
        is_dir = p.is_dir()
        if is_dir and any(p.iterdir()):
            raise PlanError(f"{raw}: a folder that is not empty; only empty folders can be included")
        out.append(Unit(rel, is_dir, "review", "included by you", "named with --include"))
        out[-1].files, out[-1].bytes = _stats(p)
    return out


# ---------------------------------------------------------------- plan, apply, restore, purge

def plan_lines(units: list[Unit], quarantine_note: bool = True) -> list[str]:
    L = ["QUARANTINE PLAN (nothing has been moved)"]
    if not units:
        return L + ["  nothing to move"]
    groups: dict[tuple, list[Unit]] = {}
    for u in units:
        groups.setdefault((u.cls, u.category), []).append(u)
    for (cls, cat), v in groups.items():
        L.append(f"{cls}: {cat}: {len(v)} folders/files, {sum(u.files for u in v)} files, {inv.human(sum(u.bytes for u in v))}")
        L.append(f"    why: {v[0].reason}")
        for u in sorted(v, key=lambda x: -x.bytes)[:3]:
            L.append(f"    {u.rel}{'/' if u.is_dir else ''}  ({inv.human(u.bytes)})")
    L.append(f"TOTAL: {len(units)} items, {sum(u.files for u in units)} files, {inv.human(sum(u.bytes for u in units))} "
             f"(sizes include nested .git folders)")
    if quarantine_note:
        L.append(f"`apply` moves them to {QUAR}/<batch>/ (instant, reversible with `restore`); `purge` frees the space. "
                 "Docker images are not touched.")
    return L


def apply_units(root: Path, units: list[Unit], now: Optional[float] = None) -> tuple[str, list[Unit], list[tuple]]:
    base = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    batch, n = base, 0
    while (root / QUAR / batch).exists():
        n += 1
        batch = f"{base}-{n}"
    qdir = root / QUAR / batch
    qdir.mkdir(parents=True)
    moved: list[Unit] = []
    failed: list[tuple] = []
    for u in units:
        src, dst = root / u.rel, qdir / u.rel
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
        except OSError as e:
            failed.append((u.rel, f"{type(e).__name__}: {str(e)[:120]}"))
            continue
        with (qdir / LOG).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"rel": u.rel, "is_dir": u.is_dir, "cls": u.cls, "category": u.category, "files": u.files,
                                 "bytes": u.bytes}) + "\n")
        moved.append(u)
    if not moved:
        shutil.rmtree(qdir, ignore_errors=True)
        _tidy_quarantine(root)
    return batch, moved, failed


def _tidy_quarantine(root: Path) -> None:
    q = root / QUAR
    try:
        if q.is_dir() and not any(q.iterdir()):
            q.rmdir()
    except OSError:
        pass


def _batch_ok(name: str) -> bool:
    import re
    return bool(re.fullmatch(r"\d{8}-\d{6}(-\d+)?", name or ""))


def read_log(qdir: Path) -> list[dict]:
    p = qdir / LOG
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def list_batches(root: Path) -> list[tuple]:
    q = root / QUAR
    rows = []
    if q.is_dir():
        for d in sorted(q.iterdir()):
            if d.is_dir() and _batch_ok(d.name):
                files, size = _stats(d)
                rows.append((d.name, len(read_log(d)), files, size))
    return rows


def restore_batch(root: Path, batch: str) -> tuple[int, list[str]]:
    if not _batch_ok(batch):
        raise PlanError(f"{batch!r} is not a batch name (look at `batches`)")
    qdir = root / QUAR / batch
    if not qdir.is_dir():
        raise PlanError(f"no such batch: {batch}")
    restored, notes, left = 0, [], []
    for e in read_log(qdir):
        src, dst = qdir / e["rel"], root / e["rel"]
        if not os.path.lexists(src):
            notes.append(f"{e['rel']}: missing in the batch")
        elif os.path.lexists(dst):
            notes.append(f"{e['rel']}: something already exists at the original path, left in quarantine")
            left.append(e)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            restored += 1
    for dp, _dn, _fn in os.walk(qdir, topdown=False):
        if Path(dp) != qdir:
            try:
                os.rmdir(dp)
            except OSError:
                pass
    if left:
        (qdir / LOG).write_text("".join(json.dumps(e) + "\n" for e in left), encoding="utf-8", newline="\n")
    else:
        shutil.rmtree(qdir, ignore_errors=True)
    _tidy_quarantine(root)
    return restored, notes


def _retry(func, path, *_):
    for p in (path, os.path.dirname(path)):
        try:
            os.chmod(p, stat.S_IRWXU)
        except OSError:
            pass
    func(path)


def _rmtree(p: Path) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(p, onexc=_retry)
    else:
        shutil.rmtree(p, onerror=_retry)


def purge_batches(root: Path, batches: list[str], apply: bool) -> list[tuple]:
    out = []
    for b in batches:
        if not _batch_ok(b):
            raise PlanError(f"{b!r} is not a batch name")
        d = root / QUAR / b
        if not d.is_dir():
            raise PlanError(f"no such batch: {b}")
        files, size = _stats(d)
        if apply:
            _rmtree(d)
        out.append((b, files, size, not d.exists() if apply else None))
    if apply:
        _tidy_quarantine(root)
    return out


# ---------------------------------------------------------------- command line

def _confirm(word: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input(f"Type {word} to continue: ").strip() == word
    except EOFError:
        return False


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--classes", nargs="+", choices=["safe", "rebuildable"], default=["safe", "rebuildable"])
        p.add_argument("--include", action="append", default=[], help="a file or empty folder to include (repeatable)")
        p.add_argument("--min-age-days", type=float, default=1.0)
    common(sub.add_parser("plan"))
    pa = sub.add_parser("apply")
    common(pa)
    pa.add_argument("--yes", action="store_true")
    sub.add_parser("batches")
    pr = sub.add_parser("restore")
    pr.add_argument("batch")
    pp = sub.add_parser("purge")
    pp.add_argument("batch", nargs="?")
    pp.add_argument("--all", action="store_true")
    pp.add_argument("--apply", action="store_true")
    pp.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    root = (a.root or inv.find_root(Path.cwd())).resolve()
    if not root.is_dir():
        print(f"not a folder: {root}")
        return 2
    try:
        if a.cmd in ("plan", "apply"):
            units = find_units(root, tuple(a.classes), a.min_age_days) + resolve_includes(root, a.include)
            for line in plan_lines(units):
                print(line)
            if a.cmd == "plan" or not units:
                return 0
            if not _confirm("MOVE", a.yes):
                print("aborted: nothing was moved")
                return 2
            batch, moved, failed = apply_units(root, units)
            print(f"moved {len(moved)} items ({inv.human(sum(u.bytes for u in moved))}) to {QUAR}/{batch}/")
            for rel, err in failed:
                print(f"  NOT moved: {rel}: {err}")
            print(f"undo: python scripts/erase.py restore {batch}    free the space: python scripts/erase.py purge {batch} --apply")
            return 1 if failed else 0
        if a.cmd == "batches":
            rows = list_batches(root)
            if not rows:
                print("quarantine is empty")
            for name, n, files, size in rows:
                print(f"{name}  {n} items, {files} files, {inv.human(size)}")
            return 0
        if a.cmd == "restore":
            restored, notes = restore_batch(root, a.batch)
            print(f"restored {restored} items from {a.batch}")
            for n in notes:
                print(f"  {n}")
            return 1 if notes else 0
        names = [b[0] for b in list_batches(root)] if a.all else [a.batch] if a.batch else []
        if not names:
            print("name a batch or use --all (see `batches`)")
            return 2
        rows = purge_batches(root, names, apply=False)
        for b, files, size, _ in rows:
            print(f"{'WILL DELETE' if a.apply else 'would delete'} {QUAR}/{b}  {files} files, {inv.human(size)}")
        if not a.apply:
            print("dry run: nothing was deleted. Add --apply to delete for good (this cannot be undone).")
            return 0
        if not _confirm("DELETE", a.yes):
            print("aborted: nothing was deleted")
            return 2
        done = purge_batches(root, names, apply=True)
        print(f"deleted {sum(1 for r in done if r[3])} of {len(done)} batches, freed {inv.human(sum(r[2] for r in done if r[3]))}")
        return 0 if all(r[3] for r in done) else 1
    except PlanError as e:
        print(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
