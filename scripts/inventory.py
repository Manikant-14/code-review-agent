"""Read-only inventory of the whole project folder: every file at every depth, what it is, whether git knows it, and what
could be removed. It deletes and moves NOTHING; the report and two CSV files in data/inventory/ are the only things written.

  python scripts/inventory.py                 # report on the console + data/inventory/files.csv, candidates.csv
  python scripts/inventory.py --docker        # also the Docker images and disk use (read-only docker commands)
  python scripts/inventory.py --include-env   # also list every file inside .venv (hundreds of thousands of lines)
  python scripts/inventory.py --no-hash       # skip the duplicate search (reads files; can take a while on data/)
  python scripts/inventory.py --tree 4        # folder tree on the console down to 4 levels (default 2)

Classes: keep (never proposed), safe (regenerated on demand, delete freely), rebuildable (safe but costs time or a download
to get back), review (needs a human decision: untracked files, duplicates, backups, empty files, unknown data).
.git is never listed (counted only); .venv, venv and node_modules are counted unless --include-env. Symlinks are not followed.
File contents are never printed; they are read only to hash the duplicate candidates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ALWAYS_COUNTED = {".git"}
ENV_DIRS = {".venv", "venv", "node_modules"}
OUT_SUBDIR = "data/inventory"
CACHE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".hypothesis", "htmlcov"}
JUNK_NAMES = {"thumbs.db", "desktop.ini", ".ds_store", ".coverage"}
JUNK_SUFFIXES = (".pyc", ".pyo", ".swp", ".swo", ".tmp", ".temp")
BACKUP_SUFFIXES = (".bak", ".orig", ".rej", ".old")
BACKUP_HINTS = (" - copy", "copy of ", "(1)", "(2)", "_backup", "backup_", "~$")
DUP_SKIP_PREFIXES = ("data/repos/", "data/BugsInPy/", "data/llm_cache/", "data/sandbox/")      # clones, caches, ephemeral outputs
HEX = set("0123456789abcdef")


@dataclass
class Entry:
    rel: str
    size: int
    mtime: float
    git: str = "n/a"          # tracked | untracked | ignored | n/a
    category: str = ""
    cls: str = "keep"         # keep | safe | rebuildable | review
    reason: str = ""

    @property
    def top(self) -> str:
        return self.rel.split("/", 1)[0] if "/" in self.rel else "."


# ---------------------------------------------------------------- scanning

def scan(root: Path, include_env: bool = False) -> tuple[list[Entry], dict, list[str], list[str]]:
    """-> (entries, counted dirs {name: (files, bytes)}, unreadable paths, empty directories)."""
    entries: list[Entry] = []
    counted: dict[str, tuple[int, int]] = {}
    unreadable: list[str] = []
    empty_dirs: list[str] = []
    skip = set(ALWAYS_COUNTED) | (set() if include_env else set(ENV_DIRS))
    skip_rel = {OUT_SUBDIR}
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                children = list(it)
        except OSError:
            unreadable.append(d.relative_to(root).as_posix() + "/")
            continue
        if not children and d != root:
            empty_dirs.append(d.relative_to(root).as_posix() + "/")
        for c in children:
            rel = Path(c.path).relative_to(root).as_posix()
            try:
                if c.is_symlink():
                    continue
                if c.is_dir(follow_symlinks=False):
                    if rel in skip_rel:
                        continue
                    if c.name in skip:
                        counted[rel] = _count(Path(c.path))
                        continue
                    stack.append(Path(c.path))
                elif c.is_file(follow_symlinks=False):
                    st = c.stat(follow_symlinks=False)
                    entries.append(Entry(rel, st.st_size, st.st_mtime))
            except OSError:
                unreadable.append(rel)
    entries.sort(key=lambda e: e.rel)
    return entries, counted, sorted(unreadable), sorted(empty_dirs)


def _count(path: Path) -> tuple[int, int]:
    n = total = 0
    for dp, _dn, fn in os.walk(path):
        for f in fn:
            try:
                total += os.lstat(os.path.join(dp, f)).st_size
                n += 1
            except OSError:
                pass
    return n, total


def _git(root: Path, *args: str) -> Optional[bytes]:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_state(root: Path) -> tuple[Optional[set], Optional[set]]:
    tracked = _git(root, "ls-files", "-z")
    others = _git(root, "ls-files", "-z", "--others", "--exclude-standard")
    if tracked is None or others is None:
        return None, None
    split = lambda b: {p for p in b.decode("utf-8", "replace").split("\0") if p}      # noqa: E731
    return split(tracked), split(others)


def git_summary(root: Path) -> list[str]:
    head = _git(root, "log", "-1", "--format=%h %s")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain")
    if head is None:
        return ["git: not a repository (or git not installed); tracked/untracked status is not available"]
    lines = (status or b"").decode("utf-8", "replace").splitlines()
    return [f"git: branch {(branch or b'?').decode().strip()}, HEAD {head.decode().strip()[:90]}",
            f"git working tree: {sum(l.startswith('??') for l in lines)} untracked, "
            f"{sum(not l.startswith('??') for l in lines)} modified or staged"]


# ---------------------------------------------------------------- classification

def _is_run_dir(name: str) -> bool:
    return len(name) == 12 and set(name) <= HEX


def classify(e: Entry, newest_run_mtime: dict, now: float, min_age_days: float) -> None:
    rel, parts, name = e.rel, e.rel.split("/"), e.rel.rsplit("/", 1)[-1]
    low = name.lower()

    def put(category, cls, reason=""):
        e.category, e.cls, e.reason = category, cls, reason

    if parts[0] in ENV_DIRS:
        return put("environment", "keep", "virtual environment / dependencies")
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return put("secret", "keep", "holds API keys; never delete by accident, never commit")
    if any(p in CACHE_DIRS for p in parts[:-1]) or low in JUNK_NAMES or low.endswith(JUNK_SUFFIXES) \
            or any(p.endswith(".egg-info") for p in parts[:-1]) or low.endswith("~"):
        return put("cache/junk", "safe", "tool cache, bytecode or editor/OS temp file; regenerated on demand")
    if parts[0] == "data":
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "sandbox" and len(parts) > 3 and parts[2] == "runs" and _is_run_dir(parts[3]):
            age_d = (now - newest_run_mtime.get(parts[3], e.mtime)) / 86400
            if age_d >= min_age_days:
                return put("sandbox run output", "safe",
                           f"finished sandbox run ({age_d:.0f} d old); `python -m src.sandbox cleanup` removes the same")
            return put("sandbox run output", "keep", f"recent sandbox run ({age_d:.1f} d old)")
        if sub == "sandbox" and len(parts) > 2 and parts[2] == "trees":
            return put("sandbox trees", "rebuildable", "extracted source tree; rebuilt by git archive on the next sandbox run")
        if sub == "sandbox" and len(parts) > 2 and parts[2] == "build":
            return put("sandbox build context", "rebuildable", "Docker build context; recreated by ensure_image")
        if sub == "sandbox":
            return put("sandbox metadata", "keep", "image specs and tags (env_*.json)")
        if sub == "work":
            return put("scratch work dir", "rebuildable", "verify_repro working copies; recreated by the script")
        if sub == "_quarantine":
            return put("quarantine", "safe", "moved here by scripts/erase.py; `erase.py purge` frees the space, `restore` undoes it")
        if sub == "inventory":
            return put("inventory report", "rebuildable", "written by this program")
        if sub in ("repos", "BugsInPy"):
            return put("dataset checkout", "keep", "source for ingest and environments; re-cloning needs network and time")
        if sub == "runs":
            return put("reviewer / judge / hand-label data", "keep", "costs quota or human time to regenerate")
        if sub == "signals":
            return put("signal results", "keep", "bake-off and static results the cached replay and evidence use")
        if sub == "pipeline":
            return put("pipeline records", "keep", "end-to-end replay records")
        if sub in ("llm_cache", "llm_log.jsonl"):
            return put("llm cache / log", "keep", "saves free-tier quota; the log is the audit trail of calls")
        if sub == "bakeoff":
            return put("reviewer bake-off output", "review", "evidence for the model decisions in evaluation.md; archive or keep")
        return put("unknown data", "review", "not produced by any known script; decide what it is")
    if e.git == "tracked":
        if low.endswith(BACKUP_SUFFIXES) or any(h in low for h in BACKUP_HINTS):
            return put("source", "review", "tracked but the name looks like a backup or copy")
        return put({"src": "source", "benchmark": "benchmark", "tests": "tests", "docs": "docs",
                    "scripts": "scripts"}.get(parts[0], "project file"), "keep", "tracked in git")
    if low.endswith(BACKUP_SUFFIXES) or any(h in low for h in BACKUP_HINTS):
        return put("backup-like", "review", "the name looks like a backup or copy")
    if e.size == 0 and name != "__init__.py":
        return put("empty file", "review", "zero bytes")
    if low.endswith(".log"):
        return put("log", "review", "log file outside data/")
    if e.git == "untracked":
        return put("untracked", "review", "not in git and not ignored: could be unsaved work")
    if e.git == "ignored":
        return put("ignored", "review", "ignored by .gitignore, purpose unknown")
    return put("other", "review", "git status unknown")


def classify_all(entries: list[Entry], tracked: Optional[set], untracked: Optional[set], now: float,
                 min_age_days: float) -> None:
    newest: dict[str, float] = {}
    for e in entries:
        p = e.rel.split("/")
        if len(p) > 3 and p[0] == "data" and p[1] == "sandbox" and p[2] == "runs":
            newest[p[3]] = max(newest.get(p[3], 0.0), e.mtime)
    for e in entries:
        e.git = "n/a" if tracked is None else "tracked" if e.rel in tracked else "untracked" if e.rel in untracked else "ignored"
        classify(e, newest, now, min_age_days)


# ---------------------------------------------------------------- duplicates

def find_duplicates(root: Path, entries: list[Entry], max_bytes: int = 200_000_000,
                    min_bytes: int = 1024) -> list[list[Entry]]:
    """Groups of identical files of at least min_bytes (tiny identical files are coincidence, not clutter)."""
    by_size: dict[int, list[Entry]] = defaultdict(list)
    for e in entries:
        if min_bytes <= e.size <= max_bytes and e.category != "environment" and not e.rel.startswith(DUP_SKIP_PREFIXES):
            by_size[e.size].append(e)
    groups: list[list[Entry]] = []
    for same in by_size.values():
        if len(same) < 2:
            continue
        by_hash: dict[str, list[Entry]] = defaultdict(list)
        for e in same:
            try:
                h = hashlib.sha256()
                with open(root / e.rel, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                by_hash[h.hexdigest()].append(e)
            except OSError:
                pass
        groups += [sorted(g, key=lambda x: (x.git != "tracked", x.rel)) for g in by_hash.values() if len(g) > 1]
    return sorted(groups, key=lambda g: -g[0].size * (len(g) - 1))


def mark_duplicates(groups: list[list[Entry]]) -> None:
    for g in groups:
        for e in g[1:]:
            if e.git != "tracked" and e.cls in ("keep", "review") and e.category not in ("secret", "environment"):
                e.cls, e.category, e.reason = "review", "duplicate", f"identical to {g[0].rel}"


# ---------------------------------------------------------------- docker

def docker_report(runner: Callable = subprocess.run) -> list[str]:
    out = []
    for title, cmd in (("docker system df", ["docker", "system", "df"]),
                       ("docker images", ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}   {{.Size}}   {{.CreatedSince}}"])):
        try:
            r = runner(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            out.append(f"{title}: not available ({type(e).__name__})")
            continue
        if r.returncode != 0:
            out.append(f"{title}: failed (is Docker Desktop running?)")
            continue
        out.append(f"{title}:")
        out += [f"  {l}" for l in r.stdout.strip().splitlines()]
    return out


# ---------------------------------------------------------------- report

def human(n: int) -> str:
    f = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if f < 1024 or unit == "GB":
            return f"{f:.0f} {unit}" if unit == "B" else f"{f:.1f} {unit}"
        f /= 1024
    return f"{n} B"


def _table(rows: list[tuple], headers: tuple) -> list[str]:
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    fmt = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))      # noqa: E731
    return [fmt(headers), *[fmt(r) for r in rows]]


def dir_rows(entries: list[Entry], counted: dict, empty_dirs: list[str]) -> list[tuple]:
    """Every folder at every depth: (path, files, bytes, kind). Totals are recursive and include the counted-only
    folders (.git, .venv), so they are the real footprint on disk. kind: listed | counted_only | empty."""
    stats: dict[str, list] = {}

    def add(path: str, n: int, b: int) -> None:
        parts = path.split("/")
        for i in range(1, len(parts) + 1):
            s = stats.setdefault("/".join(parts[:i]), [0, 0, "listed"])
            s[0] += n
            s[1] += b

    for e in entries:
        if "/" in e.rel:
            add(e.rel.rsplit("/", 1)[0], 1, e.size)
    for name, (n, b) in counted.items():
        add(name, n, b)
        stats[name][2] = "counted_only"
    for d in empty_dirs:
        stats.setdefault(d.rstrip("/"), [0, 0, "empty"])
    return [(p, s[0], s[1], s[2]) for p, s in sorted(stats.items())]


def tree_lines(rows: list[tuple], depth: int = 2, per_parent: int = 25) -> list[str]:
    children: dict[str, list] = defaultdict(list)
    for r in rows:
        children["" if "/" not in r[0] else r[0].rsplit("/", 1)[0]].append(r)
    out: list[str] = []

    def walk(parent: str, level: int) -> None:
        kids = sorted(children.get(parent, []), key=lambda r: -r[2])
        for path, n, b, kind in kids[:per_parent]:
            tag = "" if kind == "listed" else f"  [{kind.replace('_', ' ')}]"
            out.append(f"{'  ' * level}{path.rsplit('/', 1)[-1]}/  {n} files, {human(b)}{tag}")
            if level + 1 < depth:
                walk(path, level + 1)
        if len(kids) > per_parent:
            rest = kids[per_parent:]
            out.append(f"{'  ' * level}... {len(rest)} more folders, {human(sum(r[2] for r in rest))} (all of them are in dirs.csv)")
    walk("", 0)
    return out


def counted_lines(counted: dict) -> list[str]:
    groups: dict[str, list] = defaultdict(list)
    for name, (n, b) in counted.items():
        parts = name.split("/")
        groups["/".join(parts[:-2] + ["*", parts[-1]]) if len(parts) >= 3 else name].append((name, n, b))
    lines = []
    for key, items in sorted(groups.items()):
        if len(items) == 1:
            name, n, b = items[0]
            lines.append(f"  not listed (counted only): {name}/  {n} files, {human(b)}")
        else:
            lines.append(f"  not listed (counted only): {key}/  {len(items)} folders, {sum(i[1] for i in items)} files, "
                         f"{human(sum(i[2] for i in items))}")
    return lines


def build_report(root: Path, entries: list[Entry], counted: dict, unreadable: list[str], empty_dirs: list[str],
                 dups: list[list[Entry]], top: int = 15, min_age_days: float = 1.0, hashed: bool = True) -> list[str]:
    L: list[str] = [f"PROJECT INVENTORY  {root}", *git_summary(root)]
    total = sum(e.size for e in entries)
    L.append(f"files listed: {len(entries)}, {human(total)}")
    L.extend(counted_lines(counted))
    L.append(f"on disk including the counted-only folders: {human(total + sum(b for _n, b in counted.values()))}")
    if unreadable:
        L.append(f"  unreadable: {len(unreadable)} (first: {', '.join(unreadable[:3])})")

    L += ["", "BY TOP-LEVEL FOLDER"]
    g: dict[str, list[Entry]] = defaultdict(list)
    for e in entries:
        g[e.top].append(e)
    rows = [(k + ("/" if k != "." else " (root files)"), len(v), human(sum(x.size for x in v)),
             sum(x.git == "tracked" for x in v), sum(x.git == "untracked" for x in v), sum(x.git == "ignored" for x in v))
            for k, v in sorted(g.items(), key=lambda kv: -sum(x.size for x in kv[1]))]
    L += _table(rows, ("folder", "files", "size", "tracked", "untracked", "ignored"))

    data = [e for e in entries if e.rel.startswith("data/")]
    if data:
        L += ["", "INSIDE data/ (one level down)"]
        gd: dict[str, list[Entry]] = defaultdict(list)
        for e in data:
            p = e.rel.split("/")
            gd[p[1] if len(p) > 2 else "(files directly in data/)"].append(e)
        L += _table([(k, len(v), human(sum(x.size for x in v)), Counter(x.cls for x in v).most_common(1)[0][0])
                     for k, v in sorted(gd.items(), key=lambda kv: -sum(x.size for x in kv[1]))],
                    ("data subfolder", "files", "size", "class"))

    L += ["", "BY CATEGORY"]
    gc: dict[tuple, list[Entry]] = defaultdict(list)
    for e in entries:
        gc[(e.cls, e.category)].append(e)
    order = {"keep": 0, "safe": 1, "rebuildable": 2, "review": 3}
    L += _table([(f"{cls}: {cat}", len(v), human(sum(x.size for x in v)))
                 for (cls, cat), v in sorted(gc.items(), key=lambda kv: (order[kv[0][0]], -sum(x.size for x in kv[1])))],
                ("class: category", "files", "size"))

    L += ["", "REMOVAL CANDIDATES (nothing has been deleted)"]
    for cls, text in (("safe", "SAFE: regenerated on demand"), ("rebuildable", "REBUILDABLE: safe, but costs time or a download"),
                      ("review", "REVIEW: needs your decision")):
        cand = [e for e in entries if e.cls == cls]
        L.append(f"{text}: {len(cand)} files, {human(sum(e.size for e in cand))}")
        by_reason: dict[tuple, list[Entry]] = defaultdict(list)
        for e in cand:
            by_reason[(e.category, e.reason.split(" (")[0].split(" identical")[0])].append(e)
        for (cat, _r), v in sorted(by_reason.items(), key=lambda kv: -sum(x.size for x in kv[1])):
            L.append(f"  [{cat}] {len(v)} files, {human(sum(x.size for x in v))}: {v[0].reason}")
            for x in sorted(v, key=lambda x: -x.size)[:3]:
                L.append(f"      {x.rel}  ({human(x.size)})")
    if empty_dirs:
        L.append(f"REVIEW: {len(empty_dirs)} empty directories: " + ", ".join(empty_dirs[:8]) + (" ..." if len(empty_dirs) > 8 else ""))

    untracked = [e for e in entries if e.git == "untracked" and not e.rel.startswith("data/")]
    L += ["", f"UNTRACKED AND NOT IGNORED, outside data/ ({len(untracked)}): this is where unsaved work hides"]
    L += [f"  {e.rel}  ({human(e.size)})" for e in untracked[:100]] or ["  none"]

    if not hashed:
        L += ["", "DUPLICATES: not searched (--no-hash); run without --no-hash to search"]
    else:
        L += ["", f"DUPLICATES (identical content, 1 KB or more, outside clones/caches): {len(dups)} groups, "
                  f"{human(sum(g[0].size * (len(g) - 1) for g in dups))} reclaimable"]
    for grp in dups[:top]:
        L.append(f"  {human(grp[0].size)} x {len(grp)}: " + "  =  ".join(e.rel for e in grp[:4]) + (" ..." if len(grp) > 4 else ""))

    L += ["", f"LARGEST {top} FILES"]
    L += [f"  {human(e.size):>9s}  {e.rel}  [{e.cls}]" for e in sorted(entries, key=lambda x: -x.size)[:top]]

    L += ["", "NOTE: data/runs, data/signals, data/pipeline, data/llm_cache and data/llm_log.jsonl are never proposed: they cost "
              "free-tier quota or hand-labelling time that cannot be bought back."]
    return L


def write_csvs(root: Path, entries: list[Entry]) -> tuple[Path, Path]:
    out = root / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    files, cands = out / "files.csv", out / "candidates.csv"
    with files.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "bytes", "modified_utc", "git", "class", "category", "reason"])
        for e in entries:
            w.writerow([e.rel, e.size, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(e.mtime)), e.git, e.cls, e.category, e.reason])
    with cands.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "bytes", "class", "category", "reason", "git"])
        for e in entries:
            if e.cls != "keep":
                w.writerow([e.rel, e.size, e.cls, e.category, e.reason, e.git])
    return files, cands


def write_dirs_csv(root: Path, rows: list[tuple]) -> Path:
    out = root / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dirs.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "files_recursive", "bytes_recursive", "kind"])
        w.writerows(rows)
    return path


def find_root(start: Path) -> Path:
    top = _git(start, "rev-parse", "--show-toplevel")
    return Path(top.decode().strip()) if top else start


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="project folder (default: the git root of the current folder)")
    ap.add_argument("--include-env", action="store_true")
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--docker", action="store_true")
    ap.add_argument("--min-age-days", type=float, default=1.0, help="sandbox run folders younger than this are kept")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--tree", type=int, default=2, help="folder tree depth on the console (0 = none; dirs.csv always has all)")
    a = ap.parse_args(argv)
    root = (a.root or find_root(Path.cwd())).resolve()
    if not root.is_dir():
        print(f"not a folder: {root}")
        return 2
    entries, counted, unreadable, empty_dirs = scan(root, a.include_env)
    tracked, untracked = git_state(root)
    classify_all(entries, tracked, untracked, time.time(), a.min_age_days)
    dups = [] if a.no_hash else find_duplicates(root, entries)
    mark_duplicates(dups)
    for line in build_report(root, entries, counted, unreadable, empty_dirs, dups, a.top, a.min_age_days,
                             hashed=not a.no_hash):
        print(line)
    rows = dir_rows(entries, counted, empty_dirs)
    if a.tree > 0:
        print(f"\nFOLDER TREE (depth {a.tree}, largest first, sizes include counted-only folders; {len(rows)} folders in dirs.csv)")
        for line in tree_lines(rows, a.tree):
            print("  " + line)
    if a.docker:
        print()
        for line in docker_report():
            print(line)
    files, cands = write_csvs(root, entries)
    dirs = write_dirs_csv(root, rows)
    print(f"\nfull listing of every file:   {files}\nevery folder, all depths:     {dirs}\n"
          f"removal candidates only:      {cands}\nnothing was changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
