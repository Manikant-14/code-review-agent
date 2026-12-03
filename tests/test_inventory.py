import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import inventory as inv   # noqa: E402

HAS_GIT = subprocess.run(["git", "--version"], capture_output=True).returncode == 0
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git is not available")
NOW = time.time()
DAY = 86400


def entry(rel, size=10, git="untracked", age_days=0.0):
    return inv.Entry(rel, size, NOW - age_days * DAY, git)


def classified(rel, size=10, git="untracked", age_days=0.0, newest=None, min_age=1.0):
    e = entry(rel, size, git, age_days)
    inv.classify(e, newest or {}, NOW, min_age)
    return e


def test_never_proposed_data_and_secrets():
    for rel in ("data/runs/pilot.jsonl", "data/runs/labels.jsonl", "data/runs/handlabel/x.json", "data/signals/static.jsonl",
                "data/pipeline/pilot-cached.jsonl", "data/llm_cache/ab/abcd.json", "data/llm_log.jsonl",
                "data/repos/httpie/.git/HEAD", "data/BugsInPy/projects/x/bugs/1/info", "data/sandbox/env_abc.json"):
        e = classified(rel, git="ignored")
        assert e.cls == "keep", rel
    for rel in (".env", ".env.local"):
        assert classified(rel, git="ignored").category == "secret" and classified(rel).cls == "keep"
    assert classified(".env.example", git="tracked").cls == "keep"
    assert classified(".venv/Lib/x.py", git="ignored").category == "environment"


def test_safe_and_rebuildable_classes():
    for rel in ("src/__pycache__/a.cpython-312.pyc", "tests/.pytest_cache/v/cache/x", ".ruff_cache/0.17/x", "a.pyc",
                "Thumbs.db", ".DS_Store", "notes.txt~", "x.swp", "pkg.egg-info/PKG-INFO", ".coverage"):
        assert classified(rel, git="ignored").cls == "safe", rel
    assert classified("data/sandbox/trees/c-pos/f.py", git="ignored").cls == "rebuildable"
    assert classified("data/sandbox/build/abc/Dockerfile", git="ignored").cls == "rebuildable"
    assert classified("data/work/w1/x.py", git="ignored").cls == "rebuildable"
    assert classified("data/inventory/files.csv", git="ignored").cls == "rebuildable"


def test_sandbox_run_dirs_are_safe_only_when_old_enough():
    old = classified("data/sandbox/runs/0123456789ab/out.log", git="ignored", age_days=5, newest={"0123456789ab": NOW - 5 * DAY})
    new = classified("data/sandbox/runs/ba9876543210/out.log", git="ignored", age_days=5, newest={"ba9876543210": NOW - 0.1 * DAY})
    assert (old.cls, new.cls) == ("safe", "keep") and "5 d old" in old.reason
    odd = classified("data/sandbox/runs/notarunid/out.log", git="ignored")
    assert odd.cls == "keep"          # falls through to sandbox metadata, never proposed


def test_review_class_cases():
    assert classified("data/bakeoff/x.json", git="ignored").cls == "review"
    assert classified("data/mystery.bin", git="ignored").category == "unknown data"
    assert classified("scratch.py").category == "untracked"
    assert classified("old_notes.bak").category == "backup-like"
    assert classified("report - Copy.docx").category == "backup-like"
    assert classified("empty.txt", size=0).category == "empty file"
    assert classified("src/__init__.py", size=0, git="tracked").cls == "keep"
    assert classified("run.log", git="ignored").category == "log"
    assert classified("weird.dat", git="ignored").category == "ignored"
    assert classified("x.dat", git="n/a").category == "other"
    tracked_backup = classified("src/a.py.bak", git="tracked")
    assert (tracked_backup.cls, tracked_backup.reason) == ("review", "tracked but the name looks like a backup or copy")


def test_tracked_files_are_kept_by_folder():
    assert classified("src/a.py", git="tracked").category == "source"
    assert classified("tests/test_a.py", git="tracked").category == "tests"
    assert classified("benchmark/cases/x/meta.json", git="tracked").category == "benchmark"
    assert classified("requirements.txt", git="tracked").category == "project file"


def test_human_sizes():
    assert [inv.human(n) for n in (0, 1023, 1024, 5 * 1024 * 1024, 3 * 1024 ** 3)] == ["0 B", "1023 B", "1.0 KB", "5.0 MB", "3.0 GB"]


# ---------------------------------------------------------------- a messy project on disk

def write(root: Path, rel: str, text: str = "x", age_days: float = 0.0) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if age_days:
        t = time.time() - age_days * DAY
        os.utime(p, (t, t))
    return p


def git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)


@pytest.fixture
def messy(tmp_path):
    r = tmp_path / "proj"
    r.mkdir()
    write(r, ".gitignore", "data/\n.venv/\n__pycache__/\n.env\n")
    write(r, "src/a.py", "print(1)\n")
    write(r, "src/__init__.py", "")
    write(r, "docs/x.md", "# x\n")
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "init")
    write(r, "scratch.py", "tmp = 1\n")                                # untracked, not ignored
    write(r, "notes.bak", "old notes\n")
    write(r, "empty.txt", "")
    write(r, "dup1.txt", "same content here\n" * 100)
    write(r, "dup2.txt", "same content here\n" * 100)
    write(r, "src/__pycache__/a.cpython-312.pyc", "bytecode")
    write(r, ".env", "KEY=secret-value\n")
    write(r, ".venv/lib/x.py", "venv file\n")
    write(r, "data/runs/pilot.jsonl", "{}\n")
    write(r, "data/signals/s.jsonl", "{}\n")
    write(r, "data/llm_cache/ab/abcd.json", "{}")
    write(r, "data/sandbox/runs/0123456789ab/out.log", "log", age_days=5)
    write(r, "data/sandbox/runs/ba9876543210/out.log", "log")
    write(r, "data/sandbox/trees/t/f.py", "x")
    write(r, "data/bakeoff/b.json", "{}")
    write(r, "data/mystery.bin", "?")
    (r / "emptydir").mkdir()
    return r


def run_inventory(root, **kw):
    entries, counted, unreadable, empty_dirs = inv.scan(root, kw.get("include_env", False))
    tracked, untracked = inv.git_state(root)
    inv.classify_all(entries, tracked, untracked, time.time(), 1.0)
    dups = inv.find_duplicates(root, entries)
    inv.mark_duplicates(dups)
    return entries, counted, unreadable, empty_dirs, dups


@needs_git
def test_scan_classifies_a_messy_project_and_never_changes_it(messy):
    before = sorted(str(p.relative_to(messy)) for p in messy.rglob("*") if ".git" not in p.parts)
    entries, counted, unreadable, empty_dirs, dups = run_inventory(messy)
    by = {e.rel: e for e in entries}
    assert ".git" in counted and ".venv" in counted and counted[".venv"][0] == 1
    assert not any(r.startswith((".git/", ".venv/")) for r in by) and "data/inventory/files.csv" not in by
    assert by["src/a.py"].git == "tracked" and by["src/a.py"].cls == "keep"
    assert by["scratch.py"].git == "untracked" and by["scratch.py"].cls == "review"
    assert by["src/__pycache__/a.cpython-312.pyc"].git == "ignored" and by["src/__pycache__/a.cpython-312.pyc"].cls == "safe"
    assert by[".env"].category == "secret" and by[".env"].cls == "keep"
    assert by["notes.bak"].category == "backup-like" and by["empty.txt"].category == "empty file"
    assert by["data/sandbox/runs/0123456789ab/out.log"].cls == "safe"
    assert by["data/sandbox/runs/ba9876543210/out.log"].cls == "keep"
    assert by["data/sandbox/trees/t/f.py"].cls == "rebuildable"
    assert by["data/bakeoff/b.json"].cls == "review" and by["data/mystery.bin"].cls == "review"
    assert [by[p].cls for p in ("data/runs/pilot.jsonl", "data/signals/s.jsonl", "data/llm_cache/ab/abcd.json")] == ["keep"] * 3
    assert empty_dirs == ["emptydir/"]
    assert len(dups) == 1 and [e.rel for e in dups[0]] == ["dup1.txt", "dup2.txt"]
    assert by["dup1.txt"].cls == "review" and by["dup2.txt"].reason == "identical to dup1.txt" and by["dup2.txt"].category == "duplicate"
    assert sorted(str(p.relative_to(messy)) for p in messy.rglob("*") if ".git" not in p.parts) == before


@needs_git
def test_include_env_lists_the_venv(messy):
    entries, counted, *_ = run_inventory(messy, include_env=True)
    assert ".venv" not in counted and any(e.rel == ".venv/lib/x.py" and e.category == "environment" for e in entries)


@needs_git
def test_cli_report_csvs_and_secret_never_printed(messy, capsys):
    assert inv.main(["--root", str(messy)]) == 0
    out = capsys.readouterr().out
    assert "secret-value" not in out
    for needle in ("BY TOP-LEVEL FOLDER", "INSIDE data/", "REMOVAL CANDIDATES (nothing has been deleted)", "scratch.py",
                   "DUPLICATES", "LARGEST", "nothing was changed.", "emptydir/", "git working tree"):
        assert needle in out, needle
    files = (messy / "data" / "inventory" / "files.csv").read_text(encoding="utf-8").splitlines()
    cands = (messy / "data" / "inventory" / "candidates.csv").read_text(encoding="utf-8").splitlines()
    assert files[0] == "path,bytes,modified_utc,git,class,category,reason" and any(l.startswith("src/a.py,") for l in files)
    assert cands[0] == "path,bytes,class,category,reason,git"
    assert any(l.startswith("scratch.py,") for l in cands) and not any(l.startswith("src/a.py,") for l in cands)
    assert not any(l.startswith(("data/runs/", ".env,")) for l in cands)
    # running again does not list its own report files and does not change the project
    assert inv.main(["--root", str(messy), "--no-hash"]) == 0
    assert "data/inventory/files.csv" not in (messy / "data" / "inventory" / "files.csv").read_text(encoding="utf-8")


def test_a_folder_without_git_still_works(tmp_path, capsys):
    write(tmp_path, "a.py", "x")
    write(tmp_path, "data/mystery.bin", "?")
    assert inv.main(["--root", str(tmp_path), "--no-hash"]) == 0
    out = capsys.readouterr().out
    assert "not a repository" in out and "mystery.bin" in out
    assert inv.main(["--root", str(tmp_path / "missing")]) == 2


def test_docker_report_is_read_only_and_tolerates_failure():
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="img:1   1.5GB   2 days ago\n")
    out = inv.docker_report(runner)
    assert [c[:2] for c in calls] == [["docker", "system"], ["docker", "images"]]
    assert "docker images:" in out and any("1.5GB" in l for l in out)
    assert inv.docker_report(lambda cmd, **kw: SimpleNamespace(returncode=1, stdout=""))[0].startswith("docker system df: failed")

    def missing(cmd, **kw):
        raise FileNotFoundError("docker")
    assert "not available" in inv.docker_report(missing)[0]


@needs_git
def test_duplicate_copies_in_data_are_proposed_but_sandbox_outputs_are_not(messy):
    big = '{"run_id": "r"}\n' * 100
    write(messy, "data/runs/pilot.jsonl", big)
    write(messy, "data/runs/pilot_copy.jsonl", big)                          # a copy of data/runs/pilot.jsonl
    entries, *_rest, dups = run_inventory(messy)
    by = {e.rel: e for e in entries}
    copy = by["data/runs/pilot_copy.jsonl"]
    names = [[e.rel for e in g] for g in dups]
    assert ["data/runs/pilot.jsonl", "data/runs/pilot_copy.jsonl"] in names
    assert by["data/runs/pilot_copy.jsonl"].cls == "review" and by["data/runs/pilot.jsonl"].cls == "keep"
    assert not any("data/sandbox/" in e.rel for g in dups for e in g)


@needs_git
def test_tiny_identical_files_are_not_duplicates(messy):
    entries, *_rest, dups = run_inventory(messy)
    assert all(e.size >= 1024 for g in dups for e in g)          # "{}" files in data/runs and data/signals are ignored


def test_dir_rows_are_recursive_and_include_counted_only_and_empty_folders():
    entries = [inv.Entry("data/work/a/x.py", 100, 0), inv.Entry("data/work/b/y.py", 50, 0), inv.Entry("top.py", 5, 0)]
    rows = inv.dir_rows(entries, {"data/work/a/.git": (28, 7000)}, ["data/work/empty/", "emptytop/"])
    got = {p: (n, b, k) for p, n, b, k in rows}
    assert got["data"] == (30, 7150, "listed") and got["data/work"] == (30, 7150, "listed")
    assert got["data/work/a"] == (29, 7100, "listed") and got["data/work/b"] == (1, 50, "listed")
    assert got["data/work/a/.git"] == (28, 7000, "counted_only")
    assert got["data/work/empty"] == (0, 0, "empty") and got["emptytop"] == (0, 0, "empty")
    assert "top.py" not in got and [r[0] for r in rows] == sorted(r[0] for r in rows)


def test_tree_lines_depth_order_and_cap():
    rows = [("data", 3, 300, "listed"), ("data/big", 2, 250, "listed"), ("data/small", 1, 50, "listed"),
            ("data/big/inner", 2, 250, "listed"), ("data/big/.git", 1, 10, "counted_only"), ("src", 1, 10, "listed")]
    one = inv.tree_lines(rows, depth=1)
    assert one == ["data/  3 files, 300 B", "src/  1 files, 10 B"]
    two = inv.tree_lines(rows, depth=2)
    assert two[1].strip().startswith("big/") and two[2].strip().startswith("small/") and len(two) == 4
    three = inv.tree_lines(rows, depth=3)
    assert any("[counted only]" in l for l in three) and any(l.startswith("    inner/") for l in three)
    capped = inv.tree_lines(rows, depth=2, per_parent=1)
    assert any("... 1 more folders" in l and "dirs.csv" in l for l in capped)


def test_counted_lines_group_repeated_folders():
    counted = {".git": (637, 700_000), ".venv": (11003, 150_000_000), "data/repos/a/.git": (28, 7_000_000),
               "data/repos/b/.git": (28, 4_000_000), "data/BugsInPy/.git": (29, 900_000)}
    lines = inv.counted_lines(counted)
    assert any("data/repos/*/.git/  2 folders, 56 files" in l for l in lines)
    assert any(".venv/  11003 files" in l for l in lines) and any("data/BugsInPy/.git/  29 files" in l for l in lines)
    assert len(lines) == 4


@needs_git
def test_cli_lists_every_folder_and_the_real_footprint(messy, capsys):
    assert inv.main(["--root", str(messy), "--no-hash", "--tree", "3"]) == 0
    out = capsys.readouterr().out
    assert "on disk including the counted-only folders" in out and "FOLDER TREE (depth 3" in out
    assert "every folder, all depths:" in out
    rows = (messy / "data" / "inventory" / "dirs.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "path,files_recursive,bytes_recursive,kind"
    assert "emptydir,0,0,empty" in rows and any(r.startswith(".venv,") and r.endswith(",counted_only") for r in rows)
    assert any(r.startswith("data/sandbox/runs/0123456789ab,") for r in rows)
    assert inv.main(["--root", str(messy), "--no-hash", "--tree", "0"]) == 0
    assert "FOLDER TREE" not in capsys.readouterr().out


def test_quarantine_folder_is_recognised():
    e = classified("data/_quarantine/20261203-153000/data/work/x/f.py", git="ignored")
    assert (e.category, e.cls) == ("quarantine", "safe") and "erase.py" in e.reason


@needs_git
def test_no_hash_says_the_duplicate_search_was_skipped(messy, capsys):
    assert inv.main(["--root", str(messy), "--no-hash"]) == 0
    out = capsys.readouterr().out
    assert "DUPLICATES: not searched (--no-hash)" in out and "0 groups" not in out
    assert inv.main(["--root", str(messy)]) == 0
    assert "DUPLICATES (identical content" in capsys.readouterr().out
