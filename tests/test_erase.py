import builtins
import hashlib
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import erase   # noqa: E402

HAS_GIT = subprocess.run(["git", "--version"], capture_output=True).returncode == 0
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git is not available")
DAY = 86400


def write(root: Path, rel: str, text: str = "x", age_days: float = 0.0) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if age_days:
        t = time.time() - age_days * DAY
        os.utime(p, (t, t))
    return p


def snapshot(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if ".git" in p.relative_to(root).parts[:1]:
            continue
        rel = p.relative_to(root).as_posix()
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "<dir>"
    return out


@pytest.fixture
def proj(tmp_path):
    r = tmp_path / "proj"
    r.mkdir()
    write(r, "requirements.txt", "pydantic\n")
    write(r, "src/a.py", "print(1)\n")
    write(r, "docs/x.md", "# x\n")
    write(r, ".gitignore", "data/\n.env\n__pycache__/\n")
    if HAS_GIT:
        for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "i"]):
            subprocess.run(["git", "-C", str(r), *args], check=True, capture_output=True)
    # removable
    write(r, "data/work/a-buggy/src/x.py", "x" * 100)
    pack = write(r, "data/work/a-buggy/.git/objects/pack/p.pack", "P" * 5000)
    os.chmod(pack, stat.S_IREAD)                                             # read-only, as git writes packs
    write(r, "data/work/a-out/pip.log", "log")
    write(r, "data/sandbox/trees/t1/f.py", "x" * 50)
    write(r, "data/sandbox/build/b1/Dockerfile", "FROM x")
    write(r, "data/sandbox/runs/0123456789ab/out.log", "old", age_days=5)
    os.utime(r / "data/sandbox/runs/0123456789ab", (time.time() - 5 * DAY,) * 2)
    write(r, "data/sandbox/runs/ba9876543210/out.log", "new")
    write(r, "data/repos/proj/__pycache__/m.pyc", "bytecode")
    write(r, "src/__pycache__/a.pyc", "bytecode")
    write(r, "tests/.pytest_cache/v/x", "c")
    write(r, "Thumbs.db", "junk")
    # protected or never proposed
    write(r, "data/repos/proj/m.py", "keep")
    write(r, "data/runs/pilot.jsonl", "{}\n")
    write(r, "data/signals/s.jsonl", "{}\n")
    write(r, "data/pipeline/p.jsonl", "{}\n")
    write(r, "data/llm_cache/ab/x.json", "{}")
    write(r, "data/BugsInPy/projects/x/info", "i")
    write(r, "data/sandbox/env_abc.json", "{}")
    write(r, ".env", "KEY=v\n")
    write(r, "demo_results.py", "print('demo')\n")
    (r / "sample_repo").mkdir()
    yield r
    for p in r.rglob("*"):                                                   # let tmp_path clean up read-only files
        try:
            os.chmod(p, stat.S_IRWXU)
        except OSError:
            pass


def rels(units):
    return {u.rel: u for u in units}


def test_find_units_picks_exactly_the_regenerable_things(proj):
    u = rels(erase.find_units(proj))
    assert set(u) == {"data/work/a-buggy", "data/work/a-out", "data/sandbox/trees/t1", "data/sandbox/build/b1",
                      "data/sandbox/runs/0123456789ab", "data/repos/proj/__pycache__", "src/__pycache__",
                      "tests/.pytest_cache", "Thumbs.db"}
    assert u["data/work/a-buggy"].cls == "rebuildable" and u["data/work/a-buggy"].bytes >= 5100      # includes the nested .git
    assert u["data/work/a-buggy"].files == 2
    assert u["data/sandbox/runs/0123456789ab"].cls == "safe" and "5 d old" in u["data/sandbox/runs/0123456789ab"].reason
    assert u["Thumbs.db"].is_dir is False and u["src/__pycache__"].is_dir is True
    assert "data/sandbox/runs/ba9876543210" not in u                       # too recent
    assert not any(r.startswith(("data/runs", "data/signals", "data/pipeline", "data/llm_cache", "data/BugsInPy"))
                   for r in u) and "data/repos/proj/m.py" not in u and "data/sandbox/env_abc.json" not in u
    assert [x.cls for x in erase.find_units(proj, ("safe",))] == ["safe"] * 5
    assert {x.cls for x in erase.find_units(proj, ("rebuildable",))} == {"rebuildable"}
    assert "data/sandbox/runs/ba9876543210" in rels(erase.find_units(proj, min_age_days=0.0))


def test_plan_changes_nothing_and_says_so(proj, capsys):
    before = snapshot(proj)
    assert erase.main(["--root", str(proj), "plan"]) == 0
    out = capsys.readouterr().out
    assert "nothing has been moved" in out and "sizes include nested .git folders" in out and "TOTAL: 9 items" in out
    assert erase.main(["--root", str(proj), "plan", "--classes", "safe"]) == 0
    assert "TOTAL: 5 items" in capsys.readouterr().out
    assert snapshot(proj) == before and not (proj / "data" / "_quarantine").exists()


def test_apply_moves_units_to_quarantine_and_leaves_everything_else(proj, capsys):
    before = snapshot(proj)
    units = erase.find_units(proj)
    moved_rels = [u.rel for u in units]
    assert erase.main(["--root", str(proj), "apply", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "moved 9 items" in out and "restore " in out
    (batch,) = [b[0] for b in erase.list_batches(proj)]
    q = proj / "data" / "_quarantine" / batch
    assert (q / "data/work/a-buggy/.git/objects/pack/p.pack").exists() and (q / "Thumbs.db").exists()
    assert not (proj / "data/work/a-buggy").exists() and not (proj / "Thumbs.db").exists()
    lines = erase.read_log(q)
    assert len(lines) == 9 and {l["rel"] for l in lines} == set(moved_rels)
    expected = {k: v for k, v in before.items() if not any(k == r or k.startswith(r + "/") for r in moved_rels)}
    after = {k: v for k, v in snapshot(proj).items() if not k.startswith("data/_quarantine")}
    assert after == expected                                                 # everything not moved is byte-identical
    for rel in ("src/a.py", "data/runs/pilot.jsonl", "data/signals/s.jsonl", "data/pipeline/p.jsonl", "data/llm_cache/ab/x.json",
                "data/BugsInPy/projects/x/info", "data/sandbox/env_abc.json", ".env", "data/repos/proj/m.py",
                "data/sandbox/runs/ba9876543210/out.log", "demo_results.py", "requirements.txt"):
        assert (proj / rel).exists(), rel
    assert erase.find_units(proj) == []                                      # the quarantine itself is never a candidate
    assert erase.main(["--root", str(proj), "apply", "--yes"]) == 0 and "nothing to move" in capsys.readouterr().out


def test_restore_puts_everything_back_identically(proj, capsys):
    before = snapshot(proj)
    erase.main(["--root", str(proj), "apply", "--yes"])
    (batch,) = [b[0] for b in erase.list_batches(proj)]
    assert erase.main(["--root", str(proj), "restore", batch]) == 0
    assert "restored 9 items" in capsys.readouterr().out
    assert snapshot(proj) == before and not (proj / "data" / "_quarantine").exists()


def test_restore_never_overwrites_and_keeps_what_it_could_not_restore(proj, capsys):
    erase.main(["--root", str(proj), "apply", "--yes"])
    (batch,) = [b[0] for b in erase.list_batches(proj)]
    write(proj, "Thumbs.db", "a NEW file with the old name")
    assert erase.main(["--root", str(proj), "restore", batch]) == 1
    out = capsys.readouterr().out
    assert "restored 8 items" in out and "Thumbs.db: something already exists" in out
    assert (proj / "Thumbs.db").read_text() == "a NEW file with the old name"
    assert (proj / "data" / "_quarantine" / batch / "Thumbs.db").read_text() == "junk"
    assert [e["rel"] for e in erase.read_log(proj / "data" / "_quarantine" / batch)] == ["Thumbs.db"]
    (proj / "Thumbs.db").unlink()
    assert erase.main(["--root", str(proj), "restore", batch]) == 0 and not erase.list_batches(proj)


def test_restore_and_purge_reject_bad_batch_names(proj, capsys):
    for argv in (["restore", "..\\.."], ["restore", "nope"], ["purge", "../x", "--apply", "--yes"], ["purge", "20260101-000000"]):
        assert erase.main(["--root", str(proj), *argv]) == 2
        assert "error:" in capsys.readouterr().out
    assert (proj / "src" / "a.py").exists()


def test_purge_is_a_dry_run_until_applied_and_handles_read_only_files(proj, capsys):
    erase.main(["--root", str(proj), "apply", "--yes"])
    (batch,) = [b[0] for b in erase.list_batches(proj)]
    capsys.readouterr()
    assert erase.main(["--root", str(proj), "purge", "--all"]) == 0
    out = capsys.readouterr().out
    assert f"would delete data/_quarantine/{batch}" in out and "dry run: nothing was deleted" in out
    assert (proj / "data" / "_quarantine" / batch).exists()
    assert erase.main(["--root", str(proj), "purge", batch, "--apply", "--yes"]) == 0
    assert "deleted 1 of 1 batches" in capsys.readouterr().out
    assert not (proj / "data" / "_quarantine").exists() and (proj / "data" / "runs" / "pilot.jsonl").exists()
    assert erase.main(["--root", str(proj), "purge"]) == 2 and "name a batch or use --all" in capsys.readouterr().out


def test_confirmation_is_required_without_yes(proj, monkeypatch, capsys):
    monkeypatch.setattr(builtins, "input", lambda prompt="": "no")
    assert erase.main(["--root", str(proj), "apply"]) == 2
    assert "aborted: nothing was moved" in capsys.readouterr().out and (proj / "data/work/a-buggy").exists()

    def eof(prompt=""):
        raise EOFError
    monkeypatch.setattr(builtins, "input", eof)
    assert erase.main(["--root", str(proj), "apply"]) == 2 and (proj / "data/work/a-buggy").exists()
    monkeypatch.setattr(builtins, "input", lambda prompt="": "MOVE")
    assert erase.main(["--root", str(proj), "apply"]) == 0 and not (proj / "data/work/a-buggy").exists()
    monkeypatch.setattr(builtins, "input", lambda prompt="": "yes")
    assert erase.main(["--root", str(proj), "purge", "--all", "--apply"]) == 2          # needs DELETE, not yes
    assert erase.list_batches(proj)


def test_one_unit_that_cannot_move_is_reported_and_the_rest_still_move(proj, monkeypatch, capsys):
    real = os.replace

    def flaky(src, dst):
        if str(src).endswith("a-out"):
            raise PermissionError("in use by another process")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    assert erase.main(["--root", str(proj), "apply", "--yes"]) == 1
    out = capsys.readouterr().out
    assert "moved 8 items" in out and "NOT moved: data/work/a-out: PermissionError" in out
    assert (proj / "data/work/a-out/pip.log").exists() and not (proj / "data/work/a-buggy").exists()


def test_nothing_moved_leaves_no_empty_batch(proj, monkeypatch, capsys):
    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("locked")))
    assert erase.main(["--root", str(proj), "apply", "--yes"]) == 1
    assert erase.list_batches(proj) == [] and not (proj / "data" / "_quarantine").exists()


@needs_git
def test_include_accepts_untracked_files_and_empty_folders_only(proj, capsys):
    units = erase.resolve_includes(proj, ["demo_results.py", "sample_repo"])
    assert [(u.rel, u.is_dir, u.cls) for u in units] == [("demo_results.py", False, "review"), ("sample_repo", True, "review")]
    for bad, text in (("src/a.py", "protected"), ("requirements.txt", "protected"), ("data/runs/pilot.jsonl", "protected"),
                      (".env", "protected"), ("data/repos/proj/m.py", "protected"), ("../outside", "outside"),
                      ("missing.txt", "does not exist"), ("data/sandbox/runs/ba9876543210", "not empty")):
        with pytest.raises(erase.PlanError, match=text):
            erase.resolve_includes(proj, [bad])
    write(proj, "tracked_extra.py", "t = 1\n")
    subprocess.run(["git", "-C", str(proj), "add", "tracked_extra.py"], check=True, capture_output=True)
    with pytest.raises(erase.PlanError, match="tracked by git"):
        erase.resolve_includes(proj, ["tracked_extra.py"])
    assert erase.main(["--root", str(proj), "apply", "--yes", "--classes", "safe", "--include", "demo_results.py",
                       "--include", "sample_repo"]) == 0
    assert not (proj / "demo_results.py").exists() and not (proj / "sample_repo").exists()
    (batch,) = [b[0] for b in erase.list_batches(proj)]
    assert (proj / "data/_quarantine" / batch / "demo_results.py").read_text() == "print('demo')\n"
    assert erase.main(["--root", str(proj), "restore", batch]) == 0
    assert (proj / "demo_results.py").exists() and (proj / "sample_repo").is_dir()


def test_batches_listing(proj, capsys):
    assert erase.main(["--root", str(proj), "batches"]) == 0 and "quarantine is empty" in capsys.readouterr().out
    erase.main(["--root", str(proj), "apply", "--yes"])
    capsys.readouterr()
    assert erase.main(["--root", str(proj), "batches"]) == 0
    assert "9 items" in capsys.readouterr().out
