"""Harness fixes for the held-out projects (docs/evaluation.md, "Harness fixes")."""
import subprocess

from src import sandbox


def bug_dir(tmp_path, project, requirements: bytes):
    d = tmp_path / project / "bugs" / "1"
    d.mkdir(parents=True)
    (d / "requirements.txt").write_bytes(requirements)
    return d


def test_utf16_requirements_are_read(tmp_path):
    d = bug_dir(tmp_path, "black", "aiohttp==3.6.2\r\n-e git+x#egg=black\r\nclick==7.1.1\r\n".encode("utf-16"))
    assert sandbox.read_requirements(d) == ["aiohttp==3.6.2", "click==7.1.1"]


def test_project_requirements_apply_only_to_that_project(tmp_path):
    assert "six" in sandbox.read_requirements(bug_dir(tmp_path, "PySnooper", b""))
    assert sandbox.read_requirements(bug_dir(tmp_path, "tornado", b"six==1.0\n")) == ["six==1.0"]
    assert not set(sandbox.PROJECT_REQUIREMENTS) & {"thefuck", "tornado", "httpie"}


def test_tox_runs_as_pytest_and_other_commands_are_unchanged():
    assert sandbox.run_test_script("tox tests/a.py::t\r\n") == "python -m pytest tests/a.py::t\n"
    assert sandbox.run_test_script("python -m unittest -q a.b\n") == "python -m unittest -q a.b\n"


def test_generated_files_are_added_but_never_overwritten(tmp_path):
    sandbox.add_generated_files("black", tmp_path)
    target = tmp_path / "_black_version.py"
    assert target.read_text(encoding="utf-8").startswith("version = ")
    target.write_text("kept", encoding="utf-8")
    sandbox.add_generated_files("black", tmp_path)
    assert target.read_text(encoding="utf-8") == "kept"


def test_moved_requirement_points_at_its_release_tag(tmp_path):
    d = bug_dir(tmp_path, "sanic", b"requests-async==0.5.0\n")
    assert sandbox.read_requirements(d)[0].endswith("/tags/0.5.0.tar.gz")


def test_helper_directories_come_with_the_test_file(tmp_path):
    repo = tmp_path / "PySnooper"
    (repo / "tests").mkdir(parents=True)

    def commit(name):
        (repo / "tests" / name).write_text(name, encoding="utf-8")
        for args in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", name]):
            subprocess.run(["git", "-C", str(repo), *args], check=True)
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    buggy, fixed = commit("test_a.py"), commit("helper.py")
    tree = sandbox.extract_tree(repo, buggy, tmp_path / "out", fixed, ("tests/test_a.py",))
    assert (tree / "tests" / "helper.py").exists()
