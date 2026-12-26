"""Hosted sandbox backend (src/sandbox_e2b.py): failure policy, offline creation, cleanup, dispatch. No network, no E2B account."""
from __future__ import annotations

import io
import json
import tarfile

import pytest

from src import sandbox, sandbox_e2b


class TimeoutException(Exception):
    """Same class name as e2b's, which is how the backend recognises the outer timeout."""


class _Files:
    def __init__(self, sb):
        self.sb = sb

    def write(self, path, data):
        self.sb.written[path] = data

    def read(self, path):
        if path not in self.sb.outputs:
            raise FileNotFoundError(path)
        return self.sb.outputs[path]


class _Commands:
    def __init__(self, sb):
        self.sb = sb

    def run(self, cmd, **kw):
        self.sb.commands_run.append((cmd, kw))
        if self.sb.run_error is not None and cmd.startswith("bash "):
            raise self.sb.run_error


class FakeSandbox:
    instances: list = []
    create_error = None
    outputs_for_next: dict = {}
    run_error_for_next = None

    @classmethod
    def create(cls, template, allow_internet_access, timeout):
        if cls.create_error is not None:
            raise cls.create_error
        self = cls()
        self.template, self.allow_internet_access, self.timeout = template, allow_internet_access, timeout
        self.written, self.commands_run, self.killed = {}, [], False
        self.outputs, self.run_error = dict(cls.outputs_for_next), cls.run_error_for_next
        self.files, self.commands = _Files(self), _Commands(self)
        cls.instances.append(self)
        return self

    def kill(self):
        self.killed = True


@pytest.fixture(autouse=True)
def _reset():
    FakeSandbox.instances = []
    FakeSandbox.create_error = None
    FakeSandbox.outputs_for_next = {}
    FakeSandbox.run_error_for_next = None


def _tree(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return tmp_path


def _cov(rc, lines=(1, 2), tests=None):
    cov = {"files": {"/src/pkg/m.py": {"executed_lines": list(lines)}}}
    return {"/out/rc": f"{rc}\n", "/out/output.log": "log tail", "/out/cov.json": json.dumps(cov),
            "/out/result.json": json.dumps({"tests": tests or [], "collect_errors": [], "exitstatus": rc})}


def test_pass_result_offline_and_killed(tmp_path):
    FakeSandbox.outputs_for_next = _cov(0)
    r = sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cov", repro="def test_x():\n    pass\n", sandbox_cls=FakeSandbox)
    sb = FakeSandbox.instances[0]
    assert (r.status, r.rc) == ("pass", 0)
    assert r.executed == {"pkg/m.py": [1, 2]}
    assert sb.allow_internet_access is False       # untrusted code never runs with the network on
    assert sb.killed is True
    assert sb.written["/out/run.sh"] == sandbox.RUN_SH
    assert sb.written["/out/sandbox_plugin.py"] == sandbox.SANDBOX_PLUGIN
    names = tarfile.open(fileobj=io.BytesIO(sb.written["/tmp/tree.tgz"])).getnames()
    assert sandbox.REPRO_FILE in names and "pkg/m.py" in names


def test_fail_and_timeout_classification(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    FakeSandbox.outputs_for_next = _cov(1)
    assert sandbox_e2b.run_sandbox_e2b(_tree(tmp_path / "a"), "cov", repro="x", sandbox_cls=FakeSandbox).status == "fail"
    FakeSandbox.outputs_for_next = _cov(137)
    assert sandbox_e2b.run_sandbox_e2b(_tree(tmp_path / "b"), "cov", repro="x", sandbox_cls=FakeSandbox).status == "timeout"


def test_outer_timeout_is_a_timeout_result_and_still_killed(tmp_path):
    FakeSandbox.run_error_for_next = TimeoutException("deadline")
    r = sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cov", repro="x", sandbox_cls=FakeSandbox)
    assert r.status == "timeout" and r.rc is None
    assert FakeSandbox.instances[0].killed is True


def test_create_failure_is_unavailable_not_a_verdict(tmp_path):
    FakeSandbox.create_error = RuntimeError("quota exhausted")
    with pytest.raises(sandbox.SandboxError, match="could not start"):
        sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cov", repro="x", sandbox_cls=FakeSandbox)


def test_infrastructure_fault_is_unavailable_and_killed(tmp_path):
    FakeSandbox.run_error_for_next = RuntimeError("connection reset")
    with pytest.raises(sandbox.SandboxError, match="could not run"):
        sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cov", repro="x", sandbox_cls=FakeSandbox)
    assert FakeSandbox.instances[0].killed is True


def test_missing_key_or_package_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    with pytest.raises(sandbox.SandboxError):       # "not installed" in CI, "no key" locally: both mean unavailable
        sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cov", repro="x")


def test_cmd_mode_writes_the_command(tmp_path):
    FakeSandbox.outputs_for_next = {"/out/rc": "0\n", "/out/output.log": "ok"}
    r = sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "cmd", command="echo hi\n", sandbox_cls=FakeSandbox)
    assert r.status == "pass" and FakeSandbox.instances[0].written["/out/cmd.sh"] == "echo hi\n"


def test_bad_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        sandbox_e2b.run_sandbox_e2b(_tree(tmp_path), "nope", sandbox_cls=FakeSandbox)


def test_run_sandbox_dispatches_e2b_tags_only(tmp_path, monkeypatch):
    seen = {}

    def fake(src_dir, mode, command, repro, pythonpath, timeout):
        seen["args"] = (mode, repro, timeout)
        return "E2B-RESULT"

    monkeypatch.setattr(sandbox_e2b, "run_sandbox_e2b", fake)
    assert sandbox.run_sandbox("e2b:live", tmp_path, "cov", repro="r", timeout=7) == "E2B-RESULT"
    assert seen["args"] == ("cov", "r", 7)


def test_network_off_tests_are_valid_python():
    compile(sandbox_e2b.NETWORK_OFF, "network_off", "exec")


def test_template_script_pins_match_the_sandbox_tooling():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "scripts" / "e2b_build_template.py").read_text(encoding="utf-8")
    assert sandbox.TOOLING[0] == "coverage==7.2.7" and sandbox.TOOLING[1].startswith("pytest==7.4.4")
    assert 'PINS = ["coverage==7.2.7", "pytest==7.4.4"]' in text
