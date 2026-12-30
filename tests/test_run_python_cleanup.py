import subprocess
import tempfile

import pytest

from agenttune.agentic.tools.builtin.code_tools import RunPythonTool


@pytest.fixture
def scripts_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_run_python_removes_its_script_after_a_timeout(scripts_dir):
    res = RunPythonTool().execute("import time; time.sleep(5)", timeout=1)
    assert res.success is False and res.error == "Timeout exceeded"
    assert list(scripts_dir.iterdir()) == []


def test_run_python_removes_its_script_after_an_error(scripts_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(subprocess, "run", boom)
    res = RunPythonTool().execute("print(1)")
    assert res.success is False and res.error == "cannot start"
    assert list(scripts_dir.iterdir()) == []


def test_run_python_removes_its_script_after_a_normal_run(scripts_dir):
    res = RunPythonTool().execute("print(1)")
    assert res.success is True and res.output.strip() == "1"
    assert list(scripts_dir.iterdir()) == []


def test_run_python_removes_its_script_when_writing_it_fails(scripts_dir):
    res = RunPythonTool().execute(b"not text")  # f.write raises TypeError
    assert res.success is False
    assert list(scripts_dir.iterdir()) == []
