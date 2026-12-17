import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conda_model_core import dispatch
from conda_model_core.exceptions import EngineDescriptorError
from tests.helpers import pointer as make_pointer


def _file(prefix, directory, name):
    path = prefix / directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _windows(monkeypatch):
    monkeypatch.setattr(
        dispatch, "os", SimpleNamespace(name="nt", path=os.path, environ=os.environ)
    )


def _descriptor(binary="runner"):
    return {
        "schema_version": 1,
        "engine": "test-engine",
        "runtime": "test-runtime",
        "serve": {
            "text-generation": {
                "binary": binary,
                "args": [
                    "--model",
                    "${WEIGHTS}",
                    "--host",
                    "${HOST}",
                    "--port",
                    "${PORT}",
                ],
                "protocol": "openai",
                "endpoint": "/v1",
                "auth": {"flag": "--api-key"},
            }
        },
    }


def _install(prefix, descriptor):
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / "test-engine"
        / "conda-model-engine.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")


def _pointer():
    return make_pointer(
        model_id="test-model",
        engine="test-engine",
        engine_args=["--label", "x & injected"],
    )


def _no_launch(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a Windows batch wrapper must not be launched")

    monkeypatch.setattr(dispatch.subprocess, "run", forbidden)
    monkeypatch.setattr(dispatch.subprocess, "Popen", forbidden)


@pytest.mark.parametrize("suffix", [".bat", ".cmd", ".BAT", ".CmD"])
@pytest.mark.parametrize("explicit", [False, True], ids=["lookup", "explicit"])
def test_windows_refuses_batch_wrappers(
    tmp_path, monkeypatch, capsys, suffix, explicit
):
    wrapper = _file(tmp_path, "Scripts", "runner" + suffix)
    _windows(monkeypatch)
    name = wrapper.name if explicit else "runner"
    if not explicit and suffix not in (".bat", ".cmd") and os.name != "nt":
        pytest.skip("case-insensitive filesystem required for implicit lookup")
    assert dispatch._executable(str(tmp_path), name) is None
    assert "refusing to execute Windows batch wrapper" in capsys.readouterr().err


@pytest.mark.parametrize("suffix", [".bat", ".cmd", ".BAT", ".CmD"])
def test_explicit_batch_name_cannot_resolve_appended_executable(
    tmp_path, monkeypatch, capsys, suffix
):
    _file(tmp_path, "Scripts", "runner" + suffix + ".exe")
    _windows(monkeypatch)
    assert dispatch._executable(str(tmp_path), "runner" + suffix) is None
    assert "refusing to execute Windows batch wrapper" in capsys.readouterr().err


def test_windows_prefers_later_native_executable_to_wrapper(
    tmp_path, monkeypatch, capsys
):
    _file(tmp_path, "Library/bin", "runner.bat")
    executable = _file(tmp_path, "Scripts", "runner.exe")
    _windows(monkeypatch)
    assert dispatch._executable(str(tmp_path), "runner") == str(executable)
    assert not capsys.readouterr().err


def test_windows_python_lookup_refuses_wrapper_and_prefers_root_python(
    tmp_path, monkeypatch, capsys
):
    _file(tmp_path, "Scripts", "python.cmd")
    _windows(monkeypatch)
    assert dispatch._python_executable(str(tmp_path)) is None
    assert "batch wrapper" in capsys.readouterr().err
    executable = _file(tmp_path, ".", "python.exe")
    assert dispatch._python_executable(str(tmp_path)) == str(executable)
    assert not capsys.readouterr().err


@pytest.mark.parametrize("binary", ["runner", "runner.CmD", "${PYTHON}"])
def test_serve_refuses_wrappers_before_subprocess(
    tmp_path, monkeypatch, capsys, binary
):
    descriptor = _descriptor(binary)
    _install(tmp_path, descriptor)
    wrapper = (
        "python.cmd"
        if binary == "${PYTHON}"
        else ("runner.cmd" if binary == "runner" else binary)
    )
    _file(tmp_path, "Scripts", wrapper)
    _windows(monkeypatch)
    _no_launch(monkeypatch)
    with pytest.raises(EngineDescriptorError, match="not found") as caught:
        dispatch.serve_model(
            str(tmp_path),
            _pointer(),
            "x & injected",
            "8000",
            "key & injected",
            ["--extra", "x & injected"],
        )
    assert caught.value.engine == "test-engine"
    assert "batch wrapper" in capsys.readouterr().err


def test_native_serve_keeps_shell_metacharacters_literal(tmp_path, monkeypatch):
    _install(tmp_path, _descriptor())
    executable = _file(tmp_path, "Scripts", "runner.exe")
    _windows(monkeypatch)
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **kwargs: (
            calls.append((argv, kwargs)) or SimpleNamespace(returncode=0)
        ),
    )
    assert (
        dispatch.serve_model(
            str(tmp_path),
            _pointer(),
            "host & value",
            "8000",
            "key & value",
            ["extra & value"],
        )
        == 0
    )
    argv, kwargs = calls[0]
    assert argv[0] == str(executable)
    assert "host & value" in argv
    assert "key & value" in argv
    assert "x & injected" in argv
    assert argv[-1] == "extra & value"
    assert not kwargs.get("shell", False)


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows process execution")
def test_real_windows_batch_wrapper_never_creates_marker(tmp_path):
    marker = tmp_path / "injected.txt"
    wrapper = tmp_path / "Scripts" / "runner.cmd"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(f'@echo off\r\n>"{marker}" echo launched\r\n', encoding="utf-8")
    _install(tmp_path, _descriptor())
    script = (
        "from conda_model_core import dispatch\n"
        "from conda_model_core.exceptions import EngineDescriptorError\n"
        f"pointer = {_pointer()!r}\n"
        "try:\n"
        f"    dispatch.serve_model({str(tmp_path)!r}, pointer, 'localhost', '8000', None)\n"
        "except EngineDescriptorError:\n"
        "    raise SystemExit(3)\n"
        "raise SystemExit(0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 3
    assert "batch wrapper" in result.stderr
    assert not marker.exists()
