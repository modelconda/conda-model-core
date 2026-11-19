"""The generic Python-adapter runner: the runtime side of the adapter protocol.

A descriptor whose ``run`` maps a task to ``python`` hands that task to
``<prefix python> -I -m <module> run|decide|generate <prefix> <weights>``; a Python serve entry
launches ``${PYTHON} -I -m <module> serve ...``. A fake module and descriptor stand in for every
adapter engine, so nothing here depends on a real engine or its recipe.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest
from conda_model_runtime import decision, dispatch
from conda_model_runtime.exceptions import (
    DecisionEngineError,
    DecisionResponseError,
    InvalidPromptError,
)

from tests.helpers import (
    ADAPTER_API_KEY_ENV,
    ADAPTER_ENGINE,
    ADAPTER_MODULE,
    adapter_descriptor,
    adapter_serve_entry,
    install_descriptor,
    install_python,
)
from tests.helpers import pointer as make_pointer

STATE = "Customer: I was charged twice for my order and nobody answers the phone."
RESPONSE = {
    "model": "fake-decider",
    "answers": {
        "department": {
            "type": "choice",
            "choice": "billing",
            "probabilities": {
                "billing": 0.981,
                "technical": 0.0045,
                "shipping": 0.0146,
            },
            "confidence": 0.9047,
            "answer_confidence": 0.981,
        }
    },
    "usage": {"input_tokens": 85, "output_tokens": 0},
}
RUN_TASKS = ["text-generation", "text-to-image"]


class _Adapter:
    """Records each adapter launch in place of ``subprocess.run``."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.status = 0
        self.stdout = ""
        self.error: BaseException | None = None

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(argv, self.status, stdout=self.stdout)


@pytest.fixture
def adapter(monkeypatch) -> _Adapter:
    fake = _Adapter()
    monkeypatch.setattr(dispatch.subprocess, "run", fake)
    return fake


def _handler(prefix, task):
    install_descriptor(prefix, adapter_descriptor(task))
    handler = dispatch._run_handler_for(
        {"engine": ADAPTER_ENGINE, "task": task}, str(prefix)
    )
    assert handler.func is dispatch._run_python_adapter
    return handler


def _request() -> dict:
    return decision.build_request(
        STATE, choices=["department=billing,technical,shipping"]
    )


def _call(handler, prefix, task, value, extra=None):
    """Invoke a run handler with the arguments its task's front ends pass."""
    if task == "text-to-image":
        return handler(str(prefix), "/weights", value, None, extra)
    return handler(str(prefix), "/weights", value, extra)


# --- run and generate ----------------------------------------------------------------------------


@pytest.mark.parametrize("msg_prefix", ["cm", "conda model"])
def test_run_hands_off_to_the_target_python_module(
    tmp_path, adapter, monkeypatch, msg_prefix
):
    python = install_python(tmp_path)
    monkeypatch.setattr(dispatch, "MSG_PREFIX", msg_prefix)
    adapter.status = 7

    status = _handler(tmp_path, "text-generation")(str(tmp_path), "/weights", "hi", [])

    assert status == 7  # the adapter's exit status is forwarded
    [(argv, kwargs)] = adapter.calls
    assert argv == [
        str(python),
        "-I",
        "-m",
        ADAPTER_MODULE,
        "run",
        str(tmp_path),
        "/weights",
        "hi",
    ]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert "stdout" not in kwargs  # the adapter writes to the terminal directly
    assert "shell" not in kwargs
    assert kwargs["env"][dispatch.MSG_PREFIX_ENV] == msg_prefix


def test_run_reports_and_drops_the_passthrough(tmp_path, adapter, capsys):
    install_python(tmp_path)

    handler = _handler(tmp_path, "text-generation")
    assert handler(str(tmp_path), "/w", "hi", ["--temp", "0"]) == 0

    assert f"ignored for {ADAPTER_MODULE}" in capsys.readouterr().err
    assert "--temp" not in adapter.calls[0][0]


@pytest.mark.parametrize("output", [None, "fox.png"])
def test_generate_passes_the_prompt_an_absolute_output_and_the_passthrough(
    tmp_path, adapter, monkeypatch, output
):
    python = install_python(tmp_path / "prefix")
    monkeypatch.chdir(tmp_path)

    handler = _handler(tmp_path / "prefix", "text-to-image")
    status = handler(
        str(tmp_path / "prefix"), "/w", "a red fox", output, ["--seed", "7"]
    )

    assert status == 0
    [(argv, kwargs)] = adapter.calls
    expected = [
        str(python),
        "-I",
        "-m",
        ADAPTER_MODULE,
        "generate",
        str(tmp_path / "prefix"),
        "/w",
        "a red fox",
    ]
    if output:
        expected += ["--output", str(tmp_path / output)]
    assert argv == [*expected, "--seed", "7"]
    assert (
        "stdout" not in kwargs
    )  # the adapter's printed image path reaches the user untouched


@pytest.mark.parametrize("task", RUN_TASKS)
def test_a_failing_adapter_status_is_forwarded_and_reported(
    tmp_path, adapter, capsys, task
):
    install_python(tmp_path)
    adapter.status = 2

    assert _call(_handler(tmp_path, task), tmp_path, task, "fox") == 2
    assert f"{ADAPTER_MODULE} adapter failed (exit status 2)" in capsys.readouterr().err


@pytest.mark.parametrize("task", RUN_TASKS)
def test_a_prompt_with_nul_is_refused_before_launch(tmp_path, adapter, task):
    install_python(tmp_path)

    with pytest.raises(InvalidPromptError):
        _call(_handler(tmp_path, task), tmp_path, task, "a\x00b")
    assert adapter.calls == []


# --- failures before and at launch ---------------------------------------------------------------


@pytest.mark.parametrize("task", [*RUN_TASKS, "decision"])
def test_a_missing_target_python_is_reported_without_launching(
    tmp_path, adapter, capsys, task
):
    handler = _handler(tmp_path, task)

    if task == "decision":
        with pytest.raises(DecisionEngineError, match="^Python not found in "):
            handler(str(tmp_path), "/w", _request(), [])
        assert capsys.readouterr().err == ""  # the front end reports the typed error
    else:
        assert _call(handler, tmp_path, task, "hi") == 1
        assert f"Python not found in {tmp_path}" in capsys.readouterr().err
    assert adapter.calls == []


@pytest.mark.parametrize("task", [*RUN_TASKS, "decision"])
def test_an_adapter_that_cannot_start_is_reported(tmp_path, adapter, capsys, task):
    install_python(tmp_path)
    adapter.error = PermissionError(13, "Permission denied")
    handler = _handler(tmp_path, task)

    if task == "decision":
        with pytest.raises(
            DecisionEngineError, match=f"^could not start {ADAPTER_MODULE}$"
        ) as caught:
            handler(str(tmp_path), "/w", _request(), [])
        assert caught.value.__cause__ is adapter.error
    else:
        assert _call(handler, tmp_path, task, "hi") == 1
        assert f"failed to exec {ADAPTER_MODULE}" in capsys.readouterr().err


# --- decide --------------------------------------------------------------------------------------


@pytest.mark.parametrize("msg_prefix", ["cm", "conda model"])
def test_decide_sends_the_request_as_json_and_prints_a_table(
    tmp_path, adapter, monkeypatch, capsys, msg_prefix
):
    python = install_python(tmp_path)
    monkeypatch.setattr(dispatch, "MSG_PREFIX", msg_prefix)
    adapter.stdout = json.dumps(RESPONSE)
    request = _request()

    assert _handler(tmp_path, "decision")(str(tmp_path), "/weights", request, []) == 0

    [(argv, kwargs)] = adapter.calls
    assert argv == [
        str(python),
        "-I",
        "-m",
        ADAPTER_MODULE,
        "decide",
        str(tmp_path),
        "/weights",
    ]
    assert json.loads(kwargs["input"]) == request
    assert kwargs["stdout"] is subprocess.PIPE
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["env"][dispatch.MSG_PREFIX_ENV] == msg_prefix
    out = capsys.readouterr().out
    assert out.splitlines()[1].split()[:3] == ["department", "billing", "0.98"]


def test_decide_json_prints_the_validated_response(tmp_path, adapter, capsys):
    install_python(tmp_path)
    adapter.stdout = json.dumps(RESPONSE)

    handler = _handler(tmp_path, "decision")
    assert handler(str(tmp_path), "/w", _request(), [], as_json=True) == 0
    assert json.loads(capsys.readouterr().out) == RESPONSE


@pytest.mark.parametrize("status", [1, 2, 3, -15], ids=["1", "2", "3", "SIGTERM"])
def test_a_failed_decision_is_an_engine_error(tmp_path, adapter, capsys, status):
    # The adapter prints its own reason; any non-zero status, including death by a signal, is an
    # engine error that names the adapter.
    install_python(tmp_path)
    adapter.status = status

    with pytest.raises(DecisionEngineError) as caught:
        _handler(tmp_path, "decision")(str(tmp_path), "/w", _request(), [])

    assert str(caught.value) == f"{ADAPTER_MODULE} failed (exit status {status})"
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "body,message",
    [
        ("not json", f"^{ADAPTER_MODULE} returned invalid JSON"),
        ('{"answers": {}}', f"^{ADAPTER_MODULE}: the engine did not answer question"),
    ],
)
def test_decide_rejects_a_bad_response(tmp_path, adapter, capsys, body, message):
    install_python(tmp_path)
    adapter.stdout = body

    with pytest.raises(DecisionResponseError, match=message) as caught:
        _handler(tmp_path, "decision")(str(tmp_path), "/w", _request(), [])

    assert caught.value.__cause__ is not None
    assert capsys.readouterr().out == ""


def test_decide_reports_and_drops_the_passthrough(tmp_path, adapter, capsys):
    install_python(tmp_path)
    adapter.stdout = json.dumps(RESPONSE)

    assert _handler(tmp_path, "decision")(str(tmp_path), "/w", _request(), ["-x"]) == 0

    assert f"ignored for {ADAPTER_MODULE}" in capsys.readouterr().err
    assert "-x" not in adapter.calls[0][0]


# --- serve ---------------------------------------------------------------------------------------


def test_serve_launches_the_adapter_with_the_key_in_its_environment(
    tmp_path, adapter, monkeypatch, capsys
):
    python = install_python(tmp_path)
    install_descriptor(
        tmp_path,
        adapter_descriptor("decision", serve={"decision": adapter_serve_entry()}),
    )
    monkeypatch.setenv(ADAPTER_API_KEY_ENV, "inherited")
    pointer = make_pointer(model_id="decider", engine=ADAPTER_ENGINE, task="decision")

    status = dispatch.serve_model(
        str(tmp_path), pointer, "0.0.0.0", "9000", "secret", ["--ignored"]
    )

    assert status == 0
    [(argv, kwargs)] = adapter.calls
    weights = tmp_path / "share" / "conda-model" / "decider" / "model.gguf"
    assert argv == [
        str(python),
        "-I",
        "-m",
        ADAPTER_MODULE,
        "serve",
        str(tmp_path),
        str(weights),
        "--host",
        "0.0.0.0",
        "--port",
        "9000",
    ]
    assert kwargs["env"][ADAPTER_API_KEY_ENV] == "secret"
    assert os.environ[ADAPTER_API_KEY_ENV] == "inherited"
    err = capsys.readouterr().err
    assert "http://0.0.0.0:9000/v1/systemone" in err
    assert "ignored for fake adapter runtime" in err  # extra_args is false
