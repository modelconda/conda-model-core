import json

import pytest
from conda_model_runtime import cli, decision, dispatch

from tests.helpers import (
    ADAPTER_ENGINE,
    adapter_descriptor,
    adapter_serve_entry,
    install_descriptor,
)

STATE = "Customer: I was charged twice for my order and nobody answers the phone."


@pytest.fixture
def decision_pointer(monkeypatch):
    pointer = {"model_id": "laya-en-421m", "task": "decision", "engine": "laya-engine"}
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))
    monkeypatch.setattr(
        dispatch, "_run_handler_for", lambda pointer, prefix: lambda *a, **k: 0
    )
    return pointer


def test_cm_decide_validates_before_materializing(
    decision_pointer, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli,
        "_ensure_present",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )
    assert (
        cli._cmd_decide("/p", "laya-en-421m", ["state", "--choice", "d=a,a"], []) == 2
    )
    assert cli._cmd_decide("/p", "laya-en-421m", ["--choice", "d=a,b"], []) == 2
    err = capsys.readouterr().err
    assert "cm decide: question 'd': the option 'a' appears twice" in err
    assert "a decision needs a state" in err
    assert "usage:  cm decide laya-en-421m" in err


def test_laya_decide_refuses_noul_keys_that_differ_only_in_case(
    decision_pointer, monkeypatch, capsys, tmp_path
):
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "refund": {
                    "type": "noul",
                    "instructions": "The customer wants a refund.",
                    "criteria": {
                        "true": "asks for money back",
                        "TRUE": "anything else",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "_ensure_present",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not materialize")),
    )
    assert (
        cli._cmd_decide(
            "/p", "laya-en-421m", [STATE, "--questions", str(questions)], []
        )
        == 2
    )
    assert (
        "cm decide: question 'refund': criteria keys are case-insensitive, so 'true' and 'TRUE' are the same key; give each key once"
        in capsys.readouterr().err
    )


def test_cm_decide_hands_the_request_to_the_handler(decision_pointer, monkeypatch):
    calls = []

    def handler(prefix, weights, request, extra, *, as_json=False, model=None):
        calls.append((prefix, weights, request, extra, as_json, model))
        return 0

    monkeypatch.setattr(dispatch, "_run_handler_for", lambda pointer, prefix: handler)
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/weights")
    tokens = [STATE, "--choice", "department=billing,technical,shipping", "--json"]
    assert cli._cmd_decide("/p", "laya-en-421m", tokens, ["-x"]) == 0
    request = decision.build_request(
        STATE, choices=["department=billing,technical,shipping"]
    )
    assert calls == [("/p", "/weights", request, ["-x"], True, "laya-en-421m")]


def test_cm_run_on_a_decision_model_routes_to_decide(tmp_path, monkeypatch):
    from tests.helpers import pointer

    model_dir = tmp_path / "share" / "conda-model" / "laya-en-421m"
    model_dir.mkdir(parents=True)
    (model_dir / "conda-model.json").write_text(
        json.dumps(
            pointer(model_id="laya-en-421m", task="decision", engine="laya-engine")
        ),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(cli, "_self_prefix", lambda: str(tmp_path))
    monkeypatch.setattr(
        cli, "_cmd_decide", lambda *args: calls.append(("decide", *args)) or 5
    )
    monkeypatch.setattr(
        cli, "_cmd_run", lambda *args: calls.append(("run", *args)) or 6
    )

    assert cli.main(["run", "laya-en-421m", "hi", "--choice", "d=a,b"]) == 5
    assert cli.main(["decide", "laya-en-421m", "hi", "--", "-x"]) == 5
    assert cli.main(["run", "other-model", "hi"]) == 6
    assert calls == [
        ("decide", str(tmp_path), "laya-en-421m", ["hi", "--choice", "d=a,b"], []),
        ("decide", str(tmp_path), "laya-en-421m", ["hi"], ["-x"]),
        ("run", str(tmp_path), "other-model", "hi", []),
    ]


def test_cm_decide_refuses_a_text_model(monkeypatch, capsys):
    pointer = {"task": "text-generation", "engine": "llamacpp-engine"}
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))

    assert cli._cmd_decide("/p", "qwen", ["hi", "--choice", "d=a"], []) == 2
    assert "not a decision model" in capsys.readouterr().err


@pytest.fixture
def image_model(monkeypatch, tmp_path):
    pointer = {
        "model_id": "tiny-image",
        "task": "text-to-image",
        "engine": "diffusers-engine",
    }
    calls = []
    monkeypatch.setattr(cli, "_self_prefix", lambda: str(tmp_path))
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))
    monkeypatch.setattr(cli, "_pointer_task", lambda prefix, model: "text-to-image")
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/w")
    monkeypatch.setattr(
        dispatch,
        "_run_handler_for",
        lambda pointer, prefix: lambda *args: calls.append(args) or 0,
    )
    return calls


@pytest.mark.parametrize(
    "argv,output,prompt",
    [
        (["run", "tiny-image", "a", "red", "fox"], None, "a red fox"),
        (["run", "tiny-image", "a", "fox", "-o", "fox.png"], "fox.png", "a fox"),
        (["run", "tiny-image", "--output", "x.png", "fox"], "x.png", "fox"),
        (["run", "tiny-image", "fox", "--output=y.png"], "y.png", "fox"),
    ],
)
def test_cm_run_passes_prompt_and_output(image_model, argv, output, prompt):
    assert cli.main(argv) == 0
    assert image_model == [(cli._self_prefix(), "/w", prompt, output, [])]


def test_cm_run_forwards_the_passthrough(image_model):
    assert cli.main(["run", "tiny-image", "fox", "--", "--seed", "7"]) == 0
    assert image_model[0][-1] == ["--seed", "7"]


@pytest.mark.parametrize(
    "argv,message",
    [
        (["run", "tiny-image", "fox", "-o"], "-o needs a file path"),
        (
            ["run", "tiny-image", "fox", "-o", "a.png", "-o", "b.png"],
            "give -o/--output once",
        ),
        (["run", "tiny-image"], "needs a prompt"),
    ],
)
def test_cm_run_usage_errors(image_model, capsys, argv, message):
    assert cli.main(argv) == 2
    assert message in capsys.readouterr().err
    assert image_model == []


def test_take_output_only_runs_for_image_models_so_text_prompts_keep_their_words(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(cli, "_pointer_task", lambda prefix, model: "text-generation")
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra, output=None: (
            seen.append((prompt, output)) or 0
        ),
    )

    assert cli.main(["run", "chat-model", "explain", "-o", "flags"]) == 0
    assert seen == [("explain -o flags", None)]


# --- chat and serve on Python-adapter engines, resolved from an installed descriptor -------------


def _adapter_model(monkeypatch, tmp_path, task, **descriptor):
    """Install a fake adapter descriptor and a pointer for model ``m`` with ``task``."""
    install_descriptor(tmp_path, adapter_descriptor(task, **descriptor))
    pointer = {"model_id": "m", "task": task, "engine": ADAPTER_ENGINE}
    monkeypatch.setattr(cli, "_self_prefix", lambda: str(tmp_path))
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))
    return pointer


def test_cm_chat_on_a_run_only_adapter_points_at_run(monkeypatch, capsys, tmp_path):
    _adapter_model(monkeypatch, tmp_path, "text-generation")

    assert cli._cmd_chat(str(tmp_path), "m", []) == 2
    err = capsys.readouterr().err
    assert "cm run" in err
    assert "serve" not in err  # the engine declares no serve path


def test_cm_chat_and_serve_refuse_an_image_model_with_a_run_hint(
    monkeypatch, capsys, tmp_path
):
    _adapter_model(monkeypatch, tmp_path, "text-to-image")

    assert cli.main(["chat", "m"]) == 2
    err = capsys.readouterr().err
    assert "text-to-image model -- there's no chat mode" in err
    assert 'cm run m "a red fox in snow"' in err

    assert cli.main(["serve", "m"]) == 1
    err = capsys.readouterr().err
    assert "has no serve path here" in err
    assert "cm run m" in err


def test_cm_decide_and_serve_report_a_missing_adapter_python(
    monkeypatch, capsys, tmp_path
):
    _adapter_model(
        monkeypatch, tmp_path, "decision", serve={"decision": adapter_serve_entry()}
    )
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/weights")
    prefix = str(tmp_path)

    assert cli._cmd_decide(prefix, "m", [STATE, "--choice", "d=a,b"], []) == 1
    assert cli._cmd_serve(prefix, "m", "127.0.0.1", "8080", None, []) == 1
    err = capsys.readouterr().err
    assert f"cm decide: Python not found in {prefix}" in err
    assert f"cm serve: Python not found in {prefix}" in err


def test_cm_serves_a_decision_model(monkeypatch, tmp_path):
    _adapter_model(
        monkeypatch, tmp_path, "decision", serve={"decision": adapter_serve_entry()}
    )
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/w")
    calls = []

    def server(prefix, pointer, host, port, api_key, extra):
        calls.append((prefix, pointer["model_id"], host, port, api_key, extra))
        return 0

    monkeypatch.setattr(dispatch, "serve_model", server)

    assert cli._cmd_serve(str(tmp_path), "m", "127.0.0.1", "8080", "k", ["-x"]) == 0
    assert calls == [(str(tmp_path), "m", "127.0.0.1", "8080", "k", ["-x"])]
