import json

import pytest
from conda_model_runtime import cli, decision, dispatch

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
