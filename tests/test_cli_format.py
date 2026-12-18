import json

import pytest

from conda_model_core import cli
from tests.helpers import pointer


@pytest.fixture
def prefix(tmp_path, monkeypatch):
    def install(model, **overrides):
        directory = tmp_path / "share" / "conda-model" / model
        directory.mkdir(parents=True)
        data = pointer(model_id=model, **overrides)
        (directory / "conda-model.json").write_text(json.dumps(data))

    install("qwen2.5-0.5b")
    install("laya-en-421m", task="decision", quant="q8_0")
    monkeypatch.setattr(cli, "_self_prefix", lambda: str(tmp_path))
    return tmp_path


@pytest.fixture
def ran(monkeypatch):
    seen = []
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra: seen.append((model, prompt, extra)) or 0,
    )
    monkeypatch.setattr(
        cli,
        "_cmd_decide",
        lambda prefix, model, words, extra: seen.append((model, words, extra)) or 0,
    )
    return seen


@pytest.mark.parametrize(
    "args",
    [
        ["--format", "gguf", "In", "one", "sentence"],
        ["In", "one", "--format=GGUF", "sentence"],
        ["In", "one", "sentence", "--format", " gguf "],
    ],
)
def test_matching_format_runs_without_the_flag(prefix, ran, args):
    assert cli.main(["run", "qwen2.5-0.5b", *args, "--", "-n", "8"]) == 0
    assert ran == [("qwen2.5-0.5b", "In one sentence", ["-n", "8"])]


def test_other_format_stops_before_running(prefix, ran, capsys):
    assert cli.main(["run", "qwen2.5-0.5b", "--format", "mlx", "hi"]) == 1
    assert ran == []
    err = capsys.readouterr().err
    assert "qwen2.5-0.5b is installed as gguf q4_k_m, not mlx" in err
    assert "`qwen2.5-0.5b[build=mlx_*]`" in err
    assert "`conda model install qwen2.5-0.5b --format mlx`" in err


def test_decision_models_take_the_check_too(prefix, ran, capsys):
    assert cli.main(["decide", "laya-en-421m", "state", "--format", "gguf"]) == 0
    assert ran == [("laya-en-421m", ["state"], [])]
    assert cli.main(["run", "laya-en-421m", "state", "--format", "onnx"]) == 1
    assert "laya-en-421m is installed as gguf q8_0, not onnx" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args, message",
    [
        (["hi", "--format"], "--format needs a format"),
        (["hi", "--format", ""], "--format needs a format"),
        (["hi", "--format="], "--format needs a format"),
        (["--format", "gguf", "hi", "--format", "mlx"], "give --format once"),
    ],
)
def test_bad_format_flags_are_usage_errors(prefix, ran, capsys, args, message):
    assert cli.main(["run", "qwen2.5-0.5b", *args]) == 2
    assert ran == []
    assert f"cm run: {message}" in capsys.readouterr().err


def test_format_after_the_passthrough_goes_to_the_engine(prefix, ran):
    assert cli.main(["run", "qwen2.5-0.5b", "hi", "--", "--format", "mlx"]) == 0
    assert ran == [("qwen2.5-0.5b", "hi", ["--format", "mlx"])]


def test_missing_model_is_reported_by_the_verb(prefix, capsys):
    assert cli.main(["run", "missing-model", "--format", "gguf", "hi"]) == 1
    err = capsys.readouterr().err
    assert "no installed model named 'missing-model'" in err
    assert "installed as" not in err
