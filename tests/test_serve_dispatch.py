import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conda_model_core import (
    dispatch,
    engine_descriptor,
    llama_server,
)
from conda_model_core.exceptions import EngineDescriptorError

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _install_descriptor(prefix: Path, engine: str) -> None:
    source = FIXTURES / engine / "conda-model-engine.json"
    descriptor = json.loads(source.read_text(encoding="utf-8"))
    path = prefix / "share" / "conda-model" / "engines" / engine / source.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")


def test_serve_resolver_never_infers_or_swaps_engines(tmp_path):
    for engine in ("llamacpp-engine", "mlx-engine", "laya-engine", "whispercpp-engine"):
        _install_descriptor(tmp_path, engine)
    prefix = str(tmp_path)
    text = dispatch.serve_entry(
        prefix, {"task": "text-generation", "engine": "llamacpp-engine"}
    )
    assert text["endpoint"] == "/v1"
    assert dispatch.has_serve_path(prefix, {"engine": "mlx-engine"})
    decision_entry = dispatch.serve_entry(
        prefix, {"task": "decision", "engine": "llamacpp-engine"}
    )
    assert decision_entry["endpoint"] == "/v1/systemone"
    assert (
        dispatch.serve_entry(prefix, {"task": "decision", "engine": "mlx-engine"})
        is None
    )
    assert (
        dispatch.serve_entry(
            prefix, {"task": "text-generation", "engine": "laya-engine"}
        )
        is None
    )
    assert (
        dispatch.serve_entry(
            prefix, {"task": "speech-to-text", "engine": "whispercpp-engine"}
        )
        is None
    )


def _descriptor(engine: str, *, decision: bool = True) -> dict:
    path = FIXTURES / engine / "conda-model-engine.json"
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    if not decision:
        descriptor["run"].pop("decision")
        descriptor["serve"].pop("decision")
    return descriptor


def _install_decision(prefix: Path, descriptor: dict) -> dict:
    engine = descriptor["engine"]
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / engine
        / "conda-model-engine.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    pointer = json.loads(
        (FIXTURES / "laya-en-421m" / "conda-model-gguf-q8_0.json").read_text(
            encoding="utf-8"
        )
    )
    pointer["engine"] = engine
    pointer_path = (
        prefix / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    )
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    return dict(pointer, _pointer_path=str(pointer_path))


@pytest.mark.parametrize("decision", [True, False])
def test_llamacpp_text_paths_do_not_depend_on_decision_support(tmp_path, decision):
    _install_decision(tmp_path, _descriptor("llamacpp-engine", decision=decision))
    pointer = {"engine": "llamacpp-engine", "task": "text-generation"}
    prefix = str(tmp_path)
    assert dispatch._run_handler_for(pointer, prefix) is dispatch._run_llamacpp
    assert dispatch._chat_handler_for(pointer, prefix) is dispatch._chat_llamacpp
    assert engine_descriptor.serve_entry(prefix, pointer)["endpoint"] == "/v1"
    assert (
        dispatch._run_handler_for(dict(pointer, task="image-text-to-text"), prefix)
        is dispatch._run_llamacpp_mtmd
    )


@pytest.mark.parametrize(
    "auth", [{"flag": "-c"}, {"flag": "--hf-repo"}, {"env": "LLAMA_ARG_HF_REPO"}]
)
def test_native_decision_descriptor_rejects_unsafe_auth(tmp_path, auth):
    descriptor = _descriptor("llamacpp-engine")
    descriptor["serve"]["decision"]["auth"] = auth
    pointer = _install_decision(tmp_path, descriptor)
    with pytest.raises(EngineDescriptorError, match="authentication"):
        engine_descriptor.serve_entry(str(tmp_path), pointer)


@pytest.mark.parametrize(
    "options", [["--threads", "2"], ["-t", "2", "--offline"], ["-ngl", "auto"]]
)
def test_native_decision_descriptor_accepts_safe_options(tmp_path, options):
    descriptor = _descriptor("llamacpp-engine")
    descriptor["serve"]["decision"]["args"] += options
    descriptor["serve"]["decision"]["auth"]["future"] = "ignored"
    pointer = _install_decision(tmp_path, descriptor)
    assert (
        engine_descriptor.serve_entry(str(tmp_path), pointer)["args"][-len(options) :]
        == options
    )


@pytest.mark.parametrize("engine", ["llamacpp-engine", "laya-engine"])
def test_valid_decision_commands_allow_additional_engine_arguments(
    tmp_path, monkeypatch, engine
):
    descriptor = _descriptor(engine)
    descriptor["engine"] = "renamed-engine"
    descriptor["serve"]["decision"]["args"] += ["--threads", "2"]
    pointer = _install_decision(tmp_path, descriptor)
    prefix = str(tmp_path)
    entry = engine_descriptor.serve_entry(prefix, pointer)
    assert entry == descriptor["serve"]["decision"]
    binary = (
        tmp_path / "bin" / ("python" if engine == "laya-engine" else "llama-server")
    )
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"")
    calls = []
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda argv, **kwargs: calls.append(argv) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(llama_server, "check_decision_engine_args", lambda *args: None)
    assert dispatch.serve_model(prefix, pointer, "localhost", "8000", None) == 0
    assert calls and calls[0][-len(pointer["engine_args"]) - 2 :] == [
        "--threads",
        "2",
        *pointer["engine_args"],
    ]
