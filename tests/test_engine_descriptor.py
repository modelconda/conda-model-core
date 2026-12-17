from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conda_model_core import dispatch, engine_descriptor, ensure, llama_server
from conda_model_core.exceptions import (
    AppError,
    DecisionEngineArgsError,
    DecisionEngineError,
    EngineDescriptorError,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "conda-model-engine.v1.schema.json"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _entry(**overrides) -> dict:
    entry = {
        "binary": "test-server",
        "args": ["--model", "${WEIGHTS}", "--host", "${HOST}", "--port", "${PORT}"],
        "protocol": "openai",
        "endpoint": "/v1",
        "auth": {"flag": "--api-key"},
    }
    entry.update(overrides)
    return entry


def _descriptor(**overrides) -> dict:
    descriptor = {
        "schema_version": 1,
        "engine": "test-engine",
        "runtime": "Test runtime (CPU)",
        "serve": {"text-generation": _entry()},
    }
    descriptor.update(overrides)
    return descriptor


@pytest.mark.parametrize(
    "value,valid",
    [
        ("${WEIGHTS}", True),
        ("${MODEL_ID}", True),
        ("default_model", True),
        ("${HOST}", False),
        ("prefix${WEIGHTS}", False),
        ("", False),
        (42, False),
    ],
)
def test_request_model_schema(value, valid):
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text())
    descriptor = _descriptor(serve={"text-generation": _entry(request_model=value)})
    assert jsonschema.Draft202012Validator(schema).is_valid(descriptor) is valid
    assert engine_descriptor.validate_descriptor(descriptor) == descriptor


def _pointer(engine: str = "test-engine", **overrides) -> dict:
    pointer = {
        "schema_version": 2,
        "model_id": "tiny-model",
        "format": "gguf",
        "quant": "q4km",
        "engine": engine,
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": "a" * 40,
        "weights_subpath": "model.gguf",
        "files": [
            {
                "filename": "model.gguf",
                "source_url": "https://example.invalid/model.gguf",
                "source_sha256": "b" * 64,
                "size_bytes": 1,
            }
        ],
    }
    pointer.update(overrides)
    return pointer


def _install(prefix: Path, descriptor: dict) -> Path:
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / descriptor["engine"]
        / engine_descriptor.DESCRIPTOR_FILENAME
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    return path


def _binary(
    prefix: Path, name: str = "test-server", directory: str = "bin", suffix: str = ""
) -> Path:
    path = prefix / directory / f"{name}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path


def _recipe(engine: str) -> dict:
    return json.loads(
        (FIXTURES / engine / engine_descriptor.DESCRIPTOR_FILENAME).read_text(
            encoding="utf-8"
        )
    )


@pytest.fixture(scope="module")
def schema_validator():
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator_type = jsonschema.validators.validator_for(schema)
    validator_type.check_schema(schema)
    return validator_type(schema)


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def record(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(dispatch.subprocess, "run", record)
    return calls


def test_python_adapter_module_schema(schema_validator):
    for module in ("fake_adapter", "package.adapter"):
        descriptor = _descriptor(module=module)
        assert schema_validator.is_valid(descriptor)
        assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    for module in ("", "-m", "a..b", "a/b", "a\n", None):
        descriptor = _descriptor(module=module)
        assert not schema_validator.is_valid(descriptor)
        with pytest.raises(EngineDescriptorError):
            engine_descriptor.validate_descriptor(descriptor)


@pytest.mark.parametrize(
    "engine,task,handler",
    [
        ("llamacpp-engine", "text-generation", dispatch._run_llamacpp),
        ("llamacpp-engine", "decision", dispatch._run_llamacpp_decision),
        ("llamacpp-engine", "image-text-to-text", dispatch._run_llamacpp_mtmd),
        ("mlx-engine", "text-generation", dispatch._run_mlx),
        ("vllm-engine", "text-generation", dispatch._run_vllm),
        ("whispercpp-engine", "speech-to-text", dispatch._run_whispercpp),
    ],
)
def test_recipe_run_modes_resolve_without_engine_names(tmp_path, engine, task, handler):
    descriptor = _recipe(engine)
    descriptor["engine"] = "renamed-engine"
    _install(tmp_path, descriptor)
    assert (
        dispatch._run_handler_for(_pointer("renamed-engine", task=task), str(tmp_path))
        is handler
    )


def test_python_run_mode_requires_module(schema_validator):
    descriptor = _descriptor(run={"decision": "python"})
    assert not schema_validator.is_valid(descriptor)
    with pytest.raises(EngineDescriptorError):
        engine_descriptor.validate_descriptor(descriptor)


def test_fake_python_adapter_runs_in_target_environment(tmp_path, capfd):
    import venv

    venv.EnvBuilder().create(tmp_path)
    python = dispatch._python_executable(str(tmp_path))
    site = subprocess.check_output(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    (Path(site) / "fake_adapter.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], os.environ.get('CONDA_MODEL_MSG_PREFIX')]))\n",
        encoding="utf-8",
    )
    _install(
        tmp_path,
        _descriptor(module="fake_adapter", run={"text-generation": "python"}, serve={}),
    )
    handler = dispatch._run_handler_for(_pointer(), str(tmp_path))
    assert handler(str(tmp_path), "weights", "hello", []) == 0
    assert json.loads(capfd.readouterr().out) == [
        ["run", str(tmp_path), "weights", "hello"],
        dispatch.MSG_PREFIX,
    ]


def test_fake_adapter_decision_and_image_protocols(tmp_path, monkeypatch, capsys):
    descriptor = _descriptor(
        module="fake_adapter", run={"decision": "python", "text-to-image": "python"}
    )
    _install(tmp_path, descriptor)
    python = _binary(tmp_path, "python")
    calls = []
    request = {
        "state": "hello",
        "questions": {
            "q": {"type": "choice", "instructions": "q", "criteria": ["a", "b"]}
        },
    }
    response = {
        "answers": {
            "q": {
                "type": "choice",
                "choice": "a",
                "probabilities": {"a": 0.75, "b": 0.25},
                "confidence": 0.75,
            }
        }
    }

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(response))

    monkeypatch.setattr(dispatch.subprocess, "run", run)
    decide = dispatch._run_handler_for(_pointer(task="decision"), str(tmp_path))
    assert decide(str(tmp_path), "weights", request, [], as_json=True) == 0
    assert json.loads(capsys.readouterr().out) == response
    assert calls[0][0] == [
        str(python),
        "-I",
        "-m",
        "fake_adapter",
        "decide",
        str(tmp_path),
        "weights",
    ]
    assert json.loads(calls[0][1]["input"]) == request
    image = dispatch._run_handler_for(_pointer(task="text-to-image"), str(tmp_path))
    assert image(str(tmp_path), "weights", "prompt", "out.png", ["--seed", "7"]) == 0
    assert calls[1][0][-4:] == ["--output", os.path.abspath("out.png"), "--seed", "7"]


def test_descriptor_error_is_an_app_error():
    assert issubclass(EngineDescriptorError, AppError)
    assert engine_descriptor.ENGINE_DESCRIPTOR_SCHEMA_VERSION == 1


@pytest.mark.parametrize(
    "descriptor",
    [
        _descriptor(),
        _descriptor(serve={}),
        _descriptor(engine="引擎", runtime="Runtime 𐐀"),
        _descriptor(
            serve={
                "text-generation": _entry(
                    binary="运行", endpoint="/𐐀", auth={"env": "_KEY9", "future": None}
                )
            }
        ),
        _descriptor(runtime="A runtime with spaces"),
        _descriptor(serve={"text-generation": _entry(args=["", "  "])}),
        _descriptor(
            serve={
                "future-task": _entry(
                    binary="${PYTHON}",
                    args=["${PYTHON}", "${PREFIX}", "${WEIGHTS}", "${HOST}", "${PORT}"],
                )
            }
        ),
        _descriptor(
            serve={
                "text-generation": _entry(
                    auth={"env": "ENGINE_API_KEY"}, extra_args=False
                )
            }
        ),
        _descriptor(
            future={"unknown": "${IGNORED}"},
            serve={
                "text-generation": _entry(
                    future=3, auth={"flag": "--key", "future": None}
                )
            },
        ),
    ],
)
def test_valid_descriptors_agree_with_schema(descriptor, schema_validator):
    assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    assert schema_validator.is_valid(descriptor)


INVALID_DESCRIPTORS = [
    None,
    [],
    {},
    _descriptor(schema_version=True),
    _descriptor(schema_version=2),
    _descriptor(schema_version="1"),
    _descriptor(engine="../test"),
    _descriptor(engine="CON"),
    _descriptor(engine="name."),
    _descriptor(engine="bad\x00name"),
    _descriptor(engine=""),
    _descriptor(runtime=""),
    _descriptor(runtime="  "),
    _descriptor(runtime=1),
    _descriptor(runtime="bad\x00name"),
    _descriptor(serve=[]),
    _descriptor(serve={"": _entry()}),
    _descriptor(serve={"text-generation": []}),
]
for field, values in {
    "binary": [
        None,
        "",
        ".",
        "..",
        "CON",
        "server:",
        "server.",
        "bad\nname",
        "../server",
        "/bin/server",
        "server\\run",
        "${UNKNOWN}",
        "${HOST}",
        "server-${PORT}",
    ],
    "args": [None, "--model", [1], ["bad\x00arg"], ["${UNKNOWN}"], ["${HOST"]],
    "protocol": [None, "", " ", "openai\x00"],
    "endpoint": [None, "", "v1", "/v1\x00"],
    "extra_args": [None, 1, "true"],
    "auth": [
        None,
        [],
        {},
        {"flag": "--key", "env": "KEY"},
        {"flag": ""},
        {"flag": 1},
        {"env": ""},
        {"env": "1KEY"},
        {"env": "BAD=KEY"},
    ],
}.items():
    for value in values:
        INVALID_DESCRIPTORS.append(
            _descriptor(serve={"text-generation": _entry(**{field: value})})
        )
for field in ("binary", "args", "protocol", "endpoint"):
    descriptor = _descriptor()
    del descriptor["serve"]["text-generation"][field]
    INVALID_DESCRIPTORS.append(descriptor)


@pytest.mark.parametrize("descriptor", INVALID_DESCRIPTORS)
def test_invalid_descriptors_agree_with_schema(descriptor, schema_validator):
    with pytest.raises(EngineDescriptorError):
        engine_descriptor.validate_descriptor(descriptor)
    assert not schema_validator.is_valid(descriptor)


def test_unknown_auth_fields_never_replace_known_field_validation(schema_validator):
    descriptor = _descriptor(serve={"text-generation": _entry(auth={"future": "KEY"})})
    with pytest.raises(EngineDescriptorError):
        engine_descriptor.validate_descriptor(descriptor)
    assert not schema_validator.is_valid(descriptor)


def test_schema_string_patterns_require_true_end_of_input(schema_validator):
    from collections.abc import Mapping

    def patterns(value):
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key == "pattern":
                    yield child
                else:
                    yield from patterns(child)
        elif isinstance(value, list):
            for child in value:
                yield from patterns(child)

    for pattern in patterns(schema_validator.schema):
        if pattern.startswith("^"):
            assert "(?![\\s\\S])" in pattern
            assert not pattern.endswith("$")


@pytest.mark.parametrize(
    "version,valid",
    [
        (1, True),
        (True, False),
        (False, False),
        (0, False),
        (2, False),
        (1.5, False),
        ("1", False),
        (None, False),
    ],
)
def test_schema_version_distinguishes_integer_numbers_from_booleans(
    schema_validator, version, valid
):
    descriptor = _descriptor(schema_version=version)
    assert schema_validator.is_valid(descriptor) is valid
    if valid:
        assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    else:
        with pytest.raises(EngineDescriptorError):
            engine_descriptor.validate_descriptor(descriptor)


def test_json_schema_integral_float_is_not_a_runtime_integer(schema_validator):
    descriptor = _descriptor(schema_version=1.0)
    assert schema_validator.is_valid(descriptor)
    with pytest.raises(EngineDescriptorError, match="must be an integer"):
        engine_descriptor.validate_descriptor(descriptor)


@pytest.mark.parametrize(
    "value,valid",
    [(True, True), (False, True), (0, False), (1, False), (0.0, False), (1.0, False)],
)
def test_extra_args_requires_a_boolean_not_an_integer(schema_validator, value, valid):
    descriptor = _descriptor(serve={"text-generation": _entry(extra_args=value)})
    assert schema_validator.is_valid(descriptor) is valid
    if valid:
        assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    else:
        with pytest.raises(EngineDescriptorError):
            engine_descriptor.validate_descriptor(descriptor)


@pytest.mark.parametrize(
    "field",
    [
        "engine",
        "runtime",
        "task",
        "binary",
        "protocol",
        "flag",
        "env",
        "args",
        "endpoint",
    ],
)
@pytest.mark.parametrize("text", ["\x00", "\ud800", "\udfff", "\ud800\udfff"])
def test_known_string_fields_reject_nul_and_surrogates(schema_validator, field, text):
    descriptor = _descriptor()
    entry = descriptor["serve"]["text-generation"]
    if field in ("engine", "runtime"):
        descriptor[field] = f"value{text}"
    elif field == "task":
        descriptor["serve"] = {f"task{text}": entry}
    elif field in ("flag", "env"):
        entry["auth"] = {field: f"VALUE{text}"}
    elif field == "args":
        entry[field] = [f"value{text}"]
    elif field == "endpoint":
        entry[field] = f"/v1{text}"
    else:
        entry[field] = f"value{text}"
    with pytest.raises(EngineDescriptorError):
        engine_descriptor.validate_descriptor(descriptor)
    assert not schema_validator.is_valid(descriptor)


@pytest.mark.parametrize(
    "field", ["engine", "runtime", "task", "binary", "protocol", "flag"]
)
@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\t\r\n",
        "\x1c\x1f",
        "\x85",
        "\xa0",
        "\u1680",
        "\u2000\u200a",
        "\u2028\u2029",
        "\u202f",
        "\u205f",
        "\u3000",
    ],
)
def test_required_string_fields_reject_whitespace_only(schema_validator, field, text):
    descriptor = _descriptor()
    entry = descriptor["serve"]["text-generation"]
    if field in ("engine", "runtime"):
        descriptor[field] = text
    elif field == "task":
        descriptor["serve"] = {text: entry}
    elif field == "flag":
        entry["auth"] = {"flag": text}
    else:
        entry[field] = text
    with pytest.raises(EngineDescriptorError):
        engine_descriptor.validate_descriptor(descriptor)
    assert not schema_validator.is_valid(descriptor)


@pytest.mark.parametrize(
    "text,valid",
    [
        ("", True),
        ("\n", True),
        ("plain\n", True),
        ("𐐀", True),
        ("$HOME", True),
        ("${HOST}${PORT}", True),
        ("$${HOST}", True),
        ("${HOST}}", True),
        ("${HOST}\n", True),
        ("${HOST", False),
        ("${HOST\n", False),
        ("${}\n", False),
        ("${UNKNOWN}\n", False),
        ("${HOST}${", False),
        ("${HOST${PORT}}", False),
        ("${host}", False),
        ("\x00\n", False),
        ("${HOST}\x00\n", False),
    ],
)
def test_literal_argument_template_edges_agree(schema_validator, text, valid):
    descriptor = _descriptor(serve={"text-generation": _entry(args=[text])})
    assert schema_validator.is_valid(descriptor) is valid
    if valid:
        assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    else:
        with pytest.raises(EngineDescriptorError):
            engine_descriptor.validate_descriptor(descriptor)


@pytest.mark.parametrize(
    "field,text,valid",
    [
        ("binary", "${PYTHON}", True),
        ("binary", "${PYTHON}\n", False),
        ("binary", "server\n", False),
        ("binary", "server.\n", False),
        ("binary", "NUL.txt", False),
        ("binary", "server name", True),
        ("binary", "server$HOME", True),
        ("binary", "../server", False),
        ("env", "API_KEY", True),
        ("env", "_", True),
        ("env", "API_KEY\n", False),
        ("env", "API_KEY\r\n", False),
        ("env", "ＡPI_KEY", False),
        ("env", "KEY NAME", False),
        ("env", "KEY=NAME", False),
        ("endpoint", "/", True),
        ("endpoint", "/v1\n", True),
        ("endpoint", "v1\n", False),
        ("endpoint", "/v1\x00\n", False),
    ],
)
def test_binary_env_and_endpoint_edges_agree(schema_validator, field, text, valid):
    entry = _entry()
    if field == "env":
        entry["auth"] = {"env": text, "future": "${IGNORED}"}
    else:
        entry[field] = text
    descriptor = _descriptor(serve={"text-generation": entry})
    assert schema_validator.is_valid(descriptor) is valid
    if valid:
        assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    else:
        with pytest.raises(EngineDescriptorError):
            engine_descriptor.validate_descriptor(descriptor)


def test_loading_and_task_resolution_preserve_unknown_fields(tmp_path):
    descriptor = _descriptor(future=True)
    _install(tmp_path, descriptor)
    prefix = str(tmp_path)
    assert engine_descriptor.load_descriptor(prefix, "test-engine") == descriptor
    assert (
        engine_descriptor.serve_entry(prefix, _pointer())
        == descriptor["serve"]["text-generation"]
    )
    assert engine_descriptor.has_serve_path(prefix, _pointer())
    assert engine_descriptor.serve_entry(prefix, _pointer(task="decision")) is None
    assert not engine_descriptor.has_serve_path(prefix, _pointer(task="decision"))
    assert dispatch.has_serve_path(prefix, {"engine": "test-engine"})


def test_onnx_declares_no_run_or_chat_path(tmp_path, schema_validator):
    descriptor = _recipe("onnx-engine")
    schema_validator.validate(descriptor)
    assert descriptor["run"] == {}
    _install(tmp_path, descriptor)
    pointer = _pointer("onnx-engine")
    assert dispatch._run_handler_for(pointer, str(tmp_path)) is None
    assert dispatch._chat_handler_for(pointer, str(tmp_path)) is None


@pytest.mark.parametrize(
    "engine,task,serves",
    [
        ("airllm-engine", "text-generation", False),
        ("diffusers-engine", "text-to-image", False),
        ("laya-engine", "decision", True),
    ],
)
def test_python_adapter_recipes_declare_only_their_task(
    tmp_path, schema_validator, engine, task, serves
):
    descriptor = _recipe(engine)
    schema_validator.validate(descriptor)
    assert descriptor["run"] == {task: "python"}
    _install(tmp_path, descriptor)
    pointer = _pointer(engine, task=task)
    handler = dispatch._run_handler_for(pointer, str(tmp_path))
    assert handler.func is dispatch._run_python_adapter
    assert handler.args == (descriptor["module"], task)
    other = "decision" if task == "text-generation" else "text-generation"
    assert (
        dispatch._run_handler_for(_pointer(engine, task=other), str(tmp_path)) is None
    )
    assert dispatch._chat_handler_for(pointer, str(tmp_path)) is None
    entry = dispatch.serve_entry(str(tmp_path), pointer)
    assert entry == (descriptor["serve"][task] if serves else None)
    assert dispatch.has_serve_path(str(tmp_path), pointer) is serves


def test_resolver_descriptor_error_keeps_optional_pointer_context(tmp_path):
    pointer = _pointer(_pointer_path="diagnostic/conda-model.json")
    with pytest.raises(EngineDescriptorError) as caught:
        engine_descriptor.serve_entry(str(tmp_path), pointer)
    assert caught.value.pointer_path == "diagnostic/conda-model.json"
    assert caught.value.engine == "test-engine"


def test_a_missing_descriptor_is_not_a_hardcoded_fallback(tmp_path, recorder):
    _binary(tmp_path, "llama-server")
    with pytest.raises(
        EngineDescriptorError, match="descriptor not found.*Reinstall"
    ) as caught:
        dispatch.serve_model(
            str(tmp_path), _pointer("llamacpp-engine"), "localhost", "8000", None
        )
    assert caught.value.engine == "llamacpp-engine"
    assert isinstance(caught.value.__cause__, EngineDescriptorError)
    assert isinstance(caught.value.__cause__.__cause__, FileNotFoundError)
    assert recorder == []


@pytest.mark.parametrize("content", ["{", "[]", '{"schema_version": 2}', b"\xff"])
def test_invalid_descriptor_loading_has_a_reinstall_hint(tmp_path, content):
    path = _install(tmp_path, _descriptor())
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises(EngineDescriptorError, match="Reinstall test-engine") as caught:
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")
    assert caught.value.__cause__ is not None


def test_loading_refuses_engine_name_mismatch(tmp_path):
    path = _install(tmp_path, _descriptor())
    path.write_text(json.dumps(_descriptor(engine="other-engine")), encoding="utf-8")
    with pytest.raises(EngineDescriptorError, match="does not match.*Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")


@pytest.mark.parametrize("engine", ["../escape", "CON", "a/b", "", None])
def test_loading_refuses_unsafe_engine_names(tmp_path, engine):
    with pytest.raises(EngineDescriptorError, match="Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), engine)


@pytest.mark.parametrize(
    "component",
    ["share", "conda-model", "engines", "test-engine", "file"],
)
def test_loading_refuses_symlinks_below_the_environment_root(tmp_path, component):
    ancestor = tmp_path / "ancestor"
    prefix = ancestor / "prefix"
    path = _install(prefix, _descriptor())
    if component == "file":
        target = tmp_path / "descriptor.json"
        path.rename(target)
        path.symlink_to(target)
    else:
        directory = next(parent for parent in path.parents if parent.name == component)
        target = tmp_path / "target"
        directory.rename(target)
        directory.symlink_to(target, target_is_directory=True)
    with pytest.raises(EngineDescriptorError, match="symlink.*Reinstall"):
        engine_descriptor.load_descriptor(str(prefix), "test-engine")


@pytest.mark.parametrize("component", ["ancestor", "prefix"])
def test_loading_resolves_symlinked_environment_roots(tmp_path, component):
    ancestor = tmp_path / "ancestor"
    prefix = ancestor / "prefix"
    descriptor = _descriptor()
    _install(prefix, descriptor)
    directory = ancestor if component == "ancestor" else prefix
    target = tmp_path / "target"
    directory.rename(target)
    directory.symlink_to(target, target_is_directory=True)
    assert engine_descriptor.load_descriptor(str(prefix), "test-engine") == descriptor


def test_loading_refuses_dangling_descriptor_symlink(tmp_path):
    path = _install(tmp_path, _descriptor())
    path.unlink()
    path.symlink_to(tmp_path / "missing.json")
    with pytest.raises(EngineDescriptorError, match="symlink.*Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")


def test_loading_refuses_nonregular_descriptor(tmp_path):
    path = _install(tmp_path, _descriptor())
    path.unlink()
    path.mkdir()
    with pytest.raises(EngineDescriptorError, match="regular file.*Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")


def test_loading_translates_read_errors(tmp_path, monkeypatch):
    _install(tmp_path, _descriptor())

    def refuse(*args, **kwargs):
        raise PermissionError(13, "private raw detail")

    monkeypatch.setattr(engine_descriptor.Path, "open", refuse)
    with pytest.raises(EngineDescriptorError, match="Reinstall") as caught:
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")
    assert isinstance(caught.value.__cause__, PermissionError)
    assert "private raw detail" not in str(caught.value)


def test_loading_detects_descriptor_replacement_during_open(tmp_path, monkeypatch):
    path = _install(tmp_path, _descriptor()).resolve()
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps(_descriptor()), encoding="utf-8")
    real_open = Path.open

    def replaced(self, *args, **kwargs):
        if self == path:
            replacement.replace(path)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(engine_descriptor.Path, "open", replaced)
    with pytest.raises(EngineDescriptorError, match="changed while opening.*Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")


def test_loading_detects_descriptor_replacement_after_open(tmp_path, monkeypatch):
    path = _install(tmp_path, _descriptor()).resolve()
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps(_descriptor()), encoding="utf-8")
    real_open = Path.open

    def replaced(self, *args, **kwargs):
        opened = real_open(self, *args, **kwargs)
        if self == path:
            try:
                replacement.replace(path)
            except PermissionError:
                opened.close()
                raise
        return opened

    monkeypatch.setattr(engine_descriptor.Path, "open", replaced)
    expected = (
        "(changed while opening|could not read a valid engine descriptor)"
        if os.name == "nt"
        else "changed while opening"
    )
    with pytest.raises(EngineDescriptorError, match=f"{expected}.*Reinstall"):
        engine_descriptor.load_descriptor(str(tmp_path), "test-engine")


def test_loading_rechecks_symlink_parents_after_open(tmp_path, monkeypatch):
    prefix = tmp_path.resolve() / "prefix"
    path = _install(prefix, _descriptor())
    real_open = Path.open

    def swapped(self, *args, **kwargs):
        opened = real_open(self, *args, **kwargs)
        if self == path:
            target = tmp_path / "relocated"
            prefix.rename(target)
            prefix.symlink_to(target, target_is_directory=True)
        return opened

    monkeypatch.setattr(engine_descriptor.Path, "open", swapped)
    with pytest.raises(EngineDescriptorError, match="symlink.*Reinstall"):
        engine_descriptor.load_descriptor(str(prefix), "test-engine")


def test_template_auth_pointer_and_user_args_are_literal_and_ordered(
    tmp_path, recorder, monkeypatch, capsys
):
    prefix = tmp_path / "prefix ${PORT} with spaces"
    descriptor = _descriptor()
    descriptor["serve"]["text-generation"]["args"] += [
        "prefix=${PREFIX}",
        "host=${HOST}",
        "$(touch nope)",
        "$HOME",
        "two words",
    ]
    _install(prefix, descriptor)
    binary = _binary(prefix)
    pointer = _pointer(engine_args=["--label", "${WEIGHTS}"])
    original = copy.deepcopy(pointer)
    monkeypatch.setattr(dispatch, "MSG_PREFIX", "cm")
    status = dispatch.serve_model(
        str(prefix), pointer, "${PREFIX}", "9000", "secret", ["--label", "${HOST}"]
    )
    assert status == 7
    [(argv, kwargs)] = recorder
    weights = ensure.resolved_weights_path(
        pointer, str(prefix / "share" / "conda-model" / "tiny-model")
    )
    assert argv == [
        str(binary),
        "--model",
        weights,
        "--host",
        "${PREFIX}",
        "--port",
        "9000",
        f"prefix={prefix}",
        "host=${PREFIX}",
        "$(touch nope)",
        "$HOME",
        "two words",
        "--api-key",
        "secret",
        "--label",
        "${WEIGHTS}",
        "--label",
        "${HOST}",
    ]
    assert kwargs["env"][dispatch.MSG_PREFIX_ENV] == "cm"
    assert "shell" not in kwargs
    assert pointer == original
    assert (
        "http://${PREFIX}:9000/v1 (openai; Ctrl-C to stop)" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "engine", ["llamacpp-engine", "mlx-engine", "vllm-engine", "laya-engine"]
)
def test_recipe_serve_argv(tmp_path, recorder, engine):
    descriptor = _recipe(engine)
    task = "decision" if engine == "laya-engine" else "text-generation"
    entry = descriptor["serve"][task]
    _install(tmp_path, descriptor)
    binary = _binary(
        tmp_path, "python" if entry["binary"] == "${PYTHON}" else entry["binary"]
    )
    pointer = _pointer(engine, task=task)
    api_key = None if engine == "mlx-engine" else "key"
    assert (
        dispatch.serve_model(
            str(tmp_path), pointer, "127.0.0.1", "8000", api_key, ["--native"]
        )
        == 7
    )
    argv, kwargs = recorder[0]
    weights = str(tmp_path / "share" / "conda-model" / "tiny-model" / "model.gguf")
    base = {
        "llamacpp-engine": ["-m", weights],
        "mlx-engine": ["--model", weights],
        "vllm-engine": ["serve", weights],
        "laya-engine": [
            "-I",
            "-m",
            "conda_model_laya",
            "serve",
            str(tmp_path),
            weights,
        ],
    }[engine]
    expected = [str(binary), *base, "--host", "127.0.0.1", "--port", "8000"]
    if api_key and "flag" in entry["auth"]:
        expected += [entry["auth"]["flag"], api_key]
    if entry.get("extra_args", True):
        expected += ["--native"]
    assert argv == expected
    if engine == "laya-engine":
        assert kwargs["env"]["LAYA_API_KEY"] == "key"
        assert "key" not in argv


def test_auth_refusal_never_launches_mlx(tmp_path, recorder):
    _install(tmp_path, _recipe("mlx-engine"))
    _binary(tmp_path, "mlx_lm.server")
    with pytest.raises(
        EngineDescriptorError, match="--api-key is not supported by mlx-engine"
    ):
        dispatch.serve_model(
            str(tmp_path), _pointer("mlx-engine"), "localhost", "8000", "secret"
        )
    assert recorder == []


@pytest.mark.parametrize("api_key", ["secret", ""])
@pytest.mark.parametrize("engine", ["mlx-engine", "test-engine"])
def test_check_serve_auth_refuses_explicit_keys_with_pointer_context(engine, api_key):
    pointer = _pointer(engine, _pointer_path="installed/conda-model.json")
    entry = _entry()
    del entry["auth"]
    with pytest.raises(EngineDescriptorError) as caught:
        engine_descriptor.check_serve_auth(pointer, entry, api_key)
    message = f"--api-key is not supported by {engine} (the engine descriptor declares no auth)."
    assert str(caught.value) == message
    assert caught.value.engine == engine
    assert caught.value.pointer_path == pointer["_pointer_path"]
    assert caught.value.context == {
        "engine": engine,
        "pointer_path": pointer["_pointer_path"],
    }


@pytest.mark.parametrize("engine", ["mlx-engine", "test-engine"])
def test_check_serve_auth_allows_none_without_auth(engine):
    entry = _entry()
    del entry["auth"]
    assert engine_descriptor.check_serve_auth(_pointer(engine), entry, None) is None


@pytest.mark.parametrize("auth", [{"flag": "--api-key"}, {"env": "ENGINE_API_KEY"}])
@pytest.mark.parametrize("api_key", [None, "", "secret"])
def test_check_serve_auth_allows_declared_auth(auth, api_key):
    assert (
        engine_descriptor.check_serve_auth(_pointer(), _entry(auth=auth), api_key)
        is None
    )


@pytest.mark.parametrize("auth", [{"flag": "--api-key"}, {"env": "ENGINE_API_KEY"}])
def test_empty_api_key_is_forwarded_without_parent_environment_mutation(
    tmp_path, recorder, monkeypatch, auth
):
    _install(tmp_path, _descriptor(serve={"text-generation": _entry(auth=auth)}))
    binary = _binary(tmp_path)
    monkeypatch.setenv("ENGINE_API_KEY", "inherited")
    before = dict(os.environ)
    assert dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", "") == 7
    [(argv, kwargs)] = recorder
    expected = [
        str(binary),
        "--model",
        str(tmp_path / "share" / "conda-model" / "tiny-model" / "model.gguf"),
        "--host",
        "localhost",
        "--port",
        "8000",
    ]
    if "flag" in auth:
        assert argv == [*expected, "--api-key", ""]
        assert kwargs["env"]["ENGINE_API_KEY"] == "inherited"
    else:
        assert argv == expected
        assert kwargs["env"]["ENGINE_API_KEY"] == ""
    assert dict(os.environ) == before


def test_none_api_key_launches_mlx_without_auth(tmp_path, recorder):
    _install(tmp_path, _recipe("mlx-engine"))
    _binary(tmp_path, "mlx_lm.server")
    assert (
        dispatch.serve_model(
            str(tmp_path), _pointer("mlx-engine"), "localhost", "8000", None
        )
        == 7
    )
    assert len(recorder) == 1
    assert "--api-key" not in recorder[0][0]


def test_extra_suppression_keeps_pointer_args_and_warns(tmp_path, recorder, capsys):
    _install(tmp_path, _descriptor(serve={"text-generation": _entry(extra_args=False)}))
    _binary(tmp_path)
    pointer = _pointer(engine_args=["--threads", "2"])
    dispatch.serve_model(
        str(tmp_path), pointer, "localhost", "8000", None, ["--ignored"]
    )
    assert recorder[0][0][-2:] == ["--threads", "2"]
    assert "--ignored" not in recorder[0][0]
    assert "ignored for Test runtime" in capsys.readouterr().err


def test_python_placeholder_uses_prefix_python_in_binary_and_args(tmp_path, recorder):
    descriptor = _descriptor(
        serve={
            "text-generation": _entry(
                binary="${PYTHON}", args=["${PYTHON}", "${PREFIX}"]
            )
        }
    )
    _install(tmp_path, descriptor)
    python = _binary(tmp_path, "python.exe", directory=".")
    dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
    assert recorder[0][0] == [str(python), str(python), str(tmp_path)]


@pytest.mark.parametrize(
    "directory,suffix",
    [("bin", ""), ("Library/bin", ""), ("Scripts", ""), ("bin", ".exe")],
)
def test_binary_lookup_preserves_existing_platform_helpers(
    tmp_path, recorder, directory, suffix
):
    _install(tmp_path, _descriptor())
    binary = _binary(tmp_path, directory=directory, suffix=suffix)
    dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
    assert recorder[0][0][0] == str(binary)


@pytest.mark.parametrize(
    "binary,args,name",
    [
        ("test-server", [], "test-server"),
        ("${PYTHON}", [], "Python"),
        ("test-server", ["${PYTHON}"], "Python"),
    ],
)
def test_missing_binary_is_typed_with_engine_context(
    tmp_path, recorder, binary, args, name
):
    _install(
        tmp_path,
        _descriptor(serve={"text-generation": _entry(binary=binary, args=args)}),
    )
    if args:
        _binary(tmp_path)
    with pytest.raises(EngineDescriptorError, match=f"{name} not found") as caught:
        dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
    assert "test-engine -> Test runtime (CPU)" in str(caught.value)
    assert caught.value.engine == "test-engine"
    assert Path(caught.value.pointer_path).parts[-2:] == (
        "tiny-model",
        "conda-model.json",
    )
    assert recorder == []


@pytest.mark.parametrize(
    "error", [KeyboardInterrupt(), PermissionError(13, "raw private detail")]
)
def test_interrupt_and_exec_failure(tmp_path, monkeypatch, error):
    _install(tmp_path, _descriptor())
    _binary(tmp_path)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(dispatch.subprocess, "run", fail)
    if isinstance(error, KeyboardInterrupt):
        assert (
            dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
            == 0
        )
    else:
        with pytest.raises(
            EngineDescriptorError, match="failed to exec test-server"
        ) as caught:
            dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
        assert caught.value.__cause__ is error
        assert "raw private detail" not in str(caught.value)


@pytest.mark.parametrize("engine", ["llamacpp-engine", "laya-engine"])
@pytest.mark.parametrize("run", [None, {}, {"text-generation": "llama-cli"}])
def test_legacy_decision_descriptors_fail_closed_before_launch(
    tmp_path, monkeypatch, recorder, engine, run
):
    descriptor = _recipe(engine)
    descriptor.pop("run")
    if run is not None:
        descriptor["run"] = run
    if engine == "laya-engine":
        descriptor.pop("module")
    path = _install(tmp_path, descriptor)
    pointer = _pointer(
        engine, task="decision", _pointer_path="installed/conda-model.json"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("an incompatible descriptor must not resolve or launch an engine")

    monkeypatch.setattr(dispatch, "_executable", forbidden)
    monkeypatch.setattr(dispatch, "_python_executable", forbidden)
    monkeypatch.setattr(ensure, "resolved_weights_path", forbidden)
    monkeypatch.setattr(llama_server, "check_decision_engine_args", forbidden)
    with pytest.raises(EngineDescriptorError, match="Upgrade .* in") as caught:
        dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None)
    assert caught.value.engine == engine
    assert caught.value.pointer_path == pointer["_pointer_path"]
    assert path.exists()
    assert recorder == []


@pytest.mark.parametrize("engine", ["llamacpp-engine", "laya-engine"])
def test_upgrading_legacy_decision_descriptors_restores_dispatch(
    tmp_path, monkeypatch, recorder, engine
):
    descriptor = _recipe(engine)
    legacy = copy.deepcopy(descriptor)
    legacy.pop("run")
    legacy.pop("module", None)
    _install(tmp_path, legacy)
    pointer = _pointer(engine, task="decision", engine_args=["--ctx-size", "1024"])
    with pytest.raises(EngineDescriptorError, match="Upgrade"):
        dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None)
    assert recorder == []
    _install(tmp_path, descriptor)
    binary = "llama-server" if engine == "llamacpp-engine" else "python"
    _binary(tmp_path, binary)
    checks = []
    monkeypatch.setattr(
        llama_server,
        "check_decision_engine_args",
        lambda weights, args: checks.append((weights, args)),
    )
    assert dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None) == 7
    assert len(recorder) == 1
    assert bool(checks) is (engine == "llamacpp-engine")
    if checks:
        assert checks[0][1] == pointer["engine_args"]


@pytest.mark.parametrize(
    "engine,case",
    [
        ("llamacpp-engine", "missing-run"),
        ("llamacpp-engine", "missing-decision"),
        ("laya-engine", "missing-run"),
        ("laya-engine", "missing-decision"),
        ("laya-engine", "bad-command"),
    ],
)
def test_incompatible_decision_serve_is_not_advertised(tmp_path, engine, case):
    descriptor = _recipe(engine)
    if case == "missing-run":
        descriptor.pop("run")
    elif case == "missing-decision":
        descriptor["run"] = {}
    else:
        descriptor["serve"]["decision"]["args"][2] = "other_adapter"
    _install(tmp_path, descriptor)
    pointer = _pointer(engine, task="decision", _pointer_path="installed/pointer.json")
    message = (
        "incompatible with its Python adapter"
        if case == "bad-command"
        else "lacks decision run metadata"
    )
    for resolver in (engine_descriptor.serve_entry, engine_descriptor.has_serve_path):
        with pytest.raises(EngineDescriptorError, match=message) as caught:
            resolver(str(tmp_path), pointer)
        assert caught.value.engine == engine
        assert caught.value.pointer_path == pointer["_pointer_path"]


@pytest.mark.parametrize(
    "binary,args",
    [
        ("llama-server", ["-m", "${WEIGHTS}"]),
        ("${PYTHON}", ["-I", "-m", "other_adapter", "serve"]),
        ("${PYTHON}", ["-m", "conda_model_laya", "serve"]),
        ("${PYTHON}", ["-I", "-m", "conda_model_laya", "decide"]),
    ],
)
def test_decision_python_mode_rejects_incompatible_serve_commands(
    tmp_path, recorder, binary, args
):
    descriptor = _recipe("laya-engine")
    descriptor["serve"]["decision"].update(binary=binary, args=args)
    _install(tmp_path, descriptor)
    _binary(tmp_path, "python")
    _binary(tmp_path, "llama-server")
    with pytest.raises(
        EngineDescriptorError, match="incompatible with its Python adapter"
    ):
        dispatch.serve_model(
            str(tmp_path),
            _pointer("laya-engine", task="decision"),
            "localhost",
            "8000",
            None,
        )
    assert recorder == []


def test_legacy_text_descriptor_can_still_serve(tmp_path, recorder):
    descriptor = _recipe("llamacpp-engine")
    descriptor.pop("run")
    descriptor.pop("chat")
    _install(tmp_path, descriptor)
    _binary(tmp_path, "llama-server")
    assert (
        dispatch.serve_model(
            str(tmp_path), _pointer("llamacpp-engine"), "localhost", "8000", None
        )
        == 7
    )
    assert len(recorder) == 1


@pytest.mark.parametrize("operation", ["run", "chat"])
def test_legacy_text_descriptor_does_not_fall_back_to_an_engine_handler(
    tmp_path, operation
):
    descriptor = _recipe("llamacpp-engine")
    descriptor.pop("run")
    descriptor.pop("chat")
    _install(tmp_path, descriptor)
    resolver = (
        dispatch._run_handler_for if operation == "run" else dispatch._chat_handler_for
    )
    with pytest.raises(EngineDescriptorError, match="Upgrade llamacpp-engine"):
        resolver(_pointer("llamacpp-engine"), str(tmp_path))


MATRIX = [
    ("llamacpp-engine", "text-generation", "llama-cli", "llama-cli", True),
    ("mlx-engine", "text-generation", "mlx-generate", "mlx-chat", True),
    ("vllm-engine", "text-generation", "vllm-generate", None, True),
    ("airllm-engine", "text-generation", "python", None, False),
    ("llamacpp-engine", "decision", "systemone-server", None, True),
    ("laya-engine", "decision", "python", None, True),
    ("whispercpp-engine", "speech-to-text", "whisper-cli", None, False),
    ("llamacpp-engine", "image-text-to-text", "llama-mtmd", None, False),
    ("diffusers-engine", "text-to-image", "python", None, False),
    ("llamacpp-engine", "embedding", None, None, False),
    ("onnx-engine", "text-generation", None, None, False),
]


def test_renamed_decision_engine_runs_server_guard(tmp_path, recorder, monkeypatch):
    descriptor = _recipe("llamacpp-engine")
    descriptor["engine"] = "custom-engine"
    _install(tmp_path, descriptor)
    _binary(tmp_path, "llama-server")
    checked = []
    monkeypatch.setattr(
        llama_server,
        "check_decision_engine_args",
        lambda weights, args: checked.append((weights, args)),
    )
    pointer = _pointer(
        "custom-engine", task="decision", engine_args=["--ctx-size", "512"]
    )
    assert dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None) == 7
    assert checked[0][1] == pointer["engine_args"]
    assert len(recorder) == 1


@pytest.mark.parametrize("malformed", ["weights", "context"])
def test_decision_server_guard_rejects_bad_gguf_or_args_without_launch(
    tmp_path, recorder, malformed
):
    import struct

    descriptor = _recipe("llamacpp-engine")
    _install(tmp_path, descriptor)
    _binary(tmp_path, "llama-server")
    pointer = _pointer("llamacpp-engine", task="decision", engine_args=[])
    model_dir = tmp_path / "share" / "conda-model" / pointer["model_id"]
    model_dir.mkdir(parents=True)
    weights = model_dir / "model.gguf"
    if malformed == "weights":
        weights.write_bytes(b"not gguf")
        message = "not a GGUF file"
    else:

        def string(value):
            data = value.encode("utf-8")
            return struct.pack("<Q", len(data)) + data

        pairs = [
            ("general.architecture", "synthetic"),
            ("synthetic.decision.type", "kev"),
        ]
        weights.write_bytes(
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, len(pairs))
            + b"".join(
                string(key) + struct.pack("<I", 8) + string(value)
                for key, value in pairs
            )
        )
        message = "no valid context length"
    with pytest.raises(DecisionEngineError, match=message):
        dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None)
    assert recorder == []


@pytest.mark.parametrize("error_type", [DecisionEngineError, DecisionEngineArgsError])
def test_decision_serve_guard_failure_names_the_pointer_before_launch(
    tmp_path, recorder, monkeypatch, error_type
):
    descriptor = _recipe("llamacpp-engine")
    _install(tmp_path, descriptor)
    _binary(tmp_path, "llama-server")
    pointer = _pointer(
        "llamacpp-engine", task="decision", engine_args=["--ctx-size", "1024"]
    )
    error = error_type("invalid decision configuration")
    checked = []

    def refuse(weights, engine_args):
        checked.append((weights, engine_args))
        raise error

    monkeypatch.setattr(llama_server, "check_decision_engine_args", refuse)
    with pytest.raises(
        error_type, match="conda-model.json: invalid decision configuration"
    ) as caught:
        dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None)
    assert caught.value.__cause__ is error
    if isinstance(caught.value, DecisionEngineArgsError):
        assert caught.value.pointer_path == str(
            tmp_path / "share" / "conda-model" / "tiny-model" / "conda-model.json"
        )
        assert caught.value.field == error.field
    assert checked[0][1] == pointer["engine_args"]
    assert recorder == []


def test_decision_serve_guards_only_pointer_args_and_preserves_user_overrides(
    tmp_path, recorder, monkeypatch
):
    _install(tmp_path, _recipe("llamacpp-engine"))
    binary = _binary(tmp_path, "llama-server")
    pointer = _pointer(
        "llamacpp-engine", task="decision", engine_args=["--ctx-size", "1024"]
    )
    checked = []
    monkeypatch.setattr(
        llama_server,
        "check_decision_engine_args",
        lambda weights, args: checked.append(list(args)),
    )
    dispatch.serve_model(
        str(tmp_path), pointer, "localhost", "8000", None, ["--ctx-size", "512"]
    )
    assert checked == [["--ctx-size", "1024"]]
    assert recorder[0][0] == [
        str(binary),
        "-m",
        str(tmp_path / "share" / "conda-model" / "tiny-model" / "model.gguf"),
        "--host",
        "localhost",
        "--port",
        "8000",
        "--ctx-size",
        "1024",
        "--ctx-size",
        "512",
    ]


def test_empty_serve_entry_never_launches(tmp_path, recorder):
    _install(tmp_path, _descriptor(serve={}))
    with pytest.raises(EngineDescriptorError, match="no serve path"):
        dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
    assert recorder == []


def test_weights_resolve_from_the_installed_pointer_without_materializing(
    tmp_path, recorder, monkeypatch
):
    _install(tmp_path, _descriptor())
    _binary(tmp_path)
    pointer = _pointer(_pointer_path="diagnostic/conda-model.json")
    seen = []
    real_resolve = ensure.resolved_weights_path

    def resolve(value, directory):
        seen.append((value, directory))
        return real_resolve(value, directory)

    def no_fetch(*args, **kwargs):
        raise AssertionError("front ends own materialization")

    monkeypatch.setattr(ensure, "resolved_weights_path", resolve)
    monkeypatch.setattr(ensure, "ensure_weights", no_fetch)
    dispatch.serve_model(str(tmp_path), pointer, "localhost", "8000", None)
    assert seen == [(pointer, str(tmp_path / "share" / "conda-model" / "tiny-model"))]
    assert recorder[0][0][2] == str(
        tmp_path / "share" / "conda-model" / "tiny-model" / "model.gguf"
    )


def test_env_auth_preserves_inherited_environment_and_does_not_leak_to_parent(
    tmp_path, recorder, monkeypatch
):
    _install(
        tmp_path,
        _descriptor(serve={"text-generation": _entry(auth={"env": "ENGINE_API_KEY"})}),
    )
    _binary(tmp_path)
    monkeypatch.setenv("ENGINE_API_KEY", "inherited")
    dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", "provided")
    assert recorder[0][1]["env"]["ENGINE_API_KEY"] == "provided"
    assert "provided" not in recorder[0][0]
    assert os.environ["ENGINE_API_KEY"] == "inherited"
    dispatch.serve_model(str(tmp_path), _pointer(), "localhost", "8000", None)
    assert recorder[1][1]["env"]["ENGINE_API_KEY"] == "inherited"


def test_runtime_descriptor_support_stays_stdlib_only(tmp_path):
    """Resolving every Python-adapter task imports neither the adapter nor conda, the plugin or a
    framework. ``-S`` hides site-packages, so any such import would fail the child process."""
    tasks = ("text-generation", "decision", "text-to-image")
    _install(
        tmp_path,
        _descriptor(
            module="fake_adapter", run=dict.fromkeys(tasks, "python"), serve={}
        ),
    )
    code = f"""
import sys
from conda_model_core import cli, decision, dispatch, engine_descriptor, gc
for task in {tasks!r}:
    pointer = {{"engine": "test-engine", "task": task}}
    handler = dispatch._run_handler_for(pointer, {str(tmp_path)!r})
    assert handler.func is dispatch._run_python_adapter, task
for name in ("jsonschema", "conda", "conda_model", "fake_adapter", "torch"):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-S", "-c", code],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        check=True,
    )
