from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from conda_model_core import cli, dispatch, ensure, fetch, gc, paths
from conda_model_core.exceptions import (
    EngineDescriptorError,
    PointerValidationError,
)
from conda_model_core.inventory import inventory

REVISION = "1" * 40


def _file(filename="model.gguf", payload=b"verified") -> dict:
    return {
        "filename": filename,
        "source_url": f"https://example.invalid/{REVISION}/{filename}",
        "source_sha256": sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _pointer(model_id="example-model", files=None, **fields) -> dict:
    files = [_file()] if files is None else files
    return {
        "schema_version": 2,
        "model_id": model_id,
        "format": "gguf",
        "quant": "q4_k_m",
        "engine": "llamacpp-engine",
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": REVISION if files else "main",
        "weights_subpath": files[0]["filename"] if len(files) == 1 else "",
        "files": files,
        **fields,
    }


def _install(prefix: Path, pointer: dict) -> Path:
    path = prefix / "share" / "conda-model" / pointer["model_id"] / "conda-model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")
    return path


def _descriptor(prefix: Path, engine="llamacpp-engine", serve=None) -> Path:
    if serve is None:
        serve = {
            "text-generation": {
                "binary": "llama-server",
                "args": ["-m", "${WEIGHTS}", "--host", "${HOST}", "--port", "${PORT}"],
                "protocol": "openai",
                "endpoint": "/v1",
                "auth": {"flag": "--api-key"},
                "extra_args": True,
            },
            "decision": {
                "binary": "llama-server",
                "args": ["-m", "${WEIGHTS}", "--host", "${HOST}", "--port", "${PORT}"],
                "protocol": "systemone/v1",
                "endpoint": "/v1/systemone",
            },
        }
    path = (
        prefix
        / "share"
        / "conda-model"
        / "engines"
        / engine
        / "conda-model-engine.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "engine": engine,
                "runtime": "llama.cpp",
                "run": {},
                "serve": serve,
            }
        ),
        encoding="utf-8",
    )
    return path


def _record(prefix: Path, name: str, **fields) -> Path:
    path = prefix / "conda-meta" / f"{name}-1.0-0.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, **fields}), encoding="utf-8")
    return path


def test_inventory_has_exact_versioned_shape_and_sorted_models(tmp_path):
    prefix = tmp_path / "prefix"
    zulu = _install(prefix, _pointer("zulu"))
    alpha = _install(
        prefix,
        _pointer(
            "alpha",
            interface="decision/v1",
            task="decision",
            engine_args=["--ctx-size", "4096"],
            future_field="not part of inventory",
        ),
    )
    (alpha.parent / "model.gguf").write_bytes(b"verified")
    descriptor_path = _descriptor(prefix)
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    descriptor["run"] = {"decision": "systemone-server"}
    descriptor_path.write_text(json.dumps(descriptor), encoding="utf-8")

    assert inventory(str(prefix)) == {
        "inventory_version": 1,
        "models": [
            {
                "model_id": "alpha",
                "format": "gguf",
                "quant": "q4_k_m",
                "engine": "llamacpp-engine",
                "task": "decision",
                "interface": "decision/v1",
                "license": "Apache-2.0",
                "weights_path": str(alpha.parent / "model.gguf"),
                "weights_present": True,
                "size_bytes": 8,
                "engine_args": ["--ctx-size", "4096"],
                "serve": {"protocol": "systemone/v1", "endpoint": "/v1/systemone"},
                "gpu_mem_floor": None,
            },
            {
                "model_id": "zulu",
                "format": "gguf",
                "quant": "q4_k_m",
                "engine": "llamacpp-engine",
                "task": "text-generation",
                "interface": None,
                "license": "Apache-2.0",
                "weights_path": str(zulu.parent / "model.gguf"),
                "weights_present": False,
                "size_bytes": 8,
                "engine_args": [],
                "serve": {"protocol": "openai", "endpoint": "/v1"},
                "gpu_mem_floor": None,
            },
        ],
    }


@pytest.mark.parametrize(
    "state", ["missing-prefix", "empty-model-root", "engines-only"]
)
def test_inventory_empty_prefix_and_reserved_engine_directory(tmp_path, state):
    prefix = tmp_path / "prefix"
    if state == "empty-model-root":
        (prefix / "share" / "conda-model").mkdir(parents=True)
    elif state == "engines-only":
        descriptor = _descriptor(prefix)
        (descriptor.parent.parent / "conda-model.json").write_text(
            "not json", encoding="utf-8"
        )

    assert inventory(str(prefix)) == {"inventory_version": 1, "models": []}


@pytest.mark.parametrize("reserved_name", ["Engines", "ENGINES", "eNgInEs"])
def test_inventory_skips_case_variants_of_reserved_engine_directory(
    tmp_path, reserved_name
):
    prefix = tmp_path / "prefix"
    descriptor = _descriptor(prefix)
    reserved = descriptor.parent.parent.rename(
        descriptor.parent.parent.parent / reserved_name
    )
    (reserved / "conda-model.json").write_text("not json", encoding="utf-8")

    assert inventory(str(prefix)) == {"inventory_version": 1, "models": []}


@pytest.mark.parametrize(
    ("state", "present"),
    [
        ("missing", False),
        ("regular", True),
        ("corrupt-same-size", True),
        ("wrong-size", False),
        ("directory", False),
        ("symlink", False),
        ("broken-symlink", False),
    ],
)
def test_inventory_weights_presence_is_size_only(tmp_path, monkeypatch, state, present):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    weights = pointer_path.parent / "model.gguf"
    if state == "regular":
        weights.write_bytes(b"verified")
    elif state == "corrupt-same-size":
        weights.write_bytes(b"badbytes")
    elif state == "wrong-size":
        weights.write_bytes(b"bad")
    elif state == "directory":
        weights.mkdir()
    elif state in {"symlink", "broken-symlink"}:
        outside = tmp_path / "outside"
        if state == "symlink":
            outside.write_bytes(b"verified")
        weights.symlink_to(outside)

    def forbidden(*args, **kwargs):
        pytest.fail("inventory must not hash, download, or materialize weights")

    monkeypatch.setattr(ensure, "ensure_weights", forbidden)
    monkeypatch.setattr(ensure, "materialization_complete", forbidden)
    monkeypatch.setattr(ensure, "download_to_cache", forbidden)
    for name in ("file_matches", "file_verified", "verified_stat", "download_to_cache"):
        monkeypatch.setattr(fetch, name, forbidden)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(fetch.hashlib, "sha256", forbidden)

    assert inventory(str(prefix))["models"][0]["weights_present"] is present
    assert not Path(paths.cache_dir(str(prefix))).exists()
    assert not list(pointer_path.parent.glob(f"{ensure.OWNERSHIP_RECEIPT_PREFIX}*"))


def test_inventory_weights_stat_permission_error_is_not_hidden(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    weights = str(pointer_path.parent / "model.gguf")
    original = os.lstat

    def inaccessible(path, *args, **kwargs):
        if os.fspath(path) == weights:
            raise PermissionError("weights cannot be inspected")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", inaccessible)

    with pytest.raises(PermissionError, match="weights cannot be inspected"):
        inventory(str(prefix))


@pytest.mark.parametrize("complete", [False, True])
def test_inventory_multifile_weights_use_flat_directory_and_declared_sum(
    tmp_path, complete
):
    prefix = tmp_path / "prefix"
    pointer = _pointer(
        files=[_file("first.safetensors", b"first"), _file("second.json", b"second")],
        format="safetensors",
        layout={"second.json": "tokenizer/config.json"},
    )
    pointer_path = _install(prefix, pointer)
    _descriptor(prefix)
    (pointer_path.parent / "first.safetensors").write_bytes(b"first")
    if complete:
        (pointer_path.parent / "second.json").write_bytes(b"second")

    model = inventory(str(prefix))["models"][0]

    assert model["weights_path"] == str(pointer_path.parent)
    assert model["weights_present"] is complete
    assert model["size_bytes"] == 11


@pytest.mark.parametrize(
    "serve",
    [
        {},
        {
            "other-task": {
                "binary": "server",
                "args": [],
                "protocol": "custom",
                "endpoint": "/custom",
            }
        },
    ],
)
def test_inventory_solve_only_and_absent_serve_task(tmp_path, serve):
    prefix = tmp_path / "prefix"
    _install(prefix, _pointer(files=[]))
    _descriptor(prefix, serve=serve)

    model = inventory(str(prefix))["models"][0]

    assert model["weights_path"] == ""
    assert model["weights_present"] is True
    assert model["size_bytes"] == 0
    assert model["serve"] is None


def test_inventory_uses_installed_descriptor_protocol_not_engine_defaults(tmp_path):
    prefix = tmp_path / "prefix"
    _install(prefix, _pointer())
    _descriptor(
        prefix,
        serve={
            "text-generation": {
                "binary": "custom-server",
                "args": [],
                "protocol": "custom/v2",
                "endpoint": "/custom/v2",
                "auth": {"env": "CUSTOM_API_KEY"},
                "extra_args": False,
            }
        },
    )

    assert inventory(str(prefix))["models"][0]["serve"] == {
        "protocol": "custom/v2",
        "endpoint": "/custom/v2",
    }


@pytest.mark.parametrize("separator", ["/", "\\"])
@pytest.mark.parametrize(("model_floor", "engine_floor"), [(24, 16), (4, 32)])
def test_inventory_gpu_floor_uses_pointer_ownership_and_engine_name(
    tmp_path, separator, model_floor, engine_floor
):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer(engine="vllm-engine"))
    _descriptor(prefix, engine="vllm-engine", serve={})
    _record(
        prefix,
        "weight-pointer-package",
        files=[pointer_path.relative_to(prefix).as_posix().replace("/", separator)],
        constrains=["__gpu_mem >=2", f"__gpu_mem >={model_floor}"],
    )
    _record(prefix, "vllm-engine", constrains=[f"__gpu_mem >={engine_floor}"])
    _record(prefix, "example-model", constrains=["__gpu_mem >=128"])
    _record(prefix, "another-engine", constrains=["__gpu_mem >=256"])

    assert inventory(str(prefix))["models"][0]["gpu_mem_floor"] == max(
        model_floor, engine_floor
    )


@pytest.mark.parametrize(
    ("spec", "floor"),
    [
        ("__gpu_mem >=16", 16),
        ("__gpu_mem>=16", 16),
        ("__gpu_mem >= 16", 16),
        ("__gpu_mem ==16", 16),
        ("__gpu_mem == 16", 16),
        ("__gpu_mem[version='>=16']", 16),
        ('__gpu_mem[version=">=16"]', 16),
        ("__gpu_mem[version='==16',build='0']", 16),
        ("__gpu_mem[build='0', version='>=16,<32']", 16),
        ("__gpu_mem >=16,<32 0", 16),
        ("__gpu_mem >=8, >=16, <32", 16),
        ("__gpu_mem[version='>=8,>=16,<32']", 16),
        ("__gpu_mem[version=>=16]", 16),
        ("defaults::__gpu_mem >=16", 16),
        ("__gpu_mem >=0", 0),
        ("__gpu_mem >16", None),
        ("__gpu_mem >=16.5", None),
        ("__gpu_mem >=16.0", None),
        ("__gpu_mem >=-16", None),
        ("__gpu_mem >=16*", None),
        ("__gpu_mem >=16|>=8", None),
        ("__gpu_mem[version='>=16|>=8']", None),
        ("__gpu_mem[build='>=16']", None),
        ("__gpu_mem[version='>=16'", None),
        ("__gpu_mem <=16", None),
        ("__gpu_mem", None),
        ("__gpu_mem_extra >=16", None),
        ("other__gpu_mem >=16", None),
        ("python >=16", None),
    ],
)
def test_inventory_gpu_floor_parses_integer_matchspec_bounds(tmp_path, spec, floor):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    _record(
        prefix,
        "pointer-package",
        files=[pointer_path.relative_to(prefix).as_posix()],
        constrains=[spec],
    )

    assert inventory(str(prefix))["models"][0]["gpu_mem_floor"] == floor


@pytest.mark.parametrize("record_source", ["model", "engine", "neither"])
def test_inventory_gpu_floor_handles_missing_records(tmp_path, record_source):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    if record_source == "model":
        _record(
            prefix,
            "pointer-package",
            files=[pointer_path.relative_to(prefix).as_posix()],
            constrains=["__gpu_mem >=12"],
        )
    elif record_source == "engine":
        _record(prefix, "llamacpp-engine", constrains=["__gpu_mem >=12"])

    expected = None if record_source == "neither" else 12
    assert inventory(str(prefix))["models"][0]["gpu_mem_floor"] == expected


@pytest.mark.parametrize(
    "contents",
    ["not json", "[]", '{"name": 1}', '{"files": "path"}', '{"constrains": [1]}'],
)
def test_inventory_invalid_package_records_raise_instead_of_hiding_floors(
    tmp_path, contents
):
    prefix = tmp_path / "prefix"
    _install(prefix, _pointer())
    _descriptor(prefix)
    record_path = _record(prefix, "broken")
    record_path.write_text(contents, encoding="utf-8")

    with pytest.raises(PointerValidationError, match="installed package record"):
        inventory(str(prefix))


@pytest.mark.parametrize(
    "state", ["invalid-json", "invalid-pointer", "mismatched-id", "symlink"]
)
def test_inventory_invalid_pointer_propagates_typed_error(tmp_path, state):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    if state == "invalid-json":
        pointer_path.write_text("not json", encoding="utf-8")
    elif state == "invalid-pointer":
        pointer_path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    elif state == "mismatched-id":
        pointer_path.write_text(
            json.dumps(_pointer("different-model")), encoding="utf-8"
        )
    elif state == "symlink":
        target = tmp_path / "pointer.json"
        pointer_path.rename(target)
        pointer_path.symlink_to(target)

    with pytest.raises(PointerValidationError):
        inventory(str(prefix))


def test_inventory_rejects_symlinked_model_directory(tmp_path):
    prefix = tmp_path / "prefix"
    pointer_path = _install(prefix, _pointer())
    _descriptor(prefix)
    outside = tmp_path / "outside"
    pointer_path.parent.rename(outside)
    pointer_path.parent.symlink_to(outside, target_is_directory=True)

    with pytest.raises(PointerValidationError, match="symlinked components"):
        inventory(str(prefix))


@pytest.mark.parametrize(
    "state", ["missing", "invalid-json", "invalid-descriptor", "symlink"]
)
def test_inventory_descriptor_errors_propagate_without_fallback(tmp_path, state):
    prefix = tmp_path / "prefix"
    _install(prefix, _pointer())
    if state != "missing":
        descriptor = _descriptor(prefix)
        if state == "invalid-json":
            descriptor.write_text("not json", encoding="utf-8")
        elif state == "invalid-descriptor":
            descriptor.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
        elif state == "symlink":
            target = tmp_path / "descriptor.json"
            descriptor.rename(target)
            descriptor.symlink_to(target)

    with pytest.raises(EngineDescriptorError):
        inventory(str(prefix))


def test_inventory_imports_without_conda_or_jsonschema():
    runtime = Path(__file__).parents[1] / "src"
    code = f"""
import builtins
import sys
sys.path.insert(0, {str(runtime)!r})
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {{'conda', 'jsonschema'}}:
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from conda_model_core.inventory import inventory
assert callable(inventory)
"""

    subprocess.run([sys.executable, "-I", "-c", code], check=True)


@pytest.mark.parametrize("reserved_name", ["engines", "Engines", "ENGINES", "eNgInEs"])
def test_gc_preserves_empty_reserved_engine_directory(tmp_path, reserved_name):
    prefix = tmp_path / "prefix"
    engines = prefix / "share" / "conda-model" / reserved_name
    engines.mkdir(parents=True)

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert engines.is_dir()


@pytest.mark.parametrize("reserved_name", ["engines", "Engines", "ENGINES", "eNgInEs"])
def test_gc_never_reaps_reserved_engine_directory_contents(
    tmp_path, monkeypatch, reserved_name
):
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)
    prefix = tmp_path / "prefix"
    descriptor = _descriptor(prefix)
    if reserved_name != "engines":
        engines = descriptor.parent.parent.rename(
            descriptor.parent.parent.parent / reserved_name
        )
        descriptor = engines / descriptor.parent.name / descriptor.name
    descriptor_bytes = descriptor.read_bytes()
    engines = descriptor.parent.parent
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    blob = cache / ("a" * 64 + ".json")
    blob.write_bytes(b"reserved")
    reserved_link = engines / "reserved.json"
    os.link(blob, reserved_link)
    ensure._write_ownership_receipt(
        str(engines), reserved_link.name, sha256(b"reserved").hexdigest(), 8
    )
    receipt = Path(ensure.ownership_receipt_path(str(engines), reserved_link.name))

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert gc.sweep(str(prefix)) == []
    assert descriptor.read_bytes() == descriptor_bytes
    assert reserved_link.read_bytes() == b"reserved"
    assert receipt.exists()
    assert blob.exists()


@pytest.mark.parametrize("reserved_name", ["engines", "Engines", "ENGINES", "eNgInEs"])
@pytest.mark.parametrize("location", ["root", "current-env", "other-env"])
def test_gc_live_pointer_scan_skips_reserved_engines_in_every_environment(
    tmp_path, monkeypatch, location, reserved_name
):
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)
    root = tmp_path / "root"
    prefix = root / "envs" / "current"
    candidates = {
        "root": root,
        "current-env": prefix,
        "other-env": root / "envs" / "other",
    }
    descriptor = _descriptor(candidates[location])
    if reserved_name != "engines":
        engines = descriptor.parent.parent.rename(
            descriptor.parent.parent.parent / reserved_name
        )
        descriptor = engines / descriptor.parent.name / descriptor.name
    reserved_pointer = descriptor.parent.parent / "conda-model.json"
    reserved_pointer.write_text(json.dumps(_pointer()), encoding="utf-8")
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    blob = Path(paths.cached_path(_file()["source_sha256"], str(prefix), "model.gguf"))
    blob.write_bytes(b"verified")
    original = gc.load_pointer

    def load(path):
        if Path(path) == reserved_pointer:
            pytest.fail("GC must not read engines as a model in any environment")
        return original(path)

    monkeypatch.setattr(gc, "load_pointer", load)
    live_pointer = _install(
        prefix, _pointer("live-model", files=[_file("live.gguf", b"live")])
    )
    live_blob = Path(
        paths.cached_path(sha256(b"live").hexdigest(), str(prefix), "live.gguf")
    )
    live_blob.write_bytes(b"live")

    assert gc._live_cache_entries(str(prefix)) == {live_blob.name}
    assert gc.sweep(str(prefix)) == [str(blob)]
    assert live_pointer.exists()
    assert live_blob.exists()
    assert descriptor.exists()
    assert reserved_pointer.exists()
    assert cache.exists()


@pytest.fixture
def frontend_read_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("list must not hash, fetch, materialize, or launch an engine")

    monkeypatch.setattr(ensure, "ensure_weights", forbidden)
    monkeypatch.setattr(ensure, "materialization_complete", forbidden)
    monkeypatch.setattr(ensure, "download_to_cache", forbidden)
    for name in ("file_matches", "file_verified", "verified_stat", "download_to_cache"):
        monkeypatch.setattr(fetch, name, forbidden)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(fetch.hashlib, "sha256", forbidden)
    monkeypatch.setattr(dispatch.subprocess, "run", forbidden)
    monkeypatch.setattr(dispatch, "serve_model", forbidden)
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)


def _snapshot(prefix):
    return {
        str(path.relative_to(prefix)): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in prefix.rglob("*")
    }


@pytest.mark.parametrize("source", ["override", "bin", "Scripts"])
def test_cm_list_resolves_own_prefix_instead_of_active_environment(
    tmp_path, monkeypatch, capsys, frontend_read_only, source
):
    prefix = tmp_path / "target"
    _install(prefix, _pointer("target-model"))
    _descriptor(prefix)
    active = tmp_path / "active"
    _install(active, _pointer("active-model"))
    _descriptor(active)
    monkeypatch.setenv("CONDA_PREFIX", str(active))
    if source == "override":
        monkeypatch.setenv("CONDA_MODEL_PREFIX", str(prefix))
        monkeypatch.setattr(sys, "argv", [str(active / "bin" / "cm")])
    else:
        monkeypatch.delenv("CONDA_MODEL_PREFIX", raising=False)
        monkeypatch.setattr(sys, "argv", [str(prefix / source / "cm")])

    assert cli.main(["list", "--json"]) == 0

    output = capsys.readouterr()
    assert [model["model_id"] for model in json.loads(output.out)["models"]] == [
        "target-model"
    ]
    assert output.err == ""


@pytest.mark.parametrize(
    "tokens",
    [
        ["--unknown"],
        ["--verbose"],
        ["example-model"],
        ["--"],
        ["--json", "--unknown"],
        ["--json", "--json"],
        ["--json=true"],
        ["-p", "/prefix"],
        ["--json", "--", "--threads", "2"],
    ],
)
def test_cm_list_rejects_unrecognized_arguments_before_inventory(
    monkeypatch, capsys, tokens
):
    def forbidden(*args):
        pytest.fail("invalid list arguments must not inspect an environment")

    monkeypatch.setattr(cli, "inventory", forbidden)
    monkeypatch.setattr(cli, "_self_prefix", forbidden)

    assert cli.main(["list", *tokens]) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "usage: cm list [--json]\n"


def test_cm_usage_and_module_text_include_list(capsys):
    assert cli.main(["--help"]) == 0
    assert "cm list [--json]" in capsys.readouterr().out
    assert "list [--json]" in cli.__doc__
    assert "additionally carries ``search``/``list``" not in cli.__doc__
