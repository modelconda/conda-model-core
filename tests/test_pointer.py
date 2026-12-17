import json
import os
from copy import deepcopy
from errno import EXDEV
from hashlib import sha256
from pathlib import Path

import jsonschema
import pytest

from conda_model_core import cli, ensure
from tests.helpers import REVISION
from tests.helpers import file_entry as _file
from tests.helpers import pointer as _pointer

ROOT = Path(__file__).parents[1]
POINTER_SCHEMA = json.loads(
    (ROOT / "schemas" / "conda-model.v2.schema.json").read_text(encoding="utf-8")
)
POINTER_SCHEMA_VALIDATOR = jsonschema.Draft202012Validator(
    POINTER_SCHEMA, format_checker=jsonschema.FormatChecker()
)


def _schema_errors(pointer):
    return list(POINTER_SCHEMA_VALIDATOR.iter_errors(pointer))


def _write_pointer(path, pointer):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pointer), encoding="utf-8")


def test_validate_pointer_accepts_current_single_multi_and_solve_only_v2():
    single = _pointer()
    multi = _pointer([_file("model.gguf"), _file("projector.gguf")])
    solve_only = _pointer([])

    assert ensure.validate_pointer(single) is single
    assert ensure.validate_pointer(multi) is multi
    assert ensure.validate_pointer(solve_only) is solve_only


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "engines"),
        ("model_id", "Engines"),
        ("model_id", "ENGINES"),
        ("model_id", "eNgInEs"),
        ("model_id", "engineſ"),
        ("model_id", "\ud800"),
        ("engine_args", "--ctx-size"),
        ("engine_args", {}),
        ("engine_args", [""]),
        ("engine_args", ["bad\0argument"]),
        ("engine_args", ["\ud800"]),
        ("engine_args", [1]),
        ("engine_args", [True]),
        ("source_purl", "https://huggingface.co/example/model"),
        ("source_purl", ""),
        ("source_purl", 1),
    ],
)
def test_pointer_extensions_reject_invalid_values_in_runtime_and_schema(field, value):
    pointer = _pointer()
    pointer[field] = value

    with pytest.raises(ensure.PointerValidationError, match=field):
        ensure.validate_pointer(pointer)
    assert _schema_errors(pointer)


@pytest.mark.parametrize(
    "flag",
    [
        "--host",
        "--port",
        "--api-key",
        "--api-key-file",
        "--ssl-key-file",
        "--ssl-cert-file",
        "-m",
        "--model",
    ],
)
@pytest.mark.parametrize("suffix", ["", "=denied"])
def test_engine_args_deny_binding_auth_tls_and_model_selection(flag, suffix):
    pointer = _pointer()
    pointer["engine_args"] = [flag + suffix]

    with pytest.raises(ensure.PointerValidationError, match="engine_args"):
        ensure.validate_pointer(pointer)
    assert _schema_errors(pointer)


@pytest.mark.parametrize(
    "engine_args",
    [
        [],
        ["--ctx-size", "4096", "--batch-size=4096", "literal value", "${WEIGHTS}"],
    ],
    ids=["empty", "literal-argv"],
)
def test_engine_args_accept_literal_values_in_runtime_and_schema(engine_args):
    pointer = _pointer()
    pointer["engine_args"] = engine_args

    assert ensure.validate_pointer(pointer) is pointer
    assert pointer["engine_args"] == engine_args
    assert _schema_errors(pointer) == []


@pytest.mark.parametrize(
    "source_purl",
    [
        "pkg:generic/example-model@1.0.0",
        f"pkg:huggingface/org/example-model@{REVISION}",
    ],
)
def test_source_purl_accepts_pkg_prefix_and_matching_hf_revision(source_purl):
    pointer = _pointer()
    pointer["source_purl"] = source_purl

    assert ensure.validate_pointer(pointer) is pointer
    assert _schema_errors(pointer) == []


def test_pointer_validation_preserves_unknown_top_level_and_file_keys():
    pointer = _pointer()
    pointer["future_field"] = {"enabled": True}
    pointer["files"][0]["future_file_field"] = ["preserved"]

    assert ensure.validate_pointer(pointer) is pointer
    assert pointer["future_field"] == {"enabled": True}
    assert pointer["files"][0]["future_file_field"] == ["preserved"]
    assert _schema_errors(pointer) == []


@pytest.mark.parametrize(
    "case",
    [
        "hf-revision",
        "weights-subpath",
        "portable-duplicate",
        "undeclared-layout-key",
        "layout-collision",
    ],
)
def test_runtime_only_cross_field_constraints(case):
    pointer = _pointer()
    match = ""
    if case == "hf-revision":
        pointer["source_purl"] = f"pkg:huggingface/org/example-model@{'2' * 40}"
        match = "source_purl"
    elif case == "weights-subpath":
        pointer["weights_subpath"] = "other.gguf"
        match = "weights_subpath"
    elif case == "portable-duplicate":
        pointer = _pointer([_file("Model.gguf"), _file("model.gguf")])
        match = "duplicate filename"
    elif case == "undeclared-layout-key":
        pointer["layout"] = {"other.gguf": "other.gguf"}
        match = "declared filename"
    else:
        pointer = _pointer([_file("model.gguf"), _file("projector.gguf")])
        pointer["layout"] = {"projector.gguf": "model.gguf"}
        match = "same path"

    assert _schema_errors(pointer) == []
    with pytest.raises(ensure.PointerValidationError, match=match):
        ensure.validate_pointer(pointer)


def test_pointer_validation_error_remains_a_value_error():
    assert isinstance(ensure.PointerValidationError("invalid"), ValueError)


@pytest.mark.parametrize("value", [None, [], "pointer"])
def test_validate_pointer_rejects_non_object(value):
    with pytest.raises(ensure.PointerValidationError, match="JSON object"):
        ensure.validate_pointer(value)


@pytest.mark.parametrize("version", [True, "2", 1, 3])
def test_validate_pointer_rejects_unknown_or_non_integer_schema(version):
    pointer = _pointer()
    pointer["schema_version"] = version

    with pytest.raises(ensure.PointerValidationError, match="schema_version"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "files", [None, {}, "files", [_file("model.gguf"), "not-an-object"]]
)
def test_validate_pointer_rejects_bad_files_shape(files):
    pointer = _pointer()
    pointer["files"] = files

    with pytest.raises(ensure.PointerValidationError, match="files"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "filename",
    [
        "../x",
        "/x",
        r"C:\x",
        "D:escape",
        "a/b",
        r"a\b",
        ".",
        "..",
        "NUL",
        "COM1.txt",
        "trailing.",
        "trailing ",
        "bad\0name",
    ],
)
def test_validate_pointer_rejects_unsafe_filename(filename):
    pointer = _pointer([_file(filename)], weights_subpath=filename)

    with pytest.raises(ensure.PointerValidationError, match="relative path component"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("filename", ["\ud800", "\udcff"])
def test_validate_pointer_rejects_lone_unicode_surrogate(filename):
    pointer = _pointer([_file(filename)], weights_subpath=filename)

    with pytest.raises(ensure.PointerValidationError, match="valid UTF-8"):
        ensure.validate_pointer(pointer)
    assert _schema_errors(pointer)


@pytest.mark.parametrize("subpath", ["\ud800", "tokenizer/\udfff"])
def test_validate_pointer_rejects_lone_unicode_surrogate_in_layout(subpath):
    pointer = _pointer()
    pointer["layout"] = {"model.gguf": subpath}

    with pytest.raises(ensure.PointerValidationError, match="valid UTF-8"):
        ensure.validate_pointer(pointer)
    assert _schema_errors(pointer)


def test_validate_pointer_rejects_duplicate_filenames():
    pointer = _pointer([_file("model.gguf"), _file("model.gguf")])

    with pytest.raises(ensure.PointerValidationError, match="duplicate filename"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_pointer_filename_as_weight():
    pointer = _pointer([_file("conda-model.json")], weights_subpath="conda-model.json")

    with pytest.raises(ensure.PointerValidationError, match="reserved for the pointer"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_runtime_receipt_prefix():
    filename = f"{ensure.OWNERSHIP_RECEIPT_PREFIX}user.json"
    pointer = _pointer([_file(filename)], weights_subpath=filename)

    with pytest.raises(ensure.PointerValidationError, match="ownership prefix"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_rejects_case_insensitive_filename_collision():
    pointer = _pointer([_file("Model.gguf"), _file("model.gguf")])

    with pytest.raises(ensure.PointerValidationError, match="duplicate filename"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("weights_subpath", ["missing.gguf", "../model.gguf", 1])
def test_validate_pointer_rejects_invalid_weights_subpath(weights_subpath):
    pointer = _pointer(weights_subpath=weights_subpath)

    with pytest.raises(ensure.PointerValidationError, match="weights_subpath"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "url",
    [
        f"https://example.invalid/{REVISION}/model.gguf",
        "HTTPS://EXAMPLE.INVALID/model.gguf",
        "https://user@example.invalid/model.gguf",
        "https://example.invalid:443/model.gguf?download=1#weights",
        "https://[2001:db8::1]:8443/model.gguf",
    ],
)
def test_validate_pointer_accepts_https_source_urls_in_runtime_and_schema(url):
    pointer = _pointer()
    pointer["files"][0]["source_url"] = url

    assert ensure.validate_pointer(pointer) is pointer
    assert _schema_errors(pointer) == []


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/model",
        "file:///tmp/model",
        "https:",
        "https:///model",
        "https://:443/model",
        "https://user@/model",
        "https://example.invalid/model\n",
    ],
)
def test_validate_pointer_rejects_invalid_source_url(url):
    pointer = _pointer()
    pointer["files"][0]["source_url"] = url

    with pytest.raises(ensure.PointerValidationError, match="HTTPS URL"):
        ensure.validate_pointer(pointer)
    assert _schema_errors(pointer)


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "a" * 63, 1])
def test_validate_pointer_rejects_invalid_digest(digest):
    pointer = _pointer()
    pointer["files"][0]["source_sha256"] = digest

    with pytest.raises(ensure.PointerValidationError, match="SHA-256"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_requires_digest_field():
    pointer = _pointer()
    del pointer["files"][0]["source_sha256"]

    with pytest.raises(ensure.PointerValidationError, match="source_sha256"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize("size", [None, True, "42", 0, -1])
def test_validate_pointer_rejects_invalid_size(size):
    pointer = _pointer()
    pointer["files"][0]["size_bytes"] = size

    with pytest.raises(ensure.PointerValidationError, match="positive integer"):
        ensure.validate_pointer(pointer)


def test_validate_pointer_requires_immutable_revision_for_remote_files():
    pointer = _pointer()
    pointer["source_revision"] = "main"

    with pytest.raises(ensure.PointerValidationError, match="40-character commit"):
        ensure.validate_pointer(pointer)


@pytest.mark.parametrize(
    "model", ["../escape", "/escape", r"C:\escape", "D:escape", "a/b", r"a\b"]
)
def test_runtime_model_name_cannot_escape_installed_root(tmp_path, capsys, model):
    assert cli._load_pointer(str(tmp_path), model) is None
    assert "invalid model name" in capsys.readouterr().err


def test_resolver_never_returns_outside_pointer_directory(tmp_path):
    pointer = _pointer()
    resolved = ensure.resolved_weights_path(pointer, str(tmp_path))

    assert os.path.commonpath((str(tmp_path), resolved)) == str(tmp_path)

    escaped = deepcopy(pointer)
    escaped["files"][0]["filename"] = "../escape"
    escaped["weights_subpath"] = "../escape"
    with pytest.raises(ensure.PointerValidationError):
        ensure.resolved_weights_path(escaped, str(tmp_path))


def test_ensure_rejects_pointer_outside_target_prefix(tmp_path):
    other_prefix = tmp_path / "other"
    pointer_path = (
        other_prefix / "share" / "conda-model" / "example-model" / "conda-model.json"
    )
    _write_pointer(pointer_path, _pointer([]))

    with pytest.raises(ensure.PointerValidationError, match="directly beneath"):
        ensure.ensure_weights(str(pointer_path), str(tmp_path / "target"))


def test_ensure_rejects_symlinked_model_directory(tmp_path):
    prefix = tmp_path / "prefix"
    model_root = prefix / "share" / "conda-model"
    outside = tmp_path / "outside" / "example-model"
    pointer_path = outside / "conda-model.json"
    _write_pointer(pointer_path, _pointer([]))
    model_root.mkdir(parents=True)
    (model_root / "example-model").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ensure.PointerValidationError, match="symlinked components"):
        ensure.ensure_weights(
            str(model_root / "example-model" / "conda-model.json"), str(prefix)
        )


def test_load_pointer_rejects_symlink(tmp_path):
    target = tmp_path / "target.json"
    _write_pointer(target, _pointer([]))
    link = tmp_path / "conda-model.json"
    link.symlink_to(target)

    with pytest.raises(ensure.PointerValidationError, match="must not be a symlink"):
        ensure.load_pointer(str(link))


def test_load_pointer_rejects_invalid_utf8(tmp_path):
    pointer = tmp_path / "conda-model.json"
    pointer.write_bytes(b"\xff")

    with pytest.raises(ensure.PointerValidationError, match="valid UTF-8"):
        ensure.load_pointer(str(pointer))


def test_ensure_does_not_follow_destination_symlink(tmp_path):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "example-model"
    pointer_path = model_dir / "conda-model.json"
    _write_pointer(pointer_path, _pointer())
    outside = tmp_path / "outside.gguf"
    (model_dir / "model.gguf").symlink_to(outside)

    with pytest.raises(ensure.ModelMaterializationError, match="symlink destination"):
        ensure.ensure_weights(str(pointer_path), str(prefix))
    assert not outside.exists()


def test_cross_filesystem_copy_does_not_follow_predictable_temp_symlink(
    tmp_path, monkeypatch
):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "example-model"
    pointer_path = model_dir / "conda-model.json"
    _write_pointer(pointer_path, _pointer())

    cached = tmp_path / "cached.gguf"
    cached.write_bytes(b"SAFE")
    pointer = _pointer()
    pointer["files"][0]["source_sha256"] = sha256(b"SAFE").hexdigest()
    pointer["files"][0]["size_bytes"] = 4
    _write_pointer(pointer_path, pointer)
    outside = tmp_path / "outside.gguf"
    predictable = model_dir / f"model.gguf.partial.{os.getpid()}"
    predictable.symlink_to(outside)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))

    def cross_filesystem(*args):
        raise OSError(EXDEV, "cross-device link")

    monkeypatch.setattr(ensure.os, "link", cross_filesystem)

    result = ensure.ensure_weights(str(pointer_path), str(prefix))

    assert result == str(model_dir / "model.gguf")
    assert (model_dir / "model.gguf").read_bytes() == b"SAFE"
    assert predictable.is_symlink()
    assert not outside.exists()
