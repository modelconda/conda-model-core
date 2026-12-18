import io
import json
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from errno import EXDEV
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from conda_model_core import cli, ensure, fetch, gc, paths
from tests.helpers import file_entry as _file
from tests.helpers import pointer as _pointer


def _installed_pointer(tmp_path: Path, pointer: dict) -> tuple[Path, Path, Path]:
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / pointer["model_id"]
    pointer_path = model_dir / "conda-model.json"
    model_dir.mkdir(parents=True)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    return prefix, model_dir, pointer_path


def _write_package_record(prefix: Path, *relative_paths: str) -> None:
    metadata = prefix / "conda-meta"
    metadata.mkdir()
    (metadata / "payload-1.0-0.json").write_text(
        json.dumps({"files": list(relative_paths)}), encoding="utf-8"
    )


def _response(payload: bytes) -> io.BytesIO:
    return io.BytesIO(payload)


def test_download_size_formatting():
    assert fetch._fmt_size(512 * 1024**2) == "512 MB"
    assert fetch._fmt_size(2 * 1024**3) == "2.0 GB"


def test_valid_cache_hit_avoids_network(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    paths.prepare_cache_dir(prefix)
    cached = Path(paths.cached_path(file["source_sha256"], prefix, file["filename"]))
    cached.write_bytes(payload)
    monkeypatch.setattr(
        fetch.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("network should not be used"),
    )

    assert fetch.download_to_cache(
        file["source_url"],
        file["source_sha256"],
        file["size_bytes"],
        prefix,
        file["filename"],
    ) == str(cached)


def _download(file, prefix):
    return fetch.download_to_cache(
        file["source_url"],
        file["source_sha256"],
        file["size_bytes"],
        prefix,
        file["filename"],
    )


def _http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return fetch.urllib.error.HTTPError(
        "https://example.org/m", code, "error", headers, None
    )


def test_download_waits_out_rate_limits_and_server_errors(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    errors = [_http_error(429, "3"), _http_error(503)]
    waits = []

    def urlopen(*args, **kwargs):
        if errors:
            raise errors.pop(0)
        return _response(payload)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", waits.append)

    result = _download(file, str(tmp_path / "prefix"))

    assert Path(result).read_bytes() == payload
    assert waits == [3.0, 4.0]


def test_download_gives_up_after_repeated_rate_limits(tmp_path, monkeypatch):
    file = _file("model.gguf", b"verified")
    waits = []

    def urlopen(*args, **kwargs):
        raise _http_error(429, "600")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", waits.append)

    with pytest.raises(fetch.ModelMaterializationError, match="429"):
        _download(file, str(tmp_path / "prefix"))
    assert waits == [fetch._MAX_WAIT] * fetch._RETRIES


def test_download_does_not_retry_client_errors(tmp_path, monkeypatch):
    file = _file("model.gguf", b"verified")
    calls = []

    def urlopen(*args, **kwargs):
        calls.append(1)
        raise _http_error(404)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: pytest.fail("should not wait"))

    with pytest.raises(fetch.ModelMaterializationError, match="404"):
        _download(file, str(tmp_path / "prefix"))
    assert calls == [1]


@pytest.fixture
def no_hf_login(tmp_path, monkeypatch):
    for name in ("HF_TOKEN", "HF_TOKEN_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    return tmp_path / "hf"


@pytest.mark.parametrize("source", ["env", "login file"])
def test_hf_token_goes_only_to_huggingface(no_hf_login, monkeypatch, source):
    if source == "env":
        monkeypatch.setenv("HF_TOKEN", " hf_secret\n")
    else:
        no_hf_login.mkdir()
        (no_hf_login / "token").write_text("hf_secret\n", encoding="utf-8")

    req = fetch._request("https://huggingface.co/org/repo/resolve/abc/model.gguf")

    assert req.unredirected_hdrs["Authorization"] == "Bearer hf_secret"
    assert "Authorization" not in req.headers  # not copied onto redirects
    for url in (
        "https://example.org/model.gguf",
        "http://huggingface.co/m.gguf",
        "https://huggingface.co.evil.example/m.gguf",
    ):
        assert not fetch._request(url).has_header("Authorization")


def test_no_hf_token_sends_no_authorization(no_hf_login):
    req = fetch._request("https://huggingface.co/org/repo/resolve/abc/model.gguf")

    assert not req.has_header("Authorization")


def test_corrupt_cache_hit_is_repaired(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    paths.prepare_cache_dir(prefix)
    cached = Path(paths.cached_path(file["source_sha256"], prefix, file["filename"]))
    cached.write_bytes(b"badbytes")
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )

    result = fetch.download_to_cache(
        file["source_url"],
        file["source_sha256"],
        file["size_bytes"],
        prefix,
        file["filename"],
    )

    assert result == str(cached)
    assert cached.read_bytes() == payload


def test_cache_symlink_is_replaced_without_writing_its_target(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    paths.prepare_cache_dir(prefix)
    cached = Path(paths.cached_path(file["source_sha256"], prefix, file["filename"]))
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    cached.symlink_to(outside)
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )

    fetch.download_to_cache(
        file["source_url"],
        file["source_sha256"],
        file["size_bytes"],
        prefix,
        file["filename"],
    )

    assert not cached.is_symlink()
    assert cached.read_bytes() == payload
    assert outside.read_bytes() == b"outside"


def test_download_rejects_declared_size_mismatch(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )

    with pytest.raises(fetch.ModelMaterializationError, match="size mismatch"):
        fetch.download_to_cache(
            file["source_url"],
            file["source_sha256"],
            file["size_bytes"] + 1,
            prefix,
            file["filename"],
        )

    cache = Path(paths.cache_dir(prefix))
    assert not Path(
        paths.cached_path(file["source_sha256"], prefix, file["filename"])
    ).exists()
    assert not list(cache.glob(".partial-*"))


def test_download_stops_when_response_exceeds_declared_size(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    response = SimpleNamespace(read_calls=0)

    class OversizedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _size):
            response.read_calls += 1
            return payload + b"extra"

    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: OversizedResponse()
    )

    with pytest.raises(fetch.ModelMaterializationError, match="exceeds declared size"):
        fetch.download_to_cache(
            file["source_url"],
            file["source_sha256"],
            file["size_bytes"],
            prefix,
            file["filename"],
        )

    assert response.read_calls == 1
    assert not Path(
        paths.cached_path(file["source_sha256"], prefix, file["filename"])
    ).exists()


def test_download_rejects_same_size_digest_mismatch(tmp_path, monkeypatch):
    payload = b"verified"
    wrong = b"badbytes"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(wrong)
    )

    with pytest.raises(fetch.ModelMaterializationError, match="SHA-256 mismatch"):
        fetch.download_to_cache(
            file["source_url"],
            file["source_sha256"],
            file["size_bytes"],
            prefix,
            file["filename"],
        )

    assert not Path(
        paths.cached_path(file["source_sha256"], prefix, file["filename"])
    ).exists()


def test_incomplete_multi_file_model_raises_and_keeps_verified_file(
    tmp_path, monkeypatch
):
    first_payload = b"first"
    second_payload = b"second"
    files = [_file("first.gguf", first_payload), _file("second.gguf", second_payload)]
    pointer = _pointer(files)
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cached = tmp_path / "cached-first"
    cached.write_bytes(first_payload)

    def download(_url, _sha, _size, _prefix, filename):
        if filename == "first.gguf":
            return str(cached)
        raise fetch.ModelMaterializationError("offline")

    monkeypatch.setattr(ensure, "download_to_cache", download)

    with pytest.raises(fetch.ModelMaterializationError, match="offline"):
        ensure.ensure_weights(str(pointer_path), str(prefix))

    assert (model_dir / "first.gguf").read_bytes() == first_payload
    assert not (model_dir / "second.gguf").exists()
    assert not ensure.materialization_complete(pointer, str(model_dir))


def test_corrupt_installed_file_is_repaired_from_verified_cache(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    installed = model_dir / file["filename"]
    installed.write_bytes(b"badbytes")
    cached = tmp_path / "cached"
    cached.write_bytes(payload)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))

    result = ensure.ensure_weights(str(pointer_path), str(prefix))

    assert result == str(installed)
    assert installed.read_bytes() == payload
    assert ensure.materialization_complete(pointer, str(model_dir))


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode assertion")
def test_cached_and_hardlinked_weights_are_world_readable(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )

    installed = ensure.ensure_weights(str(pointer_path), str(prefix))
    cached = paths.cached_path(file["source_sha256"], str(prefix), file["filename"])

    assert stat.S_IMODE(os.stat(cached).st_mode) == 0o644
    assert stat.S_IMODE(os.stat(installed).st_mode) == 0o644
    assert (
        stat.S_IMODE(os.stat(Path(cached).parent / paths.CACHE_MARKER).st_mode) == 0o644
    )
    assert os.stat(cached).st_ino == os.stat(installed).st_ino


def test_gc_reaps_cross_filesystem_runtime_copy(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix), file["filename"])
    )
    cached.write_bytes(payload)
    cached.chmod(0o644)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))
    monkeypatch.setattr(
        ensure.os,
        "link",
        lambda *args: (_ for _ in ()).throw(OSError(EXDEV, "cross-device link")),
    )

    installed = Path(ensure.ensure_weights(str(pointer_path), str(prefix)))
    receipts = list(model_dir.glob(f"{ensure.OWNERSHIP_RECEIPT_PREFIX}*.json"))
    assert installed.read_bytes() == payload
    assert os.stat(installed).st_ino != os.stat(cached).st_ino
    assert len(receipts) == 1

    pointer_path.unlink()
    assert gc.sweep(str(prefix)) == [str(cached)]
    assert not installed.exists()
    assert not receipts[0].exists()
    assert not model_dir.exists()
    assert cache.exists()


def test_gc_reaps_receipt_owned_copy_after_cache_override_changes(
    tmp_path, monkeypatch
):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    external_cache = tmp_path / "external-cache"
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(external_cache))
    cached = Path(paths.prepare_cache_dir(str(prefix))) / (
        file["source_sha256"] + ".gguf"
    )
    cached.write_bytes(payload)
    cached.chmod(0o644)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))
    monkeypatch.setattr(
        ensure.os,
        "link",
        lambda *args: (_ for _ in ()).throw(OSError(EXDEV, "cross-device link")),
    )

    installed = Path(ensure.ensure_weights(str(pointer_path), str(prefix)))
    receipt = next(model_dir.glob(f"{ensure.OWNERSHIP_RECEIPT_PREFIX}*.json"))
    pointer_path.unlink()
    monkeypatch.delenv("CONDA_MODEL_CACHE")

    assert gc.sweep(str(prefix)) == []
    assert not installed.exists()
    assert not receipt.exists()
    assert not model_dir.exists()
    assert cached.exists()


def test_env_only_unlink_keeps_cache_for_offline_update(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )
    installed = Path(ensure.ensure_weights(str(pointer_path), str(prefix)))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix), file["filename"])
    )
    pointer_bytes = pointer_path.read_bytes()

    assert fetch.download_to_cache(
        file["source_url"],
        file["source_sha256"],
        file["size_bytes"],
        str(prefix),
        file["filename"],
    ) == str(cached)
    pointer_path.unlink()
    assert gc._main(["--env-only", str(prefix)]) == 0
    assert not installed.exists()
    assert cached.exists()

    model_dir.mkdir(parents=True)
    pointer_path.write_bytes(pointer_bytes)
    monkeypatch.setattr(
        fetch.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("offline update must reuse the cache"),
    )
    assert ensure.ensure_weights(str(pointer_path), str(prefix)) == str(installed)


def test_changed_digest_update_reclaims_old_blob_after_new_pointer_links(
    tmp_path, monkeypatch
):
    old_payload = b"old-data"
    new_payload = b"new-data"
    old_file = _file("model.gguf", old_payload)
    new_file = _file("model.gguf", new_payload)
    old_pointer = _pointer([old_file])
    new_pointer = _pointer([new_file])
    prefix, _model_dir, pointer_path = _installed_pointer(tmp_path, old_pointer)
    responses = iter((old_payload, new_payload))
    monkeypatch.setattr(
        fetch.urllib.request,
        "urlopen",
        lambda *args, **kwargs: _response(next(responses)),
    )
    ensure.ensure_weights(str(pointer_path), str(prefix))
    old_cached = Path(
        paths.cached_path(old_file["source_sha256"], str(prefix), old_file["filename"])
    )
    new_cached = Path(
        paths.cached_path(new_file["source_sha256"], str(prefix), new_file["filename"])
    )

    pointer_path.unlink()
    assert gc._main(["--env-only", str(prefix)]) == 0
    assert old_cached.exists()
    pointer_path.parent.mkdir(parents=True)
    pointer_path.write_text(json.dumps(new_pointer), encoding="utf-8")
    fetch.download_to_cache(
        new_file["source_url"],
        new_file["source_sha256"],
        new_file["size_bytes"],
        str(prefix),
        new_file["filename"],
    )

    assert gc.sweep(str(prefix)) == [str(old_cached)]
    assert new_cached.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode assertion")
def test_cross_filesystem_copy_is_world_readable_under_restrictive_umask(
    tmp_path, monkeypatch
):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, _model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cached = Path(paths.prepare_cache_dir(str(prefix))) / (
        file["source_sha256"] + ".gguf"
    )
    cached.write_bytes(payload)
    cached.chmod(0o644)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))
    monkeypatch.setattr(
        ensure.os,
        "link",
        lambda *args: (_ for _ in ()).throw(OSError(EXDEV, "cross-device link")),
    )

    previous_umask = os.umask(0o077)
    try:
        installed = ensure.ensure_weights(str(pointer_path), str(prefix))
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(os.stat(installed).st_mode) == 0o644


def _count_hashes(monkeypatch) -> list[str]:
    """Record every full hash ``fetch.file_verified`` performs."""
    real = fetch.verified_stat
    calls: list[str] = []

    def counted(path, digest, size, **kwargs):
        calls.append(path)
        return real(path, digest, size, **kwargs)

    monkeypatch.setattr(fetch, "verified_stat", counted)
    return calls


def _two_file_model(tmp_path):
    payloads = [b"first", b"second"]
    pointer = _pointer(
        [_file("first.gguf", payloads[0]), _file("second.gguf", payloads[1])]
    )
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    for file, payload in zip(pointer["files"], payloads, strict=True):
        (model_dir / file["filename"]).write_bytes(payload)
    return pointer, prefix, model_dir, pointer_path


def test_complete_model_hashes_each_file_once(tmp_path, monkeypatch):
    _pointer_data, prefix, model_dir, pointer_path = _two_file_model(tmp_path)
    calls = _count_hashes(monkeypatch)

    assert ensure.ensure_weights(str(pointer_path), str(prefix)) == str(model_dir)
    assert calls == [
        str(model_dir / "first.gguf"),
        str(model_dir / "second.gguf"),
    ]


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_second_ensure_skips_hashing_via_stamps(tmp_path, monkeypatch):
    _pointer_data, prefix, model_dir, pointer_path = _two_file_model(tmp_path)
    ensure.ensure_weights(str(pointer_path), str(prefix))
    calls = _count_hashes(monkeypatch)

    assert ensure.ensure_weights(str(pointer_path), str(prefix)) == str(model_dir)
    assert calls == []
    stamps = sorted(Path(paths.verified_dir(str(prefix))).iterdir())
    assert len(stamps) == 2
    entry = os.lstat(model_dir / "first.gguf")
    assert json.loads(
        (
            Path(paths.verified_dir(str(prefix)))
            / f"{sha256(b'first').hexdigest()}-{entry.st_dev}-{entry.st_ino}.json"
        ).read_text(encoding="utf-8")
    ) == {"size": 5, "mtime_ns": entry.st_mtime_ns, "ctime_ns": entry.st_ctime_ns}


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_full_verify_always_hashes(tmp_path, monkeypatch):
    _pointer_data, prefix, _model_dir, pointer_path = _two_file_model(tmp_path)
    ensure.ensure_weights(str(pointer_path), str(prefix))
    calls = _count_hashes(monkeypatch)

    ensure.ensure_weights(str(pointer_path), str(prefix), full_verify=True)
    ensure.ensure_weights(str(pointer_path), str(prefix), full_verify=True)

    assert len(calls) == 4


def _stamped_file(tmp_path, payload=b"verified"):
    prefix = str(tmp_path / "prefix")
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    old = 1_000_000_000 * 10**9
    os.utime(path, ns=(old, old))  # a distinct mtime, so any later write moves it
    digest = sha256(payload).hexdigest()
    assert fetch.file_verified(str(path), digest, len(payload), prefix)
    time.sleep(0.05)  # step past a coarse filesystem timestamp tick
    return prefix, path, digest


def _rewrite_same_bytes(path: Path) -> None:
    path.write_bytes(path.read_bytes())


def _link_elsewhere(path: Path) -> None:
    os.link(path, path.with_name("another-env-link"))


def _restore_mtime(path: Path) -> None:
    entry = os.stat(path)
    os.utime(path, ns=(entry.st_atime_ns, entry.st_mtime_ns))  # same mtime, new ctime


@pytest.mark.posix(reason="verification stamps are POSIX-only")
@pytest.mark.parametrize(
    "change", [_rewrite_same_bytes, _link_elsewhere, _restore_mtime]
)
def test_any_inode_change_forces_a_rehash(tmp_path, monkeypatch, change):
    prefix, path, digest = _stamped_file(tmp_path)
    calls = _count_hashes(monkeypatch)
    assert fetch.file_verified(str(path), digest, path.stat().st_size, prefix)
    assert calls == []

    change(path)

    assert fetch.file_verified(str(path), digest, path.stat().st_size, prefix)
    assert calls == [str(path)]
    # ... and the fresh stamp makes the next check quick again.
    assert fetch.file_verified(str(path), digest, path.stat().st_size, prefix)
    assert calls == [str(path)]


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_same_size_corruption_is_never_masked_by_a_stamp(tmp_path):
    prefix, path, digest = _stamped_file(tmp_path)
    path.write_bytes(b"corrupt!")  # same size as b"verified"

    assert not fetch.file_verified(str(path), digest, 8, prefix)


@pytest.mark.posix(reason="verification stamps are POSIX-only")
@pytest.mark.parametrize(
    "stamp",
    ["{not json", "[]", '{"size": 8}', '{"size": "8", "mtime_ns": 1}', "\udcff"],
)
def test_corrupt_stamp_falls_back_to_hashing(tmp_path, monkeypatch, stamp):
    prefix, path, digest = _stamped_file(tmp_path)
    (stamp_path,) = Path(paths.verified_dir(prefix)).iterdir()
    stamp_path.write_bytes(stamp.encode("utf-8", "surrogateescape"))
    calls = _count_hashes(monkeypatch)

    assert fetch.file_verified(str(path), digest, 8, prefix)
    assert calls == [str(path)]
    assert json.loads(stamp_path.read_text(encoding="utf-8"))["size"] == 8


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_unwritable_cache_only_costs_a_rehash(tmp_path, monkeypatch):
    payload = b"verified"
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    monkeypatch.setattr(
        fetch.paths,
        "prepare_cache_dir",
        lambda prefix: (_ for _ in ()).throw(PermissionError("read-only cache")),
    )
    calls = _count_hashes(monkeypatch)
    digest = sha256(payload).hexdigest()

    for _ in range(2):
        assert fetch.file_verified(str(path), digest, 8, str(tmp_path / "prefix"))
    assert len(calls) == 2


def test_windows_always_hashes_in_full(tmp_path, monkeypatch):
    payload = b"verified"
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    prefix = str(tmp_path / "prefix")
    calls = _count_hashes(monkeypatch)

    with monkeypatch.context() as patch:
        patch.setattr(fetch.os, "name", "nt")
        for _ in range(2):
            assert fetch.file_verified(str(path), digest, 8, prefix)

    assert len(calls) == 2
    assert not os.path.exists(paths.verified_dir(prefix))


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_publish_records_a_stamp_so_the_first_run_is_quick(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )
    installed = ensure.ensure_weights(str(pointer_path), str(prefix))
    entry = os.lstat(installed)
    stamp = Path(paths.verified_dir(str(prefix))) / (
        f"{file['source_sha256']}-{entry.st_dev}-{entry.st_ino}.json"
    )
    assert (
        json.loads(stamp.read_text(encoding="utf-8"))["ctime_ns"] == entry.st_ctime_ns
    )
    calls = _count_hashes(monkeypatch)

    assert ensure.ensure_weights(str(pointer_path), str(prefix)) == installed
    assert calls == []


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_on_verify_reports_whole_model_bytes_only_while_hashing(tmp_path):
    _pointer_data, prefix, _model_dir, pointer_path = _two_file_model(tmp_path)
    seen = []

    def on_verify(filename, done, total):
        seen.append((filename, done, total))

    ensure.ensure_weights(str(pointer_path), str(prefix), on_verify=on_verify)
    assert seen == [("first.gguf", 5, 11), ("second.gguf", 11, 11)]

    seen.clear()
    ensure.ensure_weights(str(pointer_path), str(prefix), on_verify=on_verify)
    assert seen == []


@pytest.mark.posix(reason="verification stamps are POSIX-only")
def test_gc_drops_stamps_of_reclaimed_blobs_only(tmp_path):
    prefix = tmp_path / "prefix"
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    kept, reclaimed = cache / ("a" * 64 + ".gguf"), cache / ("b" * 64 + ".gguf")
    kept.write_bytes(b"kept")
    reclaimed.write_bytes(b"gone")
    env_dir = prefix / "share" / "conda-model" / "live"
    env_dir.mkdir(parents=True)
    os.link(kept, env_dir / "model.gguf")  # still referenced, so not reclaimed
    stamps = Path(paths.verified_dir(str(prefix)))
    stamps.mkdir()
    kept_stamp = stamps / ("a" * 64 + "-1-2.json")
    gone_stamp = stamps / ("b" * 64 + "-1-2.json")
    other = stamps / "notes.txt"
    for path in (kept_stamp, gone_stamp, other):
        path.write_text("{}", encoding="utf-8")
    _write_package_record(prefix, "share/conda-model/live/model.gguf")

    assert gc.sweep(str(prefix)) == [str(reclaimed)]

    assert kept_stamp.exists() and other.exists()
    assert not gone_stamp.exists()


def test_stamp_sweep_ignores_unowned_cache(tmp_path):
    cache = tmp_path / "cache"
    stamp = Path(paths.verified_root(str(cache))) / ("c" * 64 + "-1-2.json")
    stamp.parent.mkdir(parents=True)
    stamp.write_text("{}", encoding="utf-8")

    assert gc.sweep_stamps(str(cache)) == []
    assert stamp.exists()


def test_directory_never_counts_as_materialized(tmp_path):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    _prefix, model_dir, _pointer_path = _installed_pointer(tmp_path, pointer)
    (model_dir / file["filename"]).mkdir()

    assert not ensure.materialization_complete(pointer, str(model_dir))


def test_concurrent_downloads_converge_on_verified_cache(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    prefix = str(tmp_path / "prefix")
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )

    def download() -> str:
        return fetch.download_to_cache(
            file["source_url"],
            file["source_sha256"],
            file["size_bytes"],
            prefix,
            file["filename"],
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: download(), range(2)))

    assert results[0] == results[1]
    assert fetch.file_matches(results[0], file["source_sha256"], file["size_bytes"])
    assert not list(Path(paths.cache_dir(prefix)).glob(".partial-*"))


def test_concurrent_cache_initialization_converges(tmp_path):
    prefix = str(tmp_path / "prefix")

    with ThreadPoolExecutor(max_workers=8) as executor:
        caches = list(
            executor.map(lambda _: paths.prepare_cache_dir(prefix), range(32))
        )

    assert len(set(caches)) == 1
    assert paths.cache_is_owned_path(caches[0])
    assert not list(Path(caches[0]).glob(".marker-*"))


def test_cache_marker_falls_back_when_hardlinks_are_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(
        paths.os,
        "link",
        lambda *args: (_ for _ in ()).throw(OSError("hardlinks unavailable")),
    )

    cache = paths.prepare_cache_dir(str(tmp_path / "prefix"))

    assert paths.cache_is_owned_path(cache)


def test_module_entry_point_returns_failure_without_stdout(tmp_path, capsys):
    rc = ensure._main([str(tmp_path / "missing.json")])

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "No such file" in captured.err


def test_solve_only_pointer_materializes_to_empty_path(tmp_path):
    pointer = _pointer([])
    prefix, _model_dir, pointer_path = _installed_pointer(tmp_path, pointer)

    assert ensure.ensure_weights(str(pointer_path), str(prefix)) == ""


def test_runtime_does_not_dispatch_after_materialization_failure(monkeypatch):
    calls = []
    pointer = _pointer([_file("model.gguf", b"verified")])
    monkeypatch.setattr(
        cli, "_load_pointer", lambda prefix, model: ("pointer", pointer)
    )
    monkeypatch.setattr(
        cli.ensure,
        "ensure_weights",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            fetch.ModelMaterializationError("offline")
        ),
    )
    monkeypatch.setattr(
        cli.dispatch,
        "_run_handler_for",
        lambda ptr, prefix: lambda *args: calls.append(args) or 0,
    )

    assert cli._cmd_run("/prefix", "example-model", "hello", []) == 1
    assert not calls


def test_runtime_does_not_dispatch_runnable_pointer_without_files(monkeypatch):
    calls = []
    pointer = _pointer([])
    monkeypatch.setattr(
        cli, "_load_pointer", lambda prefix, model: ("pointer", pointer)
    )
    monkeypatch.setattr(cli.ensure, "ensure_weights", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        cli.dispatch,
        "_run_handler_for",
        lambda ptr, prefix: lambda *args: calls.append(args) or 0,
    )

    assert cli._cmd_run("/prefix", "example-model", "hello", []) == 1
    assert not calls


def test_gc_refuses_unmarked_override_and_unrelated_files(tmp_path, monkeypatch):
    cache = tmp_path / "unrelated"
    cache.mkdir()
    unrelated = cache / ("a" * 64 + ".gguf")
    unrelated.write_bytes(b"unrelated")
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(cache))

    assert gc.sweep_cache(str(cache)) == []
    assert unrelated.exists()
    with pytest.raises(OSError, match="refusing to adopt"):
        paths.prepare_cache_dir(str(tmp_path / "prefix"))


def test_gc_only_reclaims_owned_content_addressed_blobs(tmp_path):
    prefix = str(tmp_path / "prefix")
    cache = Path(paths.prepare_cache_dir(prefix))
    blob = cache / ("a" * 64 + ".gguf")
    unrelated = cache / "notes.txt"
    blob.write_bytes(b"blob")
    unrelated.write_bytes(b"keep")

    assert gc.sweep_cache(str(cache)) == [str(blob)]
    assert unrelated.exists()
    assert (cache / paths.CACHE_MARKER).exists()


def test_gc_preserves_prefetched_blob_declared_by_live_pointer(tmp_path):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, _model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix), file["filename"])
    )
    cached.write_bytes(payload)

    assert gc.sweep(str(prefix)) == []
    assert cached.exists()

    pointer_path.unlink()
    assert gc.sweep(str(prefix)) == [str(cached)]
    assert cache.exists()


def test_gc_preserves_prefetched_blob_when_live_pointer_cannot_be_read(
    tmp_path, monkeypatch
):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, _model_dir, _pointer_path = _installed_pointer(tmp_path, pointer)
    paths.prepare_cache_dir(str(prefix))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix), file["filename"])
    )
    cached.write_bytes(payload)
    monkeypatch.setattr(
        gc,
        "load_pointer",
        lambda path: (_ for _ in ()).throw(PermissionError("sharing violation")),
    )

    assert gc.sweep(str(prefix)) == []
    assert cached.exists()


def test_gc_does_not_sweep_cache_shared_by_explicit_override(tmp_path, monkeypatch):
    shared = tmp_path / "shared-cache"
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(shared))
    prefix_a = tmp_path / "root-a"
    prefix_b = tmp_path / "root-b"
    file = _file("model.gguf", b"verified")
    _installed_pointer(prefix_b, _pointer([file]))
    paths.prepare_cache_dir(str(prefix_a))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix_b), file["filename"])
    )
    cached.write_bytes(b"verified")

    assert gc.sweep(str(prefix_a)) == []
    assert cached.exists()


def test_gc_cli_refuses_unowned_cache(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(cache))

    assert gc._main([str(tmp_path / "prefix")]) == 1
    assert "refusing to clean unowned cache" in capsys.readouterr().err


def test_gc_only_reaps_pointerless_files_linked_to_owned_cache(tmp_path):
    prefix = str(tmp_path / "prefix")
    cache = Path(paths.prepare_cache_dir(prefix))
    blob = cache / ("a" * 64 + ".gguf")
    blob.write_bytes(b"blob")
    model_root = Path(prefix) / "share" / "conda-model"
    orphan = model_root / "orphan"
    unrelated = model_root / "not-a-model"
    orphan.mkdir(parents=True)
    unrelated.mkdir()
    os.link(blob, orphan / "model.gguf")
    user_file = unrelated / "user-data.txt"
    user_file.write_bytes(b"keep")

    assert gc.sweep(prefix) == [str(blob)]
    assert not orphan.exists()
    assert user_file.read_bytes() == b"keep"


@pytest.mark.parametrize("separator", ["/", "\\"])
def test_gc_preserves_package_owned_replacement_and_discards_stale_receipt(
    tmp_path, monkeypatch, separator
):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    monkeypatch.setattr(
        fetch.urllib.request, "urlopen", lambda *args, **kwargs: _response(payload)
    )
    installed = Path(ensure.ensure_weights(str(pointer_path), str(prefix)))
    cached = Path(
        paths.cached_path(file["source_sha256"], str(prefix), file["filename"])
    )
    receipt = next(model_dir.glob(f"{ensure.OWNERSHIP_RECEIPT_PREFIX}*.json"))

    replacement = model_dir / "payload.tmp"
    replacement.write_bytes(payload)
    os.replace(replacement, installed)
    record_path = installed.relative_to(prefix).as_posix().replace("/", separator)
    _write_package_record(prefix, record_path)
    pointer_path.unlink()

    assert gc.sweep(str(prefix)) == [str(cached)]
    assert installed.read_bytes() == payload
    assert not receipt.exists()
    assert model_dir.exists()


def test_gc_preserves_package_owned_hardlink_without_receipt(tmp_path):
    prefix = tmp_path / "prefix"
    cache = Path(paths.prepare_cache_dir(str(prefix)))
    blob = cache / ("a" * 64 + ".gguf")
    blob.write_bytes(b"blob")
    model_dir = prefix / "share" / "conda-model" / "payload"
    model_dir.mkdir(parents=True)
    installed = model_dir / "model.gguf"
    os.link(blob, installed)
    _write_package_record(prefix, installed.relative_to(prefix).as_posix())

    assert gc.sweep(str(prefix)) == []
    assert installed.read_bytes() == b"blob"
    assert blob.exists()


def test_gc_fails_closed_when_package_records_cannot_be_read(tmp_path):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    owned = model_dir / file["filename"]
    owned.write_bytes(payload)
    receipt = Path(ensure.ownership_receipt_path(str(model_dir), file["filename"]))
    ensure._write_ownership_receipt(
        str(model_dir), file["filename"], file["source_sha256"], file["size_bytes"]
    )
    metadata = prefix / "conda-meta"
    metadata.mkdir()
    (metadata / "broken.json").write_text("not json", encoding="utf-8")
    pointer_path.unlink()

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert owned.read_bytes() == payload
    assert receipt.exists()


def test_gc_keeps_receipt_owned_file_when_pointer_reappears(tmp_path, monkeypatch):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cached = Path(paths.prepare_cache_dir(str(prefix))) / (
        file["source_sha256"] + ".gguf"
    )
    cached.write_bytes(payload)
    cached.chmod(0o644)
    monkeypatch.setattr(ensure, "download_to_cache", lambda *args: str(cached))
    installed = Path(ensure.ensure_weights(str(pointer_path), str(prefix)))
    receipt = next(model_dir.glob(f"{ensure.OWNERSHIP_RECEIPT_PREFIX}*.json"))
    pointer_bytes = pointer_path.read_bytes()
    pointer_path.unlink()
    real_file_matches = gc.file_matches

    def reinstall_during_verification(path, digest, size):
        pointer_path.write_bytes(pointer_bytes)
        return real_file_matches(path, digest, size)

    monkeypatch.setattr(gc, "file_matches", reinstall_during_verification)

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert pointer_path.exists()
    assert installed.read_bytes() == payload
    assert receipt.exists()


def test_gc_keeps_receipt_when_publication_has_not_finished(tmp_path):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    receipt = Path(ensure.ownership_receipt_path(str(model_dir), file["filename"]))
    ensure._write_ownership_receipt(
        str(model_dir), file["filename"], file["source_sha256"], file["size_bytes"]
    )
    pointer_path.unlink()

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert receipt.exists()

    owned = model_dir / file["filename"]
    owned.write_bytes(payload)
    assert gc.reap_orphaned_env_weights(str(prefix)) == [str(model_dir)]
    assert not owned.exists()
    assert not receipt.exists()


def test_gc_ignores_malformed_receipt_and_unknown_file(tmp_path):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "not-a-model"
    model_dir.mkdir(parents=True)
    receipt = model_dir / (ensure.OWNERSHIP_RECEIPT_PREFIX + "a" * 64 + ".json")
    receipt.write_text("not json", encoding="utf-8")
    unknown = model_dir / "user-data.txt"
    unknown.write_text("keep", encoding="utf-8")

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert receipt.read_text(encoding="utf-8") == "not json"
    assert unknown.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    "receipt_data",
    [
        "[" * 2000 + "0" + "]" * 2000,
        json.dumps(
            {
                "schema_version": 1,
                "filename": "\udcff",
                "sha256": "a" * 64,
                "size_bytes": 1,
            }
        ),
    ],
)
def test_gc_ignores_receipt_that_cannot_be_safely_decoded(tmp_path, receipt_data):
    prefix = tmp_path / "prefix"
    model_dir = prefix / "share" / "conda-model" / "not-a-model"
    model_dir.mkdir(parents=True)
    receipt = model_dir / (ensure.OWNERSHIP_RECEIPT_PREFIX + "a" * 64 + ".json")
    receipt.write_text(receipt_data, encoding="utf-8")

    assert gc.reap_orphaned_env_weights(str(prefix)) == []
    assert receipt.exists()


def test_invalid_cache_marker_does_not_block_receipt_cleanup(tmp_path):
    payload = b"verified"
    file = _file("model.gguf", payload)
    pointer = _pointer([file])
    prefix, model_dir, pointer_path = _installed_pointer(tmp_path, pointer)
    cache = Path(paths.cache_dir(str(prefix)))
    cache.mkdir()
    (cache / paths.CACHE_MARKER).write_bytes(b"\xff")
    owned = model_dir / file["filename"]
    owned.write_bytes(payload)
    ensure._write_ownership_receipt(
        str(model_dir), file["filename"], file["source_sha256"], file["size_bytes"]
    )
    pointer_path.unlink()

    assert not paths.cache_is_owned_path(str(cache))
    assert gc.reap_orphaned_env_weights(str(prefix)) == [str(model_dir)]
    assert not owned.exists()
