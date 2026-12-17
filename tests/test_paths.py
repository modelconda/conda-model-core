import pytest

from conda_model_core import paths


def test_named_environment_uses_root_cache(tmp_path):
    prefix = tmp_path / "envs" / "model"

    assert paths.root_prefix(str(prefix)) == str(tmp_path)
    assert paths.cache_dir(str(prefix)) == str(tmp_path / "conda-model-cache")


def test_cache_override_wins(monkeypatch, tmp_path):
    cache = tmp_path / "weights"
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(cache))

    assert paths.cache_dir(str(tmp_path / "env")) == str(cache)


def test_cache_path_uses_digest_and_source_suffix(tmp_path):
    digest = "a" * 64

    assert paths.cached_path(digest, str(tmp_path), "model.gguf") == str(
        tmp_path / "conda-model-cache" / f"{digest}.gguf"
    )


def test_new_cache_gets_the_current_marker(tmp_path):
    cache = paths.prepare_cache_dir(str(tmp_path))

    marker = tmp_path / "conda-model-cache" / paths.CACHE_MARKER
    assert cache == str(marker.parent)
    assert marker.read_text(encoding="utf-8") == "owned by conda-model-core\n"


@pytest.mark.parametrize(
    "content",
    ["owned by conda-model-core\n", "owned by conda-model-runtime\n"],
)
def test_existing_cache_marker_is_adopted(tmp_path, content):
    cache = tmp_path / "conda-model-cache"
    cache.mkdir()
    (cache / paths.CACHE_MARKER).write_text(content, encoding="utf-8")
    (cache / "blob.gguf").write_bytes(b"weights")

    assert paths.prepare_cache_dir(str(tmp_path)) == str(cache)
    assert (cache / paths.CACHE_MARKER).read_text(encoding="utf-8") == content


def test_unknown_cache_marker_is_refused(tmp_path):
    cache = tmp_path / "conda-model-cache"
    cache.mkdir()
    (cache / paths.CACHE_MARKER).write_text("owned by someone else\n", encoding="utf-8")

    assert not paths.cache_is_owned_path(str(cache))
    with pytest.raises(OSError, match="invalid conda-model cache ownership marker"):
        paths.prepare_cache_dir(str(tmp_path))
