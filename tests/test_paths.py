from conda_model_runtime import paths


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
