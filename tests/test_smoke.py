from types import SimpleNamespace

from conda_model_plugin import gpu_mem, vram_gate
from conda_model_runtime import fetch, paths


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


def test_gpu_memory_override_is_floored(monkeypatch):
    monkeypatch.setenv("CONDA_OVERRIDE_GPU_MEM", "24.9")

    assert gpu_mem.detect_vram_gib() == "24"


def test_vram_floor_parser_uses_strictest_constraint():
    record = SimpleNamespace(
        constrains=("__gpu_mem >=16", "__gpu_mem >24", "python >=3.10")
    )

    assert vram_gate._floor_of(record) == (">", 24)


def test_download_size_formatting():
    assert fetch._fmt_size(512 * 1024**2) == "512 MB"
    assert fetch._fmt_size(2 * 1024**3) == "2.0 GB"
