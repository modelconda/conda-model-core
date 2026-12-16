"""Conda-free resolution of the shared weights cache + env-local weight paths.

The cache lives at ``<conda-root>/conda-model-cache`` -- the SAME location the old post-link used
(``ROOT="${PREFIX}"; case "${PREFIX}" in */envs/*) ROOT="${PREFIX%%/envs/*}";; esac``) so a cache
populated under conda is reused under pixi and vice-versa. We derive the root from an explicit
install ``prefix`` (the CLI passes its own ``dirname(dirname($0))``) rather than from conda's
``context.root_prefix`` -- that is the one import this package deliberately does NOT make.

``CONDA_MODEL_CACHE`` overrides the location outright. It matters most under pixi, which runs no
uninstall hook to GC the cache (see gc.py): a user who wants the cache somewhere they manage/clear
points this at it.
"""

from __future__ import annotations

import os
import stat
import tempfile
import time

CACHE_MARKER = ".conda-model-cache-v1"
_CACHE_MARKER_CONTENT = "owned by conda-model-core\n"
# Caches created before the package rename carry the old content. Accept it so they stay usable.
_LEGACY_CACHE_MARKER_CONTENT = "owned by conda-model-runtime\n"
# Engine-derived artifacts (AirLLM layer shards) live beside the blobs, keyed by a content digest.
DERIVED_DIRNAME = "derived"
AIRLLM_ENGINE_DIR = "airllm"
# Per-environment hardlink to a derived dir's `.ref`, so `st_nlink` counts the envs that use it.
AIRLLM_REF_TOKEN_PREFIX = ".airllm-ref-"
# Names inside one derived dir. This is the on-disk contract shared with engine adapters: the
# adapter in the environment (conda-model-airllm) produces the dir, while `gc.sweep_derived` -- run
# from base on `conda remove`, where no adapter is installed -- collects it.
LOCK_NAME = ".lock"  # exclusive flock held while the split is produced or checked
REF_NAME = ".ref"  # hardlinked into each env as the ref token; st_nlink is the refcount
RETAIN_NAME = (
    ".retain"  # the env could not hardlink `.ref`: never collect automatically
)
MARKER_NAME = ".complete"  # written only after a successful split
# Verification stamps: `<sha256>-<st_dev>-<st_ino>.json`, one per verified inode (see fetch.py).
VERIFIED_DIRNAME = "verified"


def root_prefix(prefix: str) -> str:
    """The conda/pixi ROOT that holds the shared cache, derived from an install ``prefix``.

    A named env lives at ``<root>/envs/<name>``; the base/root env IS ``<root>``. Stripping at the
    first ``/envs/`` segment recovers the root in both cases -- identical to the post-link's shell
    ``${PREFIX%%/envs/*}``. A pixi env at ``<project>/.pixi/envs/<name>`` therefore shares the cache
    at ``<project>/.pixi/conda-model-cache`` with the project's other environments.
    """
    marker = os.sep + "envs" + os.sep
    idx = prefix.find(marker)
    return prefix[:idx] if idx != -1 else prefix


def cache_dir(prefix: str) -> str:
    """Global content-addressed weights cache for the given install ``prefix``.

    ``CONDA_MODEL_CACHE`` wins when set (absolute path to the cache dir itself); otherwise it is
    ``<root_prefix(prefix)>/conda-model-cache``.
    """
    override = os.environ.get("CONDA_MODEL_CACHE")
    if override:
        return override
    return os.path.join(root_prefix(prefix), "conda-model-cache")


def cache_is_owned_path(cache: str) -> bool:
    """Whether ``cache`` carries the conda-model ownership marker."""
    marker = os.path.join(cache, CACHE_MARKER)
    try:
        cache_stat = os.lstat(cache)
        marker_stat = os.lstat(marker)
        if not stat.S_ISDIR(cache_stat.st_mode) or not stat.S_ISREG(
            marker_stat.st_mode
        ):
            return False
        with open(marker, encoding="utf-8") as fh:
            opened = os.fstat(fh.fileno())
            return (opened.st_dev, opened.st_ino) == (
                marker_stat.st_dev,
                marker_stat.st_ino,
            ) and fh.read() in (_CACHE_MARKER_CONTENT, _LEGACY_CACHE_MARKER_CONTENT)
    except (OSError, UnicodeError):
        return False


def prepare_cache_dir(prefix: str) -> str:
    """Create or safely adopt the cache directory and mark it as conda-model-owned.

    A nonempty explicit override is never adopted automatically. This prevents a bad
    ``CONDA_MODEL_CACHE`` value from making unrelated files eligible for cleanup.
    """
    cache = cache_dir(prefix)
    if os.path.lexists(cache):
        if os.path.islink(cache) or not os.path.isdir(cache):
            raise OSError(f"cache path is not a regular directory: {cache}")
    else:
        os.makedirs(cache, exist_ok=True)
        if os.path.islink(cache) or not os.path.isdir(cache):
            raise OSError(f"cache path is not a regular directory: {cache}")

    if cache_is_owned_path(cache):
        return cache
    entries = [
        name
        for name in os.listdir(cache)
        if name != CACHE_MARKER and not name.startswith(".marker-")
    ]
    if cache_is_owned_path(cache):
        return cache
    if os.environ.get("CONDA_MODEL_CACHE") and entries:
        raise OSError(f"refusing to adopt nonempty cache override: {cache}")

    marker = os.path.join(cache, CACHE_MARKER)
    tmp = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache,
            prefix=".marker-",
            delete=False,
        ) as fh:
            tmp = fh.name
            fh.write(_CACHE_MARKER_CONTENT)
        os.chmod(tmp, 0o644)
        try:
            os.link(tmp, marker)
        except FileExistsError:
            pass
        except OSError:
            try:
                with open(marker, "x", encoding="utf-8") as marker_file:
                    marker_file.write(_CACHE_MARKER_CONTENT)
                os.chmod(marker, 0o644)
            except FileExistsError:
                pass
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    for _ in range(50):
        if cache_is_owned_path(cache):
            return cache
        time.sleep(0.01)
    raise OSError(f"invalid conda-model cache ownership marker: {marker}")


def _suffix(filename: str | None) -> str:
    """Cosmetic LAST-extension kept on the cache entry (content-addressing is by sha; the ext just
    aids debugging). Must match the historical ``.${FN##*.}`` naming so a cache populated by an older
    post-link still resolves. ``model.safetensors`` -> ``.safetensors``; dotless -> empty."""
    if not filename:
        return ".gguf"  # back-compat default for legacy single-GGUF callers
    return os.path.splitext(os.path.basename(filename))[1]


def derived_root(cache: str, engine: str = AIRLLM_ENGINE_DIR) -> str:
    """Directory holding one engine's derived artifacts inside ``cache``."""
    return os.path.join(cache, DERIVED_DIRNAME, engine)


def derived_dir(prefix: str, key: str, engine: str = AIRLLM_ENGINE_DIR) -> str:
    """``<cache>/derived/<engine>/<key>/`` for the install ``prefix``'s shared cache.

    ``key`` is a content digest of everything that determines the artifact (see
    ``conda_model_airllm.layer_shards.derived_key``), so environments with identical weights share one copy.
    """
    return os.path.join(derived_root(cache_dir(prefix), engine), key)


def verified_root(cache: str) -> str:
    """Directory holding the verification stamps inside ``cache``."""
    return os.path.join(cache, VERIFIED_DIRNAME)


def verified_dir(prefix: str) -> str:
    """``<cache>/verified/`` for the install ``prefix``'s shared cache (see ``fetch.file_verified``)."""
    return verified_root(cache_dir(prefix))


def cached_path(sha256: str, prefix: str, filename: str | None = None) -> str:
    """Absolute path of the cache entry for ``sha256`` (the sha IS the identity/integrity check).

    ``filename`` only supplies a cosmetic suffix. Omitting it keeps the historical ``<sha>.gguf``
    name so existing single-GGUF caches still resolve.
    """
    return os.path.join(cache_dir(prefix), f"{sha256}{_suffix(filename)}")
