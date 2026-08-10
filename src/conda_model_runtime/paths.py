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


def root_prefix(prefix: str) -> str:
    """The conda/pixi ROOT that holds the shared cache, derived from an install ``prefix``.

    A named env lives at ``<root>/envs/<name>``; the base/root env IS ``<root>``. Stripping at the
    first ``/envs/`` segment recovers the root in both cases -- identical to the post-link's shell
    ``${PREFIX%%/envs/*}``. A pixi env (``<project>/.pixi/envs/<name>``) has no ``/envs/`` conda
    layout, so it resolves to the env prefix itself, which is correct: pixi has no shared root and
    each env keeps its own cache.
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


def _suffix(filename: str | None) -> str:
    """Cosmetic LAST-extension kept on the cache entry (content-addressing is by sha; the ext just
    aids debugging). Must match the historical ``.${FN##*.}`` naming so a cache populated by an older
    post-link still resolves. ``model.safetensors`` -> ``.safetensors``; dotless -> empty."""
    if not filename:
        return ".gguf"  # back-compat default for legacy single-GGUF callers
    return os.path.splitext(os.path.basename(filename))[1]


def cached_path(sha256: str, prefix: str, filename: str | None = None) -> str:
    """Absolute path of the cache entry for ``sha256`` (the sha IS the identity/integrity check).

    ``filename`` only supplies a cosmetic suffix. Omitting it keeps the historical ``<sha>.gguf``
    name so existing single-GGUF caches still resolve.
    """
    return os.path.join(cache_dir(prefix), f"{sha256}{_suffix(filename)}")
