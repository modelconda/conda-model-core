"""Manual reclaim of unreferenced weights -- for managers with no uninstall hook.

Under conda, the plugin's ``conda_post_commands`` GC runs this sweep automatically after
``conda remove``, and the model's PRE_UNLINK has already ``rm -rf``'d the env's weight dir, so the
cache blob's link count has fallen to 1 by the time we sweep (see plugin/conda_model_plugin/gc.py).

pixi runs neither the pre-unlink nor any post-command, and it is NOT true that "pixi deletes the env
dir" on a per-package remove: ``pixi remove <model>`` deletes only the content pixi TRACKED -- the
``conda-model.json`` pointer that shipped as package data -- and leaves behind the weight file that
``ensure_weights`` HARDLINKED in at runtime (pixi never tracked it). That orphan keeps the cache
blob at ``st_nlink == 2``, so a cache-only sweep would reclaim nothing. This module therefore does
TWO passes:

  1. reap ORPHANED env weights -- a ``share/conda-model/<id>/`` dir whose pointer is gone but whose
     weight files remain (the tell-tale of a pixi remove) -- dropping the blob's link count;
  2. sweep the shared cache for blobs that are now unreferenced (``st_nlink <= 1``).

    python -m conda_model_runtime.gc            # reap+sweep for THIS env's root
    python -m conda_model_runtime.gc <prefix>   # reap+sweep for another env's root

invokable as a pixi task. ``st_nlink`` is the refcount (cache entry + one per linking env), so a
count of 1 after the reap means only the cache itself points at the blob and it is safe to delete.
"""

from __future__ import annotations

import os
import shutil
import sys

from . import paths


def reap_orphaned_env_weights(prefix: str) -> list[str]:
    """Remove env weight dirs left orphaned by a manager that dropped the pointer but not the weights.

    Scans ``<prefix>/share/conda-model/*``. A model dir that still holds a ``conda-model.json`` is a
    live install -- left untouched. A dir with NO pointer but with other files is the residue of a
    ``pixi remove`` (pixi deleted the tracked pointer; the runtime-created weight hardlink lingers):
    reap it whole so the cache blob's link count can fall. Returns the dirs removed.
    """
    base = os.path.join(prefix, "share", "conda-model")
    removed: list[str] = []
    try:
        entries = os.listdir(base)
    except FileNotFoundError:
        return removed
    for name in entries:
        model_dir = os.path.join(base, name)
        if not os.path.isdir(model_dir):
            continue
        if os.path.isfile(os.path.join(model_dir, "conda-model.json")):
            continue  # live install (pointer present) -- do not touch
        try:
            shutil.rmtree(
                model_dir
            )  # orphaned weight residue -> drop the env's hardlink(s)
            removed.append(model_dir)
        except OSError:
            continue  # permission / race -> a later sweep catches it
    return removed


def sweep(prefix: str) -> list[str]:
    """Reap orphaned env weights, then delete now-unreferenced cache blobs (link count <= 1).

    ``prefix`` is any install prefix under the root whose cache should be swept (see paths.cache_dir).
    Returns the reclaimed cache-blob paths. Reaping orphaned env dirs FIRST is what makes this work
    under pixi, where the blob would otherwise stay pinned by a leftover env hardlink.
    """
    reap_orphaned_env_weights(prefix)
    cache = paths.cache_dir(prefix)
    reclaimed: list[str] = []
    try:
        entries = os.listdir(cache)
    except FileNotFoundError:
        return reclaimed
    for name in entries:
        if ".partial" in name:
            continue  # in-flight temp file, not a completed cache blob
        path = os.path.join(cache, name)
        if not os.path.isfile(path):
            continue  # ignore stray dirs
        try:
            if os.stat(path).st_nlink <= 1:
                os.remove(path)
                reclaimed.append(path)
        except OSError:
            continue  # racing installs / permission issues -> a later sweep catches it
    return reclaimed


def _self_prefix() -> str:
    """Derive an install prefix from this module's own location (``<prefix>/lib/.../conda_model_runtime``).

    Used when no prefix is given on the command line: the module lives inside the env whose cache the
    caller most likely means to sweep.
    """
    here = os.path.abspath(__file__)
    # .../<prefix>/lib/pythonX.Y/site-packages/conda_model_runtime/gc.py -> climb to <prefix>
    d = os.path.dirname(here)  # conda_model_runtime
    for _ in range(4):  # site-packages, pythonX.Y, lib, <prefix>
        d = os.path.dirname(d)
    return d


def _main(argv: list[str]) -> int:
    prefix = argv[0] if argv else _self_prefix()
    reclaimed = sweep(prefix)
    for path in reclaimed:
        print(f"conda-model: reclaimed unreferenced cached weights {path}")
    if not reclaimed:
        print("conda-model: nothing to reclaim (no unreferenced cache entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
