"""Lazy, idempotent weight materialization -- the piece that replaces the model post-link.

The model package ships a declarative ``conda-model.json`` pointer as BUILD CONTENT (conda and pixi
both lay it down on link, with no hook). It names the weight files it wants, but ships none of them.
``ensure_weights`` is called on the RUN path (``conda model run`` on the conda side, ``conda-model``
on the pixi side, ``doc-summarizer`` for the app) to materialize those weights the first time they are
needed.

It is deliberately CHECK-FIRST: for each declared file it looks in the env dir before fetching, and
does nothing if the file is already there. That is the forward-compatibility hinge -- if a package
manager ever fetches these weights natively (or a previous run already did), ``ensure_weights`` finds
them present and is a silent no-op. Nothing about the run path has to change for it to evaporate.

It does NOT mutate the pointer: the pointer is now a package-tracked file (in the package's
paths.json), so rewriting it at runtime would edit content the package manager owns. Instead the
absolute weights path is DERIVED from the pointer on demand by ``resolved_weights_path`` -- the single
resolver every reader (plugin subcommand, CLI, doc-summarizer) uses.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request

from .fetch import _fmt_size, download_to_cache


def prefix_from_pointer(pointer_path: str) -> str:
    """Recover the install prefix from a pointer at ``<prefix>/share/conda-model/<id>/conda-model.json``.

    Four ``dirname``s climb id -> conda-model -> share -> prefix. Used when a caller has the pointer
    but not the prefix (the pointer's own location is the authority on which env it belongs to).
    """
    d = os.path.dirname(os.path.abspath(pointer_path))  # .../<id>
    return os.path.dirname(
        os.path.dirname(os.path.dirname(d))
    )  # strip <id>/conda-model/share


def resolved_weights_path(pointer: dict, pointer_dir: str) -> str:
    """Absolute path the weights live at, derived purely from the declarative pointer.

    Single-file models (``weights_subpath`` set, e.g. a lone GGUF) resolve to that file; multi-file
    models (``weights_subpath`` empty, e.g. MLX/vision/GPTQ dirs) resolve to the model DIR; solve/
    gate-only models (empty ``files``) resolve to ``""``. This mirrors the old pointer's
    ``weights_path`` semantics exactly, so every reader keeps its file-or-dir handling unchanged.
    """
    files = pointer.get("files") or []
    if not files:
        return ""  # solve/gate-only (onnx, vLLM meta) -- no weights by design
    sub = pointer.get("weights_subpath") or ""
    return os.path.join(pointer_dir, sub) if sub else pointer_dir


def _download_direct(url: str, out: str) -> None:
    """Fetch a small NON-LFS file (no sha to verify, too small to cache/dedup) straight into the env.

    Mirrors the old post-link's non-LFS branch. Best-effort: any failure leaves the file absent and
    the caller reports the gap.
    """
    tmp = f"{out}.partial.{os.getpid()}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "conda-model-runtime"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        os.replace(tmp, out)
    except Exception as exc:
        print(
            f"conda-model: could not fetch {os.path.basename(out)} ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        try:
            os.remove(tmp)
        except OSError:
            pass


def ensure_weights(pointer_path: str | None, prefix: str | None = None) -> str:
    """Materialize the pointer's declared weights into the env (idempotent, best-effort, check-first).

    Returns the resolved absolute weights path (file for single-file, dir for multi-file, ``""`` for
    solve/gate-only). Never raises: a missing/broken pointer or a network failure returns the best
    path it can and lets the caller's own weights-present check report the gap.

    Content-addressed (sha-bearing/LFS) files go through the shared cache and are HARDLINKED into the
    env (``cp`` fallback across filesystems) -- so weights live once on disk and the hardlink count is
    the refcount (see gc.py). Small non-LFS files are fetched straight into the env dir.
    """
    if not pointer_path or not os.path.isfile(pointer_path):
        return ""
    try:
        with open(pointer_path) as fh:
            pointer = json.load(fh)
    except (OSError, ValueError):
        return ""

    pointer_dir = os.path.dirname(os.path.abspath(pointer_path))
    if prefix is None:
        prefix = prefix_from_pointer(pointer_path)

    for f in pointer.get("files") or []:
        filename = f.get("filename")
        url = f.get("source_url")
        if not filename or not url:
            continue
        out = os.path.join(pointer_dir, filename)
        if os.path.exists(out):
            continue  # CHECK-FIRST: already materialized (prior run, or a native PM fetch) -> no-op

        sha = f.get("source_sha256")
        size = int(f.get("size_bytes") or 0)
        mid = pointer.get("model_id", "?")
        size_note = f" ({_fmt_size(size)})" if size else ""
        print(
            f"conda-model: fetching {mid} weights — {filename}{size_note}",
            file=sys.stderr,
        )
        os.makedirs(pointer_dir, exist_ok=True)
        if sha:
            cached = download_to_cache(url, sha, size, prefix, filename)
            if cached:
                try:
                    os.link(
                        cached, out
                    )  # hardlink: no extra disk, refcount via st_nlink
                except OSError:
                    shutil.copy2(cached, out)  # across filesystems -> copy
        else:
            _download_direct(url, out)

    return resolved_weights_path(pointer, pointer_dir)


def _main(argv: list[str]) -> int:
    """``python -m conda_model_runtime.ensure <pointer.json>`` -> ensure, then print the resolved path.

    The trailing stdout line is the absolute weights path, so shell callers (doc-summarizer) can
    capture it with a command substitution after the fetch has run.
    """
    if not argv:
        print(
            "usage: python -m conda_model_runtime.ensure <conda-model.json>",
            file=sys.stderr,
        )
        return 2
    print(ensure_weights(argv[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
