"""Streaming weights download with a live progress bar -- the SINGLE source of truth for fetching.

This used to be duplicated: the model package's post-link shell loop AND the plugin's fetch.py both
downloaded into the shared content-addressed cache with identical atomic discipline (download to
``<sha>.partial`` -> verify sha256 -> atomic ``os.replace``). Both copies are gone; this is the one
that remains. The plugin's fetch.py is now a thin shim that re-exports these functions (supplying
conda's root prefix); the pixi-side CLI calls them directly with a self-derived prefix.

Stdlib ``urllib`` only -- no third-party dependency, so this package stays installable anywhere.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request

from . import paths

_MB = 1024 * 1024
_GB = 1024 * _MB


def _fmt_size(n: float) -> str:
    """Human byte count: GB with one decimal at >=1 GB, else whole MB (matches the download scale)."""
    if n >= _GB:
        return f"{n / _GB:.1f} GB"
    return f"{n / _MB:.0f} MB"


def _fmt_eta(seconds: float) -> str:
    """Compact ETA: ~Ns under a minute, ~NmNNs otherwise."""
    seconds = int(seconds)
    if seconds < 60:
        return f"~{seconds}s"
    return f"~{seconds // 60}m{seconds % 60:02d}s"


def _render_bar(done: int, total: int, elapsed: float = 0.0, width: int = 28) -> None:
    # Progress goes to STDERR, never stdout: the `python -m conda_model_runtime.ensure` entry point
    # reserves stdout for the single machine-readable resolved-path line that shell callers capture
    # (doc-summarizer). stderr is still a live terminal stream (conda's pre-transaction action and a
    # pixi run both show it), so the bar remains visible. Single carriage-returned line updates in
    # place; two trailing spaces + \r-overwrite keep a shrinking line from leaving stale characters.
    rate = (done / elapsed) if elapsed > 0 else 0.0
    speed = f"{_fmt_size(rate)}/s" if rate > 0 else ""
    if total > 0:
        frac = min(1.0, done / total)
        filled = int(frac * width)
        bar = "#" * filled + "-" * (width - filled)
        eta = _fmt_eta((total - done) / rate) if rate > 0 and done < total else ""
        tail = "   ".join(x for x in (speed, eta) if x)
        line = f"  [{bar}] {frac * 100:4.0f}%  {_fmt_size(done)}/{_fmt_size(total)}" + (
            f"   {tail}" if tail else ""
        )
    else:  # unknown length -> just show bytes so far (+ speed if known)
        line = f"  {_fmt_size(done)}" + (f"   {speed}" if speed else "")
    sys.stderr.write("\r" + line + "  ")
    sys.stderr.flush()


def download_to_cache(
    url: str, sha256: str, size_bytes: int, prefix: str, filename: str | None = None
) -> str | None:
    """Stream ``url`` into the cache with a live bar; verify sha256; atomic move into place.

    Returns the final cache path on success, or ``None`` on any failure (network, sha mismatch) --
    callers treat this as best-effort. ``prefix`` locates the shared cache (see paths.cache_dir);
    ``filename`` only supplies the cache entry's cosmetic suffix (identity is the sha).
    """
    dest = paths.cached_path(sha256, prefix, filename)
    if os.path.exists(dest):
        return dest  # already cached -- nothing to do
    os.makedirs(paths.cache_dir(prefix), exist_ok=True)
    tmp = f"{dest}.partial.{os.getpid()}"

    h = hashlib.sha256()
    done = 0
    total = size_bytes if size_bytes and size_bytes > 0 else 0
    start = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "conda-model-runtime"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
            if not total:
                try:
                    total = int(resp.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                _render_bar(done, total, time.monotonic() - start)
        sys.stderr.write("\n")
        sys.stderr.flush()

        got = h.hexdigest()
        if got != sha256:
            print(
                f"conda-model: weights sha256 mismatch (expected {sha256}, got {got}); discarding",
                file=sys.stderr,
            )
            _quiet_remove(tmp)
            return None
        os.replace(tmp, dest)  # atomic within the cache filesystem
        return dest
    except (
        Exception
    ) as exc:  # network down, timeout, disk -- best-effort, never abort the caller
        sys.stderr.write("\n")
        sys.stderr.flush()
        print(
            f"conda-model: weights fetch failed ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        _quiet_remove(tmp)
        return None


def _quiet_remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
