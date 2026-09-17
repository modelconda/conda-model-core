"""Streaming weights download with a live progress bar -- the SINGLE source of truth for fetching.

This used to be duplicated: the model package's post-link shell loop AND the plugin's fetch.py both
downloaded into the shared content-addressed cache with identical atomic discipline (download to
``<sha>.partial`` -> verify sha256 -> atomic ``os.replace``). Both copies are gone; this is the one
that remains. The plugin's fetch.py is now a thin shim that re-exports these functions (supplying
conda's root prefix). The manager-neutral CLI calls them directly with a self-derived prefix.

Stdlib ``urllib`` only -- no third-party dependency, so this package stays installable anywhere.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request

from . import paths
from .exceptions import ModelMaterializationError

_MB = 1024 * 1024
_GB = 1024 * _MB
_SHA256 = re.compile(r"[0-9a-f]{64}")


def file_matches(path: str, sha256: str, size_bytes: int) -> bool:
    """Whether a regular non-symlink file has the declared size and digest."""
    if not _SHA256.fullmatch(sha256) or type(size_bytes) is not int or size_bytes <= 0:
        return False
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or before.st_size != size_bytes:
            return False
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as fh:
            opened = os.fstat(fh.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_size != size_bytes:
                return False
            # POSIX only: the opened handle must be the SAME inode the path named a moment ago (a
            # symlink/rename swap between lstat and open changes st_dev/st_ino). Windows can report a
            # different or zeroed identity for a path-lstat vs an fd-fstat of the same file, so this
            # equality is meaningless there -- O_NOFOLLOW + the exact-size + full-digest checks are
            # what carry the guarantee on Windows.
            if os.name != "nt" and (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                return False
            digest = hashlib.sha256()
            while chunk := fh.read(1024 * 1024):
                digest.update(chunk)
            after = os.fstat(fh.fileno())
        final = os.lstat(path)
        if (
            after.st_size != size_bytes
            or final.st_size != size_bytes
            or not stat.S_ISREG(final.st_mode)
            or digest.hexdigest() != sha256
        ):
            return False
        # POSIX only: assert the file did not change underneath the read -- identical size + timestamps
        # + inode across open, end-of-read, and the final path-stat. Windows updates mtime/ctime lazily
        # on handle close (and st_ctime is CREATION time, not change time), so these three stats
        # legitimately differ within one honest read; the size + digest identity above already proves
        # the bytes were stable.
        if os.name != "nt":
            opened_state = (
                opened.st_size,
                opened.st_mtime_ns,
                opened.st_ctime_ns,
                opened.st_dev,
                opened.st_ino,
            )
            after_state = (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
                after.st_dev,
                after.st_ino,
            )
            final_state = (
                final.st_size,
                final.st_mtime_ns,
                final.st_ctime_ns,
                final.st_dev,
                final.st_ino,
            )
            if not (opened_state == after_state == final_state):
                return False
        return True
    except OSError:
        return False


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
    url: str,
    sha256: str,
    size_bytes: int,
    prefix: str,
    filename: str | None = None,
    *,
    progress: bool = True,
) -> str:
    """Stream ``url`` into the cache with a live bar; verify sha256; atomic move into place.

    Returns the final cache path on success and raises ``ModelMaterializationError`` on failure.
    Optional prefetch callers may catch that error and continue. ``prefix`` locates the shared cache.
    """
    if not _SHA256.fullmatch(sha256):
        raise ModelMaterializationError(f"invalid SHA-256 digest {sha256!r}")
    if type(size_bytes) is not int or size_bytes <= 0:
        raise ModelMaterializationError(f"invalid declared size {size_bytes!r}")
    try:
        cache = paths.prepare_cache_dir(prefix)
    except OSError as exc:
        raise ModelMaterializationError(f"could not prepare cache: {exc}") from exc
    dest = paths.cached_path(sha256, prefix, filename)
    if file_matches(dest, sha256, size_bytes):
        return dest

    tmp = ""

    h = hashlib.sha256()
    done = 0
    total = size_bytes
    start = time.monotonic()
    rendered = False
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "conda-model-runtime"})
        with (
            urllib.request.urlopen(req, timeout=30) as resp,
            tempfile.NamedTemporaryFile(
                mode="wb",
                dir=cache,
                prefix=".partial-",
                delete=False,
            ) as out,
        ):
            tmp = out.name
            while chunk := resp.read(1024 * 1024):
                if done + len(chunk) > size_bytes:
                    raise ModelMaterializationError(
                        f"downloaded size exceeds declared size for {filename or sha256} "
                        f"({size_bytes} bytes)"
                    )
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress:
                    _render_bar(done, total, time.monotonic() - start)
                    rendered = True

        got = h.hexdigest()
        if done != size_bytes:
            raise ModelMaterializationError(
                f"downloaded size mismatch for {filename or sha256} "
                f"(expected {size_bytes}, got {done})"
            )
        if got != sha256:
            raise ModelMaterializationError(
                f"downloaded SHA-256 mismatch for {filename or sha256} "
                f"(expected {sha256}, got {got})"
            )
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)  # atomic within the cache filesystem
        tmp = ""
        return dest
    except ModelMaterializationError:
        if file_matches(dest, sha256, size_bytes):
            return dest
        raise
    except (
        OSError,
        ValueError,
        urllib.error.URLError,
        http.client.HTTPException,
    ) as exc:
        if file_matches(dest, sha256, size_bytes):
            return dest
        raise ModelMaterializationError(
            f"could not download {filename or sha256}: {exc}"
        ) from exc
    finally:
        if rendered:
            sys.stderr.write("\n")
            sys.stderr.flush()
        if tmp:
            _quiet_remove(tmp)


def _quiet_remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
