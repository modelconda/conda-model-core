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
import json
import os
import re
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING

from . import paths
from .exceptions import ModelMaterializationError

if TYPE_CHECKING:
    from collections.abc import Callable

_MB = 1024 * 1024
_GB = 1024 * _MB
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Rate limits and transient server errors are retried before any byte is written.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRIES = 4
_MAX_WAIT = 60.0


def _hf_token() -> str | None:
    """The Hugging Face token huggingface_hub would use: ``HF_TOKEN``, then the login file."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "huggingface",
    )
    try:
        with open(os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token")) as f:
            return f.read().strip() or None
    except OSError:
        return None


def _request(url: str) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "conda-model-core"})
    parts = urllib.parse.urlsplit(url)
    if (
        parts.scheme == "https"
        and parts.hostname == "huggingface.co"
        and (token := _hf_token())
    ):
        # Unredirected, so the token never follows Hugging Face's redirect to its CDN.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _open(req: urllib.request.Request):
    """``urlopen`` that waits out rate limits and transient server errors."""
    for attempt in range(_RETRIES + 1):
        try:
            return urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_STATUSES or attempt == _RETRIES:
                raise
            # ponytail: Retry-After in seconds only. An HTTP date falls back to the backoff.
            retry_after = (exc.headers or {}).get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else 2.0 ** (attempt + 1)
            exc.close()
            time.sleep(min(wait, _MAX_WAIT))
    raise AssertionError("unreachable")


def file_matches(
    path: str,
    sha256: str,
    size_bytes: int,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> bool:
    """Whether a regular non-symlink file has the declared size and digest.

    ``progress(done, total)`` is called as bytes are hashed.
    """
    return verified_stat(path, sha256, size_bytes, progress=progress) is not None


def verified_stat(
    path: str,
    sha256: str,
    size_bytes: int,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> os.stat_result | None:
    """Fully hash ``path``; return its final ``lstat`` if it matches, else ``None``.

    The returned stat is the state the digest was proven for (identical before, during, and after
    the read on POSIX), which is what a verification stamp records.
    """
    if not _SHA256.fullmatch(sha256) or type(size_bytes) is not int or size_bytes <= 0:
        return None
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or before.st_size != size_bytes:
            return None
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as fh:
            opened = os.fstat(fh.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_size != size_bytes:
                return None
            # POSIX only: the opened handle must be the SAME inode the path named a moment ago (a
            # symlink/rename swap between lstat and open changes st_dev/st_ino). Windows can report a
            # different or zeroed identity for a path-lstat vs an fd-fstat of the same file, so this
            # equality is meaningless there -- O_NOFOLLOW + the exact-size + full-digest checks are
            # what carry the guarantee on Windows.
            if os.name != "nt" and (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                return None
            digest = hashlib.sha256()
            done = 0
            while chunk := fh.read(1024 * 1024):
                digest.update(chunk)
                if progress is not None:
                    done += len(chunk)
                    progress(done, size_bytes)
            after = os.fstat(fh.fileno())
        final = os.lstat(path)
        if (
            after.st_size != size_bytes
            or final.st_size != size_bytes
            or not stat.S_ISREG(final.st_mode)
            or digest.hexdigest() != sha256
        ):
            return None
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
                return None
        return final
    except OSError:
        return None


# --- verification stamps -------------------------------------------------------------------------
#
# Re-hashing every weight file on every run costs seconds for a 2 GB model and minutes for a 140 GB
# one. After a full verification we record the file's POSIX stat identity in
# ``<cache>/verified/<sha256>-<st_dev>-<st_ino>.json`` ({size, mtime_ns, ctime_ns}); a later quick
# check that finds the same inode with the same size, mtime, and ctime skips the hash.
#
# Why that is sound on POSIX: ctime cannot be set by a user -- any write, truncate, chmod, utime,
# link, unlink, or rename of the inode moves it -- so content cannot change without invalidating
# the stamp. Keying on the inode means an env hardlink shares its blob's stamp while a copied file
# gets its own. The stamps live inside the same user-writable cache that holds the blobs, so they
# add no new trust boundary: whoever could forge a stamp could equally replace the blob. Windows
# always hashes in full (st_ctime is creation time there, and mtime is user-settable).
_STAMP_KEYS = ("size", "mtime_ns", "ctime_ns")


def _stamp_state(entry: os.stat_result) -> dict[str, int]:
    return {
        "size": entry.st_size,
        "mtime_ns": entry.st_mtime_ns,
        "ctime_ns": entry.st_ctime_ns,
    }


def _stamp_path(prefix: str, sha256: str, entry: os.stat_result) -> str:
    return os.path.join(
        paths.verified_dir(prefix), f"{sha256}-{entry.st_dev}-{entry.st_ino}.json"
    )


def _stamp_matches(path: str, sha256: str, size_bytes: int, prefix: str) -> bool:
    """Whether a stamp proves ``path`` unchanged since its last full verification."""
    try:
        entry = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(entry.st_mode) or entry.st_size != size_bytes:
        return False
    try:
        with open(_stamp_path(prefix, sha256, entry), encoding="utf-8") as fh:
            recorded = json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False  # absent, unreadable, or corrupt: hash in full
    if not isinstance(recorded, dict) or any(
        type(recorded.get(key)) is not int for key in _STAMP_KEYS
    ):
        return False
    return {key: recorded[key] for key in _STAMP_KEYS} == _stamp_state(entry)


def record_stamp(entry: os.stat_result, sha256: str, prefix: str) -> None:
    """Record that the inode in ``entry`` was fully verified against ``sha256`` (POSIX only)."""
    if os.name == "nt" or not _SHA256.fullmatch(sha256):
        return
    tmp = ""
    try:
        paths.prepare_cache_dir(prefix)
        root = paths.verified_dir(prefix)
        os.makedirs(root, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, prefix=".stamp-", delete=False
        ) as fh:
            tmp = fh.name
            json.dump(_stamp_state(entry), fh, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, _stamp_path(prefix, sha256, entry))
        tmp = ""
    except OSError:
        # A stamp is only a shortcut. An unwritable or unadoptable cache means the next run
        # hashes this file in full again, which is slower but exactly as safe.
        pass
    finally:
        if tmp:
            _quiet_remove(tmp)


def file_verified(
    path: str,
    sha256: str,
    size_bytes: int,
    prefix: str,
    *,
    full: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> bool:
    """Whether ``path`` holds the declared bytes, skipping the hash when a stamp proves it.

    ``full`` forces the hash (the explicit ``fetch`` verbs). A successful full hash records a
    stamp. ``progress(done, total)`` is called only while actually hashing.
    """
    if (
        os.name != "nt"
        and not full
        and _SHA256.fullmatch(sha256)
        and _stamp_matches(path, sha256, size_bytes, prefix)
    ):
        return True
    entry = verified_stat(path, sha256, size_bytes, progress=progress)
    if entry is None:
        return False
    record_stamp(entry, sha256, prefix)
    return True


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
    # Progress goes to STDERR, never stdout: the `python -m conda_model_core.ensure` entry point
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
        with (
            _open(_request(url)) as resp,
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
