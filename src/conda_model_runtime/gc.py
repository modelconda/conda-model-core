"""Manual reclaim of unreferenced weights -- for managers with no uninstall hook.

Under conda, the model's pre-unlink script removes its tracked pointer and reaps runtime-owned files
from the environment. The plugin's ``conda_post_commands`` hook runs the full sweep after ``conda
remove``.

pixi runs neither hook. ``pixi remove <model>`` deletes the tracked ``conda-model.json`` pointer but
leaves behind files materialized by the runtime. This module therefore does two passes:

  1. reap orphaned environment weights whose pointer is gone and whose hardlink or ownership receipt
     proves the runtime created them, plus the AirLLM layer-shard reference tokens beside them
  2. sweep the shared cache for derived layer-shard dirs and blobs that are now unreferenced
     (``st_nlink <= 1``), then drop the verification stamps of blobs that are gone.

    python -m conda_model_runtime.gc            # reap+sweep for THIS env's root
    python -m conda_model_runtime.gc <prefix>   # reap+sweep for another env's root

It is invokable as a pixi task. ``st_nlink`` remains the refcount for same-filesystem hardlinks.
Per-file receipts cover the copy fallback when the cache is on another filesystem.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys

from . import paths
from .ensure import (
    OWNERSHIP_RECEIPT_PREFIX,
    load_pointer,
    ownership_receipt_path,
    validate_path_component,
)
from .fetch import file_matches

_CACHE_ENTRY = re.compile(r"[0-9a-f]{64}(?:\.[^/\\]+)?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STAMP = re.compile(r"([0-9a-f]{64})-[0-9]+-[0-9]+\.json")
_OWNERSHIP_RECEIPT = re.compile(
    rf"{re.escape(OWNERSHIP_RECEIPT_PREFIX)}[0-9a-f]{{64}}\.json"
)
# Adapter-created hardlink to a derived layer-shard dir's `.ref` (see paths.py). The prefix
# is reserved by the pointer validator, so no package-declared file can carry this name.
_AIRLLM_REF_TOKEN = re.compile(
    rf"{re.escape(paths.AIRLLM_REF_TOKEN_PREFIX)}[0-9a-f]{{64}}"
)


def _load_regular_json(
    path: str, *, max_size: int | None = None, check_identity: bool = True
) -> object | None:
    """Read JSON from a regular file, optionally checking replacement identity."""
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or (
            max_size is not None and before.st_size > max_size
        ):
            return None
        with open(path, encoding="utf-8") as fh:
            if check_identity and not os.path.samestat(before, os.fstat(fh.fileno())):
                return None
            return json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        return None


def _load_ownership_receipt(path: str) -> dict | None:
    """Read one small regular ownership receipt without following a replacement link."""
    receipt = _load_regular_json(path, max_size=4096)
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("schema_version")) is not int
        or receipt["schema_version"] != 1
    ):
        return None
    try:
        filename = validate_path_component(receipt.get("filename"), "filename")
    except ValueError:
        return None
    digest = receipt.get("sha256")
    size = receipt.get("size_bytes")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        return None
    if type(size) is not int or size <= 0:
        return None
    if ownership_receipt_path(os.path.dirname(path), filename) != path:
        return None
    return receipt


def _normalize_prefix_path(path: str) -> str:
    """Normalize one prefix-relative package path for the current platform."""
    return os.path.normcase(
        os.path.normpath(path.replace("\\", os.sep).replace("/", os.sep))
    )


def _package_owned_paths(prefix: str) -> set[str] | None:
    """Return paths tracked by installed packages, or ``None`` when ownership is unknown."""
    metadata_dir = os.path.join(prefix, "conda-meta")
    try:
        names = os.listdir(metadata_dir)
    except FileNotFoundError:
        return set()
    except OSError:
        return None

    owned: set[str] = set()
    for name in names:
        if not name.endswith(".json"):
            continue
        record_path = os.path.join(metadata_dir, name)
        record = _load_regular_json(record_path, check_identity=os.name != "nt")
        if record is None:
            return None
        files = record.get("files") if isinstance(record, dict) else None
        if not isinstance(files, list) or any(
            not isinstance(path, str) for path in files
        ):
            return None
        owned.update(_normalize_prefix_path(path) for path in files)
    return owned


def reap_orphaned_env_weights(prefix: str) -> list[str]:
    """Remove orphan files proved to have been created by the runtime.

    Scans ``<prefix>/share/conda-model/*``. A model dir that still holds a ``conda-model.json`` is a
    live install and is left untouched. In a pointerless directory, receipts authenticate copied
    files and cache inode matches authenticate hardlinks. Unknown files keep the directory in place.
    Returns the directories removed after their runtime-owned files were reaped.
    """
    cache = paths.cache_dir(prefix)
    package_owned: set[str] | None = set()
    package_ownership_loaded = False
    cache_inodes: set[tuple[int, int]] = set()
    if paths.cache_is_owned_path(cache):
        try:
            cache_entries = os.listdir(cache)
        except FileNotFoundError:
            cache_entries = []
        for name in cache_entries:
            if not _CACHE_ENTRY.fullmatch(name):
                continue
            try:
                entry = os.lstat(os.path.join(cache, name))
            except OSError:
                continue
            if stat.S_ISREG(entry.st_mode):
                cache_inodes.add((entry.st_dev, entry.st_ino))

    base = os.path.join(prefix, "share", "conda-model")
    removed: list[str] = []
    try:
        entries = os.listdir(base)
    except FileNotFoundError:
        return removed
    for name in entries:
        if name.casefold() == "engines":
            continue
        model_dir = os.path.join(base, name)
        try:
            model_entry = os.lstat(model_dir)
        except OSError:
            continue
        if not stat.S_ISDIR(model_entry.st_mode):
            continue
        pointer = os.path.join(model_dir, "conda-model.json")
        if os.path.lexists(pointer):
            continue
        if not package_ownership_loaded:
            package_owned = _package_owned_paths(prefix)
            package_ownership_loaded = True
        try:
            filenames = os.listdir(model_dir)
        except OSError:
            continue
        # Process receipts first so hardlink cleanup cannot strand one.
        for filename in filenames:
            if not _OWNERSHIP_RECEIPT.fullmatch(filename):
                continue
            receipt_path = os.path.join(model_dir, filename)
            receipt = _load_ownership_receipt(receipt_path)
            if receipt is None:
                continue
            owned_path = os.path.join(model_dir, receipt["filename"])
            relative_path = _normalize_prefix_path(os.path.relpath(owned_path, prefix))
            receipt_relative_path = _normalize_prefix_path(
                os.path.relpath(receipt_path, prefix)
            )
            try:
                if package_owned is None:
                    continue
                if relative_path in package_owned:
                    if (
                        receipt_relative_path not in package_owned
                        and os.path.lexists(owned_path)
                        and not os.path.lexists(pointer)
                    ):
                        os.remove(receipt_path)
                    continue
                if file_matches(
                    owned_path, receipt["sha256"], receipt["size_bytes"]
                ) and not os.path.lexists(pointer):
                    os.remove(owned_path)
                    os.remove(receipt_path)
            except OSError:
                continue
        for filename in filenames:
            path = os.path.join(model_dir, filename)
            relative_path = _normalize_prefix_path(os.path.relpath(path, prefix))
            try:
                entry = os.lstat(path)
                if (
                    package_owned is not None
                    and relative_path not in package_owned
                    and not os.path.lexists(pointer)
                    and stat.S_ISREG(entry.st_mode)
                    and (
                        (entry.st_dev, entry.st_ino) in cache_inodes
                        or _AIRLLM_REF_TOKEN.fullmatch(filename)
                    )
                ):
                    os.remove(path)
            except OSError:
                continue
        model_relative_path = _normalize_prefix_path(os.path.relpath(model_dir, prefix))
        if package_owned is None or model_relative_path in package_owned:
            continue
        try:
            os.rmdir(model_dir)
            removed.append(model_dir)
        except OSError:
            continue
    return removed


def _live_cache_entries(prefix: str) -> set[str]:
    """Return cache filenames declared by live pointers sharing this cache root."""
    root = paths.root_prefix(os.path.abspath(prefix))
    prefixes = {os.path.abspath(prefix), root}
    envs_dir = os.path.join(root, "envs")
    try:
        with os.scandir(envs_dir) as entries:
            prefixes.update(
                entry.path for entry in entries if entry.is_dir(follow_symlinks=False)
            )
    except FileNotFoundError:
        pass

    protected: set[str] = set()
    for candidate in prefixes:
        model_root = os.path.join(candidate, "share", "conda-model")
        try:
            with os.scandir(model_root) as models:
                pointer_paths = []
                for model in models:
                    if model.name.casefold() == "engines" or not model.is_dir(
                        follow_symlinks=False
                    ):
                        continue
                    pointer_path = os.path.join(model.path, "conda-model.json")
                    try:
                        os.lstat(pointer_path)
                    except FileNotFoundError:
                        continue
                    pointer_paths.append(pointer_path)
        except FileNotFoundError:
            continue
        for pointer_path in pointer_paths:
            try:
                pointer = load_pointer(pointer_path)
            except ValueError:
                continue
            for file in pointer["files"]:
                protected.add(
                    os.path.basename(
                        paths.cached_path(
                            file["source_sha256"], prefix, file["filename"]
                        )
                    )
                )
    return protected


def sweep_cache(cache: str, protected: set[str] | None = None) -> list[str]:
    """Delete unreferenced blobs only from a cache marked as runtime-owned."""
    reclaimed: list[str] = []
    protected = protected or set()
    if not paths.cache_is_owned_path(cache):
        return reclaimed
    try:
        entries = os.listdir(cache)
    except FileNotFoundError:
        return reclaimed
    for name in entries:
        if not _CACHE_ENTRY.fullmatch(name) or name in protected:
            continue
        path = os.path.join(cache, name)
        try:
            entry = os.lstat(path)
            if stat.S_ISREG(entry.st_mode) and entry.st_nlink <= 1:
                os.remove(path)
                reclaimed.append(path)
        except OSError:
            continue
    return reclaimed


def sweep_stamps(cache: str) -> list[str]:
    """Delete verification stamps whose blob is gone, only from an owned cache.

    A stamp is named ``<sha256>-<st_dev>-<st_ino>.json`` (see ``fetch.file_verified``); it is stale
    once no ``<sha256>[.ext]`` blob remains in the cache root. Returns the removed stamp paths.
    """
    removed: list[str] = []
    if not paths.cache_is_owned_path(cache):
        return removed
    root = paths.verified_root(cache)
    try:
        if not stat.S_ISDIR(os.lstat(root).st_mode):
            return removed
        stamps = os.listdir(root)
        blobs = {
            name[:64] for name in os.listdir(cache) if _CACHE_ENTRY.fullmatch(name)
        }
    except OSError:
        return removed  # no stamps dir, or unreadable: leave the stamps (they are only a shortcut)
    for name in stamps:
        match = _STAMP.fullmatch(name)
        if match is None or match.group(1) in blobs:
            continue
        path = os.path.join(root, name)
        try:
            os.remove(path)
            removed.append(path)
        except OSError:
            continue
    return removed


def sweep_derived(cache: str) -> list[str]:
    """Delete AirLLM layer-shard dirs no environment references, only from an owned cache.

    A derived dir is unreferenced when its ``.ref`` has ``st_nlink <= 1`` (every env token is gone)
    or it never got one. Dirs marked ``.retain`` (their env could not hardlink the reference) are
    never collected. The dir's ``flock`` is taken non-blocking first, so a split in progress is
    skipped rather than deleted from under its writer.
    """
    reclaimed: list[str] = []
    if not paths.cache_is_owned_path(cache):
        return reclaimed
    root = paths.derived_root(cache)
    try:
        for part in (os.path.dirname(root), root):
            if not stat.S_ISDIR(os.lstat(part).st_mode):
                return reclaimed
        keys = os.listdir(root)
    except FileNotFoundError:
        return reclaimed
    try:
        import fcntl
    except ImportError:  # no POSIX locks, so no layer shards were ever created here
        return reclaimed
    for key in keys:
        if not _SHA256.fullmatch(key):
            continue
        derived = os.path.join(root, key)
        try:
            if not stat.S_ISDIR(os.lstat(derived).st_mode):
                continue
            fd = os.open(
                os.path.join(derived, paths.LOCK_NAME),
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o644,
            )
        except OSError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue  # a split (or run) holds it
            if os.path.lexists(os.path.join(derived, paths.RETAIN_NAME)):
                continue
            try:
                ref = os.lstat(os.path.join(derived, paths.REF_NAME))
            except FileNotFoundError:
                ref = None
            if ref is not None and (not stat.S_ISREG(ref.st_mode) or ref.st_nlink > 1):
                continue
            shutil.rmtree(derived)
            reclaimed.append(derived)
        except OSError:
            continue
        finally:
            os.close(fd)
    return reclaimed


def sweep(prefix: str) -> list[str]:
    """Reap orphaned env weights, then delete unreferenced owned derived dirs and cache blobs.

    ``prefix`` is any install prefix under the root whose cache should be swept (see paths.cache_dir).
    Returns the reclaimed paths. Reaping orphaned env dirs FIRST is what makes this work under pixi,
    where the blob would otherwise stay pinned by a leftover env hardlink. Derived layer shards go
    before blobs: AirLLM hardlinks one-per-file layers to the weights, so a derived dir can pin a
    blob's link count.
    """
    cache = paths.cache_dir(prefix)
    reap_orphaned_env_weights(prefix)
    if os.environ.get("CONDA_MODEL_CACHE"):
        return []
    reclaimed = sweep_derived(cache)
    try:
        protected = _live_cache_entries(prefix)
    except OSError:
        return reclaimed
    reclaimed += sweep_cache(cache, protected)
    sweep_stamps(cache)  # bookkeeping only, so not reported as reclaimed weights
    return reclaimed


def _self_prefix() -> str:
    """Return the prefix of the interpreter running the GC command."""
    return sys.prefix


def _main(argv: list[str]) -> int:
    env_only = bool(argv and argv[0] == "--env-only")
    if env_only:
        if len(argv) > 2:
            print("usage: cm gc [--env-only] [prefix]", file=sys.stderr)
            return 2
        prefix = argv[1] if len(argv) == 2 else _self_prefix()
        reap_orphaned_env_weights(prefix)
        return 0
    if len(argv) > 1:
        print("usage: cm gc [--env-only] [prefix]", file=sys.stderr)
        return 2
    prefix = argv[0] if argv else _self_prefix()
    cache = paths.cache_dir(prefix)
    reclaimed = sweep(prefix)
    if os.path.lexists(cache) and not paths.cache_is_owned_path(cache):
        print(f"cm: refusing to clean unowned cache {cache}", file=sys.stderr)
        return 1
    for path in reclaimed:
        print(f"cm: reclaimed unreferenced cached weights {path}")
    if not reclaimed:
        print("cm: nothing to reclaim (no unreferenced cache entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
