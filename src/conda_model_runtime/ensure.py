"""Lazy, idempotent weight materialization -- the piece that replaces the model post-link.

The model package ships a declarative ``conda-model.json`` pointer as BUILD CONTENT (conda and pixi
both lay it down on link, with no hook). It names the weight files it wants, but ships none of them.
``ensure_weights`` is called on the RUN path (``conda model run`` on the conda side, ``cm`` under
other package managers, ``doc-summarizer`` for the app) to materialize those weights the first time
they are needed.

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

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import unicodedata
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .exceptions import ModelMaterializationError, PointerValidationError
from .fetch import (
    _fmt_size,
    download_to_cache,
    file_matches,
    file_verified,
    record_stamp,
    verified_stat,
)
from .paths import AIRLLM_REF_TOKEN_PREFIX

if TYPE_CHECKING:
    from collections.abc import Callable

POINTER_SCHEMA_VERSION = 2
OWNERSHIP_RECEIPT_PREFIX = ".conda-model-owned-"
# Formats loaded by a Python engine that could execute repo code (AirLLM's safetensors checkpoints,
# Laya's decision checkpoints, diffusers pipelines). Their pointers may never declare a `.py` file.
PYTHON_FREE_FORMATS = frozenset({"safetensors", "laya", "diffusers"})
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_FILE_SHA = re.compile(r"[0-9a-f]{64}")


def validate_path_component(value: object, field: str) -> str:
    """Return one safe relative path component or raise ``PointerValidationError``."""
    if not isinstance(value, str) or not value:
        raise PointerValidationError(f"{field} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PointerValidationError(f"{field} must be valid UTF-8") from exc
    invalid = '<>:"/\\|?*'
    stem = value.split(".", 1)[0].rstrip(" ").upper()
    reserved = stem in {"CON", "PRN", "AUX", "NUL"} or (
        len(stem) == 4 and stem[:3] in {"COM", "LPT"} and stem[3] in "123456789"
    )
    if (
        value in (".", "..")
        or value[-1] in (" ", ".")
        or any(char in value for char in invalid)
        or any(ord(char) < 32 for char in value)
        or reserved
    ):
        raise PointerValidationError(f"{field} must be one relative path component")
    return value


def _required_string(pointer: dict, field: str) -> str:
    value = pointer.get(field)
    if not isinstance(value, str) or not value:
        raise PointerValidationError(f"{field} must be a non-empty string")
    return value


def validate_pointer(value: object) -> dict:
    """Validate and return a schema-v2 ``conda-model.json`` pointer.

    Unknown keys are retained for forward-compatible additions. New schema versions must be added
    explicitly rather than guessed from their shape.
    """
    if not isinstance(value, dict):
        raise PointerValidationError("pointer must be a JSON object")
    pointer = value

    if type(pointer.get("schema_version")) is not int:
        raise PointerValidationError("schema_version must be an integer")
    if pointer["schema_version"] != POINTER_SCHEMA_VERSION:
        raise PointerValidationError(
            f"unsupported schema_version {pointer['schema_version']!r}"
        )

    validate_path_component(pointer.get("model_id"), "model_id")
    if pointer["model_id"].casefold() == "engines":
        raise PointerValidationError(
            "model_id 'engines' is reserved for engine descriptors"
        )
    for field in ("format", "quant", "engine", "task", "license"):
        _required_string(pointer, field)

    revision = _required_string(pointer, "source_revision")
    files = pointer.get("files")
    if not isinstance(files, list):
        raise PointerValidationError("files must be a list")
    if files and not _COMMIT_SHA.fullmatch(revision):
        raise PointerValidationError(
            "source_revision must be a lowercase 40-character commit for remote files"
        )

    filenames: list[str] = []
    portable_filenames: set[str] = set()
    for index, file in enumerate(files):
        if not isinstance(file, dict):
            raise PointerValidationError(f"files[{index}] must be an object")
        filename = validate_path_component(
            file.get("filename"), f"files[{index}].filename"
        )
        if filename.casefold() == "conda-model.json":
            raise PointerValidationError(
                f"files[{index}].filename is reserved for the pointer"
            )
        if filename.casefold().startswith(OWNERSHIP_RECEIPT_PREFIX):
            raise PointerValidationError(
                f"files[{index}].filename uses the runtime ownership prefix"
            )
        if filename.casefold().startswith(AIRLLM_REF_TOKEN_PREFIX):
            raise PointerValidationError(
                f"files[{index}].filename uses the runtime layer-shard reference prefix"
            )
        if pointer.get(
            "format"
        ) in PYTHON_FREE_FORMATS and filename.casefold().endswith(".py"):
            raise PointerValidationError(
                f"files[{index}].filename is a Python file, which a Python engine could execute "
                f"(trust_remote_code); {pointer['format']} pointers must not declare Python files"
            )
        portable_filename = unicodedata.normalize("NFC", filename).casefold()
        if portable_filename in portable_filenames:
            raise PointerValidationError(f"duplicate filename {filename!r}")
        portable_filenames.add(portable_filename)
        filenames.append(filename)

        url = file.get("source_url")
        if not isinstance(url, str) or not url:
            raise PointerValidationError(
                f"files[{index}].source_url must be a non-empty string"
            )
        try:
            parsed_url = urlsplit(url)
        except ValueError as exc:
            raise PointerValidationError(
                f"files[{index}].source_url is invalid"
            ) from exc
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or any(ord(char) <= 32 for char in url)
        ):
            raise PointerValidationError(
                f"files[{index}].source_url must be an HTTPS URL"
            )

        sha = file.get("source_sha256")
        if not isinstance(sha, str) or not _FILE_SHA.fullmatch(sha):
            raise PointerValidationError(
                f"files[{index}].source_sha256 must be a lowercase SHA-256 digest"
            )

        size = file.get("size_bytes")
        if type(size) is not int or size <= 0:
            raise PointerValidationError(
                f"files[{index}].size_bytes must be a positive integer"
            )

    weights_subpath = pointer.get("weights_subpath")
    if not isinstance(weights_subpath, str):
        raise PointerValidationError("weights_subpath must be a string")
    expected_subpath = filenames[0] if len(filenames) == 1 else ""
    if weights_subpath != expected_subpath:
        raise PointerValidationError(
            "weights_subpath must name the single file or be empty for directory and solve-only models"
        )
    if "layout" in pointer:
        validate_layout(pointer["layout"], filenames)
    if "interface" in pointer:
        interface = pointer["interface"]
        if not isinstance(interface, str) or not interface.strip():
            raise PointerValidationError("interface must be a non-empty string")
    if "engine_args" in pointer:
        engine_args = pointer["engine_args"]
        if not isinstance(engine_args, list):
            raise PointerValidationError("engine_args must be a list of strings")
        forbidden = {
            "--host",
            "--port",
            "--api-key",
            "--api-key-file",
            "--ssl-key-file",
            "--ssl-cert-file",
            "-m",
            "--model",
        }
        for index, arg in enumerate(engine_args):
            if not isinstance(arg, str) or not arg or "\x00" in arg:
                raise PointerValidationError(
                    f"engine_args[{index}] must be a non-empty string without NUL bytes"
                )
            try:
                arg.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise PointerValidationError(
                    f"engine_args[{index}] must be valid UTF-8"
                ) from exc
            if arg.split("=", 1)[0] in forbidden:
                raise PointerValidationError(
                    f"engine_args[{index}] must not set {arg.split('=', 1)[0]}: "
                    "binding, authentication, TLS, and model selection belong to the engine descriptor"
                )
    if "source_purl" in pointer:
        purl = pointer["source_purl"]
        if not isinstance(purl, str) or not purl.startswith("pkg:"):
            raise PointerValidationError(
                "source_purl must be a string beginning with pkg:"
            )
        if purl.startswith("pkg:huggingface/"):
            package = purl.split("?", 1)[0].split("#", 1)[0]
            if "@" in package and package.rsplit("@", 1)[1] != revision:
                raise PointerValidationError(
                    "source_purl Hugging Face revision must equal source_revision"
                )
    return pointer


def validate_layout(layout: object, filenames: list[str]) -> dict[str, str]:
    """Validate the optional ``layout`` map: declared filename -> relative POSIX subpath.

    Weights are always materialized FLAT in the env (one directory, one hardlink per declared
    filename). ``layout`` only tells an engine adapter how to arrange them for an engine that wants
    a nested tree (e.g. ``tokenizer/tokenizer.json``); materialization never reads it. Each value has
    one or two components, each a safe path component, and no two files (mapped or not) may land on
    the same path or use a file path as a directory.
    """
    if not isinstance(layout, dict):
        raise PointerValidationError(
            "layout must be an object of filename -> relative path"
        )
    declared = set(filenames)
    targets: dict[str, str] = {}
    for filename, subpath in layout.items():
        if filename not in declared:
            raise PointerValidationError(
                f"layout key {filename!r} is not a declared filename"
            )
        if not isinstance(subpath, str) or not subpath:
            raise PointerValidationError(
                f"layout[{filename!r}] must be a non-empty relative path"
            )
        parts = subpath.split("/")
        if subpath.startswith("/") or not 1 <= len(parts) <= 2:
            raise PointerValidationError(
                f"layout[{filename!r}] must be a relative path of one or two components"
            )
        for part in parts:
            validate_path_component(part, f"layout[{filename!r}]")
    placed = {name: layout.get(name, name) for name in filenames}
    directories: set[str] = set()
    for filename, subpath in placed.items():
        key = unicodedata.normalize("NFC", subpath).casefold()
        if key in targets:
            raise PointerValidationError(
                f"layout places {filename!r} and {targets[key]!r} at the same path {subpath!r}"
            )
        targets[key] = filename
        if "/" in key:
            directories.add(key.split("/", 1)[0])
    for directory in directories:
        if directory in targets:
            raise PointerValidationError(
                f"layout uses {targets[directory]!r}'s path as a directory"
            )
    return placed


def load_pointer(path: str) -> dict:
    """Read and validate a ``conda-model.json`` pointer."""
    if os.path.islink(path):
        raise PointerValidationError("pointer must not be a symlink")
    try:
        with open(path, encoding="utf-8") as fh:
            return validate_pointer(json.load(fh))
    except json.JSONDecodeError as exc:
        raise PointerValidationError(f"pointer is not valid JSON: {exc.msg}") from exc
    except UnicodeError as exc:
        raise PointerValidationError(f"pointer is not valid UTF-8: {exc}") from exc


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
    pointer = validate_pointer(pointer)
    files = pointer["files"]
    if not files:
        return ""  # solve/gate-only (onnx, vLLM meta) -- no weights by design
    base = os.path.abspath(pointer_dir)
    sub = pointer["weights_subpath"]
    resolved = os.path.abspath(os.path.join(base, sub)) if sub else base
    try:
        contained = os.path.commonpath((base, resolved)) == base
    except ValueError:
        contained = False
    if not contained:
        raise PointerValidationError("weights_subpath escapes the pointer directory")
    return resolved


def _installed_pointer_dir(pointer_path: str, prefix: str, pointer: dict) -> str:
    """Validate the installed pointer layout before any materialization writes."""
    absolute_path = os.path.abspath(pointer_path)
    if os.path.basename(absolute_path) != "conda-model.json":
        raise PointerValidationError("pointer filename must be conda-model.json")

    lexical_dir = os.path.dirname(absolute_path)
    if os.path.basename(lexical_dir) != pointer["model_id"]:
        raise PointerValidationError(
            "model_id must match the installed model directory"
        )

    real_prefix = os.path.realpath(prefix)
    expected_dir = os.path.join(
        real_prefix, "share", "conda-model", pointer["model_id"]
    )
    pointer_dir = os.path.realpath(lexical_dir)
    if os.path.normcase(pointer_dir) != os.path.normcase(expected_dir):
        raise PointerValidationError(
            "pointer must be directly beneath <prefix>/share/conda-model without symlinked components"
        )
    return pointer_dir


def materialization_complete(pointer: dict, pointer_dir: str) -> bool:
    """Whether every declared file is a verified regular file in ``pointer_dir``."""
    pointer = validate_pointer(pointer)
    return all(
        file_matches(
            os.path.join(pointer_dir, file["filename"]),
            file["source_sha256"],
            file["size_bytes"],
        )
        for file in pointer["files"]
    )


def ownership_receipt_path(pointer_dir: str, filename: str) -> str:
    """Return the runtime-owned receipt path for one materialized file."""
    name_digest = hashlib.sha256(filename.encode()).hexdigest()
    return os.path.join(pointer_dir, f"{OWNERSHIP_RECEIPT_PREFIX}{name_digest}.json")


def _write_ownership_receipt(
    pointer_dir: str, filename: str, sha256: str, size_bytes: int
) -> None:
    """Atomically record a runtime-published file for pointerless cleanup."""
    receipt = ownership_receipt_path(pointer_dir, filename)
    tmp = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=pointer_dir,
            prefix=".receipt-",
            delete=False,
        ) as fh:
            tmp = fh.name
            json.dump(
                {
                    "schema_version": 1,
                    "filename": filename,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                },
                fh,
                sort_keys=True,
            )
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, receipt)
        tmp = ""
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def _publish_cached_file(
    cached: str, out: str, filename: str, sha256: str, size_bytes: int, prefix: str
) -> None:
    """Atomically publish one verified cache file without following destination links.

    The published file is stamped as verified (see ``fetch.file_verified``) so the first run after a
    fetch does not hash it again. The stamp is taken after ``os.replace`` because the rename itself
    moves ctime, and only when the inode, size, and mtime are still the ones that were hashed.
    """
    pointer_dir = os.path.dirname(out)
    staging_dir = tempfile.mkdtemp(prefix=".conda-model-", dir=pointer_dir)
    staged = os.path.join(staging_dir, filename)
    try:
        try:
            os.link(cached, staged)
        except FileNotFoundError:
            raise
        except OSError:
            flags = (
                os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            )
            fd = os.open(cached, flags)
            with os.fdopen(fd, "rb") as source, open(staged, "xb") as target:
                shutil.copyfileobj(source, target)
            os.chmod(staged, 0o644)
        hashed = verified_stat(staged, sha256, size_bytes)
        if hashed is None:
            raise ModelMaterializationError(
                f"cached file for {filename!r} changed during materialization"
            )
        _write_ownership_receipt(pointer_dir, filename, sha256, size_bytes)
        os.replace(staged, out)
        published = os.lstat(out)
        if (
            published.st_dev,
            published.st_ino,
            published.st_size,
            published.st_mtime_ns,
        ) == (hashed.st_dev, hashed.st_ino, hashed.st_size, hashed.st_mtime_ns):
            record_stamp(published, sha256, prefix)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _model_progress(
    on_verify: Callable[[str, int, int], None],
    filename: str,
    offset: int,
    model_bytes: int,
) -> Callable[[int, int], None]:
    """Turn one file's ``(done, total)`` hashing progress into whole-model byte counts."""

    def progress(done: int, _total: int) -> None:
        on_verify(filename, offset + done, model_bytes)

    return progress


def ensure_weights(
    pointer_path: str | None,
    prefix: str | None = None,
    *,
    progress_prefix: str = "conda-model",
    full_verify: bool = False,
    on_verify: Callable[[str, int, int], None] | None = None,
    before_fetch: Callable[[], None] | None = None,
) -> str:
    """Materialize and verify every declared weight file in the environment.

    Returns the resolved absolute weights path only after every declared file verifies. Solve-only
    pointers return ``""``. Pointer and materialization failures raise typed errors for the caller
    to render once. ``progress_prefix`` identifies that caller in fetch progress output.

    Files go through the shared content-addressed cache and are HARDLINKED into the env (``cp``
    fallback across filesystems), so weights live once on disk and the hardlink count is the refcount
    (see gc.py).

    Present files are checked with ``fetch.file_verified``: a matching verification stamp skips the
    hash unless ``full_verify`` is set (the explicit ``fetch`` verbs). ``on_verify(filename, done,
    total)`` reports hashing progress in bytes ACROSS the whole model (files before ``filename``
    count as done), and is called only when a file is really hashed. ``before_fetch()`` runs before
    any download output, so a caller's live status line can get out of the way.
    """
    if not pointer_path:
        raise PointerValidationError("pointer path is required")
    pointer = load_pointer(pointer_path)
    if prefix is None:
        prefix = prefix_from_pointer(pointer_path)
    pointer_dir = _installed_pointer_dir(pointer_path, prefix, pointer)
    model_bytes = sum(file["size_bytes"] for file in pointer["files"])
    offset = 0

    for file in pointer["files"]:
        filename = file["filename"]
        out = os.path.join(pointer_dir, filename)
        sha256 = file["source_sha256"]
        size_bytes = file["size_bytes"]
        progress = (
            None
            if on_verify is None
            else _model_progress(on_verify, filename, offset, model_bytes)
        )
        offset += size_bytes
        if file_verified(
            out, sha256, size_bytes, prefix, full=full_verify, progress=progress
        ):
            continue
        if before_fetch is not None:
            before_fetch()
        if os.path.lexists(out):
            out_stat = os.lstat(out)
            if stat.S_ISLNK(out_stat.st_mode):
                raise ModelMaterializationError(
                    f"refusing symlink destination for {filename!r}"
                )
            if not stat.S_ISREG(out_stat.st_mode):
                raise ModelMaterializationError(
                    f"destination for {filename!r} is not a regular file"
                )

        size_note = f" ({_fmt_size(size_bytes)})"
        print(
            f"{progress_prefix}: fetching {pointer['model_id']} weights — "
            f"{filename}{size_note}",
            file=sys.stderr,
        )
        cached = download_to_cache(
            file["source_url"],
            sha256,
            size_bytes,
            prefix,
            filename,
        )
        for attempt in range(2):
            try:
                _publish_cached_file(cached, out, filename, sha256, size_bytes, prefix)
                break
            except (ModelMaterializationError, OSError) as exc:
                if attempt == 0 and not file_matches(cached, sha256, size_bytes):
                    cached = download_to_cache(
                        file["source_url"],
                        sha256,
                        size_bytes,
                        prefix,
                        filename,
                    )
                    continue
                raise ModelMaterializationError(
                    f"could not publish {pointer['model_id']} file {filename!r}: {exc}"
                ) from exc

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
    try:
        weights = ensure_weights(argv[0])
    except (PointerValidationError, ModelMaterializationError, OSError) as exc:
        print(f"conda-model: {exc}", file=sys.stderr)
        return 1
    print(weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
