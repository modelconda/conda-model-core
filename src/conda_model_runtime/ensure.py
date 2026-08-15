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
import re
import shutil
import sys
import tempfile
import unicodedata
from urllib.parse import urlsplit

from .fetch import _fmt_size, download_to_cache

POINTER_SCHEMA_VERSION = 2
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_FILE_SHA = re.compile(r"[0-9a-f]{64}")


class PointerValidationError(ValueError):
    """The pointer does not satisfy the supported on-disk contract."""


def validate_path_component(value: object, field: str) -> str:
    """Return one safe relative path component or raise ``PointerValidationError``."""
    if not isinstance(value, str) or not value:
        raise PointerValidationError(f"{field} must be a non-empty string")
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
    return pointer


def load_pointer(path: str) -> dict:
    """Read and validate a ``conda-model.json`` pointer."""
    if os.path.islink(path):
        raise PointerValidationError("pointer must not be a symlink")
    with open(path, encoding="utf-8") as fh:
        return validate_pointer(json.load(fh))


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

    pointer_dir = os.path.realpath(lexical_dir)
    model_root = os.path.realpath(os.path.join(prefix, "share", "conda-model"))
    try:
        contained = os.path.commonpath((model_root, pointer_dir)) == model_root
    except ValueError:
        contained = False
    if not contained or os.path.dirname(pointer_dir) != model_root:
        raise PointerValidationError(
            "pointer must be directly beneath <prefix>/share/conda-model"
        )
    return pointer_dir


def ensure_weights(pointer_path: str | None, prefix: str | None = None) -> str:
    """Materialize the pointer's declared weights into the env (idempotent, best-effort, check-first).

    Returns the resolved absolute weights path (file for single-file, dir for multi-file, ``""`` for
    solve/gate-only). Never raises: a missing/broken pointer or a network failure returns the best
    path it can and lets the caller's own weights-present check report the gap.

    Files go through the shared content-addressed cache and are HARDLINKED into the env (``cp``
    fallback across filesystems), so weights live once on disk and the hardlink count is the refcount
    (see gc.py).
    """
    if not pointer_path or not os.path.isfile(pointer_path):
        return ""
    try:
        pointer = load_pointer(pointer_path)
        if prefix is None:
            prefix = prefix_from_pointer(pointer_path)
        pointer_dir = _installed_pointer_dir(pointer_path, prefix, pointer)
    except (OSError, ValueError) as exc:
        print(f"conda-model: invalid pointer {pointer_path}: {exc}", file=sys.stderr)
        return ""

    for f in pointer["files"]:
        filename = f["filename"]
        url = f["source_url"]
        out = os.path.join(pointer_dir, filename)
        if os.path.islink(out):
            print(
                f"conda-model: refusing symlink destination {out}",
                file=sys.stderr,
            )
            return ""
        if os.path.exists(out):
            continue  # CHECK-FIRST: already materialized (prior run, or a native PM fetch) -> no-op

        sha = f["source_sha256"]
        size = f["size_bytes"]
        mid = pointer["model_id"]
        size_note = f" ({_fmt_size(size)})" if size else ""
        print(
            f"conda-model: fetching {mid} weights — {filename}{size_note}",
            file=sys.stderr,
        )
        os.makedirs(pointer_dir, exist_ok=True)
        cached = download_to_cache(url, sha, size, prefix, filename)
        if cached:
            try:
                os.link(cached, out)  # hardlink: no extra disk, refcount via st_nlink
            except OSError:
                tmp = ""
                try:
                    with (
                        open(cached, "rb") as source,
                        tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=pointer_dir,
                            prefix=f".{filename}.",
                            suffix=".partial",
                            delete=False,
                        ) as target,
                    ):
                        tmp = target.name
                        shutil.copyfileobj(source, target)
                    os.replace(tmp, out)
                finally:
                    if tmp:
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass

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
