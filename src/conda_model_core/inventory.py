from __future__ import annotations

import json
import os
import re
import stat

from .engine_descriptor import serve_entry
from .ensure import _installed_pointer_dir, load_pointer, resolved_weights_path
from .exceptions import PointerValidationError

INVENTORY_VERSION = 1
_GPU_MEM = re.compile(r"(?:[^\s]+::)?__gpu_mem(?=\s|\[|[<>=!~]|$)")
_MATCHSPEC_VERSION = re.compile(
    r"(?:^|,)\s*version\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^,\s]+))(?=\s*(?:,|$))"
)
_INTEGER_FLOOR = re.compile(r"(?:>=|==)\s*([0-9]+)")


def _normalize_prefix_path(path: str) -> str:
    return os.path.normcase(
        os.path.normpath(path.replace("\\", os.sep).replace("/", os.sep))
    )


def _package_records(prefix: str) -> tuple[dict[str, dict], dict[str, dict]]:
    metadata = os.path.join(prefix, "conda-meta")
    try:
        names = os.listdir(metadata)
    except FileNotFoundError:
        return {}, {}
    by_name: dict[str, dict] = {}
    by_file: dict[str, dict] = {}
    for name in sorted(names):
        if not name.endswith(".json"):
            continue
        path = os.path.join(metadata, name)
        try:
            with open(path, encoding="utf-8") as fh:
                record = json.load(fh)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise PointerValidationError(
                f"invalid installed package record at {path}"
            ) from exc
        if not isinstance(record, dict):
            raise PointerValidationError(
                f"installed package record must be an object: {path}"
            )
        for field in ("files", "constrains"):
            values = record.get(field, [])
            if not isinstance(values, list) or any(
                not isinstance(value, str) for value in values
            ):
                raise PointerValidationError(
                    f"installed package record {field} must be a list of strings: {path}"
                )
        if "name" in record:
            if not isinstance(record["name"], str):
                raise PointerValidationError(
                    f"installed package record name must be a string: {path}"
                )
            by_name[record["name"]] = record
        for filename in record.get("files", []):
            by_file[_normalize_prefix_path(filename)] = record
    return by_name, by_file


def _gpu_mem_floor(*records: dict | None) -> int | None:
    floors: list[int] = []
    for record in records:
        if record is None:
            continue
        for spec in record.get("constrains", []):
            spec = spec.strip()
            match = _GPU_MEM.match(spec)
            if match is None:
                continue
            version = spec[match.end() :].strip()
            if version.startswith("["):
                if not version.endswith("]"):
                    continue
                match = _MATCHSPEC_VERSION.search(version[1:-1])
                if match is None:
                    continue
                version = next(value for value in match.groups() if value is not None)
            else:
                version = re.sub(r"([<>=!~]+)\s+", r"\1", version)
                version = re.sub(r"\s*,\s*", ",", version)
                version = version.split()[0] if version else ""
            if "|" in version:
                continue
            for term in version.split(","):
                bound = _INTEGER_FLOOR.fullmatch(term.strip())
                if bound is not None:
                    floors.append(int(bound[1]))
    return max(floors, default=None)


def _size_matches(path: str, size_bytes: int) -> bool:
    try:
        entry = os.lstat(path)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(entry.st_mode) and entry.st_size == size_bytes


def inventory(prefix: str) -> dict:
    prefix = os.path.abspath(prefix)
    base = os.path.join(prefix, "share", "conda-model")
    try:
        with os.scandir(base) as entries:
            pointer_paths = [
                os.path.join(entry.path, "conda-model.json")
                for entry in entries
                if entry.name.casefold() != "engines"
                and entry.is_dir()
                and os.path.lexists(os.path.join(entry.path, "conda-model.json"))
            ]
    except FileNotFoundError:
        return {"inventory_version": INVENTORY_VERSION, "models": []}
    if not pointer_paths:
        return {"inventory_version": INVENTORY_VERSION, "models": []}
    by_name, by_file = _package_records(prefix)
    models: list[dict] = []
    for pointer_path in sorted(pointer_paths):
        pointer = load_pointer(pointer_path)
        pointer_dir = _installed_pointer_dir(pointer_path, prefix, pointer)
        model_record = by_file.get(
            _normalize_prefix_path(os.path.relpath(pointer_path, prefix))
        )
        engine_record = by_name.get(pointer["engine"])
        entry = serve_entry(prefix, dict(pointer, _pointer_path=pointer_path))
        models.append(
            {
                "model_id": pointer["model_id"],
                "format": pointer["format"],
                "quant": pointer["quant"],
                "engine": pointer["engine"],
                "task": pointer["task"],
                "interface": pointer.get("interface"),
                "license": pointer["license"],
                "weights_path": resolved_weights_path(pointer, pointer_dir),
                "weights_present": all(
                    _size_matches(
                        os.path.join(pointer_dir, file["filename"]), file["size_bytes"]
                    )
                    for file in pointer["files"]
                ),
                "size_bytes": sum(file["size_bytes"] for file in pointer["files"]),
                "engine_args": pointer.get("engine_args", []),
                "serve": (
                    {"protocol": entry["protocol"], "endpoint": entry["endpoint"]}
                    if entry is not None
                    else None
                ),
                "gpu_mem_floor": _gpu_mem_floor(model_record, engine_record),
            }
        )
    return {
        "inventory_version": INVENTORY_VERSION,
        "models": sorted(models, key=lambda model: model["model_id"]),
    }
