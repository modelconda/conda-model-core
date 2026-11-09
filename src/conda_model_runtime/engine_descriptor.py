from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from .ensure import validate_path_component
from .exceptions import EngineDescriptorError, PointerValidationError

ENGINE_DESCRIPTOR_SCHEMA_VERSION = 1
DESCRIPTOR_FILENAME = "conda-model-engine.json"
PLACEHOLDERS = frozenset({"PYTHON", "PREFIX", "WEIGHTS", "HOST", "PORT"})
_PLACEHOLDER = re.compile(r"\$\{([^}]*)\}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise EngineDescriptorError(
            f"{field} must be a non-empty string without NUL bytes"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise EngineDescriptorError(f"{field} must be valid UTF-8") from exc
    return value


def _component(value: object, field: str) -> str:
    _string(value, field)
    try:
        return validate_path_component(value, field)
    except PointerValidationError as exc:
        raise EngineDescriptorError(str(exc)) from exc


def _template(value: object, field: str, *, argument: bool = False) -> str:
    if argument:
        if not isinstance(value, str) or "\x00" in value:
            raise EngineDescriptorError(f"{field} must be a string without NUL bytes")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise EngineDescriptorError(f"{field} must be valid UTF-8") from exc
        text = value
    else:
        text = _string(value, field)
    for match in _PLACEHOLDER.finditer(text):
        if match[1] not in PLACEHOLDERS:
            raise EngineDescriptorError(
                f"{field} has an unsupported placeholder {match[0]}"
            )
    if "${" in _PLACEHOLDER.sub("", text):
        raise EngineDescriptorError(f"{field} has an unterminated placeholder")
    return text


def validate_descriptor(value: object) -> dict:
    if not isinstance(value, dict):
        raise EngineDescriptorError("descriptor must be a JSON object")
    if type(value.get("schema_version")) is not int:
        raise EngineDescriptorError("schema_version must be an integer")
    if value["schema_version"] != ENGINE_DESCRIPTOR_SCHEMA_VERSION:
        raise EngineDescriptorError(
            f"unsupported schema_version {value['schema_version']!r}"
        )
    _component(value.get("engine"), "engine")
    _string(value.get("runtime"), "runtime")
    if "module" in value:
        module = _string(value["module"], "module")
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", module
        ):
            raise EngineDescriptorError("module must be a dotted Python module name")
    run_modes = {
        "text-generation": {"python", "llama-cli", "mlx-generate", "vllm-generate"},
        "decision": {"python", "systemone-server"},
        "text-to-image": {"python"},
        "speech-to-text": {"whisper-cli"},
        "image-text-to-text": {"llama-mtmd"},
    }
    for field, allowed in (
        ("run", run_modes),
        ("chat", {"text-generation": {"llama-cli", "mlx-chat"}}),
    ):
        if field not in value:
            continue
        modes = value[field]
        if not isinstance(modes, dict):
            raise EngineDescriptorError(f"{field} must be an object of task -> mode")
        for task, mode in modes.items():
            _string(task, f"{field} task")
            if not isinstance(mode, str) or mode not in allowed.get(task, set()):
                raise EngineDescriptorError(f"unsupported {field} mode for {task}")
            if mode == "python" and "module" not in value:
                raise EngineDescriptorError("python run mode requires module")
    serve = value.get("serve")
    if not isinstance(serve, dict):
        raise EngineDescriptorError("serve must be an object of task -> serve entry")
    for task, entry in serve.items():
        _string(task, "serve task")
        field = f"serve[{task!r}]"
        if not isinstance(entry, dict):
            raise EngineDescriptorError(f"{field} must be an object")
        binary = _template(entry.get("binary"), f"{field}.binary")
        if binary != "${PYTHON}":
            if "${" in binary:
                raise EngineDescriptorError(
                    f"{field}.binary must be an executable name or ${{PYTHON}}"
                )
            _component(binary, f"{field}.binary")
        args = entry.get("args")
        if not isinstance(args, list):
            raise EngineDescriptorError(f"{field}.args must be a list of strings")
        for index, arg in enumerate(args):
            _template(arg, f"{field}.args[{index}]", argument=True)
        _string(entry.get("protocol"), f"{field}.protocol")
        endpoint = _string(entry.get("endpoint"), f"{field}.endpoint")
        if not endpoint.startswith("/"):
            raise EngineDescriptorError(f"{field}.endpoint must start with /")
        if "extra_args" in entry and type(entry["extra_args"]) is not bool:
            raise EngineDescriptorError(f"{field}.extra_args must be a boolean")
        if "auth" in entry:
            auth = entry["auth"]
            if not isinstance(auth, dict) or ("flag" in auth) == ("env" in auth):
                raise EngineDescriptorError(
                    f"{field}.auth must contain exactly one of flag or env"
                )
            if "flag" in auth:
                _string(auth["flag"], f"{field}.auth.flag")
            else:
                name = _string(auth["env"], f"{field}.auth.env")
                if not _ENV_NAME.fullmatch(name):
                    raise EngineDescriptorError(
                        f"{field}.auth.env must be an environment variable name"
                    )
    return value


def _check_path(path: Path, root: Path) -> os.stat_result:
    relative = path.relative_to(root)
    parents = [root]
    for component in relative.parts[:-1]:
        parents.append(parents[-1] / component)
    for parent in parents:
        info = parent.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise EngineDescriptorError(
                f"descriptor parent must not be a symlink: {parent}"
            )
        if not stat.S_ISDIR(info.st_mode):
            raise EngineDescriptorError(
                f"descriptor parent must be a directory: {parent}"
            )
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise EngineDescriptorError("descriptor must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise EngineDescriptorError("descriptor must be a regular file")
    return info


def load_descriptor(prefix: str, engine: str) -> dict:
    try:
        _component(engine, "engine")
    except EngineDescriptorError as exc:
        raise EngineDescriptorError(
            f"invalid engine descriptor path: {exc}. Reinstall the engine package.",
            engine=engine if isinstance(engine, str) else None,
        ) from exc
    root = Path(os.path.realpath(prefix))
    path = (
        root / "share" / "conda-model" / "engines" / engine / DESCRIPTOR_FILENAME
    ).absolute()
    hint = f"Reinstall {engine} in {prefix}."
    try:
        info = _check_path(path, root)
        with path.open(encoding="utf-8") as fh:
            opened = os.fstat(fh.fileno())
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise EngineDescriptorError("descriptor changed while opening it")
            current = _check_path(path, root)
            if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise EngineDescriptorError("descriptor changed while opening it")
            descriptor = validate_descriptor(json.load(fh))
        if descriptor["engine"] != engine:
            raise EngineDescriptorError(
                f"descriptor engine {descriptor['engine']!r} does not match {engine!r}"
            )
        return descriptor
    except FileNotFoundError as exc:
        raise EngineDescriptorError(
            f"engine descriptor not found at {path}. {hint}", engine=engine
        ) from exc
    except EngineDescriptorError as exc:
        compatibility_hint = (
            " Upgrade the conda-model runtime in the frontend environment if this "
            "descriptor was produced by a newer engine."
        )
        raise EngineDescriptorError(
            f"invalid engine descriptor at {path}: {exc}. {hint}{compatibility_hint}",
            engine=engine,
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EngineDescriptorError(
            f"could not read a valid engine descriptor at {path}. {hint}", engine=engine
        ) from exc


def _serve_entry_for_descriptor(
    prefix: str, pointer: dict, descriptor: dict
) -> dict | None:
    engine = pointer.get("engine", "")
    task = pointer.get("task", "text-generation")
    entry = descriptor["serve"].get(task)
    if entry is None or task != "decision":
        return entry
    mode = descriptor.get("run", {}).get(task)
    if mode not in {"systemone-server", "python"}:
        raise EngineDescriptorError(
            f"the {engine} engine descriptor lacks decision run metadata required "
            f"to serve safely. Upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=pointer.get("_pointer_path"),
        )
    if mode == "python" and (
        entry["binary"] != "${PYTHON}"
        or entry["args"][:6]
        != ["-I", "-m", descriptor["module"], "serve", "${PREFIX}", "${WEIGHTS}"]
    ):
        raise EngineDescriptorError(
            f"the {engine} engine descriptor's decision serve command is incompatible "
            f"with its Python adapter. Reinstall or upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=pointer.get("_pointer_path"),
        )
    if mode == "systemone-server" and (
        entry["binary"] != "llama-server" or entry["args"][:2] != ["-m", "${WEIGHTS}"]
    ):
        raise EngineDescriptorError(
            f"the {engine} engine descriptor's decision serve command is incompatible "
            f"with its llama-server mode. Reinstall or upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=pointer.get("_pointer_path"),
        )
    args = entry["args"]
    if mode == "systemone-server" and (
        args.count("-m") != 1
        or sum(arg.count("${WEIGHTS}") for arg in args) != 1
        or any(arg.split("=", 1)[0] in {"-m", "--model"} for arg in args[2:])
    ):
        raise EngineDescriptorError(
            f"the {engine} engine descriptor's decision serve command is incompatible "
            f"with the guarded model. Reinstall or upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=pointer.get("_pointer_path"),
        )
    if any(
        args.count(flag) != 1
        or sum(arg.count(placeholder) for arg in args) != 1
        or args[args.index(flag) + 1 : args.index(flag) + 2] != [placeholder]
        or any(arg.startswith(flag + "=") for arg in args)
        for flag, placeholder in (("--host", "${HOST}"), ("--port", "${PORT}"))
    ):
        raise EngineDescriptorError(
            f"the {engine} engine descriptor's decision serve command is incompatible "
            f"with the requested host and port. Reinstall or upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=pointer.get("_pointer_path"),
        )
    if mode == "systemone-server":
        from .llama_server import validate_decision_descriptor_args

        auth = entry.get("auth")
        if auth is not None and auth.get("flag") != "--api-key":
            raise EngineDescriptorError(
                f"the {engine} engine descriptor's decision authentication is incompatible "
                f"with llama-server mode. Reinstall or upgrade {engine} in {prefix}.",
                engine=engine,
                pointer_path=pointer.get("_pointer_path"),
            )
        if validate_decision_descriptor_args(args[2:]) is not None:
            raise EngineDescriptorError(
                f"the {engine} engine descriptor's decision serve command is incompatible "
                f"with guarded llama-server options. Reinstall or upgrade {engine} in {prefix}.",
                engine=engine,
                pointer_path=pointer.get("_pointer_path"),
            )
    return entry


def serve_entry(prefix: str, pointer: dict) -> dict | None:
    engine = pointer.get("engine", "")
    try:
        descriptor = load_descriptor(prefix, engine)
    except EngineDescriptorError as exc:
        if not pointer.get("_pointer_path"):
            raise
        raise EngineDescriptorError(
            str(exc), engine=engine, pointer_path=pointer["_pointer_path"]
        ) from exc
    return _serve_entry_for_descriptor(prefix, pointer, descriptor)


def check_serve_auth(pointer: dict, entry: dict, api_key: str | None) -> None:
    if api_key is None or "auth" in entry:
        return
    engine = pointer["engine"]
    message = f"--api-key is not supported by {engine} (the engine descriptor declares no auth)."
    raise EngineDescriptorError(
        message, engine=engine, pointer_path=pointer.get("_pointer_path")
    )


def has_serve_path(prefix: str, pointer: dict) -> bool:
    return serve_entry(prefix, pointer) is not None
