"""Decisions on llama.cpp: a temporary ``llama-server`` and its ``/v1/systemone`` endpoint.

llama.cpp ships no one-shot decision CLI. A decision is answered by ``llama-server`` (llama.cpp
0.6.0 and later), so ``cm decide`` / ``conda model decide`` on a GGUF decision model start one on a
free loopback port, wait for ``/health``, POST one request, and always stop it again. ``cm serve``
runs the same server in the foreground. Nothing here reimplements inference. Failures raise the
same typed ``Decision*Error``s as the other decision paths; the status line is drawn by the caller
(``dispatch._run_llamacpp_decision``).

Model launch flags come from the pointer's ``engine_args``. The GGUF header is read only to guard
against non-decision weights, a context above the trained limit, or an incomplete whole-prompt
batch for Laya/Clef. ``recommended_decision_args`` supplies authoring defaults, never launch flags.
User flags after ``--`` come last and win.

conda-FREE and stdlib-only, like the rest of the runtime.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import IO, BinaryIO, NamedTuple

from .exceptions import (
    DecisionEngineArgsError,
    DecisionEngineError,
    DecisionRequestError,
    DecisionResponseError,
)

ENDPOINT = "/v1/systemone"
# A GGUF decision model loads in seconds; a 4B model on a slow CPU disk can take minutes.
SERVER_BOOT_TIMEOUT = 300.0
# One request evaluates every question; long states on CPU are slow but bounded.
REQUEST_TIMEOUT = 900.0
MAX_CONTEXT = 8192
# Decision types whose whole prompt must fit in one micro-batch (server-decision.cpp, README).
WHOLE_PROMPT_TYPES = frozenset({"laya", "clef"})
_STDERR_TAIL_LINES = 20

_DECISION_ARG_ALIASES = {
    "-c": "--ctx-size",
    "-b": "--batch-size",
    "-ub": "--ubatch-size",
    "-t": "--threads",
    "-tb": "--threads-batch",
    "-ngl": "--gpu-layers",
    "--n-gpu-layers": "--gpu-layers",
}
_DECISION_GUARDED_OPTIONS = frozenset({"--ctx-size", "--batch-size", "--ubatch-size"})
_DECISION_VALUE_OPTIONS = _DECISION_GUARDED_OPTIONS | frozenset(
    {"--threads", "--threads-batch", "--gpu-layers"}
)
_DECISION_SWITCH_OPTIONS = frozenset({"--offline"})

# GGUF value types -> struct format (gguf.md); 8 is a string and 9 an array.
_GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9

# The server is always on loopback: never route to it through HTTP_PROXY/HTTPS_PROXY, which would
# break startup whenever NO_PROXY lacks a 127.0.0.1 entry.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class DecisionModelInfo(NamedTuple):
    """What the runtime needs from a GGUF header to serve decisions."""

    architecture: str
    decision_type: str | None
    context_length: int | None


class _GgufFormatError(Exception):
    """Internal: the header is truncated or malformed (re-raised as ``DecisionEngineError``)."""


def _read(fh: BinaryIO, fmt: str):
    size = struct.calcsize(fmt)
    data = fh.read(size)
    if len(data) != size:
        raise _GgufFormatError("truncated header")
    return struct.unpack(fmt, data)[0]


def _read_string(fh: BinaryIO) -> str:
    length = _read(fh, "<Q")
    data = fh.read(length)
    if len(data) != length:
        raise _GgufFormatError("truncated string")
    return data.decode("utf-8", "replace")


def _read_value(fh: BinaryIO, value_type: int):
    if value_type == _GGUF_STRING:
        return _read_string(fh)
    if value_type == _GGUF_ARRAY:
        item_type = _read(fh, "<I")
        count = _read(fh, "<Q")
        if item_type in _GGUF_SCALARS:
            fh.seek(struct.calcsize(_GGUF_SCALARS[item_type]) * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _read_value(fh, item_type)
        return None
    if value_type not in _GGUF_SCALARS:
        raise _GgufFormatError(f"unknown value type {value_type}")
    return _read(fh, _GGUF_SCALARS[value_type])


def read_decision_header(fh: BinaryIO) -> DecisionModelInfo:
    try:
        if fh.read(4) != b"GGUF":
            raise DecisionEngineError("not a GGUF file")
        version = _read(fh, "<I")
        if version not in (2, 3):
            raise _GgufFormatError("unsupported GGUF version")
        _read(fh, "<Q")
        kv_count = _read(fh, "<Q")
        values: dict[str, object] = {}
        architecture = ""
        for _ in range(kv_count):
            key = _read_string(fh)
            if key.startswith("tokenizer."):
                break
            value = _read_value(fh, _read(fh, "<I"))
            if key == "general.architecture" and isinstance(value, str):
                architecture = value
            values[key] = value
    except _GgufFormatError as exc:
        raise DecisionEngineError(f"not a valid GGUF file ({exc})") from exc
    decision_type = values.get(f"{architecture}.decision.type")
    context_length = values.get(f"{architecture}.context_length")
    return DecisionModelInfo(
        architecture,
        decision_type if isinstance(decision_type, str) and decision_type else None,
        context_length if type(context_length) is int and context_length > 0 else None,
    )


def read_decision_info(path: str) -> DecisionModelInfo:
    try:
        with open(path, "rb") as fh:
            return read_decision_header(fh)
    except OSError as exc:
        raise DecisionEngineError(f"could not read the model file {path}") from exc
    except DecisionEngineError as exc:
        raise DecisionEngineError(f"{path} is {exc}") from exc


def recommended_decision_args(info: DecisionModelInfo) -> list[str]:
    if info.decision_type is None:
        raise DecisionEngineError(
            "not a decision model: its GGUF header declares no "
            f"'{info.architecture or '<architecture>'}.decision.type'"
        )
    context = min(info.context_length or MAX_CONTEXT, MAX_CONTEXT)
    args = ["--ctx-size", str(context)]
    if info.decision_type in WHOLE_PROMPT_TYPES:
        args += ["--batch-size", str(context), "--ubatch-size", str(context)]
    return args


def _decision_option(arg: str) -> tuple[str, str | None]:
    name, separator, value = arg.partition("=")
    if name.startswith("--"):
        name = name.replace("_", "-")
    return _DECISION_ARG_ALIASES.get(name, name), value if separator else None


def _valid_decision_option_value(option: str, value: str) -> bool:
    if option == "--gpu-layers" and value in {"auto", "all"}:
        return True
    if len(value) > 10 or not value.isascii() or not value.isdecimal():
        return False
    number = int(value)
    return number <= 2_147_483_647 and (number > 0 or option == "--gpu-layers")


def validate_decision_descriptor_args(args: list[str]) -> str | None:
    index = 0
    while index < len(args):
        option, value = _decision_option(args[index])
        if option in _DECISION_SWITCH_OPTIONS and value is None:
            index += 1
            continue
        if option in _DECISION_VALUE_OPTIONS - _DECISION_GUARDED_OPTIONS:
            if (
                value is None
                and index + 1 < len(args)
                and _valid_decision_option_value(option, args[index + 1])
            ):
                index += 2
                continue
        if args[index] in {"--host", "--port"} and value is None:
            placeholder = "${HOST}" if args[index] == "--host" else "${PORT}"
            if args[index + 1 : index + 2] == [placeholder]:
                index += 2
                continue
        return args[index]
    return None


def _decision_pointer_options(engine_args: list[str]) -> dict[str, list[str]]:
    options: dict[str, list[str]] = {}
    index = 0
    while index < len(engine_args):
        option, value = _decision_option(engine_args[index])
        if option in _DECISION_SWITCH_OPTIONS and value is None:
            index += 1
            continue
        if option not in _DECISION_VALUE_OPTIONS:
            raise DecisionEngineArgsError(
                f"engine_args contains unsupported llama-server option {engine_args[index]!r}; "
                "pass deliberate overrides after --",
                field=option,
            )
        if value is not None:
            raise DecisionEngineArgsError(
                f"engine_args {option} must use a separate value", field=option
            )
        if index + 1 >= len(engine_args):
            raise DecisionEngineArgsError(
                f"engine_args {option} requires a value", field=option
            )
        value = engine_args[index + 1]
        index += 1
        if not _valid_decision_option_value(option, value):
            raise DecisionEngineArgsError(
                f"engine_args {option} has an invalid value", field=option
            )
        options.setdefault(option, []).append(value)
        index += 1
    return options


def _positive_arg(options: dict[str, list[str]], flag: str) -> int:
    values = options.get(flag, [])
    if not values:
        raise DecisionEngineArgsError(f"engine_args must contain {flag} N", field=flag)
    if len(values) != 1:
        raise DecisionEngineArgsError(
            f"engine_args must contain {flag} exactly once", field=flag
        )
    return int(values[0])


def check_decision_engine_args(weights: str, engine_args: list[str]) -> None:
    info = read_decision_info(weights)
    if info.decision_type is None:
        raise DecisionEngineError(
            f"{os.path.basename(weights)} is not a decision model: its GGUF header declares no "
            f"'{info.architecture or '<architecture>'}.decision.type'"
        )
    if info.context_length is None:
        raise DecisionEngineArgsError(
            "cannot validate engine_args: the GGUF header declares no valid context length",
            field="--ctx-size",
        )
    options = _decision_pointer_options(engine_args)
    context = _positive_arg(options, "--ctx-size")
    if context > info.context_length:
        raise DecisionEngineArgsError(
            f"engine_args --ctx-size {context} exceeds the GGUF header context {info.context_length}",
            field="--ctx-size",
        )
    for flag in ("--batch-size", "--ubatch-size"):
        if flag not in options and info.decision_type not in WHOLE_PROMPT_TYPES:
            continue
        batch = _positive_arg(options, flag)
        if info.decision_type in WHOLE_PROMPT_TYPES and batch != context:
            raise DecisionEngineArgsError(
                f"engine_args {flag} must equal --ctx-size {context} for {info.decision_type} decision models",
                field=flag,
            )


def free_port() -> int:
    """A free loopback port (closed before llama-server binds it; a small, local race)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _tail(log: IO[bytes]) -> str:
    log.flush()
    log.seek(0)
    lines = log.read().decode("utf-8", "replace").splitlines()
    return "\n".join(lines[-_STDERR_TAIL_LINES:])


def _server_message(body: bytes) -> str:
    """The ``error.message`` of a llama-server error body, else the raw body."""
    text = body.decode("utf-8", "replace").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        message = parsed["error"].get("message")
        if isinstance(message, str) and message:
            return message
    return text


class TransientServer:
    """``llama-server`` on a private loopback port, owned from start to stop by one ``with`` block.

    The server's own log goes to a temporary file (or straight to stderr with ``verbose``), so a
    decision prints only its answer; a failure quotes the log's tail. ``__exit__`` always stops the
    process, including on Ctrl-C.
    """

    def __init__(
        self,
        server: str,
        weights: str,
        extra: list[str] | None = None,
        *,
        verbose: bool = False,
        boot_timeout: float = SERVER_BOOT_TIMEOUT,
    ) -> None:
        self.server = server
        self.weights = weights
        self.extra = list(extra or [])
        self.verbose = verbose
        self.boot_timeout = boot_timeout
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None
        self._log: IO[bytes] | None = None

    def argv(self) -> list[str]:
        return [
            self.server,
            "-m",
            self.weights,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            *self.extra,
        ]

    def __enter__(self) -> TransientServer:
        argv = self.argv()
        self._log = None if self.verbose else tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                # Verbose: both streams to our stderr (fd 2); stdout carries only the answer.
                stdout=self._log if self._log else 2,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            self._close_log()
            raise DecisionEngineError(f"could not start llama-server: {exc}") from exc
        healthy = False
        try:
            self._wait_healthy()
            healthy = True
        finally:
            # A failed or interrupted start: stop the server before the error propagates
            # (``__exit__`` does not run when ``__enter__`` raises).
            if not healthy:
                self.stop()
                self._close_log()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
        self._close_log()

    def log_tail(self) -> str:
        return _tail(self._log) if self._log else ""

    def _failure(self, message: str) -> DecisionEngineError:
        tail = self.log_tail()
        return DecisionEngineError(
            f"{message}\n--- llama-server log (last lines) ---\n{tail}"
            if tail
            else message
        )

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + self.boot_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise self._failure(
                    f"llama-server exited while loading {os.path.basename(self.weights)} "
                    f"(exit status {self.proc.returncode})"
                )
            try:
                with _LOCAL_OPENER.open(f"{self.base}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError as exc:
                exc.close()  # 503 while the model loads
            except (urllib.error.URLError, OSError):
                pass  # not listening yet
            time.sleep(0.25)
        raise self._failure(
            f"llama-server did not become ready within {self.boot_timeout:.0f}s"
        )

    def decide(self, body: dict) -> dict:
        """POST one systemone request; return the parsed response.

        400 -> ``DecisionRequestError`` (the server's own message), 501 -> ``DecisionEngineError``
        (not a decision model), any other failure -> ``DecisionEngineError`` with the log tail.
        """
        request = urllib.request.Request(
            f"{self.base}{ENDPOINT}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _LOCAL_OPENER.open(request, timeout=REQUEST_TIMEOUT) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                message = _server_message(exc.read())
            if exc.code == 400:
                raise DecisionRequestError(message) from exc
            if exc.code == 501:
                raise DecisionEngineError(
                    f"{os.path.basename(self.weights)} is not a decision model ({message})"
                ) from exc
            raise self._failure(
                f"llama-server could not answer (HTTP {exc.code}): {message}. "
                "Native llama-server flags (e.g. --ubatch-size) go after --."
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise self._failure(f"llama-server stopped answering: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DecisionResponseError(
                f"llama-server returned invalid JSON ({exc.msg})"
            ) from exc

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def _close_log(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None
