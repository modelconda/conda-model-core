"""Decisions on llama.cpp: a temporary ``llama-server`` and its ``/v1/systemone`` endpoint.

llama.cpp ships no one-shot decision CLI. A decision is answered by ``llama-server`` (llama.cpp
0.6.0 and later), so ``cm decide`` / ``conda model decide`` on a GGUF decision model start one on a
free loopback port, wait for ``/health``, POST one request, and always stop it again. ``cm serve``
runs the same server in the foreground. Nothing here reimplements inference. Failures raise the
same typed ``Decision*Error``s as the Laya adapter path; the status line is drawn by the caller
(``dispatch._run_llamacpp_decision``).

Two server settings depend on the model, and both are read from the GGUF header rather than the
pointer, so a new GGUF decision model needs no runtime change:

- ``<arch>.decision.type``: its absence means the file is not a decision model (llama-server would
  answer 501), which is reported before anything starts.
- For the ``laya`` type (Laya, Julia-1), llama-server evaluates the whole prompt in one micro-batch,
  so ``--batch-size``/``--ubatch-size`` are raised to the context size. Decoder types (``kev``,
  ``lev``) keep the defaults: a context-sized micro-batch would need a compute buffer of tens of GB.

The context is capped at ``MAX_CONTEXT`` tokens: kev/lev declare 262144, and a full-size KV cache
would cost gigabytes for a single request. User flags after ``--`` come last and win.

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

from .exceptions import DecisionEngineError, DecisionRequestError, DecisionResponseError

ENDPOINT = "/v1/systemone"
# A GGUF decision model loads in seconds; a 4B model on a slow CPU disk can take minutes.
SERVER_BOOT_TIMEOUT = 300.0
# One request evaluates every question; long states on CPU are slow but bounded.
REQUEST_TIMEOUT = 900.0
MAX_CONTEXT = 8192
# Decision types whose whole prompt must fit in one micro-batch (server-decision.cpp, README).
WHOLE_PROMPT_TYPES = frozenset({"laya", "clef"})
_STDERR_TAIL_LINES = 20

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


def read_decision_info(path: str) -> DecisionModelInfo:
    """Read the architecture, decision type and training context from a GGUF file's header.

    Stops at the first tokenizer key: the decision keys precede the vocabulary arrays, so a header
    read never walks a 250k-entry token list. Raises ``DecisionEngineError`` for an unreadable or
    malformed file.
    """
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                raise DecisionEngineError(f"{path} is not a GGUF file")
            _read(fh, "<I")  # version
            _read(fh, "<Q")  # tensor count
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
    except OSError as exc:
        raise DecisionEngineError(
            f"could not read the model file {path}: {exc}"
        ) from exc
    except _GgufFormatError as exc:
        raise DecisionEngineError(f"{path} is not a valid GGUF file ({exc})") from exc
    decision_type = values.get(f"{architecture}.decision.type")
    context_length = values.get(f"{architecture}.context_length")
    return DecisionModelInfo(
        architecture,
        decision_type if isinstance(decision_type, str) else None,
        context_length
        if isinstance(context_length, int) and context_length > 0
        else None,
    )


def decision_server_args(weights: str) -> list[str]:
    """The model-dependent llama-server flags for a GGUF decision model.

    Raises ``DecisionEngineError`` if the file is not a decision model.
    """
    info = read_decision_info(weights)
    if info.decision_type is None:
        raise DecisionEngineError(
            f"{os.path.basename(weights)} is not a decision model: its GGUF header declares no "
            f"'{info.architecture or '<architecture>'}.decision.type'"
        )
    context = min(info.context_length or MAX_CONTEXT, MAX_CONTEXT)
    args = ["--ctx-size", str(context)]
    if info.decision_type in WHOLE_PROMPT_TYPES:
        args += ["--batch-size", str(context), "--ubatch-size", str(context)]
    return args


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
            *decision_server_args(self.weights),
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
