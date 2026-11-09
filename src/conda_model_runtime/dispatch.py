"""Engine -> argv hand-off: the single source of truth for run/chat/serve dispatch.

Both the conda plugin (``conda model run|chat|serve``) and the manager-neutral CLI (``cm
run|chat|serve``) resolve a model NAME to a ``conda-model.json`` pointer, materialize its weights
lazily, and then hand off to the ENGINE'S OWN binary. That last step -- pick the binary for the
pointer's engine/task, build its argv, forward the user's post-``--`` flags, and (for llama-cli)
strip the interactive banner -- is what lives here, so it cannot drift between the two front ends.

conda-FREE by construction (only ``os``/``glob``/``subprocess`` plus this package): the plugin
imports these handlers, and so does the runtime CLI that ships to pixi. We reimplement NO inference
-- every handler is a thin ``subprocess`` hand-off to a binary the engine package installed
(``llama-cli``, ``llama-server``, ``mlx_lm.*``, ``vllm``, ``whisper-cli``, ``llama-mtmd-cli``), an
adapter module launched with the target Python in isolated mode, or a small inline vLLM driver.

The one exception is ``decide`` on llama.cpp: llama.cpp ships no one-shot decision CLI, so it runs
a temporary ``llama-server`` for one request (``llama_server.TransientServer``). Both decision paths
(that one and the Laya adapter) raise the typed ``Decision*Error``s from ``exceptions``, which the
front ends catch, and both end with the same ``✓ <model>  N questions answered in Xs`` line.

Message prefix: the caller sets ``MSG_PREFIX`` -- ``"conda model"`` for the plugin and ``"cm"`` for
the manager-neutral CLI -- so diagnostics name the verb the user
actually typed. Everything else about the hand-off is identical on both sides.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import re
import subprocess
import sys
import time

from .engine_descriptor import (
    _serve_entry_for_descriptor,
    check_serve_auth,
    load_descriptor,
)
from .engine_descriptor import has_serve_path as has_serve_path
from .engine_descriptor import serve_entry as serve_entry

# Set by the front end before dispatching (see module docstring). Default keeps the plugin's text.
MSG_PREFIX: str = "conda model"


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _executable(prefix: str, name: str) -> str | None:
    """Find an engine executable in a conda prefix on every supported platform."""
    directories = (
        (
            ("Library", "bin"),
            ("Scripts",),
            ("bin",),
        )
        if os.name == "nt"
        else (("bin",), ("Library", "bin"), ("Scripts",))
    )
    windows = os.name == "nt"
    if windows and name.lower().endswith((".bat", ".cmd")):
        _err(
            f"{MSG_PREFIX}: refusing to execute Windows batch wrapper {name}; "
            "install a native executable instead."
        )
        return None
    suffixes = (".exe", ".bat", ".cmd", "") if windows else ("", ".exe")
    wrapper = None
    for parts in directories:
        for suffix in suffixes:
            candidate = os.path.join(prefix, *parts, f"{name}{suffix}")
            if os.path.isfile(candidate):
                if windows and candidate.lower().endswith((".bat", ".cmd")):
                    wrapper = wrapper or candidate
                    continue
                return candidate
    if wrapper:
        _err(
            f"{MSG_PREFIX}: refusing to execute Windows batch wrapper {wrapper}; "
            "install a native executable instead."
        )
    return None


def validate_prompt(prompt: str, engine_binary: str) -> None:
    """Raise ``InvalidPromptError`` if ``prompt`` cannot travel on an engine's argv.

    Every one-shot handler passes the prompt as an argument, and ``subprocess`` rejects an argument
    holding a NUL byte with a bare ``ValueError`` before exec. Checking first turns that into a typed
    error that front ends (``cm``, ``conda model``, apps such as notes-qa) catch and explain."""
    from .exceptions import InvalidPromptError

    if "\x00" in prompt:
        raise InvalidPromptError(engine_binary)


def _python_executable(prefix: str) -> str | None:
    """Find the prefix's Python, including the Windows prefix-root layout."""
    root_python = os.path.join(prefix, "python.exe")
    return root_python if os.path.isfile(root_python) else _executable(prefix, "python")


def _strip_llama_cli_banner(out: str, prompt: str) -> str:
    """Return only the generated text from llama-cli's one-shot stdout.

    llama-cli (conversation/-st mode) prints an interactive-UI preamble (a logo, a build/model header,
    an "available commands:" list) then echoes the prompt as ``> <prompt>``, THEN the answer, then a
    ``[ Prompt: .. t/s ]`` timing line and ``Exiting...``. We keep the slice between the prompt-echo
    and the timing/exit trailer. If we can't find the markers (a future llama.cpp reshuffle), we return
    the raw output rather than risk swallowing the answer -- degrade to noisy, never to empty.
    """
    lines = out.splitlines()
    start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        # The prompt echo line: "> <prompt>" (prompt may be truncated/wrapped, so match the "> " lead
        # and, when possible, the prompt text). Take the LAST such line before generation.
        if s.startswith(">"):
            start = i
    if start is None:
        return out  # markers gone -> don't risk hiding the answer
    body = []
    for ln in lines[start + 1 :]:
        s = ln.strip()
        if s.startswith("[ Prompt:") or s == "Exiting..." or s.startswith("[ EOG"):
            break
        body.append(ln)
    text = "\n".join(body).strip()
    return (text + "\n") if text else out


def _run_llamacpp(
    prefix: str, weights: str, prompt: str, extra: list[str] | None = None
) -> int:
    """ONE-SHOT delegate to the engine's own llama.cpp binary. We do not reimplement inference.

    llama.cpp renamed/removed binaries across versions: older builds ship ``llama-run`` (weights +
    prompt as positional args); newer builds (>=~0.0.10000) dropped it in favor of ``llama-cli``
    (``-m <weights> -p <prompt>``). We prefer ``llama-run`` when present and fall back to ``llama-cli``
    so a fresh install (which pulls the LATEST llama.cpp) still runs -- the whole point of the demo.
    Interactive chat lives in ``_chat_llamacpp``; this path always has a prompt (``_cmd_run`` guards).
    ``extra`` = user's post-`--` native flags, appended so they reach the llama.cpp binary.

    Raises ``InvalidPromptError`` if the prompt holds a NUL byte (see ``validate_prompt``).
    """
    validate_prompt(prompt, "llama.cpp")
    extra = extra or []
    llama_run = _executable(prefix, "llama-run")

    if llama_run:
        # llama-run: positional `<weights> <prompt>`, already prints only the generated text. It would
        # await interactive turns unless stdin is at EOF, so feed /dev/null for a clean one-shot.
        argv = [llama_run, weights, prompt, *extra]
        try:
            return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
        except OSError as exc:
            _err(f"{MSG_PREFIX}: failed to exec llama-run: {exc}")
            return 1

    llama_cli = _executable(prefix, "llama-cli")
    if not llama_cli:
        _err(
            f"{MSG_PREFIX}: no llama.cpp runner found in {prefix} (looked for llama-run, llama-cli)"
        )
        _err(
            "  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment."
        )
        return 1

    # Single-turn mode exits after answering the prompt. Its interactive banner and prompt echo
    # are stripped from stdout. llama.cpp 0.3.0.10760 removed the older -no-cnv option.
    # Native flags go last so user overrides retain their normal precedence.
    argv = [
        llama_cli,
        "-m",
        weights,
        "-p",
        prompt,
        "-n",
        "512",
        "-st",
        "--no-display-prompt",
        *extra,
    ]
    try:
        # Capture stdout so we can strip llama-cli's interactive preamble and print only the generated
        # text (prompts are short + generation is quick, so buffering costs little). stderr (load logs)
        # passes through untouched; stdin from /dev/null keeps the single turn from blocking.
        proc = subprocess.run(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True
        )
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec llama-cli: {exc}")
        return 1
    print(_strip_llama_cli_banner(proc.stdout, prompt), end="")
    return proc.returncode


def _chat_llamacpp(prefix: str, weights: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE llama.cpp chat: hand off with inherited streams so the engine owns the REPL. Prefer
    ``llama-run`` (older builds), fall back to ``llama-cli -m`` (newer builds, native conversation UI).
    ``extra`` = user's post-`--` native flags, appended verbatim."""
    extra = extra or []
    llama_run = _executable(prefix, "llama-run")
    llama_cli = _executable(prefix, "llama-cli") if not llama_run else None
    base = [llama_run, weights] if llama_run else [llama_cli, "-m", weights]
    argv = [*base, *extra]
    if not argv[0]:
        _err(
            f"{MSG_PREFIX}: no llama.cpp runner found in {prefix} (looked for llama-run, llama-cli)"
        )
        _err(
            "  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment."
        )
        return 1
    _err(
        f"{MSG_PREFIX}: interactive chat (llama.cpp). Ctrl-C or the engine's own exit command to quit."
    )
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec {os.path.basename(argv[0])}: {exc}")
        return 1


def _run_mlx(
    prefix: str, weights: str, prompt: str, extra: list[str] | None = None
) -> int:
    """ONE-SHOT delegate to Apple MLX's ``mlx_lm.generate`` (osx-arm64). ``weights`` is the model DIR
    (safetensors + tokenizer/config), loaded with ``--model <dir>``. No reimplemented inference --
    same hand-off shape as llama.cpp. Interactive chat is ``_chat_mlx`` (``mlx_lm.chat``); this path
    always has a prompt (``_cmd_run`` guards). ``extra`` = user's post-`--` native flags, appended.
    Raises ``InvalidPromptError`` if the prompt holds a NUL byte."""
    validate_prompt(prompt, "mlx_lm.generate")
    mlx_gen = _executable(prefix, "mlx_lm.generate")
    if not mlx_gen:
        _err(f"{MSG_PREFIX}: mlx_lm.generate not found in {prefix}")
        _err(
            "  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only)."
        )
        return 1
    argv = [mlx_gen, "--model", weights, "--prompt", prompt, *(extra or [])]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec mlx_lm.generate: {exc}")
        return 1


def _chat_mlx(prefix: str, weights: str, extra: list[str] | None = None) -> int:
    """INTERACTIVE MLX chat: hand off to ``mlx_lm.chat`` (a real REPL) with inherited streams.

    NOT ``mlx_lm.generate --prompt -``: ``-`` is a literal prompt string to mlx_lm (not a stdin
    sentinel), so that loaded the model then blocked forever awaiting an EOF that never comes on a
    TTY -- the "hangs with no chat interface" bug (fixed 2026-08-06). mlx_lm has no stdin-prompt
    convention, so interactive mode needs the dedicated chat REPL."""
    mlx_chat = _executable(prefix, "mlx_lm.chat")
    if not mlx_chat:
        _err(f"{MSG_PREFIX}: mlx_lm.chat not found in {prefix}")
        _err(
            "  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only)."
        )
        return 1
    _err(
        f"{MSG_PREFIX}: interactive chat (MLX). Ctrl-C or the engine's own exit command to quit."
    )
    argv = [mlx_chat, "--model", weights, *(extra or [])]
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec mlx_lm.chat: {exc}")
        return 1


def _run_vllm(
    prefix: str, weights: str, prompt: str, extra: list[str] | None = None
) -> int:
    """ONE-SHOT delegate to the engine's own vLLM runtime (CUDA box only).

    `weights` is the model DIR (multi-file safetensors + tokenizer/config, like MLX). vLLM ships no
    one-shot `generate` CLI, so we hand off to a tiny inline driver via the env's own python:
    `python -c "from vllm import LLM, SamplingParams; ..."`. This is still delegation (vLLM does all
    inference), not reimplemented inference -- the same shape as the llama.cpp/MLX hand-offs, just
    that vLLM's one-shot entry point is its Python API rather than a shipped binary. vLLM has no
    interactive REPL, so `conda model chat` on a vLLM model redirects here / to `serve`; this path
    always has a prompt (`_cmd_run` guards).

    NOTE: unverifiable on non-CUDA hosts (vLLM is CUDA-only); the argv/driver is asserted by tests,
    the actual generation runs on a GPU box.

    Raises ``InvalidPromptError`` if the prompt holds a NUL byte.
    """
    validate_prompt(prompt, "the vLLM driver")
    py = _python_executable(prefix)
    if not py:
        _err(
            f"{MSG_PREFIX}: python not found in {prefix} (the environment is incomplete)."
        )
        return 1
    if extra:
        # This path is an inline `python -c` driver, not a flag-taking CLI, so there is nowhere to
        # forward native flags. Say so plainly rather than silently dropping them, then generate anyway.
        _err(
            f"{MSG_PREFIX}: extra args after -- are ignored for vLLM one-shot (no CLI); "
            f"use '{MSG_PREFIX} serve' for a tunable vLLM endpoint."
        )
    # Inline one-shot driver: load the model DIR, generate once, print only the completion text.
    driver = (
        "import sys\n"
        "from vllm import LLM, SamplingParams\n"
        "weights, prompt = sys.argv[1], sys.argv[2]\n"
        "llm = LLM(model=weights)\n"
        "out = llm.generate([prompt], SamplingParams(max_tokens=512))\n"
        "print(out[0].outputs[0].text)\n"
    )
    argv = [py, "-c", driver, weights, prompt]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec the vLLM driver: {exc}")
        return 1


# Raw engine output instead of the AirLLM adapter's status line (``--verbose`` on both front ends).
# The variable is inherited by the adapter process, which reads it itself.
VERBOSE_ENV = "CONDA_MODEL_VERBOSE"
# Tells an engine adapter (AirLLM, Laya) which verb the user typed, so its notices name it (see
# MSG_PREFIX).
MSG_PREFIX_ENV = "CONDA_MODEL_MSG_PREFIX"


def verbose_enabled() -> bool:
    """Whether the user asked for raw engine output (``--verbose`` / ``CONDA_MODEL_VERBOSE=1``)."""
    return os.environ.get(VERBOSE_ENV, "") not in ("", "0")


def _print_decision(response: dict, request: dict, as_json: bool) -> None:
    from . import decision

    if as_json:
        print(json.dumps(response, indent=2, ensure_ascii=False))
    else:
        print(decision.format_response(response, request), end="")


def _run_llamacpp_decision(
    prefix: str,
    weights: str,
    request: dict,
    extra: list[str] | None = None,
    *,
    as_json: bool = False,
    model: str | None = None,
) -> int:
    """DECISION on llama.cpp: answer one systemone request with a temporary ``llama-server``.

    The request is checked against llama-server's caps before anything starts, sent in the shape
    the server takes (``decision.systemone_body``), and the answer is validated against the
    ORIGINAL request before it is printed (a table, or JSON with ``as_json``). The server runs on
    a free loopback port and is always stopped (``llama_server.TransientServer``). ``extra`` (the
    user's post-``--`` flags) goes to llama-server after ours, so it can override them.

    Progress is one ``progress.StatusLine`` named ``model`` (the pointer's ``model_id``; the GGUF
    file's stem if a caller gives none), ending in the same ``✓ <model>  N questions answered in
    Xs`` summary the Laya adapter prints. Off a terminal only that summary prints. With
    ``--verbose`` / ``CONDA_MODEL_VERBOSE=1`` the line is off and llama-server's own log shows.

    Raises ``DecisionRequestError`` (over a cap, or the server's 400), ``DecisionEngineError`` (no
    llama-server, not a decision model, failed start or crash) and ``DecisionResponseError`` (an
    answer that does not fit the request). Front ends catch all three.
    """
    from . import decision, llama_server
    from .exceptions import DecisionEngineError
    from .progress import StatusLine

    server = _executable(prefix, "llama-server")
    if not server:
        raise DecisionEngineError(
            f"llama-server not found in {prefix}: the engine (llamacpp-engine -> llama.cpp) "
            "is not installed in this environment"
        )
    decision.check_limits(request, "systemone-server")
    body = decision.systemone_body(request)
    verbose = verbose_enabled()
    name = model or os.path.splitext(os.path.basename(weights))[0]
    line = StatusLine(name, sys.stderr, enabled=not verbose)
    started = time.monotonic()
    line.set("loading model…", since=started, force=True)
    line.start()
    try:
        with llama_server.TransientServer(
            server, weights, extra, verbose=verbose
        ) as srv:
            line.set("deciding…", since=time.monotonic(), force=True)
            raw = srv.decide(body)
        response = decision.validate_response(request, raw)
        line.finish(_answered(len(request["questions"]), time.monotonic() - started))
    finally:
        line.clear()  # no-op after finish(); erases the live line before an error message
    _print_decision(response, request, as_json)
    return 0


def _answered(count: int, seconds: float) -> str:
    """The decision summary after ``✓ <model>``, worded as the Laya adapter words it."""
    from .progress import fmt_elapsed

    noun = "question" if count == 1 else "questions"
    return f"{count} {noun} answered in {fmt_elapsed(seconds)}"


def _run_whispercpp(
    prefix: str, weights: str, audio: str, extra: list[str] | None = None
) -> int:
    """ASR (speech->text): hand off to whisper.cpp's own `whisper-cli`. No reimplemented inference.

    `audio` is a path to an AUDIO FILE (wav/mp3/...), supplied via `conda model run <model> --audio`
    and presence-checked by `_cmd_run`. `weights` is the single ggml model file. We hand off to the
    engine's own binary WITHOUT editorializing its output: no `-nt` (timestamps are whisper-cli's
    default) and no `-np`/quiet flags (the model-load / Metal / timing diagnostics on stderr ARE the
    native `whisper-cli` experience). What the user sees is exactly what running `whisper-cli` directly
    would produce.
    whisper.cpp renamed its one-shot binary `main` -> `whisper-cli`; we prefer the new name, fall back
    to `main`.
    """
    whisper = _executable(prefix, "whisper-cli") or _executable(prefix, "main")
    if not whisper:
        _err(f"{MSG_PREFIX}: whisper-cli not found in {prefix}")
        _err(
            "  the engine (whispercpp-engine -> whisper.cpp) is not installed in this environment."
        )
        return 1

    if not os.path.isfile(audio):
        _err(f"{MSG_PREFIX}: audio file not found: {audio}")
        return 1

    argv = [
        whisper,
        "-m",
        weights,
        "-f",
        audio,
        *(extra or []),
    ]  # native flags after `--` (e.g. -t 8)
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec whisper-cli: {exc}")
        return 1


def _find_gguf_pair(weights_dir: str) -> tuple[str | None, str | None]:
    """In a vision model DIR, split the GGUFs into (model, mmproj). The projector is the file whose
    name contains 'mmproj'; the model is the other .gguf. Returns (model, mmproj), either may be None."""
    ggufs = sorted(glob.glob(os.path.join(weights_dir, "*.gguf")))
    mmproj = next((f for f in ggufs if "mmproj" in os.path.basename(f).lower()), None)
    model = next((f for f in ggufs if f != mmproj), None)
    return model, mmproj


def _run_llamacpp_mtmd(
    prefix: str,
    weights: str,
    image: str,
    prompt: str = "",
    extra: list[str] | None = None,
) -> int:
    """VISION (image+text->text): hand off to llama.cpp's OWN multimodal binary `llama-mtmd-cli`.

    Same llama.cpp package/engine as the text path -- just a different shipped binary. `weights` is the
    model DIR holding two GGUFs: the quantized model + an `mmproj` vision projector (both required to
    load a vision model). `image` is the image file (supplied via `--image`, presence-guarded by
    `_cmd_run`); `prompt` is the optional accompanying text (default to a generic 'describe').
    Raises ``InvalidPromptError`` if the prompt holds a NUL byte.
    """
    validate_prompt(prompt, "llama-mtmd-cli")
    mtmd = _executable(prefix, "llama-mtmd-cli")
    if not mtmd:
        _err(f"{MSG_PREFIX}: llama-mtmd-cli not found in {prefix}")
        _err(
            "  the engine (llamacpp-engine -> llama.cpp) is installed but ships no multimodal binary;"
        )
        _err("  a newer llama.cpp build is needed for vision (image-text-to-text).")
        return 1

    model, mmproj = _find_gguf_pair(weights)
    if not model or not mmproj:
        _err(
            f"{MSG_PREFIX}: vision model needs a model .gguf + an mmproj projector .gguf in {weights}"
        )
        _err(f"  found: model={model!r} mmproj={mmproj!r}")
        return 1
    if not os.path.isfile(image):
        _err(f"{MSG_PREFIX}: image file not found: {image}")
        return 1
    prompt = prompt or "Describe this image."

    argv = [
        mtmd,
        "-m",
        model,
        "--mmproj",
        mmproj,
        "--image",
        image,
        "-p",
        prompt,
        *(extra or []),
    ]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec llama-mtmd-cli: {exc}")
        return 1


def serve_model(
    prefix: str,
    pointer: dict,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    from .ensure import resolved_weights_path
    from .exceptions import (
        DecisionEngineArgsError,
        DecisionEngineError,
        EngineDescriptorError,
    )

    engine = pointer.get("engine", "")
    installed_path = os.path.join(
        prefix, "share", "conda-model", pointer["model_id"], "conda-model.json"
    )
    pointer_path = pointer.get("_pointer_path") or installed_path
    try:
        descriptor = load_descriptor(prefix, engine)
    except EngineDescriptorError as exc:
        raise EngineDescriptorError(
            str(exc), engine=engine, pointer_path=pointer_path
        ) from exc
    task = pointer.get("task", "text-generation")
    entry = _serve_entry_for_descriptor(
        prefix, dict(pointer, _pointer_path=pointer_path), descriptor
    )
    if entry is None:
        raise EngineDescriptorError(
            f"the {engine} engine has no serve path for {task}",
            engine=engine,
            pointer_path=pointer_path,
        )
    mode = descriptor.get("run", {}).get(task)
    binary_name = entry["binary"]
    binary = (
        _python_executable(prefix)
        if binary_name == "${PYTHON}"
        else _executable(prefix, binary_name)
    )
    if binary is None:
        name = "Python" if binary_name == "${PYTHON}" else binary_name
        raise EngineDescriptorError(
            f"{name} not found in {prefix}: the engine ({engine} -> {descriptor['runtime']}) "
            "is not installed in this environment",
            engine=engine,
            pointer_path=pointer_path,
        )
    auth = entry.get("auth")
    check_serve_auth(pointer, entry, api_key)
    weights = resolved_weights_path(pointer, os.path.dirname(installed_path))
    engine_args = list(pointer.get("engine_args", []))
    user_args = list(extra or []) if entry.get("extra_args", True) else []
    if extra and not entry.get("extra_args", True):
        _err(
            f"{MSG_PREFIX}: extra args after -- are ignored for {descriptor['runtime']} (the engine descriptor disables them)."
        )
    if mode == "systemone-server":
        from .llama_server import check_decision_engine_args

        try:
            check_decision_engine_args(weights, engine_args)
        except DecisionEngineArgsError as exc:
            raise DecisionEngineArgsError(
                f"{pointer_path}: {exc}",
                pointer_path=pointer_path,
                field=exc.field,
            ) from exc
        except DecisionEngineError as exc:
            raise DecisionEngineError(
                f"{pointer_path}: {exc}", context={"pointer_path": pointer_path}
            ) from exc
    python = binary if binary_name == "${PYTHON}" else None
    if any("${PYTHON}" in arg for arg in entry["args"]):
        python = python or _python_executable(prefix)
        if python is None:
            raise EngineDescriptorError(
                f"Python not found in {prefix}: the engine ({engine} -> {descriptor['runtime']}) "
                "is not installed in this environment",
                engine=engine,
                pointer_path=pointer_path,
            )
    substitutions = {
        "PYTHON": python or "",
        "PREFIX": prefix,
        "WEIGHTS": weights,
        "HOST": host,
        "PORT": str(port),
    }
    argv = [
        binary,
        *(
            re.sub(r"\$\{([^}]*)\}", lambda match: substitutions[match[1]], arg)
            for arg in entry["args"]
        ),
    ]
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    if api_key is not None and auth:
        if "flag" in auth:
            argv += [auth["flag"], api_key]
        else:
            env[auth["env"]] = api_key
    argv += [*engine_args, *user_args]
    _err(
        f"{MSG_PREFIX}: serving on http://{host}:{port}{entry['endpoint']} "
        f"({entry['protocol']}; Ctrl-C to stop)"
    )
    try:
        return subprocess.run(argv, env=env).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        name = descriptor["runtime"] if binary_name == "${PYTHON}" else binary_name
        raise EngineDescriptorError(
            f"failed to exec {name}: could not start {descriptor['runtime']} in {prefix}. "
            f"Check executable permissions or reinstall {engine}.",
            engine=engine,
            pointer_path=pointer_path,
        ) from exc


TEXT_TO_IMAGE = "text-to-image"

_RUN_MODES = {
    "llama-cli": _run_llamacpp,
    "mlx-generate": _run_mlx,
    "vllm-generate": _run_vllm,
    "whisper-cli": _run_whispercpp,
    "llama-mtmd": _run_llamacpp_mtmd,
    "systemone-server": _run_llamacpp_decision,
}

_CHAT_MODES = {"llama-cli": _chat_llamacpp, "mlx-chat": _chat_mlx}


def _run_python_adapter(
    module: str, task: str, prefix: str, weights: str, value, *args, **kwargs
) -> int:
    from . import decision
    from .exceptions import DecisionEngineError, DecisionResponseError

    if task != "decision":
        validate_prompt(value, f"the {module} adapter")
    python = _python_executable(prefix)
    if not python:
        if task == "decision":
            raise DecisionEngineError(f"Python not found in {prefix}")
        _err(f"{MSG_PREFIX}: Python not found in {prefix}")
        return 1
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    verb = {"decision": "decide", "text-to-image": "generate"}.get(task, "run")
    argv = [python, "-I", "-m", module, verb, prefix, weights]
    if task == "decision":
        extra = args[0] if args else None
        if extra:
            _err(
                f"{MSG_PREFIX}: extra args after -- are ignored for {module} (no engine CLI)."
            )
        try:
            proc = subprocess.run(
                argv,
                input=json.dumps(value),
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env,
            )
        except OSError as exc:
            raise DecisionEngineError(f"could not start {module}") from exc
        except UnicodeDecodeError as exc:
            raise DecisionResponseError(f"{module} returned invalid UTF-8") from exc
        if proc.returncode:
            raise DecisionEngineError(
                f"{module} failed (exit status {proc.returncode})"
            )
        try:
            raw = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise DecisionResponseError(
                f"{module} returned invalid JSON ({exc.msg})"
            ) from exc
        try:
            response = decision.validate_response(value, raw)
        except DecisionResponseError as exc:
            raise DecisionResponseError(f"{module}: {exc}") from exc
        _print_decision(response, value, kwargs.get("as_json", False))
        return 0
    argv.append(value)
    if task == "text-to-image":
        output = args[0] if args else None
        extra = args[1] if len(args) > 1 else None
        if output:
            argv += ["--output", os.path.abspath(output)]
        argv += list(extra or [])
    elif args and args[0]:
        _err(
            f"{MSG_PREFIX}: extra args after -- are ignored for {module} (no engine CLI)."
        )
    try:
        status = subprocess.run(argv, stdin=subprocess.DEVNULL, env=env).returncode
    except OSError:
        _err(f"{MSG_PREFIX}: failed to exec {module} in {prefix}")
        return 1
    if status:
        _err(f"{MSG_PREFIX}: {module} adapter failed (exit status {status}).")
    return status


def _run_handler_for(ptr: dict, prefix: str):
    descriptor = load_descriptor(prefix, ptr.get("engine", ""))
    task = ptr.get("task", "text-generation")
    if "run" not in descriptor:
        from .exceptions import EngineDescriptorError

        engine = ptr.get("engine", "")
        raise EngineDescriptorError(
            f"the {engine} engine descriptor lacks run metadata. Upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=ptr.get("_pointer_path"),
        )
    mode = descriptor["run"].get(task)
    if mode == "python":
        return functools.partial(_run_python_adapter, descriptor["module"], task)
    return _RUN_MODES.get(mode)


def _chat_handler_for(ptr: dict, prefix: str):
    descriptor = load_descriptor(prefix, ptr.get("engine", ""))
    if "chat" not in descriptor and "run" not in descriptor:
        from .exceptions import EngineDescriptorError

        engine = ptr.get("engine", "")
        raise EngineDescriptorError(
            f"the {engine} engine descriptor lacks chat metadata. Upgrade {engine} in {prefix}.",
            engine=engine,
            pointer_path=ptr.get("_pointer_path"),
        )
    mode = descriptor.get("chat", {}).get(ptr.get("task", "text-generation"))
    return _CHAT_MODES.get(mode)
