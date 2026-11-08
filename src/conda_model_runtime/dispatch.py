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

import glob
import json
import os
import subprocess
import sys
import time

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
    suffixes = (".exe", ".bat", ".cmd", "") if os.name == "nt" else ("", ".exe")
    for parts in directories:
        for suffix in suffixes:
            candidate = os.path.join(prefix, *parts, f"{name}{suffix}")
            if os.path.isfile(candidate):
                return candidate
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
    llama_cli = _executable(prefix, "llama-cli")

    if llama_run:
        # llama-run: positional `<weights> <prompt>`, already prints only the generated text. It would
        # await interactive turns unless stdin is at EOF, so feed /dev/null for a clean one-shot.
        argv = [llama_run, weights, prompt, *extra]
        try:
            return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
        except OSError as exc:
            _err(f"{MSG_PREFIX}: failed to exec llama-run: {exc}")
            return 1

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
    llama_cli = _executable(prefix, "llama-cli")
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


def _run_airllm(
    prefix: str, weights: str, prompt: str, extra: list[str] | None = None
) -> int:
    """ONE-SHOT delegate to AirLLM (layer-streaming inference; linux-64 and osx-arm64).

    `weights` is the verified model DIR (safetensors checkpoint + tokenizer/config). AirLLM has no
    CLI of its own: `airllm-engine` depends on the `conda-model-airllm` adapter,
    whose module entry point prepares the shared layer split (lock,
    `.complete` marker, disk preflight, hardlink refcount), loads, and generates in one process.
    The target environment's Python runs that module, keeping AirLLM code out of this runtime and the Conda host.
    Run only: no chat REPL or server, because per-token latency is roughly model bytes / disk
    bandwidth.

    Raises ``InvalidPromptError`` if the prompt holds a NUL byte.
    """
    validate_prompt(prompt, "the AirLLM adapter")
    adapter = _python_executable(prefix)
    if not adapter:
        _err(f"{MSG_PREFIX}: Python not found in {prefix}")
        _err(
            "  the engine (airllm-engine -> conda-model-airllm) is not installed in this environment."
        )
        return 1
    if extra:
        # The adapter takes no engine flags: nowhere to forward native flags.
        _err(
            f"{MSG_PREFIX}: extra args after -- are ignored for AirLLM one-shot (no CLI)."
        )
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    argv = [adapter, "-I", "-m", "conda_model_airllm", "run", prefix, weights, prompt]
    try:
        status = subprocess.run(argv, stdin=subprocess.DEVNULL, env=env).returncode
        if status:
            _err(
                f"{MSG_PREFIX}: AirLLM adapter failed. Ensure airllm-engine and conda-model-airllm are installed in {prefix}."
            )
        return status
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec AirLLM module: {exc}")
        return 1


def _run_diffusers(
    prefix: str,
    weights: str,
    prompt: str,
    output: str | None = None,
    extra: list[str] | None = None,
) -> int:
    """TEXT-TO-IMAGE: hand one prompt to the diffusers adapter, which writes one PNG.

    `weights` is the verified flat model DIR; the adapter arranges it into the diffusers pipeline
    tree from the pointer's `layout`, loads it hard-offline and writes the image. `output` is the
    PNG path the user asked for (``-o``), passed as an absolute path; without it the adapter names
    the file itself in the current directory (``<model>-<UTC time>-<seed>.png``), because only it
    knows the seed. The adapter prints only the written path on stdout.

    Everything after ``--`` goes to the adapter unchanged (``--seed``, ``--steps``, ``--width``,
    ``--height``, ``--guidance``, ``--negative-prompt``, ``--no-offload``); it rejects anything else.

    Raises ``InvalidPromptError`` if the prompt holds a NUL byte.
    """
    validate_prompt(prompt, "the diffusers adapter")
    adapter = _python_executable(prefix)
    if not adapter:
        _err(f"{MSG_PREFIX}: Python not found in {prefix}")
        _err(
            "  the engine (diffusers-engine -> conda-model-diffusers) is not installed in this environment."
        )
        return 1
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    argv = [adapter, "-I", "-m", "conda_model_diffusers", "generate"]
    argv += [prefix, weights, prompt]
    if output:
        argv += ["--output", os.path.abspath(output)]
    argv += list(extra or [])
    try:
        status = subprocess.run(argv, stdin=subprocess.DEVNULL, env=env).returncode
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec the diffusers module: {exc}")
        return 1
    if status:
        _err(
            f"{MSG_PREFIX}: diffusers adapter failed. Ensure diffusers-engine and conda-model-diffusers are installed in {prefix}."
        )
    return status


def _laya_adapter(prefix: str) -> str:
    """The target environment's Python, which runs the Laya adapter module.

    Raises ``DecisionEngineError`` if the environment has none (the engine is not installed). Both
    front ends catch it for ``decide``/``run`` and for ``serve``."""
    from .exceptions import DecisionEngineError

    adapter = _python_executable(prefix)
    if not adapter:
        raise DecisionEngineError(
            f"Python not found in {prefix}: the engine (laya-engine -> conda-model-laya) "
            "is not installed in this environment"
        )
    return adapter


def _adapter_failure(status: int, prefix: str) -> str:
    """Why the Laya adapter failed, from its exit status. Its own message is already on stderr."""
    if status < 0:
        return f"conda-model-laya was stopped by signal {-status}"
    return (
        f"conda-model-laya failed (exit status {status}). "
        f"Ensure laya-engine and conda-model-laya are installed in {prefix}."
    )


def _run_laya(
    prefix: str,
    weights: str,
    request: dict,
    extra: list[str] | None = None,
    *,
    as_json: bool = False,
    model: str | None = None,
) -> int:
    """DECISION: hand one systemone request to the Laya adapter and print its answers.

    `request` is an already-validated ``{"state", "questions"}`` dict (see ``decision``). It goes to
    `python -I -m conda_model_laya decide <prefix> <weights>` as JSON on stdin; the adapter writes the response
    as JSON on stdout and its ``✓`` status line on stderr. Reading the request from stdin keeps the
    question flags parsed in one place (this side), and keeps a long state off the argv. ``model``
    is accepted for the shared handler signature; the adapter reads the name from the pointer.

    The response is checked against the request before anything is printed, then shown as a table,
    or as the raw JSON with ``as_json``.

    Raises ``DecisionEngineError`` (no Python in the environment, the adapter could not start, or
    it exited non-zero) and ``DecisionResponseError`` (invalid JSON, or an answer that does not fit
    the request), like ``_run_llamacpp_decision``. The adapter exits 1 for every failure it
    reports itself (a pointer or layout problem, a request it rejects) after printing its own
    message, 1 for an uncaught traceback, and 2 for an argv it does not understand (a runtime and
    adapter that do not match). The request was validated here before the hand-off, so no status
    means a request error: every non-zero status is an engine error.
    """
    from . import decision
    from .exceptions import DecisionEngineError, DecisionResponseError

    adapter = _laya_adapter(prefix)
    if extra:
        _err(f"{MSG_PREFIX}: extra args after -- are ignored for Laya (no engine CLI).")
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    argv = [adapter, "-I", "-m", "conda_model_laya", "decide", prefix, weights]
    try:
        proc = subprocess.run(
            argv,
            input=json.dumps(request),
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
    except OSError as exc:
        raise DecisionEngineError(f"could not start conda-model-laya: {exc}") from exc
    if proc.returncode != 0:
        raise DecisionEngineError(_adapter_failure(proc.returncode, prefix))
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise DecisionResponseError(
            f"conda-model-laya returned invalid JSON ({exc.msg})"
        ) from exc
    try:
        response = decision.validate_response(request, raw)
    except DecisionResponseError as exc:
        # The front ends already say "the engine returned an unusable answer"; name the engine.
        raise DecisionResponseError(f"conda-model-laya: {exc}") from exc
    _print_decision(response, request, as_json)
    return 0


def _serve_laya(
    prefix: str,
    weights: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    """Serve the ``/v1/systemone`` endpoint through the Laya adapter (laya's own app).

    The API key travels in the child's environment (``LAYA_API_KEY``, which laya's server reads),
    never on its argv, where any local user could read it from the process list.

    Raises ``DecisionEngineError`` if the environment has no Python (see ``_laya_adapter``); both
    serve front ends catch it, as they do for ``_serve_llamacpp_decision``.
    """
    adapter = _laya_adapter(prefix)
    if extra:
        _err(f"{MSG_PREFIX}: extra args after -- are ignored for Laya (no engine CLI).")
    env = dict(os.environ)
    env[MSG_PREFIX_ENV] = MSG_PREFIX
    if api_key:
        env["LAYA_API_KEY"] = api_key
    argv = [
        adapter,
        "-I",
        "-m",
        "conda_model_laya",
        "serve",
        prefix,
        weights,
        "--host",
        host,
        "--port",
        port,
    ]
    _err(
        f"{MSG_PREFIX}: serving on http://{host}:{port}/v1/systemone "
        "(systemone; Ctrl-C to stop)"
    )
    try:
        status = subprocess.run(argv, env=env).returncode
        if status:
            _err(
                f"{MSG_PREFIX}: Laya adapter failed. Ensure laya-engine and conda-model-laya are installed in {prefix}."
            )
        return status
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec conda-model-laya: {exc}")
        return 1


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
    decision.check_limits(request, "llamacpp-engine")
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


def _serve_llamacpp_decision(
    prefix: str,
    weights: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    """Serve a GGUF decision model on llama-server's own ``/v1/systemone`` endpoint.

    Same hand-off as ``_serve_llamacpp`` plus the model-dependent flags from the GGUF header
    (``llama_server.decision_server_args``). Raises ``DecisionEngineError`` if the weights are not a
    decision model."""
    from . import llama_server

    if not _executable(prefix, "llama-server"):
        return _serve_llamacpp(prefix, weights, host, port, api_key, extra)
    return _serve_llamacpp(
        prefix,
        weights,
        host,
        port,
        api_key,
        [*llama_server.decision_server_args(weights), *(extra or [])],
        endpoint=llama_server.ENDPOINT,
        protocol="systemone",
    )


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


def _serve_llamacpp(
    prefix: str,
    weights: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
    *,
    endpoint: str = "/v1",
    protocol: str = "OpenAI-compatible",
) -> int:
    """Hand off to llama.cpp's own server (`llama-server`). No reimplemented server.

    Text generation serves the OpenAI-compatible `/v1`; a decision model serves `/v1/systemone`
    through `_serve_llamacpp_decision`, which passes its own `endpoint` and `protocol`."""
    llama_server = _executable(prefix, "llama-server")
    if not llama_server:
        _err(f"{MSG_PREFIX}: llama-server not found in {prefix}")
        _err(
            "  the engine (llamacpp-engine -> llama.cpp) is not installed in this environment."
        )
        return 1
    argv = [llama_server, "-m", weights, "--host", host, "--port", port]
    if api_key:
        argv += ["--api-key", api_key]
    argv += extra or []  # verbatim native flags after `--` (e.g. -c 8192, --parallel 4)
    _err(
        f"{MSG_PREFIX}: serving on http://{host}:{port}{endpoint} ({protocol}; Ctrl-C to stop)"
    )
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec llama-server: {exc}")
        return 1


def _serve_mlx(
    prefix: str,
    weights: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    """Hand off to Apple MLX's own OpenAI-compatible server (`mlx_lm.server`, osx-arm64)."""
    mlx_server = _executable(prefix, "mlx_lm.server")
    if not mlx_server:
        _err(f"{MSG_PREFIX}: mlx_lm.server not found in {prefix}")
        _err(
            "  the engine (mlx-engine -> mlx-lm) is not installed in this environment (Apple Silicon only)."
        )
        return 1
    if api_key:
        # mlx_lm.server has no auth flag; refuse rather than silently serve an unauthenticated endpoint.
        _err(
            f"{MSG_PREFIX}: --api-key is not supported by the MLX server (mlx_lm.server has no auth flag)."
        )
        return 1
    argv = [mlx_server, "--model", weights, "--host", host, "--port", port]
    argv += extra or []  # verbatim native flags after `--`
    _err(
        f"{MSG_PREFIX}: serving on http://{host}:{port}/v1 (OpenAI-compatible; Ctrl-C to stop)"
    )
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec mlx_lm.server: {exc}")
        return 1


def _serve_vllm(
    prefix: str,
    weights: str,
    host: str,
    port: str,
    api_key: str | None,
    extra: list[str] | None = None,
) -> int:
    """Hand off to vLLM's own OpenAI-compatible server (`vllm serve`, CUDA box only). No reimplemented
    server. `weights` is the model DIR. `vllm serve <model> --host --port [--api-key]` is vLLM's
    canonical serving entry point; --api-key is natively supported (unlike the MLX server)."""
    vllm = _executable(prefix, "vllm")
    if not vllm:
        _err(f"{MSG_PREFIX}: vllm not found in {prefix}")
        _err("  the engine (vllm-engine -> vllm) is not installed in this environment")
        _err(
            "  (vLLM's GPU build is available on linux-64 with CUDA; refused on other platforms)."
        )
        return 1
    argv = [vllm, "serve", weights, "--host", host, "--port", port]
    if api_key:
        argv += ["--api-key", api_key]
    argv += (
        extra or []
    )  # verbatim native flags after `--` (e.g. --max-model-len, --tensor-parallel-size)
    _err(
        f"{MSG_PREFIX}: serving on http://{host}:{port}/v1 (OpenAI-compatible; Ctrl-C to stop)"
    )
    try:
        return subprocess.run(argv).returncode
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        _err(f"{MSG_PREFIX}: failed to exec vllm serve: {exc}")
        return 1


# Engine -> run handler for TEXT GENERATION. onnx is intentionally absent (solve/gate-only in this
# POC -- no bundled ONNX generate CLI); adding one is a localized change: a new handler + one line.
# For text-gen the pointer's `engine` field drives dispatch (four engines, one task); non-text tasks
# dispatch on `task` below. vLLM's run path is one-shot only and CUDA-box only (its GPU runtime is
# linux-64 + CUDA), so it hands off to a tiny inline `from vllm import LLM` driver via the env python.
# AirLLM hands off to its adapter module, and is run-only BY DESIGN: it
# streams every layer from disk per token, so it has no entry in the chat or serve tables below.
_ENGINE_RUNNERS = {
    "llamacpp-engine": _run_llamacpp,
    "mlx-engine": _run_mlx,
    "vllm-engine": _run_vllm,
    "airllm-engine": _run_airllm,
}

# (Task, engine) -> run handler for NON-TEXT modalities. The explicit pair selects the I/O shape:
# speech-to-text takes an audio file (whisper.cpp); image-text-to-text takes an image + prompt on the
# SAME llama.cpp engine (its `llama-mtmd-cli` binary). text-to-speech (llama-tts, file-out) is the
# next slot -- a handler + one line here -- once a TTS model is pinned in the roster. This is what
# makes the run verb modality-general without inferring or replacing the declared engine.
#
# decision takes a systemone request dict rather than a prompt; its front ends build that request
# through `decision` and call the handler as `(prefix, weights, request, extra, as_json=...,
# model=<model_id>)`. Two engines answer it: the interim Laya adapter, and llama.cpp's llama-server
# (GGUF decision models, llama.cpp 0.6.0+). Both handlers raise the typed Decision* errors; front
# ends catch them.
#
# text-to-image is file-out: its front ends call the handler as `(prefix, weights, prompt, output,
# extra)`, where `output` is the optional PNG path (`-o`). diffusers-engine runs the stock diffusers
# library through the conda-model-diffusers adapter.
_TASK_RUNNERS = {
    ("speech-to-text", "whispercpp-engine"): _run_whispercpp,
    ("image-text-to-text", "llamacpp-engine"): _run_llamacpp_mtmd,
    ("decision", "laya-engine"): _run_laya,
    ("decision", "llamacpp-engine"): _run_llamacpp_decision,
    ("text-to-image", "diffusers-engine"): _run_diffusers,
}

# The task whose run verb writes an image file instead of printing text (``-o/--output``).
TEXT_TO_IMAGE = "text-to-image"

# Engine -> INTERACTIVE chat handler (`conda model chat`). Only the text engines with a native REPL
# appear: llama.cpp (llama-run/llama-cli) and MLX (mlx_lm.chat). vLLM has no REPL (its interactive
# story is the OpenAI-compatible `serve` endpoint), and the non-text tasks (ASR, vision) are one-shot
# file transforms -- both get an honest redirect from `_cmd_chat` rather than a table entry.
_ENGINE_CHAT = {
    "llamacpp-engine": _chat_llamacpp,
    "mlx-engine": _chat_mlx,
}

# Engine -> serve handler (OpenAI-compatible HTTP endpoint). TEXT GENERATION ONLY, on purpose: an
# OpenAI-compatible chat endpoint is a text-gen contract, and the non-text runners (whisper.cpp ASR,
# llama.cpp vision) are one-shot file transforms with no standard streaming-server analogue here. So
# serve stays keyed on `engine` (llama.cpp, MLX, vLLM) and the non-text tasks are DELIBERATELY absent
# -- `conda model serve <whisper|vision model>` hits the honest "no serve path in this POC" message,
# like onnx, rather than a crash. (whisper.cpp does ship whisper-server; wiring an ASR HTTP endpoint
# is a future slot, not a gap.)
_ENGINE_SERVERS = {
    "llamacpp-engine": _serve_llamacpp,
    "mlx-engine": _serve_mlx,
    "vllm-engine": _serve_vllm,
}

# (Task, engine) -> serve handler for NON-TEXT tasks whose engine ships a server with its own
# protocol. A decision model serves the `/v1/systemone` contract (not OpenAI chat), through
# laya's own FastAPI app run by the adapter, or llama-server's own endpoint for a GGUF decision
# model. Keyed like `_TASK_RUNNERS`: the declared pair, never an inferred or substituted engine.
_TASK_SERVERS = {
    ("decision", "laya-engine"): _serve_laya,
    ("decision", "llamacpp-engine"): _serve_llamacpp_decision,
}


def _run_handler_for(ptr: dict):
    """Resolve the pointer to a run handler, or None if this model is solve/gate-only here.

    Text generation has four engines (llama.cpp, MLX, vLLM, AirLLM) for one task, so it dispatches on
    `engine`. Every other modality requires an explicit supported task and engine pair. Keeping both
    tables behind one resolver means `_weights_status` and `_cmd_run` agree on what is runnable."""
    task = ptr.get("task", "text-generation")
    engine = ptr.get("engine", "")
    if task == "text-generation":
        return _ENGINE_RUNNERS.get(engine)
    return _TASK_RUNNERS.get((task, engine))


def _serve_handler_for(ptr: dict):
    """Resolve a server without inferring or changing the engine.

    Text generation resolves through `_ENGINE_SERVERS` (OpenAI-compatible); every other task needs
    an explicit `_TASK_SERVERS[(task, engine)]` entry, or has no serve path."""
    task = ptr.get("task", "text-generation")
    engine = ptr.get("engine", "")
    if task == "text-generation":
        return _ENGINE_SERVERS.get(engine)
    return _TASK_SERVERS.get((task, engine))
