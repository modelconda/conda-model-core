"""``cm`` -- manager-neutral, activation-independent model commands.

conda users get ``conda model`` from the plugin. Other package managers load no conda
plugin, so this ``cm`` console script is their portable entry point. Its list, fetch, run, decide,
chat, and serve verbs use the same runtime implementations as the plugin. A ``pixi.toml`` task alias
(``model = "cm"``) therefore reads like the conda side::

    pixi run model list [--json]
    pixi run model fetch [model ...]           # prefetch weights now (CI); no args = all installed
    pixi run model run   <model> "prompt"     # one-shot inference
    pixi run model decide <model> "state" --choice dept=billing,shipping   # one decision
    pixi run model chat  <model>               # interactive REPL
    pixi run model serve <model>               # OpenAI-compatible (or /v1/systemone) endpoint
    pixi run model gc                          # reclaim unreferenced cached weights (pixi has no hook)

Mechanism for the overlapping verbs:

  1. derive the env PREFIX from this console script's OWN location -- NOT from PATH or CONDA_PREFIX,
     so it works whether or not any env is "activated".
  2. read the model's per-env ``conda-model.json`` pointer (laid down as package content);
  3. call ``ensure_weights`` -- lazy, check-first materialization on first use;
  4. hand off via ``conda_model_core.dispatch`` to the engine's OWN binary in the prefix.

Step 4 is THE SAME code the plugin's ``conda model`` verb uses (``dispatch``), so run/chat/serve
behave identically on both sides -- including the llama-cli banner strip and the MLX chat REPL.

SCOPE / ASYMMETRY WITH THE PLUGIN (documented on purpose): the shared dispatch tables cover
text-generation (llama.cpp, MLX, vLLM, and run-only AirLLM), decision (llama.cpp:
``decide``/``run`` and ``serve``), text-to-image (diffusers; ``run -o out.png``), plus
speech-to-text and vision on the run path. Both front ends expose the read-only installed-model
inventory through ``list [--json]``. The plugin additionally carries ``search``/``info`` introspection
(repodata + pointer readers that are genuinely conda-flavored). A model whose task is not wired
prints an honest message rather than crashing. Weight fetching -- the load-bearing cross-manager
piece -- is identical on both sides (``ensure_weights``).
"""

from __future__ import annotations

import glob
import json
import os
import sys

from . import decision, dispatch, ensure, llama_server
from .engine_descriptor import check_serve_auth, has_serve_path, serve_entry
from .exceptions import (
    AppError,
    DecisionEngineArgsError,
    DecisionEngineError,
    DecisionRequestError,
    DecisionResponseError,
    EngineDescriptorError,
    InvalidPromptError,
    ModelMaterializationError,
    PointerValidationError,
)
from .inventory import inventory
from .progress import ensure_reporter


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _self_prefix() -> str:
    """Return the prefix containing the generated console script.

    ``CONDA_MODEL_PREFIX`` remains an explicit override for embedding. Normal console scripts live
    in ``<prefix>/bin`` on POSIX and ``<prefix>/Scripts`` on Windows, so one parent walk is enough.
    """
    env_prefix = os.environ.get("CONDA_MODEL_PREFIX")
    if env_prefix:
        return env_prefix
    bindir = os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.dirname(bindir)


def _load_pointer(prefix: str, model: str) -> tuple[str, dict] | None:
    """Find ``<prefix>/share/conda-model/<model>/conda-model.json`` and return (pointer_path, dict).

    The on-disk directory name is the canonical model id (what ``run <name>`` keys on), matching the
    plugin's ``_load_pointers``. Returns None (with a helpful listing) if the model is not installed.
    """
    try:
        ensure.validate_path_component(model, "model name")
    except ensure.PointerValidationError as exc:
        _err(f"cm: invalid model name {model!r}: {exc}")
        return None
    base = os.path.join(prefix, "share", "conda-model")
    ptr_path = os.path.join(base, model, "conda-model.json")
    if not os.path.isfile(ptr_path):
        _err(f"cm: no installed model named '{model}' in {prefix}")
        installed = sorted(
            os.path.basename(os.path.dirname(p))
            for p in glob.glob(os.path.join(base, "*", "conda-model.json"))
            if os.path.basename(os.path.dirname(p)).casefold() != "engines"
        )
        if installed:
            _err("  installed models: " + ", ".join(installed))
        else:
            _err("  no models are installed in this environment")
        return None
    try:
        pointer = ensure.load_pointer(ptr_path)
        if pointer["model_id"] != model:
            raise ensure.PointerValidationError(
                "model_id does not match the installed model directory"
            )
        return ptr_path, pointer
    except (OSError, ValueError) as exc:
        _err(f"cm: could not read pointer {ptr_path} ({exc})")
        return None


def _ensure_present(
    ptr_path: str, prefix: str, model: str, *, full_verify: bool = False
) -> str | None:
    """Return fully verified weights, or render one materialization failure.

    A ``verifying weights`` status line shows only while a file is really hashed (a first run, or
    ``full_verify`` for ``fetch``); repeat runs skip the hash via verification stamps.
    """
    line, verifying = ensure_reporter(model, enabled=not dispatch.verbose_enabled())

    try:
        return ensure.ensure_weights(
            ptr_path,
            prefix,
            progress_prefix="cm",
            full_verify=full_verify,
            on_verify=verifying,
            before_fetch=line.clear,
        )
    except (
        PointerValidationError,
        ModelMaterializationError,
        OSError,
    ) as exc:
        line.clear()
        _err(f"cm: failed to materialize weights for '{model}': {exc}")
        return None
    finally:
        line.clear()


def _installed_models(prefix: str) -> list[str]:
    """Every installed model id (the on-disk dir name under share/conda-model), sorted."""
    base = os.path.join(prefix, "share", "conda-model")
    return sorted(
        os.path.basename(os.path.dirname(p))
        for p in glob.glob(os.path.join(base, "*", "conda-model.json"))
        if os.path.basename(os.path.dirname(p)).casefold() != "engines"
    )


def _cmd_fetch(prefix: str, models: list[str]) -> int:
    """Prefetch weights WITHOUT running -- the CI / warm-the-cache verb (fetch now, run later).

    ``run``/``chat``/``serve`` materialize lazily on first use, which is wrong for CI: it puts a
    multi-GB download on the critical path of the first request and hides a broken/offline fetch until
    then. ``fetch`` moves that download into an explicit, cache-able build step, and re-hashes every
    present file in full (it ignores verification stamps). With no model args it
    prefetches every installed model. Returns non-zero if ANY named/installed model's weights could not
    be made present, so a CI step fails loudly rather than deferring the failure to run time."""
    dispatch.MSG_PREFIX = "cm"
    targets = models or _installed_models(prefix)
    if not targets:
        _err(f"cm: no models installed in {prefix}")
        _err("  install one first, e.g.:  pixi add qwen2.5-0.5b")
        return 0
    failed = 0
    for model in targets:
        loaded = _load_pointer(prefix, model)
        if loaded is None:
            failed += 1
            continue
        ptr_path, pointer = loaded
        if not (pointer.get("files") or []):
            print(f"cm: {model} is gate/solve-only — no weights to fetch")
            continue
        weights = _ensure_present(ptr_path, prefix, model, full_verify=True)
        if weights is not None:
            print(f"cm: {model} weights present — {weights}")
        else:
            failed += 1
    return 1 if failed else 0


def _cmd_list(prefix: str, *, as_json: bool = False) -> int:
    try:
        result = inventory(prefix)
        if as_json:
            print(json.dumps(result))
            return 0
        models = result["models"]
        if not models:
            _err(f"cm: no models installed in {prefix}")
            _err("  install one first, e.g.:  pixi add qwen2.5-0.5b")
            return 0
        rows = [("MODEL", "FORMAT", "ENGINE", "TASK", "WEIGHTS")]
        for model in models:
            fmt = " ".join(x for x in (model["format"], model["quant"]) if x) or "?"
            if not model["weights_path"]:
                status = "solve-only"
            elif model["weights_present"]:
                status = "present"
            else:
                pointer_path = os.path.join(
                    prefix,
                    "share",
                    "conda-model",
                    model["model_id"],
                    "conda-model.json",
                )
                pointer = ensure.load_pointer(pointer_path)
                pointer_dir = os.path.dirname(pointer_path)
                status = (
                    "incomplete"
                    if any(
                        os.path.lexists(os.path.join(pointer_dir, file["filename"]))
                        for file in pointer["files"]
                    )
                    else "not fetched"
                )
            rows.append(
                (model["model_id"], fmt, model["engine"], model["task"], status)
            )
    except AppError as exc:
        _err(f"cm list: could not read installed models in {prefix}: {exc}")
        return 1
    except OSError:
        _err(
            f"cm list: could not read installed models in {prefix}; "
            "check that the environment is accessible and you have permission to read it."
        )
        return 1
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    return 0


def _cmd_run(
    prefix: str,
    model: str,
    prompt: str,
    extra: list[str],
    output: str | None = None,
) -> int:
    """ONE-SHOT run, dispatching on the pointer's engine/task (text-gen, text-to-image, ASR, vision)
    via the shared tables. This CLI takes prompt text positionally; --image/--audio inputs stay on
    the conda plugin (the pixi demo exercises text-gen). ``output`` is the PNG path (``-o``) for a
    text-to-image model."""
    dispatch.MSG_PREFIX = "cm"
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    try:
        handler = dispatch._run_handler_for(pointer, prefix)
    except EngineDescriptorError as exc:
        _err(f"cm: {exc}")
        return 1
    if handler is None:
        engine = pointer.get("engine", "")
        _err(
            f"cm: '{model}' has no run handler for {task} on {engine}. Inspect it with `cm list --json`."
        )
        return 1
    if task == decision.TASK:
        _err(
            f"cm: '{model}' is a decision model -- it takes a state and typed questions."
        )
        _err(f'  usage:  cm decide {model} "state" --choice ID=a,b,c')
        return 2
    if task == dispatch.TEXT_TO_IMAGE:
        if not prompt:
            _err(f"cm: '{model}' needs a prompt (it writes one image per run).")
            _err(f'  usage:  cm run {model} "a red fox in snow" [-o fox.png]')
            return 2
        weights = _ensure_present(ptr_path, prefix, model)
        if not weights:
            if weights is not None:
                _err(f"cm: model '{model}' declares no runnable weights")
            return 1
        try:
            return handler(prefix, weights, prompt, output, extra)
        except InvalidPromptError as exc:
            _err(f"cm run: {exc}")
            return 2
    if output is not None:
        _err(f"cm: -o/--output is only for text-to-image models; '{model}' is {task}.")
        return 2
    if task != "text-generation":
        _err(f"cm: '{model}' is a {task} model -- its file input (--image/--audio) is")
        _err(
            "  wired only in the conda plugin. Use `conda model run` for this model under conda."
        )
        return 1
    if not prompt:
        _err(f"cm: '{model}' needs a prompt (run is one-shot).")
        _err(f'  text:   cm run  {model} "your prompt"')
        _err(f"  chat:   cm chat {model}          (interactive session)")
        return 2

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"cm: model '{model}' declares no runnable weights")
        return 1
    try:
        return handler(prefix, weights, prompt, extra)
    except InvalidPromptError as exc:
        _err(f"cm run: {exc}")
        return 2


def _cmd_decide(prefix: str, model: str, tokens: list[str], extra: list[str]) -> int:
    """ONE decision: ``<state> [--choice/--score/--noul/--ask/--questions] [--json]``.

    Same order as every run path: resolve the handler, validate the request, THEN materialize the
    weights, so a typo in a question costs no download."""
    dispatch.MSG_PREFIX = "cm"
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    engine = pointer.get("engine", "")
    if task != decision.TASK:
        _err(f"cm: '{model}' is a {task} model, not a decision model.")
        _err(f'  usage:  cm run {model} "your prompt"')
        return 2
    try:
        handler = dispatch._run_handler_for(pointer, prefix)
    except EngineDescriptorError as exc:
        _err(f"cm: {exc}")
        return 1
    if handler is None:
        _err(f"cm: '{model}' (decision on '{engine}') has no decision run path here.")
        return 1
    try:
        request, as_json = decision.parse_cli(f"cm decide {model}", tokens)
        decision.check_limits(
            request,
            "systemone-server"
            if handler is dispatch._run_llamacpp_decision
            else "python",
        )
    except DecisionRequestError as exc:
        _err(f"cm decide: {exc}")
        _err(
            f'  usage:  cm decide {model} "state"|@file|- '
            "[--choice ID=a,b] [--score ID=lo,hi] [--noul ID=statement] "
            "[--ask ID=text] [--questions FILE] [--json]"
        )
        return 2

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"cm: model '{model}' declares no runnable weights")
        return 1
    try:
        if handler is dispatch._run_llamacpp_decision:
            try:
                llama_server.check_decision_engine_args(
                    weights, pointer.get("engine_args", [])
                )
            except DecisionEngineArgsError as exc:
                raise DecisionEngineArgsError(
                    f"{ptr_path}: {exc}", pointer_path=ptr_path, field=exc.field
                ) from exc
            except DecisionEngineError as exc:
                raise DecisionEngineError(
                    f"{ptr_path}: {exc}", context={"pointer_path": ptr_path}
                ) from exc
        return handler(
            prefix,
            weights,
            request,
            [*pointer.get("engine_args", []), *extra],
            as_json=as_json,
            model=pointer.get("model_id", model),
        )
    except DecisionRequestError as exc:
        _err(f"cm decide: {exc}")
        return 2
    except DecisionEngineError as exc:
        _err(f"cm decide: {exc}")
        return 1
    except DecisionResponseError as exc:
        _err(f"cm decide: the engine returned an unusable answer: {exc}")
        return 1


def _read_pointer_quietly(prefix: str, model: str) -> dict | None:
    """The installed model's pointer, or None if it cannot be read (the verb reports why)."""
    try:
        ensure.validate_path_component(model, "model name")
        path = os.path.join(prefix, "share", "conda-model", model, "conda-model.json")
        return ensure.load_pointer(path)
    except (OSError, ValueError):
        return None


def _pointer_task(prefix: str, model: str) -> str | None:
    """The installed model's task, or None if its pointer cannot be read (the verb reports why)."""
    pointer = _read_pointer_quietly(prefix, model)
    return None if pointer is None else pointer.get("task", "text-generation")


def _check_format(prefix: str, model: str, wanted: str) -> bool:
    """Whether the installed build of ``model`` has format ``wanted``.

    A package manager picks the build when it installs the model, so ``cm`` can't switch formats.
    On a mismatch this prints the installed format and how to install the wanted one, and returns
    False. An unreadable pointer passes, so the verb reports the real problem."""
    pointer = _read_pointer_quietly(prefix, model)
    if pointer is None:
        return True
    installed = pointer["format"].casefold()
    if installed == wanted:
        return True
    _err(
        f"cm: {model} is installed as {installed} {pointer['quant']}, not {wanted}. "
        "cm runs the installed build."
    )
    _err(
        f"  To use {wanted}, install `{model}[build={wanted}_*]` if this platform has that build,"
    )
    _err(f"  or run `conda model install {model} --format {wanted}`.")
    return False


def _cmd_chat(prefix: str, model: str, extra: list[str]) -> int:
    """INTERACTIVE chat REPL, dispatching to the engine's own REPL (llama.cpp / MLX) via the shared
    ``_ENGINE_CHAT`` table. vLLM and non-text models get an honest redirect, matching the plugin."""
    dispatch.MSG_PREFIX = "cm"
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    engine = pointer.get("engine", "")
    if task == decision.TASK:
        try:
            entry = serve_entry(prefix, dict(pointer, _pointer_path=ptr_path))
        except EngineDescriptorError as exc:
            _err(f"cm chat: {exc}")
            entry = None
        _err(f"cm: '{model}' is a decision model -- there's no chat mode.")
        _err(f'  one-shot:  cm decide {model} "state" --choice ID=a,b,c')
        if entry is not None:
            _err(f"  endpoint:  cm serve  {model}          (POST {entry['endpoint']})")
        return 2
    if task == dispatch.TEXT_TO_IMAGE:
        _err(f"cm: '{model}' is a text-to-image model -- there's no chat mode.")
        _err(f'  one-shot:  cm run {model} "a red fox in snow" [-o fox.png]')
        return 2
    if task != "text-generation":
        _err(f"cm: '{model}' is a {task} model -- there's no chat mode. Use `run`.")
        return 2
    try:
        handler = dispatch._chat_handler_for(pointer, prefix)
    except EngineDescriptorError as exc:
        _err(f"cm chat: {exc}")
        return 1
    if handler is None:
        try:
            can_serve = has_serve_path(prefix, dict(pointer, _pointer_path=ptr_path))
        except EngineDescriptorError as exc:
            _err(f"cm chat: {exc}")
            return 1
        _err(f"cm: the '{engine}' engine has no interactive REPL.")
        _err(f'  one-shot:  cm run   {model} "your prompt"')
        if can_serve:
            _err(f"  endpoint:  cm serve {model}")
        return 2

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"cm: model '{model}' declares no runnable weights")
        return 1
    return handler(prefix, weights, extra)


def _cmd_serve(
    prefix: str, model: str, host: str, port: str, api_key: str | None, extra: list[str]
) -> int:
    """Serve the model using its installed engine descriptor."""
    dispatch.MSG_PREFIX = "cm"
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    engine = pointer.get("engine", "")
    pointer = dict(pointer, _pointer_path=ptr_path)
    try:
        entry = serve_entry(prefix, pointer)
    except EngineDescriptorError as exc:
        _err(f"cm serve: {exc}")
        return 1
    if entry is None:
        _err(f"cm: '{model}' ({task} on '{engine}') has no serve path here.")
        _err(
            "  Serving is wired for text-generation (llama.cpp, MLX, vLLM; OpenAI-compatible)"
        )
        _err("  and decision (llamacpp-engine; /v1/systemone).")
        if task == dispatch.TEXT_TO_IMAGE:
            _err(f'  one-shot:  cm run {model} "a red fox in snow" [-o fox.png]')
        return 1

    try:
        check_serve_auth(pointer, entry, api_key)
    except EngineDescriptorError as exc:
        _err(f"cm serve: {exc}")
        return 1
    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"cm: model '{model}' declares no runnable weights")
        return 1
    try:
        return dispatch.serve_model(prefix, pointer, host, port, api_key, extra)
    except (DecisionEngineError, EngineDescriptorError) as exc:
        _err(f"cm serve: {exc}")
        return 1


def _split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split argv on the first standalone ``--`` -> (before, after). Post-``--`` tokens are forwarded
    verbatim to the engine binary, matching the plugin's ``--`` passthrough convention."""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


_USAGE = (
    "usage: cm <verb> ...  (verbs: list, fetch, run, decide, chat, serve, gc)\n"
    "  cm list [--json]          list installed models without fetching weights\n"
    "  cm fetch [model ...]      prefetch weights now (CI), no args = all installed\n"
    '  cm run   <model> "prompt" [--verbose] [--format F] [-- native-engine-flags]\n'
    "           (--verbose: raw engine output instead of the adapter's one-line progress)\n"
    "           (--format F: stop unless the installed build has format F, such as gguf or mlx)\n"
    '  cm run   <image-model> "prompt" [-o out.png] [-- --seed N --steps N --width W --height H]\n'
    "           (text-to-image models write one PNG and print its path)\n"
    '  cm decide <model> "state"|@file|- [--choice ID=a,b,c] [--score ID=low,high]\n'
    '           [--noul ID="statement"] [--ask ID="instructions"] [--questions FILE] [--json]\n'
    "           (decision models; `cm run` on one takes the same arguments)\n"
    "  cm chat  <model>          [-- native-engine-flags]\n"
    "  cm serve <model> [--host H] [--port P] [--api-key K] [-- flags]\n"
    "  cm gc [prefix]            (reclaim unreferenced cached weights)"
)


def _parse_serve_opts(tokens: list[str]) -> tuple[str, dict]:
    """Pull --host/--port/--api-key out of the pre-`--` tokens for ``serve``; the first remaining
    positional is the model. Kept deliberately tiny (no argparse) so the CLI stays dependency-free."""
    opts = {"host": "127.0.0.1", "port": "8080", "api_key": None}
    rest: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "--host" and i + 1 < len(tokens):
            opts["host"] = tokens[i + 1]
            i += 2
            continue
        if t == "--port" and i + 1 < len(tokens):
            opts["port"] = tokens[i + 1]
            i += 2
            continue
        if t == "--api-key" and i + 1 < len(tokens):
            opts["api_key"] = tokens[i + 1]
            i += 2
            continue
        rest.append(t)
        i += 1
    model = rest[0] if rest else ""
    return model, opts


def main(argv: list[str] | None = None) -> int:
    dispatch.MSG_PREFIX = "cm"
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    if not argv:
        _err(_USAGE)
        return 2

    verb = argv[0]

    if verb == "list":
        if argv[1:] not in ([], ["--json"]):
            _err("usage: cm list [--json]")
            return 2
        return _cmd_list(_self_prefix(), as_json=argv[1:] == ["--json"])

    # `cm gc [prefix]` -> manual cache reclaim (pixi has no uninstall hook).
    # Resolve the prefix HERE (via CONDA_MODEL_PREFIX / the bin-adjacent walk) rather than letting
    # gc re-derive it: gc's module-relative walk lands in `<prefix>/lib` under the deep
    # lib/pythonX.Y/site-packages layout, one level short of the env root, so it would reap nothing.
    if verb == "gc":
        from . import gc

        return gc._main(argv[1:] or [_self_prefix()])

    # `cm fetch [model ...]` -> prefetch weights now (CI), no exec. No `--` passthrough: it
    # runs no engine binary, so every arg is a model id.
    if verb == "fetch":
        return _cmd_fetch(_self_prefix(), argv[1:])

    if verb not in ("run", "decide", "chat", "serve"):
        _err(f"cm: unknown verb {verb!r}")
        _err(_USAGE)
        return 2

    before, extra = _split_passthrough(argv[1:])
    prefix = _self_prefix()

    if verb == "serve":
        model, opts = _parse_serve_opts(before)
        if not model:
            _err("usage: cm serve <model> [--host H] [--port P] [--api-key K]")
            return 2
        return _cmd_serve(
            prefix, model, opts["host"], opts["port"], opts["api_key"], extra
        )

    if not before:
        _err(f"usage: cm {verb} <model> ...")
        return 2
    model = before[0]

    if verb == "chat":
        return _cmd_chat(prefix, model, extra)

    # run/decide: remaining pre-`--` tokens are the input, minus our own `--verbose` and
    # `--format` flags.
    words = before[1:]
    if "--verbose" in words:
        words = [word for word in words if word != "--verbose"]
        os.environ[dispatch.VERBOSE_ENV] = "1"
    try:
        words, wanted = _take_format(words)
    except ValueError as exc:
        _err(f"cm {verb}: {exc}")
        return 2
    if wanted is not None and not _check_format(prefix, model, wanted):
        return 1
    task = _pointer_task(prefix, model)
    if verb == "decide" or task == decision.TASK:
        return _cmd_decide(prefix, model, words, extra)
    if task == dispatch.TEXT_TO_IMAGE:
        try:
            words, output = _take_output(words)
        except ValueError as exc:
            _err(f"cm run: {exc}")
            return 2
        return _cmd_run(prefix, model, " ".join(words), extra, output=output)
    return _cmd_run(prefix, model, " ".join(words), extra)


def _take_format(words: list[str]) -> tuple[list[str], str | None]:
    """Pull ``--format F`` / ``--format=F`` out of a run's words, lowercased.

    Raises ``ValueError`` for a missing or repeated value."""
    rest: list[str] = []
    wanted: str | None = None
    i = 0
    while i < len(words):
        word = words[i]
        if word == "--format":
            if i + 1 >= len(words) or not words[i + 1].strip():
                raise ValueError("--format needs a format, such as gguf or mlx")
            value = words[i + 1]
            i += 2
        elif word.startswith("--format="):
            value = word.split("=", 1)[1]
            if not value.strip():
                raise ValueError("--format needs a format, such as gguf or mlx")
            i += 1
        else:
            rest.append(word)
            i += 1
            continue
        if wanted is not None:
            raise ValueError("give --format once")
        wanted = value.strip().casefold()
    return rest, wanted


def _take_output(words: list[str]) -> tuple[list[str], str | None]:
    """Pull ``-o PATH`` / ``--output PATH`` / ``--output=PATH`` out of a text-to-image run's words.

    Only consulted for text-to-image models, so a text prompt that happens to contain ``-o`` keeps
    its words. Raises ``ValueError`` for a missing or repeated value."""
    rest: list[str] = []
    output: str | None = None
    i = 0
    while i < len(words):
        word = words[i]
        value = None
        if word in ("-o", "--output"):
            if i + 1 >= len(words) or not words[i + 1]:
                raise ValueError(f"{word} needs a file path")
            value = words[i + 1]
            i += 2
        elif word.startswith("--output="):
            value = word.split("=", 1)[1]
            if not value:
                raise ValueError("--output needs a file path")
            i += 1
        else:
            rest.append(word)
            i += 1
            continue
        if output is not None:
            raise ValueError("give -o/--output once")
        output = value
    return rest, output


if __name__ == "__main__":
    raise SystemExit(main())
