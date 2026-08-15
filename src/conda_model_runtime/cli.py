"""``conda-model`` -- the pixi-side (activation-independent) run/chat/serve verb.

conda users get ``conda model run|chat|serve`` from the plugin. pixi runs no conda plugin, so this
``$PREFIX/bin/conda-model`` script is the equivalent entry point under pixi. It mirrors the plugin
verb-for-verb so a ``pixi.toml`` task alias (``model = "conda-model"``) reads exactly like the
conda side::

    pixi run model fetch [model ...]           # prefetch weights now (CI); no args = all installed
    pixi run model run   <model> "prompt"     # one-shot inference
    pixi run model chat  <model>               # interactive REPL
    pixi run model serve <model>               # OpenAI-compatible HTTP endpoint
    pixi run model gc                          # reclaim unreferenced cached weights (pixi has no hook)

Mechanism, shared with the plugin so it cannot drift:

  1. derive the env PREFIX from this script's OWN location (``<prefix>/bin/conda-model``) -- NOT
     from PATH or CONDA_PREFIX, so it works whether or not any env is "activated" (pixi does not
     activate in the conda sense; the wrapper passes the resolved prefix via ``CONDA_MODEL_PREFIX``);
  2. read the model's per-env ``conda-model.json`` pointer (laid down as package content);
  3. call ``ensure_weights`` -- lazy, check-first materialization on first use;
  4. hand off via ``conda_model_runtime.dispatch`` to the engine's OWN binary at ``<prefix>/bin/``.

Step 4 is THE SAME code the plugin's ``conda model`` verb uses (``dispatch``), so run/chat/serve
behave identically on both sides -- including the llama-cli banner strip and the MLX chat REPL.

SCOPE / ASYMMETRY WITH THE PLUGIN (documented on purpose): the shared dispatch tables cover
text-generation (llama.cpp, MLX, vLLM), plus speech-to-text and vision on the run path. The plugin
additionally carries ``search``/``list``/``info`` introspection (repodata + pointer readers that are
genuinely conda-flavored). This CLI stays a thin run/chat/serve/gc front end; a model whose task is
not wired prints an honest message rather than crashing. Weight fetching -- the load-bearing
cross-manager piece -- is identical on both sides (``ensure_weights``).
"""

from __future__ import annotations

import glob
import os
import sys

from . import dispatch, ensure
from .exceptions import ModelMaterializationError, PointerValidationError

# Diagnostics from the shared handlers should name the verb the pixi user typed.
dispatch.MSG_PREFIX = "conda-model"


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _self_prefix() -> str:
    """The env prefix. The ``conda-model`` wrapper resolves it from its own ``<prefix>/bin/``
    location and passes it via ``CONDA_MODEL_PREFIX`` -- authoritative, and necessary because under
    ``python -m`` ``sys.argv[0]`` is the module file (inside site-packages), NOT the bin script, so
    walking up from argv would land in ``site-packages``. Fall back to the argv walk for a direct
    ``python cli.py`` invocation (where argv[0] IS a bin-adjacent path)."""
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
        _err(f"conda-model: invalid model name {model!r}: {exc}")
        return None
    base = os.path.join(prefix, "share", "conda-model")
    ptr_path = os.path.join(base, model, "conda-model.json")
    if not os.path.isfile(ptr_path):
        _err(f"conda-model: no installed model named '{model}' in {prefix}")
        installed = sorted(
            os.path.basename(os.path.dirname(p))
            for p in glob.glob(os.path.join(base, "*", "conda-model.json"))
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
        _err(f"conda-model: could not read pointer {ptr_path} ({exc})")
        return None


def _ensure_present(ptr_path: str, prefix: str, model: str) -> str | None:
    """Return fully verified weights, or render one materialization failure."""
    try:
        return ensure.ensure_weights(ptr_path, prefix)
    except (
        PointerValidationError,
        ModelMaterializationError,
        OSError,
    ) as exc:
        _err(f"conda-model: failed to materialize weights for '{model}': {exc}")
        return None


def _installed_models(prefix: str) -> list[str]:
    """Every installed model id (the on-disk dir name under share/conda-model), sorted."""
    base = os.path.join(prefix, "share", "conda-model")
    return sorted(
        os.path.basename(os.path.dirname(p))
        for p in glob.glob(os.path.join(base, "*", "conda-model.json"))
    )


def _cmd_fetch(prefix: str, models: list[str]) -> int:
    """Prefetch weights WITHOUT running -- the CI / warm-the-cache verb (fetch now, run later).

    ``run``/``chat``/``serve`` materialize lazily on first use, which is wrong for CI: it puts a
    multi-GB download on the critical path of the first request and hides a broken/offline fetch until
    then. ``fetch`` moves that download into an explicit, cache-able build step. With no model args it
    prefetches every installed model. Returns non-zero if ANY named/installed model's weights could not
    be made present, so a CI step fails loudly rather than deferring the failure to run time."""
    targets = models or _installed_models(prefix)
    if not targets:
        _err(f"conda-model: no models installed in {prefix}")
        _err("  install one first, e.g.:  pixi add qwen2.5-0.5b-gguf")
        return 0
    failed = 0
    for model in targets:
        loaded = _load_pointer(prefix, model)
        if loaded is None:
            failed += 1
            continue
        ptr_path, pointer = loaded
        if not (pointer.get("files") or []):
            print(f"conda-model: {model} is gate/solve-only — no weights to fetch")
            continue
        weights = _ensure_present(ptr_path, prefix, model)
        if weights is not None:
            print(f"conda-model: {model} weights present — {weights}")
        else:
            failed += 1
    return 1 if failed else 0


def _cmd_run(prefix: str, model: str, prompt: str, extra: list[str]) -> int:
    """ONE-SHOT run, dispatching on the pointer's engine/task (text-gen, ASR, vision) via the shared
    tables. This CLI takes prompt text positionally; --image/--audio inputs stay on the conda plugin
    (the pixi demo exercises text-gen)."""
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    handler = dispatch._run_handler_for(pointer)
    if handler is None:
        engine = pointer.get("engine", "")
        _err(
            f"conda-model: '{model}' ({task} on '{engine}') is not wired for this CLI."
        )
        _err(
            "  This pixi-side runner covers text-generation (llama.cpp, MLX, vLLM). For ASR/vision"
        )
        _err(
            "  file inputs or introspection use the conda-model plugin's `conda model` verb."
        )
        return 1
    if task != "text-generation":
        _err(
            f"conda-model: '{model}' is a {task} model -- its file input (--image/--audio) is"
        )
        _err(
            "  wired only in the conda plugin. Use `conda model run` for this model under conda."
        )
        return 1
    if not prompt:
        _err(f"conda-model: '{model}' needs a prompt (run is one-shot).")
        _err(f'  text:   conda-model run  {model} "your prompt"')
        _err(f"  chat:   conda-model chat {model}          (interactive session)")
        return 2

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"conda-model: model '{model}' declares no runnable weights")
        return 1
    return handler(prefix, weights, prompt, extra)


def _cmd_chat(prefix: str, model: str, extra: list[str]) -> int:
    """INTERACTIVE chat REPL, dispatching to the engine's own REPL (llama.cpp / MLX) via the shared
    ``_ENGINE_CHAT`` table. vLLM and non-text models get an honest redirect, matching the plugin."""
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    engine = pointer.get("engine", "")
    if task != "text-generation":
        _err(
            f"conda-model: '{model}' is a {task} model -- there's no chat mode; use `run`."
        )
        return 2
    handler = dispatch._ENGINE_CHAT.get(engine)
    if handler is None:
        _err(f"conda-model: the '{engine}' engine has no interactive REPL.")
        _err(f'  one-shot:  conda-model run   {model} "your prompt"')
        _err(f"  endpoint:  conda-model serve {model}")
        return 2

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"conda-model: model '{model}' declares no runnable weights")
        return 1
    return handler(prefix, weights, extra)


def _cmd_serve(
    prefix: str, model: str, host: str, port: str, api_key: str | None, extra: list[str]
) -> int:
    """Serve the model over an OpenAI-compatible endpoint via the shared ``_ENGINE_SERVERS`` table."""
    loaded = _load_pointer(prefix, model)
    if loaded is None:
        return 1
    ptr_path, pointer = loaded

    task = pointer.get("task", "text-generation")
    engine = pointer.get("engine", "")
    handler = dispatch._serve_handler_for(pointer)
    if handler is None:
        _err(f"conda-model: '{model}' ({task} on '{engine}') has no serve path here.")
        _err(
            "  Serving is text-generation only and is wired for llama.cpp, MLX, and vLLM."
        )
        return 1

    weights = _ensure_present(ptr_path, prefix, model)
    if not weights:
        if weights is not None:
            _err(f"conda-model: model '{model}' declares no runnable weights")
        return 1
    return handler(prefix, weights, host, port, api_key, extra)


def _split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split argv on the first standalone ``--`` -> (before, after). Post-``--`` tokens are forwarded
    verbatim to the engine binary, matching the plugin's ``--`` passthrough convention."""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


_USAGE = (
    "usage: conda-model <verb> ...  (verbs: fetch, run, chat, serve, gc)\n"
    "  conda-model fetch [model ...]      prefetch weights now (CI); no args = all installed\n"
    '  conda-model run   <model> "prompt" [-- native-engine-flags]\n'
    "  conda-model chat  <model>          [-- native-engine-flags]\n"
    "  conda-model serve <model> [--host H] [--port P] [--api-key K] [-- flags]\n"
    "  conda-model gc [prefix]            (reclaim unreferenced cached weights)"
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
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        _err(_USAGE)
        return 2

    verb = argv[0]

    # `conda-model gc [prefix]` -> manual cache reclaim (pixi has no uninstall hook).
    # Resolve the prefix HERE (via CONDA_MODEL_PREFIX / the bin-adjacent walk) rather than letting
    # gc re-derive it: gc's module-relative walk lands in `<prefix>/lib` under the deep
    # lib/pythonX.Y/site-packages layout, one level short of the env root, so it would reap nothing.
    if verb == "gc":
        from . import gc

        return gc._main(argv[1:] or [_self_prefix()])

    # `conda-model fetch [model ...]` -> prefetch weights now (CI), no exec. No `--` passthrough: it
    # runs no engine binary, so every arg is a model id.
    if verb == "fetch":
        return _cmd_fetch(_self_prefix(), argv[1:])

    if verb not in ("run", "chat", "serve"):
        _err(f"conda-model: unknown verb {verb!r}")
        _err(_USAGE)
        return 2

    before, extra = _split_passthrough(argv[1:])
    prefix = _self_prefix()

    if verb == "serve":
        model, opts = _parse_serve_opts(before)
        if not model:
            _err("usage: conda-model serve <model> [--host H] [--port P] [--api-key K]")
            return 2
        return _cmd_serve(
            prefix, model, opts["host"], opts["port"], opts["api_key"], extra
        )

    if not before:
        _err(f"usage: conda-model {verb} <model> ...")
        return 2
    model = before[0]

    if verb == "chat":
        return _cmd_chat(prefix, model, extra)

    # run: remaining pre-`--` tokens are the prompt.
    prompt = " ".join(before[1:])
    return _cmd_run(prefix, model, prompt, extra)


if __name__ == "__main__":
    raise SystemExit(main())
