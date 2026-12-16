"""Public errors raised by pointer parsing and weight materialization."""


class AppError(Exception):
    code = "app_error"

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.message = message
        self.context = dict(context or {})
        super().__init__(message)


class PointerValidationError(AppError, ValueError):
    """The pointer does not satisfy the supported on-disk contract."""

    code = "invalid_pointer"


class ModelMaterializationError(AppError, RuntimeError):
    """Declared model files could not be completely materialized."""


class InsufficientDiskSpaceError(ModelMaterializationError):
    """A derived artifact does not fit on the filesystem that holds it.

    Generic on purpose: engine adapters raise it from their disk preflight (AirLLM's layer split).
    """

    def __init__(self, path: str, needed_bytes: int, free_bytes: int) -> None:
        self.path = path
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes
        super().__init__(
            f"not enough free disk space to split the model into layer shards under {path}: "
            f"need {_gib(needed_bytes)}, {_gib(free_bytes)} free. Free up space, or point "
            f"CONDA_MODEL_CACHE at a larger filesystem."
        )


class InvalidPromptError(AppError, ValueError):
    """A prompt cannot be handed to an engine binary.

    Prompts travel on the engine's argv, and an OS argument string cannot hold a NUL byte. A NUL in a
    prompt almost always means binary data leaked into it (for example a binary file read as text).
    """

    def __init__(self, engine_binary: str) -> None:
        self.engine_binary = engine_binary
        super().__init__(
            f"the prompt contains a NUL byte (\\x00), so it cannot be passed to {engine_binary}. "
            "This usually means binary data, such as a file read as text, ended up in the prompt."
        )


class DecisionRequestError(AppError, ValueError):
    """A decision request (state + typed questions) is malformed; the message says how to fix it."""


class DecisionResponseError(AppError, ValueError):
    """A decision engine returned a response that does not answer the request it was given."""


class DecisionEngineError(AppError, RuntimeError):
    """A decision engine could not answer: it is missing, failed to start, crashed, or the
    installed weights are not a decision model. The message names the cause and, where the engine
    printed one, the tail of its own log."""


class DecisionEngineArgsError(DecisionEngineError):
    code = "invalid_decision_engine_args"

    def __init__(
        self, message: str, *, pointer_path: str | None = None, field: str | None = None
    ) -> None:
        self.pointer_path = pointer_path
        self.field = field
        super().__init__(
            message, context={"pointer_path": pointer_path, "field": field}
        )


class EngineDescriptorError(AppError):
    code = "invalid_engine_descriptor"

    def __init__(
        self,
        message: str,
        *,
        engine: str | None = None,
        pointer_path: str | None = None,
    ) -> None:
        self.engine = engine
        self.pointer_path = pointer_path
        super().__init__(
            message, context={"engine": engine, "pointer_path": pointer_path}
        )


def _gib(size: int) -> str:
    return f"{size / 1024**3:.1f} GiB"
