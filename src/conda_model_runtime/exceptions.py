"""Public errors raised by pointer parsing and weight materialization."""


class PointerValidationError(ValueError):
    """The pointer does not satisfy the supported on-disk contract."""


class ModelMaterializationError(RuntimeError):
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


class DecisionRequestError(ValueError):
    """A decision request (state + typed questions) is malformed; the message says how to fix it."""


class DecisionResponseError(ValueError):
    """A decision engine returned a response that does not answer the request it was given."""


def _gib(size: int) -> str:
    return f"{size / 1024**3:.1f} GiB"
