"""Public errors raised by pointer parsing and weight materialization."""


class PointerValidationError(ValueError):
    """The pointer does not satisfy the supported on-disk contract."""


class ModelMaterializationError(RuntimeError):
    """Declared model files could not be completely materialized."""
