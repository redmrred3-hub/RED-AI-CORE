"""Structured exception hierarchy for RED AI CORE."""


class RedAIError(RuntimeError):
    """Base exception for all RED AI subsystems."""

    def __init__(self, message: str, code: str = "RED_AI_ERROR", recoverable: bool = False, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.recoverable = recoverable
        self.details = details or {}


class ConfigError(RedAIError):
    pass


class DependencyError(RedAIError):
    pass


class GPUConstraintError(RedAIError):
    pass


class DatasetMissingError(RedAIError):
    pass


class ModelLoadError(RedAIError):
    pass


class GenerationError(RedAIError):
    pass


class ValidationError(RedAIError):
    pass


class SecurityError(RedAIError):
    pass


class BlenderConnectionError(RedAIError):
    pass
