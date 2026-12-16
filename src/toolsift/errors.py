"""Errors that say what happened and how to fix it."""


class ToolsiftError(Exception):
    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message} ({self.hint})" if self.hint else self.message


class ConfigError(ToolsiftError):
    """A setting is missing, mistyped or out of range."""


class DeniedToolError(ToolsiftError):
    """`tool_choice` names a tool the deny list blocks."""
