"""Errors whose messages may cross the HTTP boundary. Use only application-owned text."""


class InputError(ValueError):
    """The student can correct the request or choose a different action."""


class ServiceError(RuntimeError):
    """A safe explanation of an unavailable operation."""
