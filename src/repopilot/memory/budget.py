"""Shared per-request limits for memory processing, independent of compaction."""

DEFAULT_CONTEXT_TOKENS = 64000
CONTEXT_SAFETY_TOKENS = 1024


def output_limit(requested: int, window: int) -> int:
    """Adapt output reservations to smaller windows, retaining room for input."""
    if type(window) is not int or window <= 0:
        raise ValueError("Memory context window must be a positive integer")
    return min(requested, max(1, window // 4))


def input_limit(requested: int, output: int, window: int) -> int:
    # May be nonpositive: callers must fail closed before sending a request.
    return min(requested, window - output - CONTEXT_SAFETY_TOKENS)
