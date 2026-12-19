"""Client-side exponential backoff retry utilities for transient Gemini/ADK errors."""

import asyncio
from dataclasses import dataclass
import random
from typing import Awaitable, Callable, Optional, TypeVar

T = TypeVar("T")

RETRYABLE_STATUS_CODES = (408, 429, 500, 502, 503, 504)


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for exponential backoff retries."""

    max_attempts: int = 5
    initial_delay_s: float = 1.0
    max_delay_s: float = 30.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.2


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Extract an HTTP or gRPC-mapped status code from an exception if present."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def is_transient_error(exc: BaseException) -> bool:
    """Return True for rate-limit (429 RESOURCE_EXHAUSTED) and 5xx server errors."""
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code == 429 or status_code == 408 or 500 <= status_code < 600:
            return True
        if 400 <= status_code < 500:
            return False

    message = str(exc).upper()
    transient_markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE LIMIT",
        "TOO MANY REQUESTS",
        "500 INTERNAL",
        "502 BAD GATEWAY",
        "503 SERVICE UNAVAILABLE",
        "504 GATEWAY TIMEOUT",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "TIMED OUT",
    )
    return any(marker in message for marker in transient_markers)


def compute_backoff_delay(
    attempt_index: int,
    config: RetryConfig,
    rng: Optional[Callable[[float, float], float]] = None,
) -> float:
    """Compute capped exponential backoff with optional jitter for 0-based attempt_index."""
    base = config.initial_delay_s * (config.backoff_multiplier ** attempt_index)
    capped = min(base, config.max_delay_s)
    if config.jitter_ratio <= 0.0:
        return capped
    uniform = rng or random.uniform
    jitter = uniform(0.0, capped * config.jitter_ratio)
    return min(capped + jitter, config.max_delay_s)


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    config: Optional[RetryConfig] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Optional[Callable[[float, float], float]] = None,
) -> T:
    """Execute an async operation with exponential backoff on transient API errors."""
    cfg = config or RetryConfig()
    if cfg.max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_exc: Optional[BaseException] = None
    for attempt in range(cfg.max_attempts):
        try:
            return await operation()
        except Exception as exc:
            last_exc = exc
            is_last = attempt >= cfg.max_attempts - 1
            if is_last or not is_transient_error(exc):
                raise
            delay = compute_backoff_delay(attempt, cfg, rng=rng)
            await sleep_fn(delay)

    assert last_exc is not None
    raise last_exc
