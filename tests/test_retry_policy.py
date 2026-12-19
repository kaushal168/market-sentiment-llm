"""Unit tests for client-side exponential backoff retry logic."""

import asyncio
import pytest

from retry_policy import (
    RetryConfig,
    compute_backoff_delay,
    is_transient_error,
    retry_async,
)


class DummyApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_is_transient_error_classification() -> None:
    assert is_transient_error(DummyApiError("rate limit", status_code=429)) is True
    assert is_transient_error(DummyApiError("unavailable", status_code=503)) is True
    assert is_transient_error(DummyApiError("internal", status_code=500)) is True
    assert is_transient_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_transient_error(Exception("503 Service Unavailable")) is True

    assert is_transient_error(DummyApiError("bad request", status_code=400)) is False
    assert is_transient_error(DummyApiError("unauthorized", status_code=401)) is False
    assert is_transient_error(ValueError("invalid schema field")) is False


def test_compute_backoff_delay_with_cap_and_jitter() -> None:
    cfg = RetryConfig(
        max_attempts=5,
        initial_delay_s=1.0,
        max_delay_s=5.0,
        backoff_multiplier=2.0,
        jitter_ratio=0.5,
    )
    fixed_rng = lambda low, high: high  # noqa: E731
    assert compute_backoff_delay(0, cfg, rng=fixed_rng) == pytest.approx(1.5)
    assert compute_backoff_delay(1, cfg, rng=fixed_rng) == pytest.approx(3.0)
    assert compute_backoff_delay(2, cfg, rng=fixed_rng) == pytest.approx(5.0)


def test_retry_async_recovers_from_transient_429_and_503() -> None:
    calls = 0
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    async def flaky_op() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise DummyApiError("429 RESOURCE_EXHAUSTED", status_code=429)
        if calls == 2:
            raise DummyApiError("503 Service Unavailable", status_code=503)
        return "ok"

    cfg = RetryConfig(
        max_attempts=4,
        initial_delay_s=0.5,
        max_delay_s=10.0,
        backoff_multiplier=2.0,
        jitter_ratio=0.0,
    )
    result = asyncio.run(retry_async(flaky_op, config=cfg, sleep_fn=fake_sleep))
    assert result == "ok"
    assert calls == 3
    assert delays == [0.5, 1.0]


def test_retry_async_fails_fast_on_non_transient_error() -> None:
    calls = 0
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    async def bad_request_op() -> str:
        nonlocal calls
        calls += 1
        raise DummyApiError("400 INVALID_ARGUMENT", status_code=400)

    cfg = RetryConfig(max_attempts=4, initial_delay_s=0.5, jitter_ratio=0.0)
    with pytest.raises(DummyApiError):
        asyncio.run(retry_async(bad_request_op, config=cfg, sleep_fn=fake_sleep))

    assert calls == 1
    assert delays == []


def test_retry_async_raises_after_max_attempts() -> None:
    calls = 0
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    async def always_429() -> str:
        nonlocal calls
        calls += 1
        raise DummyApiError("429 RESOURCE_EXHAUSTED", status_code=429)

    cfg = RetryConfig(max_attempts=3, initial_delay_s=0.25, backoff_multiplier=2.0, jitter_ratio=0.0)
    with pytest.raises(DummyApiError):
        asyncio.run(retry_async(always_429, config=cfg, sleep_fn=fake_sleep))

    assert calls == 3
    assert delays == [0.25, 0.5]
