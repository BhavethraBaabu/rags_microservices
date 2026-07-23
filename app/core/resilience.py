"""Resilience primitives: circuit breaker and retry with exponential backoff.

These wrap every outbound call (embedding provider, LLM, vector store) so a
slow or failing dependency degrades gracefully instead of cascading.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"          # normal operation
    OPEN = "open"              # failing, reject immediately
    HALF_OPEN = "half_open"    # probing for recovery


class CircuitOpenError(RuntimeError):
    """Raised when the circuit is open and the call is rejected outright."""


@dataclass
class CircuitBreaker:
    """Trips after `failure_threshold` consecutive failures.

    Stays OPEN for `recovery_timeout` seconds, then allows a single probe
    (HALF_OPEN). A successful probe closes the circuit; a failed probe
    re-opens it.
    """

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    name: str = "default"

    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)

    @property
    def state(self) -> CircuitState:
        if self._state is CircuitState.OPEN and self._opened_at is not None:
            if time.monotonic() - self._opened_at >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
        return self._state

    def _on_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._state = CircuitState.CLOSED

    def _on_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        if self.state is CircuitState.OPEN:
            raise CircuitOpenError(f"circuit '{self.name}' is open")
        try:
            result = await fn()
        except Exception:
            self._on_failure()
            raise
        else:
            self._on_success()
            return result


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 0.2,
    max_delay: float = 5.0,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Retry with exponential backoff and full jitter.

    Jitter matters: without it, N clients that fail simultaneously all retry
    at the same instant and stampede the recovering dependency.
    """
    last_exc: Exception | None = None

    for attempt in range(attempts):
        try:
            return await fn()
        except retry_on as exc:  # noqa: PERF203
            last_exc = exc
            if attempt == attempts - 1:
                break
            delay = min(base_delay * (2**attempt), max_delay)
            if jitter:
                delay = random.uniform(0, delay)
            await asyncio.sleep(delay)

    assert last_exc is not None
    raise last_exc
