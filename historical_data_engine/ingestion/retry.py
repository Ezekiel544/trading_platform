"""
Generic retry-with-backoff decorator. Not IQ Option-specific -- this is
plain resilience engineering that wraps any flaky call (network
request, unstable connection, rate-limited endpoint) regardless of what
protocol is underneath it.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger("iqoption")


def retry_with_backoff(
    max_attempts: int = 5,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
):
    """Retries the wrapped call up to `max_attempts` times, with
    exponential backoff (base_delay * 2^attempt, capped at
    `max_delay_seconds`) between attempts. Logs every retry and the
    final failure. Re-raises the last exception if all attempts fail."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise
                    delay = min(base_delay_seconds * (2 ** (attempt - 1)), max_delay_seconds)
                    logger.warning(
                        f"{func.__name__} attempt {attempt}/{max_attempts} failed ({e}), "
                        f"retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)
            raise last_exception  # pragma: no cover -- unreachable, satisfies type checkers
        return wrapper
    return decorator