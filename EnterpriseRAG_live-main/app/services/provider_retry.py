from __future__ import annotations

import logging
import time
from collections.abc import Callable

_MAX_ATTEMPTS = 4
logger = logging.getLogger(__name__)


def retry_rate_limited_call[T](operation: Callable[[], T], operation_name: str) -> T:
    """Retry a provider operation after recognized rate-limit responses.

    Args:
        operation: Zero-argument callable that performs one provider request.
        operation_name: Human-readable label included in retry log messages.

    Returns:
        The operation's result on its first successful attempt.

    Raises:
        Exception: Immediately for non-rate-limit failures, or after the final
            failed attempt.

    """
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return operation()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            if status not in (429, "429", "RESOURCE_EXHAUSTED") or attempt == _MAX_ATTEMPTS - 1:
                raise

            delay_seconds = 2**attempt
            logger.warning(
                "%s rate-limited; retrying attempt %s/%s in %s seconds",
                operation_name,
                attempt + 2,
                _MAX_ATTEMPTS,
                delay_seconds,
            )
            time.sleep(delay_seconds)

    raise RuntimeError("Rate-limit retry loop exited unexpectedly")
