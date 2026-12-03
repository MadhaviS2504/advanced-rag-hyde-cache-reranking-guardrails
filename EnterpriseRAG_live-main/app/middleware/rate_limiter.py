"""Redis-backed sliding-window rate limiting helpers."""

import time

from upstash_redis import Redis

from app.config import settings

# Reuse the Redis connection across checks in this process.
_redis_client: Redis | None = None


def get_redis_client() -> Redis:
    """Return the shared Upstash Redis client, creating it on first use."""
    global _redis_client
    if _redis_client is None:
        _redis_client = Redis(
            url=settings.upstash_redis_url,
            token=settings.upstash_redis_token,
        )
    return _redis_client


class RateLimiter:
    """Check request limits using timestamped Redis sorted-set entries."""

    def __init__(self, max_requests: int, window_seconds: int = 60):
        """Set the maximum request count and rolling window duration."""
        self.max_requests = max_requests
        self.window_seconds = window_seconds

    def is_allowed(self, key: str) -> tuple[bool, int, int]:
        """Record a request and return ``(allowed, remaining, request_count)``.

        Entries at or before the window cutoff are removed before counting.
        The current request is added before the count, so it is included in
        both the limit decision and the returned request count. The Redis
        pipeline groups cleanup, recording, counting, and key expiry together.
        """
        client = get_redis_client()
        now = time.time()
        window_start = now - self.window_seconds

        pipe = client.pipeline()
        # Keep only timestamps from the active rolling window.
        pipe.zremrangebyscore(key, 0, window_start)
        # Use the request timestamp as both the sorted-set member and score.
        pipe.zadd(key, {str(now): now})
        pipe.zcard(key)
        # Expire inactive keys so old rate-limit data is eventually discarded.
        pipe.expire(key, self.window_seconds)
        results = pipe.exec()

        request_count: int = results[2]  # type: ignore[assignment]
        remaining = max(0, self.max_requests - request_count)
        allowed = request_count <= self.max_requests

        return allowed, remaining, request_count


def is_allowed_ip(ip: str, route: str, limit: int, window_seconds: int) -> tuple[bool, int, int]:
    """Apply a separate rate limit for the given client IP and route."""
    limiter = RateLimiter(max_requests=limit, window_seconds=window_seconds)
    key = f"rate_limit:ip:{ip}:{route}"
    return limiter.is_allowed(key)


def is_allowed_user(
    user_id: str, limit: int = 20, window_seconds: int = 60
) -> tuple[bool, int, int]:
    """Apply a rate limit keyed to a user ID.

    Defaults to 20 requests per 60 seconds. Returns the same
    ``(allowed, remaining, request_count)`` tuple as :meth:`RateLimiter.is_allowed`.
    """
    limiter = RateLimiter(max_requests=limit, window_seconds=window_seconds)
    key = f"rate_limit:user:{user_id}"
    return limiter.is_allowed(key)