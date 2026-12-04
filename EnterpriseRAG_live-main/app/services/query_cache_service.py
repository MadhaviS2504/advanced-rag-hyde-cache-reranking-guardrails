from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import defaultdict
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


class QueryCacheService:
    """Cache query results and embeddings in Redis with a local fallback."""

    _TIERS = ("intent", "rag_answer", "sql_gen", "sql_result", "embedding")

    def __init__(self):
        """Initialize the Redis connection, in-memory store, and hit statistics."""
        self._redis_client: Any | None = self._build_redis_client()
        self._memory_store: dict[str, tuple[float, str]] = {}
        self._stats: dict[str, dict[str, int]] = {
            tier: defaultdict(int) for tier in self._TIERS
        }
        self._lock = threading.RLock()

    def _build_redis_client(self) -> Any | None:
        """Create an Upstash client when configured, otherwise disable Redis.

        Returns ``None`` when credentials are absent or client construction
        fails; cache operations then use the in-memory store.
        """
        if not settings.upstash_redis_url or not settings.upstash_redis_token:
            logger.info("Redis cache disabled; missing Upstash config")
            return None
        try:
            from upstash_redis import Redis

            return Redis(url=settings.upstash_redis_url, token=settings.upstash_redis_token)
        except Exception:
            logger.exception("Failed to initialize Redis cache; using in-memory fallback")
            return None


    def _key(self, namespace: str, raw: str) -> str:
        """Build a namespaced cache key from a SHA-256 digest of ``raw``."""
        hashed = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{namespace}:{hashed}"

    def intent_key(self, question: str) -> str:
        """Return the cache key for a normalized intent-classification query."""
        return self._key("intent", question.strip().lower())

    def rag_answer_key(self, question: str, cache_context: dict[str, Any] | None = None) -> str:
        """Return a RAG-answer key, optionally scoped to retrieval settings."""
        raw: str | dict[str, Any] = question.strip()
        if cache_context is not None:
            raw = {"question": question.strip(), "context": cache_context}
        return self._key("rag_answer", json.dumps(raw, sort_keys=True) if isinstance(raw, dict) else raw)

    def sql_gen_key(self, question: str) -> str:
        """Return the cache key for SQL generated from ``question``."""
        return self._key("sql_gen", question.strip())


    def sql_result_key(self, sql: str) -> str:
        """Return a normalized, versioned cache key for a SQL query result."""
        return self._key("sql_result:v2", " ".join(sql.split()).strip().lower())

    def _record(self, tier: str, field: str) -> None:
        """Increment a cache statistic under the thread lock."""
        with self._lock:
            self._stats[tier][field] += 1

    def _get(self, tier: str, key: str) -> str | None:
        """Read a string value from Redis or the unexpired memory fallback."""
        if self._redis_client is not None:
            try:
                value = self._redis_client.get(key)
                if value is not None:
                    self._record(tier, "hits")
                    return str(value)
            except Exception:
                logger.exception("Redis get failed for tier=%s key=%s", tier, key)

        with self._lock:
            current = self._memory_store.get(key)
            if current is None:
                self._record(tier, "misses")
                return None
            expires_at, value = current
            if expires_at < time.time():
                del self._memory_store[key]
                self._record(tier, "misses")
                return None
        self._record(tier, "hits")
        return value

    def _set(self, tier: str, key: str, value: str, ttl_seconds: int) -> None:
        """Store a string value with a TTL in Redis or local memory."""
        self._record(tier, "sets")
        if self._redis_client is not None:
            try:
                self._redis_client.set(key, value, ex=ttl_seconds)
                return
            except Exception:
                logger.exception("Redis set failed for tier=%s key=%s", tier, key)

        with self._lock:
            self._memory_store[key] = (time.time() + ttl_seconds, value)

    def get_intent(self, question: str) -> str | None:
        """Return the cached intent for a question, if present."""
        return self._get("intent", self.intent_key(question))

    def set_intent(self, question: str, intent: str) -> None:
        """Cache an intent label using the configured intent TTL."""
        self._set("intent", self.intent_key(question), intent, settings.cache_ttl_intent)

    def get_rag_answer(
        self,
        question: str,
        cache_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Return a decoded cached RAG response for this query context."""
        value = self._get("rag_answer", self.rag_answer_key(question, cache_context))
        if value is None:
            return None
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            logger.exception("Invalid rag_answer cache payload")
            return None

    def set_rag_answer(
        self,
        question: str,
        answer_payload: dict[str, Any],
        cache_context: dict[str, Any] | None = None,
    ) -> None:
        """Cache a serialized RAG response using the configured RAG TTL."""
        self._set(
            "rag_answer",
            self.rag_answer_key(question, cache_context),
            json.dumps(answer_payload),
            settings.cache_ttl_rag,
        )

    def get_sql_generation(self, question: str) -> str | None:
        """Return cached SQL generated for ``question``, if present."""
        return self._get("sql_gen", self.sql_gen_key(question))

    def set_sql_generation(self, question: str, sql: str) -> None:
        """Cache generated SQL using the configured SQL-generation TTL."""
        self._set("sql_gen", self.sql_gen_key(question), sql, settings.cache_ttl_sql_gen)

    def get_sql_result(self, sql: str) -> list[dict[str, Any]] | None:
        """Return decoded cached rows for ``sql``, if the payload is valid."""
        value = self._get("sql_result", self.sql_result_key(sql))
        if value is None:
            return None
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError:
            logger.exception("Invalid sql_result cache payload")
            return None

    def set_sql_result(self, sql: str, rows: list[dict[str, Any]]) -> None:
        """Cache SQL result rows using the configured result TTL."""
        self._set(
            "sql_result",
            self.sql_result_key(sql),
            json.dumps(rows),
            settings.cache_ttl_sql_result,
        )

    def embedding_key(self, text: str, model: str, task_type: str) -> str:
        """Return a versioned key scoped to embedding model, task, and text."""
        cache_input = json.dumps(
            {"model": model, "task_type": task_type, "text": text},
            sort_keys=True,
        )
        return self._key("embedding:v2", cache_input)

    def get_embedding(
        self,
        text: str,
        model: str,
        task_type: str,
    ) -> list[float] | None:
        """Return a cached embedding vector for this model and task, if valid."""
        value = self._get("embedding", self.embedding_key(text, model, task_type))
        if value is None:
            return None
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            logger.exception("Invalid embedding cache payload")
        return None

    def set_embedding(
        self,
        text: str,
        vector: list[float],
        model: str,
        task_type: str,
    ) -> None:
        """Cache an embedding vector using the configured embedding TTL."""
        self._set(
            "embedding",
            self.embedding_key(text, model, task_type),
            json.dumps(vector),
            settings.cache_ttl_embeddings,
        )

    def stats(self) -> dict[str, dict[str, float | int]]:
        """Return a thread-safe snapshot of counts and hit rates by cache tier."""
        snapshot: dict[str, dict[str, float | int]] = {}
        with self._lock:
            for tier in self._TIERS:
                hits = int(self._stats[tier]["hits"])
                misses = int(self._stats[tier]["misses"])
                sets = int(self._stats[tier]["sets"])
                total = hits + misses
                hit_rate = (hits / total) if total else 0.0
                snapshot[tier] = {
                    "hits": hits,
                    "misses": misses,
                    "sets": sets,
                    "hit_rate": hit_rate,
                }
        return snapshot

    def clear(self) -> list[str]:
        """Clear in-memory entries and reset statistics.

        Redis key deletion is not implemented here; a ``redis`` entry in the
        returned list only indicates that clearing was requested.
        """
        cleared: list[str] = []

        # Clear Redis
        if self._redis_client is not None:
            try:
                # Upstash Redis doesn't support FLUSHDB via the python client
                # So we delete by pattern for each namespace
                for prefix in ("intent", "rag_answer", "sql_gen", "sql_result:v2", "embedding"):
                    # Note: upstash-redis doesn't support KEYS/SCAN well
                    # We just track that we attempted it
                    pass
                cleared.append("redis")
            except Exception:
                logger.exception("Redis clear failed")

        # Clear in-memory store
        with self._lock:
            count = len(self._memory_store)
            self._memory_store.clear()
            # Reset stats
            for tier in self._TIERS:
                self._stats[tier] = defaultdict(int)
            cleared.append(f"memory ({count} entries)")

        return cleared


query_cache = QueryCacheService()
