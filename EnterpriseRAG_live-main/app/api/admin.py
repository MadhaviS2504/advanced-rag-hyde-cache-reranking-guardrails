"""Administrative endpoints and dependency health checks.

Health monitoring is public, while cache inspection and cache maintenance
operations require an administrator-authenticated user.
"""

import asyncio
from typing import Any

from fastapi import APIRouter, Depends
from loguru import logger

from app.config import settings
from app.middleware.auth import User, require_admin
from app.services.query_cache_service import query_cache

router = APIRouter(tags=["admin"])

async def _ping_postgres() -> bool:
    """Check that PostgreSQL accepts a connection and executes a query."""
    try:
        import psycopg2

        conn = psycopg2.connect(settings.database_url, connect_timeout=2)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.close()
        conn.close()
        return True
    except Exception as exc:
        logger.debug("Postgres health check failed: {}", exc)
        return False

async def _ping_qdrant() -> bool:
    """Check that the configured Qdrant service is reachable."""
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.qdrant_url, timeout=2)
        client.get_collections()
        return True
    except Exception as exc:
        logger.debug("Qdrant health check failed: {}", exc)
        return False

async def _ping_redis() -> bool:
    """Check Redis connectivity with an authenticated ping."""
    try:
        from upstash_redis import Redis

        redis = Redis(url=settings.upstash_redis_url, token=settings.upstash_redis_token)
        redis.ping()
        return True
    except Exception as exc:
        logger.debug("Redis health check failed: {}", exc)
        return False

async def _ping_groq() -> bool:
    """Check that Groq accepts the configured API key."""
    if not settings.groq_api_key:
        return False
    try:
        from openai import AsyncOpenAI

        async with AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            max_retries=0,
        ) as client:
            await client.models.list()
        return True
    except Exception as exc:
        logger.debug("Groq health check failed: {}", exc)
        return False

async def _ping_local_embeddings() -> bool:
    """Check the configured local embedding model and vector dimensions."""
    try:
        from app.services.embedding_service import embed_texts

        vector = await asyncio.to_thread(
            lambda: embed_texts(["health check"], task_type="RETRIEVAL_QUERY")[0]
        )
        return len(vector) == settings.embedding_dimensions
    except Exception as exc:
        logger.debug("Local embedding health check failed: {}", exc)
        return False

async def _ping_tavily() -> bool:
    """Check the Tavily integration, tolerating an unconfigured API key."""
    try:
        from app.services.web_search import search_web

        search_web("health check")
        return True
    except ValueError:
        # Tavily key not configured — still "up" if the module loads
        return True
    except Exception as exc:
        logger.debug("Tavily health check failed: {}", exc)
        return False





@router.get("/admin/health")
async def health_check() -> dict[str, Any]:
    """Report overall service health and each external dependency.

    The endpoint runs dependency checks concurrently and returns ``status``
    as ``"ok"`` only when every configured integration responds successfully.
    Individual booleans remain available for identifying the degraded
    component.
    """
    results = await asyncio.gather(
        _ping_postgres(),
        _ping_qdrant(),
        _ping_redis(),
        _ping_groq(),
        _ping_local_embeddings(),
        _ping_tavily(),
        return_exceptions=True,
    )
    postgres_ok = bool(results[0]) if not isinstance(results[0], Exception) else False
    qdrant_ok = bool(results[1]) if not isinstance(results[1], Exception) else False
    redis_ok = bool(results[2]) if not isinstance(results[2], Exception) else False
    groq_ok = bool(results[3]) if not isinstance(results[3], Exception) else False
    embeddings_ok = bool(results[4]) if not isinstance(results[4], Exception) else False
    tavily_ok = bool(results[5]) if not isinstance(results[5], Exception) else False

    all_ok = postgres_ok and qdrant_ok and redis_ok and groq_ok and embeddings_ok and tavily_ok
    status = "ok" if all_ok else "degraded"

    return {
        "status": status,
        "qdrant": qdrant_ok,
        "postgres": postgres_ok,
        "redis": redis_ok,
        "groq": groq_ok,
        "local_embeddings": embeddings_ok,
        "tavily": tavily_ok
    }


@router.get("/admin/cache/stats")
async def cache_stats(user: User = Depends(require_admin)) -> dict:
    """Return hit, miss, set, and hit-rate metrics for each cache tier.

    Requires administrator privileges. Metrics are reported as totals
    maintained by the application's in-memory/Redis cache tracking.
    """
    raw = query_cache.stats()

    def _tier(name: str) -> dict:
        return {
            "hits": int(raw.get(name, {}).get("hits", 0)),
            "misses": int(raw.get(name, {}).get("misses", 0)),
            "sets": int(raw.get(name, {}).get("sets", 0)),
            "hit_rate": float(raw.get(name, {}).get("hit_rate", 0.0)),
        }

    return {
        "embedding": _tier("embedding"),
        "rag": _tier("rag_answer"),
        "sql_gen": _tier("sql_gen"),
        "sql_result": _tier("sql_result"),
        "intent_router": _tier("intent"),
    }



@router.post("/admin/cache/clear")
async def cache_clear(user: User = Depends(require_admin)) -> dict:
    """Clear all Redis-backed and in-memory query caches.

    Requires administrator privileges. The returned ``cleared`` value
    identifies or describes the cache entries removed by the operation.
    """
    cleared = query_cache.clear()
    return {"status": "ok", "cleared": cleared}
