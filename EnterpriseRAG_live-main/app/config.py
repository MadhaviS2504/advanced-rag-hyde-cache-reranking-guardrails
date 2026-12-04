"""Application settings loaded from environment variables and ``.env``.

Environment variable names correspond to the uppercase field names below.
Values in the process environment take precedence over values in ``.env``.
Upstash Redis credentials also accept the ``UPSTASH_REDIS_REST_*`` names.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(_ENV_FILE, override=False)


class Settings(BaseSettings):
    """Typed runtime configuration for the Enterprise RAG application.

    Field names are case-insensitive when read from environment variables.
    For example, ``llm_model_answer`` can be configured with
    ``LLM_MODEL_ANSWER``.
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Language models and embeddings
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_fallback_api_key: str = os.getenv("GROQ_FALLBACK_API_KEY", "")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_model_answer: str = "openai/gpt-oss-20b"
    llm_model_grader: str = "openai/gpt-oss-20b"
    llm_model_fallback: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384

    # Vector storage
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents_hf_local"

    # Relational database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/adv_rag"

    # Redis cache
    upstash_redis_url: str = Field(
        default=os.getenv("UPSTASH_REDIS_URL")
        or os.getenv("UPSTASH_REDIS_REST_URL", ""),
        validation_alias=AliasChoices(
            "UPSTASH_REDIS_URL",
            "UPSTASH_REDIS_REST_URL",
        ),
    )
    upstash_redis_token: str = Field(
        default=os.getenv("UPSTASH_REDIS_TOKEN")
        or os.getenv("UPSTASH_REDIS_REST_TOKEN", ""),
        validation_alias=AliasChoices(
            "UPSTASH_REDIS_TOKEN",
            "UPSTASH_REDIS_REST_TOKEN",
        ),
    )
    cache_ttl_embeddings: int = 604_800  # Seconds; 7 days
    cache_ttl_rag: int = 3_600  # Seconds; 1 hour
    cache_ttl_sql_gen: int = 86_400  # Seconds; 24 hours
    cache_ttl_sql_result: int = 900  # Seconds; 15 minutes
    cache_ttl_intent: int = 86_400  # Seconds; 24 hours

    # Document storage
    storage_backend: str = "local"
    s3_cache_bucket: str = "adv-rag-cache"
    aws_region: str = "us-east-1"

    # Web search
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    # Authentication
    jwt_secret: str = os.getenv("JWT_SECRET", "")
    jwt_expiration_minutes: int = 60

    # API rate limits and token budgets
    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60
    max_tokens_per_user_daily: int = 100_000
    auth_login_rate_limit_per_min: int = 5
    auth_register_rate_limit_per_hour: int = 3

    # Input and context budgets
    max_input_tokens: int = 3_000
    reserved_context_tokens: int = 1_000
    reserved_output_tokens: int = 1_000

    # Security thresholds
    prompt_injection_threshold: float = 0.75
    toxicity_threshold: float = 0.75
    output_toxicity_threshold: float = 0.5
    max_validation_retries: int = 2

    # Retrieval and reranking
    hyde_num_hypotheses: int = 3
    hyde_enabled_by_default: bool = False
    hybrid_search_enabled: bool = True
    rrf_k: int = 60
    reranker_backend: str = "local"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    voyage_api_key: str = os.getenv("VOYAGE_API_KEY", "")
    voyage_model: str = "rerank-2.5"
    reranker_initial_top_k: int = 20
    reranking_enabled_by_default: bool = True
    crag_relevance_threshold: float = 0.7
    crag_ambiguous_threshold: float = 0.5
    crag_enabled_by_default: bool = True
    reflection_min_score: float = 0.85
    max_reflection_retries: int = 2
    self_reflective_enabled_by_default: bool = False

    # SQL generation
    vanna_model: str = "openai/gpt-oss-20b"
    vanna_temperature: float = 0.0
    vanna_seed: int = 42

    # Logging
    log_json: bool = False
    log_level: str = "INFO"

settings = Settings()

