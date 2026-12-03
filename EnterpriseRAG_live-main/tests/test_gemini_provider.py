from types import SimpleNamespace

import pytest

from app.config import settings
from app.services import embedding_service, llm_service
from app.services.provider_retry import retry_rate_limited_call
from app.services.query_cache_service import QueryCacheService


def test_embeddings_use_gemini_and_cache_model_and_task(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "embedding_dimensions", 3)
    calls = []

    class FakeModels:
        def embed_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]
            )

    monkeypatch.setattr(
        embedding_service.genai,
        "Client",
        lambda api_key: SimpleNamespace(models=FakeModels()),
    )
    monkeypatch.setattr(embedding_service.query_cache, "get_embedding", lambda *args: None)
    cached = []
    monkeypatch.setattr(
        embedding_service.query_cache,
        "set_embedding",
        lambda *args: cached.append(args),
    )

    vectors = embedding_service.embed_texts(["document text"])

    assert vectors == [[0.1, 0.2, 0.3]]
    assert calls[0]["model"] == settings.embedding_model
    assert calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert calls[0]["config"].output_dimensionality == 3
    assert cached[0][0] == "document text"
    assert cached[0][3] == "RETRIEVAL_DOCUMENT"


def test_embedding_cache_isolated_by_model_and_task():
    cache = QueryCacheService()
    cache._redis_client = None
    cache.set_embedding("same text", [1.0], "model-a", "RETRIEVAL_DOCUMENT")

    assert cache.get_embedding("same text", "model-a", "RETRIEVAL_DOCUMENT") == [1.0]
    assert cache.get_embedding("same text", "model-b", "RETRIEVAL_DOCUMENT") is None
    assert cache.get_embedding("same text", "model-a", "RETRIEVAL_QUERY") is None


def test_text_generation_uses_gemini_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        settings,
        "gemini_openai_base_url",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    client_options = {}
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage=None,
    )

    class FakeCompletions:
        def create(self, **kwargs):
            return completion

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    def fake_openai(**kwargs):
        client_options.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(llm_service, "OpenAI", fake_openai)

    assert llm_service.generate("system", "question")["text"] == "answer"
    assert client_options["api_key"] == "test-key"
    assert client_options["base_url"] == settings.gemini_openai_base_url
    assert client_options["max_retries"] == 0


def test_rate_limited_provider_call_retries_with_bounded_backoff(monkeypatch):
    attempts = 0
    waits = []

    class RateLimitError(Exception):
        status_code = 429

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RateLimitError()
        return "ok"

    monkeypatch.setattr("app.services.provider_retry.time.sleep", waits.append)

    assert retry_rate_limited_call(operation, "test provider") == "ok"
    assert attempts == 3
    assert waits == [1, 2]


def test_rate_limit_retry_does_not_swallow_other_errors():
    def operation():
        raise ValueError("invalid request")

    with pytest.raises(ValueError, match="invalid request"):
        retry_rate_limited_call(operation, "test provider")
