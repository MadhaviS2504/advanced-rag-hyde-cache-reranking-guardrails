from types import SimpleNamespace

import pytest

from app.config import settings
from app.services import embedding_service, llm_service
from app.services.provider_retry import retry_rate_limited_call
from app.services.query_cache_service import QueryCacheService


def test_embeddings_use_local_model_and_cache_model_and_task(monkeypatch):
    monkeypatch.setattr(settings, "embedding_dimensions", 3)
    calls = []

    class FakeVector:
        def __init__(self, values):
            self.values = values

        def tolist(self):
            return self.values

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return [FakeVector([0.1, 0.2, 0.3]) for _ in texts]

    monkeypatch.setattr(embedding_service, "_get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(embedding_service.query_cache, "get_embedding", lambda *args: None)
    cached = []
    monkeypatch.setattr(
        embedding_service.query_cache,
        "set_embedding",
        lambda *args: cached.append(args),
    )

    vectors = embedding_service.embed_texts(["document text"])

    assert vectors == [[0.1, 0.2, 0.3]]
    assert calls[0][0] == ["document text"]
    assert calls[0][1]["normalize_embeddings"] is True
    assert calls[0][1]["batch_size"] == 32
    assert cached[0][0] == "document text"
    assert cached[0][3] == "RETRIEVAL_DOCUMENT"


def test_embedding_cache_isolated_by_model_and_task():
    cache = QueryCacheService()
    cache._redis_client = None
    cache.set_embedding("same text", [1.0], "model-a", "RETRIEVAL_DOCUMENT")

    assert cache.get_embedding("same text", "model-a", "RETRIEVAL_DOCUMENT") == [1.0]
    assert cache.get_embedding("same text", "model-b", "RETRIEVAL_DOCUMENT") is None
    assert cache.get_embedding("same text", "model-a", "RETRIEVAL_QUERY") is None


def test_text_generation_uses_groq_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-key")
    monkeypatch.setattr(settings, "groq_base_url", "https://api.groq.com/openai/v1")
    client_options = {}
    completion_requests = []
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage=None,
    )

    class FakeCompletions:
        def create(self, **kwargs):
            completion_requests.append(kwargs)
            return completion

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    def fake_openai(**kwargs):
        client_options.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(llm_service, "OpenAI", fake_openai)

    assert llm_service.generate("system", "question")["text"] == "answer"
    assert client_options["api_key"] == "test-key"
    assert client_options["base_url"] == settings.groq_base_url
    assert client_options["max_retries"] == 0
    assert completion_requests[0]["model"] == "openai/gpt-oss-20b"


def test_text_generation_uses_fallback_model_after_primary_rate_limit(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "primary-key")
    monkeypatch.setattr(settings, "groq_fallback_api_key", "fallback-key")
    monkeypatch.setattr(settings, "llm_model_fallback", "openai/gpt-oss-120b")
    monkeypatch.setattr("app.services.provider_retry.time.sleep", lambda _seconds: None)
    requests = []

    class RateLimitError(Exception):
        status_code = 429

    class FakeCompletions:
        def __init__(self, api_key):
            self.api_key = api_key

        def create(self, **kwargs):
            requests.append((self.api_key, kwargs["model"]))
            if self.api_key == "primary-key":
                raise RateLimitError()
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="fallback"))],
                usage=None,
            )

    def fake_openai(api_key, **_kwargs):
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeCompletions(api_key),
            )
        )

    monkeypatch.setattr(llm_service, "OpenAI", fake_openai)

    result = llm_service.generate("system", "question")

    assert result["text"] == "fallback"
    assert requests == [
        ("primary-key", "openai/gpt-oss-20b"),
        ("primary-key", "openai/gpt-oss-20b"),
        ("primary-key", "openai/gpt-oss-20b"),
        ("primary-key", "openai/gpt-oss-20b"),
        ("fallback-key", "openai/gpt-oss-120b"),
    ]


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
