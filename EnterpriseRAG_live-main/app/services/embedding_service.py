from google import genai
from google.genai import types

from app.config import settings
from app.services.provider_retry import retry_rate_limited_call
from app.services.query_cache_service import query_cache


def embed_texts(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    if not texts:
        return []
    if model is None:
        model = settings.embedding_model
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY must be configured to create embeddings")

    client = genai.Client(api_key=settings.gemini_api_key)

    results: list[list[float] | None] = [None] * len(texts)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    for i, text in enumerate(texts):
        cached = query_cache.get_embedding(text, model, task_type)
        if cached is not None:
            results[i] = cached
        else:
            miss_indices.append(i)
            miss_texts.append(text)

    if miss_texts:
        response = retry_rate_limited_call(
            lambda: client.models.embed_content(
                model=model,
                contents=miss_texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.embedding_dimensions,
                ),
            ),
            "Gemini embeddings",
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(miss_texts):
            raise RuntimeError(
                "Gemini returned an unexpected number of embeddings "
                f"({len(embeddings)} for {len(miss_texts)} inputs)"
            )

        for idx_in_misses, item in enumerate(embeddings):
            original_idx = miss_indices[idx_in_misses]
            if item.values is None:
                raise RuntimeError("Gemini returned an embedding without vector values")
            vector = [float(value) for value in item.values]
            if len(vector) != settings.embedding_dimensions:
                raise RuntimeError(
                    "Gemini returned an embedding with an unexpected dimension "
                    f"({len(vector)} instead of {settings.embedding_dimensions})"
                )
            results[original_idx] = vector
            query_cache.set_embedding(
                miss_texts[idx_in_misses],
                vector,
                model,
                task_type,
            )

    if any(result is None for result in results):
        raise RuntimeError("Failed to generate an embedding for every input")
    return [result for result in results if result is not None]

