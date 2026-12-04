import threading
from typing import Any

from app.config import settings
from app.services.query_cache_service import query_cache

_model: Any | None = None
_model_lock = threading.Lock()


def _get_embedding_model() -> Any:
    """Load and reuse the configured CPU Sentence Transformer model.

    The model is loaded once per process. A configured dimension mismatch raises
    ``RuntimeError`` before vectors can be cached or written to Qdrant.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(settings.embedding_model, device="cpu")
                dimensions = model.get_sentence_embedding_dimension()
                if dimensions != settings.embedding_dimensions:
                    raise RuntimeError(
                        f"Embedding model {settings.embedding_model!r} returns "
                        f"{dimensions} dimensions; configured for "
                        f"{settings.embedding_dimensions}"
                    )
                _model = model
    return _model


def embed_texts(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Return cached or locally generated embeddings in input order.

    Args:
        texts: Texts to encode; an empty list returns immediately.
        model: Optional model override, which must match the configured model.
        task_type: Cache namespace distinguishing document and query vectors.

    Returns:
        L2-normalized embedding vectors corresponding one-to-one with ``texts``.

    Raises:
        ValueError: If ``model`` differs from the configured local model.
        RuntimeError: If the model returns an unexpected count or dimension.

    """
    if not texts:
        return []
    if model is not None and model != settings.embedding_model:
        raise ValueError(
            "The local embedding backend only supports the configured model "
            f"{settings.embedding_model!r}, not {model!r}"
        )
    model_name = settings.embedding_model

    results: list[list[float] | None] = [None] * len(texts)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    for i, text in enumerate(texts):
        cached = query_cache.get_embedding(text, model_name, task_type)
        if cached is not None:
            results[i] = cached
        else:
            miss_indices.append(i)
            miss_texts.append(text)

    if miss_texts:
        encoder = _get_embedding_model()
        embeddings = encoder.encode(
            miss_texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if len(embeddings) != len(miss_texts):
            raise RuntimeError(
                "The local embedding model returned an unexpected number of vectors "
                f"({len(embeddings)} for {len(miss_texts)} inputs)"
            )

        for idx_in_misses, item in enumerate(embeddings):
            original_idx = miss_indices[idx_in_misses]
            vector = [float(value) for value in item.tolist()]
            if len(vector) != settings.embedding_dimensions:
                raise RuntimeError(
                    "The local embedding model returned an unexpected dimension "
                    f"({len(vector)} instead of {settings.embedding_dimensions})"
                )
            results[original_idx] = vector
            query_cache.set_embedding(
                miss_texts[idx_in_misses],
                vector,
                model_name,
                task_type,
            )

    if any(result is None for result in results):
        raise RuntimeError("Failed to generate an embedding for every input")
    return [result for result in results if result is not None]

