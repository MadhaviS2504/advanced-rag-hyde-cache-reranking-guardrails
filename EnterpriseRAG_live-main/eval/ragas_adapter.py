from __future__ import annotations

import os

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from app.config import settings

METRICS = [
    faithfulness,
    context_precision,
    context_recall,
    answer_relevancy,
]



def _get_ragas_llm():
    """Create a Ragas-compatible LLM using app settings."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY must be configured to run Ragas evaluations")
    os.environ["OPENAI_API_KEY"] = settings.gemini_api_key
    os.environ["OPENAI_BASE_URL"] = settings.gemini_openai_base_url
    os.environ["OPENAI_API_BASE"] = settings.gemini_openai_base_url
    return llm_factory(settings.llm_model_grader)


class GeminiEmbeddings(Embeddings):
    """Adapt the application's Gemini embeddings for LangChain/Ragas."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from app.services.embedding_service import embed_texts

        return embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        from app.services.embedding_service import embed_texts

        return embed_texts([text], task_type="RETRIEVAL_QUERY")[0]


def _get_ragas_embeddings():
    """Create Ragas-compatible embeddings using app settings."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY must be configured to run Ragas evaluations")
    return LangchainEmbeddingsWrapper(GeminiEmbeddings())

def build_dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_dict(
        {
            "user_input": [r["question"] for r in rows],
            "response": [r["answer"] for r in rows],
            "retrieved_contexts": [r["contexts"] for r in rows],
            "reference": [r["ground_truth"] for r in rows],
        }
    )

def run(rows: list[dict]) -> list[dict]:
    if not rows:
        return []

    ds = build_dataset(rows)
    result = evaluate(
        ds,
        metrics=METRICS,
        llm=_get_ragas_llm(),
        embeddings=_get_ragas_embeddings(),
        show_progress=False,
    )
    return result.to_pandas().to_dict(orient="records")



