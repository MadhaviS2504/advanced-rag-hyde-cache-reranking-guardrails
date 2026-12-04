import re

from app.config import settings
from app.models import RetrievedChunk
from app.services.embedding_service import embed_texts
from app.services.llm_service import generate
from app.services.vector_store import search

_HYDE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Given a user question, write a brief, plausible answer "
    "(2-3 sentences) that would help retrieve relevant documents. Write only the answer, "
    "no preamble."
)

def _normalize_text(text: str) -> str:
    """Collapse repeated whitespace and trim text for result deduplication."""
    return re.sub(r"\s+", " ", text.strip())

class HyDERetriever:
    """Retrieve passages using generated hypothetical answers and the query."""

    def __init__(self, num_hypotheses: int | None = None) -> None:
        """Set the number of hypothetical answers to generate per query."""
        self.num_hypotheses = num_hypotheses or settings.hyde_num_hypotheses

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Generate query hypotheses, retrieve their neighbors, and deduplicate.

        Failed hypothesis generations or individual vector searches are skipped;
        the original question is still embedded and searched.
        """
        if not question or not question.strip():
            return []

        hypotheses: list[str] = []
        for _ in range(self.num_hypotheses):
            try:
                response = generate(
                    system_prompt=_HYDE_SYSTEM_PROMPT,
                    user_message=question,
                    model=settings.llm_model_answer,
                    temperature=0.7,
                )
                hypothesis = response.get("text", "").strip()
                if hypothesis:
                    hypotheses.append(hypothesis)
            except Exception:
                continue

        all_texts = hypotheses + [question]

        if not all_texts:
            return []

        embeddings = embed_texts(all_texts, task_type="RETRIEVAL_QUERY")

        all_results: list[RetrievedChunk] = []

        for embedding in embeddings:
            try:
                results = search(embedding, top_k=top_k)
                all_results.extend(results)
            except Exception:
                continue

        deduped: dict[str, RetrievedChunk] = {}

        for chunk in all_results:
            key = _normalize_text(chunk.text)
            if key not in deduped or chunk.score > deduped[key].score:
                deduped[key] = chunk

        merged = sorted(deduped.values(), key=lambda c: c.score, reverse=True)
        return merged[:top_k]

