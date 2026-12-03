"""FastAPI application entrypoint for the ADV RAG service.

This module creates the ASGI application, configures its OpenAPI metadata,
and registers the feature routers for administration, authentication, and
RAG queries. Run it with a server such as Uvicorn:

``uvicorn app.main:app --reload``
"""

from fastapi import FastAPI

from app.api import admin, auth, query


app = FastAPI(
    title="ADV RAG",
    description=(
        "Advanced retrieval-augmented generation API with authentication, "
        "administration, caching, reranking, and guardrails."
    ),
    version="0.1.0-lesson-9",
)

# Administrative health and maintenance endpoints.
app.include_router(admin.router)

# Registration and login endpoints.
app.include_router(auth.router)

# Retrieval, generation, and SQL-related query endpoints.
app.include_router(query.router)

