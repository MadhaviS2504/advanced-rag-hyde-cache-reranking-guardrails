import datetime
import decimal
import json
import re
import uuid
from typing import Any

import psycopg2

from app.config import settings
from app.services.llm_service import generate
from app.services.query_cache_service import query_cache

def _serialize_value(value: Any) -> Any:
    """Convert supported database scalar types into JSON-friendly values."""
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return a row dictionary with each value converted for JSON output."""
    return {k: _serialize_value(v) for k, v in row.items()}


def is_select_only(sql: str) -> bool:
    """Apply the service's basic SELECT-prefix and forbidden-keyword checks.

    This is a lightweight input filter, not a complete PostgreSQL parser or a
    substitute for database permissions.
    """
    cleaned = sql.strip().lower()
    # Must start with select
    if not cleaned.startswith("select"):
        return False
    # Must not contain dangerous keywords
    forbidden = ["insert", "update", "delete", "drop", "alter", "create", "truncate", "grant", "revoke"]
    for kw in forbidden:
        if re.search(rf"\b{kw}\b", cleaned):
            return False
    return True



class SQLService:
    """Generate read-only PostgreSQL queries and return serialized result rows."""

    def __init__(self):
        """Initialize an empty per-instance database schema cache."""
        self._schema_context: str | None = None

    def _build_schema_context(self) -> str:
        """Read public table and column metadata, caching it for this instance."""
        if self._schema_context is not None:
            return self._schema_context

        conn = psycopg2.connect(settings.database_url)
        cur = conn.cursor()
        cur.execute("""
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
            ORDER BY table_name, ordinal_position;
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()


        tables: dict[str, list[str]] = {}
        for table, col, dtype in rows:
            tables.setdefault(table, []).append(f"{col} ({dtype})")

        lines = ["Database schema:"]
        for table, cols in tables.items():
            lines.append(f"  {table}: {', '.join(cols)}")

        self._schema_context = "\n".join(lines)
        return self._schema_context

    
    def generate_sql(self, question: str) -> dict:
        """Generate a PostgreSQL SELECT query and cache its SQL text.

        Returns a mapping with ``sql`` and ``explanation`` keys. JSON parsing
        and provider errors propagate to the caller.
        """
        cached = query_cache.get_sql_generation(question)
        if cached is not None:
            return {"sql": cached, "explanation": "Loaded from SQL generation cache."}

        schema = self._build_schema_context()
        system = (
            "You are a SQL expert. Given a database schema and a question, "
            "generate a valid PostgreSQL SELECT query. Return JSON with keys: sql, explanation."
        )
        user = f"{schema}\n\nQuestion: {question}\n\nReturn only the JSON."
        result = generate(system, user, model=settings.vanna_model, temperature=settings.vanna_temperature)
        text = result["text"]

        text = text.strip()
        if text.startswith("```"):
            text = "\n".join(text.splitlines()[1:-1]).strip()
        data = json.loads(text)
        payload = {
            "sql": data.get("sql", ""),
            "explanation": data.get("explanation", ""),
        }

        query_cache.set_sql_generation(question, payload["sql"])
        return payload

    
    def execute_sql(self, sql: str) -> list[dict]:
        """Validate, execute, and cache a SELECT query's serialized rows.

        Raises:
            ValueError: If the SQL fails the service's SELECT-only filter.
            Exception: If connecting to or querying PostgreSQL fails.

        """
        if not is_select_only(sql):
            raise ValueError("Only SELECT statements are allowed")
        
        cached = query_cache.get_sql_result(sql)
        if cached is not None:
            return cached

        conn = psycopg2.connect(settings.database_url)
        cur = conn.cursor()
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = cur.fetchall()
        cur.close()
        conn.close()

        result = [_serialize_row(dict(zip(columns, row, strict=True))) for row in rows]
        query_cache.set_sql_result(sql, result)
        return result

