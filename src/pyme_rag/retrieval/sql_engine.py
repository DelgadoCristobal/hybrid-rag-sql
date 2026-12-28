"""Strict read-only SQLite validator and Text-to-SQL engine for tabular SMB data."""
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from pyme_rag.config import settings
from pyme_rag.ingestion.table_loader import get_schema_summary
from pyme_rag.llm import LLMClient

_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FORBIDDEN_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|REINDEX|TRIGGER|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)

SQL_SYSTEM_PROMPT = """You are a careful SQLite analyst. Write ONE read-only SELECT query that answers the user's question using ONLY the schema below.
Rules:
- Output ONLY raw SQL (no explanation, no markdown).
- Use exact table and column names from the schema.
- For aggregations or totals, return clear column aliases.
- Return at most {max_rows} rows unless the user asks for an aggregate.
- If the question cannot be answered from the schema, output: SELECT NULL AS unanswerable WHERE 0

Schema:
{schema}
"""


def validate_readonly_sql(raw_sql: str) -> str:
    """Validate and clean a single read-only SELECT/WITH SQLite query."""
    text = (raw_sql or "").strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    # Strip comments before checking statements and keywords.
    no_comments = _COMMENT_BLOCK_RE.sub(" ", _COMMENT_LINE_RE.sub(" ", text)).strip()
    no_comments = no_comments.rstrip(";").strip()
    if not no_comments:
        raise ValueError("Empty SQL query.")
    if ";" in no_comments:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
        raise ValueError("Only SELECT or WITH read-only queries are allowed.")
    if _FORBIDDEN_RE.search(no_comments):
        raise ValueError("Query contains forbidden write or administrative SQL keyword.")
    return no_comments


def execute_readonly(db_path: Path, sql: str, max_rows: Optional[int] = None) -> Dict[str, Any]:
    """Execute a validated query using a strict read-only SQLite URI."""
    safe_sql = validate_readonly_sql(sql)
    limit = settings.sql_max_rows if max_rows is None else max(1, int(max_rows))
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Tables database not found: {path}")

    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        cur = conn.execute(safe_sql)
        columns = [d[0] for d in (cur.description or [])]
        fetched = cur.fetchmany(limit + 1)
    truncated = len(fetched) > limit
    rows: List[List[Any]] = [list(r) for r in fetched[:limit]]
    return {
        "sql": safe_sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


class SafeSQLEngine:
    """Text-to-SQL engine restricted to validated read-only SELECT queries."""

    def __init__(self, db_path: Optional[Path] = None, llm_client: Optional[LLMClient] = None):
        self.db_path = Path(db_path) if db_path else settings.tables_db_path
        self.llm = llm_client or LLMClient()

    def query(self, question: str, max_rows: Optional[int] = None) -> Dict[str, Any]:
        schema = get_schema_summary(self.db_path)
        if schema == "No tables indexed.":
            return {"sql": "", "columns": [], "rows": [], "row_count": 0, "truncated": False, "error": schema}

        limit = settings.sql_max_rows if max_rows is None else max_rows
        sys_prompt = SQL_SYSTEM_PROMPT.format(schema=schema, max_rows=limit)
        sql = self.llm.complete(prompt=question, system_prompt=sys_prompt, temperature=0.0, max_tokens=256)

        try:
            return execute_readonly(self.db_path, sql, max_rows=limit)
        except Exception as first_err:
            # One self-correction attempt on SQL syntax/column errors.
            repair_prompt = (
                f"Question: {question}\n"
                f"Previous SQL failed: {first_err}\n"
                f"Previous SQL: {sql}\n"
                "Return ONE corrected SQLite SELECT query only."
            )
            repaired_sql = self.llm.complete(prompt=repair_prompt, system_prompt=sys_prompt, temperature=0.0, max_tokens=256)
            return execute_readonly(self.db_path, repaired_sql, max_rows=limit)
