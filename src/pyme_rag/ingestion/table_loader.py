"""Load CSV and Excel spreadsheets into SQLite with sanitized identifiers and schema summaries."""
from contextlib import closing
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional
import unicodedata

import pandas as pd

SUPPORTED_TABLE_EXTS = {".csv", ".xlsx", ".xls"}

_SQLITE_RESERVED_WORDS = frozenset(
    {
        "order",
        "group",
        "select",
        "table",
        "index",
        "values",
        "where",
        "from",
        "join",
        "limit",
        "offset",
        "union",
        "as",
        "by",
        "on",
        "in",
        "is",
        "null",
        "case",
        "when",
        "then",
        "else",
        "end",
        "insert",
        "update",
        "delete",
        "create",
        "drop",
        "alter",
        "replace",
        "trigger",
        "begin",
        "commit",
        "rollback",
        "explain",
        "pragma",
        "default",
        "check",
        "unique",
        "primary",
        "having",
        "distinct",
        "between",
        "like",
        "not",
        "and",
        "or",
    }
)


def _quote_ident(name: str) -> str:
    """Safely quote a SQLite identifier, escaping embedded double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


def _sanitize_sample_value(value: Any, max_chars: int = 40) -> str:
    """Strip control/newline characters and truncate sample cell values for prompt safety."""
    raw = str(value)
    cleaned = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in raw)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        return cleaned[: max(1, max_chars - 3)].rstrip() + "..."
    return cleaned


def open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database in strict read-only URI mode with query_only=ON."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    uri = f"{path.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
    except Exception:
        conn.close()
        raise
    return conn


def sanitize_identifier(name: str) -> str:
    """Convert a filename or column header into a safe lowercase ASCII SQL identifier."""
    normalized = unicodedata.normalize("NFKD", str(name or ""))
    folded = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", folded.strip().lower()).strip("_")
    if not clean or clean[0].isdigit():
        clean = f"t_{clean}"
    if clean in _SQLITE_RESERVED_WORDS:
        clean = f"col_{clean}"
    return clean


def sanitize_columns(columns: Iterable[Any]) -> List[str]:
    """Sanitize and deduplicate column identifiers using _2, _3 suffixes on collision."""
    used: set[str] = set()
    result: List[str] = []
    for col in columns:
        base = sanitize_identifier(str(col))
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def load_table_file(
    file_path: Path,
    db_path: Path,
    *,
    display_name: Optional[str] = None,
) -> Dict[str, int]:
    """Load one CSV or Excel file into SQLite, replacing existing table(s) with the same name."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Table file not found: {path}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    base_stem = Path(display_name).stem if display_name else path.stem

    sheets: Dict[str, pd.DataFrame] = {}
    if suffix == ".csv":
        sheets[sanitize_identifier(base_stem)] = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        workbook = pd.read_excel(path, sheet_name=None)
        if len(workbook) == 1:
            df = next(iter(workbook.values()))
            sheets[sanitize_identifier(base_stem)] = df
        else:
            used_tables: set[str] = set()
            for sheet_name, df in workbook.items():
                base_tbl = sanitize_identifier(f"{base_stem}_{sheet_name}")
                tbl = base_tbl
                idx = 2
                while tbl in used_tables:
                    tbl = f"{base_tbl}_{idx}"
                    idx += 1
                used_tables.add(tbl)
                sheets[tbl] = df
    else:
        raise ValueError(f"Unsupported table extension '{suffix}' for {path.name}")

    counts: Dict[str, int] = {}
    with closing(sqlite3.connect(db_path)) as conn, conn:
        for table_name, df in sheets.items():
            df = df.copy()
            df.columns = sanitize_columns(df.columns)
            df.to_sql(table_name, conn, if_exists="replace", index=False)
            counts[table_name] = len(df)
    return counts


def load_tables_from_dir(directory: Path, db_path: Path) -> Dict[str, int]:
    """Load all supported CSV/Excel files from a directory into SQLite."""
    base = Path(directory)
    if not base.exists():
        return {}
    counts: Dict[str, int] = {}
    for path in sorted(base.iterdir()):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUPPORTED_TABLE_EXTS:
            counts.update(load_table_file(path, db_path))
    return counts


def list_tables(db_path: Path) -> List[str]:
    path = Path(db_path)
    if not path.exists():
        return []
    with closing(open_readonly_sqlite(path)) as conn:
        with closing(
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ) as cur:
            rows = cur.fetchall()
    return [r[0] for r in rows]


def get_schema_summary(db_path: Path) -> str:
    """Build a compact DDL + row count + sanitized sample values description for Text-to-SQL prompts."""
    path = Path(db_path)
    if not path.exists():
        return "No tables indexed."
    tables = list_tables(path)
    if not tables:
        return "No tables indexed."

    parts: List[str] = []
    with closing(open_readonly_sqlite(path)) as conn:
        for table in tables:
            quoted_table = _quote_ident(table)
            with closing(conn.execute(f"PRAGMA table_info({quoted_table})")) as cur:
                col_info = cur.fetchall()
            with closing(conn.execute(f"SELECT COUNT(*) FROM {quoted_table}")) as cur:
                n_rows = cur.fetchone()[0]
            cols_desc = []
            for _, cname, ctype, *_ in col_info:
                quoted_col = _quote_ident(cname)
                with closing(
                    conn.execute(
                        f"SELECT DISTINCT {quoted_col} FROM {quoted_table} WHERE {quoted_col} IS NOT NULL LIMIT 3"
                    )
                ) as cur:
                    samples = [_sanitize_sample_value(r[0]) for r in cur.fetchall()]
                sample_str = ", ".join(samples)
                cols_desc.append(f"  - {cname} ({ctype or 'TEXT'}) e.g. [{sample_str}]")
            parts.append(f"TABLE {table} ({n_rows} rows):\n" + "\n".join(cols_desc))
    return "\n\n".join(parts)
