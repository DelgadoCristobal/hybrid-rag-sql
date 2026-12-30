"""Load CSV and Excel spreadsheets into SQLite with sanitized identifiers, cached schemas, and $0 schema linking."""
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import pandas as pd

from pyme_rag.ingestion.guards import _validate_file_guards

SUPPORTED_TABLE_EXTS = {".csv", ".xlsx", ".xls"}
_SAMPLE_SCAN_LIMIT = 25
_MAX_SAMPLES_PER_COL = 3
_MAX_SCHEMA_CACHE_ENTRIES = 32
_SCHEMA_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

_SCHEMA_CACHE: Dict[Tuple[str, int, int, int, int], Dict[str, Dict[str, Any]]] = {}
_SCHEMA_CACHE_LOCK = threading.Lock()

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


def _fold_schema_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn").lower()


def _tokenize_schema_text(text: str) -> set[str]:
    return set(_SCHEMA_TOKEN_RE.findall(_fold_schema_text(text)))


def _schema_cache_key(path: Path) -> Tuple[str, int, int, int, int]:
    resolved = path.resolve()
    st = resolved.stat()
    wal_path = resolved.parent / f"{resolved.name}-wal"
    if wal_path.exists():
        wal_st = wal_path.stat()
        wal_sig = (wal_st.st_mtime_ns, wal_st.st_size)
    else:
        wal_sig = (0, 0)
    return (str(resolved), st.st_mtime_ns, st.st_size, wal_sig[0], wal_sig[1])


def invalidate_schema_cache(db_path: Optional[Path] = None) -> None:
    """Invalidate cached schema metadata for a specific database path or all databases."""
    with _SCHEMA_CACHE_LOCK:
        if db_path is None:
            _SCHEMA_CACHE.clear()
            return
        resolved_str = str(Path(db_path).resolve())
        stale = [k for k in _SCHEMA_CACHE if k[0] == resolved_str]
        for k in stale:
            _SCHEMA_CACHE.pop(k, None)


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
    """Load one CSV or Excel file into SQLite (WAL mode), replacing existing table(s) with the same name."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Table file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TABLE_EXTS:
        raise ValueError(f"Unsupported table extension '{suffix}' for {path.name}")

    _validate_file_guards(path)

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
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
    with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        with conn:
            for table_name, df in sheets.items():
                df = df.copy()
                df.columns = sanitize_columns(df.columns)
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                counts[table_name] = len(df)
    invalidate_schema_cache(db_path)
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


def _introspect_schema_metadata(path: Path) -> Dict[str, Dict[str, Any]]:
    """Introspect all tables in `path` using a single bounded sample scan per table."""
    meta: Dict[str, Dict[str, Any]] = {}
    with closing(open_readonly_sqlite(path)) as conn:
        with closing(
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ) as cur:
            tables = [r[0] for r in cur.fetchall()]

        for table in tables:
            quoted_table = _quote_ident(table)
            with closing(conn.execute(f"PRAGMA table_info({quoted_table})")) as cur:
                col_info = cur.fetchall()
            with closing(conn.execute(f"SELECT COUNT(*) FROM {quoted_table}")) as cur:
                n_rows = int(cur.fetchone()[0])

            columns: List[Tuple[str, str]] = [(str(cname), str(ctype or "TEXT")) for _, cname, ctype, *_ in col_info]
            samples: Dict[str, List[str]] = {cname: [] for cname, _ in columns}
            seen_per_col: Dict[str, set[str]] = {cname: set() for cname, _ in columns}

            if columns and n_rows > 0:
                with closing(conn.execute(f"SELECT * FROM {quoted_table} LIMIT {_SAMPLE_SCAN_LIMIT}")) as cur:
                    sample_rows = cur.fetchall()
                for row in sample_rows:
                    for col_idx, (cname, _) in enumerate(columns):
                        if len(samples[cname]) >= _MAX_SAMPLES_PER_COL or col_idx >= len(row):
                            continue
                        val = row[col_idx]
                        if val is None:
                            continue
                        sanitized = _sanitize_sample_value(val)
                        if sanitized not in seen_per_col[cname]:
                            seen_per_col[cname].add(sanitized)
                            samples[cname].append(sanitized)

            meta[table] = {
                "name": table,
                "row_count": n_rows,
                "columns": columns,
                "samples": samples,
            }
    return meta


def _get_cached_schema_metadata(path: Path) -> Dict[str, Dict[str, Any]]:
    cache_key = _schema_cache_key(path)
    with _SCHEMA_CACHE_LOCK:
        cached = _SCHEMA_CACHE.get(cache_key)
        if cached is not None:
            return cached

    fresh = _introspect_schema_metadata(path)
    with _SCHEMA_CACHE_LOCK:
        # Remove older signatures for the same database path.
        resolved_str = cache_key[0]
        stale = [k for k in _SCHEMA_CACHE if k[0] == resolved_str and k != cache_key]
        for k in stale:
            _SCHEMA_CACHE.pop(k, None)
        if len(_SCHEMA_CACHE) >= _MAX_SCHEMA_CACHE_ENTRIES:
            oldest = next(iter(_SCHEMA_CACHE))
            _SCHEMA_CACHE.pop(oldest, None)
        _SCHEMA_CACHE[cache_key] = fresh
    return fresh


def select_relevant_tables(
    question: str,
    table_names_and_cols: Mapping[str, Sequence[str]],
    max_tables: int = 8,
) -> List[str]:
    """$0 schema linking via NFKD-folded token overlap on table and column names."""
    all_tables = list(table_names_and_cols.keys())
    cap = max(1, int(max_tables))
    if len(all_tables) <= cap:
        return all_tables

    q_folded = _fold_schema_text(question)
    q_tokens = _tokenize_schema_text(question)
    if not q_tokens:
        return all_tables[:cap]

    scored: List[Tuple[float, str]] = []
    for tbl, cols in table_names_and_cols.items():
        tbl_folded = _fold_schema_text(tbl)
        tbl_tokens = _tokenize_schema_text(tbl)
        col_tokens: set[str] = set()
        for col in cols:
            col_tokens.update(_tokenize_schema_text(col))

        score = 0.0
        if tbl_folded and tbl_folded in q_folded:
            score += 4.0
        score += 3.0 * len(q_tokens & tbl_tokens)
        score += 1.0 * len(q_tokens & col_tokens)
        scored.append((score, tbl))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [tbl for _, tbl in scored[:cap]]


def get_table_columns(
    db_path: Path,
    *,
    allowed_tables: Optional[Collection[str]] = None,
) -> Dict[str, List[str]]:
    """Return `{table_name: [col_name, ...]}` from cached schema metadata, respecting `allowed_tables`."""
    path = Path(db_path)
    if not path.exists():
        return {}
    meta = _get_cached_schema_metadata(path)
    if not meta:
        return {}
    tables = list(meta.keys())
    if allowed_tables is not None:
        allowed_lower = {str(t).strip().lower() for t in allowed_tables}
        tables = [t for t in tables if t.lower() in allowed_lower]
    return {t: [c[0] for c in meta[t]["columns"]] for t in tables}


def get_schema_summary(
    db_path: Path,
    *,
    allowed_tables: Optional[Collection[str]] = None,
    question: Optional[str] = None,
    max_tables: int = 8,
) -> str:
    """Build a compact DDL + row count + sanitized sample values description for Text-to-SQL prompts."""
    path = Path(db_path)
    if not path.exists():
        return "No tables indexed."

    meta = _get_cached_schema_metadata(path)
    if not meta:
        return "No tables indexed."

    tables = list(meta.keys())
    if allowed_tables is not None:
        allowed_lower = {str(t).strip().lower() for t in allowed_tables}
        tables = [t for t in tables if t.lower() in allowed_lower]
        if not tables:
            return "No tables indexed."

    cap = max(1, int(max_tables))
    if len(tables) > cap:
        if question and question.strip():
            table_cols = {t: [c[0] for c in meta[t]["columns"]] for t in tables}
            tables = select_relevant_tables(question, table_cols, max_tables=cap)
        else:
            tables = tables[:cap]

    parts: List[str] = []
    for table in tables:
        info = meta[table]
        cols_desc = []
        for cname, ctype in info["columns"]:
            sample_str = ", ".join(info["samples"].get(cname, ()))
            cols_desc.append(f"  - {cname} ({ctype or 'TEXT'}) e.g. [{sample_str}]")
        parts.append(f"TABLE {table} ({info['row_count']} rows):\n" + "\n".join(cols_desc))
    return "\n\n".join(parts)
