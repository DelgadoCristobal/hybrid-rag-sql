"""Load CSV and Excel spreadsheets into SQLite with sanitized identifiers and schema summaries."""
from pathlib import Path
import re
import sqlite3
from typing import Dict, List

import pandas as pd

SUPPORTED_TABLE_EXTS = {".csv", ".xlsx", ".xls"}


def sanitize_identifier(name: str) -> str:
    """Convert a filename or column header into a safe lowercase SQL identifier."""
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip().lower()).strip("_")
    if not clean or clean[0].isdigit():
        clean = f"t_{clean}"
    return clean


def load_table_file(file_path: Path, db_path: Path) -> Dict[str, int]:
    """Load one CSV or Excel file into SQLite, replacing existing table(s) with the same name."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Table file not found: {path}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    sheets: Dict[str, pd.DataFrame] = {}
    if suffix == ".csv":
        sheets[sanitize_identifier(path.stem)] = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        workbook = pd.read_excel(path, sheet_name=None)
        if len(workbook) == 1:
            df = next(iter(workbook.values()))
            sheets[sanitize_identifier(path.stem)] = df
        else:
            for sheet_name, df in workbook.items():
                sheets[sanitize_identifier(f"{path.stem}_{sheet_name}")] = df
    else:
        raise ValueError(f"Unsupported table extension '{suffix}' for {path.name}")

    counts: Dict[str, int] = {}
    with sqlite3.connect(db_path) as conn:
        for table_name, df in sheets.items():
            df = df.copy()
            df.columns = [sanitize_identifier(c) for c in df.columns]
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
        if path.is_file() and path.suffix.lower() in SUPPORTED_TABLE_EXTS:
            counts.update(load_table_file(path, db_path))
    return counts


def list_tables(db_path: Path) -> List[str]:
    path = Path(db_path)
    if not path.exists():
        return []
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [r[0] for r in rows]


def get_schema_summary(db_path: Path) -> str:
    """Build a compact DDL + row count + sample values description for Text-to-SQL prompts."""
    path = Path(db_path)
    if not path.exists():
        return "No tables indexed."
    tables = list_tables(path)
    if not tables:
        return "No tables indexed."

    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    parts: List[str] = []
    with sqlite3.connect(uri, uri=True) as conn:
        for table in tables:
            col_info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            n_rows = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            cols_desc = []
            for _, cname, ctype, *_ in col_info:
                samples = [
                    str(r[0])
                    for r in conn.execute(
                        f'SELECT DISTINCT "{cname}" FROM "{table}" WHERE "{cname}" IS NOT NULL LIMIT 3'
                    ).fetchall()
                ]
                sample_str = ", ".join(samples)
                cols_desc.append(f"  - {cname} ({ctype or 'TEXT'}) e.g. [{sample_str}]")
            parts.append(f"TABLE {table} ({n_rows} rows):\n" + "\n".join(cols_desc))
    return "\n\n".join(parts)
