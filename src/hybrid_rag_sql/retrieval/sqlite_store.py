"""SQLite WAL + FTS5 document store with fail-closed ACL and date-validity pre-filtering."""
from collections import OrderedDict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from hybrid_rag_sql.access import AccessContext, UNRESTRICTED_DEPARTMENTS, validate_date_window
from hybrid_rag_sql.ingestion.doc_loader import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)
_SLOT_CACHE_MAX_ENTRIES = 16
INDEX_SCHEMA_VERSION = "v2"


def fold_diacritics(text: str) -> str:
    """Fold Unicode diacritics via NFKD normalization, stripping combining marks (Mn)."""
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text folding diacritics and preserving codes like 'cm-100' while emitting split sub-tokens."""
    folded = fold_diacritics(text).lower()
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(folded):
        tokens.append(raw)
        if "-" in raw or "_" in raw:
            parts = [p for p in re.split(r"[-_]", raw) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def build_fts5_match_query(
    query: str,
    *,
    include_subtokens: bool = False,
    operator: str = "OR",
) -> str:
    """Build a safe FTS5 MATCH expression from user text, quoting every token."""
    if include_subtokens:
        raw_tokens = tokenize_for_bm25(query)
    else:
        raw_tokens = _TOKEN_RE.findall(fold_diacritics(query).lower())
    tokens = list(dict.fromkeys(raw_tokens))
    if not tokens:
        return ""
    quoted = ['"' + tok.replace('"', '""') + '"' for tok in tokens]
    joiner = " " if operator.upper() == "AND" else " OR "
    return joiner.join(quoted)


def _configure_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA cache_size = -64000")


def _build_acl_where(access: AccessContext, *, alias: str = "c") -> Tuple[str, List[Any]]:
    """Build parameterized SQL WHERE clause and params enforcing fail-closed AccessContext."""
    as_of = access.effective_date()
    clauses = [
        f"{alias}.tenant_id = ?",
        f"({alias}.effective_from IS NULL OR {alias}.effective_from <= ?)",
        f"({alias}.expires_at IS NULL OR {alias}.expires_at >= ?)",
    ]
    params: List[Any] = [access.tenant_id, as_of, as_of]

    if not access.is_admin:
        allowed_depts = sorted(UNRESTRICTED_DEPARTMENTS | access.departments)
        dept_placeholders = ",".join("?" for _ in allowed_depts)
        clauses.append(f"{alias}.department IN ({dept_placeholders})")
        params.extend(allowed_depts)

        roles_sorted = sorted(access.roles)
        role_placeholders = ",".join("?" for _ in roles_sorted)
        clauses.append(
            f"EXISTS (SELECT 1 FROM chunk_acls a WHERE a.chunk_rowid = {alias}.id AND a.role IN ({role_placeholders}))"
        )
        params.extend(roles_sorted)

    return " AND ".join(clauses), params


def _row_to_chunk_dict(row: Tuple[Any, ...]) -> Dict[str, Any]:
    return {
        "id": int(row[0]),
        "chunk_id": row[1],
        "doc_id": row[2],
        "source_path": row[3],
        "filename": row[4],
        "section": row[5],
        "page": row[6],
        "chunk_index": int(row[7]),
        "text": row[8],
        "tenant_id": row[9],
        "department": row[10],
        "effective_from": row[11],
        "expires_at": row[12],
    }


def _has_global_chunk_id_unique(conn: sqlite3.Connection) -> bool:
    """Return True if `chunks` has a legacy single-column UNIQUE(chunk_id) constraint."""
    with closing(conn.execute("PRAGMA index_list(chunks)")) as cur:
        indexes = cur.fetchall()
    for idx_row in indexes:
        idx_name = idx_row[1]
        is_unique = bool(idx_row[2])
        if not is_unique:
            continue
        escaped = '"' + str(idx_name).replace('"', '""') + '"'
        with closing(conn.execute(f"PRAGMA index_info({escaped})")) as icur:
            cols = [r[2] for r in icur.fetchall()]
        if cols == ["chunk_id"]:
            return True
    return False


def compute_chunks_sha256(doc_chunks: Sequence[Chunk]) -> str:
    """Compute a deterministic SHA-256 content hash for a document's chunks."""
    hasher = hashlib.sha256()
    for chunk in sorted(doc_chunks, key=lambda c: (c.chunk_index, c.chunk_id)):
        hasher.update(f"{chunk.chunk_index}\0{chunk.page}\0{chunk.section}\0".encode("utf-8"))
        hasher.update(chunk.text.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()


class SQLiteDocumentStore:
    """SQLite WAL + external-content FTS5 document store with tenant-scoped ACL pre-filtering."""

    def __init__(
        self,
        db_path: Path,
        *,
        legacy_embedding_migrator: Optional[Callable[[np.ndarray], List[int]]] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._legacy_embedding_migrator = legacy_embedding_migrator
        self._mutation_seq: int = 0
        self._slot_cache: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()
        self.init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            _configure_connection(conn)
            self._conn = conn
        return self._conn

    def _create_chunk_indexes(self, conn: sqlite3.Connection) -> None:
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc ON chunks(tenant_id, doc_id)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_acl_dates "
            "ON chunks(tenant_id, department, effective_from, expires_at, vec_slot)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_vec_slot ON chunks(vec_slot)")

    def _create_v2_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                tenant_id TEXT NOT NULL DEFAULT 'default',
                doc_id TEXT NOT NULL,
                source_path TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL DEFAULT '',
                content_sha256 TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT 'general',
                acl_roles TEXT NOT NULL DEFAULT '["public"]',
                effective_from TEXT,
                expires_at TEXT,
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (tenant_id, doc_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                source_path TEXT NOT NULL,
                filename TEXT NOT NULL,
                section TEXT NOT NULL DEFAULT '',
                page INTEGER,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                tenant_id TEXT NOT NULL DEFAULT 'default',
                department TEXT NOT NULL DEFAULT 'general',
                effective_from TEXT,
                expires_at TEXT,
                vec_slot INTEGER,
                UNIQUE (tenant_id, chunk_id)
            )
            """
        )
        self._create_chunk_indexes(conn)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_acls (
                chunk_rowid INTEGER NOT NULL,
                role TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, role),
                FOREIGN KEY(chunk_rowid) REFERENCES chunks(id) ON DELETE CASCADE
            ) WITHOUT ROWID
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_acls_role_rowid ON chunk_acls(role, chunk_rowid)")

        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='id',
                tokenize="unicode61 remove_diacritics 2 tokenchars '-_'"
            )
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
            END
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
            END
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
                INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
            END
            """
        )

    def _migrate_legacy_v1(self, conn: sqlite3.Connection) -> None:
        """Migrate a Phase-1 chunks table (without integer id / ACL / FTS5) into the current schema."""
        with closing(
            conn.execute(
                "SELECT chunk_id, doc_id, filename, section, page, chunk_index, text, embedding "
                "FROM chunks ORDER BY doc_id, chunk_index"
            )
        ) as cur:
            legacy_rows = cur.fetchall()

        slots: List[Optional[int]] = [None] * len(legacy_rows)
        if legacy_rows and self._legacy_embedding_migrator is not None:
            embs = [np.frombuffer(r[7], dtype=np.float32) for r in legacy_rows if r[7]]
            if len(embs) == len(legacy_rows):
                matrix = np.vstack(embs)
                slots = [int(s) for s in self._legacy_embedding_migrator(matrix)]

        with conn:
            conn.execute("DROP TRIGGER IF EXISTS chunks_ai")
            conn.execute("DROP TRIGGER IF EXISTS chunks_ad")
            conn.execute("DROP TRIGGER IF EXISTS chunks_au")
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute("DROP TABLE IF EXISTS chunk_acls")
            conn.execute("ALTER TABLE chunks RENAME TO chunks_legacy_v1")
            self._create_v2_schema(conn)

            for idx, (cid, doc_id, fname, sec, page, cidx, text, _blob) in enumerate(legacy_rows):
                cur = conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, source_path, filename, section, page,
                        chunk_index, text, tenant_id, department, effective_from, expires_at, vec_slot
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'default', 'general', NULL, NULL, ?)
                    """,
                    (cid, doc_id, fname, fname, sec or "", page, cidx, text, slots[idx]),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO chunk_acls (chunk_rowid, role) VALUES (?, 'public')",
                    (cur.lastrowid,),
                )

            conn.execute("DROP TABLE chunks_legacy_v1")
            self._create_chunk_indexes(conn)

    def _migrate_global_unique_v2(self, conn: sqlite3.Connection) -> None:
        """Rebuild a pre-fix v2 chunks table replacing global UNIQUE(chunk_id) with UNIQUE(tenant_id, chunk_id)."""
        saved_acls: List[Tuple[int, str]] = []
        with closing(
            conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunk_acls'")
        ) as cur:
            if cur.fetchone() is not None:
                with closing(conn.execute("SELECT chunk_rowid, role FROM chunk_acls")) as acur:
                    saved_acls = [(int(r[0]), str(r[1])) for r in acur.fetchall()]

        with conn:
            conn.execute("DROP TRIGGER IF EXISTS chunks_ai")
            conn.execute("DROP TRIGGER IF EXISTS chunks_ad")
            conn.execute("DROP TRIGGER IF EXISTS chunks_au")
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute("DROP TABLE IF EXISTS chunk_acls")
            conn.execute("ALTER TABLE chunks RENAME TO chunks_legacy_v2")
            self._create_v2_schema(conn)
            conn.execute(
                """
                INSERT INTO chunks (
                    id, chunk_id, doc_id, source_path, filename, section, page,
                    chunk_index, text, tenant_id, department, effective_from, expires_at, vec_slot
                )
                SELECT
                    id, chunk_id, doc_id, source_path, filename, section, page,
                    chunk_index, text, tenant_id, department, effective_from, expires_at, vec_slot
                FROM chunks_legacy_v2
                """
            )
            if saved_acls:
                conn.executemany(
                    "INSERT OR IGNORE INTO chunk_acls (chunk_rowid, role) VALUES (?, ?)",
                    saved_acls,
                )
            conn.execute("DROP TABLE chunks_legacy_v2")
            self._create_chunk_indexes(conn)

    def init_schema(self) -> None:
        with self._lock:
            conn = self._get_conn()
            with closing(conn.execute("PRAGMA table_info(chunks)")) as cur:
                cols = {row[1] for row in cur.fetchall()}

            required_v2_cols = {
                "id",
                "chunk_id",
                "doc_id",
                "source_path",
                "filename",
                "section",
                "page",
                "chunk_index",
                "text",
                "tenant_id",
                "department",
                "effective_from",
                "expires_at",
                "vec_slot",
            }

            if cols and not required_v2_cols.issubset(cols):
                if "embedding" in cols and "id" not in cols:
                    self._migrate_legacy_v1(conn)
                    return
                with conn:
                    if "source_path" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN source_path TEXT NOT NULL DEFAULT ''")
                    if "filename" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN filename TEXT NOT NULL DEFAULT ''")
                    if "section" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN section TEXT NOT NULL DEFAULT ''")
                    if "tenant_id" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'")
                    if "department" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN department TEXT NOT NULL DEFAULT 'general'")
                    if "effective_from" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN effective_from TEXT")
                    if "expires_at" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN expires_at TEXT")
                    if "vec_slot" not in cols:
                        conn.execute("ALTER TABLE chunks ADD COLUMN vec_slot INTEGER")

            if cols and _has_global_chunk_id_unique(conn):
                self._migrate_global_unique_v2(conn)
                return

            with closing(
                conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts'")
            ) as cur:
                fts_existed = cur.fetchone() is not None

            with conn:
                self._create_v2_schema(conn)
                if cols and not fts_existed:
                    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")

    def get_index_meta(self) -> Dict[str, str]:
        """Return all key/value metadata rows stored in `index_meta`."""
        with self._lock:
            conn = self._get_conn()
            with closing(conn.execute("SELECT key, value FROM index_meta")) as cur:
                return {str(k): str(v) for k, v in cur.fetchall()}

    def set_index_meta(self, values: Mapping[str, str]) -> Dict[str, str]:
        """Atomically upsert key/value metadata rows into `index_meta` and return updated metadata."""
        items = [(str(k).strip(), str(v)) for k, v in values.items() if str(k).strip()]
        with self._lock:
            conn = self._get_conn()
            if items:
                with conn:
                    conn.executemany(
                        """
                        INSERT INTO index_meta (key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        items,
                    )
            return self.get_index_meta()

    def validate_index_meta(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
    ) -> Dict[str, str]:
        """Fail-fast guard checking supplied embedding model/dim against stored `index_meta` without mutating."""
        meta = self.get_index_meta()
        if embedding_model is not None:
            clean_model = str(embedding_model).strip()
            if not clean_model:
                raise ValueError("embedding_model must be a non-empty string.")
            stored_model = meta.get("embedding_model")
            if stored_model is not None and stored_model != clean_model:
                raise ValueError(
                    f"Embedding model mismatch: index uses '{stored_model}', got '{clean_model}'."
                )
        if embedding_dim is not None:
            clean_dim = int(embedding_dim)
            if clean_dim <= 0:
                raise ValueError("embedding_dim must be a positive integer.")
            stored_dim_raw = meta.get("embedding_dim")
            if stored_dim_raw is not None and int(stored_dim_raw) != clean_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index uses {stored_dim_raw}, got {clean_dim}."
                )
        return meta

    def ensure_index_meta(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
    ) -> Dict[str, str]:
        """Validate embedding model/dim against `index_meta` and record any unset values atomically."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                with closing(conn.execute("SELECT key, value FROM index_meta")) as cur:
                    meta = {str(k): str(v) for k, v in cur.fetchall()}

                if embedding_model is not None:
                    clean_model = str(embedding_model).strip()
                    if not clean_model:
                        raise ValueError("embedding_model must be a non-empty string.")
                    stored_model = meta.get("embedding_model")
                    if stored_model is not None and stored_model != clean_model:
                        raise ValueError(
                            f"Embedding model mismatch: index uses '{stored_model}', got '{clean_model}'."
                        )
                    if stored_model is None:
                        conn.execute(
                            "INSERT OR IGNORE INTO index_meta (key, value) VALUES ('embedding_model', ?)",
                            (clean_model,),
                        )
                        meta["embedding_model"] = clean_model

                if embedding_dim is not None:
                    clean_dim = int(embedding_dim)
                    if clean_dim <= 0:
                        raise ValueError("embedding_dim must be a positive integer.")
                    stored_dim_raw = meta.get("embedding_dim")
                    if stored_dim_raw is not None and int(stored_dim_raw) != clean_dim:
                        raise ValueError(
                            f"Embedding dimension mismatch: index uses {stored_dim_raw}, got {clean_dim}."
                        )
                    if stored_dim_raw is None:
                        conn.execute(
                            "INSERT OR IGNORE INTO index_meta (key, value) VALUES ('embedding_dim', ?)",
                            (str(clean_dim),),
                        )
                        meta["embedding_dim"] = str(clean_dim)
                return meta

    def get_documents_state(
        self,
        *,
        tenant_id: Optional[str] = None,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Return stored per-(tenant_id, doc_id) hash and ACL metadata from the `documents` table."""
        with self._lock:
            conn = self._get_conn()
            if tenant_id is not None:
                scoped = str(tenant_id).strip()
                if not scoped:
                    raise ValueError("tenant_id must be a non-empty string when specified.")
                sql = (
                    "SELECT tenant_id, doc_id, source_path, filename, content_sha256, "
                    "department, acl_roles, effective_from, expires_at "
                    "FROM documents WHERE tenant_id = ?"
                )
                params: Tuple[Any, ...] = (scoped,)
            else:
                sql = (
                    "SELECT tenant_id, doc_id, source_path, filename, content_sha256, "
                    "department, acl_roles, effective_from, expires_at FROM documents"
                )
                params = ()
            with closing(conn.execute(sql, params)) as cur:
                rows = cur.fetchall()

        state: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in rows:
            raw_roles = row[6]
            try:
                parsed_roles = json.loads(raw_roles) if raw_roles else []
            except (TypeError, json.JSONDecodeError):
                parsed_roles = []
            norm_roles = tuple(sorted({str(r).strip().lower() for r in parsed_roles if str(r).strip()}))
            state[(str(row[0]), str(row[1]))] = {
                "tenant_id": str(row[0]),
                "doc_id": str(row[1]),
                "source_path": str(row[2]),
                "filename": str(row[3]),
                "content_sha256": str(row[4]),
                "department": str(row[5]),
                "acl_roles": norm_roles,
                "effective_from": row[7],
                "expires_at": row[8],
            }
        return state

    def list_doc_ids_for_tenant(self, tenant_id: str) -> set[str]:
        """Return all doc_ids present in either `documents` or `chunks` for a single tenant."""
        scoped = str(tenant_id or "").strip()
        if not scoped:
            raise ValueError("tenant_id must be a non-empty string.")
        with self._lock:
            conn = self._get_conn()
            with closing(
                conn.execute(
                    """
                    SELECT doc_id FROM documents WHERE tenant_id = ?
                    UNION
                    SELECT DISTINCT doc_id FROM chunks WHERE tenant_id = ?
                    """,
                    (scoped, scoped),
                )
            ) as cur:
                return {str(r[0]) for r in cur.fetchall()}

    def update_document_acl(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        department: str = "general",
        acl_roles: Sequence[str] = ("public",),
        effective_from: Optional[str] = None,
        expires_at: Optional[str] = None,
    ) -> int:
        """Atomically update ACL and validity metadata in `documents`, `chunks`, and `chunk_acls` without re-encoding."""
        scoped_tenant = str(tenant_id or "").strip()
        if not scoped_tenant:
            raise ValueError("tenant_id must be a non-empty string.")
        eff_dept = str(department or "general").strip().lower() or "general"
        eff_roles = sorted({str(r).strip().lower() for r in acl_roles if str(r).strip()})
        eff_from, eff_exp = validate_date_window(effective_from, expires_at)
        roles_json = json.dumps(eff_roles)

        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET department = ?, acl_roles = ?, effective_from = ?, expires_at = ?,
                        updated_at = datetime('now')
                    WHERE tenant_id = ? AND doc_id = ?
                    """,
                    (eff_dept, roles_json, eff_from, eff_exp, scoped_tenant, doc_id),
                )
                conn.execute(
                    """
                    UPDATE chunks
                    SET department = ?, effective_from = ?, expires_at = ?
                    WHERE tenant_id = ? AND doc_id = ?
                    """,
                    (eff_dept, eff_from, eff_exp, scoped_tenant, doc_id),
                )
                with closing(
                    conn.execute(
                        "SELECT id FROM chunks WHERE tenant_id = ? AND doc_id = ?",
                        (scoped_tenant, doc_id),
                    )
                ) as cur:
                    rowids = [int(r[0]) for r in cur.fetchall()]

                if rowids:
                    placeholders = ",".join("?" for _ in rowids)
                    conn.execute(f"DELETE FROM chunk_acls WHERE chunk_rowid IN ({placeholders})", rowids)
                    if eff_roles:
                        conn.executemany(
                            "INSERT OR IGNORE INTO chunk_acls (chunk_rowid, role) VALUES (?, ?)",
                            [(rid, role) for rid in rowids for role in eff_roles],
                        )
            self._mutation_seq += 1
            self._slot_cache.clear()
            return len(rowids)

    def delete_by_doc_ids(self, doc_ids: Sequence[str], *, tenant_id: Optional[str] = None) -> int:
        if not doc_ids:
            return 0
        unique_ids = sorted({str(d) for d in doc_ids})
        scoped_tenant: Optional[str] = None
        if tenant_id is not None:
            scoped_tenant = str(tenant_id).strip()
            if not scoped_tenant:
                raise ValueError("tenant_id must be a non-empty string when specified.")

        with self._lock:
            conn = self._get_conn()
            with conn:
                if scoped_tenant is not None:
                    cur = conn.executemany(
                        "DELETE FROM chunks WHERE tenant_id = ? AND doc_id = ?",
                        [(scoped_tenant, d) for d in unique_ids],
                    )
                    conn.executemany(
                        "DELETE FROM documents WHERE tenant_id = ? AND doc_id = ?",
                        [(scoped_tenant, d) for d in unique_ids],
                    )
                else:
                    cur = conn.executemany("DELETE FROM chunks WHERE doc_id = ?", [(d,) for d in unique_ids])
                    conn.executemany("DELETE FROM documents WHERE doc_id = ?", [(d,) for d in unique_ids])
                self._mutation_seq += 1
                self._slot_cache.clear()
                return int(cur.rowcount if cur.rowcount != -1 else 0)

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        vec_slots: Sequence[int],
        *,
        content_hashes: Optional[Mapping[Tuple[str, str], str]] = None,
    ) -> int:
        """Idempotently replace chunks scoped by (tenant_id, doc_id) and sync `documents`, ACL, and FTS5 tables."""
        if not chunks:
            return 0
        if len(chunks) != len(vec_slots):
            raise ValueError(f"chunks length ({len(chunks)}) must match vec_slots length ({len(vec_slots)}).")

        seen_keys: set[Tuple[str, str]] = set()
        duplicate_keys: List[str] = []
        grouped_chunks: Dict[Tuple[str, str], List[Chunk]] = {}
        normalized_tenants: List[str] = []

        for chunk in chunks:
            tenant_id = str(getattr(chunk, "tenant_id", "default") or "").strip()
            if not tenant_id:
                raise ValueError("Chunk tenant_id must be a non-empty string.")
            normalized_tenants.append(tenant_id)
            key = (tenant_id, chunk.chunk_id)
            if key in seen_keys:
                duplicate_keys.append(f"{tenant_id}:{chunk.chunk_id}")
            else:
                seen_keys.add(key)
            grouped_chunks.setdefault((tenant_id, chunk.doc_id), []).append(chunk)

        if duplicate_keys:
            sample = ", ".join(sorted(set(duplicate_keys))[:5])
            raise ValueError(f"Duplicate chunk_id(s) detected in batch: {sample}")

        tenant_docs = sorted(grouped_chunks.keys())
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.executemany("DELETE FROM chunks WHERE tenant_id = ? AND doc_id = ?", tenant_docs)
                cur = conn.cursor()
                acl_rows: List[Tuple[int, str]] = []
                for chunk, tenant_id, slot in zip(chunks, normalized_tenants, vec_slots):
                    source_path = getattr(chunk, "source_path", "") or chunk.filename
                    department = (getattr(chunk, "department", "general") or "general").strip().lower()
                    effective_from = getattr(chunk, "effective_from", None)
                    expires_at = getattr(chunk, "expires_at", None)
                    raw_roles = getattr(chunk, "acl_roles", ("public",))
                    roles = sorted({str(r).strip().lower() for r in raw_roles if str(r).strip()})

                    cur.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, doc_id, source_path, filename, section, page,
                            chunk_index, text, tenant_id, department, effective_from, expires_at, vec_slot
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            source_path,
                            chunk.filename,
                            chunk.section,
                            chunk.page,
                            chunk.chunk_index,
                            chunk.text,
                            tenant_id,
                            department,
                            effective_from,
                            expires_at,
                            int(slot),
                        ),
                    )
                    rowid = int(cur.lastrowid)
                    for role in roles:
                        acl_rows.append((rowid, role))

                if acl_rows:
                    cur.executemany(
                        "INSERT OR IGNORE INTO chunk_acls (chunk_rowid, role) VALUES (?, ?)",
                        acl_rows,
                    )

                doc_rows: List[Tuple[Any, ...]] = []
                for doc_key in tenant_docs:
                    doc_chunks = grouped_chunks[doc_key]
                    first = doc_chunks[0]
                    t_id, d_id = doc_key
                    source_path = getattr(first, "source_path", "") or first.filename
                    department = (getattr(first, "department", "general") or "general").strip().lower()
                    raw_roles = getattr(first, "acl_roles", ("public",))
                    roles_json = json.dumps(sorted({str(r).strip().lower() for r in raw_roles if str(r).strip()}))
                    effective_from = getattr(first, "effective_from", None)
                    expires_at = getattr(first, "expires_at", None)
                    sha = (
                        content_hashes[doc_key]
                        if content_hashes is not None and doc_key in content_hashes
                        else compute_chunks_sha256(doc_chunks)
                    )
                    doc_rows.append(
                        (
                            t_id,
                            d_id,
                            source_path,
                            first.filename,
                            sha,
                            department,
                            roles_json,
                            effective_from,
                            expires_at,
                        )
                    )

                if doc_rows:
                    cur.executemany(
                        """
                        INSERT INTO documents (
                            tenant_id, doc_id, source_path, filename, content_sha256,
                            department, acl_roles, effective_from, expires_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                        ON CONFLICT(tenant_id, doc_id) DO UPDATE SET
                            source_path = excluded.source_path,
                            filename = excluded.filename,
                            content_sha256 = excluded.content_sha256,
                            department = excluded.department,
                            acl_roles = excluded.acl_roles,
                            effective_from = excluded.effective_from,
                            expires_at = excluded.expires_at,
                            updated_at = datetime('now')
                        """,
                        doc_rows,
                    )
                cur.close()
            self._mutation_seq += 1
            self._slot_cache.clear()
            return len(chunks)

    def active_vector_slots(self) -> List[int]:
        """Return sorted distinct non-null vec_slot values currently referenced by chunks."""
        with self._lock:
            conn = self._get_conn()
            with closing(
                conn.execute("SELECT DISTINCT vec_slot FROM chunks WHERE vec_slot IS NOT NULL ORDER BY vec_slot")
            ) as cur:
                return [int(r[0]) for r in cur.fetchall()]

    def remap_vector_slots(self, slot_map: Mapping[int, int]) -> int:
        """Atomically update chunks.vec_slot values according to `slot_map` inside a transaction."""
        with self._lock:
            conn = self._get_conn()
            with closing(
                conn.execute("SELECT id, vec_slot FROM chunks WHERE vec_slot IS NOT NULL")
            ) as cur:
                rows = cur.fetchall()

            updates: List[Tuple[Optional[int], int]] = []
            for row_id, old_slot in rows:
                new_slot = slot_map.get(int(old_slot))
                if new_slot != int(old_slot):
                    updates.append((new_slot, int(row_id)))

            if not updates:
                return 0

            with conn:
                conn.executemany("UPDATE chunks SET vec_slot = ? WHERE id = ?", updates)
            self._mutation_seq += 1
            self._slot_cache.clear()
            return len(updates)

    def clear_slot_cache(self) -> None:
        """Clear the in-memory eligible_vector_slots LRU cache."""
        with self._lock:
            self._slot_cache.clear()

    def optimize(self) -> None:
        """Compact FTS5 inverted-index b-tree segments after bulk ingestion."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")

    def _run_fts_query(
        self,
        match_expr: str,
        acl_where: str,
        acl_params: List[Any],
        top_k: int,
    ) -> List[Tuple[Any, ...]]:
        sql = f"""
            WITH ranked AS (
                SELECT c.id, -chunks_fts.rank AS score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                  AND {acl_where}
                ORDER BY chunks_fts.rank ASC
                LIMIT ?
            )
            SELECT c.id, c.chunk_id, c.doc_id, c.source_path, c.filename, c.section,
                   c.page, c.chunk_index, c.text, c.tenant_id, c.department,
                   c.effective_from, c.expires_at, ranked.score
            FROM ranked
            JOIN chunks c ON c.id = ranked.id
            ORDER BY ranked.score DESC
        """
        params: List[Any] = [match_expr, *acl_params, int(top_k)]
        conn = self._get_conn()
        with closing(conn.execute(sql, params)) as cur:
            return cur.fetchall()

    def search_fts(self, query: str, access: AccessContext, top_k: int = 10) -> List[Dict[str, Any]]:
        """Execute ACL- and date-prefiltered FTS5 BM25 search inside SQLite."""
        if top_k <= 0 or not access.roles:
            return []
        primary_tokens = list(dict.fromkeys(_TOKEN_RE.findall(fold_diacritics(query).lower())))
        if not primary_tokens:
            return []

        acl_where, acl_params = _build_acl_where(access, alias="c")
        rows: List[Tuple[Any, ...]] = []
        with self._lock:
            # Fast conjunctive pass when multiple query terms co-occur cleanly.
            if len(primary_tokens) >= 2:
                and_expr = " ".join('"' + tok.replace('"', '""') + '"' for tok in primary_tokens)
                rows = self._run_fts_query(and_expr, acl_where, acl_params, top_k)

            if len(rows) < top_k:
                or_expr = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in primary_tokens)
                rows = self._run_fts_query(or_expr, acl_where, acl_params, top_k)
                if not rows:
                    expanded_expr = build_fts5_match_query(query, include_subtokens=True, operator="OR")
                    if expanded_expr and expanded_expr != or_expr:
                        rows = self._run_fts_query(expanded_expr, acl_where, acl_params, top_k)

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = _row_to_chunk_dict(row)
            item["score"] = round(float(row[13]), 6)
            item["retrieval_method"] = "bm25"
            results.append(item)
        return results

    def eligible_vector_slots(self, access: AccessContext) -> Tuple[np.ndarray, np.ndarray]:
        """Return (allowed_ids, allowed_slots) as int64 arrays matching AccessContext and date validity."""
        if not access.roles:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty

        as_of = access.effective_date()
        acl_where, acl_params = _build_acl_where(access, alias="c")
        sql = f"""
            SELECT c.id, c.vec_slot
            FROM chunks c
            WHERE c.vec_slot IS NOT NULL
              AND {acl_where}
        """
        with self._lock:
            conn = self._get_conn()
            with closing(conn.execute("PRAGMA data_version")) as cur:
                data_version = int(cur.fetchone()[0])

            cache_key = (
                access.tenant_id,
                access.roles,
                access.departments,
                as_of,
                self._mutation_seq,
                data_version,
            )
            cached = self._slot_cache.get(cache_key)
            if cached is not None:
                self._slot_cache.move_to_end(cache_key)
                return cached

            with closing(conn.execute(sql, acl_params)) as cur:
                rows = cur.fetchall()

            if not rows:
                empty = np.empty(0, dtype=np.int64)
                result = (empty, empty)
            else:
                arr = np.asarray(rows, dtype=np.int64)
                result = (arr[:, 0], arr[:, 1])

            self._slot_cache[cache_key] = result
            if len(self._slot_cache) > _SLOT_CACHE_MAX_ENTRIES:
                self._slot_cache.popitem(last=False)
            return result

    def fetch_chunks_by_ids(self, ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch full chunk records strictly for the given SQLite rowids."""
        unique_ids = list(dict.fromkeys(int(i) for i in ids))
        if not unique_ids:
            return {}

        placeholders = ",".join("?" for _ in unique_ids)
        sql = f"""
            SELECT id, chunk_id, doc_id, source_path, filename, section,
                   page, chunk_index, text, tenant_id, department,
                   effective_from, expires_at
            FROM chunks
            WHERE id IN ({placeholders})
        """
        with self._lock:
            conn = self._get_conn()
            with closing(conn.execute(sql, unique_ids)) as cur:
                rows = cur.fetchall()

        return {int(row[0]): _row_to_chunk_dict(row) for row in rows}

    def count(self, access: Optional[AccessContext] = None) -> int:
        with self._lock:
            conn = self._get_conn()
            if access is None:
                with closing(conn.execute("SELECT COUNT(*) FROM chunks")) as cur:
                    return int(cur.fetchone()[0])
            if not access.roles:
                return 0
            acl_where, acl_params = _build_acl_where(access, alias="c")
            with closing(conn.execute(f"SELECT COUNT(*) FROM chunks c WHERE {acl_where}", acl_params)) as cur:
                return int(cur.fetchone()[0])

    def list_documents(self, access: Optional[AccessContext] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._get_conn()
            if access is None:
                sql = (
                    "SELECT doc_id, filename, COUNT(*) FROM chunks "
                    "GROUP BY tenant_id, doc_id, filename ORDER BY filename"
                )
                params: List[Any] = []
            else:
                if not access.roles:
                    return []
                acl_where, params = _build_acl_where(access, alias="c")
                sql = (
                    f"SELECT c.doc_id, c.filename, COUNT(*) FROM chunks c "
                    f"WHERE {acl_where} "
                    f"GROUP BY c.tenant_id, c.doc_id, c.filename ORDER BY c.filename"
                )
            with closing(conn.execute(sql, params)) as cur:
                rows = cur.fetchall()
        return [{"doc_id": r[0], "filename": r[1], "chunks": int(r[2])} for r in rows]

    def close(self) -> None:
        with self._lock:
            self._slot_cache.clear()
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def __enter__(self) -> "SQLiteDocumentStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
