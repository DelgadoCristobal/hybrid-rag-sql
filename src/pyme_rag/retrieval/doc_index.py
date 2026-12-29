"""SQLite-backed hybrid document index: Dense cosine + pure-Python Okapi BM25 + RRF."""
from collections import Counter
from contextlib import closing
import math
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence
import unicodedata

import numpy as np

from pyme_rag.config import settings
from pyme_rag.ingestion.doc_loader import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)
_ENCODER_CACHE: Dict[str, Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()


def _fold_diacritics(text: str) -> str:
    """Fold Unicode diacritics via NFKD normalization, stripping combining marks (Mn)."""
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text folding diacritics and preserving codes like 'cm-100' while emitting split sub-tokens."""
    folded = _fold_diacritics(text).lower()
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(folded):
        tokens.append(raw)
        if "-" in raw or "_" in raw:
            parts = [p for p in re.split(r"[-_]", raw) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def _default_encoder(model_name: str):
    with _ENCODER_CACHE_LOCK:
        if model_name not in _ENCODER_CACHE:
            from sentence_transformers import SentenceTransformer

            _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
        return _ENCODER_CACHE[model_name]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def reciprocal_rank_fusion(
    ranked_lists: Sequence[List[Dict[str, Any]]],
    *,
    rrf_k: int = 60,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked candidate lists by rank without needing comparable score scales."""
    scores: Dict[str, float] = {}
    items: Dict[str, Dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in items:
                items[cid] = dict(item)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: max(1, top_k)]
    result: List[Dict[str, Any]] = []
    for cid, score in ordered:
        entry = dict(items[cid])
        entry["score"] = round(score, 6)
        entry["retrieval_method"] = "hybrid_rrf"
        result.append(entry)
    return result


class HybridDocIndex:
    """Single-file SQLite document index combining Dense embeddings and Okapi BM25."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        embedding_model: Optional[str] = None,
        encoder: Any = None,
    ):
        self.db_path = Path(db_path) if db_path else settings.docs_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or settings.embedding_model
        self._encoder = encoder
        self._lock = threading.RLock()
        self._init_schema()
        self._cache_dirty = True
        self._records: List[Dict[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None
        self._tf: List[Counter] = []
        self._doc_lens: List[int] = []
        self._avg_len: float = 0.0
        self._df: Dict[str, int] = {}

    def _get_encoder(self):
        if self._encoder is None:
            self._encoder = _default_encoder(self.embedding_model)
        return self._encoder

    def _encode(self, texts: List[str]) -> np.ndarray:
        raw = self._get_encoder().encode(texts, convert_to_numpy=True)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return _normalize_rows(arr)

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    section TEXT NOT NULL,
                    page INTEGER,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")

    def index_chunks(self, chunks: List[Chunk]) -> int:
        """Idempotently replace chunks for every doc_id present in `chunks`."""
        if not chunks:
            return 0
        seen_ids: set[str] = set()
        duplicate_ids: List[str] = []
        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                duplicate_ids.append(chunk.chunk_id)
            else:
                seen_ids.add(chunk.chunk_id)
        if duplicate_ids:
            sample = ", ".join(sorted(set(duplicate_ids))[:5])
            raise ValueError(f"Duplicate chunk_id(s) detected in batch: {sample}")

        with self._lock:
            doc_ids = sorted({c.doc_id for c in chunks})
            embeddings = self._encode([c.text for c in chunks])
            rows = [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.filename,
                    c.section,
                    c.page,
                    c.chunk_index,
                    c.text,
                    embeddings[i].tobytes(),
                )
                for i, c in enumerate(chunks)
            ]
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn, conn:
                conn.executemany("DELETE FROM chunks WHERE doc_id = ?", [(d,) for d in doc_ids])
                conn.executemany(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, filename, section, page, chunk_index, text, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            self._cache_dirty = True
            return len(rows)

    def count(self) -> int:
        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                with closing(conn.execute("SELECT COUNT(*) FROM chunks")) as cur:
                    return int(cur.fetchone()[0])

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._lock:
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                with closing(
                    conn.execute(
                        "SELECT doc_id, filename, COUNT(*) FROM chunks GROUP BY doc_id, filename ORDER BY filename"
                    )
                ) as cur:
                    rows = cur.fetchall()
        return [{"doc_id": r[0], "filename": r[1], "chunks": r[2]} for r in rows]

    def _ensure_loaded(self) -> None:
        with self._lock:
            if not self._cache_dirty:
                return
            with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
                with closing(
                    conn.execute(
                        "SELECT chunk_id, doc_id, filename, section, page, chunk_index, text, embedding "
                        "FROM chunks ORDER BY doc_id, chunk_index"
                    )
                ) as cur:
                    rows = cur.fetchall()

            records: List[Dict[str, Any]] = []
            embs: List[np.ndarray] = []
            tf_list: List[Counter] = []
            doc_lens: List[int] = []
            df: Dict[str, int] = {}

            for cid, doc_id, fname, sec, page, cidx, text, blob in rows:
                records.append(
                    {
                        "chunk_id": cid,
                        "doc_id": doc_id,
                        "filename": fname,
                        "section": sec,
                        "page": page,
                        "chunk_index": cidx,
                        "text": text,
                    }
                )
                embs.append(np.frombuffer(blob, dtype=np.float32))
                toks = tokenize_for_bm25(text)
                counts = Counter(toks)
                tf_list.append(counts)
                doc_lens.append(len(toks))
                for term in counts:
                    df[term] = df.get(term, 0) + 1

            self._records = records
            self._matrix = _normalize_rows(np.vstack(embs)) if embs else None
            self._tf = tf_list
            self._doc_lens = doc_lens
            self._avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 0.0
            self._df = df
            self._cache_dirty = False

    def search_dense(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not query or not query.strip() or top_k <= 0:
            return []
        with self._lock:
            self._ensure_loaded()
            if self._matrix is None or not self._records:
                return []
            q_vec = self._encode([query])[0]
            sims = self._matrix @ q_vec
            k = min(top_k, len(self._records))
            top_idx = np.argsort(-sims)[:k]
            return [
                {**self._records[int(i)], "score": round(float(sims[int(i)]), 6), "retrieval_method": "dense"}
                for i in top_idx
            ]

    def search_bm25(self, query: str, top_k: int = 10, k1: float = 1.5, b: float = 0.75) -> List[Dict[str, Any]]:
        if not query or not query.strip() or top_k <= 0:
            return []
        with self._lock:
            self._ensure_loaded()
            n_docs = len(self._records)
            if n_docs == 0 or self._avg_len <= 0:
                return []
            q_terms = tokenize_for_bm25(query)
            if not q_terms:
                return []

            scores = [0.0] * n_docs
            for term in q_terms:
                df_t = self._df.get(term, 0)
                if df_t == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))
                for i, counts in enumerate(self._tf):
                    freq = counts.get(term, 0)
                    if freq == 0:
                        continue
                    denom = freq + k1 * (1.0 - b + b * self._doc_lens[i] / self._avg_len)
                    scores[i] += idf * (freq * (k1 + 1.0)) / denom

            ranked = sorted(((i, s) for i, s in enumerate(scores) if s > 0.0), key=lambda x: x[1], reverse=True)
            return [
                {**self._records[i], "score": round(s, 6), "retrieval_method": "bm25"}
                for i, s in ranked[:top_k]
            ]

    def search_hybrid(
        self,
        query: str,
        *,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        rrf_k: int = 60,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            dense_hits = self.search_dense(query, top_k=dense_top_k)
            bm25_hits = self.search_bm25(query, top_k=bm25_top_k)
            return reciprocal_rank_fusion([dense_hits, bm25_hits], rrf_k=rrf_k, top_k=top_k)
