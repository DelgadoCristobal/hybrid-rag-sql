"""Disk-backed hybrid document index: Memmap float16 Dense + SQLite FTS5 BM25 + RRF."""
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from pyme_rag.access import AccessContext
from pyme_rag.config import settings
from pyme_rag.ingestion.doc_loader import Chunk
from pyme_rag.retrieval.ports import DocumentStore, VectorStore
from pyme_rag.retrieval.sqlite_store import SQLiteDocumentStore, fold_diacritics, tokenize_for_bm25
from pyme_rag.retrieval.vector_store import MemmapVectorStore, normalize_rows_f32

_ENCODER_CACHE: Dict[str, Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()
_fold_diacritics = fold_diacritics


def _default_encoder(model_name: str):
    with _ENCODER_CACHE_LOCK:
        if model_name not in _ENCODER_CACHE:
            from sentence_transformers import SentenceTransformer

            _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
        return _ENCODER_CACHE[model_name]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    return normalize_rows_f32(matrix)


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
    """Disk-backed hybrid document index combining Memmap float16 Dense search and SQLite FTS5 BM25."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        embedding_model: Optional[str] = None,
        encoder: Any = None,
        *,
        document_store: Optional[DocumentStore] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.db_path = Path(db_path) if db_path else settings.docs_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or settings.embedding_model
        self._encoder = encoder
        self._lock = threading.RLock()
        self._owns_vector_store = vector_store is None
        self._owns_document_store = document_store is None

        self._vector_store: VectorStore = (
            vector_store if vector_store is not None else MemmapVectorStore(self.db_path)
        )
        self._doc_store: DocumentStore = (
            document_store
            if document_store is not None
            else SQLiteDocumentStore(
                self.db_path,
                legacy_embedding_migrator=self._vector_store.append_vectors,
            )
        )

    @property
    def document_store(self) -> DocumentStore:
        return self._doc_store

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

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

    def index_chunks(
        self,
        chunks: List[Chunk],
        *,
        embeddings: Optional[np.ndarray] = None,
    ) -> int:
        """Idempotently replace chunks scoped by (tenant_id, doc_id)."""
        if not chunks:
            return 0
        seen_keys: set[tuple[str, str]] = set()
        duplicate_ids: List[str] = []
        for chunk in chunks:
            tenant = str(getattr(chunk, "tenant_id", "default") or "").strip()
            if not tenant:
                raise ValueError("Chunk tenant_id must be a non-empty string.")
            key = (tenant, chunk.chunk_id)
            if key in seen_keys:
                duplicate_ids.append(f"{tenant}:{chunk.chunk_id}")
            else:
                seen_keys.add(key)
        if duplicate_ids:
            sample = ", ".join(sorted(set(duplicate_ids))[:5])
            raise ValueError(f"Duplicate chunk_id(s) detected in batch: {sample}")

        if embeddings is not None:
            embs = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
            if embs.shape[0] != len(chunks):
                raise ValueError(
                    f"Precomputed embeddings count ({embs.shape[0]}) does not match chunks count ({len(chunks)})."
                )
        else:
            embs = self._encode([c.text for c in chunks])

        with self._lock:
            slots = self._vector_store.append_vectors(embs)
            return self._doc_store.upsert_chunks(chunks, slots)

    def count(self, access: Optional[AccessContext] = None) -> int:
        with self._lock:
            return self._doc_store.count(access=access)

    def list_documents(self, access: Optional[AccessContext] = None) -> List[Dict[str, Any]]:
        with self._lock:
            return self._doc_store.list_documents(access=access)

    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        *,
        access: Optional[AccessContext] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        if query_vector is None and (not query or not query.strip()):
            return []
        ctx = access if access is not None else AccessContext.default()
        if not ctx.roles:
            return []

        q_vec = (
            np.asarray(query_vector, dtype=np.float32).reshape(-1)
            if query_vector is not None
            else self._encode([query])[0]
        )

        with self._lock:
            allowed_ids, allowed_slots = self._doc_store.eligible_vector_slots(ctx)
            if len(allowed_slots) == 0:
                return []
            winners = self._vector_store.search(q_vec, allowed_slots, allowed_ids, top_k=top_k)
            if not winners:
                return []
            records = self._doc_store.fetch_chunks_by_ids([row_id for row_id, _ in winners])

        results: List[Dict[str, Any]] = []
        for row_id, score in winners:
            rec = records.get(row_id)
            if rec is None:
                continue
            results.append({**rec, "score": round(float(score), 6), "retrieval_method": "dense"})
        return results

    def search_bm25(
        self,
        query: str,
        top_k: int = 10,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        access: Optional[AccessContext] = None,
    ) -> List[Dict[str, Any]]:
        del k1, b  # Retained for API compatibility; SQLite FTS5 computes BM25 natively.
        if not query or not query.strip() or top_k <= 0:
            return []
        ctx = access if access is not None else AccessContext.default()
        if not ctx.roles:
            return []
        with self._lock:
            return self._doc_store.search_fts(query, access=ctx, top_k=top_k)

    def search_hybrid(
        self,
        query: str,
        *,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        rrf_k: int = 60,
        top_k: int = 10,
        access: Optional[AccessContext] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        ctx = access if access is not None else AccessContext.default()
        if not ctx.roles or top_k <= 0:
            return []
        with self._lock:
            dense_hits = self.search_dense(query, top_k=dense_top_k, access=ctx, query_vector=query_vector)
            bm25_hits = self.search_bm25(query, top_k=bm25_top_k, access=ctx)
            return reciprocal_rank_fusion([dense_hits, bm25_hits], rrf_k=rrf_k, top_k=top_k)

    def delete_by_doc_ids(self, doc_ids: Sequence[str], *, tenant_id: Optional[str] = None) -> int:
        """Delete chunks matching `doc_ids`, optionally scoped to a single `tenant_id`."""
        with self._lock:
            return self._doc_store.delete_by_doc_ids(doc_ids, tenant_id=tenant_id)

    def compact(self) -> Dict[str, int]:
        """Reclaim dead vector slots by rewriting only active vectors and remapping chunks.vec_slot."""
        with self._lock:
            before_capacity = self._vector_store.capacity
            active_slots = self._doc_store.active_vector_slots()
            slot_map = self._vector_store.compact(active_slots)
            remapped = self._doc_store.remap_vector_slots(slot_map)
            return {
                "before_capacity": before_capacity,
                "after_capacity": self._vector_store.capacity,
                "remapped_chunks": remapped,
            }

    def optimize(self) -> None:
        """Compact underlying document store index structures (e.g., FTS5 segments) after bulk loads."""
        with self._lock:
            opt_fn = getattr(self._doc_store, "optimize", None)
            if callable(opt_fn):
                opt_fn()

    def close(self) -> None:
        with self._lock:
            if self._owns_vector_store:
                self._vector_store.close()
            if self._owns_document_store:
                self._doc_store.close()

    def __enter__(self) -> "HybridDocIndex":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "HybridDocIndex",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]
