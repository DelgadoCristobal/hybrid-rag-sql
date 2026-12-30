"""Disk-backed hybrid document index: Memmap float16 Dense + SQLite FTS5 BM25 + RRF."""
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hybrid_rag_sql.access import AccessContext
from hybrid_rag_sql.config import Settings, settings
from hybrid_rag_sql.ingestion.doc_loader import (
    Chunk,
    discover_documents_in_dir,
    load_document,
)
from hybrid_rag_sql.retrieval.ports import DocumentStore, VectorStore
from hybrid_rag_sql.retrieval.sqlite_store import (
    SQLiteDocumentStore,
    compute_chunks_sha256,
    fold_diacritics,
    tokenize_for_bm25,
)
from hybrid_rag_sql.retrieval.vector_store import MemmapVectorStore, normalize_rows_f32

_ENCODER_CACHE: Dict[str, Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()
_fold_diacritics = fold_diacritics


@dataclass
class IngestReport:
    """Summary of an incremental document ingestion run."""

    added: int = 0
    updated: int = 0
    skipped: int = 0
    metadata_updated: int = 0
    pruned: int = 0
    warnings: List[str] = field(default_factory=list)
    chunks_indexed: int = 0


def _detect_encoder_dim(encoder: Any) -> Optional[int]:
    """Best-effort inspection of an already-instantiated encoder's embedding dimension without encoding."""
    if encoder is None:
        return None
    dim_fn = getattr(encoder, "get_sentence_embedding_dimension", None)
    if callable(dim_fn):
        try:
            val = dim_fn()
            if isinstance(val, int) and val > 0:
                return val
        except Exception:
            pass
    raw_dim = getattr(encoder, "dim", None)
    if isinstance(raw_dim, int) and raw_dim > 0:
        return raw_dim
    return None


def _default_encoder(model_name: str):
    with _ENCODER_CACHE_LOCK:
        if model_name not in _ENCODER_CACHE:
            from sentence_transformers import SentenceTransformer

            _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
        return _ENCODER_CACHE[model_name]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    return normalize_rows_f32(matrix)


_CONFIDENCE_STOPWORDS = frozenset(
    {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "does", "did", "done", "have", "has", "had", "will", "would", "could", "should",
        "that", "this", "these", "those", "with", "from", "into", "about", "there", "their",
        "been", "being", "were", "your", "ours", "they", "them", "then", "than", "also",
        "para", "como", "cual", "cuales", "donde", "cuando", "quien", "quienes", "sobre",
        "entre", "este", "esta", "estos", "estas", "esos", "esas", "pero", "porque", "tiene",
    }
)


def compute_hybrid_confidence(
    item: Mapping[str, Any],
    *,
    query: str = "",
    rrf_k: int = 60,
    bm25_k: float = 4.0,
) -> float:
    """Calibrated [0, 1] confidence preserving single-channel recall with a dual-channel RRF bonus."""
    rrf_score = float(item.get("score", 0.0))
    max_rrf = 2.0 / (max(1, int(rrf_k)) + 1)
    rrf_norm = min(1.0, max(0.0, rrf_score / max_rrf)) if max_rrf > 0 else 0.0
    dense_pos = max(0.0, float(item.get("dense_score", 0.0)))
    bm25_raw = max(0.0, float(item.get("bm25_score", 0.0)))
    bm25_norm = (bm25_raw / (bm25_raw + bm25_k)) if bm25_raw > 0.0 else 0.0

    lexical_norm = 0.0
    if query and item.get("text"):
        q_terms = {
            t for t in tokenize_for_bm25(query) if len(t) >= 4 and t not in _CONFIDENCE_STOPWORDS
        }
        if q_terms:
            d_terms = set(tokenize_for_bm25(str(item["text"])))
            lexical_norm = 0.7 * (len(q_terms & d_terms) / len(q_terms))

    strength = max(dense_pos, bm25_norm, lexical_norm)
    return round(min(1.0, 0.85 * strength + 0.15 * rrf_norm), 6)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[List[Dict[str, Any]]],
    *,
    rrf_k: int = 60,
    top_k: int = 10,
    query: str = "",
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked candidate lists by rank without needing comparable score scales."""
    scores: Dict[str, float] = {}
    items: Dict[str, Dict[str, Any]] = {}
    method_scores: Dict[str, Dict[str, float]] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in items:
                items[cid] = dict(item)
            method = item.get("retrieval_method")
            if method in {"dense", "bm25"} and "score" in item:
                method_scores.setdefault(cid, {})[f"{method}_score"] = float(item["score"])
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: max(1, top_k)]
    result: List[Dict[str, Any]] = []
    for cid, score in ordered:
        entry = dict(items[cid])
        entry.update(method_scores.get(cid, {}))
        entry["score"] = round(score, 6)
        entry["confidence"] = compute_hybrid_confidence(entry, query=query, rrf_k=rrf_k)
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
        config: Optional[Settings] = None,
    ):
        self.config = config if config is not None else settings
        self.db_path = Path(db_path) if db_path else self.config.docs_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model or self.config.embedding_model
        self._encoder = encoder
        self._lock = threading.RLock()
        self._owns_vector_store = vector_store is None
        self._owns_document_store = document_store is None

        self._vector_store: VectorStore = (
            vector_store if vector_store is not None else MemmapVectorStore(self.db_path)
        )
        try:
            self._doc_store: DocumentStore = (
                document_store
                if document_store is not None
                else SQLiteDocumentStore(
                    self.db_path,
                    legacy_embedding_migrator=self._vector_store.append_vectors,
                )
            )
            self._validate_open_meta()
        except Exception:
            self.close()
            raise

    def _validate_open_meta(self) -> None:
        encoder_dim = _detect_encoder_dim(self._encoder)
        vec_dim = self._vector_store.dim if self._vector_store.dim > 0 else None
        if encoder_dim is not None and vec_dim is not None and encoder_dim != vec_dim:
            raise ValueError(
                f"Embedding dimension mismatch: vector store uses {vec_dim}, got encoder dim {encoder_dim}."
            )
        check_dim = encoder_dim if encoder_dim is not None else vec_dim
        self._doc_store.validate_index_meta(
            embedding_model=self.embedding_model,
            embedding_dim=check_dim,
        )

    @property
    def document_store(self) -> DocumentStore:
        return self._doc_store

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        with self._lock:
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
        batch_size: int = 64,
        content_hashes: Optional[Mapping[Tuple[str, str], str]] = None,
    ) -> int:
        """Idempotently replace chunks scoped by (tenant_id, doc_id) using whole-document batching."""
        if not chunks:
            return 0
        eff_batch_size = max(1, int(batch_size))

        seen_keys: set[Tuple[str, str]] = set()
        duplicate_ids: List[str] = []
        doc_groups: Dict[Tuple[str, str], List[int]] = {}
        for pos, chunk in enumerate(chunks):
            tenant = str(getattr(chunk, "tenant_id", "default") or "").strip()
            if not tenant:
                raise ValueError("Chunk tenant_id must be a non-empty string.")
            key = (tenant, chunk.chunk_id)
            if key in seen_keys:
                duplicate_ids.append(f"{tenant}:{chunk.chunk_id}")
            else:
                seen_keys.add(key)
            doc_groups.setdefault((tenant, chunk.doc_id), []).append(pos)

        if duplicate_ids:
            sample = ", ".join(sorted(set(duplicate_ids))[:5])
            raise ValueError(f"Duplicate chunk_id(s) detected in batch: {sample}")

        precomputed: Optional[np.ndarray] = None
        if embeddings is not None:
            precomputed = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
            if precomputed.shape[0] != len(chunks):
                raise ValueError(
                    f"Precomputed embeddings count ({precomputed.shape[0]}) does not match chunks count ({len(chunks)})."
                )

        # Pack whole documents into batches so a single document is never split across upserts.
        batches: List[List[Tuple[Tuple[str, str], List[int]]]] = []
        cur_batch: List[Tuple[Tuple[str, str], List[int]]] = []
        cur_size = 0
        for doc_key, indices in doc_groups.items():
            doc_len = len(indices)
            if cur_batch and cur_size + doc_len > eff_batch_size:
                batches.append(cur_batch)
                cur_batch = []
                cur_size = 0
            cur_batch.append((doc_key, indices))
            cur_size += doc_len
        if cur_batch:
            batches.append(cur_batch)

        total_indexed = 0
        with self._lock:
            self._doc_store.validate_index_meta(
                embedding_model=self.embedding_model,
                embedding_dim=int(precomputed.shape[1]) if precomputed is not None else _detect_encoder_dim(self._encoder),
            )
            for batch in batches:
                batch_indices = [pos for _, idxs in batch for pos in idxs]
                batch_chunks = [chunks[pos] for pos in batch_indices]
                if precomputed is not None:
                    embs = precomputed[batch_indices]
                else:
                    embs = self._encode([c.text for c in batch_chunks])

                dim = int(embs.shape[1])
                if self._vector_store.dim > 0 and self._vector_store.dim != dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: vector store uses {self._vector_store.dim}, got {dim}."
                    )
                self._doc_store.ensure_index_meta(
                    embedding_model=self.embedding_model,
                    embedding_dim=dim,
                )
                batch_hashes = (
                    {doc_key: content_hashes[doc_key] for doc_key, _ in batch if doc_key in content_hashes}
                    if content_hashes is not None
                    else None
                )
                slots = self._vector_store.append_vectors(embs)
                total_indexed += self._doc_store.upsert_chunks(
                    batch_chunks,
                    slots,
                    content_hashes=batch_hashes,
                )
        return total_indexed

    def ingest_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        content_hashes: Optional[Mapping[Tuple[str, str], str]] = None,
        prune: bool = False,
        tenant_id: Optional[str] = None,
        batch_size: int = 64,
    ) -> IngestReport:
        """Incrementally ingest pre-built chunks using SHA-256 content hashes and ACL metadata diffs."""
        report = IngestReport()
        grouped: Dict[Tuple[str, str], List[Chunk]] = {}
        for chunk in chunks:
            t_id = str(getattr(chunk, "tenant_id", "default") or "").strip()
            if not t_id:
                raise ValueError("Chunk tenant_id must be a non-empty string.")
            grouped.setdefault((t_id, chunk.doc_id), []).append(chunk)

        scoped_override: Optional[str] = None
        if tenant_id is not None:
            scoped_override = str(tenant_id).strip()
            if not scoped_override:
                raise ValueError("tenant_id must be a non-empty string when specified.")

        with self._lock:
            self._doc_store.validate_index_meta(
                embedding_model=self.embedding_model,
                embedding_dim=_detect_encoder_dim(self._encoder),
            )
            existing = self._doc_store.get_documents_state()
            seen_by_tenant: Dict[str, set[str]] = {}
            if scoped_override is not None:
                seen_by_tenant.setdefault(scoped_override, set())

            queued_chunks: List[Chunk] = []
            queued_hashes: Dict[Tuple[str, str], str] = {}

            for doc_key, doc_chunks in grouped.items():
                t_id, d_id = doc_key
                seen_by_tenant.setdefault(t_id, set()).add(d_id)
                first = doc_chunks[0]
                eff_dept = str(getattr(first, "department", "general") or "general").strip().lower() or "general"
                eff_roles = tuple(
                    sorted({str(r).strip().lower() for r in getattr(first, "acl_roles", ("public",)) if str(r).strip()})
                )
                eff_from = getattr(first, "effective_from", None)
                eff_exp = getattr(first, "expires_at", None)
                sha = (
                    content_hashes[doc_key]
                    if content_hashes is not None and doc_key in content_hashes
                    else compute_chunks_sha256(doc_chunks)
                )

                prev = existing.get(doc_key)
                if prev is not None and prev["content_sha256"] == sha:
                    prev_acl = (prev["department"], prev["acl_roles"], prev["effective_from"], prev["expires_at"])
                    cur_acl = (eff_dept, eff_roles, eff_from, eff_exp)
                    if prev_acl == cur_acl:
                        report.skipped += 1
                    else:
                        self._doc_store.update_document_acl(
                            t_id,
                            d_id,
                            department=eff_dept,
                            acl_roles=eff_roles,
                            effective_from=eff_from,
                            expires_at=eff_exp,
                        )
                        report.metadata_updated += 1
                else:
                    queued_chunks.extend(doc_chunks)
                    queued_hashes[doc_key] = sha
                    if prev is not None:
                        report.updated += 1
                    else:
                        report.added += 1

            if queued_chunks:
                report.chunks_indexed = self.index_chunks(
                    queued_chunks,
                    batch_size=batch_size,
                    content_hashes=queued_hashes,
                )

            if prune:
                if scoped_override is not None:
                    active_tenants = {scoped_override}
                elif seen_by_tenant:
                    active_tenants = set(seen_by_tenant.keys())
                else:
                    active_tenants = {"default"}

                for t_id in sorted(active_tenants):
                    stored_ids = self._doc_store.list_doc_ids_for_tenant(t_id)
                    to_prune = sorted(stored_ids - seen_by_tenant.get(t_id, set()))
                    if to_prune:
                        self._doc_store.delete_by_doc_ids(to_prune, tenant_id=t_id)
                        report.pruned += len(to_prune)

                if report.pruned > 0:
                    self.compact()

        return report

    def ingest_directory(
        self,
        directory: Path,
        *,
        max_chars: Optional[int] = None,
        tenant_id: Optional[str] = None,
        department: Optional[str] = None,
        acl_roles: Optional[Sequence[str]] = None,
        effective_from: Optional[str] = None,
        expires_at: Optional[str] = None,
        infer_department_from_folders: bool = False,
        allow_frontmatter_acl: bool = False,
        prune: bool = False,
        batch_size: int = 64,
    ) -> IngestReport:
        """Incrementally ingest a directory of documents with SHA-256 skip, ACL-only updates, and optional pruning."""
        report = IngestReport()
        eff_max_chars = self.config.chunk_max_chars if max_chars is None else int(max_chars)
        scoped_override: Optional[str] = None
        if tenant_id is not None:
            scoped_override = str(tenant_id).strip()
            if not scoped_override:
                raise ValueError("tenant_id must be a non-empty string when specified.")

        discovered = discover_documents_in_dir(
            directory,
            tenant_id=scoped_override,
            department=department,
            acl_roles=acl_roles,
            effective_from=effective_from,
            expires_at=expires_at,
            infer_department_from_folders=infer_department_from_folders,
            allow_frontmatter_acl=allow_frontmatter_acl,
        )

        with self._lock:
            self._doc_store.validate_index_meta(
                embedding_model=self.embedding_model,
                embedding_dim=_detect_encoder_dim(self._encoder),
            )
            existing = self._doc_store.get_documents_state()
            seen_by_tenant: Dict[str, set[str]] = {}
            if scoped_override is not None:
                seen_by_tenant.setdefault(scoped_override, set())

            queued_chunks: List[Chunk] = []
            queued_hashes: Dict[Tuple[str, str], str] = {}
            pending_acl_updates: List[Any] = []
            emptied_docs: List[Tuple[str, str]] = []

            for disc in discovered:
                doc_key = (disc.tenant_id, disc.doc_id)
                seen_by_tenant.setdefault(disc.tenant_id, set()).add(disc.doc_id)
                prev = existing.get(doc_key)

                if prev is not None and prev["content_sha256"] == disc.content_sha256:
                    prev_acl = (prev["department"], prev["acl_roles"], prev["effective_from"], prev["expires_at"])
                    cur_acl = (disc.department, disc.acl_roles, disc.effective_from, disc.expires_at)
                    if prev_acl == cur_acl:
                        report.skipped += 1
                    else:
                        pending_acl_updates.append(disc)
                    continue

                doc_chunks = load_document(
                    disc.path,
                    max_chars=eff_max_chars,
                    doc_id=disc.doc_id,
                    display_name=disc.display_name,
                    tenant_id=scoped_override,
                    department=department,
                    acl_roles=acl_roles,
                    effective_from=effective_from,
                    expires_at=expires_at,
                    default_metadata=disc.default_metadata,
                    manifest_metadata=disc.manifest_metadata,
                    allow_frontmatter_acl=allow_frontmatter_acl,
                    warnings=report.warnings,
                )
                if doc_chunks:
                    queued_chunks.extend(doc_chunks)
                    queued_hashes[doc_key] = disc.content_sha256
                    if prev is not None:
                        report.updated += 1
                    else:
                        report.added += 1
                elif prev is not None:
                    emptied_docs.append(doc_key)

            if queued_chunks:
                report.chunks_indexed = self.index_chunks(
                    queued_chunks,
                    batch_size=batch_size,
                    content_hashes=queued_hashes,
                )

            for disc in pending_acl_updates:
                self._doc_store.update_document_acl(
                    disc.tenant_id,
                    disc.doc_id,
                    department=disc.department,
                    acl_roles=disc.acl_roles,
                    effective_from=disc.effective_from,
                    expires_at=disc.expires_at,
                )
                report.metadata_updated += 1

            if emptied_docs:
                emptied_by_tenant: Dict[str, List[str]] = {}
                for t_id, d_id in emptied_docs:
                    emptied_by_tenant.setdefault(t_id, []).append(d_id)
                for t_id, doc_ids in sorted(emptied_by_tenant.items()):
                    self._doc_store.delete_by_doc_ids(doc_ids, tenant_id=t_id)
                    report.pruned += len(doc_ids)

            if prune:
                if scoped_override is not None:
                    active_tenants = {scoped_override}
                elif seen_by_tenant:
                    active_tenants = set(seen_by_tenant.keys())
                else:
                    active_tenants = {"default"}

                for t_id in sorted(active_tenants):
                    stored_ids = self._doc_store.list_doc_ids_for_tenant(t_id)
                    to_prune = sorted(stored_ids - seen_by_tenant.get(t_id, set()))
                    if to_prune:
                        self._doc_store.delete_by_doc_ids(to_prune, tenant_id=t_id)
                        report.pruned += len(to_prune)

            if report.pruned > 0:
                self.compact()

        return report

    def count(self, access: Optional[AccessContext] = None) -> int:
        with self._lock:
            return self._doc_store.count(access=access)

    def list_documents(self, access: Optional[AccessContext] = None) -> List[Dict[str, Any]]:
        with self._lock:
            return self._doc_store.list_documents(access=access)

    def search_dense(
        self,
        query: str,
        top_k: Optional[int] = None,
        *,
        access: Optional[AccessContext] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        eff_top_k = self.config.dense_top_k if top_k is None else int(top_k)
        if eff_top_k <= 0:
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
            self._doc_store.validate_index_meta(
                embedding_model=self.embedding_model,
                embedding_dim=int(q_vec.shape[0]),
            )
            allowed_ids, allowed_slots = self._doc_store.eligible_vector_slots(ctx)
            if len(allowed_slots) == 0:
                return []
            winners = self._vector_store.search(q_vec, allowed_slots, allowed_ids, top_k=eff_top_k)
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
        top_k: Optional[int] = None,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        access: Optional[AccessContext] = None,
    ) -> List[Dict[str, Any]]:
        del k1, b  # Retained for API compatibility; SQLite FTS5 computes BM25 natively.
        eff_top_k = self.config.bm25_top_k if top_k is None else int(top_k)
        if not query or not query.strip() or eff_top_k <= 0:
            return []
        ctx = access if access is not None else AccessContext.default()
        if not ctx.roles:
            return []
        with self._lock:
            return self._doc_store.search_fts(query, access=ctx, top_k=eff_top_k)

    def search_hybrid(
        self,
        query: str,
        *,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
        top_k: Optional[int] = None,
        access: Optional[AccessContext] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        eff_dense = self.config.dense_top_k if dense_top_k is None else int(dense_top_k)
        eff_bm25 = self.config.bm25_top_k if bm25_top_k is None else int(bm25_top_k)
        eff_rrf_k = self.config.rrf_k if rrf_k is None else int(rrf_k)
        eff_top_k = self.config.rrf_top_k if top_k is None else int(top_k)
        ctx = access if access is not None else AccessContext.default()
        if not ctx.roles or eff_top_k <= 0:
            return []
        with self._lock:
            dense_hits = self.search_dense(query, top_k=eff_dense, access=ctx, query_vector=query_vector)
            bm25_hits = self.search_bm25(query, top_k=eff_bm25, access=ctx)
            return reciprocal_rank_fusion([dense_hits, bm25_hits], rrf_k=eff_rrf_k, top_k=eff_top_k, query=query)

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
            if self._owns_vector_store and getattr(self, "_vector_store", None) is not None:
                self._vector_store.close()
            if self._owns_document_store and getattr(self, "_doc_store", None) is not None:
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
    "IngestReport",
    "compute_hybrid_confidence",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]
