"""Hexagonal storage port Protocols for swappable document and vector backends."""
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from hybrid_rag_sql.access import AccessContext
from hybrid_rag_sql.ingestion.doc_loader import Chunk


@runtime_checkable
class DocumentStore(Protocol):
    """Port for persistent chunk metadata, ACL pre-filtering, and lexical search."""

    def init_schema(self) -> None: ...

    def get_index_meta(self) -> Dict[str, str]: ...

    def set_index_meta(self, values: Mapping[str, str]) -> Dict[str, str]: ...

    def validate_index_meta(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
    ) -> Dict[str, str]: ...

    def ensure_index_meta(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
    ) -> Dict[str, str]: ...

    def get_documents_state(
        self,
        *,
        tenant_id: Optional[str] = None,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]: ...

    def list_doc_ids_for_tenant(self, tenant_id: str) -> set[str]: ...

    def update_document_acl(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        department: str = "general",
        acl_roles: Sequence[str] = ("public",),
        effective_from: Optional[str] = None,
        expires_at: Optional[str] = None,
    ) -> int: ...

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        vec_slots: Sequence[int],
        *,
        content_hashes: Optional[Mapping[Tuple[str, str], str]] = None,
    ) -> int: ...

    def delete_by_doc_ids(self, doc_ids: Sequence[str], *, tenant_id: Optional[str] = None) -> int: ...

    def search_fts(self, query: str, access: AccessContext, top_k: int = 10) -> List[Dict[str, Any]]: ...

    def eligible_vector_slots(self, access: AccessContext) -> Tuple[np.ndarray, np.ndarray]: ...

    def fetch_chunks_by_ids(self, ids: Sequence[int]) -> Dict[int, Dict[str, Any]]: ...

    def active_vector_slots(self) -> List[int]: ...

    def remap_vector_slots(self, slot_map: Mapping[int, int]) -> int: ...

    def count(self, access: Optional[AccessContext] = None) -> int: ...

    def list_documents(self, access: Optional[AccessContext] = None) -> List[Dict[str, Any]]: ...

    def close(self) -> None: ...


@runtime_checkable
class VectorStore(Protocol):
    """Port for disk-backed or remote dense vector storage and pre-filtered search."""

    @property
    def dim(self) -> int: ...

    @property
    def capacity(self) -> int: ...

    def append_vectors(self, vectors: np.ndarray) -> List[int]: ...

    def search(
        self,
        query_vec: np.ndarray,
        allowed_slots: np.ndarray,
        allowed_ids: np.ndarray,
        top_k: int,
    ) -> List[Tuple[int, float]]: ...

    def compact(self, active_slots: Sequence[int]) -> Dict[int, int]: ...

    def close(self) -> None: ...
