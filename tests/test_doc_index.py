import hashlib
import numpy as np
import pytest

from hybrid_rag_sql.ingestion.doc_loader import chunk_markdown_sections, load_document
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex, reciprocal_rank_fusion, tokenize_for_bm25


class _HashEncoder:
    def __init__(self, dim: int = 32):
        self.dim = dim

    def encode(self, texts, convert_to_numpy=True):
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in tokenize_for_bm25(text) or [""]:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                vec[digest[0] % self.dim] += 1.0 if digest[1] % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec)) or 1.0
            rows.append(vec / norm)
        return np.vstack(rows)


def test_chunking_preserves_markdown_headings():
    text = "# Policy\n\n## Returns\nReturn within 30 days.\n\n## Fees\nRestocking fee is 15%."
    chunks = chunk_markdown_sections(text, doc_id="rma", filename="rma.md", max_chars=200)
    assert len(chunks) == 2
    assert chunks[0].section == "Returns"
    assert chunks[1].section == "Fees"
    assert "15%" in chunks[1].text


def test_doc_index_idempotent_bm25_exact_code_and_rrf(tmp_path):
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder())
    c1 = chunk_markdown_sections("# Returns\nCustom CM-501 parts are non-refundable.", doc_id="rma", filename="rma.md")
    c2 = chunk_markdown_sections("# SLA\nGold tier response time is 4 hours.", doc_id="sla", filename="sla.md")

    assert idx.index_chunks(c1 + c2) == 2
    assert idx.count() == 2

    # Re-indexing same doc_id replaces stale chunks without duplicates.
    c1_v2 = chunk_markdown_sections("# Returns\nUpdated CM-501 rule: non-refundable.", doc_id="rma", filename="rma.md")
    idx.index_chunks(c1_v2)
    assert idx.count() == 2

    bm25_hits = idx.search_bm25("CM-501 refundable", top_k=2)
    assert bm25_hits and bm25_hits[0]["doc_id"] == "rma"

    dense_hits = idx.search_dense("CM-501", top_k=2)
    assert len(dense_hits) == 2

    fused = reciprocal_rank_fusion([dense_hits, bm25_hits], top_k=2)
    assert fused[0]["retrieval_method"] == "hybrid_rrf"
    assert fused[0]["doc_id"] == "rma"


def test_load_document_unsupported_extension(tmp_path):
    bad = tmp_path / "file.bin"
    bad.write_bytes(b"123")
    with pytest.raises(ValueError, match="Unsupported document extension"):
        load_document(bad)
