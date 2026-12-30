"""Deterministic $0 tests for Phase 2B: incremental ingestion, file guards, hierarchical chunking, and reranker."""
import hashlib
import logging
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import List
import zipfile

import docx
import fitz
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from pyme_rag.access import AccessContext
from pyme_rag.cli import app
from pyme_rag.config import settings
from pyme_rag.ingestion.doc_loader import Chunk, chunk_markdown_sections, load_document, split_sentences
from pyme_rag.ingestion.table_loader import load_table_file
from pyme_rag.retrieval.doc_index import HybridDocIndex, IngestReport, tokenize_for_bm25
from pyme_rag.retrieval.reranker import CrossEncoderReranker
from pyme_rag.retrieval.sqlite_store import SQLiteDocumentStore
from pyme_rag.retrieval.vector_store import MemmapVectorStore


class _CountingHashEncoder:
    """Deterministic offline hash encoder that tracks call count and encoded texts."""

    def __init__(self, dim: int = 32, *, expose_dim: bool = True):
        self._dim = dim
        if expose_dim:
            self.dim = dim
        self.calls: int = 0
        self.encoded_texts: List[str] = []

    def reset_counts(self) -> None:
        self.calls = 0
        self.encoded_texts.clear()

    def encode(self, texts, convert_to_numpy=True):
        self.calls += 1
        self.encoded_texts.extend(texts)
        rows = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            for tok in tokenize_for_bm25(text) or [""]:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                vec[digest[0] % self._dim] += 1.0 if digest[1] % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec)) or 1.0
            rows.append(vec / norm)
        return np.vstack(rows)


# --- MED-05: Incremental SHA-256 Ingestion, index_meta, documents, IngestReport, --prune ---


def test_unchanged_reingest_skips_with_zero_encoder_calls(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.md").write_text("# Policy\nStandard return window is 30 days.", encoding="utf-8")
    (docs_dir / "sla.md").write_text("# SLA\nGold response time is 4 hours.", encoding="utf-8")

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=enc) as idx:
        r1 = idx.ingest_directory(docs_dir)
        assert isinstance(r1, IngestReport)
        assert r1.added == 2
        assert r1.updated == 0
        assert r1.skipped == 0
        assert r1.metadata_updated == 0
        assert r1.pruned == 0
        assert enc.calls > 0

        enc.reset_counts()
        r2 = idx.ingest_directory(docs_dir)
        assert r2.added == 0
        assert r2.updated == 0
        assert r2.skipped == 2
        assert r2.metadata_updated == 0
        assert r2.pruned == 0
        assert enc.calls == 0
        assert enc.encoded_texts == []
        assert idx.count() == 2


def test_acl_only_metadata_update_reuses_vectors_and_updates_retrieval(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "bonus.md").write_text("# Bonus\nExecutive bonus pool is 20 percent.", encoding="utf-8")

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=enc) as idx:
        r1 = idx.ingest_directory(
            docs_dir,
            tenant_id="acme",
            department="hr",
            acl_roles=("hr",),
            effective_from="2026-01-01",
            expires_at="2026-12-31",
        )
        assert r1.added == 1
        assert enc.calls == 1
        before_capacity = idx.vector_store.capacity

        finance_ctx = AccessContext(
            tenant_id="acme",
            roles=frozenset({"finance"}),
            departments=frozenset({"finance"}),
            as_of="2026-06-01",
        )
        hr_ctx = AccessContext(
            tenant_id="acme",
            roles=frozenset({"hr"}),
            departments=frozenset({"hr"}),
            as_of="2026-06-01",
        )
        assert idx.search_bm25("Executive bonus", access=hr_ctx)
        assert idx.search_bm25("Executive bonus", access=finance_ctx) == []
        assert idx.search_dense("Executive bonus", access=finance_ctx) == []

        # Change ACL metadata ONLY (same content hash) -> 0 encoder calls!
        enc.reset_counts()
        r2 = idx.ingest_directory(
            docs_dir,
            tenant_id="acme",
            department="finance",
            acl_roles=("finance",),
            effective_from="2026-01-01",
            expires_at="2026-12-31",
        )
        assert r2.added == 0
        assert r2.updated == 0
        assert r2.skipped == 0
        assert r2.metadata_updated == 1
        assert enc.calls == 0
        assert idx.vector_store.capacity == before_capacity

        # Retrieval immediately reflects updated ACLs across BM25 and Dense.
        assert idx.search_bm25("Executive bonus", access=hr_ctx) == []
        assert idx.search_dense("Executive bonus", access=hr_ctx) == []
        assert [h["doc_id"] for h in idx.search_bm25("Executive bonus", access=finance_ctx)] == ["bonus.md"]
        assert [h["doc_id"] for h in idx.search_dense("Executive bonus", access=finance_ctx)] == ["bonus.md"]


def test_editing_one_of_three_docs_reencodes_only_modified_doc(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("# Alpha\nAlpha stable policy text.", encoding="utf-8")
    (docs_dir / "b.md").write_text("# Beta\nBeta original text version one.", encoding="utf-8")
    (docs_dir / "c.md").write_text("# Gamma\nGamma stable policy text.", encoding="utf-8")

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=enc) as idx:
        r1 = idx.ingest_directory(docs_dir)
        assert r1.added == 3

        # Modify only b.md.
        (docs_dir / "b.md").write_text("# Beta\nBeta updated text version two with CM-777.", encoding="utf-8")
        enc.reset_counts()
        r2 = idx.ingest_directory(docs_dir)
        assert r2.added == 0
        assert r2.updated == 1
        assert r2.skipped == 2
        assert r2.metadata_updated == 0
        assert len(enc.encoded_texts) == 1
        assert "CM-777" in enc.encoded_texts[0]

        hits = idx.search_bm25("CM-777", top_k=5)
        assert [h["doc_id"] for h in hits] == ["b.md"]
        assert idx.count() == 3


def test_prune_removes_deleted_doc_and_vector_slots_without_touching_other_tenants(tmp_path, monkeypatch):
    acme_dir = tmp_path / "acme_docs"
    globex_dir = tmp_path / "globex_docs"
    acme_dir.mkdir()
    globex_dir.mkdir()

    (acme_dir / "keep.md").write_text("# Keep\nAcme keep clause.", encoding="utf-8")
    (acme_dir / "obsolete.md").write_text("# Obsolete\nAcme obsolete clause ZZZ-999.", encoding="utf-8")
    (globex_dir / "shared.md").write_text("# Shared\nGlobex protected clause.", encoding="utf-8")

    enc = _CountingHashEncoder(dim=32)
    db_path = tmp_path / "multi.db"
    with HybridDocIndex(db_path=db_path, encoder=enc) as idx:
        idx.ingest_directory(acme_dir, tenant_id="acme")
        idx.ingest_directory(globex_dir, tenant_id="globex")
        assert idx.count() == 3
        assert idx.vector_store.capacity == 3

        # Delete obsolete.md from acme_dir and re-ingest with prune=True for tenant acme.
        (acme_dir / "obsolete.md").unlink()
        report = idx.ingest_directory(acme_dir, tenant_id="acme", prune=True)
        assert report.skipped == 1
        assert report.pruned == 1

        acme_ctx = AccessContext(tenant_id="acme", roles=frozenset({"public"}))
        globex_ctx = AccessContext(tenant_id="globex", roles=frozenset({"public"}))
        assert [d["doc_id"] for d in idx.list_documents(access=acme_ctx)] == ["keep.md"]
        assert [d["doc_id"] for d in idx.list_documents(access=globex_ctx)] == ["shared.md"]
        assert idx.search_bm25("ZZZ-999", access=acme_ctx) == []
        assert idx.count() == 2
        # Pruned vector slot was physically reclaimed via compact().
        assert idx.vector_store.capacity == 2
        assert idx.search_dense("Globex protected", access=globex_ctx)[0]["doc_id"] == "shared.md"

    # Also verify CLI --prune flag and IngestReport output.
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "cli_storage")
    monkeypatch.setattr("pyme_rag.retrieval.doc_index._default_encoder", lambda _m: _CountingHashEncoder(dim=32))
    cli_dir = tmp_path / "cli_docs"
    cli_dir.mkdir()
    (cli_dir / "d1.md").write_text("# D1\nDoc one.", encoding="utf-8")
    (cli_dir / "d2.md").write_text("# D2\nDoc two.", encoding="utf-8")

    runner = CliRunner()
    res1 = runner.invoke(
        app,
        ["ingest", "--docs", str(cli_dir), "--tables", str(tmp_path / "no_tables"), "--tenant", "acme"],
    )
    assert res1.exit_code == 0, res1.output
    assert "added=2" in res1.output

    (cli_dir / "d2.md").unlink()
    res2 = runner.invoke(
        app,
        ["ingest", "--docs", str(cli_dir), "--tables", str(tmp_path / "no_tables"), "--tenant", "acme", "--prune"],
    )
    assert res2.exit_code == 0, res2.output
    assert "skipped=1" in res2.output
    assert "pruned=1" in res2.output


def test_index_meta_embedding_model_and_dim_mismatch_raise_value_error(tmp_path):
    db_path = tmp_path / "meta.db"
    chunks = chunk_markdown_sections("# Doc\nHello index meta.", doc_id="d.md", filename="d.md")

    with HybridDocIndex(db_path=db_path, embedding_model="model-v1", encoder=_CountingHashEncoder(dim=32)) as idx:
        idx.index_chunks(chunks)
        assert idx.document_store.get_index_meta() == {"embedding_model": "model-v1", "embedding_dim": "32"}

    # Mismatched embedding_model fails fast on open.
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        HybridDocIndex(db_path=db_path, embedding_model="model-v2", encoder=_CountingHashEncoder(dim=32))

    # Mismatched embedding_dim fails fast on open when encoder exposes dim.
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        HybridDocIndex(db_path=db_path, embedding_model="model-v1", encoder=_CountingHashEncoder(dim=64))

    # Even if encoder does not expose .dim, indexing mismatched dim fails fast before writing.
    opaque_wrong_dim = _CountingHashEncoder(dim=64, expose_dim=False)
    with HybridDocIndex(db_path=db_path, embedding_model="model-v1", encoder=opaque_wrong_dim) as idx:
        more = chunk_markdown_sections("# Doc2\nAnother doc.", doc_id="d2.md", filename="d2.md")
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            idx.index_chunks(more)
        assert idx.count() == 1


def test_whole_document_batching_preserves_all_chunks_when_doc_exceeds_batch_size(tmp_path):
    chunks = [
        Chunk(
            chunk_id=f"big.md::chunk_{i}",
            doc_id="big.md",
            filename="big.md",
            section=f"Sec {i}",
            page=None,
            chunk_index=i,
            text=f"Chunk number {i} for large document token_{i}.",
        )
        for i in range(5)
    ]
    small = Chunk(
        chunk_id="small.md::chunk_0",
        doc_id="small.md",
        filename="small.md",
        section="Intro",
        page=None,
        chunk_index=0,
        text="Small standalone document.",
    )

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "batch.db", encoder=enc) as idx:
        written = idx.index_chunks(chunks + [small], batch_size=2)
        assert written == 6
        assert idx.count() == 6
        docs = {d["doc_id"]: d["chunks"] for d in idx.list_documents()}
        assert docs == {"big.md": 5, "small.md": 1}
        # All 5 chunks of big.md are retrievable.
        for i in range(5):
            hits = idx.search_bm25(f"token_{i}", top_k=3)
            assert any(h["chunk_id"] == f"big.md::chunk_{i}" for h in hits)


# --- Phase 2A Round-2 Low Fixes ---


def test_legacy_v2_migration_preserves_secondary_indexes_on_first_session(tmp_path):
    db_path = tmp_path / "legacy_v2_idx.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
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
                vec_slot INTEGER
            )
            """
        )
        conn.execute("CREATE INDEX idx_chunks_doc_id ON chunks(doc_id)")
        conn.execute("CREATE INDEX idx_chunks_tenant_doc ON chunks(tenant_id, doc_id)")
        conn.execute(
            "CREATE INDEX idx_chunks_acl_dates ON chunks(tenant_id, department, effective_from, expires_at, vec_slot)"
        )
        conn.execute("CREATE INDEX idx_chunks_vec_slot ON chunks(vec_slot)")
        conn.execute(
            """
            CREATE TABLE chunk_acls (
                chunk_rowid INTEGER NOT NULL,
                role TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, role),
                FOREIGN KEY(chunk_rowid) REFERENCES chunks(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            INSERT INTO chunks (
                chunk_id, doc_id, source_path, filename, section, page,
                chunk_index, text, tenant_id, department, effective_from, expires_at, vec_slot
            )
            VALUES ('d.md::chunk_0', 'd.md', 'd.md', 'd.md', 'S', NULL, 0, 'Body', 'acme', 'general', NULL, NULL, 0)
            """
        )
        conn.execute("INSERT INTO chunk_acls (chunk_rowid, role) VALUES (1, 'public')")
        conn.commit()
    finally:
        conn.close()

    # Open ONCE without reopening and inspect sqlite_master immediately.
    with SQLiteDocumentStore(db_path) as store:
        cur = store._get_conn().execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='chunks'"
        )
        indexes = {row[0] for row in cur.fetchall()}
        cur.close()
        for expected in (
            "idx_chunks_doc_id",
            "idx_chunks_tenant_doc",
            "idx_chunks_acl_dates",
            "idx_chunks_vec_slot",
        ):
            assert expected in indexes, f"Missing secondary index {expected!r} after first-session migration"


def test_memmap_compact_removes_temp_files_when_os_replace_raises(tmp_path, monkeypatch):
    base = tmp_path / "vec.db"
    with MemmapVectorStore(base) as store:
        store.append_vectors(np.eye(4, dtype=np.float32))

        def _failing_replace(src, dst):
            raise PermissionError("simulated replace lock failure")

        monkeypatch.setattr(os, "replace", _failing_replace)
        with pytest.raises(PermissionError, match="simulated replace lock failure"):
            store.compact([0, 2])

        leftover_tmps = list(tmp_path.glob("*.tmp"))
        assert leftover_tmps == [], f"Leftover temp files not cleaned up: {leftover_tmps}"
        assert store.capacity == 4


# --- HIGH-06: File Guards, Zip-Bomb Protection, DOCX Tables, PDF Caps & Scanned Warning ---


def test_docx_preserves_document_order_and_renders_markdown_pipe_table(tmp_path):
    docx_path = tmp_path / "pricing.docx"
    document = docx.Document()
    document.add_heading("Commercial Policy", level=1)
    document.add_paragraph("Intro paragraph BEFORE_TABLE_MARKER.")
    table = document.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Discount"
    table.cell(1, 0).text = "Silver"
    table.cell(1, 1).text = "10%"
    table.cell(2, 0).text = "Gold"
    table.cell(2, 1).text = "25%"
    document.add_paragraph("Closing paragraph AFTER_TABLE_MARKER.")
    document.save(docx_path)

    chunks = load_document(docx_path, max_chars=2000)
    assert len(chunks) == 1
    body = chunks[0].text
    assert "| Tier | Discount |" in body
    assert "| --- | --- |" in body
    assert "| Gold | 25% |" in body

    # Document order strictly preserved: intro -> table -> closing.
    pos_before = body.index("BEFORE_TABLE_MARKER")
    pos_table = body.index("| Gold | 25% |")
    pos_after = body.index("AFTER_TABLE_MARKER")
    assert pos_before < pos_table < pos_after


def test_pdf_page_cap_raises_and_scanned_pdf_emits_warning_in_report_and_cli(tmp_path, monkeypatch):
    # 1) Page-cap enforcement on a real multi-page PDF.
    big_pdf = tmp_path / "many_pages.pdf"
    pdf = fitz.open()
    for i in range(5):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page {i + 1} content.")
    pdf.save(big_pdf)
    pdf.close()

    monkeypatch.setattr(settings, "max_pdf_pages", 3)
    with pytest.raises(ValueError, match="max_pdf_pages"):
        load_document(big_pdf)

    # 2) Blank / scanned image-only PDF emits a clear warning in IngestReport.warnings and CLI.
    monkeypatch.setattr(settings, "max_pdf_pages", 500)
    docs_dir = tmp_path / "pdf_docs"
    docs_dir.mkdir()
    scanned_pdf = docs_dir / "scanned_invoice.pdf"
    blank = fitz.open()
    blank.new_page()
    blank.new_page()
    blank.save(scanned_pdf)
    blank.close()

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "pdf.db", encoder=enc) as idx:
        report = idx.ingest_directory(docs_dir)
        assert report.warnings
        assert any("scanned" in w.lower() and "scanned_invoice.pdf" in w for w in report.warnings)
        assert idx.count() == 0

    # Verify CLI displays the warning to the user.
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "cli_pdf_storage")
    monkeypatch.setattr("pyme_rag.retrieval.doc_index._default_encoder", lambda _m: _CountingHashEncoder(dim=32))
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        ["ingest", "--docs", str(docs_dir), "--tables", str(tmp_path / "no_tables")],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "WARNING" in cli_res.output
    assert "scanned_invoice.pdf" in cli_res.output


def _make_zip_bomb(path: Path, payload_bytes: int) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("word/document.xml", b"0" * payload_bytes)


def test_file_guards_reject_oversized_and_zip_bombs_before_parsing(tmp_path, monkeypatch):
    # Guard parsers so any call fails the test immediately.
    def _must_not_parse(*args, **kwargs):
        raise AssertionError("Parser was invoked despite file guard violation!")

    monkeypatch.setattr(docx, "Document", _must_not_parse)
    monkeypatch.setattr(pd, "read_excel", _must_not_parse)
    monkeypatch.setattr(pd, "read_csv", _must_not_parse)

    # 1) Oversized file rejected before parsing (both doc_loader and table_loader).
    big_txt = tmp_path / "huge.txt"
    big_txt.write_bytes(b"a" * 2048)
    big_csv = tmp_path / "huge.csv"
    big_csv.write_bytes(b"a,b\n" + b"1,2\n" * 600)

    monkeypatch.setattr(settings, "max_file_bytes", 1024)
    with pytest.raises(ValueError, match="max_file_bytes"):
        load_document(big_txt)
    with pytest.raises(ValueError, match="max_file_bytes"):
        load_table_file(big_csv, tmp_path / "tables.db")

    # 2) Zip-bomb ratio limit rejected for both .docx and .xlsx before parsers run.
    monkeypatch.setattr(settings, "max_file_bytes", 25 * 1024 * 1024)
    monkeypatch.setattr(settings, "max_zip_uncompressed_bytes", 100 * 1024 * 1024)
    monkeypatch.setattr(settings, "max_zip_ratio", 100.0)

    ratio_docx = tmp_path / "ratio_bomb.docx"
    ratio_xlsx = tmp_path / "ratio_bomb.xlsx"
    # 500 KB of zeros compresses to ~550 bytes (~900x ratio >> 100x).
    _make_zip_bomb(ratio_docx, 500_000)
    _make_zip_bomb(ratio_xlsx, 500_000)

    with pytest.raises(ValueError, match="max_zip_ratio"):
        load_document(ratio_docx)
    with pytest.raises(ValueError, match="max_zip_ratio"):
        load_table_file(ratio_xlsx, tmp_path / "tables.db")

    # 3) Zip-bomb total uncompressed size limit rejected for both .docx and .xlsx.
    monkeypatch.setattr(settings, "max_zip_ratio", 10_000.0)
    monkeypatch.setattr(settings, "max_zip_uncompressed_bytes", 100_000)

    with pytest.raises(ValueError, match="max_zip_uncompressed_bytes"):
        load_document(ratio_docx)
    with pytest.raises(ValueError, match="max_zip_uncompressed_bytes"):
        load_table_file(ratio_xlsx, tmp_path / "tables.db")


# --- MED-06: Hierarchical Markdown Chunking & Reranker Truncation ---


def test_hierarchical_markdown_chunking_breadcrumbs_fences_and_non_markdown(tmp_path):
    md = (
        "# Handbook\n\n"
        "## Commercial\n\n"
        "### Pricing\n\n"
        "#### Volume Discounts\n"
        "Orders over 50 units get 15% off.\n\n"
        "```python\n"
        "# Not a heading inside backtick fence\n"
        "## Also not a heading\n"
        "x = 1\n"
        "```\n\n"
        "~~~bash\n"
        "# Not a heading inside tilde fence\n"
        "echo ok\n"
        "~~~\n\n"
        "## Legal\n"
        "Standard governing law is Spain.\n"
    )
    chunks = chunk_markdown_sections(md, doc_id="hb.md", filename="hb.md", max_chars=500)
    assert len(chunks) == 2

    # First section maintains full H1 > H2 > H3 > H4 breadcrumb and ignores # inside fences.
    assert "Handbook > Commercial > Pricing > Volume Discounts" in chunks[0].text
    assert chunks[0].section == "Volume Discounts"
    assert "# Not a heading inside backtick fence" in chunks[0].text
    assert "# Not a heading inside tilde fence" in chunks[0].text

    # Second H2 resets H3 and H4 cleanly.
    assert "Handbook > Legal" in chunks[1].text
    assert "Pricing" not in chunks[1].text
    assert chunks[1].section == "Legal"

    # is_markdown=False ignores # headings completely (both directly and via .txt file).
    plain_text = "# Raw Hash Line\n## Another Hash Line\nActual plain content."
    plain_chunks = chunk_markdown_sections(
        plain_text,
        doc_id="notes.txt",
        filename="notes.txt",
        max_chars=500,
        is_markdown=False,
    )
    assert len(plain_chunks) == 1
    assert plain_chunks[0].section == ""
    assert "# Raw Hash Line" in plain_chunks[0].text
    assert "## Another Hash Line" in plain_chunks[0].text

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text(plain_text, encoding="utf-8")
    loaded_txt = load_document(txt_file, max_chars=500)
    assert len(loaded_txt) == 1
    assert loaded_txt[0].section == ""


def test_abbreviation_safe_sentence_splitter():
    text = (
        "Según el Art. 15 del contrato, Acme S.L. y Beta S.A. operan con Gamma Inc. y Delta Ltd. sin recargo. "
        "El Dr. García, el Sr. Pérez y la Sra. López revisaron e.g. tarifas e i.e. cláusulas, p. ej. costes de envío. "
        "La factura Núm. 1.250 tiene un factor de 3.14 en euros. "
        "Segunda frase independiente!"
    )
    sentences = split_sentences(text)
    assert len(sentences) == 4
    assert sentences[0].startswith("Según el Art. 15")
    assert "Acme S.L." in sentences[0]
    assert "Beta S.A." in sentences[0]
    assert "Gamma Inc." in sentences[0]
    assert "Delta Ltd." in sentences[0]
    assert "Dr. García" in sentences[1]
    assert "Sr. Pérez" in sentences[1]
    assert "Sra. López" in sentences[1]
    assert "e.g. tarifas" in sentences[1]
    assert "i.e. cláusulas" in sentences[1]
    assert "p. ej. costes" in sentences[1]
    assert "Núm. 1.250" in sentences[2]
    assert "3.14" in sentences[2]
    assert sentences[3] == "Segunda frase independiente!"


def test_chunking_strict_max_chars_sentence_overlap_and_word_boundary_fallback():
    # 1) Strict len(chunk.text) <= max_chars INCLUDING prepended breadcrumb header + sentence overlap.
    sentences = [f"Sentence number {i} documents policy requirement alpha_{i} clearly." for i in range(12)]
    md = "# Master Operations Manual\n## Regional Policies\n### Shipping\n#### Express\n" + " ".join(sentences)
    max_chars = 220

    chunks = chunk_markdown_sections(md, doc_id="ops.md", filename="ops.md", max_chars=max_chars, overlap_ratio=0.12)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= max_chars, f"Chunk exceeded max_chars ({len(chunk.text)} > {max_chars})"
        assert "Master Operations Manual > Regional Policies > Shipping > Express" in chunk.text

    # Consecutive chunks share overlapping trailing sentence context.
    body_0 = chunks[0].text.split("\n", 1)[1]
    body_1 = chunks[1].text.split("\n", 1)[1]
    shared_sent = any(s in body_0 and s in body_1 for s in sentences)
    assert shared_sent, "Expected sentence-level overlap between consecutive chunks"

    # Tight max_chars with very long breadcrumb still obeys strict len <= max_chars.
    tight_chunks = chunk_markdown_sections(md, doc_id="ops.md", filename="ops.md", max_chars=60)
    assert len(tight_chunks) > 5
    assert all(len(c.text) <= 60 for c in tight_chunks)

    # 2) Word-boundary fallback avoids mid-word splits when a single sentence exceeds budget.
    long_sentence = " ".join(f"word{i:02d}" for i in range(30))
    wb_chunks = chunk_markdown_sections(
        f"# Long\n{long_sentence}",
        doc_id="wb.md",
        filename="wb.md",
        max_chars=70,
        overlap_ratio=0.0,
    )
    assert len(wb_chunks) >= 3
    for chunk in wb_chunks:
        assert len(chunk.text) <= 70
        body = chunk.text.split("\n", 1)[1]
        for token in body.split():
            assert token.startswith("word") and len(token) == 6, f"Mid-word split detected: {token!r}"


def test_cross_encoder_reranker_dynamic_limit_sentinel_guard_and_debug_log(caplog, monkeypatch):
    class _CapturingCrossEncoder:
        def __init__(self, model_max_length=None):
            self.seen_texts: List[str] = []
            if model_max_length is not None:
                self.tokenizer = SimpleNamespace(model_max_length=model_max_length)

        def predict(self, pairs, batch_size=32):
            self.seen_texts = [doc_txt for _, doc_txt in pairs]
            return [1.0 for _ in pairs]

    # 1) Tokenizer model_max_length=300 -> cap = 900 chars (>700 preserved, 1200 truncated to 900 with DEBUG log).
    enc_300 = _CapturingCrossEncoder(model_max_length=300)
    reranker_300 = CrossEncoderReranker(model_name="stub-ce", encoder=enc_300)
    text_850 = "A" * 850
    text_1200 = "B" * 1200

    with caplog.at_level(logging.DEBUG, logger="pyme_rag.retrieval.reranker"):
        reranker_300.rerank(
            "query",
            [
                {"doc_id": "d850.md", "text": text_850},
                {"doc_id": "d1200.md", "text": text_1200},
            ],
            top_k=2,
        )

    assert len(enc_300.seen_texts[0]) == 850
    assert len(enc_300.seen_texts[1]) == 900
    assert any(
        rec.levelno == logging.DEBUG and "Truncated" in rec.message and "d1200.md" in rec.message
        for rec in caplog.records
    )

    # 2) Huge sentinel model_max_length (10**30) falls back safely to settings.rerank_max_chars (1600).
    caplog.clear()
    monkeypatch.setattr(settings, "rerank_max_chars", 1600)
    enc_sentinel = _CapturingCrossEncoder(model_max_length=10**30)
    reranker_sentinel = CrossEncoderReranker(model_name="sentinel-ce", encoder=enc_sentinel)
    text_1500 = "C" * 1500
    text_2200 = "D" * 2200

    with caplog.at_level(logging.DEBUG, logger="pyme_rag.retrieval.reranker"):
        reranker_sentinel.rerank(
            "query",
            [
                {"doc_id": "d1500.md", "text": text_1500},
                {"doc_id": "d2200.md", "text": text_2200},
            ],
            top_k=2,
        )

    assert len(enc_sentinel.seen_texts[0]) == 1500
    assert len(enc_sentinel.seen_texts[1]) == 1600
    assert any(
        rec.levelno == logging.DEBUG and "d2200.md" in rec.message and "1600" in rec.message
        for rec in caplog.records
    )


