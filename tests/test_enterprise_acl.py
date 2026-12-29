"""Comprehensive $0 enterprise ACL, storage port, FTS5, memmap, and SQL RBAC test suite (Phase 2A)."""
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from pyme_rag.access import AccessContext, TableAccessPolicy
from pyme_rag.assistant import ABSTAIN_MESSAGE, PymeAssistant
from pyme_rag.cli import app
from pyme_rag.config import settings
from pyme_rag.ingestion import table_loader
from pyme_rag.ingestion.doc_loader import (
    Chunk,
    DocChunk,
    chunk_markdown_sections,
    load_document,
    load_documents_from_dir,
    parse_markdown_frontmatter,
)
from pyme_rag.ingestion.table_loader import (
    get_schema_summary,
    invalidate_schema_cache,
    load_table_file,
    select_relevant_tables,
)
from pyme_rag.retrieval.doc_index import HybridDocIndex, tokenize_for_bm25
from pyme_rag.retrieval.ports import DocumentStore, VectorStore
from pyme_rag.retrieval.reranker import CrossEncoderReranker
from pyme_rag.retrieval.sqlite_store import SQLiteDocumentStore
from pyme_rag.retrieval.sql_engine import SafeSQLEngine, execute_readonly
from pyme_rag.retrieval.vector_store import MemmapVectorStore


class _DeterministicHashEncoder:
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


class _HighScoreReranker:
    def predict(self, pairs, batch_size=32):
        return [5.0 for _ in pairs]


class _StaticLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
        self.prompts.append(prompt)
        return self.reply


# --- Protocol conformance ---


def test_storage_protocol_conformance(tmp_path):
    with SQLiteDocumentStore(tmp_path / "docs.db") as doc_store, MemmapVectorStore(tmp_path / "docs.db") as vec_store:
        assert isinstance(doc_store, DocumentStore)
        assert isinstance(vec_store, VectorStore)
        assert DocChunk is Chunk


# --- Tenant, department, role, and empty-role isolation ---


def test_tenant_isolation_blocks_even_admin_across_tenants(tmp_path):
    with HybridDocIndex(db_path=tmp_path / "tenant.db", encoder=_DeterministicHashEncoder()) as idx:
        acme_chunks = chunk_markdown_sections(
            "# Merger Plan\nProject Falcon acquisition budget is 5M EUR.",
            doc_id="acme_plan.md",
            filename="acme_plan.md",
            tenant_id="acme",
            department="finance",
            acl_roles=("finance",),
        )
        other_chunks = chunk_markdown_sections(
            "# Merger Plan\nProject Falcon secret pricing for Other Corp is 9M EUR.",
            doc_id="other_plan.md",
            filename="other_plan.md",
            tenant_id="other_corp",
            department="finance",
            acl_roles=("finance",),
        )
        idx.index_chunks(acme_chunks + other_chunks)

        acme_admin = AccessContext.admin(tenant_id="acme")
        other_admin = AccessContext.admin(tenant_id="other_corp")

        bm25_acme = idx.search_bm25("Project Falcon", top_k=10, access=acme_admin)
        dense_acme = idx.search_dense("Project Falcon", top_k=10, access=acme_admin)
        hybrid_acme = idx.search_hybrid("Project Falcon", top_k=10, access=acme_admin)

        assert [h["doc_id"] for h in bm25_acme] == ["acme_plan.md"]
        assert [h["doc_id"] for h in dense_acme] == ["acme_plan.md"]
        assert [h["doc_id"] for h in hybrid_acme] == ["acme_plan.md"]

        hybrid_other = idx.search_hybrid("Project Falcon", top_k=10, access=other_admin)
        assert [h["doc_id"] for h in hybrid_other] == ["other_plan.md"]
        assert idx.count(access=acme_admin) == 1
        assert idx.count(access=other_admin) == 1
        assert [d["doc_id"] for d in idx.list_documents(access=acme_admin)] == ["acme_plan.md"]


def test_department_role_isolation_and_empty_roles_fail_closed(tmp_path):
    with HybridDocIndex(db_path=tmp_path / "dept.db", encoder=_DeterministicHashEncoder()) as idx:
        hr_chunks = chunk_markdown_sections(
            "# Compensation\nExecutive bonus formula is 25% of annual salary.",
            doc_id="hr/bonus.md",
            filename="hr/bonus.md",
            tenant_id="acme",
            department="hr",
            acl_roles=("hr",),
        )
        sales_chunks = chunk_markdown_sections(
            "# Discounts\nSales reps may approve up to 12% volume discount.",
            doc_id="sales/discounts.md",
            filename="sales/discounts.md",
            tenant_id="acme",
            department="sales",
            acl_roles=("sales",),
        )
        idx.index_chunks(hr_chunks + sales_chunks)

        sales_ctx = AccessContext(tenant_id="acme", roles=frozenset({"sales"}), departments=frozenset({"sales"}))
        hr_ctx = AccessContext(tenant_id="acme", roles=frozenset({"hr"}), departments=frozenset({"hr"}))
        empty_ctx = AccessContext(tenant_id="acme", roles=frozenset(), departments=frozenset({"hr", "sales"}))
        role_without_dept_ctx = AccessContext(
            tenant_id="acme", roles=frozenset({"hr"}), departments=frozenset({"sales"})
        )

        # Sales user must NEVER receive HR chunks across BM25, Dense, Hybrid, or PymeAssistant.ask.
        assert idx.search_bm25("Executive bonus salary", top_k=5, access=sales_ctx) == []
        dense_sales = idx.search_dense("Executive bonus salary", top_k=5, access=sales_ctx)
        assert all(h["department"] != "hr" for h in dense_sales)
        hybrid_sales = idx.search_hybrid("Executive bonus salary", top_k=5, access=sales_ctx)
        assert all(h["department"] != "hr" for h in hybrid_sales)

        # HR user retrieves HR chunk.
        assert [h["doc_id"] for h in idx.search_bm25("Executive bonus salary", top_k=5, access=hr_ctx)] == [
            "hr/bonus.md"
        ]
        assert [h["doc_id"] for h in idx.search_dense("Executive bonus salary", top_k=5, access=hr_ctx)] == [
            "hr/bonus.md"
        ]
        assert [h["doc_id"] for h in idx.search_hybrid("Executive bonus salary", top_k=5, access=hr_ctx)] == [
            "hr/bonus.md"
        ]

        # Empty roles ALWAYS returns 0 chunks (fail-closed).
        assert idx.search_bm25("bonus discount", top_k=5, access=empty_ctx) == []
        assert idx.search_dense("bonus discount", top_k=5, access=empty_ctx) == []
        assert idx.search_hybrid("bonus discount", top_k=5, access=empty_ctx) == []
        assert idx.count(access=empty_ctx) == 0

        # Holding HR role without HR department still blocks restricted department chunk.
        assert idx.search_hybrid("Executive bonus salary", top_k=5, access=role_without_dept_ctx) == []

        # End-to-end PymeAssistant.ask isolation: sales user asking about HR-only doc gets no HR citation.
        llm = _StaticLLM("Grounded answer [1].")
        assistant = PymeAssistant(
            doc_index=idx,
            reranker=CrossEncoderReranker(encoder=_HighScoreReranker()),
            sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=llm),
            llm_client=llm,
        )
        res_empty = assistant.ask("What is the executive bonus formula?", mode="hybrid", access=empty_ctx)
        assert res_empty.abstained is True
        assert res_empty.answer == ABSTAIN_MESSAGE
        assert res_empty.citations == []

        res_sales = assistant.ask("What is the executive bonus formula?", mode="hybrid", access=sales_ctx)
        assert all(c["department"] != "hr" for c in res_sales.citations)

        res_hr = assistant.ask("What is the executive bonus formula?", mode="hybrid", access=hr_ctx)
        assert res_hr.abstained is False
        assert res_hr.citations[0]["doc_id"] == "hr/bonus.md"


# --- Document validity date boundaries ---


def test_document_validity_dates_inclusive_boundaries(tmp_path):
    with HybridDocIndex(db_path=tmp_path / "dates.db", encoder=_DeterministicHashEncoder()) as idx:
        chunks = chunk_markdown_sections(
            "# Q1 Promo\nPromo code SPRING-2026 gives 15% off.",
            doc_id="promo.md",
            filename="promo.md",
            tenant_id="acme",
            department="general",
            acl_roles=("public",),
            effective_from="2026-03-01",
            expires_at="2026-03-31",
        )
        idx.index_chunks(chunks)

        before = AccessContext(tenant_id="acme", roles=frozenset({"public"}), as_of="2026-02-28")
        on_start = AccessContext(tenant_id="acme", roles=frozenset({"public"}), as_of="2026-03-01")
        on_end = AccessContext(tenant_id="acme", roles=frozenset({"public"}), as_of="2026-03-31")
        after = AccessContext(tenant_id="acme", roles=frozenset({"public"}), as_of="2026-04-01")

        # Excluded before effective_from
        assert idx.search_bm25("SPRING-2026", access=before) == []
        assert idx.search_dense("SPRING-2026", access=before) == []
        assert idx.search_hybrid("SPRING-2026", access=before) == []

        # Active on effective_from and on expires_at (inclusive)
        assert len(idx.search_bm25("SPRING-2026", access=on_start)) == 1
        assert len(idx.search_dense("SPRING-2026", access=on_start)) == 1
        assert len(idx.search_bm25("SPRING-2026", access=on_end)) == 1
        assert len(idx.search_dense("SPRING-2026", access=on_end)) == 1

        # Excluded the day after expires_at (even for admin!)
        assert idx.search_bm25("SPRING-2026", access=after) == []
        assert idx.search_dense("SPRING-2026", access=after) == []
        admin_after = AccessContext.admin(tenant_id="acme", as_of="2026-04-01")
        assert idx.search_hybrid("SPRING-2026", access=admin_after) == []


# --- SQL RBAC isolation & fail-closed TableAccessPolicy ---


def test_sql_rbac_hides_schema_and_authorizer_blocks_unauthorized_reads(tmp_path):
    db_path = tmp_path / "corp.db"
    inv_csv = tmp_path / "invoices.csv"
    sal_csv = tmp_path / "salaries.csv"
    pd.DataFrame([{"id": 1, "amount": 500.0}]).to_csv(inv_csv, index=False)
    pd.DataFrame([{"employee": "Alice", "salary": 120000.0}]).to_csv(sal_csv, index=False)
    load_table_file(inv_csv, db_path)
    load_table_file(sal_csv, db_path)

    policy_file = tmp_path / "table_acl.json"
    policy_file.write_text(
        json.dumps({"tables": {"invoices": ["sales", "finance"], "salaries": ["hr"]}, "default_roles": []}),
        encoding="utf-8",
    )
    policy = TableAccessPolicy.from_json_file(policy_file)

    sales_ctx = AccessContext(tenant_id="acme", roles=frozenset({"sales"}), departments=frozenset({"sales"}))
    hr_ctx = AccessContext(tenant_id="acme", roles=frozenset({"hr"}), departments=frozenset({"hr"}))
    admin_ctx = AccessContext.admin(tenant_id="acme")
    empty_ctx = AccessContext(tenant_id="acme", roles=frozenset())

    sales_allowed = policy.allowed_tables_for(sales_ctx, ["invoices", "salaries", "unmapped_secret"])
    assert sales_allowed == frozenset({"invoices"})
    assert policy.allowed_tables_for(hr_ctx, ["invoices", "salaries"]) == frozenset({"salaries"})
    assert policy.allowed_tables_for(admin_ctx, ["invoices", "salaries"]) == frozenset({"invoices", "salaries"})
    assert policy.allowed_tables_for(empty_ctx, ["invoices", "salaries"]) == frozenset()

    # Schema summary hides unauthorized tables completely.
    sales_schema = get_schema_summary(db_path, allowed_tables=sales_allowed)
    assert "TABLE invoices" in sales_schema
    assert "salaries" not in sales_schema

    # Direct execute_readonly blocks unauthorized table via SQLite authorizer.
    with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
        execute_readonly(db_path, "SELECT * FROM salaries", allowed_tables=sales_allowed)

    # Empty allowed_tables denies EVERY table read.
    with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
        execute_readonly(db_path, "SELECT * FROM invoices", allowed_tables=frozenset())

    # Authorized role succeeds.
    ok_res = execute_readonly(db_path, "SELECT amount FROM invoices", allowed_tables=sales_allowed)
    assert ok_res["rows"] == [[500.0]]

    # Even if an adversarial LLM tries to query `salaries` for a sales user, SafeSQLEngine blocks it!
    malicious_llm = _StaticLLM("SELECT * FROM salaries")
    engine = SafeSQLEngine(db_path=db_path, llm_client=malicious_llm, table_policy=policy)
    with pytest.raises(sqlite3.DatabaseError, match="prohibited|not authorized"):
        engine.query("Show salaries", access=sales_ctx)
    # Verify the LLM prompt itself NEVER contained the salaries table schema.
    assert all("TABLE salaries" not in p for p in malicious_llm.prompts)

    # HR user can query salaries cleanly.
    hr_llm = _StaticLLM("SELECT employee, salary FROM salaries")
    hr_engine = SafeSQLEngine(db_path=db_path, llm_client=hr_llm, table_policy=policy)
    hr_res = hr_engine.query("Show salaries", access=hr_ctx)
    assert hr_res["rows"] == [["Alice", 120000.0]]


# --- require_access_context enforcement ---


def test_require_access_context_enforces_explicit_context(tmp_path, monkeypatch):
    with HybridDocIndex(db_path=tmp_path / "req.db", encoder=_DeterministicHashEncoder()) as idx:
        idx.index_chunks(chunk_markdown_sections("# Doc\nHello world.", doc_id="d.md", filename="d.md"))
        llm = _StaticLLM("Hello [1].")
        assistant = PymeAssistant(
            doc_index=idx,
            reranker=CrossEncoderReranker(encoder=_HighScoreReranker()),
            sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=llm),
            llm_client=llm,
        )

        monkeypatch.setattr(settings, "require_access_context", True)
        with pytest.raises(PermissionError, match="AccessContext is required"):
            assistant.ask("Hello?", mode="hybrid")

        res = assistant.ask("Hello?", mode="hybrid", access=AccessContext.default())
        assert res.abstained is False


# --- FTS5 Spanish diacritics, hyphenated codes, and operator safety ---


def test_fts5_spanish_diacritics_codes_and_operator_safety(tmp_path):
    with HybridDocIndex(db_path=tmp_path / "fts.db", encoder=_DeterministicHashEncoder()) as idx:
        idx.index_chunks(
            chunk_markdown_sections(
                "# Política\nLa política de devolución en España aplica a códigos CM-100 y pago Net-45.",
                doc_id="es.md",
                filename="es.md",
            )
            + chunk_markdown_sections(
                "# Otros\nInformación general sin relación.",
                doc_id="other.md",
                filename="other.md",
            )
        )

        assert idx.search_bm25("politica devolucion")[0]["doc_id"] == "es.md"
        assert idx.search_bm25("política España")[0]["doc_id"] == "es.md"
        assert idx.search_bm25("espana")[0]["doc_id"] == "es.md"
        assert idx.search_bm25("CM-100")[0]["doc_id"] == "es.md"
        assert idx.search_bm25("Net-45")[0]["doc_id"] == "es.md"

        # FTS5 operator characters must never cause OperationalError.
        for tricky_query in [
            "what's (a-b): c*?",
            'AND OR NOT NEAR/3 "unclosed quote',
            "^^^title:CM-100***",
            "--- ??? !!! () [] {}",
        ]:
            hits = idx.search_bm25(tricky_query, top_k=5)
            assert isinstance(hits, list)


# --- MemmapVectorStore accuracy & Windows file-handle safety ---


def test_memmap_vector_store_block_streamed_accuracy_and_clean_close():
    rng = np.random.default_rng(42)
    n_vecs = 250
    dim = 64
    raw = rng.standard_normal((n_vecs, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    unit_f32 = raw / norms

    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir) / "bench.db"
        # Use tiny block_size=37 to exercise multi-block streaming + argpartition merge thoroughly.
        with MemmapVectorStore(base, block_size=37) as store:
            slots_1 = store.append_vectors(unit_f32[:100])
            # Query before second append to force open mmap -> close before resize/append on Windows!
            q = rng.standard_normal(dim).astype(np.float32)
            q /= np.linalg.norm(q)
            pre_hits = store.search(q, np.array(slots_1, dtype=np.int64), np.arange(1, 101, dtype=np.int64), top_k=5)
            assert len(pre_hits) == 5

            slots_2 = store.append_vectors(unit_f32[100:])
            assert len(slots_2) == n_vecs - 100
            assert store.dim == dim
            assert store.capacity == n_vecs

            # Subset of unsorted allowed slots across both appends.
            subset = np.array([240, 12, 180, 5, 99, 101, 200, 3, 150, 77, 19, 249], dtype=np.int64)
            ids = subset + 1000
            hits = store.search(q, subset, ids, top_k=6)

            expected_scores = unit_f32[subset] @ q
            expected_order = np.argsort(-expected_scores)[:6]
            expected_ids = [int(ids[i]) for i in expected_order]
            expected_vals = [float(expected_scores[i]) for i in expected_order]

            actual_ids = [h[0] for h in hits]
            actual_vals = [h[1] for h in hits]
            assert actual_ids == expected_ids
            for act, exp in zip(actual_vals, expected_vals):
                assert abs(act - exp) < 1e-2

        # Exiting context manager must allow immediate Windows file unlink with zero WinError 32.
        vec_file = Path(tmp_dir) / "bench.vectors.f16"
        meta_file = Path(tmp_dir) / "bench.vectors.meta.json"
        assert vec_file.exists() and meta_file.exists()
        vec_file.unlink()
        meta_file.unlink()


# --- Cached schema introspection & $0 schema linking ---


def test_schema_summary_cache_invalidation_and_zero_cost_schema_linking(tmp_path, monkeypatch):
    invalidate_schema_cache()
    db_path = tmp_path / "many_tables.db"
    conn = sqlite3.connect(db_path)
    try:
        for i in range(12):
            conn.execute(f"CREATE TABLE dept_{i}_metrics (id INT, value REAL)")
            conn.execute(f"INSERT INTO dept_{i}_metrics VALUES (1, {float(i)})")
        conn.execute("CREATE TABLE facturas_clientes (factura_id INT, importe REAL, vencimiento TEXT)")
        conn.execute("INSERT INTO facturas_clientes VALUES (10, 250.5, '2026-05-01')")
        conn.commit()
    finally:
        conn.close()

    call_count = 0
    real_introspect = table_loader._introspect_schema_metadata

    def _counting_introspect(path: Path):
        nonlocal call_count
        call_count += 1
        return real_introspect(path)

    monkeypatch.setattr(table_loader, "_introspect_schema_metadata", _counting_introspect)

    # First call populates cache; second call hits cache without re-querying SQLite.
    s1 = get_schema_summary(db_path, question="¿Cuál es el importe de las facturas de clientes?", max_tables=5)
    s2 = get_schema_summary(db_path, question="¿Cuál es el importe de las facturas de clientes?", max_tables=5)
    assert call_count == 1
    assert s1 == s2
    assert "TABLE facturas_clientes" in s1
    assert s1.count("TABLE ") == 5

    # Schema linking directly ranks matching table first.
    picked = select_relevant_tables(
        "importe vencimiento facturas",
        {f"t_{i}": ["a", "b"] for i in range(10)} | {"facturas_clientes": ["importe", "vencimiento"]},
        max_tables=3,
    )
    assert picked[0] == "facturas_clientes"
    assert len(picked) == 3

    # Modifying the DB invalidates the cache automatically.
    csv_path = tmp_path / "inventario.csv"
    pd.DataFrame([{"sku": "NP-1", "stock": 42}]).to_csv(csv_path, index=False)
    load_table_file(csv_path, db_path)

    s3 = get_schema_summary(db_path, question="inventario stock sku", max_tables=5)
    assert call_count == 2
    assert "TABLE inventario" in s3


# --- Frontmatter, acl_manifest.json, folder inference, CLI ingest flags, legacy migration ---


def test_frontmatter_manifest_folder_inference_and_cli_ingest(tmp_path, monkeypatch):
    raw_md = (
        "---\n"
        "tenant_id: acme\n"
        "department: legal\n"
        "acl_roles: [legal, compliance]\n"
        "effective_from: 2026-01-01\n"
        "expires_at: 2026-12-31\n"
        "---\n"
        "# NDA\nConfidential clauses.\n"
    )
    meta, body = parse_markdown_frontmatter(raw_md)
    assert meta["tenant_id"] == "acme"
    assert meta["department"] == "legal"
    assert meta["acl_roles"] == ("legal", "compliance")
    assert meta["effective_from"] == "2026-01-01"
    assert meta["expires_at"] == "2026-12-31"
    assert body.startswith("# NDA")
    assert "acl_roles" not in body

    docs_dir = tmp_path / "docs"
    (docs_dir / "hr").mkdir(parents=True)
    (docs_dir / "legal").mkdir(parents=True)
    (docs_dir / "hr" / "handbook.md").write_text("# HR\nRemote work guide.", encoding="utf-8")
    (docs_dir / "legal" / "nda.md").write_text(raw_md, encoding="utf-8")
    (docs_dir / "acl_manifest.json").write_text(
        json.dumps({"hr/": {"tenant_id": "acme", "acl_roles": ["hr", "managers"]}}),
        encoding="utf-8",
    )

    chunks = load_documents_from_dir(docs_dir, infer_department_from_folders=True)
    by_doc = {c.doc_id: c for c in chunks}
    assert by_doc["hr/handbook.md"].tenant_id == "acme"
    assert by_doc["hr/handbook.md"].department == "hr"
    assert by_doc["hr/handbook.md"].acl_roles == ("hr", "managers")
    assert by_doc["legal/nda.md"].department == "legal"
    assert by_doc["legal/nda.md"].acl_roles == ("legal", "compliance")
    assert "effective_from" not in by_doc["legal/nda.md"].text

    # Single-file load_document strips frontmatter cleanly.
    single_chunks = load_document(docs_dir / "legal" / "nda.md")
    assert single_chunks[0].tenant_id == "acme"
    assert "Confidential clauses." in single_chunks[0].text

    # CLI ingest accepts --tenant, --department, --roles, --effective-from, --expires-at.
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    monkeypatch.setattr("pyme_rag.retrieval.doc_index._default_encoder", lambda _m: _DeterministicHashEncoder())
    cli_docs = tmp_path / "cli_docs"
    cli_docs.mkdir()
    (cli_docs / "memo.md").write_text("# Memo\nQuarterly update.", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "ingest",
            "--docs",
            str(cli_docs),
            "--tables",
            str(tmp_path / "no_tables"),
            "--tenant",
            "acme",
            "--department",
            "finance",
            "--roles",
            "finance,exec",
            "--effective-from",
            "2026-01-01",
            "--expires-at",
            "2026-12-31",
        ],
    )
    assert res.exit_code == 0, res.output
    with HybridDocIndex(db_path=settings.docs_db_path, encoder=_DeterministicHashEncoder()) as idx:
        fin_ctx = AccessContext(
            tenant_id="acme",
            roles=frozenset({"finance"}),
            departments=frozenset({"finance"}),
            as_of="2026-06-01",
        )
        hits = idx.search_bm25("Quarterly", access=fin_ctx)
        assert len(hits) == 1
        assert hits[0]["tenant_id"] == "acme"
        assert hits[0]["department"] == "finance"


def test_legacy_phase1_sqlite_migration(tmp_path):
    legacy_db = tmp_path / "legacy_docs.db"
    enc = _DeterministicHashEncoder(dim=16)
    emb = enc.encode(["Legacy CM-900 warranty policy"])[0]

    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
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
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy.md::chunk_0",
                "legacy.md",
                "legacy.md",
                "Warranty",
                None,
                0,
                "Legacy CM-900 warranty policy",
                emb.tobytes(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    with HybridDocIndex(db_path=legacy_db, encoder=enc) as idx:
        assert idx.count() == 1
        bm25_hits = idx.search_bm25("CM-900 warranty", top_k=3)
        dense_hits = idx.search_dense("CM-900 warranty", top_k=3)
        assert len(bm25_hits) == 1 and bm25_hits[0]["doc_id"] == "legacy.md"
        assert len(dense_hits) == 1 and dense_hits[0]["doc_id"] == "legacy.md"
