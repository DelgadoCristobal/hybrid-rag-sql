"""Comprehensive $0 offline tests for Phase 3: ML evaluation rigor, router, calibration & production alignment."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import scipy.stats as scipy_stats
from typer.testing import CliRunner

from hybrid_rag_sql.access import AccessContext, TableAccessPolicy
from hybrid_rag_sql.assistant import ABSTAIN_MESSAGE, HybridRagSqlAssistant, route_question
from hybrid_rag_sql.cli import app
from hybrid_rag_sql.config import Settings, settings
from hybrid_rag_sql.evaluation.benchmark import (
    _doc_rank,
    _score_answer_match,
    evaluate_abstention_calibration,
    evaluate_router,
    format_retrieval_markdown,
    run_abstention_benchmark,
    run_qa_benchmark,
    run_retrieval_benchmark,
    verify_sql_references,
)
from hybrid_rag_sql.evaluation.ragbench_loader import (
    _wipe_index_files,
    any_gold_rank,
    build_ragbench_retrieval_set,
    default_ragbench_db_path,
    ragbench_cache_key,
    run_ragbench_retrieval_benchmark,
    run_within_doc_retrieval_benchmark,
)
from hybrid_rag_sql.evaluation.statistics import apply_holm, compare_paired, rank_biserial_kerby
from hybrid_rag_sql.ingestion.doc_loader import chunk_markdown_sections, load_documents_from_dir
from hybrid_rag_sql.ingestion.table_loader import get_table_columns, load_table_file, load_tables_from_dir
from hybrid_rag_sql.retrieval import doc_index as doc_index_mod
from hybrid_rag_sql.retrieval import reranker as reranker_mod
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex, compute_hybrid_confidence, tokenize_for_bm25
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker
from hybrid_rag_sql.retrieval.sql_engine import SafeSQLEngine

ROOT = Path(__file__).resolve().parent.parent


class _CountingHashEncoder:
    def __init__(self, dim: int = 32):
        self.dim = dim
        self.calls = 0
        self.encoded_count = 0

    def reset(self) -> None:
        self.calls = 0
        self.encoded_count = 0

    def encode(self, texts, convert_to_numpy=True):
        self.calls += 1
        self.encoded_count += len(texts)
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in tokenize_for_bm25(text) or [""]:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                vec[digest[0] % self.dim] += 1.0 if digest[1] % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec)) or 1.0
            rows.append(vec / norm)
        return np.vstack(rows)


class _KeywordCrossEncoder:
    """Offline stub cross-encoder scoring higher when query terms overlap candidate text."""

    def __init__(self, *, high: float = 3.0, low: float = -2.0):
        self.high = high
        self.low = low
        self.calls = 0

    def predict(self, pairs, batch_size=32):
        self.calls += 1
        scores = []
        for query, doc in pairs:
            q_toks = {t for t in tokenize_for_bm25(query) if len(t) >= 4}
            d_toks = set(tokenize_for_bm25(doc))
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            scores.append(self.high if overlap >= 0.3 else self.low)
        return scores


# =============================================================================
# HIGH-09: Deterministic RAGBench Disk Cache Keying & Invalidation
# =============================================================================


def test_high09_ragbench_cache_key_changes_with_every_dimension(tmp_path):
    base = ragbench_cache_key("techqa", "test", "all-MiniLM-L6-v2", 500, "v2")
    assert base == ragbench_cache_key("techqa", "test", "all-MiniLM-L6-v2", 500, "v2")
    assert base != ragbench_cache_key("finqa", "test", "all-MiniLM-L6-v2", 500, "v2")
    assert base != ragbench_cache_key("techqa", "validation", "all-MiniLM-L6-v2", 500, "v2")
    assert base != ragbench_cache_key("techqa", "test", "bge-small-en-v1.5", 500, "v2")
    assert base != ragbench_cache_key("techqa", "test", "all-MiniLM-L6-v2", 750, "v2")
    assert base != ragbench_cache_key("techqa", "test", "all-MiniLM-L6-v2", 500, "v3")

    cfg1 = Settings(storage_dir=tmp_path, embedding_model="model-a", chunk_max_chars=500)
    cfg2 = Settings(storage_dir=tmp_path, embedding_model="model-b", chunk_max_chars=500)
    cfg3 = Settings(storage_dir=tmp_path, embedding_model="model-a", chunk_max_chars=800)

    p1 = default_ragbench_db_path("techqa", "test", config=cfg1)
    p2 = default_ragbench_db_path("techqa", "test", config=cfg2)
    p3 = default_ragbench_db_path("techqa", "test", config=cfg3)
    p4 = default_ragbench_db_path("techqa", "validation", config=cfg1)
    assert len({p1.name, p2.name, p3.name, p4.name}) == 4


def test_high09_ragbench_cache_hit_invalidation_and_rebuild_flag(tmp_path, monkeypatch):
    rows = [
        {
            "id": f"q{i}",
            "question": f"How to configure service alpha_{i} timeout?",
            "documents": [
                f"Guide for alpha_{i}: set service timeout to {10 + i} seconds in config. " * 4,
                f"Unrelated distractor manual beta_{i} about printer toner. " * 4,
            ],
            "all_relevant_sentence_keys": ["0a"],
        }
        for i in range(6)
    ]

    enc_a = _CountingHashEncoder(dim=32)
    ce = CrossEncoderReranker(encoder=_KeywordCrossEncoder())
    cfg_a = Settings(storage_dir=tmp_path, embedding_model="model-a", chunk_max_chars=500)

    # 1) Cold build indexes corpus and records metadata.
    r1 = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        reranker=ce,
        config=cfg_a,
        seed=42,
        rows=rows,
        encoder=enc_a,
    )
    assert r1["cache_hit"] is False
    assert r1["cache_key"] in Path(r1["db_path"]).name
    cold_encoded = enc_a.encoded_count

    # 2) Warm run with identical config hits cache (only query encodings, zero chunk re-encoding).
    enc_a.reset()
    r2 = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        reranker=ce,
        config=cfg_a,
        seed=42,
        rows=rows,
        encoder=enc_a,
    )
    assert r2["cache_hit"] is True
    assert enc_a.encoded_count < cold_encoded

    # 3) Explicit db_path reused with changed embedding_model / dim invalidates and wipes cleanly!
    explicit_db = tmp_path / "shared_ragbench.db"
    run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        db_path=explicit_db,
        reranker=ce,
        config=cfg_a,
        seed=42,
        rows=rows,
        encoder=_CountingHashEncoder(dim=32),
    )
    cfg_b = Settings(storage_dir=tmp_path, embedding_model="model-b", chunk_max_chars=500)
    r_model_change = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        db_path=explicit_db,
        reranker=ce,
        config=cfg_b,
        seed=42,
        rows=rows,
        encoder=_CountingHashEncoder(dim=48),
    )
    assert r_model_change["cache_hit"] is False

    # 4) Explicit db_path with changed chunk_max_chars invalidates cleanly.
    cfg_chunk = Settings(storage_dir=tmp_path, embedding_model="model-b", chunk_max_chars=180)
    r_chunk_change = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        db_path=explicit_db,
        reranker=ce,
        config=cfg_chunk,
        seed=42,
        rows=rows,
        encoder=_CountingHashEncoder(dim=48),
    )
    assert r_chunk_change["cache_hit"] is False

    # 5) rebuild_index=True forces rebuild even when cache metadata matches.
    r_rebuild = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        db_path=explicit_db,
        reranker=ce,
        config=cfg_chunk,
        seed=42,
        rebuild_index=True,
        rows=rows,
        encoder=_CountingHashEncoder(dim=48),
    )
    assert r_rebuild["cache_hit"] is False

    # 6) CLI --rebuild-index and --seed flags pass through cleanly.
    captured_kwargs: Dict[str, Any] = {}

    def _fake_runner(**kwargs):
        captured_kwargs.update(kwargs)
        return r1

    monkeypatch.setattr("hybrid_rag_sql.cli.run_ragbench_retrieval_benchmark", _fake_runner)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval-ragbench",
            "--subset",
            "techqa",
            "--split",
            "test",
            "--samples",
            "5",
            "--seed",
            "99",
            "--rebuild-index",
            "--output",
            str(tmp_path / "out.md"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured_kwargs["rebuild_index"] is True
    assert captured_kwargs["seed"] == 99


# =============================================================================
# HIGH-10: Cross-Encoder Gating, Calibration & 1:1 Production/Benchmark Alignment
# =============================================================================


def test_high10_default_use_reranker_false_skips_ce_and_applies_rrf_floor(tmp_path):
    default_cfg = Settings()
    assert default_cfg.use_reranker is False
    assert default_cfg.abstention_min_score > 0.0

    class _SpyReranker:
        def __init__(self):
            self.calls = 0

        def rerank(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("Reranker must NOT be invoked when use_reranker=False!")

    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
            self.calls += 1
            return "Answer grounded [1]."

    enc = _CountingHashEncoder(dim=32)
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=enc, config=default_cfg) as idx:
        idx.index_chunks(
            chunk_markdown_sections("# SLA\nGold SLA response time is 4 hours.", doc_id="sla.md", filename="sla.md")
        )
        spy_ce = _SpyReranker()
        llm = _FakeLLM()
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            reranker=spy_ce,
            sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=llm),
            llm_client=llm,
            config=default_cfg,
        )

        # Answerable query passes RRF floor without calling reranker.
        ok = assistant.ask("What is the Gold SLA response time?", mode="hybrid")
        assert ok.abstained is False
        assert spy_ce.calls == 0
        assert llm.calls == 1

        # Unrelated query falls below RRF abstention floor without calling reranker.
        una = assistant.ask("What is the quantum banana recipe on Mars?", mode="hybrid")
        assert una.abstained is True
        assert una.answer == ABSTAIN_MESSAGE
        assert spy_ce.calls == 0
        assert llm.calls == 1


def test_high10_production_and_benchmark_share_identical_settings_and_report_floor_metrics(tmp_path):
    custom_cfg = Settings(
        storage_dir=tmp_path,
        use_reranker=True,
        dense_top_k=7,
        bm25_top_k=6,
        rrf_k=55,
        rrf_top_k=8,
        rerank_top_k=3,
        rerank_min_score=0.5,
        abstention_min_score=0.02,
    )

    recorded_hybrid_calls: List[Dict[str, Any]] = []
    recorded_rerank_calls: List[Dict[str, Any]] = []

    enc = _CountingHashEncoder(dim=32)
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=enc, config=custom_cfg)
    idx.index_chunks(load_documents_from_dir(ROOT / "demo_data" / "docs", max_chars=custom_cfg.chunk_max_chars))

    orig_search_hybrid = idx.search_hybrid

    def _spy_hybrid(query, **kwargs):
        recorded_hybrid_calls.append(dict(kwargs))
        return orig_search_hybrid(query, **kwargs)

    idx.search_hybrid = _spy_hybrid  # type: ignore[method-assign]

    ce = CrossEncoderReranker(encoder=_KeywordCrossEncoder(high=2.0, low=-2.0), config=custom_cfg)
    orig_rerank = ce.rerank

    def _spy_rerank(query, candidates, **kwargs):
        recorded_rerank_calls.append(dict(kwargs))
        return orig_rerank(query, candidates, **kwargs)

    ce.rerank = _spy_rerank  # type: ignore[method-assign]

    class _StubLLM:
        def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
            return "Grounded [1]."

    assistant = HybridRagSqlAssistant(
        doc_index=idx,
        reranker=ce,
        sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=_StubLLM()),
        llm_client=_StubLLM(),
        config=custom_cfg,
    )
    assistant.ask("What is the SLA response time for Gold Tier customers?", mode="hybrid")

    prod_hybrid = recorded_hybrid_calls[-1]
    prod_rerank = recorded_rerank_calls[-1]
    assert prod_hybrid["dense_top_k"] == 7
    assert prod_hybrid["bm25_top_k"] == 6
    assert prod_hybrid["rrf_k"] == 55
    assert prod_hybrid["top_k"] == 8
    assert prod_rerank["top_k"] == 3
    assert prod_rerank["min_score"] == 0.5
    assert prod_rerank["strict_floor"] is True

    recorded_hybrid_calls.clear()
    recorded_rerank_calls.clear()

    report = run_retrieval_benchmark(
        ROOT / "demo_data" / "eval_questions.json",
        idx,
        reranker=ce,
        config=custom_cfg,
    )
    idx.close()

    # Verify benchmark used identical Settings params to production.
    assert any(
        c["dense_top_k"] == 7 and c["bm25_top_k"] == 6 and c["rrf_k"] == 55 and c["top_k"] == 8
        for c in recorded_hybrid_calls
    )
    assert any(
        c["top_k"] == 3 and c["min_score"] == 0.5 and c["strict_floor"] is True
        for c in recorded_rerank_calls
    )

    assert "hybrid_reranked_floor" in report["strategies"]
    floor_m = report["strategies"]["hybrid_reranked_floor"]
    assert "recall_at_1" in floor_m
    assert "recall_at_5" in floor_m
    assert "false_abstention_rate" in floor_m
    assert "abstention_recall" in floor_m
    assert "abstention_f1" in floor_m
    assert 0.0 <= floor_m["false_abstention_rate"] <= 1.0
    assert 0.0 <= floor_m["abstention_f1"] <= 1.0


# =============================================================================
# MED-02: Schema-Aware, Non-Overfit $0 Router
# =============================================================================


def test_med02_no_demo_literals_and_no_substring_false_positives():
    assistant_src = (ROOT / "src" / "hybrid_rag_sql" / "assistant.py").read_text(encoding="utf-8").lower()
    forbidden_demo_literals = [
        '"cm-"',
        '"net-45"',
        '"post-mortem"',
        '"rpo"',
        '"rto"',
        '"stipend"',
        '"restocking"',
        '"rma"',
        '"p1"',
        '"p2"',
    ]
    for lit in forbidden_demo_literals:
        assert lit not in assistant_src, f"Hardcoded demo literal {lit} found in assistant.py!"

    # Substring false-positive traps: 'discount' != 'count', 'private' != 'iva', 'island' != 'sla'.
    tables = ["invoices", "inventory"]
    cols = {
        "invoices": ["invoice_id", "client", "total_amount", "status"],
        "inventory": ["sku", "stock_qty", "warehouse"],
    }
    assert route_question("What volume discount applies to enterprise orders?", tables, table_columns=cols) == "docs"
    assert route_question("What is the private Wi-Fi password?", tables, table_columns=cols) == "docs"
    assert route_question("What is our island office dress code?", tables, table_columns=cols) == "docs"
    assert route_question("Who is the external accountant for our subsidiary?", tables, table_columns=cols) == "docs"


def test_med02_router_accuracy_demo_and_unseen_es_en_enterprise_set(tmp_path):
    # 1) Demo dataset accuracy >= 95% (using real schema loaded from demo_data/tables).
    db_path = tmp_path / "demo_tables.db"
    load_tables_from_dir(ROOT / "demo_data" / "tables", db_path)
    demo_cols = get_table_columns(db_path)
    demo_qs = json.loads((ROOT / "demo_data" / "eval_questions.json").read_text(encoding="utf-8"))

    demo_eval = evaluate_router(demo_qs, list(demo_cols.keys()), table_columns=demo_cols)
    assert demo_eval["accuracy"] >= 0.95, f"Demo router accuracy < 95%: {demo_eval}"
    assert demo_eval["accuracy_with_unanswerable"] >= 0.95, f"Demo full accuracy < 95%: {demo_eval}"

    # 2) Unseen bilingual (EN + ES) enterprise dataset (>= 24 queries, completely different schema).
    unseen_cols = {
        "employees": ["employee_id", "full_name", "department", "salary", "hire_date", "status"],
        "sales_orders": ["order_id", "customer", "region", "order_value", "order_date", "status"],
        "support_tickets": ["ticket_id", "priority", "open_hours", "assigned_team", "status"],
        "expenses": ["expense_id", "department", "expense_amount", "category", "approved"],
        "envios": ["envio_id", "proveedor", "dias_entrega", "calidad_score", "retraso"],
        "proyectos": ["proyecto_id", "departamento", "presupuesto", "estado"],
    }
    unseen_tables = list(unseen_cols.keys())

    unseen_queries = [
        # SQL (English - 5)
        {"id": "u_sql_en_1", "category": "sql", "question": "What is the average order value in sales_orders?"},
        {"id": "u_sql_en_2", "category": "sql", "question": "List the top 5 employees by salary in engineering."},
        {"id": "u_sql_en_3", "category": "sql", "question": "How many open support tickets have high priority?"},
        {"id": "u_sql_en_4", "category": "sql", "question": "Which region had the lowest total order_value?"},
        {"id": "u_sql_en_5", "category": "sql", "question": "Count distinct customers across all sales_orders."},
        # SQL (Spanish - 5)
        {"id": "u_sql_es_1", "category": "sql", "question": "¿Cuántos empleados hay en el departamento de finanzas?"},
        {"id": "u_sql_es_2", "category": "sql", "question": "¿Cuál es la suma total de expense_amount por department?"},
        {"id": "u_sql_es_3", "category": "sql", "question": "Muestra los 3 proyectos con mayor presupuesto."},
        {"id": "u_sql_es_4", "category": "sql", "question": "¿Qué proveedor tiene el promedio más bajo de dias_entrega en envios?"},
        {"id": "u_sql_es_5", "category": "sql", "question": "¿Qué envíos están por debajo del umbral mínimo de calidad?"},
        # DOC (English - 5)
        {"id": "u_doc_en_1", "category": "doc", "question": "What is our data retention policy for customer records?"},
        {"id": "u_doc_en_2", "category": "doc", "question": "Explain the onboarding procedure for new contractors."},
        {"id": "u_doc_en_3", "category": "doc", "question": "What clauses govern confidentiality and termination?"},
        {"id": "u_doc_en_4", "category": "doc", "question": "What are the eligibility criteria for parental leave?"},
        {"id": "u_doc_en_5", "category": "doc", "question": "How should managers handle a compliance escalation?"},
        # DOC (Spanish - 5)
        {"id": "u_doc_es_1", "category": "doc", "question": "¿Cuál es la política de vacaciones y permisos retribuidos?"},
        {"id": "u_doc_es_2", "category": "doc", "question": "¿Qué procedimiento debo seguir para reportar un incidente de seguridad?"},
        {"id": "u_doc_es_3", "category": "doc", "question": "¿Qué establece la cláusula de rescisión del acuerdo de confidencialidad?"},
        {"id": "u_doc_es_4", "category": "doc", "question": "¿Cuáles son los requisitos de aprobación para viajes corporativos?"},
        {"id": "u_doc_es_5", "category": "doc", "question": "¿Cómo se aplica el descuento por volumen en pedidos internacionales?"},
        # BOTH (EN + ES - 4)
        {
            "id": "u_both_en_1",
            "category": "both",
            "question": "How many open support tickets exceed 48 hours and what is the escalation procedure?",
        },
        {
            "id": "u_both_en_2",
            "category": "both",
            "question": "What is the total expense_amount for marketing and what does the travel policy allow?",
        },
        {
            "id": "u_both_es_1",
            "category": "both",
            "question": "¿Cuántos envíos tuvieron retraso y cuál es la cláusula de penalización aplicable?",
        },
        {
            "id": "u_both_es_2",
            "category": "both",
            "question": "¿Cuál es el salario promedio por departamento y qué establece la política de revisión salarial?",
        },
        # UNANSWERABLE (EN + ES - 4)
        {"id": "u_una_en_1", "category": "unanswerable", "question": "What was the weather in Tokyo last Tuesday?"},
        {"id": "u_una_es_1", "category": "unanswerable", "question": "¿Quién ganó el partido de fútbol de ayer?"},
        {"id": "u_una_en_2", "category": "unanswerable", "question": "What is the private Wi-Fi password for the Lisbon branch?"},
        {"id": "u_una_en_3", "category": "unanswerable", "question": "What is our island resort retreat schedule for 2030?"},
    ]
    assert len(unseen_queries) == 28

    unseen_eval = evaluate_router(unseen_queries, unseen_tables, table_columns=unseen_cols)
    assert unseen_eval["accuracy"] >= 0.95, f"Unseen router accuracy < 95%: {unseen_eval}"
    assert unseen_eval["accuracy_with_unanswerable"] >= 0.95, f"Unseen full accuracy < 95%: {unseen_eval}"
    assert set(unseen_eval["confusion_matrix"].keys()) == {"docs", "sql", "both", "unanswerable"}


def test_med02_router_respects_table_acl_and_semantic_tie_breaker(tmp_path):
    # 1) ACL-aware routing: hidden 'salaries' table cannot trigger SQL route for sales user.
    db_path = tmp_path / "acl_tables.db"
    sal_csv = tmp_path / "salaries.csv"
    pd.DataFrame([{"employee": "Alice", "salary": 90000}]).to_csv(sal_csv, index=False)
    load_table_file(sal_csv, db_path)

    policy = TableAccessPolicy({"salaries": frozenset({"hr"})}, tenant_id="acme")
    sales_ctx = AccessContext(tenant_id="acme", roles=frozenset({"sales"}), departments=frozenset({"sales"}))
    hr_ctx = AccessContext(tenant_id="acme", roles=frozenset({"hr"}), departments=frozenset({"hr"}))

    class _StubLLM:
        def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
            return "SELECT AVG(salary) FROM salaries"

    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_CountingHashEncoder(dim=32)) as idx:
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=SafeSQLEngine(db_path=db_path, llm_client=_StubLLM(), table_policy=policy),
            llm_client=_StubLLM(),
            config=Settings(use_reranker=False),
        )
        res_sales = assistant.ask("What is the average salary?", mode="auto", access=sales_ctx)
        assert res_sales.route == "docs"
        assert res_sales.sql_result is None

        res_hr = assistant.ask("What is the average salary?", mode="auto", access=hr_ctx)
        assert res_hr.route == "sql"

    # 2) Semantic $0 tie-breaker resolves ambiguous query when encoder is available.
    class _TieBreakEncoder:
        def encode(self, texts, convert_to_numpy=True):
            # texts = [question, schema_text, doc_text]
            q = texts[0].lower()
            if "ledger figures" in q:
                return np.array([[1.0, 0.0], [0.98, 0.02], [0.1, 0.99]], dtype=np.float32)
            return np.array([[0.0, 1.0], [0.1, 0.99], [0.98, 0.02]], dtype=np.float32)

    assert (
        route_question(
            "Quarterly ledger figures",
            ["accounting"],
            table_columns={"accounting": ["ledger_code"]},
            doc_titles=["handbook.md"],
            encoder=_TieBreakEncoder(),
        )
        == "sql"
    )
    # Without encoder, deterministic fallback returns 'docs'.
    assert (
        route_question(
            "Quarterly ledger figures",
            ["accounting"],
            table_columns={"accounting": ["ledger_code"]},
            doc_titles=["handbook.md"],
            encoder=None,
        )
        == "docs"
    )


# =============================================================================
# MED-07: Statistical Methodology Rigor
# =============================================================================


def test_med07_mcnemar_exact_cluster_bootstrap_tolerance_and_non_mutating_holm():
    # 1) Exact McNemar on binary Recall@1 matches scipy.stats.binomtest exactly.
    ctrl = [1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
    trt = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0]
    # b = 7 (trt=1, ctrl=0), c = 1 (trt=0, ctrl=1)
    res_bin = compare_paired(ctrl, trt, "recall1_dense_vs_hybrid_rrf", metric_type="binary")
    expected_p = scipy_stats.binomtest(k=7, n=8, p=0.5, alternative="two-sided").pvalue
    assert res_bin["test"] == "mcnemar_exact"
    assert res_bin["discordant_b"] == 7
    assert res_bin["discordant_c"] == 1
    assert abs(res_bin["p_value"] - expected_p) < 1e-6
    assert res_bin["effect_size_r"] == round((7 - 1) / 8, 4)

    # Continuous MRR still uses Wilcoxon signed-rank.
    res_cont = compare_paired(
        [0.2, 0.25, 0.33, 0.5, 0.2, 0.1],
        [0.5, 0.5, 1.0, 1.0, 0.5, 0.33],
        "mrr_dense_vs_hybrid_rrf",
        metric_type="continuous",
    )
    assert res_cont["test"] == "wilcoxon"

    # 2) Unified 1e-9 zero tolerance across rank_biserial_kerby and compare_paired.
    tiny = np.array([1e-12, -1e-12, 0.0, 5e-10])
    assert rank_biserial_kerby(tiny) == 0.0
    c_tiny = [0.5, 0.5, 0.5, 0.5]
    t_tiny = [0.5 + 1e-12, 0.5 - 1e-12, 0.5, 0.5 + 5e-10]
    res_tiny = compare_paired(c_tiny, t_tiny, "mrr_tiny", metric_type="continuous")
    assert res_tiny["p_value"] == 1.0
    assert res_tiny["effect_size_r"] == 0.0
    assert res_tiny["mean_delta"] == 0.0

    # 3) apply_holm is strictly non-mutating.
    orig_a = {"metric": "a", "p_value": 0.01, "significant": True}
    orig_b = {"metric": "b", "p_value": 0.04, "significant": True}
    snapshot = [dict(orig_a), dict(orig_b)]
    adjusted = apply_holm([orig_a, orig_b])
    assert [orig_a, orig_b] == snapshot
    assert "p_value_holm" not in orig_a
    assert "p_value_holm" not in orig_b
    assert adjusted[0]["p_value_holm"] == 0.02
    assert adjusted[1]["p_value_holm"] == 0.04

    # 4) Cluster bootstrap grouped by doc_hash widens CI under intra-cluster correlation.
    # 6 clusters of 10 identical observations each: 3 clusters have +1, 3 clusters have 0.
    c_clust = [0.0] * 60
    t_clust = [1.0] * 30 + [0.0] * 30
    groups = [f"doc_{i // 10}" for i in range(60)]

    obs_res = compare_paired(c_clust, t_clust, "mrr_obs", metric_type="continuous", seed=42)
    clu_res = compare_paired(c_clust, t_clust, "mrr_clu", metric_type="continuous", groups=groups, seed=42)
    assert obs_res["bootstrap_unit"] == "observation"
    assert clu_res["bootstrap_unit"] == "cluster"
    assert clu_res["n_clusters"] == 6
    obs_width = obs_res["ci_95"][1] - obs_res["ci_95"][0]
    clu_width = clu_res["ci_95"][1] - clu_res["ci_95"][0]
    assert clu_width > obs_width


def test_med07_seeded_shuffling_cluster_bootstrap_in_cuad_and_standardized_holm_family(tmp_path):
    # 1) Deterministic seeded shuffling removes sequential prefix bias.
    rows = [
        {
            "id": f"r{i}",
            "question": f"Question number {i}?",
            "documents": [f"Document text number {i}."],
            "all_relevant_sentence_keys": ["0a"],
        }
        for i in range(20)
    ]
    _, q_s42_a, _ = build_ragbench_retrieval_set(rows, subset="techqa", max_questions=8, seed=42)
    _, q_s42_b, _ = build_ragbench_retrieval_set(rows, subset="techqa", max_questions=8, seed=42)
    _, q_s99, _ = build_ragbench_retrieval_set(rows, subset="techqa", max_questions=8, seed=99)

    ids_42_a = [q["id"] for q in q_s42_a]
    ids_42_b = [q["id"] for q in q_s42_b]
    ids_99 = [q["id"] for q in q_s99]
    assert ids_42_a == ids_42_b
    assert ids_42_a != ids_99
    assert ids_42_a != [f"r{i}" for i in range(8)]

    # 2) Within-doc CUAD benchmark uses cluster bootstrap grouped by doc_hash + standardized Holm family.
    cuad_rows = []
    for d in range(4):
        shared_contract = f"Contract {d} master agreement text with termination clause sixty days."
        shared_sents = [
            ["0a", f"Header for contract {d}."],
            ["0b", f"Termination clause requires sixty days notice for contract {d}."],
            ["0c", f"Governing law clause for contract {d}."],
        ]
        for q_i in range(2):
            cuad_rows.append(
                {
                    "id": f"c_{d}_{q_i}",
                    "question": f"What is termination clause requirement {q_i} for contract {d}?",
                    "documents": [shared_contract],
                    "documents_sentences": [shared_sents],
                    "all_relevant_sentence_keys": ["0b"],
                }
            )
    cuad_report = run_within_doc_retrieval_benchmark(
        subset="cuad",
        max_questions=8,
        reranker=CrossEncoderReranker(encoder=_KeywordCrossEncoder()),
        rows=cuad_rows,
        encoder=_CountingHashEncoder(dim=32),
        seed=42,
    )
    metric_names = {t["metric"] for t in cuad_report["paired_tests"]}
    required_family = {
        "mrr_dense_vs_hybrid_rrf",
        "mrr_bm25_vs_hybrid_rrf",
        "mrr_hybrid_rrf_vs_hybrid_reranked",
        "recall1_dense_vs_hybrid_rrf",
        "recall1_bm25_vs_hybrid_rrf",
        "recall1_hybrid_rrf_vs_hybrid_reranked",
        "recall5_dense_vs_hybrid_rrf",
        "recall5_bm25_vs_hybrid_rrf",
        "recall5_hybrid_rrf_vs_hybrid_reranked",
    }
    assert required_family.issubset(metric_names)
    for t in cuad_report["paired_tests"]:
        assert t["bootstrap_unit"] == "cluster"
        assert t["n_clusters"] == 4
        assert t["test"] == "wilcoxon_cluster"


# =============================================================================
# MED-08 + LOW-03: SQL Validation, Multi-Ext Rank, Offline QA, Metadata & Locks
# =============================================================================


def test_med08_verify_sql_references_passes_valid_and_cli_fails_on_tampered(tmp_path, monkeypatch):
    tables_db = tmp_path / "tables.db"
    load_tables_from_dir(ROOT / "demo_data" / "tables", tables_db)

    # Valid demo ground truth passes 100%.
    checks = verify_sql_references(ROOT / "demo_data" / "eval_questions.json", tables_db)
    assert len(checks) == 12
    assert all(c["passed"] is True for c in checks)
    assert all(c["error"] is None for c in checks)

    # Tamper one expected_answer -> verify_sql_references marks it failed & CLI exits non-zero.
    tampered_qs = json.loads((ROOT / "demo_data" / "eval_questions.json").read_text(encoding="utf-8"))
    for q in tampered_qs:
        if q["id"] == "sql_01":
            q["expected_answer"] = 999
    tampered_path = tmp_path / "tampered_questions.json"
    tampered_path.write_text(json.dumps(tampered_qs), encoding="utf-8")

    tampered_checks = verify_sql_references(tampered_path, tables_db)
    by_id = {c["id"]: c for c in tampered_checks}
    assert by_id["sql_01"]["passed"] is False
    assert "Mismatch" in by_id["sql_01"]["error"]
    assert sum(1 for c in tampered_checks if c["passed"]) == 11

    # CLI eval-retrieval exits non-zero when a SQL reference diverges.
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr("hybrid_rag_sql.retrieval.doc_index._default_encoder", lambda _m: _CountingHashEncoder(dim=32))
    monkeypatch.setattr("hybrid_rag_sql.retrieval.reranker._default_reranker_encoder", lambda _m: _KeywordCrossEncoder())
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_CountingHashEncoder(dim=32)) as idx:
        idx.index_chunks(load_documents_from_dir(ROOT / "demo_data" / "docs"))

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["eval-retrieval", "--questions", str(tampered_path), "--output", str(tmp_path / "rep.md")],
    )
    assert res.exit_code != 0
    assert "SQL REF FAIL" in res.output


def test_med08_multi_extension_rank_abstention_calibration_qa_and_metadata(tmp_path):
    # 1) Multi-extension normalization in _doc_rank and any_gold_rank.
    hits = [
        {"doc_id": "legal/contract_alpha.pdf"},
        {"doc_id": "hr/handbook.docx"},
        {"doc_id": "notes/readme.txt"},
    ]
    assert _doc_rank("contract_alpha", hits) == 1
    assert _doc_rank("legal/contract_alpha", hits) == 1
    assert _doc_rank("legal/contract_alpha.pdf", hits) == 1
    assert _doc_rank("handbook", hits) == 2
    assert _doc_rank("notes/readme", hits) == 3
    assert any_gold_rank(["handbook"], hits) == 2
    assert any_gold_rank(["legal/contract_alpha"], hits) == 1

    # 2) Abstention calibration (Precision, Recall, F1, FAR, AUROC).
    cal = evaluate_abstention_calibration([0.9, 0.8, 0.7, 0.4], [0.1, 0.2, 0.3], threshold=0.5)
    assert cal["tp"] == 3 and cal["fn"] == 0 and cal["fp"] == 1 and cal["tn"] == 3
    assert cal["recall"] == 1.0
    assert cal["precision"] == 0.75
    assert cal["false_abstention_rate"] == 0.25
    assert cal["auroc"] == 1.0

    # 3) Offline QA benchmark with mocked LLMClient + reproducibility metadata + latency percentiles.
    cfg = Settings(storage_dir=tmp_path, use_reranker=False)
    tables_db = tmp_path / "tables.db"
    load_tables_from_dir(ROOT / "demo_data" / "tables", tables_db)

    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_CountingHashEncoder(dim=32), config=cfg) as idx:
        idx.index_chunks(load_documents_from_dir(ROOT / "demo_data" / "docs"))

        # Run abstention benchmark on demo_data.
        abs_bench = run_abstention_benchmark(
            ROOT / "demo_data" / "eval_questions.json",
            idx,
            reranker=CrossEncoderReranker(encoder=_KeywordCrossEncoder(), config=cfg),
            config=cfg,
        )
        assert "hybrid_rrf" in abs_bench and "hybrid_reranked" in abs_bench
        assert abs_bench["hybrid_rrf"]["auroc"] is not None

        # Retrieval report Markdown includes reproducibility metadata header & p50/p95/p99 latencies.
        ret_report = run_retrieval_benchmark(
            ROOT / "demo_data" / "eval_questions.json",
            idx,
            reranker=CrossEncoderReranker(encoder=_KeywordCrossEncoder(), config=cfg),
            config=cfg,
        )
        md = format_retrieval_markdown(ret_report)
        assert "## Reproducibility Metadata" in md
        assert "Git SHA" in md
        assert "p50 (ms)" in md and "p95 (ms)" in md and "p99 (ms)" in md
        assert "hybrid_reranked_floor" in md
        assert "mcnemar_exact" in md

        # Mocked LLMClient for deterministic offline run_qa_benchmark.
        qa_subset = [
            {
                "id": "doc_03",
                "category": "doc",
                "question": "What is the SLA response time for Gold Tier customers?",
                "expected_doc": "sla_and_warranty_policy",
                "expected_answer": "4 hours (24/7)",
            },
            {
                "id": "sql_01",
                "category": "sql",
                "question": "How many overdue invoices are there?",
                "reference_sql": "SELECT COUNT(*) AS overdue_count FROM invoices WHERE status = 'overdue'",
                "expected_answer": 5,
            },
            {
                "id": "una_01",
                "category": "unanswerable",
                "question": "What is the CEO's personal mobile phone number?",
                "expected_doc": None,
                "expected_answer": None,
            },
        ]
        qa_path = tmp_path / "mini_qa.json"
        qa_path.write_text(json.dumps(qa_subset), encoding="utf-8")

        class _MockLLM:
            def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
                if "<schema>" in prompt:
                    return "SELECT COUNT(*) AS overdue_count FROM invoices WHERE status = 'overdue'"
                q_part = prompt.split("<question>", 1)[-1]
                if "Gold Tier" in q_part:
                    return "Gold Tier SLA response time is 4 hours (24/7) [1]."
                if "overdue invoices" in q_part:
                    return "There are 5 overdue invoices."
                return "Unrelated answer [99]."

        mock_llm = _MockLLM()
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=SafeSQLEngine(db_path=tables_db, llm_client=mock_llm),
            llm_client=mock_llm,
            config=cfg,
        )
        out_json = tmp_path / "qa_out.json"
        qa_payload = run_qa_benchmark(qa_path, assistant, output_path=out_json, config=cfg)

        assert out_json.exists()
        assert qa_payload["n_questions"] == 3
        assert "metadata" in qa_payload
        assert qa_payload["metadata"]["embedding_model"] == cfg.embedding_model
        assert qa_payload["metadata"]["use_reranker"] is False

        full_summary = qa_payload["summary"]["full"]
        assert full_summary["answer_accuracy"] == 1.0
        assert full_summary["citation_validity_rate"] == 1.0
        assert full_summary["abstention_f1"] == 1.0
        assert full_summary["false_abstention_rate"] == 0.0
        assert "p50_latency_ms" in full_summary
        assert "p95_latency_ms" in full_summary
        assert "p99_latency_ms" in full_summary

        # Dense mode produced out-of-bounds [99] citation on una_01 -> caught by citation validator!
        by_id = {r["id"]: r for r in qa_payload["results"]}
        assert by_id["una_01"]["dense_citations_valid"] is False
        assert by_id["una_01"]["full_abstained"] is True


def test_low03_thread_safe_encoder_and_reranker_caches(monkeypatch):
    # 1) HybridDocIndex _ENCODER_CACHE instantiates once across 8 concurrent threads.
    doc_inits = 0
    doc_init_lock = threading.Lock()
    barrier_doc = threading.Barrier(8)

    class _FakeST:
        def __init__(self, name):
            nonlocal doc_inits
            time.sleep(0.02)
            with doc_init_lock:
                doc_inits += 1
            self.name = name

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeST)
    model_key = "thread-test-embed-model"
    with doc_index_mod._ENCODER_CACHE_LOCK:
        doc_index_mod._ENCODER_CACHE.pop(model_key, None)

    def _load_doc_enc(_):
        barrier_doc.wait()
        return doc_index_mod._default_encoder(model_key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        objs = list(pool.map(_load_doc_enc, range(8)))

    assert doc_inits == 1
    assert len({id(o) for o in objs}) == 1
    with doc_index_mod._ENCODER_CACHE_LOCK:
        doc_index_mod._ENCODER_CACHE.pop(model_key, None)

    # 2) CrossEncoderReranker _ENCODER_CACHE instantiates once across 8 concurrent threads.
    ce_inits = 0
    ce_init_lock = threading.Lock()
    barrier_ce = threading.Barrier(8)

    class _FakeCE:
        def __init__(self, name, device="cpu"):
            nonlocal ce_inits
            time.sleep(0.02)
            with ce_init_lock:
                ce_inits += 1
            self.name = name
            self.device = device

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", _FakeCE)
    ce_key = "thread-test-ce-model"
    with reranker_mod._ENCODER_CACHE_LOCK:
        reranker_mod._ENCODER_CACHE.pop(ce_key, None)

    def _load_ce_enc(_):
        barrier_ce.wait()
        return reranker_mod._default_reranker_encoder(ce_key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        ce_objs = list(pool.map(_load_ce_enc, range(8)))

    assert ce_inits == 1
    assert len({id(o) for o in ce_objs}) == 1
    with reranker_mod._ENCODER_CACHE_LOCK:
        reranker_mod._ENCODER_CACHE.pop(ce_key, None)


# =============================================================================
# Phase 3 Pre-Merge Blind Review Regression Tests (HIGH-1/2, MED-1..4, LOW-1/2)
# =============================================================================


def test_review_high1_single_channel_dense_only_and_bm25_only_do_not_falsely_abstain(tmp_path):
    cfg = Settings()
    assert cfg.use_reranker is False

    # 1) Direct confidence calibration check: strong Dense-only and strong BM25-only pass default floor.
    dense_only_conf = compute_hybrid_confidence(
        {"score": 1.0 / 61.0, "dense_score": 0.85, "text": "Unrelated phrasing with synonyms."},
        query="semantic synonym query",
        rrf_k=cfg.rrf_k,
    )
    bm25_only_conf = compute_hybrid_confidence(
        {"score": 1.0 / 61.0, "bm25_score": 8.5, "text": "Exact code ZXQ-991 specification."},
        query="ZXQ-991",
        rrf_k=cfg.rrf_k,
    )
    weak_noise_conf = compute_hybrid_confidence(
        {"score": 2.0 / 61.0, "dense_score": 0.12, "bm25_score": 1e-6, "text": "Gold SLA is 4 hours."},
        query="What is the quantum banana recipe on Mars?",
        rrf_k=cfg.rrf_k,
    )
    assert dense_only_conf >= cfg.abstention_min_score
    assert bm25_only_conf >= cfg.abstention_min_score
    assert weak_noise_conf < cfg.abstention_min_score

    # 2) End-to-end HybridRagSqlAssistant.ask with strong Dense-only hit (0 BM25 overlap, cosine >= 0.9).
    class _SemanticSynonymEncoder:
        dim = 4

        def encode(self, texts, convert_to_numpy=True):
            rows = []
            for t in texts:
                tl = t.lower()
                if "compensation" in tl or "remuneration" in tl:
                    rows.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                else:
                    rows.append(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
            return np.vstack(rows)

    class _StubLLM:
        def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
            return "Grounded answer [1]."

    with HybridDocIndex(db_path=tmp_path / "dense_only.db", encoder=_SemanticSynonymEncoder(), config=cfg) as idx:
        idx.index_chunks(
            chunk_markdown_sections("# Pay\nExecutive remuneration is paid monthly.", doc_id="pay.md", filename="pay.md")
        )
        # Zero BM25 hits for synonym query, yet cosine = 1.0 -> must NOT abstain.
        assert idx.search_bm25("compensation schedule") == []
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=_StubLLM()),
            llm_client=_StubLLM(),
            config=cfg,
        )
        res_dense = assistant.ask("compensation schedule", mode="hybrid")
        assert res_dense.abstained is False
        assert res_dense.citations[0]["doc_id"] == "pay.md"

    # 3) End-to-end HybridRagSqlAssistant.ask with strong BM25-only hit (orthogonal dense vector, cosine = 0.0).
    class _OrthogonalDenseEncoder:
        dim = 4

        def encode(self, texts, convert_to_numpy=True):
            rows = []
            for t in texts:
                if "zxq-991" in t.lower() and "spec" not in t.lower():
                    rows.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                else:
                    rows.append(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
            return np.vstack(rows)

    bm25_cfg = Settings(dense_top_k=1, bm25_top_k=5, rrf_top_k=5, use_reranker=False)
    with HybridDocIndex(db_path=tmp_path / "bm25_only.db", encoder=_OrthogonalDenseEncoder(), config=bm25_cfg) as idx:
        docs = [
            chunk_markdown_sections(f"# Filler {i}\nStandard filler manual entry {i}.", doc_id=f"f{i}.md", filename=f"f{i}.md")
            for i in range(6)
        ]
        target = chunk_markdown_sections(
            "# Spec\nZXQ-991 titanium actuator calibration spec.", doc_id="zxq.md", filename="zxq.md"
        )
        idx.index_chunks([c for group in docs for c in group] + target)
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=SafeSQLEngine(db_path=tmp_path / "missing.db", llm_client=_StubLLM()),
            llm_client=_StubLLM(),
            config=bm25_cfg,
        )
        res_bm25 = assistant.ask("ZXQ-991", mode="hybrid")
        assert res_bm25.abstained is False
        assert any(c["doc_id"] == "zxq.md" for c in res_bm25.citations)


def test_review_high2_identity_reranker_matches_hybrid_rrf_on_recall5_ndcg5_and_mrr(tmp_path):
    class _IdentityCE:
        def predict(self, pairs, batch_size=32):
            # Strictly descending scores preserve exact input RRF ranking (including negative values!).
            return [1.0 - float(i) for i in range(len(pairs))]

    # Create 8 docs where gold doc appears at rank 5 for some queries to prove top-4 truncation is gone.
    cfg = Settings(storage_dir=tmp_path, dense_top_k=10, bm25_top_k=10, rrf_top_k=10, rerank_top_k=4)
    rows = []
    for q_i in range(6):
        docs = [f"Common topic_{q_i} overview document {j} with general notes." for j in range(5)]
        docs.append(f"Deep technical detail for topic_{q_i} code_rare_{q_i}.")
        rows.append(
            {
                "id": f"id_{q_i}",
                "question": f"Explain topic_{q_i} overview and detail",
                "documents": docs,
                "all_relevant_sentence_keys": ["5a"],
            }
        )

    report = run_ragbench_retrieval_benchmark(
        subset="techqa",
        split="test",
        max_questions=6,
        reranker=CrossEncoderReranker(encoder=_IdentityCE(), config=cfg),
        config=cfg,
        seed=42,
        rows=rows,
        encoder=_CountingHashEncoder(dim=32),
    )
    rrf_m = report["strategies"]["hybrid_rrf"]
    ce_m = report["strategies"]["hybrid_reranked"]

    assert ce_m["recall_at_1"] == rrf_m["recall_at_1"]
    assert ce_m["recall_at_3"] == rrf_m["recall_at_3"]
    assert ce_m["recall_at_rerank_top_k"] == rrf_m["recall_at_rerank_top_k"]
    assert ce_m["recall_at_5"] == rrf_m["recall_at_5"]
    assert ce_m["ndcg_at_5"] == rrf_m["ndcg_at_5"]
    assert ce_m["mrr"] == rrf_m["mrr"]

    paired_by_name = {t["metric"]: t for t in report["paired_tests"]}
    for metric in (
        "mrr_hybrid_rrf_vs_hybrid_reranked",
        "recall1_hybrid_rrf_vs_hybrid_reranked",
        "recall5_hybrid_rrf_vs_hybrid_reranked",
    ):
        assert paired_by_name[metric]["mean_delta"] == 0.0


def test_review_med1_generic_single_word_columns_and_spanish_conjunction_que():
    tables = ["records", "clientes"]
    cols = {
        "records": ["id", "name", "date", "type", "status", "category", "notes", "estado", "nombre", "fecha", "tipo"],
        "clientes": ["cliente_id", "nombre", "estado", "fecha", "tipo", "notas"],
    }

    # Generic single-word columns must NOT hijack non-SQL questions.
    assert route_question(
        "What is the exact date of the planned 2027 Madrid office relocation?",
        tables,
        table_columns=cols,
    ) == "docs"
    assert route_question("What is the name of the CEO?", tables, table_columns=cols) == "docs"
    assert route_question("What is the status of the Berlin branch?", tables, table_columns=cols) == "docs"
    assert route_question("What type of coffee is served in the office?", tables, table_columns=cols) == "docs"

    # Spanish conjunction 'que' must NOT trigger SQL lookup cue.
    assert route_question(
        "Creo que el departamento de clientes tiene horario de verano.",
        tables,
        table_columns=cols,
    ) == "docs"
    assert route_question(
        "La guía explica que los clientes nuevos reciben bienvenida.",
        tables,
        table_columns=cols,
    ) == "docs"

    # Sentence-initial interrogative '¿Qué ...' paired with a real table still routes to SQL.
    assert route_question(
        "¿Qué clientes están registrados en Madrid?",
        tables,
        table_columns=cols,
    ) == "sql"


def test_review_med2_clustered_compare_paired_uses_cluster_level_pvalue():
    # 6 clusters x 10 identical observations: 4 clusters +1.0, 2 clusters -1.0.
    # Observation-level n=60 would falsely claim significance (p < 0.01),
    # whereas cluster-level G=6 has CI straddling 0 and p >= 0.05 (not significant).
    ctrl = [0.0] * 60
    trt = [1.0] * 40 + [-1.0] * 20
    groups = [f"doc_{i // 10}" for i in range(60)]

    res = compare_paired(ctrl, trt, "mrr_clustered", metric_type="continuous", groups=groups, seed=42)
    assert res["test"] == "wilcoxon_cluster"
    assert res["bootstrap_unit"] == "cluster"
    assert res["n_clusters"] == 6
    assert res["ci_95"][0] <= 0.0 <= res["ci_95"][1]
    assert res["p_value"] >= 0.05
    assert res["significant"] is False


def test_review_med3_score_answer_match_ignores_citation_bracket_numbers():
    assert _score_answer_match("There are zero overdue invoices [5].", 5, abstained=False) is False
    assert (
        _score_answer_match(
            "Employees cannot work remotely [2] [3].",
            "2 days remote per week (3 days office)",
            abstained=False,
        )
        is False
    )
    # Valid grounded answers with citations still match.
    assert _score_answer_match("There are 5 overdue invoices [1].", 5, abstained=False) is True
    assert (
        _score_answer_match(
            "Staff receive 2 days remote per week and 3 days in the office [1].",
            "2 days remote per week (3 days office)",
            abstained=False,
        )
        is True
    )


def test_review_med4_ragbench_split_sanitization_and_cli_rejection(tmp_path):
    cfg = Settings(storage_dir=tmp_path)

    # 1) HF slice syntax 'test[:50]' produces a Windows-safe filename inside storage_dir & distinct hash.
    p_slice_50 = default_ragbench_db_path("techqa", "test[:50]", config=cfg)
    p_slice_100 = default_ragbench_db_path("techqa", "test[:100]", config=cfg)
    assert p_slice_50.resolve().is_relative_to(tmp_path.resolve())
    assert ":" not in p_slice_50.name and "[" not in p_slice_50.name and "]" not in p_slice_50.name
    assert p_slice_50.name != p_slice_100.name

    # 2) Path traversal split is safely neutralized inside storage_dir by default_ragbench_db_path.
    p_evil = default_ragbench_db_path("techqa", "a/../../../evil", config=cfg)
    assert p_evil.resolve().is_relative_to(tmp_path.resolve())
    assert "/" not in p_evil.name and "\\" not in p_evil.name and ".." not in p_evil.name

    # 3) _wipe_index_files refuses to wipe outside allowed_root.
    outside_db = tmp_path.parent / "outside_protected.db"
    with pytest.raises(ValueError, match="outside storage root"):
        _wipe_index_files(outside_db, allowed_root=tmp_path)

    # 4) CLI rejects '--split a/../../../evil' with non-zero exit code.
    runner = CliRunner()
    bad_res = runner.invoke(app, ["eval-ragbench", "--subset", "techqa", "--split", "a/../../../evil"])
    assert bad_res.exit_code != 0


def test_review_low1_wilcoxon_snaps_sub_zero_tol_residuals():
    # Five 1e-12 floating-point noise residuals + one real +0.5 delta -> effectively 1 non-zero pair -> p == 1.0.
    ctrl = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    trt = [1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 0.5]
    res = compare_paired(ctrl, trt, "mrr_residuals", metric_type="continuous")
    assert res["test"] == "wilcoxon"
    assert res["p_value"] == 1.0
    assert res["significant"] is False


def test_review_low2_verify_sql_references_handles_single_row_single_col_list_expected(tmp_path):
    csv_path = tmp_path / "inventory.csv"
    pd.DataFrame(
        [
            {"sku": "CM-501", "stock_qty": 2, "min_stock": 5},
            {"sku": "NP-101", "stock_qty": 14, "min_stock": 10},
        ]
    ).to_csv(csv_path, index=False)
    tables_db = tmp_path / "tables.db"
    load_table_file(csv_path, tables_db)

    q_file = tmp_path / "single_list_sql.json"
    q_file.write_text(
        json.dumps(
            [
                {
                    "id": "sql_single_list",
                    "category": "sql",
                    "question": "Which SKU is below minimum stock?",
                    "reference_sql": "SELECT sku FROM inventory WHERE stock_qty < min_stock",
                    "expected_answer": ["CM-501"],
                }
            ]
        ),
        encoding="utf-8",
    )
    checks = verify_sql_references(q_file, tables_db)
    assert len(checks) == 1
    assert checks[0]["actual"] == ["CM-501"]
    assert checks[0]["passed"] is True
    assert checks[0]["error"] is None
