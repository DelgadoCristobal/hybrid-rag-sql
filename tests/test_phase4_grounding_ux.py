"""Offline $0 tests for Phase 4: grounding reliability, LLM/SQL error handling, UI helpers, and hygiene."""
from contextlib import nullcontext
import hashlib
import logging
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hybrid_rag_sql import llm as llm_mod
from hybrid_rag_sql.assistant import (
    ABSTAIN_MESSAGE,
    HybridRagSqlAssistant,
    _format_evidence,
    detect_abstention,
    sanitize_citations,
)
from hybrid_rag_sql.cli import app
from hybrid_rag_sql.config import Settings, settings
from hybrid_rag_sql.ingestion.doc_loader import SUPPORTED_DOC_EXTS, chunk_markdown_sections
from hybrid_rag_sql.ingestion.table_loader import SUPPORTED_TABLE_EXTS, load_table_file
from hybrid_rag_sql.llm import LLMClient, redact_secrets
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex, tokenize_for_bm25
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker
from hybrid_rag_sql.retrieval.sql_engine import SafeSQLEngine
from hybrid_rag_sql.retrieval.vector_store import MemmapVectorStore
from hybrid_rag_sql.ui import (
    ALLOWED_UPLOAD_EXTS,
    PROJECT_ROOT,
    _render_message,
    _sanitize_ui_error,
    resolve_demo_data_dirs,
    sanitize_markdown,
)


class _HashEncoder:
    def __init__(self, dim: int = 16):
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


class _CapturingLLM:
    def __init__(self, replies: List[str] | str):
        self.replies = [replies] if isinstance(replies, str) else list(replies)
        self.prompts: List[str] = []
        self.calls = 0

    def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
        self.calls += 1
        self.prompts.append(prompt)
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


class _FakeSQL:
    def __init__(self, db_path: Path, result: Dict[str, Any] | None = None, exc: Exception | None = None):
        self.db_path = db_path
        self.result = result
        self.exc = exc

    def query(self, question, access=None):
        if self.exc is not None:
            raise self.exc
        return self.result


# =============================================================================
# MED-01: Legitimate 0-Row SQL, Truncation Notice & "both" Mode Partial Failure
# =============================================================================


def test_med01_legitimate_zero_row_sql_does_not_abstain(tmp_path):
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder())
    llm = _CapturingLLM("There are 0 cancelled invoices matching that filter.")
    sql_res = {
        "sql": "SELECT invoice_id FROM invoices WHERE status = 'cancelled'",
        "columns": ["invoice_id"],
        "rows": [],
        "row_count": 0,
        "truncated": False,
    }
    assistant = HybridRagSqlAssistant(
        doc_index=idx,
        sql_engine=_FakeSQL(tmp_path / "missing.db", result=sql_res),
        llm_client=llm,
        config=Settings(use_reranker=False),
    )
    res = assistant.ask("How many cancelled invoices are there?", mode="sql")
    idx.close()

    assert res.abstained is False
    assert llm.calls == 1
    assert "(0 rows returned)" in llm.prompts[0]
    assert "0 cancelled invoices" in res.answer


def test_med01_unanswerable_sql_still_abstains(tmp_path):
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder())
    llm = _CapturingLLM("Should not be called.")
    sql_res = {
        "sql": "SELECT NULL AS unanswerable WHERE 0",
        "columns": ["unanswerable"],
        "rows": [],
        "row_count": 0,
        "truncated": False,
    }
    assistant = HybridRagSqlAssistant(
        doc_index=idx,
        sql_engine=_FakeSQL(tmp_path / "missing.db", result=sql_res),
        llm_client=llm,
        config=Settings(use_reranker=False),
    )
    res = assistant.ask("What is the weather?", mode="sql")
    idx.close()

    assert res.abstained is True
    assert res.answer == ABSTAIN_MESSAGE
    assert llm.calls == 0


def test_med01_truncated_sql_injects_explicit_notice():
    ev = _format_evidence(
        [],
        {
            "sql": "SELECT sku FROM inventory",
            "columns": ["sku"],
            "rows": [["NP-101"], ["NP-102"]],
            "row_count": 2,
            "truncated": True,
        },
    )
    assert "[TRUNCATED: showing first 2 rows; ask for an aggregate or narrower filter]" in ev


def test_med01_both_mode_surfaces_sql_failure_notice_and_redacts_secrets(tmp_path):
    db_path = tmp_path / "tables.db"
    csv_path = tmp_path / "invoices.csv"
    pd.DataFrame([{"invoice_id": 1, "status": "overdue", "total_amount": 100.0}]).to_csv(csv_path, index=False)
    load_table_file(csv_path, db_path)

    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder()) as idx:
        idx.index_chunks(
            chunk_markdown_sections(
                "# Terms\nLate payment interest policy is 8% per annum.",
                doc_id="terms.md",
                filename="terms.md",
            )
        )
        llm = _CapturingLLM("Late payment interest policy is 8% [1].")
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(db_path, exc=RuntimeError("DB call failed with Bearer tok_secret_123")),
            llm_client=llm,
            config=Settings(use_reranker=False, abstention_min_score=0.0),
        )
        res = assistant.ask(
            "Total overdue invoices and what is the late payment interest policy?",
            mode="auto",
        )

    assert res.route == "both"
    assert res.abstained is False
    assert llm.calls == 1
    assert "[SQL UNAVAILABLE]" in llm.prompts[0]
    assert "answering from documents only" in llm.prompts[0]
    assert "tok_secret_123" not in llm.prompts[0]
    assert "[REDACTED]" in llm.prompts[0]
    assert res.sql_result is not None
    assert "error" in res.sql_result
    assert "tok_secret_123" not in res.sql_result["error"]


# =============================================================================
# MED-09: Citation Sanitization, Prose Abstention, Hardened LLM & SQL Errors
# =============================================================================


def test_med09_sanitize_citations_strips_out_of_range_and_preserves_valid():
    cleaned, removed = sanitize_citations(
        "Policy states 30 days [1]. Extra [9] and [0] removed; details [2]. See [docs](https://example.com).",
        num_citations=2,
    )
    assert removed == [9, 0]
    assert "[1]" in cleaned and "[2]" in cleaned
    assert "[9]" not in cleaned and "[0]" not in cleaned
    assert "[docs](https://example.com)" in cleaned
    assert "  " not in cleaned

    # SQL-only answer (0 doc citations) strips hallucinated [1].
    sql_clean, sql_removed = sanitize_citations("There are 5 rows [1].", num_citations=0)
    assert sql_removed == [1]
    assert sql_clean == "There are 5 rows."


@pytest.mark.parametrize(
    "text,expected",
    [
        (ABSTAIN_MESSAGE, True),
        ("I do not have enough information in the documents to answer.", True),
        ("There is insufficient evidence to confirm that clause.", True),
        ("I cannot answer this question from the indexed tables.", True),
        ("No hay evidencia suficiente en los documentos indexados.", True),
        ("No tengo suficiente información para responder.", True),
        ("No puedo responder con los datos disponibles.", True),
        ("   ", True),
        ("Gold tier SLA response time is 4 hours [1].", False),
        ("Refunds require clear evidence of a manufacturing defect [1].", False),
    ],
)
def test_med09_detect_abstention_bilingual(text, expected):
    assert detect_abstention(text) is expected


def test_med09_assistant_sets_abstained_on_prose_abstention_and_strips_bad_citations(tmp_path):
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder()) as idx:
        idx.index_chunks(
            chunk_markdown_sections("# Policy\nStandard SLA is 4 hours.", doc_id="sla.md", filename="sla.md")
        )
        llm_prose = _CapturingLLM("No hay evidencia suficiente para responder [9].")
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(tmp_path / "missing.db", result={}),
            llm_client=llm_prose,
            config=Settings(use_reranker=False),
        )
        res = assistant.ask("Standard SLA hours?", mode="hybrid")
        assert res.abstained is True
        assert "[9]" not in res.answer

        # Answer containing only stripped citation falls back to ABSTAIN_MESSAGE.
        llm_only_bad = _CapturingLLM("[9]")
        assistant_empty = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(tmp_path / "missing.db", result={}),
            llm_client=llm_only_bad,
            config=Settings(use_reranker=False),
        )
        res_empty = assistant_empty.ask("Standard SLA hours?", mode="hybrid")
        assert res_empty.abstained is True
        assert res_empty.answer == ABSTAIN_MESSAGE


def test_med09_llm_client_empty_choices_retry_and_secret_redaction(monkeypatch, caplog):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)

    # 1) Empty choices raises descriptive RuntimeError (never IndexError).
    client_empty = LLMClient(model="ollama/stub", max_retries=1)
    client_empty._litellm = SimpleNamespace(completion=lambda **_kw: SimpleNamespace(choices=[]))
    with pytest.raises(RuntimeError, match="no choices"):
        client_empty.complete("hi")

    # 2) Missing message raises descriptive ValueError.
    client_no_msg = LLMClient(model="ollama/stub", max_retries=1)
    client_no_msg._litellm = SimpleNamespace(
        completion=lambda **_kw: SimpleNamespace(choices=[SimpleNamespace(message=None)])
    )
    with pytest.raises(ValueError, match="empty content"):
        client_no_msg.complete("hi")

    # 3) Transient error retries and redacts secrets in logs.
    calls = {"n": 0}

    def _flaky_completion(**_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(
                "429 rate limit: Authorization Bearer abcDEF.123_xyz "
                "sk-1234567890abcdef AIzaSyDUMMYKEY999 ?key=myQuerySecret"
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered response."))]
        )

    client_retry = LLMClient(model="ollama/stub", max_retries=2)
    client_retry._litellm = SimpleNamespace(completion=_flaky_completion)
    with caplog.at_level(logging.WARNING, logger="hybrid_rag_sql.llm"):
        out = client_retry.complete("hello")
    assert out == "Recovered response."
    assert calls["n"] == 2
    warn_text = " ".join(r.message for r in caplog.records)
    for leaked in ("abcDEF.123_xyz", "sk-1234567890abcdef", "AIzaSyDUMMYKEY999", "myQuerySecret"):
        assert leaked not in warn_text
    assert "[REDACTED]" in warn_text

    # 4) Terminal error with secret is redacted on raise without leaking __cause__.
    client_fail = LLMClient(model="ollama/stub", max_retries=1)
    client_fail._litellm = SimpleNamespace(
        completion=lambda **_kw: (_ for _ in ()).throw(
            RuntimeError("Auth failed for key=topsecretvalue123 api_key=anothersecret")
        )
    )
    with pytest.raises(RuntimeError) as exc_info:
        client_fail.complete("hello")
    assert "topsecretvalue123" not in str(exc_info.value)
    assert "anothersecret" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # Direct redact_secrets helper check.
    raw = "Bearer tok123 sk-abcdefgh1234 AIza1234567890 https://x.test?key=qsec&api_key=asec"
    red = redact_secrets(raw)
    for leaked in ("tok123", "abcdefgh1234", "1234567890", "qsec", "asec"):
        assert leaked not in red


def test_med09_sql_engine_retries_only_operational_error(tmp_path):
    csv_path = tmp_path / "sales.csv"
    pd.DataFrame([{"sku": "NP-101", "qty": 4}]).to_csv(csv_path, index=False)
    db_path = tmp_path / "tables.db"
    load_table_file(csv_path, db_path)

    # 1) ValueError (security rejection) -> 0 retries (1 LLM call total).
    llm_sec = _CapturingLLM(["DROP TABLE sales", "SELECT COUNT(*) FROM sales"])
    with pytest.raises(ValueError, match="SELECT or WITH"):
        SafeSQLEngine(db_path=db_path, llm_client=llm_sec).query("How many rows?")
    assert llm_sec.calls == 1

    # 2) FileNotFoundError -> 0 retries (1 LLM call total).
    llm_fnf = _CapturingLLM(["SELECT 1", "SELECT 2"])
    engine_fnf = SafeSQLEngine(db_path=db_path, llm_client=llm_fnf)

    def _raise_fnf(*args, **kwargs):
        raise FileNotFoundError("db vanished")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("hybrid_rag_sql.retrieval.sql_engine.execute_readonly", _raise_fnf)
        with pytest.raises(FileNotFoundError):
            engine_fnf.query("How many rows?")
    assert llm_fnf.calls == 1

    # 3) PermissionError -> 0 retries (1 LLM call total).
    llm_perm = _CapturingLLM(["SELECT 1", "SELECT 2"])
    engine_perm = SafeSQLEngine(db_path=db_path, llm_client=llm_perm)

    def _raise_perm(*args, **kwargs):
        raise PermissionError("denied")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("hybrid_rag_sql.retrieval.sql_engine.execute_readonly", _raise_perm)
        with pytest.raises(PermissionError):
            engine_perm.query("How many rows?")
    assert llm_perm.calls == 1

    # 4) sqlite3.DatabaseError (authorizer denial) -> 0 retries.
    llm_auth = _CapturingLLM(["SELECT * FROM sqlite_master", "SELECT COUNT(*) FROM sales"])
    with pytest.raises(sqlite3.DatabaseError):
        SafeSQLEngine(db_path=db_path, llm_client=llm_auth).query("List tables")
    assert llm_auth.calls == 1

    # 5) sqlite3.OperationalError -> retries exactly once (2 LLM calls total).
    llm_op = _CapturingLLM(["SELECT missing_col FROM sales", "SELECT COUNT(*) AS n FROM sales"])
    res = SafeSQLEngine(db_path=db_path, llm_client=llm_op).query("How many rows?")
    assert llm_op.calls == 2
    assert res["rows"] == [[1]]


# =============================================================================
# MED-10: Markdown Sanitization, Path Resolution, Upload Exts & _render_message
# =============================================================================


def test_med10_sanitize_markdown_neutralizes_external_images():
    raw = (
        "Summary [1]: ![tracker](https://evil.test/track.png?id=1) "
        "and ![](http://evil.test/pixel.gif) "
        "plus ![caps](HTTPS://evil.test/a.jpg \"title\"). "
        "Normal [link](https://example.com) stays."
    )
    sanitized = sanitize_markdown(raw)
    assert "![" not in sanitized
    assert "evil.test" not in sanitized
    assert "[1]" in sanitized
    assert "[external image removed: tracker]" in sanitized
    assert "[external image removed]" in sanitized
    assert "[external image removed: caps]" in sanitized
    assert "[link](https://example.com)" in sanitized


def test_med10_demo_paths_independent_of_cwd_and_upload_exts_aligned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs_dir, tables_dir = resolve_demo_data_dirs()
    assert docs_dir == PROJECT_ROOT / "demo_data" / "docs"
    assert tables_dir == PROJECT_ROOT / "demo_data" / "tables"
    assert docs_dir.exists() and tables_dir.exists()

    assert ALLOWED_UPLOAD_EXTS == (SUPPORTED_DOC_EXTS | SUPPORTED_TABLE_EXTS)
    assert ".xls" not in ALLOWED_UPLOAD_EXTS


def test_med10_render_message_and_error_sanitization():
    events: List[tuple[str, Any]] = []

    class _FakeStreamlit:
        def markdown(self, text):
            events.append(("markdown", text))

        def caption(self, text):
            events.append(("caption", text))

        def expander(self, label):
            events.append(("expander", label))
            return nullcontext()

        def write(self, text):
            events.append(("write", text))

        def text(self, text):
            events.append(("text", text))

        def code(self, text, language=None):
            events.append(("code", (text, language)))

        def dataframe(self, df):
            events.append(("dataframe", list(df.columns)))

        def warning(self, text):
            events.append(("warning", text))

    msg = {
        "role": "assistant",
        "content": "Answer [1] ![x](https://evil.test/t.png)",
        "route": "both",
        "abstained": False,
        "citations": [{"filename": "sla.md", "page": 2, "text": "Gold is 4h.", "score": 0.9}],
        "sql_result": {
            "sql": "SELECT sku FROM inventory",
            "columns": ["sku"],
            "rows": [["NP-101"]],
            "row_count": 1,
            "truncated": True,
        },
    }
    _render_message(msg, st_module=_FakeStreamlit())

    md_text = [val for kind, val in events if kind == "markdown"][0]
    assert "evil.test" not in md_text
    assert any(kind == "expander" and val == "Citations (1)" for kind, val in events)
    assert any(kind == "expander" and val == "SQL Query & Result" for kind, val in events)
    assert any(kind == "caption" and "Truncated:" in val for kind, val in events)
    assert any(kind == "dataframe" and val == ["sku"] for kind, val in events)

    # SQL error displays warning without raw error dump.
    events.clear()
    _render_message(
        {
            "role": "assistant",
            "content": "Doc answer [1].",
            "route": "both",
            "abstained": False,
            "sql_result": {"sql": "", "columns": [], "rows": [], "row_count": 0, "error": "C:\\secret\\db.sqlite"},
        },
        st_module=_FakeStreamlit(),
    )
    assert any(kind == "warning" and "Tabular lookup failed" in val for kind, val in events)
    assert all("secret" not in str(val) for _, val in events)

    # _sanitize_ui_error strips host paths and secrets for ValueError and hides unexpected exceptions.
    val_err = _sanitize_ui_error(
        ValueError("Bad file C:\\Users\\alice\\secret.pdf with sk-1234567890abcd"),
        "Fallback",
        expose_value_error=True,
    )
    assert "alice" not in val_err
    assert "sk-1234567890abcd" not in val_err
    assert "<path>" in val_err

    unexp = _sanitize_ui_error(RuntimeError("Traceback C:\\Users\\bob\\key=secret999"), "Safe fallback.")
    assert unexp == "Safe fallback."


# =============================================================================
# LOW-02 & LOW-04: Dense Top-K Parity, .xls Removed, Reranker, CLI & Hygiene
# =============================================================================


def test_low02_memmap_argpartition_topk_parity_including_ties_and_large_k(tmp_path):
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.8, 0.6, 0.0],  # exact tie
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    slots = np.arange(5, dtype=np.int64)

    with MemmapVectorStore(tmp_path / "vec.db") as store:
        store.append_vectors(vecs)

        exact_scores = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)) @ query
        exact_order = np.lexsort((ids, -exact_scores))

        for k in (1, 2, 3, 5, 10):
            got = store.search(query, slots, ids, top_k=k)
            expected_ids = [int(ids[i]) for i in exact_order[: min(k, len(ids))]]
            assert [row_id for row_id, _ in got] == expected_ids
            scores = [s for _, s in got]
            assert scores == sorted(scores, reverse=True)

        assert store.search(query, slots, ids, top_k=0) == []


def test_low04_xls_removed_and_eval_questions_trailing_newline(tmp_path):
    assert SUPPORTED_TABLE_EXTS == {".csv", ".xlsx"}
    assert ".xls" not in SUPPORTED_TABLE_EXTS

    fake_xls = tmp_path / "legacy.xls"
    fake_xls.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported table extension"):
        load_table_file(fake_xls, tmp_path / "tables.db")

    eval_path = PROJECT_ROOT / "demo_data" / "eval_questions.json"
    assert eval_path.read_text(encoding="utf-8").endswith("\n")

    assert llm_mod.__doc__ is not None and "max_retries=3" in llm_mod.__doc__


def test_low04_reranker_standalone_strict_floor_and_dedup():
    class _FixedReranker:
        def __init__(self, scores: List[float]):
            self.scores = scores

        def predict(self, pairs, batch_size=32):
            return self.scores

    candidates = [
        {"doc_id": "a", "text": "Duplicate text"},
        {"doc_id": "b", "text": "Duplicate text"},
        {"doc_id": "c", "text": "Other text"},
    ]
    rr = CrossEncoderReranker(encoder=_FixedReranker([0.1, 0.9, 0.5]))

    assert rr.rerank("q", [], top_k=2) == []

    deduped = rr.rerank("q", candidates, top_k=5, min_score=0.4, strict_floor=True)
    assert [c["doc_id"] for c in deduped] == ["b", "c"]
    assert deduped[0]["rerank_score"] == 0.9

    assert rr.rerank("q", candidates, top_k=2, min_score=5.0, strict_floor=True) == []
    fallback = rr.rerank("q", candidates, top_k=2, min_score=5.0, strict_floor=False)
    assert [c["doc_id"] for c in fallback] == ["b", "c"]


def test_low04_cli_smoke_tests(tmp_path, monkeypatch):
    runner = CliRunner()
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "ingest" in help_res.output and "ask" in help_res.output

    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr("hybrid_rag_sql.retrieval.doc_index._default_encoder", lambda _m: _HashEncoder())

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sla.md").write_text("# SLA\nGold response is 4 hours.", encoding="utf-8")
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    pd.DataFrame([{"sku": "NP-101", "qty": 5}]).to_csv(tables_dir / "inventory.csv", index=False)

    ing = runner.invoke(app, ["ingest", "--docs", str(docs_dir), "--tables", str(tables_dir)])
    assert ing.exit_code == 0, ing.output
    assert "added=1" in ing.output

    monkeypatch.setattr(
        "hybrid_rag_sql.cli.HybridRagSqlAssistant",
        lambda doc_index: SimpleNamespace(
            ask=lambda q, mode="auto", access=None: SimpleNamespace(
                route="docs",
                abstained=False,
                answer="Gold response is 4 hours [1].",
                citations=[{"filename": "sla.md", "page": None, "section": "SLA", "score": 0.9}],
                sql_result=None,
            )
        ),
    )
    ask_res = runner.invoke(app, ["ask", "What is Gold SLA?"])
    assert ask_res.exit_code == 0, ask_res.output
    assert "Gold response is 4 hours" in ask_res.output

    # eval-ragbench with omitted --output uses default path cleanly (Optional[Path] typing).
    captured_out: Dict[str, Any] = {}
    monkeypatch.setattr(
        "hybrid_rag_sql.cli.run_ragbench_retrieval_benchmark",
        lambda **kw: {
            "subset": kw["subset"],
            "split": kw["split"],
            "n_questions": 0,
            "n_docs": 0,
            "strategies": {},
            "paired_tests": [],
        },
    )
    monkeypatch.setattr("hybrid_rag_sql.cli.format_retrieval_markdown", lambda r: "# stub\n")
    monkeypatch.chdir(tmp_path)
    rb_res = runner.invoke(app, ["eval-ragbench", "--subset", "techqa"])
    captured_out["code"] = rb_res.exit_code
    assert rb_res.exit_code == 0, rb_res.output
    assert (tmp_path / "reports" / "ragbench_techqa.md").exists()


# =============================================================================
# Phase 4 Pre-Merge Blind Review Regression Tests (HIGH-1..2, MED-1..4, LOW-1..2)
# =============================================================================


def test_review_high1_sanitize_markdown_bypasses_and_citation_rendering():
    payloads = [
        "![t](//evil.test/p.png)",
        "![t](<https://evil.test/a b.png>)",
        "![t](https://evil.test/p.png (title))",
        "![alt [1]](https://evil.test/p.png)",
        "![t](data:image/png;base64,AAAA)",
        "![t][ref]\n\n[ref]: https://evil.test/p.png",
        "![ref][]\n\n[ref]: //evil.test/p.png",
        "![ref]\n\n[ref]: data:image/svg+xml,<svg/>",
        '<img src="https://evil.test/pixel.gif" onerror="alert(1)">',
        "<IMG SRC=//evil.test/x.png",
        "![![inner](https://evil.test/p.png)]",
        "![![inner](https://evil.test/p.png)](https://evil.test/outer.png)",
        "![![![a](https://evil.test/p.png)]]",
        "!![[a](https://evil.test/p.png)",
    ]
    for raw in payloads:
        sanitized = sanitize_markdown(raw)
        assert "![" not in sanitized, f"Image syntax leaked in: {sanitized!r}"
        assert "<img" not in sanitized.lower(), f"HTML img leaked in: {sanitized!r}"
        assert "evil.test" not in sanitized, f"Exfil domain leaked in: {sanitized!r}"
        assert "base64" not in sanitized, f"Data URI leaked in: {sanitized!r}"

    # Regular links, citations, and plain text remain untouched.
    benign = "Policy [1] and [1, 2]; see [docs](https://example.com/guide)."
    assert sanitize_markdown(benign) == benign

    # _render_message sanitizes citation header AND renders citation text with st.text (never raw st.write).
    events: List[tuple[str, Any]] = []

    class _SpySt:
        def markdown(self, text):
            events.append(("markdown", text))

        def caption(self, text):
            events.append(("caption", text))

        def expander(self, label):
            events.append(("expander", label))
            return nullcontext()

        def write(self, text):
            events.append(("write", text))

        def text(self, text):
            events.append(("text", text))

        def code(self, text, language=None):
            events.append(("code", text))

        def dataframe(self, df):
            events.append(("dataframe", list(df.columns)))

        def warning(self, text):
            events.append(("warning", text))

    _render_message(
        {
            "role": "assistant",
            "content": "See citation [1].",
            "citations": [
                {
                    "filename": "doc![x](https://evil.test/fn.png).md",
                    "section": "![s](//evil.test/sec.png)",
                    "text": "![body](https://evil.test/body.png)",
                    "score": 0.9,
                }
            ],
        },
        st_module=_SpySt(),
    )
    assert not any(kind == "write" for kind, _ in events)
    md_events = [val for kind, val in events if kind == "markdown"]
    assert all("evil.test" not in m and "![" not in m for m in md_events)
    assert any(kind == "text" and val == "![body](https://evil.test/body.png)" for kind, val in events)


def test_review_high2_redact_secrets_formats_and_chained_cause():
    samples = [
        ('{"api_key": "jsonSecretVal99"}', "jsonSecretVal99"),
        ("{'api_key': 'pyDictSecretVal88'}", "pyDictSecretVal88"),
        ("https://user:SuperSecretPass@host:5432/db", "SuperSecretPass"),
        ("token=bareTokSecret123", "bareTokSecret123"),
        ("token: colonTokSecret456", "colonTokSecret456"),
        ("auth_token=authTokSecret789", "authTokSecret789"),
        ("x-api-key: xApiKeySecret111", "xApiKeySecret111"),
        ("X-Goog-Api-Key: googKeySecret222", "googKeySecret222"),
        ('{"x-api-key": "json_header_secret_999"}', "json_header_secret_999"),
        ("{'X-Goog-Api-Key': 'dict_goog_secret_999'}", "dict_goog_secret_999"),
        ("gsk_groqSecretKey333444", "groqSecretKey333444"),
    ]
    for raw, leaked in samples:
        red = redact_secrets(raw)
        assert leaked not in red, f"Secret {leaked!r} leaked in {red!r}"
        assert "[REDACTED]" in red

    # Chained exception whose outer message is benign but __cause__ holds a secret.
    def _raise_chained(**_kw):
        try:
            raise ValueError("Inner failure with gsk_hiddenCauseKey999")
        except ValueError as inner:
            raise RuntimeError("Outer wrapper failed") from inner

    client = LLMClient(model="ollama/stub", max_retries=1)
    client._litellm = SimpleNamespace(completion=_raise_chained)
    with pytest.raises(RuntimeError) as exc_info:
        client.complete("hello")
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    assert "hiddenCauseKey999" not in str(exc_info.value)


def test_review_med1_host_path_redacted_in_sql_error_and_evidence(tmp_path):
    win_err = FileNotFoundError("Tables database not found: C:\\Users\\alice\\storage\\tables.db")
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder()) as idx:
        idx.index_chunks(
            chunk_markdown_sections("# SLA\nGold SLA is 4 hours.", doc_id="sla.md", filename="sla.md")
        )
        llm = _CapturingLLM("Gold SLA is 4 hours [1].")
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(tmp_path / "missing.db", exc=win_err),
            llm_client=llm,
            config=Settings(use_reranker=False, abstention_min_score=0.0),
        )
        res = assistant.ask("Gold SLA?", mode="auto")
        # Force both mode via explicit SQL error path check using _format_evidence too.
        assert res.abstained is False

    ev = _format_evidence(
        [],
        {"error": "Tables database not found: C:\\Users\\alice\\storage\\tables.db"},
    )
    assert "alice" not in ev
    assert "tables.db" not in ev
    assert "<path>" in ev

    # Also verify ask() in both mode scrubs host path from sql_result["error"] AND prompt evidence.
    csv_path = tmp_path / "invoices.csv"
    pd.DataFrame([{"invoice_id": 1, "total_amount": 100.0}]).to_csv(csv_path, index=False)
    tables_db = tmp_path / "tables.db"
    load_table_file(csv_path, tables_db)
    with HybridDocIndex(db_path=tmp_path / "docs2.db", encoder=_HashEncoder()) as idx2:
        idx2.index_chunks(
            chunk_markdown_sections("# Terms\nLate payment interest policy is 8%.", doc_id="t.md", filename="t.md")
        )
        llm2 = _CapturingLLM("Late payment interest policy is 8% [1].")
        assistant2 = HybridRagSqlAssistant(
            doc_index=idx2,
            sql_engine=_FakeSQL(tables_db, exc=win_err),
            llm_client=llm2,
            config=Settings(use_reranker=False, abstention_min_score=0.0),
        )
        res2 = assistant2.ask("Total invoices and what is the late payment interest policy?", mode="auto")
    assert res2.route == "both"
    assert res2.sql_result is not None
    assert "alice" not in res2.sql_result["error"]
    assert "<path>" in res2.sql_result["error"]
    assert "alice" not in llm2.prompts[0]


def test_review_med2_compound_citations_and_punctuation_only_abstains(tmp_path):
    cleaned, removed = sanitize_citations("Facts [1, 9] and more [1, 2, 7]. Bad [8, 9].", num_citations=2)
    assert removed == [9, 7, 8, 9]
    assert "[1]" in cleaned and "[1, 2]" in cleaned
    assert "[8" not in cleaned and "9]" not in cleaned and "7]" not in cleaned

    # Answer that becomes punctuation-only (".") after stripping out-of-range citation must abstain.
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder()) as idx:
        idx.index_chunks(
            chunk_markdown_sections("# SLA\nGold SLA is 4 hours.", doc_id="sla.md", filename="sla.md")
        )
        llm = _CapturingLLM("[9].")
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(tmp_path / "missing.db", result={}),
            llm_client=llm,
            config=Settings(use_reranker=False, abstention_min_score=0.0),
        )
        res = assistant.ask("Gold SLA hours?", mode="hybrid")
    assert res.abstained is True
    assert res.answer == ABSTAIN_MESSAGE


@pytest.mark.parametrize(
    "text,expected",
    [
        # Grounded policy answers that must NOT falsely abstain.
        ("Claims with insufficient evidence are rejected within 5 days [1].", False),
        ("If Tier 1 is unable to answer within 4h, escalate to Tier 2 [1].", False),
        ("Las solicitudes con información insuficiente se rechazan en 48h [1].", False),
        # New abstention phrasings that MUST abstain.
        ("I can't answer that from the indexed files.", True),
        ("The documents do not contain the requested policy.", True),
        ("The tables do not mention sick leave balances.", True),
        ("The context does not provide a 2028 target.", True),
        ("No dispongo de suficiente información para responder.", True),
    ],
)
def test_review_med3_detect_abstention_policy_fps_and_new_phrasings(text, expected):
    assert detect_abstention(text) is expected


def test_review_med4_partial_message_dicts_sql_only_warning_and_paths():
    events: List[tuple[str, Any]] = []

    class _FakeSt:
        def markdown(self, text):
            events.append(("markdown", text))

        def caption(self, text):
            events.append(("caption", text))

        def expander(self, label):
            events.append(("expander", label))
            return nullcontext()

        def text(self, text):
            events.append(("text", text))

        def code(self, text, language=None):
            events.append(("code", text))

        def dataframe(self, df):
            events.append(("dataframe", list(df.columns)))

        def warning(self, text):
            events.append(("warning", text))

    # Partial citation & sql_result dicts must not raise KeyError.
    _render_message(
        {
            "role": "assistant",
            "content": "Partial ok.",
            "citations": [{}],
            "sql_result": {"sql": "SELECT 1", "rows": [[1]]},
        },
        st_module=_FakeSt(),
    )
    assert any(kind == "markdown" and "unknown" in val for kind, val in events)

    # SQL-only error warning must NOT claim answer is based on documents.
    events.clear()
    _render_message(
        {
            "role": "assistant",
            "content": ABSTAIN_MESSAGE,
            "citations": [],
            "sql_result": {"sql": "", "error": "boom"},
        },
        st_module=_FakeSt(),
    )
    warnings = [val for kind, val in events if kind == "warning"]
    assert warnings == ["Tabular lookup failed."]

    # Path scrubbing covers forward-slash Windows single-segment, UNC, and spaces in path.
    for path_str, leaked in [
        ("Failed reading C:/secret.db", "secret.db"),
        ("Cannot open \\\\fileserver\\hr\\salaries.xlsx", "salaries.xlsx"),
        ("Missing C:\\Users\\Jane Doe\\secret.pdf", "Jane Doe"),
    ]:
        san = _sanitize_ui_error(ValueError(path_str), "Fallback", expose_value_error=True)
        assert leaked not in san, f"Path {leaked!r} leaked in {san!r}"
        assert "<path>" in san


def test_review_low1_memmap_deterministic_tie_breaking_at_boundary(tmp_path):
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.8, 0.6, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    ids = np.array([10, 50, 40, 20, 30], dtype=np.int64)
    slots = np.arange(5, dtype=np.int64)

    with MemmapVectorStore(tmp_path / "tie.db") as store:
        store.append_vectors(vecs)
        got = store.search(query, slots, ids, top_k=2)
        assert [row_id for row_id, _ in got] == [10, 20]

    # Also verify across multiple small blocks.
    with MemmapVectorStore(tmp_path / "tie_blk.db", block_size=2) as store_blk:
        store_blk.append_vectors(vecs)
        got_blk = store_blk.search(query, slots, ids, top_k=2)
        assert [row_id for row_id, _ in got_blk] == [10, 20]


def test_review_low2_sql_non_retryable_operational_errors_and_unanswerable_case(tmp_path):
    csv_path = tmp_path / "sales.csv"
    pd.DataFrame([{"sku": "NP-101", "qty": 4}]).to_csv(csv_path, index=False)
    db_path = tmp_path / "tables.db"
    load_table_file(csv_path, db_path)

    for msg in ("interrupted", "database is locked", "database is busy", "attempt to write a readonly database"):
        llm = _CapturingLLM(["SELECT COUNT(*) FROM sales", "SELECT 1"])
        engine = SafeSQLEngine(db_path=db_path, llm_client=llm)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "hybrid_rag_sql.retrieval.sql_engine.execute_readonly",
                lambda *a, _m=msg, **kw: (_ for _ in ()).throw(sqlite3.OperationalError(_m)),
            )
            with pytest.raises(sqlite3.OperationalError):
                engine.query("How many rows?")
        assert llm.calls == 1, f"Expected 0 retries for OperationalError({msg!r}), got {llm.calls - 1}"

    # Case-insensitive 'UNANSWERABLE' column check abstains with 0 LLM calls.
    with HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_HashEncoder()) as idx:
        llm_u = _CapturingLLM("Should not run.")
        assistant = HybridRagSqlAssistant(
            doc_index=idx,
            sql_engine=_FakeSQL(
                db_path,
                result={
                    "sql": "SELECT NULL AS UNANSWERABLE WHERE 0",
                    "columns": ["UNANSWERABLE"],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                },
            ),
            llm_client=llm_u,
            config=Settings(use_reranker=False),
        )
        res = assistant.ask("Unknown question?", mode="sql")
    assert res.abstained is True
    assert res.answer == ABSTAIN_MESSAGE
    assert llm_u.calls == 0
