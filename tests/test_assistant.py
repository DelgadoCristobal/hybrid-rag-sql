import numpy as np

from hybrid_rag_sql.assistant import ABSTAIN_MESSAGE, HybridRagSqlAssistant, route_question
from hybrid_rag_sql.config import Settings
from hybrid_rag_sql.ingestion.doc_loader import chunk_markdown_sections
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker


class _StaticEncoder:
    def encode(self, texts, convert_to_numpy=True):
        return np.ones((len(texts), 8), dtype=np.float32)


class _ScoreReranker:
    def __init__(self, score: float):
        self.score = score

    def predict(self, pairs, batch_size=32):
        return [self.score for _ in pairs]


class _FakeLLM:
    def __init__(self, reply: str = "Grounded answer [1]."):
        self.reply = reply
        self.calls = 0

    def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=512):
        self.calls += 1
        return self.reply


class _FakeSQL:
    def __init__(self, db_path, result):
        self.db_path = db_path
        self.result = result

    def query(self, question):
        return self.result


def test_route_question_deterministic():
    tables = ["invoices", "inventory"]
    assert route_question("What is the late delivery penalty in the contract?", tables) == "docs"
    assert route_question("How many overdue invoices are there?", tables) == "sql"
    assert route_question("Which SKUs are below minimum stock?", tables) == "sql"
    assert route_question("Are CM-501 custom items non-refundable under policy?", tables) == "docs"
    assert route_question("Total overdue invoices and what is the late payment interest policy?", tables) == "both"
    assert route_question("How many overdue invoices?", []) == "docs"


def test_assistant_abstains_when_reranker_rejects_all_candidates(tmp_path):
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_StaticEncoder())
    idx.index_chunks(chunk_markdown_sections("# Policy\nUnrelated text.", doc_id="pol", filename="pol.md"))
    llm = _FakeLLM()
    assistant = HybridRagSqlAssistant(
        doc_index=idx,
        reranker=CrossEncoderReranker(encoder=_ScoreReranker(-5.0)),
        sql_engine=_FakeSQL(tmp_path / "missing.db", {}),
        llm_client=llm,
        config=Settings(use_reranker=True),
    )
    res = assistant.ask("What is the CEO's personal mobile number?")
    assert res.abstained is True
    assert res.answer == ABSTAIN_MESSAGE
    assert llm.calls == 0


def test_assistant_answers_with_citations_when_above_floor(tmp_path):
    idx = HybridDocIndex(db_path=tmp_path / "docs.db", encoder=_StaticEncoder())
    idx.index_chunks(chunk_markdown_sections("# SLA\nGold SLA is 4 hours.", doc_id="sla", filename="sla.md"))
    llm = _FakeLLM(reply="Gold SLA response is 4 hours [1].")
    assistant = HybridRagSqlAssistant(
        doc_index=idx,
        reranker=CrossEncoderReranker(encoder=_ScoreReranker(6.5)),
        sql_engine=_FakeSQL(tmp_path / "missing.db", {}),
        llm_client=llm,
        config=Settings(use_reranker=True),
    )
    res = assistant.ask("What is the Gold SLA response time?")
    assert res.abstained is False
    assert res.route == "docs"
    assert res.citations[0]["doc_id"] == "sla"
    assert llm.calls == 1
