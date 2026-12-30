import numpy as np

from hybrid_rag_sql.evaluation.ragbench_loader import (
    any_gold_chunk_rank,
    any_gold_rank,
    build_ragbench_retrieval_set,
    extract_gold_doc_indices,
    pack_sentences_into_chunks,
    run_within_doc_retrieval_benchmark,
)
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker


def test_extract_gold_doc_indices_parses_and_dedups():
    assert extract_gold_doc_indices(["0b", "0d", "1a", "12z", "bad", ""]) == [0, 1, 12]
    assert extract_gold_doc_indices([]) == []


def test_any_gold_rank_returns_earliest_match():
    hits = [{"doc_id": "d_other"}, {"doc_id": "d_gold_2"}, {"doc_id": "d_gold_1"}]
    assert any_gold_rank(["d_gold_1", "d_gold_2"], hits) == 2
    assert any_gold_rank(["d_missing"], hits) is None


def test_build_ragbench_retrieval_set_deduplicates_docs_and_questions():
    rows = [
        {
            "id": "r1",
            "question": "How to fix error ABC-123?",
            "documents": ["Doc one body about ABC-123.", "Doc two distractor."],
            "all_relevant_sentence_keys": ["0a"],
        },
        {
            "id": "r2",
            "question": "  how to fix error ABC-123? ",
            "documents": ["Doc one body about ABC-123.", "Doc three extra evidence."],
            "all_relevant_sentence_keys": ["1b"],
        },
        {
            "id": "r3",
            "question": "Unannotated question without gold keys?",
            "documents": ["Doc four."],
            "all_relevant_sentence_keys": [],
        },
    ]
    chunks, questions, n_docs = build_ragbench_retrieval_set(rows, subset="techqa", max_questions=10, max_chars=200)
    assert n_docs == 4
    assert len(chunks) == 4
    assert len(questions) == 1
    assert len(questions[0]["expected_docs"]) == 2


def test_pack_sentences_into_chunks_tracks_keys_and_limits():
    sents = [
        ["0a", "Alpha sentence about termination notice."],
        ["0b", "Beta sentence stating sixty days written notice."],
        ["0c", "Gamma sentence about governing law in Delaware."],
    ]
    chunks, key_map = pack_sentences_into_chunks(sents, doc_id="cuad_1", max_chars=95)
    assert len(chunks) == 2
    assert key_map["cuad_1::chunk_0"] == {"0a", "0b"}
    assert key_map["cuad_1::chunk_1"] == {"0c"}
    assert any_gold_chunk_rank({"0b"}, [{"chunk_id": "cuad_1::chunk_1"}, {"chunk_id": "cuad_1::chunk_0"}], key_map) == 2
    assert any_gold_chunk_rank({"9z"}, [{"chunk_id": "cuad_1::chunk_0"}], key_map) is None


def test_within_doc_retrieval_benchmark_runs_offline():
    class _FakeEnc:
        def encode(self, texts, convert_to_numpy=True):
            return np.ones((len(texts), 8), dtype=np.float32)

    class _FakeCE:
        def predict(self, pairs, batch_size=32):
            return [1.0 if "60 days" in txt else -1.0 for _, txt in pairs]

    rows = [
        {
            "id": "c1",
            "question": "What is the termination notice period?",
            "documents": ["Header. Termination requires 60 days notice. Liability cap is $1M."],
            "documents_sentences": [[
                ["0a", "Header text."],
                ["0b", "Termination requires 60 days notice."],
                ["0c", "Liability cap is $1M."],
            ]],
            "all_relevant_sentence_keys": ["0b"],
        }
    ]
    report = run_within_doc_retrieval_benchmark(
        subset="cuad",
        max_questions=10,
        reranker=CrossEncoderReranker(encoder=_FakeCE()),
        rows=rows,
        encoder=_FakeEnc(),
    )
    assert report["n_docs"] == 1
    assert report["n_questions"] == 1
    assert report["strategies"]["hybrid_reranked"]["recall_at_1"] == 1.0
