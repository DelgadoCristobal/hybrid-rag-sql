from pyme_rag.evaluation.ragbench_loader import (
    any_gold_rank,
    build_ragbench_retrieval_set,
    extract_gold_doc_indices,
)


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
