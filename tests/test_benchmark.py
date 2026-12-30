from pathlib import Path

from hybrid_rag_sql.evaluation.benchmark import compute_retrieval_metrics, verify_sql_references
from hybrid_rag_sql.ingestion.table_loader import load_tables_from_dir

ROOT = Path(__file__).resolve().parent.parent


def test_compute_retrieval_metrics():
    m = compute_retrieval_metrics([1, 3, None, 2])
    assert m["recall_at_1"] == 0.25
    assert m["recall_at_3"] == 0.75
    assert m["recall_at_5"] == 0.75
    assert m["mrr"] == round((1.0 + 1 / 3 + 0.0 + 0.5) / 4, 4)


def test_all_demo_sql_references_match_expected_answers(tmp_path):
    db_path = tmp_path / "tables.db"
    counts = load_tables_from_dir(ROOT / "demo_data" / "tables", db_path)
    assert counts == {"inventory": 20, "invoices": 25}

    checks = verify_sql_references(ROOT / "demo_data" / "eval_questions.json", db_path)
    assert len(checks) == 12
    for item in checks:
        res = item["result"]
        cols, rows = res["columns"], res["rows"]
        if len(rows) == 1 and len(cols) == 1:
            actual = rows[0][0]
        elif len(rows) == 1:
            actual = dict(zip(cols, rows[0]))
        else:
            actual = [r[0] for r in rows]
        assert actual == item["expected"], f"{item['id']} mismatch: {actual!r} != {item['expected']!r}"
