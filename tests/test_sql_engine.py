import pandas as pd
import pytest

from hybrid_rag_sql.ingestion.table_loader import get_schema_summary, list_tables, load_table_file
from hybrid_rag_sql.retrieval.sql_engine import SafeSQLEngine, execute_readonly, validate_readonly_sql


@pytest.fixture
def tables_db(tmp_path):
    csv = tmp_path / "Sales Data.csv"
    pd.DataFrame(
        [
            {"Item SKU": "NP-101", "Qty": 5, "Price": 100.0},
            {"Item SKU": "NP-102", "Qty": 2, "Price": 250.0},
            {"Item SKU": "CM-501", "Qty": 10, "Price": 50.0},
        ]
    ).to_csv(csv, index=False)
    db = tmp_path / "tables.db"
    counts = load_table_file(csv, db)
    assert counts == {"sales_data": 3}
    return db


def test_schema_summary_and_readonly_select(tables_db):
    assert list_tables(tables_db) == ["sales_data"]
    summary = get_schema_summary(tables_db)
    assert "TABLE sales_data (3 rows)" in summary
    assert "item_sku" in summary

    res = execute_readonly(tables_db, "```sql\nSELECT SUM(qty * price) AS total FROM sales_data;\n```")
    assert res["columns"] == ["total"]
    assert res["rows"] == [[1500.0]]
    assert res["truncated"] is False

    capped = execute_readonly(tables_db, "SELECT item_sku FROM sales_data ORDER BY item_sku", max_rows=2)
    assert capped["row_count"] == 2
    assert capped["truncated"] is True


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE sales_data",
        "DELETE FROM sales_data WHERE qty = 5",
        "UPDATE sales_data SET qty = 0",
        "INSERT INTO sales_data VALUES ('X', 1, 1)",
        "PRAGMA table_info(sales_data)",
        "ATTACH DATABASE ':memory:' AS x",
        "SELECT 1; DROP TABLE sales_data",
        "CREATE TABLE evil (a INT)",
        "SELECT * FROM sales_data /* comment */ ; SELECT 1",
    ],
)
def test_validate_readonly_sql_rejects_unsafe_queries(bad_sql):
    with pytest.raises(ValueError):
        validate_readonly_sql(bad_sql)


def test_sql_engine_self_corrects_once_on_error(tables_db):
    class _FakeLLM:
        def __init__(self):
            self.replies = [
                "SELECT wrong_col FROM sales_data",
                "SELECT COUNT(*) AS n FROM sales_data",
            ]

        def complete(self, prompt, system_prompt=None, temperature=0.0, max_tokens=256):
            return self.replies.pop(0)

    res = SafeSQLEngine(db_path=tables_db, llm_client=_FakeLLM()).query("How many rows?")
    assert res["columns"] == ["n"]
    assert res["rows"] == [[3]]
