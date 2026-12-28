# PYME RAG Assistant — Enterprise Hybrid RAG + Safe SQL

A pragmatic, benchmark-driven RAG system built for real-world portfolio interviews and thesis evaluation (TFM).
It cleanly separates unstructured enterprise documents from structured operational tables instead of forcing everything into a vector database:

```text
User Question
      │
      ▼
 Lightweight Router (deterministic heuristics, zero LLM cost)
  ├──► Documents (PDF / DOCX / MD / TXT)
  │      └──► SQLite chunks + float32 embeddings
  │             ├── Dense Cosine Search
  │             └── Okapi BM25 (exact codes, clauses, SKUs)
  │                    └──► Reciprocal Rank Fusion (RRF)
  │                           └──► Optional Cross-Encoder Reranker + score floor
  │                                  └──► Grounded Answer [1][2] or Honest Abstention
  │
  └──► Tabular Data (CSV / Excel: invoices, inventory)
         └──► SQLite (read-only URI: ?mode=ro)
                └──► Strict SELECT-only SQL Validator + 1x self-correction
                       └──► Exact Calculation + SQL Trace & Result Table
```

## Real Measured Results (`RAGBench TechQA`, $0 Local Evaluation)

Evaluated locally with zero LLM API calls on **`galileo-ai/ragbench` (`techqa/test`)** — **769 unique IBM enterprise troubleshooting documents / 7,376 chunks / 100 unique questions**:

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` (`all-MiniLM-L6-v2`) | 0.520 | 0.690 | 0.780 | 0.619 | 19.8 |
| **`bm25` (Okapi BM25)** | **0.570** | **0.770** | **0.830** | **0.668** | **142.4** |
| `hybrid_rrf` (`Dense + BM25`) | 0.550 | 0.750 | 0.810 | 0.655 | 169.5 |
| `hybrid_reranked` (`+ ms-marco-MiniLM-L-6-v2`) | 0.460 | 0.650 | 0.780 | 0.574 | 874.0 |

**Paired Statistical Tests (Wilcoxon Two-Sided + Holm-Bonferroni, `n = 100`):**

| Metric | Control | Treatment | Delta | `p` | `p_Holm` | Kerby `r` | 95% CI | Significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `mrr_dense_vs_hybrid_ce` | 0.619 | 0.574 | -0.045 | 0.2584 | 0.7753 | -0.195 | (-0.1263, 0.0342) | NO |
| `recall1_dense_vs_hybrid_ce` | 0.520 | 0.460 | -0.060 | 0.2733 | 0.7753 | -0.200 | (-0.17, 0.05) | NO |
| `recall5_dense_vs_hybrid_ce` | 0.780 | 0.780 | +0.000 | 1.0000 | 1.0000 | 0.000 | (-0.08, 0.08) | NO |
| `mrr_bm25_vs_hybrid_ce` | 0.668 | 0.574 | -0.095 | 0.0347 | 0.1388 | -0.339 | (-0.182, -0.0095) | NO |

### Key Engineering Findings (Measured, Not Assumed)

1. **Exact lexical matching matters on enterprise tech docs:** Okapi BM25 outperformed `all-MiniLM-L6-v2` dense search across every metric (`+5 pp` Recall@1, `+8 pp` Recall@3, `+5 pp` Recall@5, `+0.049` MRR).
2. **A generic Cross-Encoder can hurt out-of-domain:** Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` degraded MRR from `0.668` (BM25) / `0.655` (Hybrid RRF) down to `0.574` while adding **`+704 ms`** latency — motivating domain-specific rerankers or weighted RRF tuning before paying reranker latency in production.
3. **Why not pure vector search for invoices/inventory?** Embeddings cannot sum overdue totals or filter stock thresholds accurately. Routing tabular queries to strict read-only SQLite guarantees exact arithmetic and full SQL auditability.
4. **Why no GraphRAG / LangGraph here?** In an earlier controlled pilot (60 clean CRAG docs extracted with Gemini, 20 balanced questions including 10 multi-hop), textual graph injection produced **0/20** real wins and **0/10** new supporting documents while making retrieval **7× slower** (`68 ms → 479 ms`).

## Included Operational Demo (`demo_data/`)

For 2-minute live demos (*Iberia Industrial Solutions*, B2B industrial distributor):
- `demo_data/docs/`: 6 operational Markdown documents (supplier contract, SLA & warranty, returns, commercial terms, HR remote work, incident response playbook).
- `demo_data/tables/`: `invoices.csv` (25 rows) and `inventory.csv` (20 rows).
- `demo_data/eval_questions.json`: 30 verified business QA pairs (`12` doc, `12` SQL verified exact in pytest, `6` unanswerable).

## Quickstart & Reproducibility

```powershell
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Reproduce the real enterprise benchmark ($0, zero API keys required)
python -m pyme_rag.cli eval-ragbench --subset techqa --samples 100 --output reports/ragbench_techqa.md

# 3. Ingest the operational demo (docs + CSV tables) and verify SQL queries
python -m pyme_rag.cli ingest
python -m pyme_rag.cli eval-retrieval

# 4. Ask live questions or launch the Streamlit demo (requires LLM_MODEL key or Ollama)
copy .env.example .env
python -m pyme_rag.cli ask "Which SKUs are below minimum stock?"
python -m pyme_rag.cli ui
```

## Project Layout

```text
src/pyme_rag/
  config.py                 # Pydantic settings
  llm.py                    # Minimal LiteLLM wrapper (single retry, temp=0.0)
  assistant.py              # Router + grounded synthesis + honest abstention
  cli.py                    # Typer CLI (ingest, ask, eval-retrieval, eval-ragbench, eval-qa, ui)
  ui.py                     # Minimal Streamlit demo UI
  ingestion/
    doc_loader.py           # PDF/DOCX/MD/TXT section- & page-aware chunking
    table_loader.py         # CSV/XLSX -> SQLite + schema summary
  retrieval/
    doc_index.py            # SQLite chunk store + Dense + Okapi BM25 + RRF
    reranker.py             # Cross-Encoder reranker with strict score floor
    sql_engine.py           # Read-only SQLite validator + Text-to-SQL
  evaluation/
    benchmark.py            # Offline retrieval eval, SQL verifier & QA eval
    ragbench_loader.py      # Public enterprise RAGBench loader & evaluator
    statistics.py           # Paired Wilcoxon, Kerby r, Holm-Bonferroni, bootstrap CI
```

## Tests

```powershell
pytest -q
```
