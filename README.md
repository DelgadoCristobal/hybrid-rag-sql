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

## Real Measured Results (`RAGBench`, $0.00 Local Evaluation)

All retrieval benchmarks run **100% locally with zero LLM API calls** using `galileo-ai/ragbench`:

### Domain 1 — Enterprise Tech Support (`techqa/test`, cross-document)
**Corpus:** 769 unique IBM troubleshooting docs / 7,376 chunks / `N = 100` unique questions

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` (`all-MiniLM-L6-v2`) | 0.520 | 0.690 | 0.780 | 0.619 | 19.8 |
| **`bm25` (Okapi BM25)** | **0.570** | **0.770** | **0.830** | **0.668** | **142.4** |
| `hybrid_rrf` (`Dense + BM25`) | 0.550 | 0.750 | 0.810 | 0.655 | 169.5 |
| `hybrid_reranked` (`+ ms-marco-MiniLM-L-6-v2`) | 0.460 | 0.650 | 0.780 | 0.574 | 874.0 |

*(Paired Wilcoxon two-sided + Holm: `mrr_bm25_vs_hybrid_ce` Δ = `-0.095`, `p = 0.0347`, 95% CI `[-0.182, -0.0095]`, `p_Holm = 0.1388`, Kerby `r = -0.339`.)*

### Domain 2 — Enterprise Legal Contracts (`cuad/test`, within-contract clauses)
**Corpus:** 68 unique SEC contracts / 6,581 chunks / `N = 100` unique `(contract, question)` pairs

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Median Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` (`all-MiniLM-L6-v2`) | 0.370 | 0.550 | **0.710** | 0.480 | 13.6 |
| `bm25` (Okapi BM25) | 0.350 | 0.610 | 0.640 | 0.468 | 0.4 |
| **`hybrid_rrf` (`Dense + BM25`)** | **0.420** | **0.620** | 0.700 | **0.526** | **10.1** |
| `hybrid_reranked` (`+ ms-marco-MiniLM-L-6-v2`) | 0.400 | 0.620 | 0.700 | 0.514 | 326.5 |

*(Paired Wilcoxon two-sided + Holm: `mrr_dense_vs_hybrid_rrf` Δ = `+0.046`, `p = 0.1640`, 95% CI `[-0.0085, 0.1032]`, `p_Holm = 0.8198`, Kerby `r = +0.238`; `mrr_bm25_vs_hybrid_ce` Δ = `+0.046`, `p = 0.1704`, `p_Holm = 0.8198`.)*

### Key Engineering Findings (Measured, Not Assumed)

1. **No single retriever wins every enterprise domain:** On exact-code tech support (`TechQA`), **BM25** beat `all-MiniLM-L6-v2` (`MRR 0.668 vs 0.619`). On paraphrased legal clauses (`CUAD`), **Dense** beat BM25 (`R@5 0.710 vs 0.640`) and **`Hybrid RRF`** outperformed both (`MRR 0.526`, `+0.046` vs Dense, `+0.058` vs BM25) in `10.1 ms`.
2. **A generic Cross-Encoder consistently hurt `hybrid_rrf` out-of-domain:** Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` lowered MRR on **both** benchmarks (`0.655 → 0.574` on TechQA; `0.526 → 0.514` on CUAD) while inflating median latency **5× to 32×** (`169.5 → 874.0 ms` and `10.1 → 326.5 ms`). Note that at `N = 100` Holm-adjusted tests remain non-significant (`p_Holm >= 0.05`); scaling `--samples` is the next step for thesis-level statistical power.
3. **Why not pure vector search for invoices/inventory?** Embeddings cannot sum overdue totals or filter stock thresholds accurately. Routing tabular queries to strict read-only SQLite guarantees exact arithmetic and full SQL auditability.
4. **Why no GraphRAG / LangGraph here?** In an earlier controlled pilot (60 clean CRAG docs extracted with Gemini, 20 balanced questions including 10 multi-hop), textual graph injection produced **0/20** real wins and **0/10** new supporting documents while making retrieval **7× slower** (`68 ms → 479 ms`).

## Included Operational Demo (`demo_data/`)

For 2-minute live demos (*Iberia Industrial Solutions*, B2B industrial distributor):
- `demo_data/docs/`: 6 operational Markdown documents (supplier contract, SLA & warranty, returns, commercial terms, HR remote work, incident response playbook).
- `demo_data/tables/`: `invoices.csv` (25 rows) and `inventory.csv` (20 rows).
- `demo_data/eval_questions.json`: 30 verified business QA pairs (`12` doc, `12` SQL verified exact in pytest, `6` unanswerable).

## Quickstart & Reproducibility

```powershell
# 1. Install package (editable) with optional UI & eval extras
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ui,eval]"

# 2. Reproduce both real enterprise benchmarks ($0.00, zero API keys required)
pyme-rag eval-ragbench --subset techqa --samples 100
pyme-rag eval-ragbench --subset cuad --samples 100

# 3. Ingest the operational demo (docs + CSV tables) and verify SQL queries
pyme-rag ingest
pyme-rag eval-retrieval

# 4. Ask live questions or launch the Streamlit demo (requires LLM_MODEL key or Ollama)
copy .env.example .env
pyme-rag ask "Which SKUs are below minimum stock?"
pyme-rag ui
```

*(You can also invoke the CLI via `python -m pyme_rag.cli ...` without installing console scripts.)*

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
    ragbench_loader.py      # Public enterprise RAGBench loader (cross-doc + within-doc)
    statistics.py           # Paired Wilcoxon, Kerby r, Holm-Bonferroni, bootstrap CI
```

## Tests

```powershell
pytest -q
```
