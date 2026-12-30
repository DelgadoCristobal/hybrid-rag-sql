# hybrid-rag-sql — Enterprise Hybrid RAG + Safe SQL

A benchmark-driven retrieval-augmented generation system for mid-size and large enterprises that must separate unstructured documents from structured operational tables instead of forcing everything into a vector database. The architecture is local-first, multi-tenant, fail-closed by default, and fully auditable.

```text
User Question
      │
      ▼
 Lightweight Router (deterministic heuristics, zero LLM cost)
  ├──► Documents (PDF / DOCX / MD / TXT)
  │      └──► SQLite WAL + FTS5 + float16 np.memmap
  │             (DocumentStore / VectorStore ports)
  │             ├──► Dense Cosine Search (np.memmap float16 vectors)
  │             ├──► Okapi BM25 over SQLite FTS5 (exact codes, clauses, SKUs)
  │             └──► Reciprocal Rank Fusion (RRF)
  │                    └──► Optional Cross-Encoder Reranker (use_reranker=False by default)
  │                           └──► Grounded Answer [1][2] or Honest Abstention
  │
  └──► Tabular Data (CSV / Excel: invoices, inventory)
         └──► SQLite (read-only URI: ?mode=ro)
                └──► Strict SELECT-only SQL Validator + authorizer/timeout sandbox
                       └──► Exact Calculation + SQL Trace & Result Table
```

Security and multi-tenancy are enforced on every retrieval path:

- **Fail-closed multi-tenant ACLs** (`access.py`): immutable `AccessContext` (tenant, roles, departments, effective date) is pushed down into `DocumentStore` and `VectorStore` pre-filtering, with table-level RBAC for SQL.
- **OOXML / ingestion guards** (`ingestion/guards.py`): pre-parse file-size limits and ZIP-bomb / compression-ratio checks before invoking PDF/DOCX/XLSX parsers.
- **Hardened read-only SQL** (`retrieval/sql_engine.py`): lexer-based `SELECT`/`WITH` validation, keyword denylist, SQLite authorizer, progress-handler timeout, and bounded result rows.
- **Swappable storage ports** (`retrieval/ports.py`): `DocumentStore` backed by SQLite WAL + FTS5 (`retrieval/sqlite_store.py`) and `VectorStore` backed by disk `float16 np.memmap` (`retrieval/vector_store.py`).

## Real Measured Results (`RAGBench`, $0.00 Local Evaluation)

All retrieval benchmarks below were measured on commit `684aa2a` with **100% local execution and zero LLM API calls ($0.00)** using `galileo-ai/ragbench` (`all-MiniLM-L6-v2` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, `chunk_max_chars=500`, `dense_top_k=10`, `bm25_top_k=10`, `rrf_k=60`, `rrf_top_k=10`, `rerank_top_k=4`, `seed=42`). Full reports with raw reproducibility metadata and per-test statistics live in `reports/`.

### Domain 1 — Enterprise Tech Support (`techqa/test`, cross-document)

**Corpus:** 769 unique IBM troubleshooting docs / 8,159 chunks / **N = 132** unique questions (full split, `--samples 0`)

| Strategy | Recall@1 | Recall@3 | Recall@4 | Recall@5 | MRR | nDCG@5 | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.523 | 0.667 | 0.705 | 0.742 | 0.616 | 0.639 | 41.3 | 58.7 | 66.3 |
| `bm25` (SQLite FTS5) | 0.583 | 0.765 | 0.803 | 0.833 | 0.682 | 0.715 | 30.1 | 55.2 | 66.0 |
| `hybrid_rrf` | **0.599** | 0.765 | **0.833** | **0.856** | **0.699** | **0.732** | 88.3 | 138.5 | 155.3 |
| `hybrid_rrf_floor` | 0.606 | **0.780** | **0.833** | 0.833 | 0.694 | 0.729 | 85.9 | 132.6 | 164.8 |
| `hybrid_reranked` | 0.515 | 0.712 | 0.811 | 0.833 | 0.641 | 0.681 | 422.3 | 698.8 | 887.9 |
| `hybrid_reranked_floor` | 0.485 | 0.629 | 0.705 | 0.705 | 0.567 | 0.601 | 417.0 | 698.1 | 927.6 |

- **BM25 latency vs old `142.4 ms` baseline:** SQLite FTS5 BM25 now runs at **30.1 ms median** (`p95 55.2 ms`, `p99 66.0 ms`), ~**4.7× faster** than the old `142.4 ms` median on TechQA.
- **Significant after Holm-Bonferroni (`p_Holm < 0.05`):** `mrr_dense_vs_hybrid_rrf` (+0.083, `p_Holm = 0.0029`, Kerby `r = 0.584`, 95% CI `(0.0393, 0.1288)`) and `recall5_dense_vs_hybrid_rrf` (+0.114, `p_Holm = 0.0119`, `r = 0.714`, CI `(0.053, 0.1818)`).
- **Not significant:** all other comparisons, including `mrr_hybrid_rrf_vs_hybrid_reranked` (−0.058, `p_Holm = 0.5314`), `recall1_hybrid_rrf_vs_hybrid_reranked` (−0.083, `p_Holm = 0.5864`), and `recall5_hybrid_rrf_vs_hybrid_reranked` (−0.023, `p_Holm = 1.0000`).

### Domain 2 — Enterprise Legal Contracts (`cuad/test`, within-contract clauses)

**Corpus:** 102 unique SEC contracts / 9,784 chunks / **N = 415** unique `(contract, question)` pairs with valid `all_relevant_sentence_keys` (full split, `--samples 0`)

| Strategy | Recall@1 | Recall@3 | Recall@4 | Recall@5 | MRR | nDCG@5 | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.388 | 0.598 | 0.651 | 0.696 | 0.514 | 0.549 | 15.8 | 30.2 | 35.5 |
| `bm25` (SQLite FTS5) | 0.337 | 0.545 | 0.605 | 0.646 | 0.466 | 0.499 | 2.9 | 6.8 | 8.4 |
| `hybrid_rrf` | 0.412 | **0.639** | **0.670** | 0.696 | 0.538 | 0.567 | 19.9 | 27.7 | 30.1 |
| `hybrid_rrf_floor` | 0.308 | 0.441 | 0.448 | 0.448 | 0.368 | 0.389 | 19.9 | 26.6 | 30.1 |
| `hybrid_reranked` | **0.429** | 0.617 | 0.665 | **0.704** | **0.545** | **0.575** | 248.3 | 491.4 | 551.5 |
| `hybrid_reranked_floor` | 0.099 | 0.120 | 0.120 | 0.120 | 0.109 | 0.112 | 246.2 | 490.1 | 553.2 |

- **Significant after Holm (`p_Holm < 0.05`):** `mrr_bm25_vs_hybrid_rrf` (+0.072, `p_Holm = 0.0001`, `r = 0.555`, CI `(0.0469, 0.0974)`), `recall1_bm25_vs_hybrid_rrf` (+0.075, `p_Holm = 0.0196`, `r = 0.497`), and `recall5_bm25_vs_hybrid_rrf` (+0.051, `p_Holm = 0.0333`, `r = 0.534`).
- **Not significant:** `mrr_dense_vs_hybrid_rrf` (+0.024, `p_Holm = 1.0000`) and every comparison of `hybrid_rrf` vs `hybrid_reranked` (`mrr` +0.007 `p_Holm = 1.0000`; `recall1` +0.017 `p_Holm = 1.0000`; `recall5` +0.007 `p_Holm = 1.0000`).

### Domain 3 — Enterprise Financial QA (`finqa/test`, cross-document)

**Corpus:** 1,097 unique docs / 4,734 chunks / **N = 300** unique questions (`--samples 300`)

| Strategy | Recall@1 | Recall@3 | Recall@4 | Recall@5 | MRR | nDCG@5 | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.230 | 0.330 | 0.353 | 0.397 | 0.305 | 0.315 | 25.4 | 28.2 | 29.5 |
| `bm25` (SQLite FTS5) | **0.480** | **0.640** | **0.663** | **0.690** | **0.571** | **0.594** | 14.2 | 23.8 | 29.4 |
| `hybrid_rrf` | 0.323 | 0.520 | 0.597 | 0.650 | 0.453 | 0.492 | 49.1 | 59.3 | 64.9 |
| `hybrid_rrf_floor` | 0.350 | 0.540 | 0.610 | 0.610 | 0.449 | 0.489 | 47.2 | 56.0 | 60.0 |
| `hybrid_reranked` | 0.407 | 0.577 | 0.623 | 0.670 | 0.512 | 0.544 | 245.8 | 405.3 | 439.9 |
| `hybrid_reranked_floor` | 0.397 | 0.540 | 0.567 | 0.567 | 0.468 | 0.493 | 256.9 | 410.6 | 434.4 |

- **Significant after Holm (`p_Holm < 0.05`):** `mrr_dense_vs_hybrid_rrf` (+0.147), `mrr_bm25_vs_hybrid_rrf` (−0.119), `mrr_hybrid_rrf_vs_hybrid_reranked` (+0.059, `p_Holm = 0.0004`, `r = 0.403`, CI `(0.0285, 0.0907)`), `recall1_dense_vs_hybrid_rrf` (+0.093), `recall1_bm25_vs_hybrid_rrf` (−0.157), `recall1_hybrid_rrf_vs_hybrid_reranked` (+0.083, `p_Holm = 0.0024`, `r = 0.472`), and `recall5_dense_vs_hybrid_rrf` (+0.253).
- **Not significant:** `recall5_bm25_vs_hybrid_rrf` (−0.040, `p_Holm = 0.0855`) and `recall5_hybrid_rrf_vs_hybrid_reranked` (+0.020, `p_Holm = 0.2863`).

### Internal Demo (`demo_data/eval_questions.json`)

Recorded in `reports/retrieval_benchmark.md`: **12** answerable questions + **6** unanswerable questions (0 LLM calls) after ingesting 6 demo documents (21 chunks) and 2 CSV tables. All six strategies score 1.000 on Recall@1/3/4/5, MRR, and nDCG@5 except `hybrid_reranked_floor` (0.917). Latency at p50: `dense` 13.4 ms, `bm25` 1.6 ms, `hybrid_rrf` 14.9 ms, `hybrid_reranked` 179.1 ms; paired tests are all non-significant (`p_Holm = 1.0000`) due to ceiling performance on `N = 12`.

### Key Engineering Findings (Measured, Not Assumed)

1. **No single retriever wins every enterprise domain:** exact-code and numeric financial queries (`TechQA`, `FinQA`) favor BM25 at rank 1 (`MRR 0.682` and `0.571`), while `CUAD` legal clauses favor `hybrid_rrf` over BM25 (`MRR 0.538 vs 0.466`, significant after Holm). `hybrid_rrf` is the strongest general-purpose retriever on `TechQA` (`MRR 0.699`, `R@5 0.856`, significant over `dense`).
2. **Cross-Encoder (`hybrid_reranked`) is not a universal win at equal depth:** against `hybrid_rrf`, it lowers `TechQA` metrics (`MRR 0.699 → 0.641`, non-significant after Holm) and raises `CUAD` marginally (`MRR 0.538 → 0.545`, non-significant), but **significantly improves `FinQA`** (`MRR 0.453 → 0.512`, `R@1 0.323 → 0.407`, both `p_Holm < 0.05`) while increasing p50 latency **~5×–12×** (`88.3 → 422.3 ms` on TechQA, `19.9 → 248.3 ms` on CUAD, `49.1 → 245.8 ms` on FinQA). Therefore `use_reranker=False` remains the right default for interactive, latency-sensitive workloads, with the reranker kept as an opt-in per-domain setting (e.g. financial QA) rather than a blanket default.
3. **Reranker score floor is risky out-of-domain:** `hybrid_reranked_floor` triggers false abstentions (`0.151` on TechQA, `0.819` on CUAD) and loses substantial recall on `CUAD` (0.120), so the score floor should not be enabled without domain calibration.
4. **Why not pure vector search for invoices/inventory?** Embeddings cannot sum overdue totals or filter stock thresholds accurately. Routing tabular queries to strict read-only SQLite guarantees exact arithmetic and full SQL auditability.
5. **Scale and ACL stress testing:** `scripts/bench_scale_100k.py` provides an offline `$0` benchmark over 100,000 chunks across 2 tenants and 5 departments to validate `np.memmap` vectors, SQLite FTS5, and fail-closed ACL filtering at enterprise scale.

## Included Operational Demo (`demo_data/`)

- `demo_data/docs/`: 6 operational Markdown documents (supplier contract, SLA & warranty, returns, commercial terms, HR remote work, incident response playbook).
- `demo_data/tables/`: `invoices.csv` (25 rows) and `inventory.csv` (20 rows).
- `demo_data/eval_questions.json`: 30 verified business QA pairs (`12` doc, `12` SQL verified exact in pytest, `6` unanswerable).

## Quickstart & Reproducibility

```powershell
# 1. Install package (editable) with optional UI & eval extras
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ui,eval]"

# 2. Reproduce all three real enterprise benchmarks ($0.00, zero API keys required)
hybrid-rag-sql eval-ragbench --subset techqa --split test --samples 0
hybrid-rag-sql eval-ragbench --subset cuad --split test --samples 0
hybrid-rag-sql eval-ragbench --subset finqa --split test --samples 300

# 3. Ingest the operational demo (docs + CSV tables) and run the internal retrieval benchmark
hybrid-rag-sql ingest
hybrid-rag-sql eval-retrieval

# 4. Optional offline scale/ACL stress benchmark (100,000 chunks)
python scripts/bench_scale_100k.py

# 5. Ask live questions or launch the Streamlit demo (requires LLM_MODEL key or Ollama)
copy .env.example .env
hybrid-rag-sql ask "Which SKUs are below minimum stock?"
hybrid-rag-sql ui
```

*(You can also invoke the CLI via `python -m hybrid_rag_sql.cli ...` without installing console scripts.)*

## Project Layout

```text
scripts/
  bench_scale_100k.py         # Offline $0 scale & multi-tenant ACL stress benchmark
reports/
  ragbench_techqa.md          # TechQA full metrics + paired statistical tests
  ragbench_cuad.md            # CUAD full metrics + paired statistical tests
  ragbench_finqa.md           # FinQA metrics + paired statistical tests
  retrieval_benchmark.md      # Internal demo retrieval benchmark
src/hybrid_rag_sql/
  access.py                   # Fail-closed multi-tenant ACLs, date windows, table RBAC
  config.py                   # Pydantic settings (use_reranker=False default)
  llm.py                      # Minimal LiteLLM wrapper (single retry, temp=0.0)
  assistant.py                # Router + grounded synthesis + honest abstention
  cli.py                      # Typer CLI (ingest, ask, eval-retrieval, eval-ragbench, eval-qa, ui)
  ui.py                       # Minimal Streamlit demo UI
  ingestion/
    guards.py                 # Pre-parse file-size and OOXML/ZIP-bomb guards
    doc_loader.py             # PDF/DOCX/MD/TXT section- & page-aware chunking
    table_loader.py           # CSV/XLSX -> SQLite + schema summary
  retrieval/
    ports.py                  # DocumentStore / VectorStore hexagonal Protocols
    sqlite_store.py           # SQLite WAL + FTS5 DocumentStore with ACL pre-filtering
    vector_store.py           # float16 np.memmap VectorStore with blocked search/compaction
    doc_index.py              # Hybrid index: Dense + SQLite FTS5 BM25 + RRF
    reranker.py               # Optional Cross-Encoder reranker with score floor
    sql_engine.py             # Read-only SQLite validator, authorizer & Text-to-SQL
  evaluation/
    benchmark.py              # Offline retrieval eval, latency percentiles, statistical tests
    ragbench_loader.py        # Public enterprise RAGBench loader (cross-doc + within-doc)
    statistics.py             # Exact McNemar, Wilcoxon/cluster, Kerby r, Holm-Bonferroni, CI
tests/                        # Offline pytest suite (ACL, ingestion guards, retrieval, stats, SQL, RAGBench)
```

## Tests

```powershell
pytest -q
ruff check .
```
