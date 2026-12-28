# PYME RAG Assistant

A pragmatic, production-minded RAG assistant built for small and medium businesses (SMBs).
It cleanly separates the two kinds of operational knowledge every SMB has instead of forcing everything into a vector database:

```text
User Question
      │
      ▼
 Lightweight Router (heuristic rules, optional LLM fallback)
  ├──► Documents (PDF / DOCX / MD / TXT)
  │      └──► SQLite chunks + float32 embeddings
  │             ├── Dense Cosine Search
  │             └── Okapi BM25 (exact SKUs, clauses, numbers)
  │                    └──► Reciprocal Rank Fusion (RRF)
  │                           └──► Cross-Encoder Reranker + score floor
  │                                  └──► Grounded Answer [1][2] or Honest Abstention
  │
  └──► Tabular Data (CSV / Excel: invoices, inventory)
         └──► SQLite (read-only URI: ?mode=ro)
                └──► Strict SELECT-only SQL Validator + 1x error self-correction
                       └──► Exact Calculation + SQL Trace & Result Table
```

## Why This Architecture (and Not Pure Vector or GraphRAG)?

1. **Why not pure vector search for invoices and inventory?**
   Embeddings cannot sum overdue totals, count SKUs below minimum stock, or compute gross margins accurately. Routing structured questions to read-only SQLite guarantees exact arithmetic and full auditability.
2. **Why Hybrid (Dense + BM25 + RRF) + Cross-Encoder for documents?**
   SMB documents mix conceptual questions (*"What happens if a shipment arrives late?"*) with exact identifiers (*"CM-\* return rule"*, *"Net-45"*, *"RPO/RTO"*). Dense search captures semantics; BM25 captures exact codes and numbers; RRF merges both without brittle score scaling; the Cross-Encoder filters noise and lets the assistant abstain when evidence is weak.
3. **Why no GraphRAG / LangGraph here?**
   In an earlier controlled pilot (`GrapRag` repository, 60 clean docs indexed with Gemini, 20 balanced questions including 10 multi-hop), textual graph injection added **0/20** real wins and **0/10** new supporting documents over vector retrieval while making retrieval **7× slower** (`68 ms → 479 ms`). Keeping this core in ~1,000 lines of Python with zero external DB servers delivers better accuracy, lower latency, and far lower maintenance cost for an SMB.

## Demo Dataset (`demo_data/`)

Fictional B2B industrial distributor **Iberia Industrial Solutions (IIS)**:
- `demo_data/docs/`: 6 operational Markdown documents (supplier contract, SLA & warranty, returns, commercial terms, HR remote work, incident response playbook).
- `demo_data/tables/`: `invoices.csv` (25 rows) and `inventory.csv` (20 rows).
- `demo_data/eval_questions.json`: 30 business QA pairs (`12` doc, `12` SQL with verified reference queries, `6` unanswerable).

## Quickstart

```powershell
# 1. Install dependencies (or reuse an existing venv with the same packages)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure API key (optional for offline retrieval benchmark)
copy .env.example .env

# 3. Ingest the demo SMB docs + CSV tables into storage/
python -m pyme_rag.cli ingest

# 4. Run the $0 offline retrieval benchmark (Dense vs BM25 vs Hybrid RRF vs Hybrid + Reranker)
python -m pyme_rag.cli eval-retrieval

# 5. Ask a question (requires LLM_MODEL key or running Ollama)
python -m pyme_rag.cli ask "Which SKUs are below minimum stock?"
python -m pyme_rag.cli ask "What is the return fee for opened non-defective items?"

# 6. Run end-to-end QA benchmark (optional, uses LLM API)
python -m pyme_rag.cli eval-qa

# 7. Launch the Streamlit live demo
python -m pyme_rag.cli ui
```

## Project Layout

```text
src/pyme_rag/
  config.py                 # Pydantic settings
  llm.py                    # Minimal LiteLLM wrapper (single retry, temp=0.0)
  assistant.py              # Router + grounded synthesis + honest abstention
  cli.py                    # Typer CLI (ingest, ask, eval-retrieval, eval-qa, ui)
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
    statistics.py           # Paired Wilcoxon, Kerby r, Holm-Bonferroni, bootstrap CI
```

## Tests

```powershell
pytest -q
```
