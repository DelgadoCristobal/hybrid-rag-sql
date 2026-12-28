"""Minimal Streamlit demo UI for pyme-rag-assistant."""
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from pyme_rag.assistant import PymeAssistant
from pyme_rag.config import settings
from pyme_rag.ingestion.doc_loader import SUPPORTED_DOC_EXTS, load_document, load_documents_from_dir
from pyme_rag.ingestion.table_loader import SUPPORTED_TABLE_EXTS, list_tables, load_table_file, load_tables_from_dir
from pyme_rag.retrieval.doc_index import HybridDocIndex

st.set_page_config(page_title="PYME RAG Assistant", layout="wide")
st.title("PYME RAG Assistant")
st.caption("Hybrid document search (Dense + BM25 + RRF + Cross-Encoder) + read-only SQLite for tabular data.")


@st.cache_resource
def get_assistant() -> PymeAssistant:
    return PymeAssistant(doc_index=HybridDocIndex())


assistant = get_assistant()

with st.sidebar:
    st.header("Knowledge Base")
    if st.button("Load demo_data/", use_container_width=True):
        chunks = load_documents_from_dir(Path("demo_data/docs"), max_chars=settings.chunk_max_chars)
        assistant.doc_index.index_chunks(chunks)
        load_tables_from_dir(Path("demo_data/tables"), settings.tables_db_path)
        st.success("Loaded demo documents and SQL tables.")

    uploaded = st.file_uploader("Upload docs or tables", type=["md", "txt", "pdf", "docx", "csv", "xlsx"])
    if uploaded and st.button("Index upload", use_container_width=True):
        suffix = Path(uploaded.name).suffix.lower()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / uploaded.name
            tmp_path.write_bytes(uploaded.getvalue())
            if suffix in SUPPORTED_DOC_EXTS:
                n = assistant.doc_index.index_chunks(load_document(tmp_path, max_chars=settings.chunk_max_chars))
                st.success(f"Indexed {n} chunks from {uploaded.name}.")
            elif suffix in SUPPORTED_TABLE_EXTS:
                counts = load_table_file(tmp_path, settings.tables_db_path)
                st.success(f"Loaded SQL table(s): {counts}")

    st.divider()
    mode = st.selectbox("Mode", ["auto", "hybrid", "dense", "sql"])
    st.subheader("Indexed Documents")
    for doc in assistant.doc_index.list_documents():
        st.text(f"• {doc['filename']} ({doc['chunks']} chunks)")
    st.subheader("SQL Tables")
    for tbl in list_tables(settings.tables_db_path):
        st.text(f"• {tbl}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("route"):
            st.caption(f"Route: `{msg['route'].upper()}` | Abstained: `{msg.get('abstained', False)}`")
        if msg.get("citations"):
            with st.expander(f"Citations ({len(msg['citations'])})"):
                for idx, c in enumerate(msg["citations"], start=1):
                    loc = f"p.{c['page']}" if c.get("page") else (c.get("section") or "body")
                    st.markdown(f"**[{idx}] {c['filename']}** ({loc}) — score: `{c.get('rerank_score', c.get('score'))}`")
                    st.write(c["text"])
        if msg.get("sql_result") and msg["sql_result"].get("sql"):
            with st.expander("SQL Query & Result"):
                st.code(msg["sql_result"]["sql"], language="sql")
                if msg["sql_result"].get("rows"):
                    st.dataframe(pd.DataFrame(msg["sql_result"]["rows"], columns=msg["sql_result"]["columns"]))

prompt = st.chat_input("Ask about contracts, policies, invoices, or inventory...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            res = assistant.ask(prompt, mode=mode)
        st.markdown(res.answer)
        st.caption(f"Route: `{res.route.upper()}` | Abstained: `{res.abstained}`")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res.answer,
                "route": res.route,
                "abstained": res.abstained,
                "citations": res.citations,
                "sql_result": res.sql_result,
            }
        )
