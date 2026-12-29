"""Minimal Streamlit demo UI for pyme-rag-assistant."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile
from typing import Optional, Set, Tuple
import uuid

import pandas as pd

from pyme_rag.access import AccessContext
from pyme_rag.assistant import PymeAssistant
from pyme_rag.config import settings
from pyme_rag.ingestion.doc_loader import Chunk, SUPPORTED_DOC_EXTS, load_document, load_documents_from_dir
from pyme_rag.ingestion.table_loader import SUPPORTED_TABLE_EXTS, list_tables, load_table_file, load_tables_from_dir
from pyme_rag.retrieval.doc_index import HybridDocIndex

ALLOWED_UPLOAD_EXTS: Set[str] = set(SUPPORTED_DOC_EXTS | SUPPORTED_TABLE_EXTS)


def sanitize_upload_filename(raw_name: str, allowed_exts: Optional[Set[str]] = None) -> str:
    """Validate and return a safe basename for an uploaded file, rejecting traversal and unsafe names."""
    if not isinstance(raw_name, str):
        raise ValueError("Invalid upload filename.")
    name = raw_name.strip()
    if not name or "\x00" in name:
        raise ValueError("Invalid or empty upload filename.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError("Upload filename contains control characters.")
    if "/" in name or "\\" in name or ":" in name:
        raise ValueError("Upload filename must not contain path separators or drive prefixes.")
    if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
        raise ValueError("Absolute paths are not allowed for uploads.")

    base = Path(name).name
    if base != name or base in {".", ".."} or base.startswith("."):
        raise ValueError("Hidden or traversal upload filenames are not allowed.")

    suffix = Path(base).suffix.lower()
    valid_exts = ALLOWED_UPLOAD_EXTS if allowed_exts is None else allowed_exts
    if not suffix or suffix not in valid_exts:
        raise ValueError(f"Unsupported upload file extension: '{suffix or '(none)'}'.")

    stem = Path(base).stem
    if not stem or stem in {".", ".."} or stem.startswith("."):
        raise ValueError("Upload filename must have a valid non-hidden name.")
    return base


def stage_uploaded_file(
    raw_name: str,
    payload: bytes,
    tmp_dir: Path,
    *,
    max_bytes: Optional[int] = None,
) -> Tuple[Path, str]:
    """Safely write uploaded bytes into a UUID filename inside `tmp_dir`, returning `(tmp_path, display_name)`."""
    display_name = sanitize_upload_filename(raw_name)
    limit = settings.max_upload_bytes if max_bytes is None else int(max_bytes)
    if len(payload) > limit:
        raise ValueError(f"Upload exceeds maximum allowed size of {limit} bytes.")

    suffix = Path(display_name).suffix.lower()
    tmp_root = Path(tmp_dir).resolve()
    tmp_path = (tmp_root / f"{uuid.uuid4().hex}{suffix}").resolve()
    if not tmp_path.is_relative_to(tmp_root):
        raise ValueError("Resolved upload path escapes temporary directory.")

    tmp_path.write_bytes(payload)
    return tmp_path, display_name


def load_uploaded_document(
    staged_path: Path,
    *,
    display_name: str,
    access: AccessContext,
    max_chars: Optional[int] = None,
) -> list[Chunk]:
    """Load a staged user upload binding ACL metadata strictly to the caller AccessContext."""
    dept = next(iter(sorted(access.departments)), "general")
    roles = tuple(sorted(access.roles)) if access.roles else ()
    return load_document(
        staged_path,
        max_chars=settings.chunk_max_chars if max_chars is None else max_chars,
        display_name=display_name,
        tenant_id=access.tenant_id,
        department=dept,
        acl_roles=roles,
        allow_frontmatter_acl=False,
    )


def render_app() -> None:
    """Render the Streamlit demo interface."""
    import streamlit as st

    st.set_page_config(page_title="PYME RAG Assistant", layout="wide")
    st.title("PYME RAG Assistant")
    st.caption("Hybrid document search (Dense + BM25 + RRF + Cross-Encoder) + read-only SQLite for tabular data.")

    @st.cache_resource
    def get_assistant() -> PymeAssistant:
        return PymeAssistant(doc_index=HybridDocIndex())

    assistant = get_assistant()
    session_access = AccessContext.default()

    with st.sidebar:
        st.header("Knowledge Base")
        if st.button("Load demo_data/", use_container_width=True):
            chunks = load_documents_from_dir(Path("demo_data/docs"), max_chars=settings.chunk_max_chars)
            assistant.doc_index.index_chunks(chunks)
            load_tables_from_dir(Path("demo_data/tables"), settings.tables_db_path)
            st.success("Loaded demo documents and SQL tables.")

        uploaded = st.file_uploader("Upload docs or tables", type=["md", "txt", "pdf", "docx", "csv", "xlsx"])
        if uploaded and st.button("Index upload", use_container_width=True):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path, safe_name = stage_uploaded_file(
                        uploaded.name,
                        uploaded.getvalue(),
                        Path(tmp),
                        max_bytes=settings.max_upload_bytes,
                    )
                    suffix = tmp_path.suffix.lower()
                    if suffix in SUPPORTED_DOC_EXTS:
                        chunks = load_uploaded_document(
                            tmp_path,
                            display_name=safe_name,
                            access=session_access,
                            max_chars=settings.chunk_max_chars,
                        )
                        n = assistant.doc_index.index_chunks(chunks)
                        st.success(f"Indexed {n} chunks from {safe_name}.")
                    elif suffix in SUPPORTED_TABLE_EXTS:
                        counts = load_table_file(tmp_path, settings.tables_db_path, display_name=safe_name)
                        st.success(f"Loaded SQL table(s): {counts}")
            except ValueError as exc:
                st.error(str(exc))

        st.divider()
        mode = st.selectbox("Mode", ["auto", "hybrid", "dense", "sql"])
        st.subheader("Indexed Documents")
        for doc in assistant.doc_index.list_documents(access=session_access):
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
                res = assistant.ask(prompt, mode=mode, access=session_access)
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


if __name__ == "__main__":
    render_app()
