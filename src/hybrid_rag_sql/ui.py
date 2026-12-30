"""Minimal Streamlit demo UI for hybrid-rag-sql."""
import logging
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
from typing import Any, Mapping, Optional, Set, Tuple
import uuid

import pandas as pd

from hybrid_rag_sql.access import AccessContext
from hybrid_rag_sql.assistant import HybridRagSqlAssistant
from hybrid_rag_sql.config import settings
from hybrid_rag_sql.ingestion.doc_loader import Chunk, SUPPORTED_DOC_EXTS, load_document, load_documents_from_dir
from hybrid_rag_sql.ingestion.table_loader import SUPPORTED_TABLE_EXTS, list_tables, load_table_file, load_tables_from_dir
from hybrid_rag_sql.llm import sanitize_error_text
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex

logger = logging.getLogger(__name__)

ALLOWED_UPLOAD_EXTS: Set[str] = set(SUPPORTED_DOC_EXTS | SUPPORTED_TABLE_EXTS)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

_HTML_IMG_RE = re.compile(r"<img\b[^>]*(?:>|$)", re.IGNORECASE)
_REF_DEF_RE = re.compile(r"^([ \t]{0,3})\[([^\]]+)\]:[ \t]*(.*)$")
_EXTERNAL_REF_DEST_RE = re.compile(r"^\s*<?(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)


def resolve_demo_data_dirs(project_root: Optional[Path] = None) -> Tuple[Path, Path]:
    """Resolve demo_data/docs and demo_data/tables relative to the project root, independent of CWD."""
    if project_root is not None:
        base = Path(project_root) / "demo_data"
    else:
        candidate = PROJECT_ROOT / "demo_data"
        base = candidate if candidate.exists() else (Path.cwd() / "demo_data")
    return base / "docs", base / "tables"


def _consume_balanced_parens(text: str, start: int) -> int:
    """Return index immediately after the matching ')' starting at '(' (respects <...> and nested parens)."""
    n = len(text)
    i = start + 1
    depth = 1
    in_angle = False
    while i < n and depth > 0:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if in_angle:
            if ch == ">":
                in_angle = False
        else:
            if ch == "<":
                in_angle = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
        i += 1
    return i if depth == 0 else -1


_MAX_SANITIZE_PASSES = 5
_RAW_IMG_MARKER_RE = re.compile(r"!\[|<img\b", re.IGNORECASE)


def _image_placeholder(alt: str, *, strip_markers: bool = False) -> str:
    clean_alt = alt.strip()
    if strip_markers:
        clean_alt = _RAW_IMG_MARKER_RE.sub("", clean_alt).strip()
    return f"[external image removed: {clean_alt}]" if clean_alt else "[external image removed]"


def _sanitize_markdown_once(text: str, *, strip_markers: bool = False) -> str:
    cleaned = _HTML_IMG_RE.sub("[external image removed]", text)

    out: list[str] = []
    removed_refs: set[str] = set()
    n = len(cleaned)
    i = 0
    while i < n:
        if cleaned[i] == "!" and i + 1 < n and cleaned[i + 1] == "[":
            # Parse alt text allowing nested brackets like ![alt [1]](url).
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                ch = cleaned[j]
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                j += 1
            if depth == 0:
                alt = cleaned[i + 2 : j - 1]
                # Case 1: Inline image ![alt](...)
                if j < n and cleaned[j] == "(":
                    end_paren = _consume_balanced_parens(cleaned, j)
                    if end_paren != -1:
                        out.append(_image_placeholder(alt, strip_markers=strip_markers))
                        i = end_paren
                        continue
                # Case 2: Full or collapsed reference image ![alt][ref] / ![alt][]
                if j < n and cleaned[j] == "[":
                    end_ref = cleaned.find("]", j + 1)
                    if end_ref != -1:
                        ref_label = cleaned[j + 1 : end_ref].strip() or alt.strip()
                        if ref_label:
                            removed_refs.add(ref_label.lower())
                        out.append(_image_placeholder(alt, strip_markers=strip_markers))
                        i = end_ref + 1
                        continue
                # Case 3: Shortcut reference image ![ref]
                if alt.strip():
                    removed_refs.add(alt.strip().lower())
                out.append(_image_placeholder(alt, strip_markers=strip_markers))
                i = j
                continue
        out.append(cleaned[i])
        i += 1

    result = "".join(out)
    # Remove reference definitions belonging to neutralized image labels or suspicious data/protocol-relative URIs.
    if removed_refs or _EXTERNAL_REF_DEST_RE.search(result):
        kept_lines: list[str] = []
        for line in result.splitlines(keepends=True):
            m = _REF_DEF_RE.match(line.rstrip("\r\n"))
            if m:
                label = m.group(2).strip().lower()
                dest = m.group(3)
                if label in removed_refs or re.match(r"^\s*<?(?:data:|//)", dest, re.IGNORECASE):
                    continue
            kept_lines.append(line)
        result = "".join(kept_lines)
    return result


def sanitize_markdown(text: str) -> str:
    """Neutralize all Markdown image forms (including nested) and HTML <img> tags via bounded fixed-point loop."""
    if not text:
        return ""
    current = text
    for pass_idx in range(_MAX_SANITIZE_PASSES):
        updated = _sanitize_markdown_once(current, strip_markers=(pass_idx == _MAX_SANITIZE_PASSES - 1))
        if updated == current:
            break
        current = updated
    while _RAW_IMG_MARKER_RE.search(current):
        current = _sanitize_markdown_once(_RAW_IMG_MARKER_RE.sub("", current, count=1), strip_markers=True)
    return current


def _sanitize_ui_error(exc: Exception, fallback: str, *, expose_value_error: bool = False) -> str:
    """Return a user-safe error string with secrets and host paths stripped."""
    if expose_value_error and isinstance(exc, ValueError):
        cleaned = sanitize_error_text(str(exc)).strip()
        return cleaned or fallback
    logger.warning("UI operation failed: %s", sanitize_error_text(str(exc)))
    return fallback


def _render_message(msg: Mapping[str, Any], st_module: Any = None) -> None:
    """Render a chat message (history or freshly submitted turn) with citations and SQL details."""
    if st_module is None:
        import streamlit as st_module

    content = str(msg.get("content", ""))
    if msg.get("role") == "assistant":
        st_module.markdown(sanitize_markdown(content))
    else:
        st_module.markdown(content)

    if msg.get("route"):
        st_module.caption(f"Route: `{msg['route'].upper()}` | Abstained: `{msg.get('abstained', False)}`")
    if msg.get("citations"):
        with st_module.expander(f"Citations ({len(msg['citations'])})"):
            for idx, c in enumerate(msg["citations"], start=1):
                filename = sanitize_markdown(str(c.get("filename", "unknown")))
                raw_loc = f"p.{c['page']}" if c.get("page") else (c.get("section") or "body")
                loc = sanitize_markdown(str(raw_loc))
                score = c.get("rerank_score", c.get("score"))
                st_module.markdown(f"**[{idx}] {filename}** ({loc}) — score: `{score}`")
                st_module.text(str(c.get("text", "")))
    sql_result = msg.get("sql_result")
    if sql_result:
        if sql_result.get("error"):
            if msg.get("citations"):
                st_module.warning("Tabular lookup failed; answer is based on indexed documents only.")
            else:
                st_module.warning("Tabular lookup failed.")
        if sql_result.get("sql"):
            with st_module.expander("SQL Query & Result"):
                st_module.code(sql_result["sql"], language="sql")
                if sql_result.get("truncated"):
                    row_count = sql_result.get("row_count", len(sql_result.get("rows", [])))
                    st_module.caption(
                        f"Truncated: showing first {row_count} rows; ask for an aggregate or narrower filter."
                    )
                cols = sql_result.get("columns")
                rows = sql_result.get("rows")
                if rows and cols:
                    st_module.dataframe(pd.DataFrame(rows, columns=cols))
                elif not sql_result.get("error"):
                    st_module.caption("(0 rows returned)")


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

    st.set_page_config(page_title="Hybrid RAG SQL Assistant", layout="wide")
    st.title("Hybrid RAG SQL Assistant")
    st.caption("Hybrid document search (Dense + BM25 + RRF + Cross-Encoder) + read-only SQLite for tabular data.")

    @st.cache_resource
    def get_assistant() -> HybridRagSqlAssistant:
        return HybridRagSqlAssistant(doc_index=HybridDocIndex())

    assistant = get_assistant()
    session_access = AccessContext.default()

    with st.sidebar:
        st.header("Knowledge Base")
        if st.button("Load demo_data/", use_container_width=True):
            try:
                demo_docs_dir, demo_tables_dir = resolve_demo_data_dirs()
                chunks = load_documents_from_dir(demo_docs_dir, max_chars=settings.chunk_max_chars)
                assistant.doc_index.index_chunks(chunks)
                load_tables_from_dir(demo_tables_dir, settings.tables_db_path)
                st.success("Loaded demo documents and SQL tables.")
            except Exception as exc:
                st.error(_sanitize_ui_error(exc, "Failed to load demo data. Check server logs for details."))

        upload_types = sorted(ext.lstrip(".") for ext in ALLOWED_UPLOAD_EXTS)
        uploaded = st.file_uploader("Upload docs or tables", type=upload_types)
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
            except Exception as exc:
                st.error(
                    _sanitize_ui_error(
                        exc,
                        "Failed to index uploaded file. Check server logs for details.",
                        expose_value_error=True,
                    )
                )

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
            _render_message(msg, st_module=st)

    prompt = st.chat_input("Ask about contracts, policies, invoices, or inventory...")
    if prompt:
        user_msg = {"role": "user", "content": prompt}
        st.session_state.messages.append(user_msg)
        with st.chat_message("user"):
            _render_message(user_msg, st_module=st)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching..."):
                    res = assistant.ask(prompt, mode=mode, access=session_access)
                assistant_msg = {
                    "role": "assistant",
                    "content": res.answer,
                    "route": res.route,
                    "abstained": res.abstained,
                    "citations": res.citations,
                    "sql_result": res.sql_result,
                }
                _render_message(assistant_msg, st_module=st)
                st.session_state.messages.append(assistant_msg)
            except Exception as exc:
                st.error(_sanitize_ui_error(exc, "Unable to answer right now. Check server logs for details."))


if __name__ == "__main__":
    render_app()
