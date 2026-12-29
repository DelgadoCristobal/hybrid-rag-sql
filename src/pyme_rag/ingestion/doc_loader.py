"""Section- and page-aware document loader for Markdown, TXT, PDF, and DOCX."""
from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Optional

SUPPORTED_DOC_EXTS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """Single indexed text chunk with source provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    section: str
    page: Optional[int]
    chunk_index: int
    text: str


def _pack_sentences(sentences: List[str], max_chars: int) -> List[str]:
    packed: List[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{cur} {sent}".strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                packed.append(cur)
            if len(sent) <= max_chars:
                cur = sent
            else:
                packed.extend(sent[i : i + max_chars] for i in range(0, len(sent), max_chars))
                cur = ""
    if cur:
        packed.append(cur)
    return packed


def chunk_markdown_sections(
    text: str,
    *,
    doc_id: str,
    filename: str,
    max_chars: int = 500,
    page: Optional[int] = None,
    start_index: int = 0,
) -> List[Chunk]:
    """Split text into section-aware chunks keeping markdown headings attached for context."""
    sections = re.split(r"(?m)(?=^#{1,4}\s+)", text or "")
    chunks: List[Chunk] = []
    idx = start_index

    for raw_sec in sections:
        sec = raw_sec.strip()
        if not sec:
            continue
        header_match = re.match(r"^(#{1,4}\s+[^\n]+)", sec)
        header = header_match.group(1).strip() if header_match else ""
        body = sec[len(header) :].strip() if header else sec

        if not body:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        units: List[str] = []
        for p in paragraphs:
            if len(p) <= max_chars:
                units.append(p)
            else:
                units.extend(_pack_sentences(_SENTENCE_SPLIT_RE.split(p), max_chars))

        # Greedily merge short neighboring units inside the same section.
        merged: List[str] = []
        buf = ""
        for u in units:
            cand = f"{buf}\n\n{u}".strip() if buf else u
            if len(cand) <= max_chars:
                buf = cand
            else:
                if buf:
                    merged.append(buf)
                buf = u
        if buf:
            merged.append(buf)

        for piece in merged:
            content = f"{header}\n{piece}".strip() if header else piece
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk_{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    section=header.lstrip("# ").strip(),
                    page=page,
                    chunk_index=idx,
                    text=content,
                )
            )
            idx += 1

    return chunks


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS directory junction."""
    is_junction_fn = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(callable(is_junction_fn) and is_junction_fn())


def _has_symlink_component(path: Path, root: Path) -> bool:
    """Return True if path or any parent strictly beneath root is a symlink or NTFS junction."""
    cur = path
    while cur != root and cur.parent != cur:
        if _is_link_or_junction(cur):
            return True
        cur = cur.parent
    return False


def load_document(
    path: Path,
    max_chars: int = 500,
    *,
    doc_id: Optional[str] = None,
    display_name: Optional[str] = None,
) -> List[Chunk]:
    """Parse a single .md, .txt, .pdf, or .docx file into provenance-tagged chunks."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    effective_filename = display_name if display_name is not None else file_path.name
    effective_doc_id = doc_id if doc_id is not None else effective_filename

    if suffix in {".md", ".markdown", ".txt"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return chunk_markdown_sections(
            text, doc_id=effective_doc_id, filename=effective_filename, max_chars=max_chars
        )

    if suffix == ".pdf":
        import fitz

        chunks: List[Chunk] = []
        with fitz.open(file_path) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                page_text = (page.get_text("text") or "").strip()
                if not page_text:
                    continue
                chunks.extend(
                    chunk_markdown_sections(
                        page_text,
                        doc_id=effective_doc_id,
                        filename=effective_filename,
                        max_chars=max_chars,
                        page=page_num,
                        start_index=len(chunks),
                    )
                )
        return chunks

    if suffix == ".docx":
        import docx

        document = docx.Document(file_path)
        lines: List[str] = []
        for p in document.paragraphs:
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name if p.style else "").lower()
            if "heading 1" in style:
                lines.append(f"# {txt}")
            elif "heading 2" in style:
                lines.append(f"## {txt}")
            elif "heading 3" in style:
                lines.append(f"### {txt}")
            else:
                lines.append(txt)
        return chunk_markdown_sections(
            "\n\n".join(lines),
            doc_id=effective_doc_id,
            filename=effective_filename,
            max_chars=max_chars,
        )

    raise ValueError(f"Unsupported document extension '{suffix}' for {file_path.name}")


def load_documents_from_dir(directory: Path, max_chars: int = 500) -> List[Chunk]:
    """Recursively load all supported documents in deterministic sorted order, skipping symlinks and junctions."""
    base = Path(directory)
    if not base.exists():
        return []
    resolved_base = base.resolve()
    candidates = sorted(
        (
            path
            for path in base.rglob("*")
            if not _has_symlink_component(path, base)
            and path.is_file()
            and path.resolve().is_relative_to(resolved_base)
            and path.suffix.lower() in SUPPORTED_DOC_EXTS
        ),
        key=lambda p: p.relative_to(base).as_posix(),
    )
    all_chunks: List[Chunk] = []
    for path in candidates:
        rel_id = path.relative_to(base).as_posix()
        all_chunks.extend(load_document(path, max_chars=max_chars, doc_id=rel_id, display_name=rel_id))
    return all_chunks
