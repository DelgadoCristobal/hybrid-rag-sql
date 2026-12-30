"""Section- and page-aware document loader for Markdown, TXT, PDF, and DOCX with ACL metadata."""
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pyme_rag.access import validate_date_window, validate_iso_date
from pyme_rag.config import settings
from pyme_rag.ingestion.guards import _validate_file_guards

logger = logging.getLogger(__name__)

SUPPORTED_DOC_EXTS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_ACL_MANIFEST_FILENAME = "acl_manifest.json"
_KNOWN_FRONTMATTER_KEYS = frozenset({"tenant_id", "department", "acl_roles", "effective_from", "expires_at"})


def _require_non_empty_tenant(value: Any) -> str:
    cleaned = str(value if value is not None else "").strip()
    if not cleaned:
        raise ValueError("tenant_id must be a non-empty string.")
    return cleaned


@dataclass(frozen=True)
class Chunk:
    """Single indexed text chunk with source provenance and access-control metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    section: str
    page: Optional[int]
    chunk_index: int
    text: str
    source_path: str = ""
    tenant_id: str = "default"
    department: str = "general"
    acl_roles: Tuple[str, ...] = ("public",)
    effective_from: Optional[str] = None
    expires_at: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenant_id", _require_non_empty_tenant(self.tenant_id))
        eff_from, eff_exp = validate_date_window(self.effective_from, self.expires_at)
        object.__setattr__(self, "effective_from", eff_from)
        object.__setattr__(self, "expires_at", eff_exp)


DocChunk = Chunk


def _strip_quotes(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1].strip()
    return val


def _normalize_roles(raw_roles: Any) -> Tuple[str, ...]:
    if raw_roles is None:
        return ("public",)
    if isinstance(raw_roles, str):
        parts = [p.strip().lower() for p in raw_roles.split(",") if p.strip()]
        return tuple(dict.fromkeys(parts))
    if isinstance(raw_roles, Iterable):
        parts = [str(p).strip().lower() for p in raw_roles if str(p).strip()]
        return tuple(dict.fromkeys(parts))
    raise ValueError(f"Unsupported acl_roles format: {raw_roles!r}")


def parse_markdown_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse lightweight YAML-subset frontmatter from Markdown and return (metadata, body)."""
    if not text:
        return {}, ""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    raw_block = match.group(1)
    body = text[match.end() :]
    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None

    for raw_line in raw_block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-") and current_list_key is not None:
            item = _strip_quotes(line[1:].strip())
            if item:
                meta.setdefault(current_list_key, []).append(item)
            continue

        current_list_key = None
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        norm_key = key.strip().lower()
        if norm_key not in _KNOWN_FRONTMATTER_KEYS:
            continue
        val = raw_val.strip()

        if norm_key == "acl_roles":
            if not val:
                meta["acl_roles"] = []
                current_list_key = "acl_roles"
            elif val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                items = [_strip_quotes(p) for p in inner.split(",") if _strip_quotes(p)]
                meta["acl_roles"] = items
            else:
                items = [_strip_quotes(p) for p in val.split(",") if _strip_quotes(p)]
                meta["acl_roles"] = items
        else:
            cleaned = _strip_quotes(val)
            if cleaned.lower() in {"null", "none", "~", ""}:
                meta[norm_key] = None
            else:
                meta[norm_key] = cleaned

    if "effective_from" in meta or "expires_at" in meta:
        eff_from, eff_exp = validate_date_window(meta.get("effective_from"), meta.get("expires_at"))
        if "effective_from" in meta:
            meta["effective_from"] = eff_from
        if "expires_at" in meta:
            meta["expires_at"] = eff_exp
    if "acl_roles" in meta:
        meta["acl_roles"] = _normalize_roles(meta["acl_roles"])
    if "tenant_id" in meta and meta["tenant_id"] is not None:
        meta["tenant_id"] = _require_non_empty_tenant(meta["tenant_id"])
    if "department" in meta and meta["department"] is not None:
        meta["department"] = str(meta["department"]).strip().lower() or "general"

    return meta, body


def _load_acl_manifest(directory: Path) -> Dict[str, Dict[str, Any]]:
    manifest_path = Path(directory) / _ACL_MANIFEST_FILENAME
    if not manifest_path.exists() or manifest_path.is_symlink():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{_ACL_MANIFEST_FILENAME} must contain a JSON object.")
    parsed: Dict[str, Dict[str, Any]] = {}
    for key, val in raw.items():
        if not isinstance(val, dict):
            raise ValueError(f"Manifest entry {key!r} must be a JSON object.")
        norm_key = str(key).replace("\\", "/").strip()
        entry: Dict[str, Any] = {}
        if "tenant_id" in val and val["tenant_id"] is not None:
            entry["tenant_id"] = _require_non_empty_tenant(val["tenant_id"])
        if "department" in val and val["department"] is not None:
            entry["department"] = str(val["department"]).strip().lower() or "general"
        if "acl_roles" in val:
            entry["acl_roles"] = _normalize_roles(val["acl_roles"])
        if "effective_from" in val or "expires_at" in val:
            eff_from, eff_exp = validate_date_window(val.get("effective_from"), val.get("expires_at"))
            if "effective_from" in val:
                entry["effective_from"] = eff_from
            if "expires_at" in val:
                entry["expires_at"] = eff_exp
        parsed[norm_key] = entry
    return parsed


def _resolve_manifest_meta(rel_posix: str, manifest: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not manifest:
        return {}
    merged: Dict[str, Any] = {}
    if "_default" in manifest:
        merged.update(manifest["_default"])

    # Match folder prefixes from shallowest to deepest (e.g. "hr/", "hr/payroll/").
    folder_matches = [
        (prefix, entry)
        for prefix, entry in manifest.items()
        if prefix.endswith("/") and rel_posix.startswith(prefix)
    ]
    for _prefix, entry in sorted(folder_matches, key=lambda kv: len(kv[0])):
        merged.update(entry)

    if rel_posix in manifest:
        merged.update(manifest[rel_posix])
    return merged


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
    source_path: str = "",
    tenant_id: str = "default",
    department: str = "general",
    acl_roles: Sequence[str] = ("public",),
    effective_from: Optional[str] = None,
    expires_at: Optional[str] = None,
) -> List[Chunk]:
    """Split text into section-aware chunks keeping markdown headings attached for context."""
    sections = re.split(r"(?m)(?=^#{1,4}\s+)", text or "")
    chunks: List[Chunk] = []
    idx = start_index
    eff_source = source_path or filename
    eff_tenant = _require_non_empty_tenant(tenant_id)
    eff_dept = str(department or "general").strip().lower() or "general"
    eff_roles = _normalize_roles(acl_roles)
    eff_from, eff_exp = validate_date_window(effective_from, expires_at)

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
                    source_path=eff_source,
                    tenant_id=eff_tenant,
                    department=eff_dept,
                    acl_roles=eff_roles,
                    effective_from=eff_from,
                    expires_at=eff_exp,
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


@dataclass(frozen=True)
class DiscoveredDocument:
    """File candidate with resolved ACL metadata and content SHA-256 for incremental ingestion."""

    path: Path
    doc_id: str
    display_name: str
    tenant_id: str
    department: str
    acl_roles: Tuple[str, ...]
    effective_from: Optional[str]
    expires_at: Optional[str]
    content_sha256: str
    default_metadata: Dict[str, Any]
    manifest_metadata: Dict[str, Any]


def _sha256_file_bytes(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(65_536)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def resolve_document_metadata_and_hash(
    path: Path,
    *,
    tenant_id: Optional[str] = None,
    department: Optional[str] = None,
    acl_roles: Optional[Sequence[str]] = None,
    effective_from: Optional[str] = None,
    expires_at: Optional[str] = None,
    default_metadata: Optional[Dict[str, Any]] = None,
    manifest_metadata: Optional[Dict[str, Any]] = None,
    allow_frontmatter_acl: bool = False,
) -> Tuple[Dict[str, Any], str]:
    """Resolve effective ACL metadata and content SHA-256 without invoking heavy binary parsers."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOC_EXTS:
        raise ValueError(f"Unsupported document extension '{suffix}' for {file_path.name}")

    _validate_file_guards(file_path)

    meta: Dict[str, Any] = {
        "tenant_id": "default",
        "department": "general",
        "acl_roles": ("public",),
        "effective_from": None,
        "expires_at": None,
    }
    if default_metadata:
        meta.update(default_metadata)

    if suffix in {".md", ".markdown"}:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        fm_match = _FRONTMATTER_RE.match(raw_text)
        if fm_match:
            if allow_frontmatter_acl:
                fm_meta, body = parse_markdown_frontmatter(raw_text)
                meta.update(fm_meta)
            else:
                body = raw_text[fm_match.end() :]
        else:
            body = raw_text
        content_sha256 = hashlib.sha256(body.encode("utf-8")).hexdigest()
    else:
        content_sha256 = _sha256_file_bytes(file_path)

    if manifest_metadata:
        meta.update(manifest_metadata)
    if tenant_id is not None:
        meta["tenant_id"] = _require_non_empty_tenant(tenant_id)
    if department is not None:
        meta["department"] = str(department).strip().lower() or "general"
    if acl_roles is not None:
        meta["acl_roles"] = _normalize_roles(acl_roles)
    if effective_from is not None:
        meta["effective_from"] = validate_iso_date(effective_from, field_name="effective_from")
    if expires_at is not None:
        meta["expires_at"] = validate_iso_date(expires_at, field_name="expires_at")

    eff_from, eff_exp = validate_date_window(meta["effective_from"], meta["expires_at"])
    meta["effective_from"] = eff_from
    meta["expires_at"] = eff_exp
    meta["tenant_id"] = _require_non_empty_tenant(meta["tenant_id"])
    meta["department"] = str(meta["department"] or "general").strip().lower() or "general"
    meta["acl_roles"] = tuple(sorted(_normalize_roles(meta["acl_roles"])))
    return meta, content_sha256


def discover_documents_in_dir(
    directory: Path,
    *,
    tenant_id: Optional[str] = None,
    department: Optional[str] = None,
    acl_roles: Optional[Sequence[str]] = None,
    effective_from: Optional[str] = None,
    expires_at: Optional[str] = None,
    infer_department_from_folders: bool = False,
    allow_frontmatter_acl: bool = False,
) -> List[DiscoveredDocument]:
    """Discover supported documents in deterministic sorted order with resolved ACLs and SHA-256."""
    base = Path(directory)
    if not base.exists():
        return []
    resolved_base = base.resolve()
    manifest = _load_acl_manifest(base)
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
    discovered: List[DiscoveredDocument] = []
    for path in candidates:
        rel_path = path.relative_to(base)
        rel_id = rel_path.as_posix()

        folder_defaults: Dict[str, Any] = {}
        if infer_department_from_folders and len(rel_path.parts) > 1:
            inferred_dept = rel_path.parts[0].strip().lower()
            if inferred_dept:
                folder_defaults["department"] = inferred_dept
                folder_defaults["acl_roles"] = (inferred_dept,)

        manifest_meta = _resolve_manifest_meta(rel_id, manifest)
        meta, content_sha256 = resolve_document_metadata_and_hash(
            path,
            tenant_id=tenant_id,
            department=department,
            acl_roles=acl_roles,
            effective_from=effective_from,
            expires_at=expires_at,
            default_metadata=folder_defaults,
            manifest_metadata=manifest_meta,
            allow_frontmatter_acl=allow_frontmatter_acl,
        )
        discovered.append(
            DiscoveredDocument(
                path=path,
                doc_id=rel_id,
                display_name=rel_id,
                tenant_id=meta["tenant_id"],
                department=meta["department"],
                acl_roles=meta["acl_roles"],
                effective_from=meta["effective_from"],
                expires_at=meta["expires_at"],
                content_sha256=content_sha256,
                default_metadata=folder_defaults,
                manifest_metadata=manifest_meta,
            )
        )
    return discovered


def _docx_table_to_markdown(table: Any) -> str:
    """Render a python-docx Table into a clean Markdown pipe table."""
    rows: List[List[str]] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    padded = [r + [""] * (num_cols - len(r)) for r in rows]
    header_line = "| " + " | ".join(padded[0]) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(num_cols)) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header_line, sep_line, *body_lines])


def _extract_docx_markdown(file_path: Path) -> str:
    """Extract paragraphs and tables in exact document order from a .docx body."""
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph as DocxParagraph

    document = docx.Document(file_path)
    blocks: List[str] = []
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = DocxParagraph(child, document)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name if p.style else "").lower()
            if "heading 1" in style:
                blocks.append(f"# {txt}")
            elif "heading 2" in style:
                blocks.append(f"## {txt}")
            elif "heading 3" in style:
                blocks.append(f"### {txt}")
            elif "heading 4" in style:
                blocks.append(f"#### {txt}")
            else:
                blocks.append(txt)
        elif isinstance(child, CT_Tbl):
            md_table = _docx_table_to_markdown(DocxTable(child, document))
            if md_table:
                blocks.append(md_table)
    return "\n\n".join(blocks)


def load_document(
    path: Path,
    max_chars: int = 500,
    *,
    doc_id: Optional[str] = None,
    display_name: Optional[str] = None,
    tenant_id: Optional[str] = None,
    department: Optional[str] = None,
    acl_roles: Optional[Sequence[str]] = None,
    effective_from: Optional[str] = None,
    expires_at: Optional[str] = None,
    default_metadata: Optional[Dict[str, Any]] = None,
    manifest_metadata: Optional[Dict[str, Any]] = None,
    allow_frontmatter_acl: bool = False,
    warnings: Optional[List[str]] = None,
) -> List[Chunk]:
    """Parse a single .md, .txt, .pdf, or .docx file into provenance- and ACL-tagged chunks.

    Metadata precedence (lowest to highest):
    built-in defaults < default_metadata (e.g. folder inference) < trusted frontmatter
    (only when allow_frontmatter_acl=True) < manifest_metadata (acl_manifest.json) < explicit kwargs.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOC_EXTS:
        raise ValueError(f"Unsupported document extension '{suffix}' for {file_path.name}")

    _validate_file_guards(file_path)
    effective_filename = display_name if display_name is not None else file_path.name
    effective_doc_id = doc_id if doc_id is not None else effective_filename
    source_path = effective_filename

    meta: Dict[str, Any] = {
        "tenant_id": "default",
        "department": "general",
        "acl_roles": ("public",),
        "effective_from": None,
        "expires_at": None,
    }
    if default_metadata:
        meta.update(default_metadata)

    def _finalize_meta(target: Dict[str, Any]) -> None:
        if manifest_metadata:
            target.update(manifest_metadata)
        if tenant_id is not None:
            target["tenant_id"] = _require_non_empty_tenant(tenant_id)
        if department is not None:
            target["department"] = str(department).strip().lower() or "general"
        if acl_roles is not None:
            target["acl_roles"] = _normalize_roles(acl_roles)
        if effective_from is not None:
            target["effective_from"] = validate_iso_date(effective_from, field_name="effective_from")
        if expires_at is not None:
            target["expires_at"] = validate_iso_date(expires_at, field_name="expires_at")
        eff_from, eff_exp = validate_date_window(target["effective_from"], target["expires_at"])
        target["effective_from"] = eff_from
        target["expires_at"] = eff_exp

    if suffix in {".md", ".markdown", ".txt"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if suffix in {".md", ".markdown"}:
            fm_match = _FRONTMATTER_RE.match(text)
            if fm_match:
                if allow_frontmatter_acl:
                    fm_meta, text = parse_markdown_frontmatter(text)
                    meta.update(fm_meta)
                else:
                    # Strip untrusted frontmatter from body text without adopting any ACL metadata.
                    text = text[fm_match.end() :]
        _finalize_meta(meta)
        return chunk_markdown_sections(
            text,
            doc_id=effective_doc_id,
            filename=effective_filename,
            max_chars=max_chars,
            source_path=source_path,
            tenant_id=meta["tenant_id"],
            department=meta["department"],
            acl_roles=meta["acl_roles"],
            effective_from=meta["effective_from"],
            expires_at=meta["expires_at"],
        )

    _finalize_meta(meta)

    if suffix == ".pdf":
        import fitz

        chunks: List[Chunk] = []
        max_pages = int(settings.max_pdf_pages)
        with fitz.open(file_path) as pdf:
            page_count = len(pdf)
            if page_count > max_pages:
                raise ValueError(
                    f"PDF '{effective_filename}' has {page_count} pages, exceeding max_pdf_pages ({max_pages})."
                )
            non_empty_pages = 0
            for page_num, page in enumerate(pdf, start=1):
                page_text = (page.get_text("text") or "").strip()
                if not page_text:
                    continue
                non_empty_pages += 1
                chunks.extend(
                    chunk_markdown_sections(
                        page_text,
                        doc_id=effective_doc_id,
                        filename=effective_filename,
                        max_chars=max_chars,
                        page=page_num,
                        start_index=len(chunks),
                        source_path=source_path,
                        tenant_id=meta["tenant_id"],
                        department=meta["department"],
                        acl_roles=meta["acl_roles"],
                        effective_from=meta["effective_from"],
                        expires_at=meta["expires_at"],
                    )
                )
            if page_count > 0 and non_empty_pages == 0:
                warn_msg = (
                    f"Scanned or image-only PDF detected (0 extractable text across {page_count} page(s)): "
                    f"'{effective_filename}'. OCR is required to index its contents."
                )
                logger.warning(warn_msg)
                if warnings is not None:
                    warnings.append(warn_msg)
        return chunks

    if suffix == ".docx":
        docx_markdown = _extract_docx_markdown(file_path)
        return chunk_markdown_sections(
            docx_markdown,
            doc_id=effective_doc_id,
            filename=effective_filename,
            max_chars=max_chars,
            source_path=source_path,
            tenant_id=meta["tenant_id"],
            department=meta["department"],
            acl_roles=meta["acl_roles"],
            effective_from=meta["effective_from"],
            expires_at=meta["expires_at"],
        )

    raise ValueError(f"Unsupported document extension '{suffix}' for {file_path.name}")


def load_documents_from_dir(
    directory: Path,
    max_chars: int = 500,
    *,
    tenant_id: Optional[str] = None,
    department: Optional[str] = None,
    acl_roles: Optional[Sequence[str]] = None,
    effective_from: Optional[str] = None,
    expires_at: Optional[str] = None,
    infer_department_from_folders: bool = False,
    allow_frontmatter_acl: bool = False,
    warnings: Optional[List[str]] = None,
) -> List[Chunk]:
    """Recursively load all supported documents in deterministic sorted order, skipping symlinks and junctions."""
    base = Path(directory)
    if not base.exists():
        return []
    resolved_base = base.resolve()
    manifest = _load_acl_manifest(base)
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
        rel_path = path.relative_to(base)
        rel_id = rel_path.as_posix()

        folder_defaults: Dict[str, Any] = {}
        if infer_department_from_folders and len(rel_path.parts) > 1:
            inferred_dept = rel_path.parts[0].strip().lower()
            if inferred_dept:
                folder_defaults["department"] = inferred_dept
                folder_defaults["acl_roles"] = (inferred_dept,)

        manifest_meta = _resolve_manifest_meta(rel_id, manifest)

        all_chunks.extend(
            load_document(
                path,
                max_chars=max_chars,
                doc_id=rel_id,
                display_name=rel_id,
                tenant_id=tenant_id,
                department=department,
                acl_roles=acl_roles,
                effective_from=effective_from,
                expires_at=expires_at,
                default_metadata=folder_defaults,
                manifest_metadata=manifest_meta,
                allow_frontmatter_acl=allow_frontmatter_acl,
                warnings=warnings,
            )
        )
    return all_chunks
