"""Section- and page-aware document loader for Markdown, TXT, PDF, and DOCX with ACL metadata."""
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from hybrid_rag_sql.access import validate_date_window, validate_iso_date
from hybrid_rag_sql.config import settings
from hybrid_rag_sql.ingestion.guards import _validate_file_guards

logger = logging.getLogger(__name__)

SUPPORTED_DOC_EXTS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?]+)(\s+)")
_MULTI_DOT_ABBREV_RE = re.compile(
    r"(?:^|[^A-Za-zÀ-ÿ])(?:s\.l\.(?:u\.)?|s\.a\.(?:u\.)?|e\.g\.|i\.e\.|p\.\s*ej\.|u\.s\.|u\.k\.)$",
    re.IGNORECASE,
)
_SINGLE_ABBREV_RE = re.compile(
    r"(?:^|[^A-Za-zÀ-ÿ])(?:art|inc|ltd|dr|sr|sra|núm|num|ej|prof|etc|vs|no|vol|fig|cap|pág|pag)\.$",
    re.IGNORECASE,
)
_P_EJ_PREFIX_RE = re.compile(r"(?:^|[^A-Za-zÀ-ÿ])p\.$", re.IGNORECASE)
_EJ_AFTER_RE = re.compile(r"^ej\.", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`\r\n]*|(~{3,})[^\r\n]*)$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_YAML_MAPPING_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*[ \t]*:(?:[ \t].*)?$")
_MD_SUBHEADING_RE = re.compile(r"^#{2,6}\s+")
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


def _is_yaml_frontmatter_block(raw_block: str) -> bool:
    """Return True only when a leading ---...--- block is valid YAML frontmatter, not prose or headings."""
    has_mapping = False
    in_mapping = False
    for raw_line in raw_block.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if _MD_SUBHEADING_RE.match(stripped):
                return False
            continue
        is_indented = raw_line[0] in (" ", "\t")
        if is_indented:
            if not in_mapping:
                return False
            continue
        if stripped == "-" or stripped.startswith("- "):
            if not in_mapping:
                return False
            continue
        if _YAML_MAPPING_LINE_RE.match(raw_line):
            has_mapping = True
            in_mapping = True
            continue
        return False
    return has_mapping


def parse_markdown_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse lightweight YAML-subset frontmatter from Markdown and return (metadata, body)."""
    if not text:
        return {}, ""
    match = _FRONTMATTER_RE.match(text)
    if not match or not _is_yaml_frontmatter_block(match.group(1)):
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


def split_sentences(text: str) -> List[str]:
    """Abbreviation- and decimal-safe sentence splitter for Spanish and English prose."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    sentences: List[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(cleaned):
        punct = match.group(1)
        end_punct = match.end(1)
        next_start = match.end(2)

        if punct == ".":
            prefix = cleaned[start:end_punct]
            after = cleaned[next_start:]
            if _MULTI_DOT_ABBREV_RE.search(prefix):
                continue
            if _P_EJ_PREFIX_RE.search(prefix) and _EJ_AFTER_RE.match(after):
                continue
            if _SINGLE_ABBREV_RE.search(prefix):
                continue

        piece = cleaned[start:end_punct].strip()
        if piece:
            sentences.append(piece)
        start = next_start

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _split_word_boundary(text: str, max_len: int) -> List[str]:
    """Split oversized text on word boundaries, hard-slicing only when a single token exceeds `max_len`."""
    limit = max(1, int(max_len))
    parts: List[str] = []
    remaining = (text or "").strip()
    while remaining:
        if len(remaining) <= limit:
            parts.append(remaining)
            break
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= 0:
            ws_positions = [m.start() for m in re.finditer(r"\s", remaining[: limit + 1])]
            cut = ws_positions[-1] if ws_positions else -1
        if cut > 0:
            head = remaining[:cut].rstrip()
            if head:
                parts.append(head)
            remaining = remaining[cut:].lstrip()
        else:
            parts.append(remaining[:limit])
            remaining = remaining[limit:].lstrip()
    return parts


def _tail_word_boundary(text: str, max_len: int) -> str:
    """Return a suffix of `text` up to `max_len` characters starting on a word boundary."""
    limit = max(0, int(max_len))
    if limit <= 0 or not text:
        return ""
    if len(text) <= limit:
        return text
    window = text[-limit:]
    # If the cut landed mid-word (character immediately before window is non-whitespace), advance to next space.
    if text[len(text) - limit - 1 : len(text) - limit].strip():
        first_ws = re.search(r"\s+", window)
        if first_ws is None:
            return ""
        return window[first_ws.end() :].strip()
    return window.strip()


def _split_paragraphs_preserving_fences(body: str, *, is_markdown: bool) -> List[str]:
    """Split body text into paragraphs on blank lines while keeping fenced code blocks intact."""
    if not is_markdown:
        return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

    paragraphs: List[str] = []
    buf: List[str] = []
    in_fence: Optional[Tuple[str, int]] = None

    for line in body.splitlines():
        if in_fence is None:
            fence_m = _FENCE_OPEN_RE.match(line)
            if fence_m:
                token = fence_m.group(1) or fence_m.group(2)
                in_fence = (token[0], len(token))
                buf.append(line)
                continue
            if not line.strip():
                if buf:
                    joined = "\n".join(buf).strip()
                    if joined:
                        paragraphs.append(joined)
                    buf = []
                continue
            buf.append(line)
        else:
            buf.append(line)
            fchar, flen = in_fence
            if re.match(rf"^ {{0,3}}{re.escape(fchar)}{{{flen},}}\s*$", line):
                in_fence = None

    if buf:
        joined = "\n".join(buf).strip()
        if joined:
            paragraphs.append(joined)
    return paragraphs


def _parse_hierarchical_sections(text: str, *, is_markdown: bool) -> List[Tuple[str, str, int, str]]:
    """Parse text into `(breadcrumb, leaf_section, leaf_level, body)` tuples tracking H1..H4 stack."""
    if not text or not text.strip():
        return []
    if not is_markdown:
        return [("", "", 0, text.strip())]

    sections: List[Tuple[str, str, int, str]] = []
    stack: Dict[int, str] = {}
    cur_leaf = ""
    cur_level = 0
    cur_breadcrumb = ""
    body_lines: List[str] = []
    in_fence: Optional[Tuple[str, int]] = None

    def _flush() -> None:
        nonlocal body_lines
        body = "\n".join(body_lines).strip()
        body_lines = []
        if body:
            sections.append((cur_breadcrumb, cur_leaf, cur_level, body))

    for line in text.splitlines():
        if in_fence is None:
            fence_m = _FENCE_OPEN_RE.match(line)
            if fence_m:
                token = fence_m.group(1) or fence_m.group(2)
                in_fence = (token[0], len(token))
                body_lines.append(line)
                continue

            heading_m = _HEADING_RE.match(line)
            if heading_m:
                _flush()
                level = len(heading_m.group(1))
                title = heading_m.group(2).strip()
                for existing_lvl in [k for k in stack if k >= level]:
                    del stack[existing_lvl]
                stack[level] = title
                cur_level = level
                cur_leaf = title
                cur_breadcrumb = " > ".join(stack[k] for k in sorted(stack))
                continue

            body_lines.append(line)
        else:
            body_lines.append(line)
            fchar, flen = in_fence
            if re.match(rf"^ {{0,3}}{re.escape(fchar)}{{{flen},}}\s*$", line):
                in_fence = None

    _flush()
    return sections


def _pack_units_with_overlap(
    units: List[Tuple[str, str]],
    body_budget: int,
    overlap_ratio: float,
) -> List[str]:
    """Pack `(unit_text, sep_before)` items into chunks <= `body_budget` with sentence-level overlap."""
    if not units:
        return []
    eff_ratio = max(0.0, min(float(overlap_ratio), 0.49))
    overlap_budget = int(body_budget * eff_ratio)

    pieces: List[str] = []
    idx = 0
    carry_prefix = ""
    n = len(units)

    while idx < n:
        buf = carry_prefix
        start_idx = idx
        chunk_units: List[str] = []

        while idx < n:
            u_text, u_sep = units[idx]
            if not buf:
                cand = u_text
            else:
                sep = u_sep if idx > start_idx else " "
                cand = f"{buf}{sep}{u_text}"
            if len(cand) <= body_budget:
                buf = cand
                chunk_units.append(u_text)
                idx += 1
            else:
                break

        # If carry_prefix prevented even the first new unit from fitting, drop carry_prefix and pack fresh.
        if idx == start_idx:
            buf = ""
            chunk_units = []
            while idx < n:
                u_text, u_sep = units[idx]
                cand = u_text if not buf else f"{buf}{u_sep}{u_text}"
                if len(cand) <= body_budget:
                    buf = cand
                    chunk_units.append(u_text)
                    idx += 1
                else:
                    break
            if idx == start_idx:
                # Defensive guard: single unit already bounded by body_budget, slice if ever exceeded.
                buf = units[idx][0][:body_budget]
                chunk_units = [buf]
                idx += 1

        pieces.append(buf)
        if idx >= n or eff_ratio <= 0.0:
            carry_prefix = ""
            continue

        # Build sentence-level overlap from the trailing units of this chunk.
        next_unit_len = len(units[idx][0])
        max_carry = body_budget - next_unit_len - 1
        if max_carry <= 0:
            carry_prefix = ""
            continue

        selected: List[str] = []
        selected_len = 0
        # Collect trailing complete units fitting within overlap_budget (and max_carry).
        for prev_u in reversed(chunk_units):
            add_len = len(prev_u) if not selected else len(prev_u) + 1
            if selected_len + add_len <= min(overlap_budget, max_carry):
                selected.append(prev_u)
                selected_len += add_len
            else:
                break

        if selected:
            selected.reverse()
            carry_prefix = " ".join(selected)
        else:
            # If the single trailing sentence is slightly larger than overlap_budget, keep it whole
            # as sentence-level overlap when it stays well under half the chunk budget and leaves room.
            last_u = chunk_units[-1]
            if len(chunk_units) > 1 and len(last_u) <= min(max_carry, body_budget // 2):
                carry_prefix = last_u
            else:
                carry_prefix = _tail_word_boundary(last_u, min(overlap_budget, max_carry))

    return pieces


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
    is_markdown: bool = True,
    overlap_ratio: float = 0.12,
) -> List[Chunk]:
    """Split text into hierarchical section-aware chunks strictly <= `max_chars` with sentence overlap."""
    limit = max(1, int(max_chars))
    sections = _parse_hierarchical_sections(text or "", is_markdown=is_markdown)
    chunks: List[Chunk] = []
    idx = start_index
    eff_source = source_path or filename
    eff_tenant = _require_non_empty_tenant(tenant_id)
    eff_dept = str(department or "general").strip().lower() or "general"
    eff_roles = _normalize_roles(acl_roles)
    eff_from, eff_exp = validate_date_window(effective_from, expires_at)

    for breadcrumb, leaf_section, leaf_level, body in sections:
        raw_header = f"{'#' * leaf_level} {breadcrumb}" if breadcrumb else ""
        if raw_header:
            min_body = max(1, min(limit // 2, 20))
            max_hdr = limit - 1 - min_body
            if max_hdr <= 0:
                effective_header = ""
            elif len(raw_header) > max_hdr:
                effective_header = (
                    raw_header[: max(1, max_hdr - 3)].rstrip() + "..."
                    if max_hdr >= 4
                    else raw_header[:max_hdr]
                )
            else:
                effective_header = raw_header
        else:
            effective_header = ""

        body_budget = limit - (len(effective_header) + 1 if effective_header else 0)
        if len(body) <= body_budget:
            pieces = [body]
        else:
            paragraphs = _split_paragraphs_preserving_fences(body, is_markdown=is_markdown)
            units: List[Tuple[str, str]] = []
            for p_idx, para in enumerate(paragraphs):
                para_sep = "\n\n" if p_idx > 0 else ""
                if len(para) <= body_budget:
                    units.append((para, para_sep))
                else:
                    sents = split_sentences(para)
                    first_in_para = True
                    for sent in sents:
                        sub_parts = (
                            [sent]
                            if len(sent) <= body_budget
                            else _split_word_boundary(sent, body_budget)
                        )
                        for part in sub_parts:
                            sep = para_sep if first_in_para else " "
                            units.append((part, sep))
                            first_in_para = False
            pieces = _pack_units_with_overlap(units, body_budget, overlap_ratio)

        for piece in pieces:
            content = f"{effective_header}\n{piece}".strip() if effective_header else piece
            if len(content) > limit:
                content = content[:limit]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk_{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    section=leaf_section,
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
        if fm_match and _is_yaml_frontmatter_block(fm_match.group(1)):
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
            if fm_match and _is_yaml_frontmatter_block(fm_match.group(1)):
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
            is_markdown=(suffix in {".md", ".markdown"}),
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
                        is_markdown=False,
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
