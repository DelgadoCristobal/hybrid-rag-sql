"""Pre-parse file size and OOXML ZIP-bomb guards shared by document and table loaders."""
from pathlib import Path
from typing import Optional
import zipfile

from pyme_rag.config import settings

OOXML_ZIP_EXTS = frozenset({".docx", ".xlsx", ".xlsm", ".pptx"})


def _validate_file_guards(
    path: Path,
    *,
    max_file_bytes: Optional[int] = None,
    max_zip_uncompressed_bytes: Optional[int] = None,
    max_zip_ratio: Optional[float] = None,
) -> None:
    """Reject oversized files and OOXML ZIP bombs BEFORE invoking document/spreadsheet parsers."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    limit_bytes = int(settings.max_file_bytes if max_file_bytes is None else max_file_bytes)
    file_size = file_path.stat().st_size
    if file_size > limit_bytes:
        raise ValueError(
            f"File '{file_path.name}' size ({file_size} bytes) exceeds max_file_bytes ({limit_bytes} bytes)."
        )

    suffix = file_path.suffix.lower()
    is_ooxml = suffix in OOXML_ZIP_EXTS or (suffix == ".xls" and zipfile.is_zipfile(file_path))
    if not is_ooxml:
        return

    max_uncomp = int(
        settings.max_zip_uncompressed_bytes
        if max_zip_uncompressed_bytes is None
        else max_zip_uncompressed_bytes
    )
    max_ratio = float(settings.max_zip_ratio if max_zip_ratio is None else max_zip_ratio)

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            total_uncompressed = 0
            total_compressed = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                uncomp = int(info.file_size)
                comp = int(info.compress_size)
                total_uncompressed += uncomp
                total_compressed += comp

                if total_uncompressed > max_uncomp:
                    raise ValueError(
                        f"OOXML archive '{file_path.name}' uncompressed size ({total_uncompressed} bytes) "
                        f"exceeds max_zip_uncompressed_bytes ({max_uncomp} bytes)."
                    )
                if uncomp > 0:
                    entry_ratio = uncomp / max(comp, 1)
                    if entry_ratio > max_ratio:
                        raise ValueError(
                            f"OOXML archive '{file_path.name}' entry '{info.filename}' compression ratio "
                            f"({entry_ratio:.1f}x) exceeds max_zip_ratio ({max_ratio:.1f}x)."
                        )

            if total_uncompressed > 0:
                total_ratio = total_uncompressed / max(total_compressed, 1)
                if total_ratio > max_ratio:
                    raise ValueError(
                        f"OOXML archive '{file_path.name}' total compression ratio ({total_ratio:.1f}x) "
                        f"exceeds max_zip_ratio ({max_ratio:.1f}x)."
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid or corrupted OOXML archive '{file_path.name}'.") from exc
