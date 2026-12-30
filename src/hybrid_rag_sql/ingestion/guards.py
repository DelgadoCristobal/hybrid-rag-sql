"""Pre-parse file size and OOXML ZIP-bomb guards shared by document and table loaders."""
from pathlib import Path
from typing import Optional
import zipfile
import zlib

from hybrid_rag_sql.config import settings

OOXML_ZIP_EXTS = frozenset({".docx", ".xlsx", ".xlsm", ".pptx"})
_STREAM_CHUNK_BYTES = 65_536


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
    file_size_on_disk = file_path.stat().st_size
    if file_size_on_disk > limit_bytes:
        raise ValueError(
            f"File '{file_path.name}' size ({file_size_on_disk} bytes) exceeds max_file_bytes ({limit_bytes} bytes)."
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
    disk_denom = max(file_size_on_disk, 1)

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            entries = [info for info in zf.infolist() if not info.is_dir()]

            # Pass 1: O(1) header metadata fast-reject (bounded against on-disk archive size).
            header_total_uncompressed = 0
            header_total_compressed = 0
            for info in entries:
                uncomp = int(info.file_size)
                comp = int(info.compress_size)
                effective_entry_comp = min(max(comp, 1), disk_denom)
                header_total_uncompressed += uncomp
                header_total_compressed += comp

                if header_total_uncompressed > max_uncomp:
                    raise ValueError(
                        f"OOXML archive '{file_path.name}' uncompressed size ({header_total_uncompressed} bytes) "
                        f"exceeds max_zip_uncompressed_bytes ({max_uncomp} bytes)."
                    )
                if uncomp > 0:
                    entry_ratio = uncomp / effective_entry_comp
                    if entry_ratio > max_ratio:
                        raise ValueError(
                            f"OOXML archive '{file_path.name}' entry '{info.filename}' compression ratio "
                            f"({entry_ratio:.1f}x) exceeds max_zip_ratio ({max_ratio:.1f}x)."
                        )

            if header_total_uncompressed > 0:
                header_comp_denom = max(header_total_compressed, 1)
                total_ratio = max(
                    header_total_uncompressed / header_comp_denom,
                    header_total_uncompressed / disk_denom,
                )
                if total_ratio > max_ratio:
                    raise ValueError(
                        f"OOXML archive '{file_path.name}' total compression ratio ({total_ratio:.1f}x) "
                        f"exceeds max_zip_ratio ({max_ratio:.1f}x)."
                    )

            # Pass 2: Stream-verify actual decompressed bytes in bounded 64 KiB chunks to defeat spoofed headers.
            actual_total_bytes = 0
            total_comp_denom = max(header_total_compressed, 1)
            for info in entries:
                effective_entry_comp = min(max(int(info.compress_size), 1), disk_denom)
                actual_entry_bytes = 0
                with zf.open(info, "r") as entry_fh:
                    while True:
                        chunk = entry_fh.read(_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        n_bytes = len(chunk)
                        actual_entry_bytes += n_bytes
                        actual_total_bytes += n_bytes

                        if actual_entry_bytes > max_uncomp or actual_total_bytes > max_uncomp:
                            raise ValueError(
                                f"OOXML archive '{file_path.name}' actual decompressed size "
                                f"({actual_total_bytes} bytes) exceeds max_zip_uncompressed_bytes ({max_uncomp} bytes)."
                            )

                        entry_ratio = actual_entry_bytes / effective_entry_comp
                        if entry_ratio > max_ratio:
                            raise ValueError(
                                f"OOXML archive '{file_path.name}' entry '{info.filename}' actual compression ratio "
                                f"({entry_ratio:.1f}x) exceeds max_zip_ratio ({max_ratio:.1f}x)."
                            )

                        total_ratio = max(
                            actual_total_bytes / total_comp_denom,
                            actual_total_bytes / disk_denom,
                        )
                        if total_ratio > max_ratio:
                            raise ValueError(
                                f"OOXML archive '{file_path.name}' actual total compression ratio "
                                f"({total_ratio:.1f}x) exceeds max_zip_ratio ({max_ratio:.1f}x)."
                            )
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise ValueError(f"Invalid or corrupted OOXML archive '{file_path.name}': {exc}") from exc
