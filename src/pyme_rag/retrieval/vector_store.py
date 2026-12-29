"""Disk-backed float16 memory-mapped vector store with block-streamed pre-filtered search."""
import json
import os
from pathlib import Path
import threading
from typing import List, Optional, Tuple

import numpy as np

BLOCK_SIZE = 16_384


def normalize_rows_f32(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise, leaving zero vectors unchanged."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class MemmapVectorStore:
    """Append-only disk-backed float16 vector store using NumPy memmap with Windows-safe handle lifecycle."""

    def __init__(self, base_path: Path, *, block_size: int = BLOCK_SIZE):
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        self.vectors_path: Path = base.parent / f"{base.stem}.vectors.f16"
        self.meta_path: Path = base.parent / f"{base.stem}.vectors.meta.json"
        self._block_size = max(1, int(block_size))
        self._lock = threading.RLock()
        self._dim: int = 0
        self._count: int = 0
        self._meta_mtime_ns: int = -1
        self._mmap: Optional[np.memmap] = None
        self._load_meta()

    @property
    def dim(self) -> int:
        with self._lock:
            self._refresh_meta_if_changed()
            return self._dim

    @property
    def capacity(self) -> int:
        with self._lock:
            self._refresh_meta_if_changed()
            return self._count

    def _load_meta(self) -> None:
        if not self.meta_path.exists():
            self._dim = 0
            self._count = 0
            self._meta_mtime_ns = -1
            return
        st = self.meta_path.stat()
        raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._dim = int(raw.get("dim", 0))
        self._count = int(raw.get("count", 0))
        self._meta_mtime_ns = st.st_mtime_ns

    def _refresh_meta_if_changed(self) -> None:
        if not self.meta_path.exists():
            if self._count != 0 or self._dim != 0:
                self._close_mmap()
                self._dim = 0
                self._count = 0
                self._meta_mtime_ns = -1
            return
        mtime_ns = self.meta_path.stat().st_mtime_ns
        if mtime_ns != self._meta_mtime_ns:
            self._close_mmap()
            self._load_meta()

    def _write_meta(self) -> None:
        payload = {"dim": self._dim, "count": self._count, "dtype": "float16"}
        tmp_path = self.meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, self.meta_path)
        self._meta_mtime_ns = self.meta_path.stat().st_mtime_ns

    def _close_mmap(self) -> None:
        mm = self._mmap
        self._mmap = None
        if mm is not None:
            inner = getattr(mm, "_mmap", None)
            if inner is not None:
                try:
                    inner.close()
                except Exception:
                    pass
            del mm

    def _ensure_mmap(self) -> Optional[np.memmap]:
        self._refresh_meta_if_changed()
        if self._count <= 0 or self._dim <= 0 or not self.vectors_path.exists():
            return None
        if self._mmap is None or self._mmap.shape != (self._count, self._dim):
            self._close_mmap()
            self._mmap = np.memmap(
                self.vectors_path,
                dtype=np.float16,
                mode="r",
                shape=(self._count, self._dim),
            )
        return self._mmap

    def append_vectors(self, vectors: np.ndarray) -> List[int]:
        """L2-normalize and append float16 vectors to disk, returning their assigned slot indices."""
        arr = normalize_rows_f32(vectors)
        n = int(arr.shape[0])
        if n == 0:
            return []
        vec_dim = int(arr.shape[1])
        if vec_dim <= 0:
            raise ValueError("Vectors must have positive dimensionality.")

        arr_f16 = np.ascontiguousarray(arr, dtype=np.float16)

        with self._lock:
            self._refresh_meta_if_changed()
            if self._dim == 0:
                self._dim = vec_dim
            elif self._dim != vec_dim:
                raise ValueError(f"Vector dimension mismatch: expected {self._dim}, got {vec_dim}.")

            # CRITICAL on Windows: release any active memmap handle before modifying the backing file.
            self._close_mmap()

            start_slot = self._count
            mode = "wb" if start_slot == 0 else "ab"
            with open(self.vectors_path, mode) as fh:
                fh.write(arr_f16.tobytes())
                fh.flush()

            self._count = start_slot + n
            self._write_meta()
            return list(range(start_slot, start_slot + n))

    def search(
        self,
        query_vec: np.ndarray,
        allowed_slots: np.ndarray,
        allowed_ids: np.ndarray,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """Block-streamed cosine similarity search over pre-filtered vector slots."""
        if top_k <= 0 or len(allowed_slots) == 0:
            return []

        q_arr = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        slots = np.asarray(allowed_slots, dtype=np.int64)
        ids = np.asarray(allowed_ids, dtype=np.int64)
        if slots.shape != ids.shape:
            raise ValueError("allowed_slots and allowed_ids must have identical shapes.")

        with self._lock:
            mm = self._ensure_mmap()
            if mm is None:
                return []
            if q_arr.shape[0] != self._dim:
                raise ValueError(f"Query vector dimension mismatch: expected {self._dim}, got {q_arr.shape[0]}.")

            valid_mask = (slots >= 0) & (slots < self._count)
            if not np.all(valid_mask):
                slots = slots[valid_mask]
                ids = ids[valid_mask]
            n_allowed = int(slots.shape[0])
            if n_allowed == 0:
                return []

            # Keep slots ascending to maximize sequential OS page reads and contiguous slice views.
            if n_allowed > 1 and not bool(np.all(slots[:-1] <= slots[1:])):
                order = np.argsort(slots, kind="mergesort")
                slots = slots[order]
                ids = ids[order]

            k = min(int(top_k), n_allowed)
            best_ids: Optional[np.ndarray] = None
            best_scores: Optional[np.ndarray] = None
            block_buf = np.empty((min(n_allowed, self._block_size), self._dim), dtype=np.float32)

            for start in range(0, n_allowed, self._block_size):
                end = min(start + self._block_size, n_allowed)
                slots_slice = slots[start:end]
                ids_slice = ids[start:end]
                m = end - start

                s0 = int(slots_slice[0])
                s1 = int(slots_slice[-1])
                if s1 - s0 == m - 1 and (m == 1 or bool(np.all(slots_slice[1:] == slots_slice[:-1] + 1))):
                    raw_block = mm[s0 : s1 + 1]
                else:
                    raw_block = mm[slots_slice]

                block_view = block_buf[:m]
                np.copyto(block_view, raw_block)
                scores = block_view @ q_arr

                if m > k:
                    part_idx = np.argpartition(-scores, k - 1)[:k]
                    cand_scores = scores[part_idx]
                    cand_ids = ids_slice[part_idx]
                else:
                    cand_scores = scores
                    cand_ids = ids_slice

                if best_scores is None:
                    best_scores = cand_scores
                    best_ids = cand_ids
                else:
                    merged_scores = np.concatenate((best_scores, cand_scores))
                    merged_ids = np.concatenate((best_ids, cand_ids))
                    if merged_scores.shape[0] > k:
                        keep = np.argpartition(-merged_scores, k - 1)[:k]
                        best_scores = merged_scores[keep]
                        best_ids = merged_ids[keep]
                    else:
                        best_scores = merged_scores
                        best_ids = merged_ids

            if best_scores is None or best_ids is None:
                return []

            # Sort winners deterministically by (-score, id).
            order = np.lexsort((best_ids, -best_scores))
            return [(int(best_ids[i]), float(best_scores[i])) for i in order[:k]]

    def close(self) -> None:
        """Close the active memory mapping so backing files can be unlinked cleanly on Windows."""
        with self._lock:
            self._close_mmap()

    def __enter__(self) -> "MemmapVectorStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._close_mmap()
        except Exception:
            pass
