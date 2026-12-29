"""Offline $0 scale & ACL stress benchmark for 100,000 chunks across 2 tenants and 5 departments."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import tempfile
import time
from typing import List, Tuple

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pyme_rag.access import AccessContext  # noqa: E402
from pyme_rag.ingestion.doc_loader import Chunk  # noqa: E402
from pyme_rag.retrieval.doc_index import HybridDocIndex  # noqa: E402

N_CHUNKS = 100_000
DIM = 384
BATCH_SIZE = 10_000
N_QUERIES = 50
TENANTS = ("acme", "globex")
DEPARTMENTS = ("hr", "finance", "sales", "engineering", "legal")

_DEPT_VOCAB = {
    "hr": ("remote", "stipend", "onboarding", "vacation", "payroll", "benefits", "política"),
    "finance": ("invoice", "budget", "net-45", "audit", "expense", "reimbursement", "factura"),
    "sales": ("discount", "quota", "commission", "cm-100", "proposal", "renewal", "descuento"),
    "engineering": ("runbook", "incident", "latency", "deploy", "kubernetes", "sla-99", "postmortem"),
    "legal": ("nda", "liability", "indemnity", "gdpr", "termination", "arbitration", "cláusula"),
}


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in MiB using stdlib only."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if not ok:
            return 0.0
        return counters.WorkingSetSize / (1024.0 * 1024.0)

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _build_batch(start_idx: int, count: int, rng: np.random.Generator) -> Tuple[List[Chunk], np.ndarray]:
    chunks: List[Chunk] = []
    for i in range(start_idx, start_idx + count):
        tenant = TENANTS[i % len(TENANTS)]
        dept = DEPARTMENTS[(i // len(TENANTS)) % len(DEPARTMENTS)]
        vocab = _DEPT_VOCAB[dept]
        w0 = vocab[i % len(vocab)]
        w1 = vocab[(i // 7) % len(vocab)]
        code = f"{dept[:2].upper()}-{100 + (i % 899)}"
        is_expired = (i % 13) == 0
        eff_from = "2024-01-01" if is_expired else "2026-01-01"
        exp_at = "2025-12-31" if is_expired else "2027-12-31"
        doc_id = f"{tenant}/{dept}/doc_{i // 10}.md"
        text = (
            f"# {dept.upper()} Guideline {code}\n"
            f"Tenant {tenant} {dept} procedure covering {w0} and {w1} reference {code} item_{i % 5000}."
        )
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::chunk_{i}",
                doc_id=doc_id,
                filename=doc_id,
                section=f"{dept.upper()} Guideline",
                page=None,
                chunk_index=i % 10,
                text=text,
                source_path=doc_id,
                tenant_id=tenant,
                department=dept,
                acl_roles=(dept,),
                effective_from=eff_from,
                expires_at=exp_at,
            )
        )

    vecs = rng.standard_normal((count, DIM)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    vecs /= norms
    return chunks, vecs


def _check_acl_leaks(hits: List[dict], ctx: AccessContext) -> int:
    leaks = 0
    for hit in hits:
        ok = ctx.can_access_chunk(
            tenant_id=hit["tenant_id"],
            roles=(hit["department"],),
            department=hit["department"],
            effective_from=hit.get("effective_from"),
            expires_at=hit.get("expires_at"),
        )
        if not ok:
            leaks += 1
    return leaks


def main() -> int:
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory(prefix="pyme_bench_100k_") as tmp_dir:
        db_path = Path(tmp_dir) / "docs.db"
        t_index_start = time.perf_counter()

        with HybridDocIndex(db_path=db_path) as idx:
            for start in range(0, N_CHUNKS, BATCH_SIZE):
                batch_chunks, batch_vecs = _build_batch(start, min(BATCH_SIZE, N_CHUNKS - start), rng)
                idx.index_chunks(batch_chunks, embeddings=batch_vecs)

            idx.optimize()
            index_elapsed = time.perf_counter() - t_index_start
            total_indexed = idx.count()

            # Build 50 realistic queries across tenants and departments.
            query_specs = []
            for q_i in range(N_QUERIES):
                tenant = TENANTS[q_i % len(TENANTS)]
                dept = DEPARTMENTS[(q_i // len(TENANTS)) % len(DEPARTMENTS)]
                vocab = _DEPT_VOCAB[dept]
                code = f"{dept[:2].upper()}-{100 + ((q_i * 17) % 899)}"
                q_text = f"{vocab[q_i % len(vocab)]} {code}"
                q_vec = rng.standard_normal(DIM).astype(np.float32)
                q_vec /= float(np.linalg.norm(q_vec)) or 1.0
                ctx = AccessContext(
                    tenant_id=tenant,
                    roles=frozenset({dept}),
                    departments=frozenset({dept}),
                    as_of="2026-06-15",
                )
                query_specs.append((q_text, q_vec, ctx))

            # Warm up SQLite page cache and OS memmap pages across all tenant/department slices.
            for q_text, q_vec, ctx in query_specs[: len(TENANTS) * len(DEPARTMENTS)]:
                idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)

            fts_ms: List[float] = []
            dense_ms: List[float] = []
            hybrid_ms: List[float] = []
            acl_leaks = 0

            for q_text, q_vec, ctx in query_specs:
                t0 = time.perf_counter()
                h_fts = idx.search_bm25(q_text, top_k=10, access=ctx)
                fts_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(h_fts, ctx)

                t0 = time.perf_counter()
                h_dense = idx.search_dense(q_text, top_k=10, access=ctx, query_vector=q_vec)
                dense_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(h_dense, ctx)

                t0 = time.perf_counter()
                h_hybrid = idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)
                hybrid_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(h_hybrid, ctx)

            rss_mb = get_process_rss_mb()

        db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0)
        vec_path = db_path.parent / f"{db_path.stem}.vectors.f16"
        vec_size_mb = vec_path.stat().st_size / (1024.0 * 1024.0)

    fts_p50, fts_p95 = float(np.percentile(fts_ms, 50)), float(np.percentile(fts_ms, 95))
    dense_p50, dense_p95 = float(np.percentile(dense_ms, 50)), float(np.percentile(dense_ms, 95))
    hyb_p50, hyb_p95 = float(np.percentile(hybrid_ms, 50)), float(np.percentile(hybrid_ms, 95))

    print("=== pyme-rag-assistant Phase 2A 100k-Chunk Scale & ACL Benchmark ($0) ===")
    print(f"Indexed chunks : {total_indexed:,} ({DIM}-dim float16, 2 tenants, 5 departments, 10% expired)")
    print(f"Index time     : {index_elapsed:.2f} s ({total_indexed / index_elapsed:,.0f} chunks/s)")
    print(f"Disk footprint : SQLite={db_size_mb:.1f} MiB | Memmap f16={vec_size_mb:.1f} MiB")
    print(f"FTS5 BM25      : p50={fts_p50:.2f} ms | p95={fts_p95:.2f} ms  (target < 15 ms)")
    print(f"Dense Memmap   : p50={dense_p50:.2f} ms | p95={dense_p95:.2f} ms")
    print(f"Hybrid RRF     : p50={hyb_p50:.2f} ms | p95={hyb_p95:.2f} ms  (target < 60 ms)")
    print(f"Process RSS    : {rss_mb:.1f} MiB  (target < 400 MiB)")
    print(f"ACL leaks      : {acl_leaks} / {N_QUERIES * 3} queries  (target = 0)")

    passed = (
        total_indexed == N_CHUNKS
        and fts_p95 < 15.0
        and hyb_p95 < 60.0
        and rss_mb < 400.0
        and acl_leaks == 0
    )
    print(f"STATUS         : {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
