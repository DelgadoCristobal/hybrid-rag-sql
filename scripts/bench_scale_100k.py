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

from hybrid_rag_sql.access import AccessContext  # noqa: E402
from hybrid_rag_sql.ingestion.doc_loader import Chunk  # noqa: E402
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex  # noqa: E402

N_CHUNKS = 100_000
DIM = 384
BATCH_SIZE = 10_000
N_QUERIES = 50
N_PROBE_QUERIES = 20
TENANTS = ("acme", "globex")
DEPARTMENTS = ("hr", "finance", "sales", "engineering", "legal")
AS_OF_DATE = "2026-06-15"

_DEPT_VOCAB = {
    "hr": ("remote", "stipend", "onboarding", "vacation", "payroll", "benefits", "política"),
    "finance": ("invoice", "budget", "net-45", "audit", "expense", "reimbursement", "factura"),
    "sales": ("discount", "quota", "commission", "cm-100", "proposal", "renewal", "descuento"),
    "engineering": ("runbook", "incident", "latency", "deploy", "kubernetes", "sla-99", "postmortem"),
    "legal": ("nda", "liability", "indemnity", "gdpr", "termination", "arbitration", "cláusula"),
}


def get_process_memory_mb() -> Tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) using stdlib only."""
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
            return 0.0, 0.0
        cur_mib = counters.WorkingSetSize / (1024.0 * 1024.0)
        peak_mib = counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        return cur_mib, peak_mib

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0
    return peak_mib, peak_mib


def _build_batch(start_idx: int, count: int, rng: np.random.Generator) -> Tuple[List[Chunk], np.ndarray, int]:
    chunks: List[Chunk] = []
    expired_count = 0
    for i in range(start_idx, start_idx + count):
        tenant = TENANTS[i % len(TENANTS)]
        dept = DEPARTMENTS[(i // len(TENANTS)) % len(DEPARTMENTS)]
        vocab = _DEPT_VOCAB[dept]
        w0 = vocab[i % len(vocab)]
        w1 = vocab[(i // 7) % len(vocab)]
        code = f"{dept[:2].upper()}-{100 + (i % 899)}"
        # Mark every 10th 10-chunk block expired -> exact 10.0% uniformly across every (tenant, dept).
        is_expired = ((i // 10) % 10) == 0
        if is_expired:
            expired_count += 1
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
    return chunks, vecs, expired_count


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


def _pct(values: List[float]) -> Tuple[float, float]:
    return float(np.percentile(values, 50)), float(np.percentile(values, 95))


def main() -> int:
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory(prefix="hybrid_rag_sql_bench_100k_") as tmp_dir:
        db_path = Path(tmp_dir) / "docs.db"
        t_index_start = time.perf_counter()
        total_expired = 0

        with HybridDocIndex(db_path=db_path) as idx:
            for start in range(0, N_CHUNKS, BATCH_SIZE):
                batch_chunks, batch_vecs, exp_n = _build_batch(start, min(BATCH_SIZE, N_CHUNKS - start), rng)
                total_expired += exp_n
                idx.index_chunks(batch_chunks, embeddings=batch_vecs)

            idx.optimize()
            index_elapsed = time.perf_counter() - t_index_start
            total_indexed = idx.count()
            expired_pct = 100.0 * total_expired / total_indexed

            # Build distinct query sets per workload to avoid back-to-back query pre-heating.
            def _make_dept_queries(n: int, salt: int):
                specs = []
                for q_i in range(n):
                    tenant = TENANTS[q_i % len(TENANTS)]
                    dept = DEPARTMENTS[(q_i // len(TENANTS)) % len(DEPARTMENTS)]
                    vocab = _DEPT_VOCAB[dept]
                    w_a = vocab[(q_i + salt) % len(vocab)]
                    w_b = vocab[(q_i + salt + 2) % len(vocab)]
                    q_text = f"{w_a} {w_b}"
                    q_vec = rng.standard_normal(DIM).astype(np.float32)
                    q_vec /= float(np.linalg.norm(q_vec)) or 1.0
                    ctx = AccessContext(
                        tenant_id=tenant,
                        roles=frozenset({dept}),
                        departments=frozenset({dept}),
                        as_of=AS_OF_DATE,
                    )
                    specs.append((q_text, q_vec, ctx))
                return specs

            fts_queries = _make_dept_queries(N_QUERIES, salt=1)
            dense_queries = _make_dept_queries(N_QUERIES, salt=101)
            hybrid_queries = _make_dept_queries(N_QUERIES, salt=202)
            cold_queries = _make_dept_queries(N_PROBE_QUERIES, salt=303)

            admin_queries = []
            for q_i in range(N_PROBE_QUERIES):
                tenant = TENANTS[q_i % len(TENANTS)]
                dept = DEPARTMENTS[(q_i // len(TENANTS)) % len(DEPARTMENTS)]
                vocab = _DEPT_VOCAB[dept]
                code = f"{dept[:2].upper()}-{100 + (((q_i + 404) * 19) % 899)}"
                q_text = f"{vocab[q_i % len(vocab)]} {code}"
                q_vec = rng.standard_normal(DIM).astype(np.float32)
                q_vec /= float(np.linalg.norm(q_vec)) or 1.0
                ctx = AccessContext.admin(tenant_id=tenant, as_of=AS_OF_DATE)
                admin_queries.append((q_text, q_vec, ctx))

            or_fallback_queries = []
            for q_i in range(N_PROBE_QUERIES):
                tenant = TENANTS[q_i % len(TENANTS)]
                dept = DEPARTMENTS[(q_i // len(TENANTS)) % len(DEPARTMENTS)]
                vocab = _DEPT_VOCAB[dept]
                # 1 common vocab token + 1 OOV token forces FTS5 Stage-2 OR fallback scan.
                q_text = f"{vocab[q_i % len(vocab)]} zzq_nonexistent_token_{q_i}"
                ctx = AccessContext(
                    tenant_id=tenant,
                    roles=frozenset({dept}),
                    departments=frozenset({dept}),
                    as_of=AS_OF_DATE,
                )
                or_fallback_queries.append((q_text, ctx))

            # Warm up SQLite page cache and OS memmap pages across all tenant/dept + admin slices.
            for q_text, q_vec, ctx in _make_dept_queries(len(TENANTS) * len(DEPARTMENTS), salt=500):
                idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)
            for tenant in TENANTS:
                a_ctx = AccessContext.admin(tenant_id=tenant, as_of=AS_OF_DATE)
                idx.search_dense("warmup", top_k=10, access=a_ctx, query_vector=admin_queries[0][1])

            acl_leaks = 0
            total_checked_queries = 0

            # 1) Dept slice (~9k active), warm slot cache — FTS5 BM25
            fts_warm_ms: List[float] = []
            for q_text, _q_vec, ctx in fts_queries:
                t0 = time.perf_counter()
                hits = idx.search_bm25(q_text, top_k=10, access=ctx)
                fts_warm_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            # 2) Dept slice (~9k active), warm slot cache — Dense Memmap
            dense_warm_ms: List[float] = []
            for q_text, q_vec, ctx in dense_queries:
                t0 = time.perf_counter()
                hits = idx.search_dense(q_text, top_k=10, access=ctx, query_vector=q_vec)
                dense_warm_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            # 3) Dept slice (~9k active), warm slot cache — Hybrid RRF
            hybrid_warm_ms: List[float] = []
            for q_text, q_vec, ctx in hybrid_queries:
                t0 = time.perf_counter()
                hits = idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)
                hybrid_warm_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            # 4) Dept slice (~9k active), cold slot cache (cleared before every query)
            dense_cold_ms: List[float] = []
            for q_text, q_vec, ctx in cold_queries:
                idx.document_store.clear_slot_cache()
                t0 = time.perf_counter()
                hits = idx.search_dense(q_text, top_k=10, access=ctx, query_vector=q_vec)
                dense_cold_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            hybrid_cold_ms: List[float] = []
            for q_text, q_vec, ctx in cold_queries:
                idx.document_store.clear_slot_cache()
                t0 = time.perf_counter()
                hits = idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)
                hybrid_cold_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            # 5) Tenant-Admin slice (~45k active chunks) — Dense & Hybrid (warm slot cache)
            admin_active_count = idx.count(access=AccessContext.admin(tenant_id=TENANTS[0], as_of=AS_OF_DATE))
            # Prime admin slot cache once after cold-cache clears.
            for tenant in TENANTS:
                a_ctx = AccessContext.admin(tenant_id=tenant, as_of=AS_OF_DATE)
                idx.document_store.eligible_vector_slots(a_ctx)

            admin_dense_ms: List[float] = []
            for q_text, q_vec, ctx in admin_queries:
                t0 = time.perf_counter()
                hits = idx.search_dense(q_text, top_k=10, access=ctx, query_vector=q_vec)
                admin_dense_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            admin_hybrid_ms: List[float] = []
            for q_text, q_vec, ctx in admin_queries:
                t0 = time.perf_counter()
                hits = idx.search_hybrid(q_text, top_k=10, access=ctx, query_vector=q_vec)
                admin_hybrid_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            # 6) FTS5 OR-fallback probe (1 common vocab term + 1 OOV term)
            fts_or_ms: List[float] = []
            for q_text, ctx in or_fallback_queries:
                t0 = time.perf_counter()
                hits = idx.search_bm25(q_text, top_k=10, access=ctx)
                fts_or_ms.append((time.perf_counter() - t0) * 1000.0)
                acl_leaks += _check_acl_leaks(hits, ctx)
                total_checked_queries += 1

            dept_active_count = idx.count(access=fts_queries[0][2])
            cur_rss_mb, peak_rss_mb = get_process_memory_mb()

        db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0)
        vec_path = db_path.parent / f"{db_path.stem}.vectors.f16"
        vec_size_mb = vec_path.stat().st_size / (1024.0 * 1024.0)

    fts_w_p50, fts_w_p95 = _pct(fts_warm_ms)
    den_w_p50, den_w_p95 = _pct(dense_warm_ms)
    hyb_w_p50, hyb_w_p95 = _pct(hybrid_warm_ms)
    den_c_p50, den_c_p95 = _pct(dense_cold_ms)
    hyb_c_p50, hyb_c_p95 = _pct(hybrid_cold_ms)
    adm_d_p50, adm_d_p95 = _pct(admin_dense_ms)
    adm_h_p50, adm_h_p95 = _pct(admin_hybrid_ms)
    or_p50, or_p95 = _pct(fts_or_ms)

    print("=== hybrid-rag-sql Phase 2A 100k-Chunk Scale & ACL Benchmark ($0, precomputed query vectors) ===")
    print(
        f"Indexed chunks        : {total_indexed:,} ({DIM}-dim float16, 2 tenants, 5 departments, "
        f"{expired_pct:.1f}% expired)"
    )
    print(f"Index time            : {index_elapsed:.2f} s ({total_indexed / index_elapsed:,.0f} chunks/s)")
    print(f"Disk footprint        : SQLite={db_size_mb:.1f} MiB | Memmap f16={vec_size_mb:.1f} MiB")
    print(f"Dept slice (~{dept_active_count:,} active) — Warm slot cache (50 separate queries/loop):")
    print(f"  FTS5 BM25           : p50={fts_w_p50:.2f} ms | p95={fts_w_p95:.2f} ms  (target < 15 ms)")
    print(f"  Dense Memmap        : p50={den_w_p50:.2f} ms | p95={den_w_p95:.2f} ms")
    print(f"  Hybrid RRF          : p50={hyb_w_p50:.2f} ms | p95={hyb_w_p95:.2f} ms  (target < 60 ms)")
    print(f"Dept slice (~{dept_active_count:,} active) — Cold slot cache (cleared per query, {N_PROBE_QUERIES} queries):")
    print(f"  Dense Memmap (cold) : p50={den_c_p50:.2f} ms | p95={den_c_p95:.2f} ms")
    print(f"  Hybrid RRF (cold)   : p50={hyb_c_p50:.2f} ms | p95={hyb_c_p95:.2f} ms")
    print(f"Tenant-Admin (~{admin_active_count:,} active) — Warm slot cache ({N_PROBE_QUERIES} queries):")
    print(f"  Dense Memmap (adm)  : p50={adm_d_p50:.2f} ms | p95={adm_d_p95:.2f} ms")
    print(f"  Hybrid RRF (adm)    : p50={adm_h_p50:.2f} ms | p95={adm_h_p95:.2f} ms")
    print(f"FTS5 OR-fallback probe (1 common + 1 OOV token, {N_PROBE_QUERIES} queries):")
    print(f"  FTS5 BM25 (OR)      : p50={or_p50:.2f} ms | p95={or_p95:.2f} ms")
    print(f"Process Memory        : RSS={cur_rss_mb:.1f} MiB | Peak RSS={peak_rss_mb:.1f} MiB  (target Peak < 400 MiB)")
    print(f"ACL leaks             : {acl_leaks} / {total_checked_queries} queries  (target = 0)")

    passed = (
        total_indexed == N_CHUNKS
        and fts_w_p95 < 15.0
        and hyb_w_p95 < 60.0
        and peak_rss_mb < 400.0
        and acl_leaks == 0
    )
    print(f"STATUS                : {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
