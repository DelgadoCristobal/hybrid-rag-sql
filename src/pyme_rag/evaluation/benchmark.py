"""Offline retrieval benchmark, SQL reference verifier, and optional end-to-end QA benchmark."""
import json
from pathlib import Path, PurePosixPath
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

from pyme_rag.assistant import PymeAssistant
from pyme_rag.evaluation.statistics import apply_holm, compare_paired
from pyme_rag.retrieval.doc_index import HybridDocIndex
from pyme_rag.retrieval.reranker import CrossEncoderReranker
from pyme_rag.retrieval.sql_engine import execute_readonly


def _doc_rank(expected_doc: str, items: List[Dict[str, Any]]) -> Optional[int]:
    target = expected_doc.replace("\\", "/").strip().lower()
    if not target:
        return None
    target_has_ext = bool(PurePosixPath(target).suffix)
    for rank, item in enumerate(items, start=1):
        raw_id = str(item.get("doc_id") or item.get("filename") or "").replace("\\", "/").strip().lower()
        if not raw_id:
            continue
        if raw_id == target:
            return rank
        if not target_has_ext:
            raw_no_ext = PurePosixPath(raw_id).with_suffix("").as_posix()
            if raw_no_ext == target:
                return rank
    return None


def compute_retrieval_metrics(ranks: List[Optional[int]]) -> Dict[str, float]:
    n = len(ranks)
    if n == 0:
        return {"recall_at_1": 0.0, "recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
    return {
        "recall_at_1": round(sum(1 for r in ranks if r is not None and r <= 1) / n, 4),
        "recall_at_3": round(sum(1 for r in ranks if r is not None and r <= 3) / n, 4),
        "recall_at_5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 4),
        "mrr": round(sum((1.0 / r) if r is not None else 0.0 for r in ranks) / n, 4),
    }


def run_retrieval_benchmark(
    questions_path: Path,
    doc_index: HybridDocIndex,
    reranker: Optional[CrossEncoderReranker] = None,
) -> Dict[str, Any]:
    """Run $0 offline retrieval benchmark comparing Dense, BM25, Hybrid RRF, and Hybrid + Cross-Encoder."""
    questions = [q for q in json.loads(Path(questions_path).read_text(encoding="utf-8")) if q["category"] == "doc"]
    reranker = reranker or CrossEncoderReranker()

    strategies: Dict[str, Callable[[str], List[Dict[str, Any]]]] = {
        "dense": lambda q: doc_index.search_dense(q, top_k=5),
        "bm25": lambda q: doc_index.search_bm25(q, top_k=5),
        "hybrid_rrf": lambda q: doc_index.search_hybrid(q, dense_top_k=10, bm25_top_k=10, top_k=5),
        "hybrid_reranked": lambda q: reranker.rerank(
            q,
            doc_index.search_hybrid(q, dense_top_k=10, bm25_top_k=10, top_k=10),
            top_k=5,
            strict_floor=False,
        ),
    }

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}

    # Warm-up encoder + reranker once so latency reflects steady state.
    if questions:
        for fn in strategies.values():
            fn(questions[0]["question"])

    for name, fn in strategies.items():
        ranks: List[Optional[int]] = []
        latencies: List[float] = []
        for item in questions:
            t0 = time.perf_counter()
            hits = fn(item["question"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            ranks.append(_doc_rank(item["expected_doc"], hits))

        metrics = compute_retrieval_metrics(ranks)
        metrics["median_latency_ms"] = round(statistics.median(latencies), 2) if latencies else 0.0
        per_strategy[name] = metrics
        raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
        raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]

    stats_tests = apply_holm(
        [
            compare_paired(raw_rr["dense"], raw_rr["hybrid_reranked"], "mrr_dense_vs_hybrid_ce"),
            compare_paired(raw_r1["dense"], raw_r1["hybrid_reranked"], "recall1_dense_vs_hybrid_ce"),
        ]
    )

    return {"n_questions": len(questions), "strategies": per_strategy, "paired_tests": stats_tests}


def format_retrieval_markdown(report: Dict[str, Any]) -> str:
    header_meta = f"**Questions evaluated:** {report['n_questions']} (0 LLM API calls)"
    if report.get("dataset"):
        header_meta = (
            f"**Dataset:** `{report['dataset']}`  \n"
            f"**Corpus:** {report.get('n_docs', '-')} unique docs / {report.get('n_chunks', '-')} chunks  \n"
            + header_meta
        )
    lines = [
        "# Offline Document Retrieval Benchmark",
        "",
        header_meta,
        "",
        "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Median Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["strategies"].items():
        lines.append(
            f"| `{name}` | {m['recall_at_1']:.3f} | {m['recall_at_3']:.3f} | "
            f"{m['recall_at_5']:.3f} | {m['mrr']:.3f} | {m['median_latency_ms']:.1f} |"
        )
    lines += [
        "",
        "## Paired Statistical Tests (Wilcoxon Two-Sided + Holm-Bonferroni)",
        "",
        "| Metric | n | Control | Treatment | Delta | p | p_Holm | Kerby r | 95% CI | Significant |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for t in report["paired_tests"]:
        if "error" in t:
            lines.append(f"| `{t['metric']}` | {t['n']} | - | - | - | - | - | - | - | {t['error']} |")
            continue
        lines.append(
            f"| `{t['metric']}` | {t['n']} | {t['mean_control']:.3f} | {t['mean_treatment']:.3f} | "
            f"{t['mean_delta']:+.3f} | {t['p_value']:.4f} | {t['p_value_holm']:.4f} | "
            f"{t['effect_size_r']:.3f} | {t['ci_95']} | {'YES' if t['significant'] else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


def verify_sql_references(questions_path: Path, tables_db_path: Path) -> List[Dict[str, Any]]:
    """Execute every SQL reference query in read-only mode to validate ground-truth consistency."""
    sql_qs = [q for q in json.loads(Path(questions_path).read_text(encoding="utf-8")) if q["category"] == "sql"]
    out: List[Dict[str, Any]] = []
    for item in sql_qs:
        res = execute_readonly(tables_db_path, item["reference_sql"])
        out.append({"id": item["id"], "question": item["question"], "expected": item["expected_answer"], "result": res})
    return out


def run_qa_benchmark(
    questions_path: Path,
    assistant: PymeAssistant,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run live end-to-end QA benchmark comparing Dense-only vs Full PYME Assistant (Hybrid + SQL)."""
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for q in questions:
        dense_res = assistant.ask(q["question"], mode="dense")
        full_res = assistant.ask(q["question"], mode="auto")
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": q.get("expected_answer"),
                "dense_answer": dense_res.answer,
                "dense_abstained": dense_res.abstained,
                "full_route": full_res.route,
                "full_answer": full_res.answer,
                "full_abstained": full_res.abstained,
                "full_sql": full_res.sql_result.get("sql") if full_res.sql_result else None,
            }
        )
    payload = {"n_questions": len(rows), "results": rows}
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
