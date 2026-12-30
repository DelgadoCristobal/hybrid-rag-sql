"""Offline retrieval benchmark, router/abstention evaluators, SQL reference verifier, and QA benchmark."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Sequence

import numpy as np

from hybrid_rag_sql.assistant import HybridRagSqlAssistant, route_question
from hybrid_rag_sql.config import Settings, settings
from hybrid_rag_sql.evaluation.statistics import apply_holm, compare_paired
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex, compute_hybrid_confidence
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker
from hybrid_rag_sql.retrieval.sql_engine import execute_readonly
from hybrid_rag_sql.retrieval.sqlite_store import fold_diacritics

_CITATION_RE = re.compile(r"\[(\d+)\]")
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![a-zA-Z0-9_])")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


def _detect_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        sha = (proc.stdout or "").strip()
        if proc.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def _detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def build_reproducibility_metadata(
    *,
    config: Optional[Settings] = None,
    seed: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build structured reproducibility metadata for Markdown and JSON benchmark reports."""
    cfg = config if config is not None else settings
    meta: Dict[str, Any] = {
        "git_sha": _detect_git_sha(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": cfg.embedding_model,
        "reranker_model": cfg.reranker_model,
        "use_reranker": bool(cfg.use_reranker),
        "chunk_max_chars": int(cfg.chunk_max_chars),
        "dense_top_k": int(cfg.dense_top_k),
        "bm25_top_k": int(cfg.bm25_top_k),
        "rrf_k": int(cfg.rrf_k),
        "rrf_top_k": int(cfg.rrf_top_k),
        "rerank_top_k": int(cfg.rerank_top_k),
        "rerank_min_score": float(cfg.rerank_min_score),
        "abstention_min_score": float(cfg.abstention_min_score),
        "seed": seed,
        "device": _detect_device(),
    }
    if extra:
        meta.update(extra)
    return meta


def compute_latency_percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Compute p50, p95, and p99 latency statistics in milliseconds."""
    if not latencies_ms:
        return {
            "median_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=float)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    p50_r = round(float(p50), 2)
    return {
        "median_latency_ms": p50_r,
        "p50_latency_ms": p50_r,
        "p95_latency_ms": round(float(p95), 2),
        "p99_latency_ms": round(float(p99), 2),
    }


def _doc_rank(expected_doc: str, items: List[Dict[str, Any]]) -> Optional[int]:
    """Return 1-based rank of `expected_doc`, supporting multi-extension paths and bare stems."""
    target = expected_doc.replace("\\", "/").strip().lower()
    if not target:
        return None
    target_path = PurePosixPath(target)
    target_has_ext = bool(target_path.suffix)
    target_has_dir = "/" in target

    for rank, item in enumerate(items, start=1):
        raw_id = str(item.get("doc_id") or item.get("filename") or "").replace("\\", "/").strip().lower()
        if not raw_id:
            continue
        if raw_id == target:
            return rank
        if not target_has_ext:
            raw_path = PurePosixPath(raw_id)
            raw_no_ext = raw_path.with_suffix("").as_posix()
            if raw_no_ext == target:
                return rank
            if not target_has_dir and raw_path.stem == target:
                return rank
    return None


def compute_retrieval_metrics(
    ranks: Sequence[Optional[int]],
    *,
    rerank_top_k: Optional[int] = None,
) -> Dict[str, float]:
    n = len(ranks)
    if n == 0:
        out: Dict[str, float] = {
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "ndcg_at_5": 0.0,
        }
        if rerank_top_k is not None:
            out["recall_at_rerank_top_k"] = 0.0
        return out
    ndcg_5 = sum((1.0 / math.log2(r + 1)) if (r is not None and r <= 5) else 0.0 for r in ranks) / n
    out = {
        "recall_at_1": round(sum(1 for r in ranks if r is not None and r <= 1) / n, 4),
        "recall_at_3": round(sum(1 for r in ranks if r is not None and r <= 3) / n, 4),
        "recall_at_5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 4),
        "mrr": round(sum((1.0 / r) if r is not None else 0.0 for r in ranks) / n, 4),
        "ndcg_at_5": round(ndcg_5, 4),
    }
    if rerank_top_k is not None:
        k_prod = max(1, int(rerank_top_k))
        out["recall_at_rerank_top_k"] = round(
            sum(1 for r in ranks if r is not None and r <= k_prod) / n, 4
        )
    return out


def compute_abstention_metrics(
    answerable_abstained: Sequence[bool],
    unanswerable_abstained: Sequence[bool],
) -> Dict[str, Optional[float]]:
    """Compute False Abstention Rate on answerable queries and Precision/Recall/F1 on unanswerable queries."""
    fp = sum(1 for flag in answerable_abstained if flag)
    tn = len(answerable_abstained) - fp
    tp = sum(1 for flag in unanswerable_abstained if flag)
    fn = len(unanswerable_abstained) - tp

    far = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    if not unanswerable_abstained:
        return {
            "false_abstention_rate": far,
            "abstention_precision": None,
            "abstention_recall": None,
            "abstention_f1": None,
        }

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "false_abstention_rate": far,
        "abstention_precision": round(precision, 4),
        "abstention_recall": round(recall, 4),
        "abstention_f1": round(f1, 4),
    }


def evaluate_abstention_calibration(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    *,
    threshold: float,
) -> Dict[str, Any]:
    """Compute abstention Precision, Recall, F1, False Abstention Rate, and exact AUROC."""
    ans = [float(s) for s in answerable_scores]
    unans = [float(s) for s in unanswerable_scores]

    ans_abstained = [s < threshold for s in ans]
    unans_abstained = [s < threshold for s in unans]
    fp = sum(1 for a in ans_abstained if a)
    tn = len(ans) - fp
    tp = sum(1 for u in unans_abstained if u)
    fn = len(unans) - tp

    metrics = compute_abstention_metrics(ans_abstained, unans_abstained)

    auroc: Optional[float] = None
    if ans and unans:
        wins = 0.0
        for a in ans:
            for u in unans:
                if a > u:
                    wins += 1.0
                elif a == u:
                    wins += 0.5
        auroc = round(wins / (len(ans) * len(unans)), 4)

    return {
        "threshold": float(threshold),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": metrics["abstention_precision"],
        "recall": metrics["abstention_recall"],
        "f1": metrics["abstention_f1"],
        "false_abstention_rate": metrics["false_abstention_rate"],
        "auroc": auroc,
    }


def build_paired_retrieval_tests(
    raw_rr: Mapping[str, Sequence[float]],
    raw_r1: Mapping[str, Sequence[float]],
    raw_r5: Mapping[str, Sequence[float]],
    *,
    groups: Optional[Sequence[Hashable]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Pre-registered Holm-Bonferroni comparison family across all offline retrieval benchmarks."""
    comparisons = [
        compare_paired(
            raw_rr["dense"],
            raw_rr["hybrid_rrf"],
            "mrr_dense_vs_hybrid_rrf",
            metric_type="continuous",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_rr["bm25"],
            raw_rr["hybrid_rrf"],
            "mrr_bm25_vs_hybrid_rrf",
            metric_type="continuous",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_rr["hybrid_rrf"],
            raw_rr["hybrid_reranked"],
            "mrr_hybrid_rrf_vs_hybrid_reranked",
            metric_type="continuous",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r1["dense"],
            raw_r1["hybrid_rrf"],
            "recall1_dense_vs_hybrid_rrf",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r1["bm25"],
            raw_r1["hybrid_rrf"],
            "recall1_bm25_vs_hybrid_rrf",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r1["hybrid_rrf"],
            raw_r1["hybrid_reranked"],
            "recall1_hybrid_rrf_vs_hybrid_reranked",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r5["dense"],
            raw_r5["hybrid_rrf"],
            "recall5_dense_vs_hybrid_rrf",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r5["bm25"],
            raw_r5["hybrid_rrf"],
            "recall5_bm25_vs_hybrid_rrf",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
        compare_paired(
            raw_r5["hybrid_rrf"],
            raw_r5["hybrid_reranked"],
            "recall5_hybrid_rrf_vs_hybrid_reranked",
            metric_type="binary",
            groups=groups,
            seed=seed,
        ),
    ]
    return apply_holm(comparisons)


def run_abstention_benchmark(
    questions_path: Path,
    doc_index: HybridDocIndex,
    *,
    reranker: Optional[CrossEncoderReranker] = None,
    config: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Evaluate $0 abstention calibration on answerable ('doc') vs 'unanswerable' queries."""
    cfg = config if config is not None else getattr(doc_index, "config", settings)
    all_questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    ans_qs = [q for q in all_questions if q.get("category") == "doc"]
    unans_qs = [q for q in all_questions if q.get("category") == "unanswerable"]

    def _top_rrf_score(q_text: str) -> float:
        hits = doc_index.search_hybrid(
            q_text,
            dense_top_k=cfg.dense_top_k,
            bm25_top_k=cfg.bm25_top_k,
            rrf_k=cfg.rrf_k,
            top_k=cfg.rrf_top_k,
        )
        if not hits:
            return 0.0
        return float(hits[0].get("confidence", compute_hybrid_confidence(hits[0], rrf_k=cfg.rrf_k)))

    rrf_ans = [_top_rrf_score(q["question"]) for q in ans_qs]
    rrf_unans = [_top_rrf_score(q["question"]) for q in unans_qs]

    out: Dict[str, Any] = {
        "hybrid_rrf": evaluate_abstention_calibration(
            rrf_ans, rrf_unans, threshold=cfg.abstention_min_score
        )
    }

    if reranker is not None:
        def _top_ce_score(q_text: str) -> float:
            cands = doc_index.search_hybrid(
                q_text,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_k=cfg.rrf_k,
                top_k=cfg.rrf_top_k,
            )
            reranked = reranker.rerank(
                q_text,
                cands,
                top_k=cfg.rerank_top_k,
                min_score=cfg.rerank_min_score,
                strict_floor=False,
            )
            return float(reranked[0]["rerank_score"]) if reranked else float("-inf")

        ce_ans = [_top_ce_score(q["question"]) for q in ans_qs]
        ce_unans = [_top_ce_score(q["question"]) for q in unans_qs]
        out["hybrid_reranked"] = evaluate_abstention_calibration(
            ce_ans, ce_unans, threshold=cfg.rerank_min_score
        )

    return out


def run_retrieval_benchmark(
    questions_path: Path,
    doc_index: HybridDocIndex,
    reranker: Optional[CrossEncoderReranker] = None,
    *,
    config: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Run $0 offline retrieval benchmark using 1:1 production Settings parameters."""
    cfg = config if config is not None else getattr(doc_index, "config", settings)
    all_questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    questions = [q for q in all_questions if q["category"] == "doc"]
    unanswerable = [q for q in all_questions if q["category"] == "unanswerable"]
    reranker = reranker or CrossEncoderReranker(config=cfg)

    strategies: Dict[str, Callable[[str], List[Dict[str, Any]]]] = {
        "dense": lambda q: doc_index.search_dense(q, top_k=cfg.dense_top_k),
        "bm25": lambda q: doc_index.search_bm25(q, top_k=cfg.bm25_top_k),
        "hybrid_rrf": lambda q: doc_index.search_hybrid(
            q,
            dense_top_k=cfg.dense_top_k,
            bm25_top_k=cfg.bm25_top_k,
            rrf_k=cfg.rrf_k,
            top_k=cfg.rrf_top_k,
        ),
        "hybrid_rrf_floor": lambda q: [
            c
            for c in doc_index.search_hybrid(
                q,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_k=cfg.rrf_k,
                top_k=cfg.rrf_top_k,
            )
            if float(c.get("confidence", compute_hybrid_confidence(c, rrf_k=cfg.rrf_k)))
            >= cfg.abstention_min_score
        ][: cfg.rerank_top_k],
        "hybrid_reranked": lambda q: reranker.rerank(
            q,
            doc_index.search_hybrid(
                q,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_k=cfg.rrf_k,
                top_k=cfg.rrf_top_k,
            ),
            top_k=cfg.rrf_top_k,
            min_score=float("-inf"),
            strict_floor=False,
        ),
        "hybrid_reranked_floor": lambda q: reranker.rerank(
            q,
            doc_index.search_hybrid(
                q,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_k=cfg.rrf_k,
                top_k=cfg.rrf_top_k,
            ),
            top_k=cfg.rerank_top_k,
            min_score=cfg.rerank_min_score,
            strict_floor=True,
        ),
    }

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    raw_r5: Dict[str, List[float]] = {}

    # Warm-up encoder + reranker once so latency reflects steady state.
    if questions:
        for fn in strategies.values():
            fn(questions[0]["question"])

    floor_strategies = {"hybrid_rrf_floor", "hybrid_reranked_floor"}

    for name, fn in strategies.items():
        ranks: List[Optional[int]] = []
        latencies: List[float] = []
        ans_abstained: List[bool] = []
        for item in questions:
            t0 = time.perf_counter()
            hits = fn(item["question"])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            ans_abstained.append(len(hits) == 0)
            ranks.append(_doc_rank(item["expected_doc"], hits))

        metrics: Dict[str, Any] = compute_retrieval_metrics(ranks, rerank_top_k=cfg.rerank_top_k)
        metrics.update(compute_latency_percentiles(latencies))

        if name in floor_strategies:
            unans_abstained = [len(fn(u["question"])) == 0 for u in unanswerable]
            metrics.update(compute_abstention_metrics(ans_abstained, unans_abstained))

        per_strategy[name] = metrics
        raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
        raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
        raw_r5[name] = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]

    stats_tests = build_paired_retrieval_tests(raw_rr, raw_r1, raw_r5)

    report: Dict[str, Any] = {
        "n_questions": len(questions),
        "n_unanswerable": len(unanswerable),
        "metadata": build_reproducibility_metadata(config=cfg),
        "strategies": per_strategy,
        "paired_tests": stats_tests,
    }
    if unanswerable:
        report["abstention_calibration"] = run_abstention_benchmark(
            questions_path, doc_index, reranker=reranker, config=cfg
        )
    return report


def format_retrieval_markdown(report: Dict[str, Any]) -> str:
    header_meta = f"**Questions evaluated:** {report['n_questions']} (0 LLM API calls)"
    if report.get("n_unanswerable"):
        header_meta += f" | **Unanswerable evaluated:** {report['n_unanswerable']}"
    if report.get("dataset"):
        header_meta = (
            f"**Dataset:** `{report['dataset']}`  \n"
            f"**Corpus:** {report.get('n_docs', '-')} unique docs / {report.get('n_chunks', '-')} chunks  \n"
            + header_meta
        )

    lines = ["# Offline Document Retrieval Benchmark", "", header_meta]

    meta = report.get("metadata")
    if meta:
        lines += [
            "",
            "## Reproducibility Metadata",
            "",
            f"- **Git SHA:** `{meta.get('git_sha', 'unknown')}` | **Timestamp (UTC):** `{meta.get('timestamp_utc', '-')}` | **Device:** `{meta.get('device', '-')}`",
            f"- **Embedding model:** `{meta.get('embedding_model', '-')}` | **Reranker:** `{meta.get('reranker_model', '-')}` (`use_reranker={meta.get('use_reranker')}`)",
            (
                f"- **Params:** `chunk_max_chars={meta.get('chunk_max_chars')}`, "
                f"`dense_top_k={meta.get('dense_top_k')}`, `bm25_top_k={meta.get('bm25_top_k')}`, "
                f"`rrf_k={meta.get('rrf_k')}`, `rrf_top_k={meta.get('rrf_top_k')}`, "
                f"`rerank_top_k={meta.get('rerank_top_k')}`, `rerank_min_score={meta.get('rerank_min_score')}`, "
                f"`abstention_min_score={meta.get('abstention_min_score')}`, `seed={meta.get('seed')}`"
            ),
        ]

    prod_k = meta.get("rerank_top_k") if meta else None
    prod_col = f"Recall@{prod_k}" if prod_k is not None else "Recall@k"
    lines += [
        "",
        f"| Strategy | Recall@1 | Recall@3 | {prod_col} | Recall@5 | MRR | nDCG@5 | p50 (ms) | p95 (ms) | p99 (ms) | False Abstain | Abstain Recall | Abstain F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["strategies"].items():
        p50 = m.get("p50_latency_ms", m.get("median_latency_ms", 0.0))
        p95 = m.get("p95_latency_ms", p50)
        p99 = m.get("p99_latency_ms", p50)
        r_prod = m.get("recall_at_rerank_top_k")
        r_prod_str = f"{r_prod:.3f}" if r_prod is not None else "-"
        ndcg5 = m.get("ndcg_at_5", 0.0)
        far_str = f"{m['false_abstention_rate']:.3f}" if m.get("false_abstention_rate") is not None else "-"
        ar_str = f"{m['abstention_recall']:.3f}" if m.get("abstention_recall") is not None else "-"
        af1_str = f"{m['abstention_f1']:.3f}" if m.get("abstention_f1") is not None else "-"
        lines.append(
            f"| `{name}` | {m['recall_at_1']:.3f} | {m['recall_at_3']:.3f} | {r_prod_str} | "
            f"{m['recall_at_5']:.3f} | {m['mrr']:.3f} | {ndcg5:.3f} | {p50:.1f} | {p95:.1f} | {p99:.1f} | "
            f"{far_str} | {ar_str} | {af1_str} |"
        )
    lines += [
        "",
        "## Paired Statistical Tests (Exact McNemar / Wilcoxon Two-Sided + Holm-Bonferroni)",
        "",
        "| Metric | Test | n | Control | Treatment | Delta | p | p_Holm | Effect r | 95% CI | Significant |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for t in report["paired_tests"]:
        test_label = t.get("test", "wilcoxon")
        if "error" in t:
            lines.append(f"| `{t['metric']}` | `{test_label}` | {t['n']} | - | - | - | - | - | - | - | {t['error']} |")
            continue
        lines.append(
            f"| `{t['metric']}` | `{test_label}` | {t['n']} | {t['mean_control']:.3f} | {t['mean_treatment']:.3f} | "
            f"{t['mean_delta']:+.3f} | {t['p_value']:.4f} | {t['p_value_holm']:.4f} | "
            f"{t['effect_size_r']:.3f} | {t['ci_95']} | {'YES' if t['significant'] else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


def _values_match(actual: Any, expected: Any, *, rel_tol: float = 1e-6, abs_tol: float = 1e-2) -> bool:
    """Compare SQL actual result against expected ground truth with numeric/string/collection tolerance."""
    if expected is None:
        return actual is None
    if actual is None:
        return False

    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(actual) == bool(expected)

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol)

    if isinstance(expected, str):
        return str(actual).strip().lower() == expected.strip().lower()

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_match(actual[k], expected[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in expected)

    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False
        return all(_values_match(a, e, rel_tol=rel_tol, abs_tol=abs_tol) for a, e in zip(actual, expected))

    return actual == expected


def _extract_sql_actual(res: Dict[str, Any], expected: Any) -> Any:
    cols = res.get("columns") or []
    rows = res.get("rows") or []
    if not rows:
        return None if expected is None else []
    if len(rows) == 1 and len(cols) == 1 and not isinstance(expected, list):
        return rows[0][0]
    if len(rows) == 1 and isinstance(expected, dict):
        return dict(zip(cols, rows[0]))
    if len(rows) == 1 and not isinstance(expected, list):
        return dict(zip(cols, rows[0]))
    if isinstance(expected, list) and expected and isinstance(expected[0], dict):
        return [dict(zip(cols, r)) for r in rows]
    return [r[0] for r in rows]


def verify_sql_references(questions_path: Path, tables_db_path: Path) -> List[Dict[str, Any]]:
    """Execute every SQL reference query in read-only mode and validate actual == expected_answer."""
    sql_qs = [q for q in json.loads(Path(questions_path).read_text(encoding="utf-8")) if q["category"] == "sql"]
    out: List[Dict[str, Any]] = []
    for item in sql_qs:
        expected = item.get("expected_answer")
        try:
            res = execute_readonly(tables_db_path, item["reference_sql"])
            actual = _extract_sql_actual(res, expected)
            passed = _values_match(actual, expected)
            error = None if passed else f"Mismatch: actual={actual!r} != expected={expected!r}"
        except Exception as exc:
            res = None
            actual = None
            passed = False
            error = str(exc)

        out.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected": expected,
                "actual": actual,
                "result": res,
                "passed": passed,
                "error": error,
            }
        )
    return out


def evaluate_router(
    questions: Sequence[Dict[str, Any]],
    available_tables: Sequence[str],
    *,
    table_columns: Optional[Mapping[str, Sequence[str]]] = None,
    doc_titles: Optional[Sequence[str]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Evaluate $0 router accuracy and confusion matrix across doc, sql, both, and unanswerable."""
    cat_map = {"doc": "docs", "docs": "docs", "sql": "sql", "both": "both", "unanswerable": "unanswerable"}
    predicted_labels = ("docs", "sql", "both")
    matrix: Dict[str, Dict[str, int]] = {
        cat: {pred: 0 for pred in predicted_labels}
        for cat in ("docs", "sql", "both", "unanswerable")
    }

    routable_total = 0
    routable_correct = 0
    all_correct = 0
    per_cat_totals: Dict[str, int] = {}
    per_cat_correct: Dict[str, int] = {}
    misclassified: List[Dict[str, Any]] = []

    for idx, item in enumerate(questions):
        raw_cat = str(item.get("category") or item.get("expected_route") or "doc").strip().lower()
        true_cat = cat_map.get(raw_cat, "docs")
        pred = route_question(
            item["question"],
            available_tables,
            table_columns=table_columns,
            doc_titles=doc_titles,
            encoder=encoder,
        )
        matrix[true_cat][pred] += 1
        per_cat_totals[true_cat] = per_cat_totals.get(true_cat, 0) + 1

        # Unanswerable queries safely avoid SQL by routing to 'docs' unless explicitly expected otherwise.
        expected_route = "docs" if true_cat == "unanswerable" else true_cat
        is_correct = pred == expected_route
        if is_correct:
            all_correct += 1
            per_cat_correct[true_cat] = per_cat_correct.get(true_cat, 0) + 1
        else:
            misclassified.append(
                {
                    "id": item.get("id", f"q_{idx}"),
                    "question": item["question"],
                    "expected": expected_route,
                    "category": true_cat,
                    "predicted": pred,
                }
            )

        if true_cat != "unanswerable":
            routable_total += 1
            if is_correct:
                routable_correct += 1

    n_total = len(questions)
    per_category = {
        cat: {
            "total": tot,
            "correct": per_cat_correct.get(cat, 0),
            "accuracy": round(per_cat_correct.get(cat, 0) / tot, 4) if tot else 0.0,
        }
        for cat, tot in per_cat_totals.items()
    }

    return {
        "n_total": n_total,
        "n_routable": routable_total,
        "accuracy": round(routable_correct / routable_total, 4) if routable_total else 0.0,
        "accuracy_with_unanswerable": round(all_correct / n_total, 4) if n_total else 0.0,
        "per_category": per_category,
        "confusion_matrix": matrix,
        "misclassified": misclassified,
    }


def _extract_numbers(text: str) -> List[float]:
    nums: List[float] = []
    for raw in _NUMBER_RE.findall(text or ""):
        try:
            nums.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return nums


def _number_in_answer(answer: str, target: float, *, rel_tol: float = 1e-4, abs_tol: float = 1e-2) -> bool:
    for val in _extract_numbers(answer):
        if math.isclose(val, target, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def _score_answer_match(answer: str, expected: Any, *, abstained: bool) -> Optional[bool]:
    """Deterministic automated exact/numeric/structured answer matcher (ignoring [N] citation markers)."""
    if expected is None:
        return None
    if abstained or not answer or not answer.strip():
        return False

    clean_answer = _CITATION_RE.sub("", answer)
    ans_norm = " ".join(fold_diacritics(clean_answer).lower().split())

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return _number_in_answer(clean_answer, float(expected))

    if isinstance(expected, dict):
        return all(_score_answer_match(clean_answer, val, abstained=False) is True for val in expected.values())

    if isinstance(expected, list):
        return all(_score_answer_match(clean_answer, elem, abstained=False) is True for elem in expected)

    exp_str = str(expected).strip()
    if not exp_str:
        return True
    exp_norm = " ".join(fold_diacritics(exp_str).lower().split())
    if exp_norm in ans_norm:
        return True

    # Verify all numbers and emails present in expected_answer appear accurately in the answer.
    exp_nums = _extract_numbers(exp_str)
    exp_emails = [e.lower() for e in _EMAIL_RE.findall(exp_str)]
    if exp_nums or exp_emails:
        nums_ok = all(_number_in_answer(clean_answer, n) for n in exp_nums)
        emails_ok = all(em in ans_norm for em in exp_emails)
        return nums_ok and emails_ok

    # Fallback: normalized content token overlap for purely textual expected answers.
    exp_tokens = {tok for tok in re.findall(r"[a-z0-9-]+", exp_norm) if len(tok) >= 4}
    ans_tokens = set(re.findall(r"[a-z0-9-]+", ans_norm))
    if not exp_tokens:
        return exp_norm in ans_norm
    return (len(exp_tokens & ans_tokens) / len(exp_tokens)) >= 0.6


def _validate_citations(answer: str, citations: Sequence[Dict[str, Any]], *, route: str, abstained: bool) -> Dict[str, Any]:
    """Verify every [N] citation in `answer` falls within valid retrieved citation bounds."""
    found = [int(m) for m in _CITATION_RE.findall(answer or "")]
    n_cits = len(citations)
    out_of_bounds = [idx for idx in found if idx < 1 or idx > n_cits]

    if abstained:
        valid = len(out_of_bounds) == 0
    elif route == "sql" and n_cits == 0:
        valid = len(out_of_bounds) == 0
    else:
        valid = len(out_of_bounds) == 0 and (len(found) > 0 if n_cits > 0 else True)

    return {
        "citations_valid": valid,
        "citation_indices": found,
        "out_of_bounds_citations": out_of_bounds,
    }


def run_qa_benchmark(
    questions_path: Path,
    assistant: HybridRagSqlAssistant,
    output_path: Optional[Path] = None,
    *,
    config: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Run end-to-end QA benchmark with deterministic answer, citation, abstention, and latency scoring."""
    cfg = config if config is not None else getattr(assistant, "config", settings)
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []

    dense_lats: List[float] = []
    full_lats: List[float] = []
    dense_matches: List[bool] = []
    full_matches: List[bool] = []
    dense_cit_valid: List[bool] = []
    full_cit_valid: List[bool] = []
    dense_ans_abstained: List[bool] = []
    dense_unans_abstained: List[bool] = []
    full_ans_abstained: List[bool] = []
    full_unans_abstained: List[bool] = []

    for q in questions:
        t0 = time.perf_counter()
        dense_res = assistant.ask(q["question"], mode="dense")
        dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dense_lats.append(dense_ms)

        t1 = time.perf_counter()
        full_res = assistant.ask(q["question"], mode="auto")
        full_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        full_lats.append(full_ms)

        expected = q.get("expected_answer")
        is_unans = q.get("category") == "unanswerable"

        d_match = _score_answer_match(dense_res.answer, expected, abstained=dense_res.abstained)
        f_match = _score_answer_match(full_res.answer, expected, abstained=full_res.abstained)
        d_cit = _validate_citations(
            dense_res.answer, dense_res.citations, route=dense_res.route, abstained=dense_res.abstained
        )
        f_cit = _validate_citations(
            full_res.answer, full_res.citations, route=full_res.route, abstained=full_res.abstained
        )

        dense_cit_valid.append(d_cit["citations_valid"])
        full_cit_valid.append(f_cit["citations_valid"])

        if is_unans:
            dense_unans_abstained.append(dense_res.abstained)
            full_unans_abstained.append(full_res.abstained)
        else:
            dense_ans_abstained.append(dense_res.abstained)
            full_ans_abstained.append(full_res.abstained)
            if d_match is not None:
                dense_matches.append(d_match)
            if f_match is not None:
                full_matches.append(f_match)

        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": expected,
                "dense_answer": dense_res.answer,
                "dense_abstained": dense_res.abstained,
                "dense_answer_match": d_match,
                "dense_citations_valid": d_cit["citations_valid"],
                "dense_latency_ms": dense_ms,
                "full_route": full_res.route,
                "full_answer": full_res.answer,
                "full_abstained": full_res.abstained,
                "full_answer_match": f_match,
                "full_citations_valid": f_cit["citations_valid"],
                "full_latency_ms": full_ms,
                "full_sql": full_res.sql_result.get("sql") if full_res.sql_result else None,
            }
        )

    summary = {
        "dense": {
            "answer_accuracy": round(sum(dense_matches) / len(dense_matches), 4) if dense_matches else 0.0,
            "citation_validity_rate": round(sum(dense_cit_valid) / len(dense_cit_valid), 4) if dense_cit_valid else 0.0,
            **compute_abstention_metrics(dense_ans_abstained, dense_unans_abstained),
            **compute_latency_percentiles(dense_lats),
        },
        "full": {
            "answer_accuracy": round(sum(full_matches) / len(full_matches), 4) if full_matches else 0.0,
            "citation_validity_rate": round(sum(full_cit_valid) / len(full_cit_valid), 4) if full_cit_valid else 0.0,
            **compute_abstention_metrics(full_ans_abstained, full_unans_abstained),
            **compute_latency_percentiles(full_lats),
        },
    }

    payload = {
        "n_questions": len(rows),
        "metadata": build_reproducibility_metadata(config=cfg),
        "summary": summary,
        "results": rows,
    }
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
