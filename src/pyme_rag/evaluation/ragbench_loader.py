"""Offline enterprise retrieval benchmark loader using galileo-ai/ragbench (zero LLM API calls)."""
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import statistics
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from pyme_rag.config import settings
from pyme_rag.evaluation.benchmark import compute_retrieval_metrics
from pyme_rag.evaluation.statistics import apply_holm, compare_paired
from pyme_rag.ingestion.doc_loader import Chunk, chunk_markdown_sections
from pyme_rag.retrieval.doc_index import HybridDocIndex
from pyme_rag.retrieval.reranker import CrossEncoderReranker

_LEADING_DIGITS_RE = re.compile(r"^(\d+)")


def extract_gold_doc_indices(sentence_keys: Iterable[str]) -> List[int]:
    """Parse RAGBench sentence keys like ['0b', '12a'] into sorted unique document indices."""
    indices = set()
    for key in sentence_keys or []:
        m = _LEADING_DIGITS_RE.match(str(key).strip())
        if m:
            indices.add(int(m.group(1)))
    return sorted(indices)


def any_gold_rank(expected_docs: Iterable[str], hits: List[Dict[str, Any]]) -> Optional[int]:
    """Earliest 1-based rank matching any gold doc_id in `expected_docs`, or None if absent."""
    targets = {str(d).lower().replace(".md", "").strip() for d in expected_docs if d}
    if not targets:
        return None
    for rank, item in enumerate(hits, start=1):
        cid = str(item.get("doc_id") or item.get("filename") or "").lower().replace(".md", "").strip()
        if cid in targets:
            return rank
    return None


def build_ragbench_retrieval_set(
    rows: Iterable[Dict[str, Any]],
    *,
    subset: str = "techqa",
    max_questions: Optional[int] = 100,
    max_chars: Optional[int] = None,
) -> Tuple[List[Chunk], List[Dict[str, Any]], int]:
    """Deduplicate documents & questions from RAGBench rows into chunks + gold-annotated queries."""
    chunk_limit = settings.chunk_max_chars if max_chars is None else max_chars
    doc_hash_to_id: Dict[str, str] = {}
    all_chunks: List[Chunk] = []
    questions_by_norm: Dict[str, Dict[str, Any]] = {}

    for row_idx, row in enumerate(rows):
        docs = row.get("documents") or []
        q_text = str(row.get("question") or "").strip()
        if not q_text or not docs:
            continue

        row_doc_ids: List[str] = []
        for doc_text in docs:
            clean = str(doc_text or "").strip()
            if not clean:
                row_doc_ids.append("")
                continue
            digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:12]
            if digest not in doc_hash_to_id:
                doc_id = f"{subset}_{digest}"
                doc_hash_to_id[digest] = doc_id
                all_chunks.extend(
                    chunk_markdown_sections(clean, doc_id=doc_id, filename=f"{doc_id}.txt", max_chars=chunk_limit)
                )
            row_doc_ids.append(doc_hash_to_id[digest])

        gold_indices = extract_gold_doc_indices(row.get("all_relevant_sentence_keys") or [])
        gold_ids = list(
            dict.fromkeys(row_doc_ids[i] for i in gold_indices if 0 <= i < len(row_doc_ids) and row_doc_ids[i])
        )
        if not gold_ids:
            continue

        norm_q = " ".join(q_text.lower().split())
        existing = questions_by_norm.get(norm_q)
        if existing is not None:
            existing["expected_docs"] = list(dict.fromkeys(existing["expected_docs"] + gold_ids))
            continue

        questions_by_norm[norm_q] = {
            "id": str(row.get("id") or f"{subset}_{row_idx}"),
            "question": q_text,
            "expected_docs": gold_ids,
        }

    questions = list(questions_by_norm.values())
    if max_questions is not None and max_questions > 0:
        questions = questions[:max_questions]
    return all_chunks, questions, len(doc_hash_to_id)


def load_ragbench_retrieval_set(
    subset: str = "techqa",
    split: str = "test",
    max_questions: Optional[int] = 100,
) -> Tuple[List[Chunk], List[Dict[str, Any]], int]:
    """Download a RAGBench subset split from Hugging Face and build the deduplicated corpus + queries."""
    import datasets

    ds = datasets.load_dataset("galileo-ai/ragbench", subset, split=split)
    return build_ragbench_retrieval_set(ds, subset=subset, max_questions=max_questions)


def pack_sentences_into_chunks(
    doc_sentences: Iterable[Iterable[str]],
    *,
    doc_id: str,
    max_chars: int = 500,
) -> Tuple[List[Chunk], Dict[str, Set[str]]]:
    """Pack RAGBench [sent_key, sent_text] pairs into chunks and track sentence keys per chunk."""
    chunks: List[Chunk] = []
    chunk_keys: Dict[str, Set[str]] = {}
    buf_texts: List[str] = []
    buf_keys: Set[str] = set()
    buf_len = 0

    def _flush() -> None:
        nonlocal buf_texts, buf_keys, buf_len
        if not buf_texts:
            return
        idx = len(chunks)
        cid = f"{doc_id}::chunk_{idx}"
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc_id,
                filename=f"{doc_id}.txt",
                section="contract",
                page=None,
                chunk_index=idx,
                text=" ".join(buf_texts),
            )
        )
        chunk_keys[cid] = set(buf_keys)
        buf_texts, buf_keys, buf_len = [], set(), 0

    for pair in doc_sentences or []:
        pair_list = list(pair)
        if len(pair_list) < 2:
            continue
        s_key = str(pair_list[0]).strip()
        s_txt = str(pair_list[1] or "").strip()
        if not s_txt:
            continue
        extra = len(s_txt) + (1 if buf_texts else 0)
        if buf_texts and buf_len + extra > max_chars:
            _flush()
        buf_texts.append(s_txt)
        if s_key:
            buf_keys.add(s_key)
        buf_len += len(s_txt) + (1 if len(buf_texts) > 1 else 0)

    _flush()
    return chunks, chunk_keys


def any_gold_chunk_rank(
    gold_keys: Set[str],
    hits: List[Dict[str, Any]],
    chunk_key_map: Dict[str, Set[str]],
) -> Optional[int]:
    """Earliest 1-based rank whose chunk contains at least one gold sentence key."""
    if not gold_keys:
        return None
    for rank, item in enumerate(hits, start=1):
        keys = chunk_key_map.get(item.get("chunk_id", ""), set())
        if keys & gold_keys:
            return rank
    return None


def _select_within_doc_rows(
    rows: Iterable[Dict[str, Any]], max_questions: int
) -> Dict[str, Dict[str, Any]]:
    """Group up to `max_questions` deduplicated (contract, question) items by contract hash."""
    seen_pairs: Set[Tuple[str, str]] = set()
    grouped: Dict[str, Dict[str, Any]] = {}
    selected = 0

    for row in rows:
        if max_questions > 0 and selected >= max_questions:
            break
        q_text = str(row.get("question") or "").strip()
        doc_sents_list = row.get("documents_sentences") or []
        rel_keys = {str(k).strip() for k in (row.get("all_relevant_sentence_keys") or []) if str(k).strip()}
        if not q_text or not doc_sents_list or not rel_keys:
            continue
        doc_sents = doc_sents_list[0]
        if not doc_sents:
            continue
        present_keys = {str(p[0]).strip() for p in doc_sents if len(p) >= 2}
        valid_gold = rel_keys & present_keys
        if not valid_gold:
            continue

        docs = row.get("documents") or []
        raw_key = str(docs[0]) if docs else " ".join(str(p[1]) for p in doc_sents if len(p) >= 2)
        doc_hash = hashlib.sha1(raw_key.strip().encode("utf-8")).hexdigest()[:12]
        pair_key = (doc_hash, " ".join(q_text.lower().split()))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        entry = grouped.setdefault(doc_hash, {"doc_sents": doc_sents, "queries": []})
        entry["queries"].append({"question": q_text, "gold_keys": valid_gold})
        selected += 1

    return grouped


def run_within_doc_retrieval_benchmark(
    subset: str = "cuad",
    split: str = "test",
    max_questions: int = 100,
    reranker: Optional[CrossEncoderReranker] = None,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Evaluate clause-level retrieval within each long document (e.g. CUAD legal contracts)."""
    if rows is None:
        import datasets

        rows = datasets.load_dataset("galileo-ai/ragbench", subset, split=split)

    grouped = _select_within_doc_rows(rows, max_questions=max_questions)
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(settings.embedding_model)
    reranker = reranker or CrossEncoderReranker()

    strategy_names = ("dense", "bm25", "hybrid_rrf", "hybrid_reranked")
    ranks_by_strat: Dict[str, List[Optional[int]]] = defaultdict(list)
    lats_by_strat: Dict[str, List[float]] = defaultdict(list)
    total_chunks = 0
    warmed_up = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for doc_hash, bundle in grouped.items():
            doc_id = f"{subset}_{doc_hash}"
            chunks, chunk_keys = pack_sentences_into_chunks(
                bundle["doc_sents"], doc_id=doc_id, max_chars=settings.chunk_max_chars
            )
            if not chunks:
                continue
            total_chunks += len(chunks)
            with HybridDocIndex(db_path=tmp_root / f"{doc_id}.db", encoder=encoder) as idx:
                idx.index_chunks(chunks)

                strategies: Dict[str, Callable[[str], List[Dict[str, Any]]]] = {
                    "dense": lambda q, _i=idx: _i.search_dense(q, top_k=5),
                    "bm25": lambda q, _i=idx: _i.search_bm25(q, top_k=5),
                    "hybrid_rrf": lambda q, _i=idx: _i.search_hybrid(q, dense_top_k=15, bm25_top_k=15, top_k=5),
                    "hybrid_reranked": lambda q, _i=idx: reranker.rerank(
                        q,
                        _i.search_hybrid(q, dense_top_k=15, bm25_top_k=15, top_k=20),
                        top_k=5,
                        strict_floor=False,
                    ),
                }

                if not warmed_up and bundle["queries"]:
                    q0 = bundle["queries"][0]["question"]
                    for fn in strategies.values():
                        fn(q0)
                    warmed_up = True

                for item in bundle["queries"]:
                    q = item["question"]
                    gold = item["gold_keys"]
                    for name in strategy_names:
                        t0 = time.perf_counter()
                        hits = strategies[name](q)
                        lats_by_strat[name].append((time.perf_counter() - t0) * 1000.0)
                        ranks_by_strat[name].append(any_gold_chunk_rank(gold, hits, chunk_keys))

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    raw_r5: Dict[str, List[float]] = {}
    for name in strategy_names:
        ranks = ranks_by_strat[name]
        metrics = compute_retrieval_metrics(ranks)
        lats = lats_by_strat[name]
        metrics["median_latency_ms"] = round(statistics.median(lats), 2) if lats else 0.0
        per_strategy[name] = metrics
        raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
        raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
        raw_r5[name] = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]

    stats_tests = apply_holm(
        [
            compare_paired(raw_rr["dense"], raw_rr["hybrid_reranked"], "mrr_dense_vs_hybrid_ce"),
            compare_paired(raw_r1["dense"], raw_r1["hybrid_reranked"], "recall1_dense_vs_hybrid_ce"),
            compare_paired(raw_r5["dense"], raw_r5["hybrid_reranked"], "recall5_dense_vs_hybrid_ce"),
            compare_paired(raw_rr["bm25"], raw_rr["hybrid_reranked"], "mrr_bm25_vs_hybrid_ce"),
            compare_paired(raw_rr["dense"], raw_rr["hybrid_rrf"], "mrr_dense_vs_hybrid_rrf"),
        ]
    )

    n_questions = len(ranks_by_strat["dense"])
    return {
        "dataset": f"galileo-ai/ragbench ({subset}/{split}, within-contract clauses)",
        "n_docs": len(grouped),
        "n_chunks": total_chunks,
        "n_questions": n_questions,
        "strategies": per_strategy,
        "paired_tests": stats_tests,
    }


def run_ragbench_retrieval_benchmark(
    subset: str = "techqa",
    split: str = "test",
    max_questions: int = 100,
    db_path: Optional[Path] = None,
    reranker: Optional[CrossEncoderReranker] = None,
) -> Dict[str, Any]:
    """Index the corpus locally and evaluate Dense, BM25, Hybrid RRF, and Hybrid + CE."""
    if subset.lower() == "cuad":
        return run_within_doc_retrieval_benchmark(
            subset=subset, split=split, max_questions=max_questions, reranker=reranker
        )
    chunks, questions, n_docs = load_ragbench_retrieval_set(subset=subset, split=split, max_questions=max_questions)
    target_db = Path(db_path) if db_path else (settings.storage_dir / f"ragbench_{subset}.db")
    reranker = reranker or CrossEncoderReranker()

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    raw_r5: Dict[str, List[float]] = {}

    with HybridDocIndex(db_path=target_db) as doc_index:
        if doc_index.count() != len(chunks):
            doc_index.index_chunks(chunks)

        strategies: Dict[str, Callable[[str], List[Dict[str, Any]]]] = {
            "dense": lambda q: doc_index.search_dense(q, top_k=5),
            "bm25": lambda q: doc_index.search_bm25(q, top_k=5),
            "hybrid_rrf": lambda q: doc_index.search_hybrid(q, dense_top_k=15, bm25_top_k=15, top_k=5),
            "hybrid_reranked": lambda q: reranker.rerank(
                q,
                doc_index.search_hybrid(q, dense_top_k=15, bm25_top_k=15, top_k=20),
                top_k=5,
                strict_floor=False,
            ),
        }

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
                ranks.append(any_gold_rank(item["expected_docs"], hits))

            metrics = compute_retrieval_metrics(ranks)
            metrics["median_latency_ms"] = round(statistics.median(latencies), 2) if latencies else 0.0
            per_strategy[name] = metrics
            raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
            raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
            raw_r5[name] = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]

    stats_tests = apply_holm(
        [
            compare_paired(raw_rr["dense"], raw_rr["hybrid_reranked"], "mrr_dense_vs_hybrid_ce"),
            compare_paired(raw_r1["dense"], raw_r1["hybrid_reranked"], "recall1_dense_vs_hybrid_ce"),
            compare_paired(raw_r5["dense"], raw_r5["hybrid_reranked"], "recall5_dense_vs_hybrid_ce"),
            compare_paired(raw_rr["bm25"], raw_rr["hybrid_reranked"], "mrr_bm25_vs_hybrid_ce"),
        ]
    )

    return {
        "dataset": f"galileo-ai/ragbench ({subset}/{split})",
        "n_docs": n_docs,
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "strategies": per_strategy,
        "paired_tests": stats_tests,
    }
