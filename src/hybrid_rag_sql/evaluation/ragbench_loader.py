"""Offline enterprise retrieval benchmark loader using galileo-ai/ragbench (zero LLM API calls)."""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
import sqlite3
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from hybrid_rag_sql.config import Settings, settings
from hybrid_rag_sql.evaluation.benchmark import (
    build_paired_retrieval_tests,
    build_reproducibility_metadata,
    compute_abstention_metrics,
    compute_latency_percentiles,
    compute_retrieval_metrics,
)
from hybrid_rag_sql.ingestion.doc_loader import Chunk, chunk_markdown_sections
from hybrid_rag_sql.retrieval.doc_index import HybridDocIndex, compute_hybrid_confidence
from hybrid_rag_sql.retrieval.reranker import CrossEncoderReranker
from hybrid_rag_sql.retrieval.sqlite_store import INDEX_SCHEMA_VERSION

_LEADING_DIGITS_RE = re.compile(r"^(\d+)")
RAGBENCH_CACHE_SCHEMA_VERSION = INDEX_SCHEMA_VERSION


def ragbench_cache_key(
    subset: str,
    split: str,
    embedding_model: str,
    chunk_max_chars: int,
    schema_version: str = RAGBENCH_CACHE_SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 cache key over all corpus/index-defining parameters."""
    payload = json.dumps(
        [
            str(subset).strip().lower(),
            str(split).strip().lower(),
            str(embedding_model).strip(),
            int(chunk_max_chars),
            str(schema_version).strip(),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _sanitize_slug(val: str) -> str:
    """Convert an arbitrary subset/split string into a safe ASCII filename slug."""
    return re.sub(r"[^a-z0-9_-]+", "_", str(val or "").strip().lower()).strip("_") or "default"


def default_ragbench_db_path(
    subset: str,
    split: str,
    *,
    config: Optional[Settings] = None,
    schema_version: str = RAGBENCH_CACHE_SCHEMA_VERSION,
) -> Path:
    """Build the default cache-keyed SQLite DB path for a RAGBench subset/split/config."""
    cfg = config if config is not None else settings
    key = ragbench_cache_key(
        subset=subset,
        split=split,
        embedding_model=cfg.embedding_model,
        chunk_max_chars=cfg.chunk_max_chars,
        schema_version=schema_version,
    )
    subset_slug = _sanitize_slug(subset)
    split_slug = _sanitize_slug(split)
    root = cfg.storage_dir.resolve()
    target = (cfg.storage_dir / f"ragbench_{subset_slug}_{split_slug}_{key}.db").resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Resolved RAGBench DB path escapes storage_dir: {target}")
    return target


def _compute_corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    """Compute a deterministic SHA-256 fingerprint over sorted chunk identities and content."""
    hasher = hashlib.sha256()
    for ch in sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index, c.chunk_id)):
        hasher.update(f"{ch.doc_id}\0{ch.chunk_id}\0".encode("utf-8"))
        hasher.update(ch.text.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()


def _wipe_index_files(db_path: Path, *, allowed_root: Optional[Path] = None) -> None:
    """Remove a SQLite DB along with its WAL/SHM and memmap vector sidecar files."""
    base = Path(db_path).resolve()
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if not base.is_relative_to(root):
            raise ValueError(f"Refusing to wipe index outside storage root: {base}")
    candidates = [
        base,
        base.parent / f"{base.name}-wal",
        base.parent / f"{base.name}-shm",
        base.parent / f"{base.stem}.vectors.f16",
        base.parent / f"{base.stem}.vectors.meta.json",
    ]
    for path in candidates:
        if path.exists():
            path.unlink()


def _is_ragbench_cache_compatible(
    db_path: Path,
    expected_meta: Dict[str, str],
    expected_chunk_count: int,
) -> bool:
    """Verify via `index_meta`, chunk count, and vector sidecars that cached RAGBench DB is valid."""
    base = Path(db_path)
    vec_file = base.parent / f"{base.stem}.vectors.f16"
    meta_file = base.parent / f"{base.stem}.vectors.meta.json"
    if not (base.exists() and vec_file.exists() and meta_file.exists()):
        return False

    try:
        with closing(sqlite3.connect(base, timeout=5.0)) as conn:
            with closing(conn.execute("SELECT key, value FROM index_meta")) as cur:
                stored_meta = {str(k): str(v) for k, v in cur.fetchall()}
            with closing(conn.execute("SELECT COUNT(*) FROM chunks")) as cur:
                stored_count = int(cur.fetchone()[0])
    except sqlite3.Error:
        return False

    if stored_count != int(expected_chunk_count):
        return False
    for k, expected_val in expected_meta.items():
        if stored_meta.get(k) != str(expected_val):
            return False
    return True


def extract_gold_doc_indices(sentence_keys: Iterable[str]) -> List[int]:
    """Parse RAGBench sentence keys like ['0b', '12a'] into sorted unique document indices."""
    indices = set()
    for key in sentence_keys or []:
        m = _LEADING_DIGITS_RE.match(str(key).strip())
        if m:
            indices.add(int(m.group(1)))
    return sorted(indices)


def any_gold_rank(expected_docs: Iterable[str], hits: List[Dict[str, Any]]) -> Optional[int]:
    """Earliest 1-based rank matching any gold doc_id in `expected_docs` with multi-extension normalization."""
    exact_targets: Set[str] = set()
    stem_targets: Set[str] = set()
    no_ext_targets: Set[str] = set()

    for raw_doc in expected_docs or ():
        t = str(raw_doc or "").replace("\\", "/").strip().lower()
        if not t:
            continue
        exact_targets.add(t)
        tp = PurePosixPath(t)
        if not tp.suffix:
            no_ext_targets.add(t)
            if "/" not in t:
                stem_targets.add(t)

    if not exact_targets:
        return None

    for rank, item in enumerate(hits, start=1):
        cid = str(item.get("doc_id") or item.get("filename") or "").replace("\\", "/").strip().lower()
        if not cid:
            continue
        if cid in exact_targets:
            return rank
        cp = PurePosixPath(cid)
        if cp.with_suffix("").as_posix() in no_ext_targets:
            return rank
        if cp.stem in stem_targets:
            return rank
    return None


def build_ragbench_retrieval_set(
    rows: Iterable[Dict[str, Any]],
    *,
    subset: str = "techqa",
    max_questions: Optional[int] = 100,
    max_chars: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Chunk], List[Dict[str, Any]], int]:
    """Deduplicate documents & questions from RAGBench rows and deterministically shuffle before slicing."""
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
    if len(questions) > 1:
        random.Random(seed).shuffle(questions)
    if max_questions is not None and max_questions > 0:
        questions = questions[:max_questions]
    return all_chunks, questions, len(doc_hash_to_id)


def load_ragbench_retrieval_set(
    subset: str = "techqa",
    split: str = "test",
    max_questions: Optional[int] = 100,
    *,
    max_chars: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Chunk], List[Dict[str, Any]], int]:
    """Download a RAGBench subset split from Hugging Face and build the deduplicated corpus + queries."""
    import datasets

    ds = datasets.load_dataset("galileo-ai/ragbench", subset, split=split)
    return build_ragbench_retrieval_set(
        ds,
        subset=subset,
        max_questions=max_questions,
        max_chars=max_chars,
        seed=seed,
    )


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
    rows: Iterable[Dict[str, Any]],
    max_questions: int,
    *,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Collect deduplicated (contract, question) items, deterministically shuffle, slice, and group by doc_hash."""
    seen_pairs: Set[Tuple[str, str]] = set()
    doc_sents_by_hash: Dict[str, Any] = {}
    items: List[Dict[str, Any]] = []

    for row in rows:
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

        doc_sents_by_hash.setdefault(doc_hash, doc_sents)
        items.append({"doc_hash": doc_hash, "question": q_text, "gold_keys": valid_gold})

    if len(items) > 1:
        random.Random(seed).shuffle(items)
    if max_questions is not None and max_questions > 0:
        items = items[:max_questions]

    grouped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        dh = item["doc_hash"]
        entry = grouped.setdefault(dh, {"doc_sents": doc_sents_by_hash[dh], "queries": []})
        entry["queries"].append({"question": item["question"], "gold_keys": item["gold_keys"]})
    return grouped


def run_within_doc_retrieval_benchmark(
    subset: str = "cuad",
    split: str = "test",
    max_questions: int = 100,
    reranker: Optional[CrossEncoderReranker] = None,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    encoder: Any = None,
    *,
    config: Optional[Settings] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate clause-level retrieval within each long document using cluster bootstrap grouped by doc_hash."""
    cfg = config if config is not None else settings
    if rows is None:
        import datasets

        rows = datasets.load_dataset("galileo-ai/ragbench", subset, split=split)

    grouped = _select_within_doc_rows(rows, max_questions=max_questions, seed=seed)
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(cfg.embedding_model)
    reranker = reranker or CrossEncoderReranker(config=cfg)

    strategy_names = (
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_rrf_floor",
        "hybrid_reranked",
        "hybrid_reranked_floor",
    )
    floor_strategies = {"hybrid_rrf_floor", "hybrid_reranked_floor"}

    ranks_by_strat: Dict[str, List[Optional[int]]] = defaultdict(list)
    lats_by_strat: Dict[str, List[float]] = defaultdict(list)
    abstained_by_strat: Dict[str, List[bool]] = defaultdict(list)
    query_doc_hashes: List[str] = []
    total_chunks = 0
    warmed_up = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for doc_hash, bundle in grouped.items():
            doc_id = f"{subset}_{doc_hash}"
            chunks, chunk_keys = pack_sentences_into_chunks(
                bundle["doc_sents"], doc_id=doc_id, max_chars=cfg.chunk_max_chars
            )
            if not chunks:
                continue
            total_chunks += len(chunks)
            with HybridDocIndex(db_path=tmp_root / f"{doc_id}.db", encoder=encoder, config=cfg) as idx:
                idx.index_chunks(chunks)

                strategies: Dict[str, Callable[[str], List[Dict[str, Any]]]] = {
                    "dense": lambda q, _i=idx: _i.search_dense(q, top_k=cfg.dense_top_k),
                    "bm25": lambda q, _i=idx: _i.search_bm25(q, top_k=cfg.bm25_top_k),
                    "hybrid_rrf": lambda q, _i=idx: _i.search_hybrid(
                        q,
                        dense_top_k=cfg.dense_top_k,
                        bm25_top_k=cfg.bm25_top_k,
                        rrf_k=cfg.rrf_k,
                        top_k=cfg.rrf_top_k,
                    ),
                    "hybrid_rrf_floor": lambda q, _i=idx: [
                        c
                        for c in _i.search_hybrid(
                            q,
                            dense_top_k=cfg.dense_top_k,
                            bm25_top_k=cfg.bm25_top_k,
                            rrf_k=cfg.rrf_k,
                            top_k=cfg.rrf_top_k,
                        )
                        if float(c.get("confidence", compute_hybrid_confidence(c, rrf_k=cfg.rrf_k)))
                        >= cfg.abstention_min_score
                    ][: cfg.rerank_top_k],
                    "hybrid_reranked": lambda q, _i=idx: reranker.rerank(
                        q,
                        _i.search_hybrid(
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
                    "hybrid_reranked_floor": lambda q, _i=idx: reranker.rerank(
                        q,
                        _i.search_hybrid(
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

                if not warmed_up and bundle["queries"]:
                    q0 = bundle["queries"][0]["question"]
                    for fn in strategies.values():
                        fn(q0)
                    warmed_up = True

                for item in bundle["queries"]:
                    q = item["question"]
                    gold = item["gold_keys"]
                    query_doc_hashes.append(doc_hash)
                    for name in strategy_names:
                        t0 = time.perf_counter()
                        hits = strategies[name](q)
                        lats_by_strat[name].append((time.perf_counter() - t0) * 1000.0)
                        abstained_by_strat[name].append(len(hits) == 0)
                        ranks_by_strat[name].append(any_gold_chunk_rank(gold, hits, chunk_keys))

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    raw_r5: Dict[str, List[float]] = {}
    for name in strategy_names:
        ranks = ranks_by_strat[name]
        metrics: Dict[str, Any] = compute_retrieval_metrics(ranks, rerank_top_k=cfg.rerank_top_k)
        metrics.update(compute_latency_percentiles(lats_by_strat[name]))
        if name in floor_strategies:
            metrics.update(compute_abstention_metrics(abstained_by_strat[name], []))
        per_strategy[name] = metrics
        raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
        raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
        raw_r5[name] = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]

    stats_tests = build_paired_retrieval_tests(
        raw_rr, raw_r1, raw_r5, groups=query_doc_hashes, seed=seed
    )

    n_questions = len(ranks_by_strat["dense"])
    return {
        "dataset": f"galileo-ai/ragbench ({subset}/{split}, within-contract clauses)",
        "n_docs": len(grouped),
        "n_chunks": total_chunks,
        "n_questions": n_questions,
        "metadata": build_reproducibility_metadata(
            config=cfg,
            seed=seed,
            extra={"subset": subset, "split": split, "bootstrap_unit": "cluster"},
        ),
        "strategies": per_strategy,
        "paired_tests": stats_tests,
    }


def run_ragbench_retrieval_benchmark(
    subset: str = "techqa",
    split: str = "test",
    max_questions: int = 100,
    db_path: Optional[Path] = None,
    reranker: Optional[CrossEncoderReranker] = None,
    *,
    config: Optional[Settings] = None,
    seed: int = 42,
    rebuild_index: bool = False,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Index the RAGBench corpus with deterministic cache keying/invalidation and evaluate all strategies."""
    cfg = config if config is not None else settings
    if subset.lower() == "cuad":
        return run_within_doc_retrieval_benchmark(
            subset=subset,
            split=split,
            max_questions=max_questions,
            reranker=reranker,
            rows=rows,
            encoder=encoder,
            config=cfg,
            seed=seed,
        )

    if rows is not None:
        chunks, questions, n_docs = build_ragbench_retrieval_set(
            rows,
            subset=subset,
            max_questions=max_questions,
            max_chars=cfg.chunk_max_chars,
            seed=seed,
        )
    else:
        chunks, questions, n_docs = load_ragbench_retrieval_set(
            subset=subset,
            split=split,
            max_questions=max_questions,
            max_chars=cfg.chunk_max_chars,
            seed=seed,
        )

    cache_key = ragbench_cache_key(
        subset=subset,
        split=split,
        embedding_model=cfg.embedding_model,
        chunk_max_chars=cfg.chunk_max_chars,
        schema_version=RAGBENCH_CACHE_SCHEMA_VERSION,
    )
    target_db = (
        Path(db_path)
        if db_path is not None
        else default_ragbench_db_path(subset=subset, split=split, config=cfg)
    )
    corpus_sha = _compute_corpus_fingerprint(chunks)
    expected_meta = {
        "embedding_model": cfg.embedding_model,
        "ragbench_cache_key": cache_key,
        "ragbench_subset": subset.lower(),
        "ragbench_split": split.lower(),
        "chunk_max_chars": str(cfg.chunk_max_chars),
        "schema_version": RAGBENCH_CACHE_SCHEMA_VERSION,
        "ragbench_corpus_sha256": corpus_sha,
    }

    cache_hit = (not rebuild_index) and _is_ragbench_cache_compatible(target_db, expected_meta, len(chunks))
    if not cache_hit:
        _wipe_index_files(target_db, allowed_root=cfg.storage_dir if db_path is None else None)

    reranker = reranker or CrossEncoderReranker(config=cfg)

    per_strategy: Dict[str, Dict[str, Any]] = {}
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    raw_r5: Dict[str, List[float]] = {}

    with HybridDocIndex(db_path=target_db, encoder=encoder, config=cfg) as doc_index:
        if not cache_hit:
            doc_index.index_chunks(chunks)
            doc_index.document_store.set_index_meta(expected_meta)
            doc_index.optimize()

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
        floor_strategies = {"hybrid_rrf_floor", "hybrid_reranked_floor"}

        if questions:
            for fn in strategies.values():
                fn(questions[0]["question"])

        for name, fn in strategies.items():
            ranks: List[Optional[int]] = []
            latencies: List[float] = []
            abstained: List[bool] = []
            for item in questions:
                t0 = time.perf_counter()
                hits = fn(item["question"])
                latencies.append((time.perf_counter() - t0) * 1000.0)
                abstained.append(len(hits) == 0)
                ranks.append(any_gold_rank(item["expected_docs"], hits))

            metrics: Dict[str, Any] = compute_retrieval_metrics(ranks, rerank_top_k=cfg.rerank_top_k)
            metrics.update(compute_latency_percentiles(latencies))
            if name in floor_strategies:
                metrics.update(compute_abstention_metrics(abstained, []))
            per_strategy[name] = metrics
            raw_rr[name] = [(1.0 / r) if r is not None else 0.0 for r in ranks]
            raw_r1[name] = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
            raw_r5[name] = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]

    stats_tests = build_paired_retrieval_tests(raw_rr, raw_r1, raw_r5, seed=seed)

    return {
        "dataset": f"galileo-ai/ragbench ({subset}/{split})",
        "n_docs": n_docs,
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "cache_key": cache_key,
        "cache_hit": cache_hit,
        "db_path": str(target_db),
        "metadata": build_reproducibility_metadata(
            config=cfg,
            seed=seed,
            extra={"subset": subset, "split": split, "cache_key": cache_key},
        ),
        "strategies": per_strategy,
        "paired_tests": stats_tests,
    }
