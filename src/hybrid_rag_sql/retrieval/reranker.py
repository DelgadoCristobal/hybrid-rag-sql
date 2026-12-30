"""Cross-Encoder reranker with strict relevance floor for honest abstention."""
import logging
import threading
from typing import Any, Dict, List, Optional

from hybrid_rag_sql.config import Settings, settings

logger = logging.getLogger(__name__)
_ENCODER_CACHE: Dict[str, Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()
_MAX_VALID_TOKEN_LIMIT = 100_000
_CHARS_PER_TOKEN = 3


def _default_reranker_encoder(model_name: str):
    with _ENCODER_CACHE_LOCK:
        if model_name not in _ENCODER_CACHE:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            _ENCODER_CACHE[model_name] = CrossEncoder(model_name, device=device)
        return _ENCODER_CACHE[model_name]


class CrossEncoderReranker:
    """Lazy-loading Cross-Encoder reranker with injectable encoder and Settings config."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        encoder: Any = None,
        *,
        config: Optional[Settings] = None,
    ):
        self.config = config if config is not None else settings
        self.model_name = model_name or self.config.reranker_model
        self._encoder = encoder
        self._lock = threading.Lock()

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        with self._lock:
            if self._encoder is None:
                self._encoder = _default_reranker_encoder(self.model_name)
            return self._encoder

    def _resolve_max_chars(self, encoder: Any) -> int:
        """Derive safe character cap from tokenizer.model_max_length (3 chars/token) or config.rerank_max_chars."""
        fallback = max(1, int(self.config.rerank_max_chars))
        tokenizer = getattr(encoder, "tokenizer", None)
        model_max_len = getattr(tokenizer, "model_max_length", None) if tokenizer is not None else None
        if (
            isinstance(model_max_len, int)
            and not isinstance(model_max_len, bool)
            and 0 < model_max_len <= _MAX_VALID_TOKEN_LIMIT
        ):
            return max(1, model_max_len * _CHARS_PER_TOKEN)
        return fallback

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        strict_floor: bool = False,
    ) -> List[Dict[str, Any]]:
        """Score and sort candidates. With `strict_floor=True`, returns [] when all are below `min_score`."""
        if not candidates:
            return []
        limit = max(1, int(self.config.rerank_top_k if top_k is None else top_k))
        floor = self.config.rerank_min_score if min_score is None else min_score

        encoder = self._get_encoder()
        max_chars = self._resolve_max_chars(encoder)
        texts: List[str] = []
        for c in candidates:
            raw_text = str(c.get("text", ""))
            if len(raw_text) > max_chars:
                logger.debug(
                    "Truncated reranker candidate text for doc_id=%s from %d to %d chars (model=%s).",
                    c.get("doc_id", "<unknown>"),
                    len(raw_text),
                    max_chars,
                    self.model_name,
                )
                texts.append(raw_text[:max_chars])
            else:
                texts.append(raw_text)

        scores = encoder.predict([(query, t) for t in texts], batch_size=32)

        scored: List[Dict[str, Any]] = []
        seen_text = set()
        for item, score in sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True):
            txt = item.get("text", "")
            if txt in seen_text:
                continue
            seen_text.add(txt)
            copy = dict(item)
            copy["rerank_score"] = round(float(score), 4)
            scored.append(copy)

        above_floor = [c for c in scored if c["rerank_score"] >= floor]
        if above_floor:
            return above_floor[:limit]
        return [] if strict_floor else scored[:limit]
