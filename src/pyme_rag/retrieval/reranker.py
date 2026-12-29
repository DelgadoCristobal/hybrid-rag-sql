"""Cross-Encoder reranker with strict relevance floor for honest abstention."""
import logging
import threading
from typing import Any, Dict, List, Optional

from pyme_rag.config import settings

logger = logging.getLogger(__name__)
_ENCODER_CACHE: Dict[str, Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()


class CrossEncoderReranker:
    """Lazy-loading Cross-Encoder reranker with injectable encoder for offline tests."""

    def __init__(self, model_name: Optional[str] = None, encoder: Any = None):
        self.model_name = model_name or settings.reranker_model
        self._encoder = encoder

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        with _ENCODER_CACHE_LOCK:
            if self.model_name not in _ENCODER_CACHE:
                import torch
                from sentence_transformers import CrossEncoder

                device = "cuda" if torch.cuda.is_available() else "cpu"
                _ENCODER_CACHE[self.model_name] = CrossEncoder(self.model_name, device=device)
            self._encoder = _ENCODER_CACHE[self.model_name]
        return self._encoder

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
        limit = max(1, int(settings.rerank_top_k if top_k is None else top_k))
        floor = settings.rerank_min_score if min_score is None else min_score

        texts = [c.get("text", "")[:700] for c in candidates]
        scores = self._get_encoder().predict([(query, t) for t in texts], batch_size=32)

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
