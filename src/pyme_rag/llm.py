"""Minimal LiteLLM wrapper with single transient retry and deterministic defaults."""
import logging
import random
import time
from typing import Optional

from pyme_rag.config import settings

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("429", "503", "ratelimit", "resource_exhausted", "unavailable", "timeout", "overloaded")


class LLMClient:
    """Thin provider-agnostic LLM client (gemini/, ollama/, groq/, openai/)."""

    def __init__(self, model: Optional[str] = None, max_retries: int = 3, timeout: float = 60.0):
        self.model = model or settings.llm_model
        self.max_retries = max(1, int(max_retries))
        self.timeout = timeout
        self._litellm = None

    def _get_litellm(self):
        if self._litellm is None:
            import litellm

            self._litellm = litellm
        return self._litellm

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self.timeout,
        }
        if self.model.startswith("ollama/"):
            kwargs["api_base"] = settings.ollama_api_base.rstrip("/")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._get_litellm().completion(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise ValueError("LLM returned empty content.")
                return text
            except Exception as exc:
                last_err = exc
                is_transient = any(m in str(exc).lower() for m in _TRANSIENT_MARKERS)
                if not is_transient or attempt >= self.max_retries - 1:
                    raise
                wait_s = 2.0 * (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning("Transient LLM error (attempt %d/%d): %s. Retrying in %.1fs...", attempt + 1, self.max_retries, str(exc)[:120], wait_s)
                time.sleep(wait_s)

        raise RuntimeError(f"LLM failed after {self.max_retries} attempts: {last_err}")
