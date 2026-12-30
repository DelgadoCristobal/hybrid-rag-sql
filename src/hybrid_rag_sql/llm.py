"""Minimal LiteLLM wrapper with configurable transient retries (default max_retries=3), secret redaction, and deterministic defaults."""
import logging
import random
import re
import time
from typing import Optional

from hybrid_rag_sql.config import settings

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("429", "503", "ratelimit", "resource_exhausted", "unavailable", "timeout", "overloaded")

_SECRET_PATTERNS = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"), "sk-[REDACTED]"),
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{6,}"), "gsk_[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{6,}"), "AIza[REDACTED]"),
    (re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^\s:/@?#]*:)[^\s/@?#]+(@)"), r"\1[REDACTED]\2"),
    (re.compile(r"(?i)([?&](?:api_?key|key|token|access_?token|auth_?token)=)[^&\s\"',;}]+"), r"\1[REDACTED]"),
    (
        re.compile(
            r"(?i)\b((?:x-(?:[a-z0-9]+-)*)?(?:api-?key|auth-?token|access-?token))([\"']?\s*[:=]\s*[\"']?)[^\s\"',;}]+"
        ),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)([\"']?(?:api_?key|access_?token|auth_?token|token|secret|password)[\"']?\s*[:=]\s*[\"']?)[^&\s\"',;}]+"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)(\bkey\s*=\s*[\"']?)[^&\s\"',;}]+"), r"\1[REDACTED]"),
)

_ABS_PATH_RE = re.compile(
    r"(?:"
    r"\\\\[A-Za-z0-9._-]+\\(?:[^\\/\r\n\"'<>|*?]+\\)*(?:[^\s\"'<>|*?,;)]*[^\s\"'<>|*?,;).:])"
    r"|[A-Za-z]:[\\/](?:[^\\/\r\n\"'<>|*?]+[\\/])*(?:[^\s\"'<>|*?,;)]*[^\s\"'<>|*?,;).:])"
    r"|(?<![A-Za-z0-9_:/\\])/(?:[^\s\"'<>|*?,;)/]+/)+(?:[^\s\"'<>|*?,;)/]*[^\s\"'<>|*?,;)/.:])"
    r")"
)


def redact_secrets(text: str) -> str:
    """Redact common API keys, bearer tokens, URL credentials, headers, and dict/query secrets."""
    redacted = str(text or "")
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def redact_paths(text: str) -> str:
    """Scrub absolute Windows, UNC, and POSIX filesystem paths from error text."""
    return _ABS_PATH_RE.sub("<path>", str(text or ""))


def sanitize_error_text(text: str) -> str:
    """Redact both credentials and absolute host filesystem paths from error text."""
    return redact_paths(redact_secrets(text))


def _chain_has_secret(exc: BaseException) -> bool:
    """Return True if any message in the exception __cause__/__context__ chain contains a redactable secret."""
    visited: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        msg = str(cur)
        if redact_secrets(msg) != msg:
            return True
        for nxt in (cur.__cause__, cur.__context__):
            if nxt is not None and id(nxt) not in visited:
                stack.append(nxt)
    return False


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
                choices = getattr(resp, "choices", None)
                if not choices:
                    raise RuntimeError("LLM response contained no choices.")
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None) if message is not None else None
                text = (content if isinstance(content, str) else "").strip()
                if not text:
                    raise ValueError("LLM returned empty content.")
                return text
            except Exception as exc:
                last_err = exc
                raw_msg = str(exc)
                safe_msg = redact_secrets(raw_msg)
                is_transient = any(m in raw_msg.lower() for m in _TRANSIENT_MARKERS)
                if not is_transient or attempt >= self.max_retries - 1:
                    if _chain_has_secret(exc):
                        raise RuntimeError(safe_msg) from None
                    raise
                wait_s = 2.0 * (2 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning(
                    "Transient LLM error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    self.max_retries,
                    safe_msg[:120],
                    wait_s,
                )
                time.sleep(wait_s)

        raise RuntimeError(f"LLM failed after {self.max_retries} attempts: {redact_secrets(str(last_err))}")
