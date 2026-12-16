from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.retry import NonRetryableError, run_with_retry


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 30.0


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_ms: float
    raw_usage: dict[str, Any] = field(default_factory=dict)


def load_llm_config() -> LLMConfig | None:
    """Load OpenAI-compatible LLM credentials from env vars or AI_CONFIG_FILE."""
    env_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or ""
    ).strip()
    if env_key:
        base_url = (os.getenv("LLM_BASE_URL") or "https://api.deepseek.com/v1").strip()
        model = (os.getenv("LLM_MODEL") or "deepseek-v4-flash").strip()
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
        timeout_seconds = float(os.getenv("LLM_TIMEOUT", "30.0"))
        return LLMConfig(
            base_url=base_url,
            api_key=env_key,
            model=model,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    cfg_path_raw = os.getenv("AI_CONFIG_FILE", "").strip()
    if not cfg_path_raw:
        return None
    cfg_path = Path(cfg_path_raw)
    if not cfg_path.is_file():
        return None

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    providers = data.get("providers", {})
    active_name = data.get("active", "openai")
    provider_cfg = providers.get(active_name) or providers.get("openai") or {}
    api_key = str(provider_cfg.get("api_key", "")).strip()
    if not api_key:
        return None

    base_url = str(provider_cfg.get("base_url") or "https://api.deepseek.com/v1").strip()
    model = str(provider_cfg.get("model") or "deepseek-v4-flash").strip()
    options = data.get("options", {})
    timeout_seconds = float(os.getenv("LLM_TIMEOUT") or options.get("timeout") or 30.0)
    return LLMConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        timeout_seconds=timeout_seconds,
    )


class OpenAICompatibleLLMClient:
    """Stdlib OpenAI-compatible chat completions client with retry and cache telemetry."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def _post_once(
        self,
        *,
        system_prefix: str,
        user_suffix: str,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        effective_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": effective_max_tokens,
            "messages": [
                {"role": "system", "content": system_prefix},
                {"role": "user", "content": user_suffix},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in {400, 401, 403, 404}:
                raise NonRetryableError(f"HTTP {exc.code}: {err_body}") from exc
            raise RuntimeError(f"Transient HTTP {exc.code}: {err_body}") from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        parsed = json.loads(raw_text)
        choices = parsed.get("choices") or []
        if not choices:
            raise NonRetryableError("LLM response missing choices")
        content = str((choices[0].get("message") or {}).get("content", "")).strip()
        if not content and effective_max_tokens > 1:
            raise NonRetryableError("LLM response returned empty content")

        usage = parsed.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        cached_tokens = int(
            usage.get("prompt_cache_hit_tokens")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        return LLMResponse(
            content=content,
            model=str(parsed.get("model") or self.config.model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            raw_usage=usage,
        )

    def complete(
        self,
        *,
        system_prefix: str,
        user_suffix: str,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        result = run_with_retry(
            lambda: self._post_once(
                system_prefix=system_prefix,
                user_suffix=user_suffix,
                max_tokens=max_tokens,
            ),
            max_attempts=3,
            base_delay=0.2,
            max_delay=1.0,
        )
        return result.value

    def warmup_prefix(self, system_prefix: str) -> LLMResponse:
        """Warm upstream KV Prefix Cache with a 1-token completion."""
        return self.complete(
            system_prefix=system_prefix,
            user_suffix="warmup: reply OK",
            max_tokens=1,
        )
