"""Optional OpenAI-compatible LLM client with deterministic offline fallback and cost tracking."""

from dataclasses import dataclass
import json
from typing import Any
import httpx

from vericlaim.config import settings


@dataclass
class LLMCallUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    used_remote_llm: bool = False


class OptionalLLMClient:
    """Calls an external chat-completion endpoint only if LLM_API_KEY is configured."""

    def __init__(self) -> None:
        self.api_key = settings.llm_api_key.strip()
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        timeout_s: float = 20.0,
    ) -> tuple[dict[str, Any] | None, LLMCallUsage]:
        """Request JSON output from configured LLM; return (None, empty usage) if disabled or failed."""
        if not self.enabled:
            return None, LLMCallUsage(used_remote_llm=False)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"]
            usage_raw = data.get("usage", {})
            p_tok = int(usage_raw.get("prompt_tokens", 0))
            c_tok = int(usage_raw.get("completion_tokens", 0))
            # Conservative estimate for gpt-4o-mini class pricing ($0.15/1M in, $0.60/1M out)
            cost = (p_tok * 0.15 + c_tok * 0.60) / 1_000_000.0
            return json.loads(content), LLMCallUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                estimated_cost_usd=cost,
                used_remote_llm=True,
            )
        except Exception:
            return None, LLMCallUsage(used_remote_llm=False)
