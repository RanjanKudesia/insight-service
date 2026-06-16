"""Anthropic provider adapter (async)."""

from __future__ import annotations

import json
from typing import Any

from anthropic import AsyncAnthropic

from app.core.models.base import CompletionResult, ModelAdapter, ProviderError


class AnthropicAdapter(ModelAdapter):
    provider = "anthropic"

    def __init__(self, api_key: str, *, max_retries: int = 2) -> None:
        # The SDK retries 429/5xx with jittered backoff and honors Retry-After.
        self._client = AsyncAnthropic(api_key=api_key, max_retries=max_retries)

    async def close(self) -> None:
        await self._client.close()

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        try:
            resp = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            raise ProviderError(self.provider, str(exc)) from exc

        text = "".join(block.text for block in resp.content if block.type == "text")
        return CompletionResult(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            raw={"id": resp.id, "model": resp.model},
        )

    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        # Instruct JSON output and parse defensively. Avoids cross-model
        # structured-output compatibility differences while staying testable.
        system_json = (
            f"{system}\n\nReturn ONLY a JSON object matching this schema, no prose:\n"
            f"{json.dumps(schema)}"
        )
        result = await self.complete(
            model=model, system=system_json, prompt=prompt, max_tokens=max_tokens
        )
        parsed = _parse_json(result.text)
        return parsed, result


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ProviderError("anthropic", f"Could not parse JSON from response: {text[:200]!r}")
    return json.loads(text[start : end + 1])
