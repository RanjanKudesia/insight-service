"""OpenAI provider adapter (async)."""

from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI

from app.core.models.base import CompletionResult, ModelAdapter, ProviderError


class OpenAIAdapter(ModelAdapter):
    provider = "openai"

    def __init__(self, api_key: str, *, max_retries: int = 2) -> None:
        # The SDK retries 429/5xx with jittered backoff and honors Retry-After.
        self._client = AsyncOpenAI(api_key=api_key, max_retries=max_retries)

    async def close(self) -> None:
        await self._client.close()

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        try:
            resp = await self._client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception as exc:
            raise ProviderError(self.provider, str(exc)) from exc

        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return CompletionResult(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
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
        system_json = (
            f"{system}\n\nReturn ONLY a JSON object matching this schema, no prose:\n"
            f"{json.dumps(schema)}"
        )
        try:
            resp = await self._client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_json},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception as exc:
            raise ProviderError(self.provider, str(exc)) from exc

        text = resp.choices[0].message.content or "{}"
        usage = resp.usage
        result = CompletionResult(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            raw={"id": resp.id, "model": resp.model},
        )
        return json.loads(text), result
