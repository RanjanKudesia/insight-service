"""Thin async wrapper exposing `extract(urls=...)` over the Tavily SDK."""

from __future__ import annotations

from typing import Any

from tavily import AsyncTavilyClient


class TavilyService:
    """Adapts the Tavily SDK to the extract + search client protocols."""

    def __init__(self, api_key: str) -> None:
        self._client = AsyncTavilyClient(api_key=api_key)

    async def close(self) -> None:
        closer = getattr(self._client, "close", None)
        if closer is not None:
            await closer()

    async def extract(self, urls: list[str]) -> dict[str, Any]:
        return await self._client.extract(urls=urls)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_images: bool = False,
        days: int | None = None,
    ) -> dict[str, Any]:
        # `days` filters by published date; only meaningful for the news topic.
        kwargs: dict[str, Any] = {
            "max_results": max_results,
            "include_images": include_images,
        }
        if days is not None:
            kwargs["topic"] = "news"
            kwargs["days"] = days
        return await self._client.search(query, **kwargs)
