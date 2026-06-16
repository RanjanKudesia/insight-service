"""Media validation tool: HEAD a media URL to build a MediaRef.

Uses httpx directly (per the no-MCP constraint). The async HEAD reads the
content-type and size; `license_hint` is left None for Phase 2.
"""

from __future__ import annotations

import httpx

from app.schemas.envelope import MediaRef

HEAD_TIMEOUT_SECONDS = 5.0


async def media_fetch(url: str, source: str) -> MediaRef | None:
    """Validate a media URL via HEAD and build a MediaRef. Returns None if the
    URL is unreachable or is not an image/media resource."""
    try:
        async with httpx.AsyncClient(timeout=HEAD_TIMEOUT_SECONDS, follow_redirects=True) as client:
            resp = await client.head(url)
    except httpx.HTTPError:
        return None

    if resp.status_code >= 400:
        return None
    content_type = resp.headers.get("content-type", "").split(";")[0].strip()
    if not content_type.startswith(("image/", "video/", "audio/")):
        return None

    # Pixel dims aren't available from a HEAD; left None for Phase 2.
    return MediaRef(
        url=url,
        type=content_type,
        dims=None,
        license_hint=None,
        source=source,
    )
