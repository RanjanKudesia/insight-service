"""API-key based consumer resolution.

Phase 1 uses a static api_key -> consumer mapping defined in config.
"""

from __future__ import annotations

from app.core.config import ConsumerConfig, Settings


class AuthError(Exception):
    """Raised when an API key is missing or unknown."""


def resolve_consumer(api_key: str | None, settings: Settings) -> ConsumerConfig:
    """Resolve an API key to its consumer record, or raise AuthError."""
    if not api_key:
        raise AuthError("Missing X-API-Key header")
    consumer = settings.consumers.get(api_key)
    if consumer is None:
        raise AuthError("Unknown API key")
    return consumer
