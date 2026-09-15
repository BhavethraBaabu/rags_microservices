"""Redis-backed cache for embeddings and search results.

Embedding calls are the single most expensive part of the query path (network
round-trip + provider latency). Caching them by content hash is what keeps
p99 latency under target on repeated workloads.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def content_hash(text: str, *, prefix: str = "") -> str:
    """Stable cache key from content. Also used as the idempotency key
    during ingestion so retried batches never create duplicate vectors."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
    return f"{prefix}{digest}" if prefix else digest


class CacheService:
    """Thin async wrapper over Redis with graceful degradation.

    A cache outage must never take down the service: every method swallows
    connection errors and falls through to the origin.
    """

    def __init__(self, client: Any, *, ttl_seconds: int = 3600) -> None:
        self._client = client
        self._ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    async def get_embedding(self, text: str) -> list[float] | None:
        key = content_hash(text, prefix="emb:")
        try:
            raw = await self._client.get(key)
        except (ConnectionError, TimeoutError, ValueError) as exc:
    logger.warning("cache_get_failed", extra={"key": key, "error": str(exc)})
    return None

        if raw is None:
            self.misses += 1
            return None

        self.hits += 1
        return json.loads(raw)

    async def set_embedding(self, text: str, vector: list[float]) -> None:
        key = content_hash(text, prefix="emb:")
        try:
            await self._client.set(key, json.dumps(vector), ex=self._ttl)
        except (ConnectionError, TimeoutError, ValueError) as exc:
             logger.warning("cache_set_failed", extra={"key": key, "error": str(exc)})

    async def get_search_results(self, query: str, top_k: int) -> list[dict] | None:
        key = content_hash(f"{query}::{top_k}", prefix="search:")
        try:
            raw = await self._client.get(key)
        except (ConnectionError, TimeoutError, ValueError):
            return None

        if raw is None:
            self.misses += 1
            return None

        self.hits += 1
        return json.loads(raw)

    async def set_search_results(
        self, query: str, top_k: int, results: list[dict]
    ) -> None:
        key = content_hash(f"{query}::{top_k}", prefix="search:")
        try:
            await self._client.set(key, json.dumps(results), ex=self._ttl)
        except (ConnectionError, TimeoutError, ValueError) as exc:
            logger.warning("cache_set_batch_failed", extra={"error": str(exc)})
