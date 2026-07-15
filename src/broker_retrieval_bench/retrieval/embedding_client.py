"""Async OpenRouter embeddings client with batching and retries."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig

_TIMEOUT = 60.0
_MAX_RETRIES = 3


class EmbeddingError(Exception):
    """Raised when embedding fails after bounded retries or validation fails."""


class EmbeddingClient:
    """Thin async OpenRouter embeddings client with batching, concurrency
    control, and bounded retries.

    Uses the OpenAI-compatible ``POST /embeddings`` shape documented in the
    OpenRouter brief (context7 MCP was unavailable, so this is the documented
    fallback): ``{"model": "...", "input": [...]}`` with response
    ``{"data": [{"embedding": [...], "index": 0}, ...]}``.

    The concurrency semaphore is created per-call rather than on the instance
    so that the same client can safely be reused across multiple
    ``asyncio.run()`` invocations. This matters for the synchronous retrieval
    bridge in ``VectorRetriever.retrieve``, which calls
    ``asyncio.run(self._client.embed_query(query))`` once per query.

    Args:
        config: Embedding configuration providing the API key, base URL,
            embedding model, batch size, and concurrency limit.
        transport: Optional ``httpx`` transport. Intended for tests that use
            ``httpx.MockTransport`` to avoid real network calls.
    """

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._config = config
        self._max_retries = _MAX_RETRIES
        self._transport = transport

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches, returning vectors in input order.

        Splits ``texts`` into chunks of ``config.embedding_batch_size``,
        dispatches the chunks under ``config.embedding_concurrency``,
        and concatenates the resulting vectors in original order.

        The semaphore is created locally so the client can be reused across
        independent event loops (e.g. multiple ``asyncio.run()`` calls).

        Raises:
            EmbeddingError: If the request fails after all retries or if the
                returned vectors have inconsistent dimensions.
        """
        if not texts:
            return []

        batch_size = self._config.embedding_batch_size
        batches = [
            texts[i : i + batch_size]
            for i in range(0, len(texts), batch_size)
        ]

        # Local semaphore: do not bind an asyncio primitive to a specific loop
        # on the instance, because VectorRetriever calls embed_query via
        # asyncio.run() once per query and may use a fresh loop each time.
        semaphore = asyncio.Semaphore(self._config.embedding_concurrency)

        results: list[list[list[float]]] = [[] for _ in batches]

        async def _embed_batch(batch_idx: int, batch: list[str]) -> None:
            results[batch_idx] = await self._call_with_retry(batch, semaphore)

        await asyncio.gather(
            *(_embed_batch(i, batch) for i, batch in enumerate(batches))
        )

        all_vectors: list[list[float]] = []
        for batch_vectors in results:
            all_vectors.extend(batch_vectors)

        self._validate_dimensions(all_vectors)
        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string and return its vector.

        Raises:
            EmbeddingError: If the request fails after all retries.
        """
        vectors = await self.embed_texts([query])
        return vectors[0]

    async def _call_with_retry(
        self, batch: list[str], semaphore: asyncio.Semaphore
    ) -> list[list[float]]:
        """Wrap ``_call_embeddings`` with a bounded retry loop."""
        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                return await self._call_embeddings(batch, semaphore)
            except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
                last_err = exc
                if attempt < self._max_retries - 1:
                    await asyncio.sleep(1 * attempt)
        raise EmbeddingError(
            f"Embedding failed after {self._max_retries} attempts: {last_err}"
        )

    async def _call_embeddings(
        self, batch: list[str], semaphore: asyncio.Semaphore
    ) -> list[list[float]]:
        """Execute a single embeddings request under the given semaphore."""
        headers = {
            "Authorization": f"Bearer {self._config.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self._config.embedding_model,
            "input": batch,
        }

        async with semaphore:
            async with httpx.AsyncClient(
                base_url=self._config.openrouter_base_url,
                timeout=httpx.Timeout(_TIMEOUT),
                headers=headers,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    f"{str(client.base_url).rstrip('/')}/embeddings",
                    json=body,
                )
                response.raise_for_status()
                data = response.json()["data"]
                data.sort(key=lambda item: item["index"])
                return [item["embedding"] for item in data]

    def _validate_dimensions(self, vectors: list[list[float]]) -> None:
        """Ensure all vectors share the same dimension."""
        expected_dim = len(vectors[0])
        for vector in vectors:
            if len(vector) != expected_dim:
                raise EmbeddingError(
                    f"Inconsistent embedding dimensions: expected {expected_dim}, got {len(vector)}"
                )
