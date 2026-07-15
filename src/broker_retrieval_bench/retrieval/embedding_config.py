"""Environment-driven configuration for embedding-backed retrieval."""
from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, ValidationError, field_validator


class EmbeddingConfigError(Exception):
    """Raised when required embedding configuration is missing or invalid."""


class EmbeddingConfig(BaseModel):
    openrouter_api_key: str
    embedding_model: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    embedding_batch_size: int = 32
    embedding_concurrency: int = 3
    hybrid_rrf_k: int = 60
    hybrid_bm25_candidates: int = 50
    hybrid_vector_candidates: int = 50

    @field_validator("embedding_batch_size")
    @classmethod
    def _validate_embedding_batch_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("embedding_batch_size must be at least 1")
        return value

    @field_validator("embedding_concurrency")
    @classmethod
    def _validate_embedding_concurrency(cls, value: int) -> int:
        if value < 1:
            raise ValueError("embedding_concurrency must be at least 1")
        return value

    @field_validator("hybrid_rrf_k")
    @classmethod
    def _validate_hybrid_rrf_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("hybrid_rrf_k must be at least 1")
        return value

    @field_validator("hybrid_bm25_candidates")
    @classmethod
    def _validate_hybrid_bm25_candidates(cls, value: int) -> int:
        if value < 1:
            raise ValueError("hybrid_bm25_candidates must be at least 1")
        return value

    @field_validator("hybrid_vector_candidates")
    @classmethod
    def _validate_hybrid_vector_candidates(cls, value: int) -> int:
        if value < 1:
            raise ValueError("hybrid_vector_candidates must be at least 1")
        return value

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "EmbeddingConfig":
        """Load embedding configuration from a mapping or ``os.environ``.

        Required variables:
            - OPENROUTER_API_KEY
            - BROKER_EMBEDDING_MODEL

        Optional variables:
            - OPENROUTER_BASE_URL (default https://openrouter.ai/api/v1)
            - EMBEDDING_BATCH_SIZE (default 32)
            - EMBEDDING_CONCURRENCY (default 3)
            - HYBRID_RRF_K (default 60)
            - HYBRID_BM25_CANDIDATES (default 50)
            - HYBRID_VECTOR_CANDIDATES (default 50)
        """
        if env is None:
            env = os.environ

        missing = [
            k
            for k in ("OPENROUTER_API_KEY", "BROKER_EMBEDDING_MODEL")
            if not env.get(k)
        ]
        if missing:
            raise EmbeddingConfigError(
                f"Missing required environment variables: {', '.join(missing)}"
            )

        def _get_int(name: str, default: int | None) -> int | None:
            raw = env.get(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise EmbeddingConfigError(
                    f"{name} must be an integer, got {raw!r}"
                ) from exc

        try:
            return cls(
                openrouter_api_key=env["OPENROUTER_API_KEY"],
                embedding_model=env["BROKER_EMBEDDING_MODEL"],
                openrouter_base_url=env.get(
                    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
                ),
                embedding_batch_size=_get_int("EMBEDDING_BATCH_SIZE", 32),
                embedding_concurrency=_get_int("EMBEDDING_CONCURRENCY", 3),
                hybrid_rrf_k=_get_int("HYBRID_RRF_K", 60),
                hybrid_bm25_candidates=_get_int("HYBRID_BM25_CANDIDATES", 50),
                hybrid_vector_candidates=_get_int("HYBRID_VECTOR_CANDIDATES", 50),
            )
        except ValidationError as exc:
            raise EmbeddingConfigError(str(exc)) from exc
