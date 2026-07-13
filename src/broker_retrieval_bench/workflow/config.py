"""Environment-driven configuration for the workflow evaluation subsystem."""
from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, Field, ValidationError, field_validator


class WorkflowConfigError(Exception):
    """Raised when required workflow configuration is missing or invalid."""


class WorkflowConfig(BaseModel):
    openrouter_api_key: str
    eval_model: str
    judge_model: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    gen_concurrency: int = 3
    max_context_chars: int = 60000
    max_tasks: int | None = None
    top_k: int = 10

    @field_validator("gen_concurrency")
    @classmethod
    def _validate_gen_concurrency(cls, value: int) -> int:
        if value < 1:
            raise ValueError("gen_concurrency must be at least 1")
        return value

    @field_validator("max_context_chars")
    @classmethod
    def _validate_max_context_chars(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_context_chars must be greater than 0")
        return value

    @field_validator("top_k")
    @classmethod
    def _validate_top_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("top_k must be at least 1")
        return value

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "WorkflowConfig":
        """Load workflow configuration from a mapping or ``os.environ``.

        Required variables:
            - OPENROUTER_API_KEY
            - BROKER_EVAL_MODEL
            - BROKER_JUDGE_MODEL

        Optional variables:
            - WORKFLOW_GEN_CONCURRENCY (default 3)
            - WORKFLOW_MAX_CONTEXT_CHARS (default 60000)
            - WORKFLOW_MAX_TASKS (default None)
            - WORKFLOW_TOP_K (default 10)
        """
        if env is None:
            env = os.environ

        missing = [
            k
            for k in ("OPENROUTER_API_KEY", "BROKER_EVAL_MODEL", "BROKER_JUDGE_MODEL")
            if not env.get(k)
        ]
        if missing:
            raise WorkflowConfigError(
                f"Missing required environment variables: {', '.join(missing)}"
            )

        def _get_int(name: str, default: int | None) -> int | None:
            raw = env.get(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise WorkflowConfigError(
                    f"{name} must be an integer, got {raw!r}"
                ) from exc

        try:
            return cls(
                openrouter_api_key=env["OPENROUTER_API_KEY"],
                eval_model=env["BROKER_EVAL_MODEL"],
                judge_model=env["BROKER_JUDGE_MODEL"],
                openrouter_base_url=env.get(
                    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
                ),
                gen_concurrency=_get_int("WORKFLOW_GEN_CONCURRENCY", 3),
                max_context_chars=_get_int("WORKFLOW_MAX_CONTEXT_CHARS", 60000),
                max_tasks=_get_int("WORKFLOW_MAX_TASKS", None),
                top_k=_get_int("WORKFLOW_TOP_K", 10),
            )
        except ValidationError as exc:
            raise WorkflowConfigError(str(exc)) from exc
