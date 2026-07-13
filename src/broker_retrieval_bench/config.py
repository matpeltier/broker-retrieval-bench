"""Environment-driven configuration loader."""
from __future__ import annotations

import os

from pydantic import BaseModel, Field


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


class Config(BaseModel):
    openrouter_api_key: str
    text_model: str
    nb_customers: int = 100
    nb_files_per_customer: int = 10
    random_seed: int = 42
    gen_concurrency: int = 5
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    nb_retrieval_tasks: int = 50

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Config":
        env = dict(env if env is not None else os.environ)

        missing = [k for k in ("OPENROUTER_API_KEY", "BROKER_SEED_TEXT_MODEL") if not env.get(k)]
        if missing:
            raise ConfigError(f"Missing required environment variables: {', '.join(missing)}")

        def _get_int(name: str, default: int) -> int:
            raw = env.get(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc

        return cls(
            openrouter_api_key=env["OPENROUTER_API_KEY"],
            text_model=env["BROKER_SEED_TEXT_MODEL"],
            nb_customers=_get_int("NB_CUSTOMERS", 100),
            nb_files_per_customer=_get_int("NB_FILES_PER_CUSTOMER", 10),
            random_seed=_get_int("RANDOM_SEED", 42),
            gen_concurrency=_get_int("GEN_CONCURRENCY", 5),
            nb_retrieval_tasks=_get_int("NB_RETRIEVAL_TASKS", 50),
        )
