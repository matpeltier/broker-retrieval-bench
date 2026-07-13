"""Async OpenRouter client for workflow generation."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from broker_retrieval_bench.workflow.config import WorkflowConfig

_TIMEOUT = 60.0
_MAX_RETRIES = 3


class WorkflowGenerationError(Exception):
    """Raised when the OpenRouter workflow generation fails after retries."""


class WorkflowClient:
    """Thin async OpenRouter client with concurrency control and retries.

    Mirrors the pattern in ``broker_retrieval_bench.generation.content`` but
    exposes explicit ``call_text`` and ``call_json`` helpers.

    Args:
        config: Workflow configuration providing the API key, base URL, eval
            model, and generation concurrency.
        transport: Optional ``httpx`` transport. Intended for tests that use
            ``httpx.MockTransport`` to avoid real network calls.
    """

    def __init__(self, config: WorkflowConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        self._config = config
        self._semaphore = asyncio.Semaphore(config.gen_concurrency)
        self._max_retries = _MAX_RETRIES
        self._transport = transport

    async def call_text(self, prompt: str, *, model: str | None = None) -> str:
        """Call the model and return the raw text response.

        Uses ``model`` if provided, otherwise ``config.eval_model``. Retries up
        to ``_max_retries`` on transient errors, then raises
        ``WorkflowGenerationError``.
        """
        return await self._call_with_retry(prompt, model=model, json_mode=False)

    async def call_json(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        """Call the model in JSON mode and return the parsed response dict.

        Requests ``response_format={"type": "json_object"}`` and parses the
        returned content with ``json.loads``. Raises
        ``WorkflowGenerationError`` on malformed JSON or after retries.
        """
        content = await self._call_with_retry(prompt, model=model, json_mode=True)
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise WorkflowGenerationError(
                f"model returned invalid JSON: {exc}"
            ) from exc

    async def _call_with_retry(
        self,
        prompt: str,
        *,
        model: str | None,
        json_mode: bool,
    ) -> str:
        """Wrap ``_call_model`` with a bounded retry loop."""
        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                return await self._call_model(prompt, model, json_mode)
            except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
                last_err = exc
                if attempt < self._max_retries - 1:
                    await asyncio.sleep(1 * attempt)
        raise WorkflowGenerationError(
            f"OpenRouter call failed after {self._max_retries} attempts: {last_err}"
        )

    async def _call_model(
        self,
        prompt: str,
        model: str | None,
        json_mode: bool,
    ) -> str:
        """Execute a single chat-completions request under the semaphore."""
        model_name = model or self._config.eval_model
        headers = {
            "Authorization": f"Bearer {self._config.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        async with self._semaphore:
            async with httpx.AsyncClient(
                base_url=self._config.openrouter_base_url,
                timeout=httpx.Timeout(_TIMEOUT),
                headers=headers,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    f"{str(client.base_url).rstrip('/')}/chat/completions",
                    json=body,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
