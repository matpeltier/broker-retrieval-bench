import json
from typing import Any

import httpx
import pytest

from broker_retrieval_bench.workflow.config import WorkflowConfig
from broker_retrieval_bench.workflow.openrouter import WorkflowClient, WorkflowGenerationError


def _make_config(**overrides: Any) -> WorkflowConfig:
    env = {
        "OPENROUTER_API_KEY": "test-key",
        "BROKER_EVAL_MODEL": "test/eval",
        "BROKER_JUDGE_MODEL": "test/judge",
        **overrides,
    }
    return WorkflowConfig.from_env(env)


def _chat_completion_response(content: str) -> httpx.Response:
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test/eval",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
async def test_call_text_returns_message_content() -> None:
    expected = "Raw model response"

    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_completion_response(expected)

    client = WorkflowClient(_make_config(), transport=httpx.MockTransport(handler))
    result = await client.call_text("hello")

    assert result == expected


@pytest.mark.asyncio
async def test_call_json_parses_response() -> None:
    payload = {"score": 4, "rationale": "good"}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("response_format") == {"type": "json_object"}
        return _chat_completion_response(json.dumps(payload))

    client = WorkflowClient(_make_config(), transport=httpx.MockTransport(handler))
    result = await client.call_json("judge this")

    assert result == payload


@pytest.mark.asyncio
async def test_call_json_raises_on_malformed_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_completion_response("not json")

    client = WorkflowClient(_make_config(), transport=httpx.MockTransport(handler))

    with pytest.raises(WorkflowGenerationError) as exc:
        await client.call_json("judge this")

    assert "invalid JSON" in str(exc.value)


@pytest.mark.asyncio
async def test_call_text_retries_then_succeeds() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(len(calls))
        if len(calls) < 3:
            raise httpx.ConnectError("network down")
        return _chat_completion_response("success after retries")

    client = WorkflowClient(
        _make_config(WORKFLOW_GEN_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )
    result = await client.call_text("hello")

    assert result == "success after retries"
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_call_text_exhausted_retries_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    client = WorkflowClient(
        _make_config(WORKFLOW_GEN_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(WorkflowGenerationError) as exc:
        await client.call_text("hello")

    assert "failed after 3 attempts" in str(exc.value)


@pytest.mark.asyncio
async def test_call_text_http_status_error_is_retried_then_raises() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(len(calls))
        return httpx.Response(500, text="internal server error")

    client = WorkflowClient(
        _make_config(WORKFLOW_GEN_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(WorkflowGenerationError) as exc:
        await client.call_text("hello")

    assert len(calls) == 3
    assert "failed after 3 attempts" in str(exc.value)


@pytest.mark.asyncio
async def test_call_text_uses_provided_model() -> None:
    seen_model: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_model
        body = json.loads(request.content.decode("utf-8"))
        seen_model = body["model"]
        return _chat_completion_response("ok")

    client = WorkflowClient(_make_config(), transport=httpx.MockTransport(handler))
    await client.call_text("hello", model="custom/model")

    assert seen_model == "custom/model"
