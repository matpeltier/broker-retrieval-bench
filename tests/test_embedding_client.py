import asyncio
import json
from typing import Any

import httpx
import pytest

from broker_retrieval_bench.retrieval.embedding_client import EmbeddingClient, EmbeddingError
from broker_retrieval_bench.retrieval.embedding_config import EmbeddingConfig


def _base_env(**overrides: Any) -> dict[str, str]:
    env = {"OPENROUTER_API_KEY": "k", "BROKER_EMBEDDING_MODEL": "emb/model"}
    env.update(overrides)
    return env


def _make_config(**overrides: Any) -> EmbeddingConfig:
    return EmbeddingConfig.from_env(_base_env(**overrides))


def _embedding_response(vectors: list[list[float]]) -> httpx.Response:
    body = {
        "data": [
            {"embedding": vector, "index": i} for i, vector in enumerate(vectors)
        ],
        "model": "emb/model",
        "usage": {"prompt_tokens": 10, "total_tokens": 10},
    }
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
async def test_embed_texts_returns_vectors_in_order() -> None:
    texts = ["first", "second", "third"]
    expected = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "emb/model"
        assert body["input"] == texts
        return _embedding_response(expected)

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )
    result = await client.embed_texts(texts)

    assert result == expected


@pytest.mark.asyncio
async def test_embed_texts_batches_large_input() -> None:
    texts = ["a", "b", "c", "d", "e"]
    batch_size = 2
    calls: list[list[str]] = []
    next_vector: list[float] = [0.0, 1.0]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal next_vector
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        calls.append(batch)
        vectors = []
        for _ in batch:
            vectors.append(next_vector.copy())
            next_vector = [next_vector[0] + 2.0, next_vector[1] + 2.0]
        return _embedding_response(vectors)

    client = EmbeddingClient(
        _make_config(EMBEDDING_BATCH_SIZE=str(batch_size), EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )
    result = await client.embed_texts(texts)

    assert len(calls) == 3
    assert calls[0] == ["a", "b"]
    assert calls[1] == ["c", "d"]
    assert calls[2] == ["e"]
    assert len(result) == 5
    for i, vector in enumerate(result):
        assert vector == [float(i * 2), float(i * 2 + 1)]


@pytest.mark.asyncio
async def test_embed_query_returns_single_vector() -> None:
    expected = [1.0, 2.0, 3.0]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["input"] == ["query text"]
        return _embedding_response([expected])

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )
    result = await client.embed_query("query text")

    assert result == expected


@pytest.mark.asyncio
async def test_embed_texts_retries_then_succeeds() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(len(calls))
        if len(calls) < 3:
            raise httpx.ConnectError("network down")
        return _embedding_response([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )
    result = await client.embed_texts(["a", "b", "c"])

    assert result == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_embed_texts_raises_after_max_retries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(EmbeddingError) as exc:
        await client.embed_texts(["a", "b", "c"])

    assert "failed after 3 attempts" in str(exc.value)


@pytest.mark.asyncio
async def test_embed_texts_raises_on_inconsistent_dimensions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _embedding_response([[1.0, 2.0], [3.0]])

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="1"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(EmbeddingError) as exc:
        await client.embed_texts(["a", "b"])

    assert "dimension" in str(exc.value).lower()


def test_embed_query_safe_across_multiple_asyncio_run_loops() -> None:
    """The same client instance must survive independent asyncio.run() loops.

    VectorRetriever.retrieve bridges sync/async with ``asyncio.run()`` once per
    query. A semaphore bound to the first loop would raise on the second call.
    """
    expected = [1.0, 2.0, 3.0]
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["input"] == ["query text"]
        return _embedding_response([expected])

    client = EmbeddingClient(
        _make_config(EMBEDDING_CONCURRENCY="3"),
        transport=httpx.MockTransport(handler),
    )

    first = asyncio.run(client.embed_query("query text"))
    second = asyncio.run(client.embed_query("query text"))

    assert first == expected
    assert second == expected
    assert call_count == 2
