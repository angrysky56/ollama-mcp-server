"""Tests for OllamaClient REST API wrappers using respx."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from ollama_mcp_server.client import (
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    build_options,
)

BASE_URL = "http://ollama.test:11434"


def test_build_options_omits_none_and_maps_max_tokens() -> None:
    opts = build_options(temperature=0.2, max_tokens=128, num_ctx=4096, top_p=None, seed=42)
    assert opts == {"temperature": 0.2, "num_predict": 128, "num_ctx": 4096, "seed": 42}


@respx.mock
async def test_list_models_and_running_and_version() -> None:
    respx.get(f"{BASE_URL}/api/version").mock(
        return_value=httpx.Response(200, json={"version": "0.40.21"})
    )
    respx.get(f"{BASE_URL}/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3:0.6b",
                        "size": 1024**3,
                        "modified_at": "2026-01-01T00:00:00Z",
                        "digest": "abc123",
                        "details": {
                            "family": "qwen3",
                            "parameter_size": "0.6B",
                            "quantization_level": "Q4_K_M",
                        },
                        "capabilities": ["completion", "tools"],
                    }
                ]
            },
        )
    )
    respx.get(f"{BASE_URL}/api/ps").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3:0.6b",
                        "size": 2 * 1024**3,
                        "size_vram": 1024**3,
                        "expires_at": "2026-01-01T00:05:00Z",
                        "context_length": 4096,
                        "details": {"family": "qwen3"},
                    }
                ]
            },
        )
    )

    async with OllamaClient(BASE_URL) as client:
        assert await client.version() == {"version": "0.40.21"}
        models = await client.list_models()
        assert len(models) == 1
        assert models[0]["name"] == "qwen3:0.6b"
        assert models[0]["size_gb"] == 1.0
        assert models[0]["capabilities"] == ["completion", "tools"]

        running = await client.list_running_models()
        assert len(running) == 1
        assert running[0]["size_vram_gb"] == 1.0
        assert running[0]["context_length"] == 4096


@respx.mock
async def test_show_and_unload_model() -> None:
    show_route = respx.post(f"{BASE_URL}/api/show").mock(
        return_value=httpx.Response(200, json={"details": {"family": "qwen3"}})
    )
    unload_route = respx.post(f"{BASE_URL}/api/generate").mock(
        return_value=httpx.Response(
            200, json={"model": "qwen3:0.6b", "done": True, "done_reason": "unload"}
        )
    )

    async with OllamaClient(BASE_URL) as client:
        info = await client.show_model("qwen3:0.6b", verbose=True)
        assert info["details"]["family"] == "qwen3"
        assert json.loads(show_route.calls[0].request.content) == {
            "model": "qwen3:0.6b",
            "verbose": True,
        }

        unloaded = await client.unload_model("qwen3:0.6b")
        assert unloaded["done_reason"] == "unload"
        assert json.loads(unload_route.calls[0].request.content) == {
            "model": "qwen3:0.6b",
            "keep_alive": 0,
            "stream": False,
        }


@respx.mock
async def test_generate_nests_options_format_and_think() -> None:
    route = respx.post(f"{BASE_URL}/api/generate").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen3:0.6b",
                "response": '{"answer": 42}',
                "thinking": "Let me calculate...",
                "done": True,
                "done_reason": "stop",
                "eval_count": 12,
                "prompt_eval_count": 20,
                "total_duration": 250_000_000,
            },
        )
    )

    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
    async with OllamaClient(BASE_URL) as client:
        result = await client.generate(
            "qwen3:0.6b",
            "Compute answer",
            system="Be terse",
            output_format=schema,
            think=True,
            options=build_options(temperature=0.1, max_tokens=64, num_ctx=2048, stop=["END"]),
            keep_alive="10m",
        )

    sent = json.loads(route.calls[0].request.content)
    assert sent == {
        "model": "qwen3:0.6b",
        "prompt": "Compute answer",
        "system": "Be terse",
        "stream": False,
        "format": schema,
        "think": True,
        "options": {"temperature": 0.1, "num_predict": 64, "num_ctx": 2048, "stop": ["END"]},
        "keep_alive": "10m",
    }
    assert result["thinking"] == "Let me calculate..."
    assert result["total_duration_ms"] == 250.0


@respx.mock
async def test_generate_omits_text_format() -> None:
    route = respx.post(f"{BASE_URL}/api/generate").mock(
        return_value=httpx.Response(200, json={"model": "m", "response": "hi", "done": True})
    )
    async with OllamaClient(BASE_URL) as client:
        await client.generate("m", "hello", output_format="text")

    sent = json.loads(route.calls[0].request.content)
    assert "format" not in sent


@respx.mock
async def test_chat_and_validation() -> None:
    route = respx.post(f"{BASE_URL}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen3:0.6b",
                "message": {
                    "role": "assistant",
                    "content": "Paris",
                    "thinking": "Capital of France is Paris.",
                },
                "done": True,
                "done_reason": "stop",
                "eval_count": 5,
                "prompt_eval_count": 10,
                "total_duration": 100_000_000,
            },
        )
    )

    async with OllamaClient(BASE_URL) as client:
        with pytest.raises(ValueError, match="non-empty"):
            await client.chat("qwen3:0.6b", [])
        with pytest.raises(ValueError, match="role"):
            await client.chat("qwen3:0.6b", [{"role": "invalid", "content": "hi"}])
        with pytest.raises(ValueError, match="content"):
            await client.chat("qwen3:0.6b", [{"role": "user"}])

        result = await client.chat(
            "qwen3:0.6b",
            [{"role": "user", "content": "Capital of France?"}],
            think="low",
            options=build_options(temperature=0.0),
        )

    sent = json.loads(route.calls[0].request.content)
    assert sent["think"] == "low"
    assert sent["options"] == {"temperature": 0.0}
    assert result["message"] == {
        "role": "assistant",
        "content": "Paris",
        "thinking": "Capital of France is Paris.",
    }


@respx.mock
async def test_embed_single_and_batch() -> None:
    respx.post(f"{BASE_URL}/api/embed").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "nomic-embed-text:latest",
                "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                "total_duration": 50_000_000,
            },
        )
    )

    async with OllamaClient(BASE_URL) as client:
        result = await client.embed("nomic-embed-text:latest", ["hello", "world"], dimensions=3)
    assert result["count"] == 2
    assert result["dimensions"] == 3
    assert result["total_duration_ms"] == 50.0


@respx.mock
async def test_pull_model_streams_progress_and_handles_error_chunk() -> None:
    stream_ok = "\n".join(
        [
            json.dumps({"status": "pulling manifest"}),
            json.dumps(
                {"status": "downloading", "digest": "sha256:1", "total": 100, "completed": 50}
            ),
            json.dumps({"status": "success"}),
        ]
    )
    respx.post(f"{BASE_URL}/api/pull").mock(
        return_value=httpx.Response(200, text=stream_ok)
    )

    seen: list[str] = []

    async def on_progress(chunk: dict[str, object]) -> None:
        seen.append(str(chunk.get("status")))

    async with OllamaClient(BASE_URL) as client:
        summary = await client.pull_model("qwen3:0.6b", on_progress=on_progress)

    assert seen == ["pulling manifest", "downloading", "success"]
    assert summary["status"] == "success"
    assert summary["total"] == 100
    assert summary["completed"] == 50

    respx.post(f"{BASE_URL}/api/pull").mock(
        return_value=httpx.Response(200, text=json.dumps({"error": "pull failed: unauthorized"}))
    )
    async with OllamaClient(BASE_URL) as client:
        with pytest.raises(OllamaAPIError, match="unauthorized"):
            await client.pull_model("private/model")


@respx.mock
async def test_error_mapping() -> None:
    respx.get(f"{BASE_URL}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    respx.post(f"{BASE_URL}/api/show").mock(
        return_value=httpx.Response(404, json={"error": "model 'missing' not found"})
    )
    respx.post(f"{BASE_URL}/api/embed").mock(
        return_value=httpx.Response(500, json={"error": "internal failure"})
    )

    async with OllamaClient(BASE_URL) as client:
        with pytest.raises(OllamaConnectionError, match="ollama serve"):
            await client.list_models()
        with pytest.raises(OllamaModelNotFoundError, match="missing"):
            await client.show_model("missing")
        with pytest.raises(OllamaAPIError) as exc_info:
            await client.embed("m", "x")
        assert exc_info.value.status_code == 500
