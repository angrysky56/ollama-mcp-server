"""End-to-end MCP protocol tests using in-memory Client and stdio subprocess."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import respx
from mcp.client import Client

from ollama_mcp_server.client import OllamaClient
from ollama_mcp_server.config import Settings
from ollama_mcp_server.server import create_server

BASE_URL = "http://ollama.test:11434"

EXPECTED_TOOLS = {
    "list_models",
    "show_model",
    "list_running_models",
    "unload_model",
    "pull_model",
    "generate",
    "chat",
    "embed",
    "get_job_status",
    "list_jobs",
    "cancel_job",
    "save_template",
    "list_templates",
    "get_template",
    "delete_template",
    "run_template",
}

EXPECTED_RESOURCES = {"ollama://models", "ollama://running", "ollama://templates"}
EXPECTED_PROMPTS = {"ollama_guide", "model_comparison", "run_template_prompt", "model_benchmark"}


def _parse_tool_json(result: Any) -> dict[str, Any]:
    assert not result.is_error, f"Tool call failed: {result.content}"
    text = result.content[0].text
    return json.loads(text)  # type: ignore[no-any-return]


@respx.mock
async def test_mcp_surface_and_tool_lifecycle(tmp_path: Path) -> None:
    respx.get(f"{BASE_URL}/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "qwen3:0.6b", "size": 500_000_000, "details": {}}]},
        )
    )
    respx.get(f"{BASE_URL}/api/ps").mock(
        return_value=httpx.Response(200, json={"models": []})
    )
    respx.post(f"{BASE_URL}/api/show").mock(
        return_value=httpx.Response(200, json={"details": {"family": "qwen3"}})
    )
    respx.post(f"{BASE_URL}/api/generate").mock(
        return_value=httpx.Response(
            200,
            json={"model": "qwen3:0.6b", "response": "42", "done": True, "done_reason": "stop"},
        )
    )
    respx.post(f"{BASE_URL}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen3:0.6b",
                "message": {"role": "assistant", "content": "Hello back"},
                "done": True,
            },
        )
    )
    respx.post(f"{BASE_URL}/api/embed").mock(
        return_value=httpx.Response(
            200, json={"model": "nomic-embed-text", "embeddings": [[0.1, 0.2]]}
        )
    )
    respx.post(f"{BASE_URL}/api/pull").mock(
        return_value=httpx.Response(
            200,
            text="\n".join(
                [
                    json.dumps({"status": "downloading", "total": 10, "completed": 5}),
                    json.dumps({"status": "success", "total": 10, "completed": 10}),
                ]
            ),
        )
    )

    settings = Settings(ollama_host=BASE_URL, base_dir=tmp_path)
    server = create_server(settings=settings, client=OllamaClient(BASE_URL))

    async with Client(server) as client:
        # Tools surface & no leaked ctx parameter
        tools_res = await client.list_tools()
        tool_names = {tool.name for tool in tools_res.tools}
        assert tool_names == EXPECTED_TOOLS
        for tool in tools_res.tools:
            props = tool.input_schema.get("properties", {})
            assert "ctx" not in props, f"Tool {tool.name} leaked ctx into schema"

        # Prompts surface
        prompts_res = await client.list_prompts()
        assert {p.name for p in prompts_res.prompts} == EXPECTED_PROMPTS
        guide = await client.get_prompt("ollama_guide")
        assert guide.messages
        cmp_prompt = await client.get_prompt(
            "model_comparison", {"prompt": "Hi", "models": "a,b"}
        )
        assert "a, b" in cmp_prompt.messages[0].content.text

        # Model tools
        assert _parse_tool_json(await client.call_tool("list_models", {}))["count"] == 1
        assert _parse_tool_json(
            await client.call_tool("show_model", {"model": "qwen3:0.6b"})
        )["info"]["details"]["family"] == "qwen3"
        assert _parse_tool_json(await client.call_tool("list_running_models", {}))["count"] == 0
        assert _parse_tool_json(
            await client.call_tool("unload_model", {"model": "qwen3:0.6b"})
        )["status"] == "success"

        # Sync pull
        pulled = _parse_tool_json(
            await client.call_tool("pull_model", {"model": "qwen3:0.6b", "wait_for_result": True})
        )
        assert pulled["status"] == "success"

        # Generate, chat, embed
        gen = _parse_tool_json(
            await client.call_tool("generate", {"model": "qwen3:0.6b", "prompt": "life?"})
        )
        assert gen["response"] == "42"

        ch = _parse_tool_json(
            await client.call_tool(
                "chat",
                {"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "hi"}]},
            )
        )
        assert ch["message"]["content"] == "Hello back"

        emb = _parse_tool_json(
            await client.call_tool("embed", {"model": "nomic-embed-text", "input": "hi"})
        )
        assert emb["dimensions"] == 2

        # Async job flow
        submitted = _parse_tool_json(
            await client.call_tool(
                "generate",
                {"model": "qwen3:0.6b", "prompt": "async", "wait_for_result": False},
            )
        )
        assert submitted["status"] == "running"
        job_id = submitted["job"]["job_id"]
        await asyncio.sleep(0.05)
        job_status = _parse_tool_json(await client.call_tool("get_job_status", {"job_id": job_id}))
        assert job_status["status"] == "complete"
        jobs_list = _parse_tool_json(await client.call_tool("list_jobs", {}))
        assert jobs_list["total_count"] == 1
        cancelled = _parse_tool_json(await client.call_tool("cancel_job", {"job_id": job_id}))
        assert cancelled["status"] == "already_finished"

        # Template CRUD + run + path traversal error
        _parse_tool_json(
            await client.call_tool(
                "save_template", {"name": "ask", "content": "SYSTEM: Terse\nAsk: {q}"}
            )
        )
        assert _parse_tool_json(await client.call_tool("list_templates", {}))["count"] == 1
        tpl = _parse_tool_json(await client.call_tool("get_template", {"name": "ask"}))
        assert tpl["variables"] == ["q"]

        run_tpl = _parse_tool_json(
            await client.call_tool(
                "run_template",
                {"name": "ask", "model": "qwen3:0.6b", "variables": {"q": "2+2"}},
            )
        )
        assert run_tpl["response"] == "42"

        bad = _parse_tool_json(await client.call_tool("get_template", {"name": "../escape"}))
        assert bad["status"] == "error"

        # Resources surface & contents
        res_list = await client.list_resources()
        assert {str(r.uri) for r in res_list.resources} == EXPECTED_RESOURCES
        models_res = await client.read_resource("ollama://models")
        assert json.loads(models_res.contents[0].text)["count"] == 1
        running_res = await client.read_resource("ollama://running")
        assert json.loads(running_res.contents[0].text)["count"] == 0
        tpl_res = await client.read_resource("ollama://templates")
        assert json.loads(tpl_res.contents[0].text)["count"] == 1

        # Delete template
        _parse_tool_json(await client.call_tool("delete_template", {"name": "ask"}))
        assert _parse_tool_json(await client.call_tool("list_templates", {}))["count"] == 0


async def test_stdio_transport_emits_clean_jsonrpc() -> None:
    """Verify the CLI entrypoint never writes non-JSON-RPC noise to stdout."""
    init_request = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            }
        )
        + "\n"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "ollama_mcp_server",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    proc.stdin.write(init_request.encode("utf-8"))
    await proc.stdin.drain()
    line = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
    proc.stdin.close()
    await asyncio.wait_for(proc.wait(), timeout=10.0)

    payload = json.loads(line.decode("utf-8"))
    assert payload["id"] == 1
    assert payload["result"]["serverInfo"]["name"] == "OllamaMCPServer"
