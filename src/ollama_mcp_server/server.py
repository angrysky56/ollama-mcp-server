"""MCP server exposing the modern Ollama REST API, async jobs, and prompt templates."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from .client import OllamaClient, OllamaError, build_options
from .config import Settings
from .jobs import JobManager
from .templates import TemplateStore

logger = logging.getLogger(__name__)

_READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
_READ_ONLY_GENERATION = ToolAnnotations(
    read_only_hint=True, idempotent_hint=False, open_world_hint=False
)
_WRITE_IDEMPOTENT = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
_DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
)
_OPEN_WORLD_PULL = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)


@dataclass
class AppContext:
    """Shared runtime services initialized during server lifespan."""

    settings: Settings
    client: OllamaClient
    jobs: JobManager
    templates: TemplateStore


def _get_app(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context  # type: ignore[no-any-return]


def _error(message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error": message, **extra}


def _configure_logging() -> None:
    """Route all log output to stderr so MCP stdio JSON-RPC on stdout stays clean."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_server(
    settings: Settings | None = None,
    *,
    client: OllamaClient | None = None,
) -> MCPServer:
    """Create and configure an ``MCPServer`` instance for Ollama.

    Args:
        settings: Optional explicit settings; defaults to ``Settings.from_env()``.
        client: Optional pre-configured ``OllamaClient`` (useful for testing).
    """
    resolved_settings = settings if settings is not None else Settings.from_env()
    # Static resources in MCP SDK v2 do not support Context injection, so hold
    # the active lifespan AppContext per server instance without module globals.
    active_app: list[AppContext] = []

    @asynccontextmanager
    async def lifespan(_: MCPServer) -> AsyncIterator[AppContext]:
        resolved_settings.ensure_dirs()
        owns_client = client is None
        ollama_client = client or OllamaClient(
            base_url=resolved_settings.ollama_host,
            timeout=resolved_settings.request_timeout,
        )
        jobs = JobManager(
            outputs_dir=resolved_settings.outputs_dir,
            max_concurrent_jobs=resolved_settings.max_concurrent_jobs,
        )
        templates = TemplateStore(scripts_dir=resolved_settings.scripts_dir)
        app = AppContext(
            settings=resolved_settings,
            client=ollama_client,
            jobs=jobs,
            templates=templates,
        )
        active_app.append(app)
        logger.info("Ollama MCP server ready (host=%s)", resolved_settings.ollama_host)
        try:
            yield app
        finally:
            await jobs.shutdown()
            if owns_client:
                await ollama_client.aclose()
            active_app.clear()
            logger.info("Ollama MCP server shut down cleanly")

    def _get_resource_app() -> AppContext:
        if not active_app:
            raise RuntimeError("Server lifespan is not active")
        return active_app[0]

    mcp = MCPServer(
        name="OllamaMCPServer",
        description="Model Context Protocol server for the Ollama REST API.",
        version="0.2.0",
        lifespan=lifespan,
    )

    # ---------- Model Management Tools ----------

    @mcp.tool(annotations=_READ_ONLY)
    async def list_models(ctx: Context) -> dict[str, Any]:
        """List all locally installed Ollama models with size and capability metadata."""
        try:
            models = await _get_app(ctx).client.list_models()
            return {"status": "success", "count": len(models), "models": models}
        except OllamaError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY)
    async def show_model(model: str, ctx: Context, verbose: bool = False) -> dict[str, Any]:
        """Show detailed configuration, parameters, template, and metadata for a model."""
        try:
            info = await _get_app(ctx).client.show_model(model, verbose=verbose)
            return {"status": "success", "model": model, "info": info}
        except OllamaError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY)
    async def list_running_models(ctx: Context) -> dict[str, Any]:
        """List Ollama models currently loaded in RAM/VRAM and their expiry times."""
        try:
            models = await _get_app(ctx).client.list_running_models()
            return {"status": "success", "count": len(models), "models": models}
        except OllamaError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_WRITE_IDEMPOTENT)
    async def unload_model(model: str, ctx: Context) -> dict[str, Any]:
        """Immediately unload a loaded model from RAM/VRAM to free memory."""
        try:
            result = await _get_app(ctx).client.unload_model(model)
            return {"status": "success", **result}
        except OllamaError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_OPEN_WORLD_PULL)
    async def pull_model(
        model: str,
        ctx: Context,
        insecure: bool = False,
        wait_for_result: bool = False,
    ) -> dict[str, Any]:
        """Download a model from the Ollama registry (async by default)."""
        app = _get_app(ctx)
        if not wait_for_result:
            job = app.jobs.submit(
                kind="pull_model",
                model=model,
                params={"insecure": insecure},
                runner=lambda: app.client.pull_model(model, insecure=insecure),
            )
            return {"status": "running", "job": job}

        async def _report(chunk: dict[str, Any]) -> None:
            total = chunk.get("total")
            completed = chunk.get("completed")
            if isinstance(total, int) and total > 0 and isinstance(completed, int):
                status_text = str(chunk.get("status") or "pulling")
                await ctx.report_progress(progress=completed, total=total, message=status_text)

        try:
            result = await app.client.pull_model(model, insecure=insecure, on_progress=_report)
            return {"status": "success", **result}
        except OllamaError as exc:
            return _error(str(exc))

    # ---------- Inference & Embeddings Tools ----------

    @mcp.tool(annotations=_READ_ONLY_GENERATION)
    async def generate(
        model: str,
        prompt: str,
        ctx: Context,
        system_prompt: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        output_format: str | dict[str, Any] = "text",
        think: bool | str | None = None,
        keep_alive: str | int | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        """Generate a completion from an Ollama model (sync by default, or async job)."""
        app = _get_app(ctx)
        options = build_options(
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
            top_p=top_p,
            seed=seed,
            stop=stop,
        )

        async def _run() -> dict[str, Any]:
            return await app.client.generate(
                model=model,
                prompt=prompt,
                system=system_prompt,
                output_format=output_format,
                think=think,
                options=options,
                keep_alive=keep_alive,
            )

        if not wait_for_result:
            job = app.jobs.submit(
                kind="generate",
                model=model,
                params={
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "options": options,
                    "output_format": output_format,
                    "think": think,
                    "keep_alive": keep_alive,
                },
                runner=_run,
            )
            return {"status": "running", "job": job}

        try:
            result = await _run()
            return {"status": "success", **result}
        except (OllamaError, ValueError) as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY_GENERATION)
    async def chat(
        model: str,
        messages: list[dict[str, Any]],
        ctx: Context,
        temperature: float | None = 0.7,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        output_format: str | dict[str, Any] = "text",
        think: bool | str | None = None,
        keep_alive: str | int | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        """Run a multi-turn chat conversation with an Ollama model."""
        app = _get_app(ctx)
        options = build_options(
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
            top_p=top_p,
            seed=seed,
            stop=stop,
        )

        async def _run() -> dict[str, Any]:
            return await app.client.chat(
                model=model,
                messages=messages,
                output_format=output_format,
                think=think,
                options=options,
                keep_alive=keep_alive,
            )

        if not wait_for_result:
            job = app.jobs.submit(
                kind="chat",
                model=model,
                params={
                    "messages_count": len(messages),
                    "options": options,
                    "output_format": output_format,
                    "think": think,
                    "keep_alive": keep_alive,
                },
                runner=_run,
            )
            return {"status": "running", "job": job}

        try:
            result = await _run()
            return {"status": "success", **result}
        except (OllamaError, ValueError) as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY)
    async def embed(
        model: str,
        input: str | list[str],
        ctx: Context,
        truncate: bool = True,
        dimensions: int | None = None,
        keep_alive: str | int | None = None,
    ) -> dict[str, Any]:
        """Generate vector embeddings for a single string or list of strings."""
        try:
            result = await _get_app(ctx).client.embed(
                model=model,
                input_text=input,
                truncate=truncate,
                dimensions=dimensions,
                keep_alive=keep_alive,
            )
            return {"status": "success", **result}
        except OllamaError as exc:
            return _error(str(exc))

    # ---------- Async Job Tools ----------

    @mcp.tool(annotations=_READ_ONLY)
    async def get_job_status(job_id: str, ctx: Context) -> dict[str, Any]:
        """Fetch status and result/error details for an async background job."""
        try:
            return _get_app(ctx).jobs.get(job_id)
        except ValueError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY)
    async def list_jobs(
        ctx: Context,
        status: Literal["running", "complete", "failed", "cancelled"] | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List async background jobs sorted newest-first."""
        try:
            return _get_app(ctx).jobs.list_jobs(status=status, limit=limit)
        except ValueError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_WRITE_IDEMPOTENT)
    async def cancel_job(job_id: str, ctx: Context) -> dict[str, Any]:
        """Cancel a running async background job by its ID."""
        try:
            return await _get_app(ctx).jobs.cancel(job_id)
        except ValueError as exc:
            return _error(str(exc))

    # ---------- Prompt Template Tools ----------

    @mcp.tool(annotations=_WRITE_IDEMPOTENT)
    async def save_template(name: str, content: str, ctx: Context) -> dict[str, Any]:
        """Save a reusable prompt template supporting ``{var}`` placeholders and ``SYSTEM:``."""
        try:
            saved = _get_app(ctx).templates.save(name, content)
            return {"status": "success", **saved}
        except ValueError as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY)
    async def list_templates(ctx: Context) -> dict[str, Any]:
        """List all saved prompt templates with detected placeholder variables."""
        templates = _get_app(ctx).templates.list_all()
        return {"status": "success", "count": len(templates), "templates": templates}

    @mcp.tool(annotations=_READ_ONLY)
    async def get_template(name: str, ctx: Context) -> dict[str, Any]:
        """Read the full content and metadata of a saved prompt template."""
        try:
            template = _get_app(ctx).templates.get(name)
            return {"status": "success", **template}
        except (ValueError, FileNotFoundError) as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_DESTRUCTIVE)
    async def delete_template(name: str, ctx: Context) -> dict[str, Any]:
        """Delete a saved prompt template by name."""
        try:
            deleted = _get_app(ctx).templates.delete(name)
            return {"status": "success", **deleted}
        except (ValueError, FileNotFoundError) as exc:
            return _error(str(exc))

    @mcp.tool(annotations=_READ_ONLY_GENERATION)
    async def run_template(
        name: str,
        model: str,
        ctx: Context,
        variables: dict[str, str] | None = None,
        temperature: float | None = 0.7,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        output_format: str | dict[str, Any] = "text",
        think: bool | str | None = None,
        keep_alive: str | int | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        """Render a saved prompt template and run it against an Ollama model."""
        app = _get_app(ctx)
        try:
            system_prompt, prompt = app.templates.render(name, variables)
        except (ValueError, FileNotFoundError) as exc:
            return _error(str(exc))

        options = build_options(
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )

        async def _run() -> dict[str, Any]:
            return await app.client.generate(
                model=model,
                prompt=prompt,
                system=system_prompt,
                output_format=output_format,
                think=think,
                options=options,
                keep_alive=keep_alive,
            )

        if not wait_for_result:
            job = app.jobs.submit(
                kind="run_template",
                model=model,
                params={
                    "template": name,
                    "variables": variables or {},
                    "options": options,
                    "output_format": output_format,
                    "think": think,
                    "keep_alive": keep_alive,
                },
                runner=_run,
            )
            return {"status": "running", "job": job}

        try:
            result = await _run()
            return {"status": "success", "template": name, **result}
        except OllamaError as exc:
            return _error(str(exc))

    # ---------- MCP Resources ----------

    @mcp.resource(
        "ollama://models",
        name="installed_models",
        description="JSON list of locally installed Ollama models.",
        mime_type="application/json",
    )
    async def resource_models() -> str:
        models = await _get_resource_app().client.list_models()
        return json.dumps({"count": len(models), "models": models}, indent=2)

    @mcp.resource(
        "ollama://running",
        name="running_models",
        description="JSON list of Ollama models currently loaded in memory.",
        mime_type="application/json",
    )
    async def resource_running() -> str:
        models = await _get_resource_app().client.list_running_models()
        return json.dumps({"count": len(models), "models": models}, indent=2)

    @mcp.resource(
        "ollama://templates",
        name="prompt_templates",
        description="JSON list of saved prompt templates.",
        mime_type="application/json",
    )
    async def resource_templates() -> str:
        templates = _get_resource_app().templates.list_all()
        return json.dumps({"count": len(templates), "templates": templates}, indent=2)

    # ---------- MCP Prompts ----------

    @mcp.prompt()
    def ollama_guide() -> str:
        """Interactive quick-start guide for the Ollama MCP server tools."""
        return (
            "You have access to the Ollama MCP Server.\n\n"
            "Available tool groups:\n"
            "- Models: list_models, show_model, list_running_models, unload_model, pull_model\n"
            "- Inference: generate, chat, embed\n"
            "- Async jobs: get_job_status, list_jobs, cancel_job\n"
            "- Templates: save_template, list_templates, get_template, delete_template, "
            "run_template\n\n"
            "Available resources:\n"
            "- ollama://models (installed models)\n"
            "- ollama://running (models loaded in memory)\n"
            "- ollama://templates (saved prompt templates)\n\n"
            "Tip: Call list_models first to confirm exact model names. "
            "Use wait_for_result=false on generate, chat, run_template, or pull_model "
            "for long-running tasks and poll get_job_status."
        )

    @mcp.prompt()
    def model_comparison(prompt: str, models: str, temperature: float = 0.7) -> str:
        """Guide comparing responses to the same prompt across multiple Ollama models."""
        model_list = [item.strip() for item in models.split(",") if item.strip()]
        listed = ", ".join(model_list) if model_list else "(specify models)"
        return (
            f"Compare how these Ollama models respond to the same prompt:\n"
            f"- Prompt: {prompt}\n"
            f"- Models: {listed}\n"
            f"- Temperature: {temperature}\n\n"
            "Steps:\n"
            "1. Call list_models to verify each requested model is installed.\n"
            "2. Call generate for each model with the same prompt and temperature.\n"
            "3. Summarize similarities, differences, latency (total_duration_ms), "
            "and token counts (eval_count)."
        )

    @mcp.prompt()
    def run_template_prompt(
        template_name: str,
        model: str,
        variables: str | None = None,
    ) -> str:
        """Guide executing a saved prompt template with variable validation."""
        var_note = variables if variables is not None else "{}"
        return (
            f"Execute prompt template {template_name!r} with model {model!r}.\n"
            f"- Variables (JSON): {var_note}\n\n"
            "Steps:\n"
            "1. Call get_template to inspect required placeholder variables.\n"
            "2. Validate all required variables are present in the JSON object.\n"
            "3. Call run_template with name, model, and parsed variables dictionary."
        )

    @mcp.prompt()
    def model_benchmark(model: str, test_prompts: str | None = None) -> str:
        """Guide evaluating an Ollama model's quality and throughput on test prompts."""
        prompts_note = (
            test_prompts
            if test_prompts
            else "Use 3 short prompts covering reasoning, coding, and concise summarization."
        )
        return (
            f"Benchmark Ollama model {model!r}.\n"
            f"- Prompts: {prompts_note}\n\n"
            "Steps:\n"
            "1. Call show_model to record parameter count, family, and quantization.\n"
            "2. Call generate for each prompt with wait_for_result=true.\n"
            "3. Report response quality, eval_count, prompt_eval_count, and total_duration_ms."
        )

    return mcp


mcp = create_server()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for running the Ollama MCP server."""
    _configure_logging()
    parser = argparse.ArgumentParser(description="Run the Ollama MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    args = parser.parse_args(argv)
    mcp.run(transport=args.transport)
