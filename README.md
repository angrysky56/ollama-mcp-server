# Ollama MCP Server

A clean, modern [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server wrapping the [Ollama](https://ollama.com/) REST API, built on **MCP Python SDK v2** (`MCPServer`) and **`httpx`**.

## Features

- **Full Ollama REST API**: `generate`, multi-turn `chat`, `embed`, `list_models`, `show_model`, `list_running_models`, `unload_model`, and streaming `pull_model`.
- **Reasoning & structured output support**: Pass `think` (`true`/`false`/`"low"`/`"medium"`/`"high"`), `output_format` (`"text"`, `"json"`, or a JSON schema object), `keep_alive`, and properly nested `options` (`temperature`, `max_tokens`/`num_predict`, `num_ctx`, `top_p`, `seed`, `stop`).
- **Bounded async jobs**: Run long `generate`, `chat`, `run_template`, or `pull_model` calls with `wait_for_result=false`, persisted atomically as JSON under `outputs/` with cancellation and clean shutdown.
- **Safe prompt templates**: Reusable `.txt` templates under `scripts/` with single-pass `{variable}` substitution (preserving literal JSON braces) and optional `SYSTEM:` header parsing.
- **MCP Resources & Prompts**: Live JSON resources (`ollama://models`, `ollama://running`, `ollama://templates`) and guided MCP prompts.
- **Clean stdio transport**: Logs strictly to `stderr`; never writes debug noise to `stdout`.
- **Path-traversal protection**: Validates all template names and job IDs and constrains file access within configured directories.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally (`ollama serve`) or reachable via `OLLAMA_HOST`

## Installation

```bash
git clone <repo-url> ollama-mcp-server
cd ollama-mcp-server
uv sync
```

## MCP Client Configuration

Copy [example_claude_desktop_config.json](example_claude_desktop_config.json) into your MCP client config (for Claude Desktop: `~/.config/Claude/claude_desktop_config.json` on Linux, `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS, `%APPDATA%\Claude\claude_desktop_config.json` on Windows) and replace `/path/to/ollama-mcp-server` with your checkout path:

```json
{
  "mcpServers": {
    "ollama": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/ollama-mcp-server",
        "run",
        "ollama-mcp-server"
      ],
      "env": {
        "OLLAMA_HOST": "http://localhost:11434"
      }
    }
  }
}
```

### Alternative Transports

```bash
uv run ollama-mcp-server                      # stdio (default)
uv run ollama-mcp-server --transport sse
uv run ollama-mcp-server --transport streamable-http
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama daemon URL (`http://` is added if omitted). |
| `OLLAMA_MCP_ROOT` | Repo root (or `~/.local/share/ollama-mcp-server`) | Base directory for `scripts/` and `outputs/`. |
| `OLLAMA_TIMEOUT` | `300.0` | HTTP request timeout in seconds (streaming pulls have no read timeout). |
| `OLLAMA_MAX_CONCURRENT_JOBS` | `4` | Maximum concurrent background jobs. |

## Tools

| Group | Tool | Description |
| --- | --- | --- |
| Models | `list_models` | List installed models (`GET /api/tags`) with sizes and capabilities. |
| Models | `show_model` | Show detailed model metadata (`POST /api/show`). |
| Models | `list_running_models` | List models currently loaded in RAM/VRAM (`GET /api/ps`). |
| Models | `unload_model` | Immediately unload a model (`keep_alive: 0`). |
| Models | `pull_model` | Download a model (`POST /api/pull`, async by default; reports progress when sync). |
| Inference | `generate` | Single-prompt completion (`POST /api/generate`), sync or async. |
| Inference | `chat` | Multi-turn chat completion (`POST /api/chat`), sync or async. |
| Inference | `embed` | Vector embeddings for a string or batch of strings (`POST /api/embed`). |
| Jobs | `get_job_status` | Get status and result/error of an async job. |
| Jobs | `list_jobs` | List persisted jobs sorted newest-first with optional status filter. |
| Jobs | `cancel_job` | Cancel a running async job. |
| Templates | `save_template` | Save or overwrite a prompt template (supports `{var}` and `SYSTEM:`). |
| Templates | `list_templates` | List saved templates and their detected variables. |
| Templates | `get_template` | Read a template's content and metadata. |
| Templates | `delete_template` | Delete a saved template. |
| Templates | `run_template` | Render a saved template and run it with a model, sync or async. |

## Resources

- `ollama://models` — JSON list of installed models
- `ollama://running` — JSON list of models currently loaded in memory
- `ollama://templates` — JSON list of saved prompt templates

## Prompts

- `ollama_guide` — Quick-start guide for available tools and resources
- `model_comparison` — Compare responses across multiple models for one prompt
- `run_template_prompt` — Validate variables and run a saved prompt template
- `model_benchmark` — Evaluate a model's quality, token counts, and latency

## Project Layout

```text
ollama-mcp-server/
├── src/ollama_mcp_server/
│   ├── __init__.py       # Package version and exports
│   ├── __main__.py       # `python -m ollama_mcp_server` entry point
│   ├── config.py         # Settings, host normalization, path-safety helpers
│   ├── client.py         # Async httpx wrapper for Ollama REST API
│   ├── templates.py      # Atomic prompt template storage & single-pass renderer
│   ├── jobs.py           # Bounded async JobManager with JSON persistence
│   └── server.py         # MCPServer wiring (tools, resources, prompts, CLI)
├── scripts/
│   └── demo_script.txt   # Example prompt template
├── examples/
│   └── modelfiles/       # Example custom Ollama Modelfiles
├── tests/                # pytest unit, security, and MCP integration suite
├── example_claude_desktop_config.json
└── pyproject.toml
```

## Example Modelfiles

Custom Ollama Modelfiles are stored under `examples/modelfiles/`:

- `ASEKE-Qwen-Modelfile`
- `ai-writer-toolkit-qwen-modelfile`
- `devstral_modelfile`
- `qwen3coder_modelfile`
- `sap3e_areke_ai_version_modelfile`

## Development

```bash
uv sync --dev
uv run ruff check src tests
uv run pytest -v
```

## License

MIT
