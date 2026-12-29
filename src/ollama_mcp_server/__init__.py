"""Ollama MCP Server package."""

from .server import create_server, main, mcp

__version__ = "0.2.0"

__all__ = ["__version__", "create_server", "main", "mcp"]
