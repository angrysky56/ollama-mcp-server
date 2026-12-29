"""Configuration loading and path-safety helpers for the Ollama MCP server."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_CONCURRENT_JOBS = 4

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_name(name: str, label: str = "name") -> str:
    """Validate an identifier used as a filename stem (templates, job IDs).

    Rejects empty strings, whitespace, path separators, parent-directory
    references (``..``), null bytes, and characters outside ``[A-Za-z0-9._-]``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid {label}: must be a non-empty string")
    if "\x00" in name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid {label} {name!r}: path traversal characters are not allowed")
    if not SAFE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid {label} {name!r}: must start with an alphanumeric character and "
            "contain only letters, digits, dots, underscores, or hyphens (max 128 chars)"
        )
    return name


def resolve_under_dir(base_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` beneath ``base_dir`` and ensure it cannot escape."""
    if not filename or "\x00" in filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    root = base_dir.resolve()
    target = (root / filename).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Path {filename!r} escapes directory {root}")
    return target


def normalize_ollama_host(raw_host: str) -> str:
    """Normalize an ``OLLAMA_HOST`` value into a base HTTP URL without trailing slash."""
    host = raw_host.strip().rstrip("/")
    if not host:
        return DEFAULT_OLLAMA_HOST
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host


def _detect_default_base_dir() -> Path:
    """Use the repo root when running from a source checkout, else XDG data dir."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.home() / ".local" / "share" / "ollama-mcp-server"


def _parse_positive_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    value = float(raw)
    if value <= 0:
        raise ValueError(f"Expected a positive number, got {raw!r}")
    return value


def _parse_positive_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"Expected an integer >= 1, got {raw!r}")
    return value


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the Ollama MCP server."""

    ollama_host: str = DEFAULT_OLLAMA_HOST
    base_dir: Path = Path(".")
    request_timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS

    @property
    def scripts_dir(self) -> Path:
        """Directory storing saved prompt templates."""
        return self.base_dir / "scripts"

    @property
    def outputs_dir(self) -> Path:
        """Directory storing persisted async job records."""
        return self.base_dir / "outputs"

    def ensure_dirs(self) -> None:
        """Ensure template and job output directories exist."""
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from environment variables (and optional ``.env`` file)."""
        load_dotenv()
        ollama_host = normalize_ollama_host(os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST))
        raw_root = os.environ.get("OLLAMA_MCP_ROOT", "").strip()
        base_dir = Path(raw_root).expanduser().resolve() if raw_root else _detect_default_base_dir()
        request_timeout = _parse_positive_float(
            os.environ.get("OLLAMA_TIMEOUT"), DEFAULT_TIMEOUT_SECONDS
        )
        max_concurrent_jobs = _parse_positive_int(
            os.environ.get("OLLAMA_MAX_CONCURRENT_JOBS"), DEFAULT_MAX_CONCURRENT_JOBS
        )
        return cls(
            ollama_host=ollama_host,
            base_dir=base_dir,
            request_timeout=request_timeout,
            max_concurrent_jobs=max_concurrent_jobs,
        )
