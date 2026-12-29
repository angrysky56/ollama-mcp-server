"""Tests for configuration loading and path-safety helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from ollama_mcp_server.config import (
    DEFAULT_OLLAMA_HOST,
    Settings,
    normalize_ollama_host,
    resolve_under_dir,
    validate_safe_name,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", DEFAULT_OLLAMA_HOST),
        ("   ", DEFAULT_OLLAMA_HOST),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("https://ollama.example.com///", "https://ollama.example.com"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("my-host:9999/", "http://my-host:9999"),
    ],
)
def test_normalize_ollama_host(raw: str, expected: str) -> None:
    assert normalize_ollama_host(raw) == expected


@pytest.mark.parametrize(
    "name",
    ["demo", "my_template-1", "report.v2", "550e8400-e29b-41d4-a716-446655440000"],
)
def test_validate_safe_name_accepts_valid(name: str) -> None:
    assert validate_safe_name(name) == name


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        " ",
        ".hidden",
        "-leading",
        "../escape",
        "a/b",
        "a\\b",
        "foo..bar",
        "null\x00byte",
        "bad name",
        "bad$name",
        "a" * 129,
    ],
)
def test_validate_safe_name_rejects_unsafe(bad_name: str) -> None:
    with pytest.raises(ValueError):
        validate_safe_name(bad_name)


def test_resolve_under_dir_allows_child_and_blocks_escape(tmp_path: Path) -> None:
    allowed = resolve_under_dir(tmp_path, "note.txt")
    assert allowed == (tmp_path / "note.txt").resolve()

    with pytest.raises(ValueError):
        resolve_under_dir(tmp_path, "../secret.txt")
    with pytest.raises(ValueError):
        resolve_under_dir(tmp_path, "/etc/passwd")
    with pytest.raises(ValueError):
        resolve_under_dir(tmp_path, "a\x00b")
    with pytest.raises(ValueError):
        resolve_under_dir(tmp_path, ".")


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "192.168.1.5:11434/")
    monkeypatch.setenv("OLLAMA_MCP_ROOT", str(tmp_path))
    monkeypatch.setenv("OLLAMA_TIMEOUT", "45.5")
    monkeypatch.setenv("OLLAMA_MAX_CONCURRENT_JOBS", "2")

    settings = Settings.from_env()
    assert settings.ollama_host == "http://192.168.1.5:11434"
    assert settings.base_dir == tmp_path.resolve()
    assert settings.request_timeout == 45.5
    assert settings.max_concurrent_jobs == 2

    settings.ensure_dirs()
    assert settings.scripts_dir.is_dir()
    assert settings.outputs_dir.is_dir()


def test_settings_invalid_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT", "-1")
    with pytest.raises(ValueError):
        Settings.from_env()

    monkeypatch.setenv("OLLAMA_TIMEOUT", "10")
    monkeypatch.setenv("OLLAMA_MAX_CONCURRENT_JOBS", "0")
    with pytest.raises(ValueError):
        Settings.from_env()
