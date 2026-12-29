"""Tests for TemplateStore CRUD, single-pass rendering, and path safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from ollama_mcp_server.templates import TemplateStore, extract_variables


def test_extract_variables_ignores_json_braces() -> None:
    text = 'SYSTEM: Return {"key": "{value}"}\nTopic: {topic}, Tone: {tone}'
    assert extract_variables(text) == ["tone", "topic", "value"]


def test_template_crud(tmp_path: Path) -> None:
    store = TemplateStore(tmp_path)
    saved = store.save("greet", "Hello {name}!")
    assert saved["name"] == "greet"
    assert saved["variables"] == ["name"]

    listed = store.list_all()
    assert len(listed) == 1
    assert listed[0]["name"] == "greet"

    loaded = store.get("greet")
    assert loaded["content"] == "Hello {name}!"

    deleted = store.delete("greet")
    assert deleted == {"name": "greet", "deleted": True}
    assert store.list_all() == []

    with pytest.raises(FileNotFoundError):
        store.get("greet")
    with pytest.raises(FileNotFoundError):
        store.delete("greet")


def test_render_single_pass_and_system_split(tmp_path: Path) -> None:
    store = TemplateStore(tmp_path)
    store.save(
        "json_prompt",
        'SYSTEM: You output JSON like {"ok": true} for {role}.\nSummarize: {text}',
    )
    system_prompt, prompt = store.render(
        "json_prompt",
        # Value contains "{role}" to prove substitutions are NOT re-expanded.
        {"role": "reviewer", "text": "Literal {role} stays intact"},
    )
    assert system_prompt == 'You output JSON like {"ok": true} for reviewer.'
    assert prompt == "Summarize: Literal {role} stays intact"


def test_render_missing_variable_raises(tmp_path: Path) -> None:
    store = TemplateStore(tmp_path)
    store.save("two_vars", "{a} and {b}")
    with pytest.raises(ValueError, match="b"):
        store.render("two_vars", {"a": "only-a"})


def test_template_path_traversal_blocked(tmp_path: Path) -> None:
    store = TemplateStore(tmp_path)
    for bad in ("../evil", "dir/file", "a\\b", ".secret", "bad..name"):
        with pytest.raises(ValueError):
            store.save(bad, "boom")
        with pytest.raises(ValueError):
            store.get(bad)
        with pytest.raises(ValueError):
            store.delete(bad)


def test_demo_script_compatibility() -> None:
    repo_scripts = Path(__file__).resolve().parents[1] / "scripts"
    store = TemplateStore(repo_scripts)
    system_prompt, prompt = store.render("demo_script", {"question": "What is MCP?"})
    assert system_prompt is not None and "helpful AI assistant" in system_prompt
    assert "What is MCP?" in prompt
