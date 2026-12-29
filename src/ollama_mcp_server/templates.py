"""Safe, file-backed prompt template storage and single-pass rendering."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .config import resolve_under_dir, validate_safe_name

PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` atomically using a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def extract_variables(content: str) -> list[str]:
    """Return sorted unique ``{identifier}`` placeholder names found in ``content``."""
    return sorted(set(PLACEHOLDER_RE.findall(content)))


def _split_system_prompt(rendered: str) -> tuple[str | None, str]:
    """Split an optional leading ``SYSTEM: ...`` line from the user prompt body."""
    if rendered.startswith("SYSTEM:"):
        lines = rendered.split("\n", 1)
        system_prompt = lines[0][len("SYSTEM:") :].strip() or None
        body = lines[1].strip() if len(lines) > 1 else ""
        return system_prompt, body
    return None, rendered


class TemplateStore:
    """Stores reusable prompt templates as ``.txt`` files under ``scripts_dir``."""

    def __init__(self, scripts_dir: Path) -> None:
        self.scripts_dir = scripts_dir

    def _template_path(self, name: str) -> Path:
        safe_name = validate_safe_name(name, label="template name")
        return resolve_under_dir(self.scripts_dir, f"{safe_name}.txt")

    def save(self, name: str, content: str) -> dict[str, Any]:
        """Create or overwrite a prompt template atomically."""
        path = self._template_path(name)
        _atomic_write_text(path, content)
        return {
            "name": name,
            "path": str(path),
            "variables": extract_variables(content),
            "modified_at": path.stat().st_mtime,
        }

    def list_all(self) -> list[dict[str, Any]]:
        """List all saved templates sorted by most recently modified first."""
        if not self.scripts_dir.is_dir():
            return []
        templates: list[dict[str, Any]] = []
        for template_file in self.scripts_dir.glob("*.txt"):
            if not template_file.is_file():
                continue
            try:
                text = template_file.read_text(encoding="utf-8")
                preview = text if len(text) <= 100 else f"{text[:97]}..."
                variables = extract_variables(text)
            except OSError:
                preview = "[Error reading file]"
                variables = []
            templates.append(
                {
                    "name": template_file.stem,
                    "modified_at": template_file.stat().st_mtime,
                    "variables": variables,
                    "preview": preview,
                }
            )
        templates.sort(key=lambda item: item["modified_at"], reverse=True)
        return templates

    def get(self, name: str) -> dict[str, Any]:
        """Return a template's full content and metadata."""
        path = self._template_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Template {name!r} not found")
        content = path.read_text(encoding="utf-8")
        return {
            "name": name,
            "path": str(path),
            "content": content,
            "variables": extract_variables(content),
            "modified_at": path.stat().st_mtime,
        }

    def delete(self, name: str) -> dict[str, Any]:
        """Delete a saved template by name."""
        path = self._template_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Template {name!r} not found")
        path.unlink()
        return {"name": name, "deleted": True}

    def render(self, name: str, variables: dict[str, str] | None = None) -> tuple[str | None, str]:
        """Render a template using single-pass substitution and optional ``SYSTEM:`` split.

        Substituted values containing ``{...}`` are never re-expanded, and literal
        braces such as JSON objects (``{"key": 1}``) are preserved untouched.
        """
        template = self.get(name)
        content: str = template["content"]
        required = extract_variables(content)
        provided = variables or {}

        missing = [var for var in required if var not in provided]
        if missing:
            raise ValueError(f"Missing required template variables: {', '.join(missing)}")

        rendered = PLACEHOLDER_RE.sub(lambda match: str(provided[match.group(1)]), content)
        return _split_system_prompt(rendered)
