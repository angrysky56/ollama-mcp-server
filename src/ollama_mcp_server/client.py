"""Async HTTP client for the Ollama REST API."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

VALID_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})
_BYTES_PER_GIB = 1024**3


class OllamaError(Exception):
    """Base error for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama daemon cannot be reached."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when a requested model is not installed in Ollama."""


class OllamaAPIError(OllamaError):
    """Raised when Ollama returns an HTTP error or an error payload."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text or f"HTTP {response.status_code}"
    if isinstance(payload, dict) and payload.get("error"):
        return str(payload["error"])
    return response.text.strip() or f"HTTP {response.status_code}"


def _ns_to_ms(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return round(value / 1_000_000, 2)
    return None


def _bytes_to_gb(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return round(value / _BYTES_PER_GIB, 2)
    return None


def build_options(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    num_ctx: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    repeat_penalty: float | None = None,
) -> dict[str, Any]:
    """Build an Ollama ``options`` dictionary, omitting unset parameters."""
    raw: dict[str, Any] = {
        "temperature": temperature,
        "num_predict": max_tokens,
        "num_ctx": num_ctx,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "stop": stop,
        "repeat_penalty": repeat_penalty,
    }
    return {key: value for key, value in raw.items() if value is not None}


def _normalize_format(output_format: str | dict[str, Any] | None) -> str | dict[str, Any] | None:
    if output_format is None or output_format == "" or output_format == "text":
        return None
    return output_format


def _validate_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("messages must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{index}] must be an object with 'role' and 'content'")
        role = msg.get("role")
        if role not in VALID_CHAT_ROLES:
            allowed = ", ".join(sorted(VALID_CHAT_ROLES))
            raise ValueError(
                f"messages[{index}].role {role!r} is invalid; expected one of {allowed}"
            )
        if "content" not in msg or msg["content"] is None:
            raise ValueError(f"messages[{index}] is missing required field 'content'")
        normalized.append(dict(msg))
    return normalized


class OllamaClient:
    """Async client wrapping the local or remote Ollama HTTP API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 300.0,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    def _raise_for_response(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        message = _extract_error_message(response)
        if response.status_code == 404 or "not found" in message.lower():
            raise OllamaModelNotFoundError(message)
        raise OllamaAPIError(message, status_code=response.status_code)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: httpx.Timeout | float | None = None,
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(
                method,
                path,
                json=json_body,
                timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Verify Ollama is running (`ollama serve`) and OLLAMA_HOST is correct."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise OllamaError(
                f"Ollama request to {path} timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"HTTP error calling Ollama {path}: {exc}") from exc

        self._raise_for_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaAPIError(
                f"Ollama returned non-JSON response for {path}",
                status_code=response.status_code,
            ) from exc
        if isinstance(data, dict) and data.get("error"):
            err = str(data["error"])
            if "not found" in err.lower():
                raise OllamaModelNotFoundError(err)
            raise OllamaAPIError(err, status_code=response.status_code)
        if not isinstance(data, dict):
            raise OllamaAPIError(f"Unexpected non-object response from Ollama {path}")
        return data

    async def version(self) -> dict[str, Any]:
        """Fetch the Ollama daemon version."""
        return await self._request("GET", "/api/version")

    async def list_models(self) -> list[dict[str, Any]]:
        """List locally installed models via ``GET /api/tags``."""
        data = await self._request("GET", "/api/tags")
        models: list[dict[str, Any]] = []
        for entry in data.get("models", []):
            details = entry.get("details") or {}
            size_bytes = entry.get("size")
            model_info: dict[str, Any] = {
                "name": entry.get("name") or entry.get("model"),
                "size_bytes": size_bytes,
                "size_gb": _bytes_to_gb(size_bytes),
                "modified_at": entry.get("modified_at"),
                "digest": entry.get("digest"),
                "family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "quantization_level": details.get("quantization_level"),
            }
            if "capabilities" in entry:
                model_info["capabilities"] = entry["capabilities"]
            models.append(model_info)
        return models

    async def show_model(self, model: str, *, verbose: bool = False) -> dict[str, Any]:
        """Retrieve detailed metadata for a model via ``POST /api/show``."""
        body: dict[str, Any] = {"model": model}
        if verbose:
            body["verbose"] = True
        return await self._request("POST", "/api/show", json_body=body)

    async def list_running_models(self) -> list[dict[str, Any]]:
        """List models currently loaded in memory via ``GET /api/ps``."""
        data = await self._request("GET", "/api/ps")
        running: list[dict[str, Any]] = []
        for entry in data.get("models", []):
            size_bytes = entry.get("size")
            vram_bytes = entry.get("size_vram")
            running.append(
                {
                    "name": entry.get("name") or entry.get("model"),
                    "size_bytes": size_bytes,
                    "size_vram_bytes": vram_bytes,
                    "size_vram_gb": _bytes_to_gb(vram_bytes),
                    "expires_at": entry.get("expires_at"),
                    "context_length": entry.get("context_length"),
                    "details": entry.get("details") or {},
                }
            )
        return running

    async def unload_model(self, model: str) -> dict[str, Any]:
        """Immediately unload a model from RAM/VRAM by setting ``keep_alive=0``."""
        data = await self._request(
            "POST",
            "/api/generate",
            json_body={"model": model, "keep_alive": 0, "stream": False},
        )
        return {
            "model": data.get("model", model),
            "done": bool(data.get("done", True)),
            "done_reason": data.get("done_reason"),
        }

    async def pull_model(
        self,
        model: str,
        *,
        insecure: bool = False,
        on_progress: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Download a model via streaming ``POST /api/pull``."""
        body: dict[str, Any] = {"model": model, "stream": True}
        if insecure:
            body["insecure"] = True

        last_status = "unknown"
        last_digest: str | None = None
        last_total: int | None = None
        last_completed: int | None = None

        try:
            async with self._client.stream(
                "POST",
                "/api/pull",
                json=body,
                timeout=httpx.Timeout(None, connect=10.0),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_response(response)
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        chunk = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise OllamaAPIError(
                            f"Invalid NDJSON chunk during pull: {stripped[:120]}"
                        ) from exc
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        raise OllamaAPIError(str(chunk["error"]))
                    if "status" in chunk:
                        last_status = str(chunk["status"])
                    if "digest" in chunk:
                        last_digest = chunk["digest"]
                    if isinstance(chunk.get("total"), int):
                        last_total = chunk["total"]
                    if isinstance(chunk.get("completed"), int):
                        last_completed = chunk["completed"]
                    if on_progress is not None:
                        await on_progress(chunk)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Verify Ollama is running (`ollama serve`) and OLLAMA_HOST is correct."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"HTTP error pulling model {model!r}: {exc}") from exc

        return {
            "model": model,
            "status": last_status,
            "digest": last_digest,
            "total": last_total,
            "completed": last_completed,
        }

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        suffix: str | None = None,
        output_format: str | dict[str, Any] | None = None,
        think: bool | str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        raw: bool = False,
    ) -> dict[str, Any]:
        """Generate a completion via ``POST /api/generate`` (non-streaming)."""
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
        if system is not None:
            body["system"] = system
        if suffix is not None:
            body["suffix"] = suffix
        fmt = _normalize_format(output_format)
        if fmt is not None:
            body["format"] = fmt
        if think is not None:
            body["think"] = think
        if options:
            body["options"] = options
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if raw:
            body["raw"] = True

        data = await self._request("POST", "/api/generate", json_body=body)
        result: dict[str, Any] = {
            "model": data.get("model", model),
            "response": data.get("response", ""),
            "done": bool(data.get("done", True)),
            "done_reason": data.get("done_reason"),
            "eval_count": data.get("eval_count"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "total_duration_ms": _ns_to_ms(data.get("total_duration")),
        }
        if "thinking" in data and data["thinking"] is not None:
            result["thinking"] = data["thinking"]
        return result

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        output_format: str | dict[str, Any] | None = None,
        think: bool | str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
    ) -> dict[str, Any]:
        """Run a multi-turn chat completion via ``POST /api/chat`` (non-streaming)."""
        validated = _validate_messages(messages)
        body: dict[str, Any] = {
            "model": model,
            "messages": validated,
            "stream": False,
        }
        fmt = _normalize_format(output_format)
        if fmt is not None:
            body["format"] = fmt
        if think is not None:
            body["think"] = think
        if options:
            body["options"] = options
        if keep_alive is not None:
            body["keep_alive"] = keep_alive

        data = await self._request("POST", "/api/chat", json_body=body)
        raw_message = data.get("message") or {}
        message: dict[str, Any] = {
            "role": raw_message.get("role", "assistant"),
            "content": raw_message.get("content", ""),
        }
        if "thinking" in raw_message and raw_message["thinking"] is not None:
            message["thinking"] = raw_message["thinking"]
        return {
            "model": data.get("model", model),
            "message": message,
            "done": bool(data.get("done", True)),
            "done_reason": data.get("done_reason"),
            "eval_count": data.get("eval_count"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "total_duration_ms": _ns_to_ms(data.get("total_duration")),
        }

    async def embed(
        self,
        model: str,
        input_text: str | list[str],
        *,
        truncate: bool = True,
        dimensions: int | None = None,
        keep_alive: str | int | None = None,
    ) -> dict[str, Any]:
        """Generate embedding vectors via ``POST /api/embed``."""
        body: dict[str, Any] = {
            "model": model,
            "input": input_text,
            "truncate": truncate,
        }
        if dimensions is not None:
            body["dimensions"] = dimensions
        if keep_alive is not None:
            body["keep_alive"] = keep_alive

        data = await self._request("POST", "/api/embed", json_body=body)
        embeddings: list[list[float]] = data.get("embeddings", [])
        vec_dim = len(embeddings[0]) if embeddings and isinstance(embeddings[0], list) else None
        return {
            "model": data.get("model", model),
            "embeddings": embeddings,
            "count": len(embeddings),
            "dimensions": vec_dim,
            "total_duration_ms": _ns_to_ms(data.get("total_duration")),
        }
