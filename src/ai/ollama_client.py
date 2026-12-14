"""Async Ollama LLM + Vision + Embedding adapter with trust_env=False, single-resident batching, and JSON schema repair."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.core.resilience import CircuitBreaker, run_with_resilience

TModel = TypeVar("TModel", bound=BaseModel)

_VISION_MODEL_HINTS = (
    "qwen3.5",
    "qwen2.5vl",
    "qwen2-vl",
    "llava",
    "minicpm-v",
    "gemma3",
    "llama3.2-vision",
    "moondream",
)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_SPECIAL_TOKENS_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|eot_id)\|>", re.IGNORECASE)


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str
    images: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ModelInfo:
    name: str
    role: str | None
    size_bytes: int | None
    available: bool
    supports_vision: bool


def strip_reasoning_tokens(raw: str) -> str:
    """Strip Qwen/DeepSeek <think> blocks and special chat template markers."""
    cleaned = _THINK_BLOCK_RE.sub("", raw or "")
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    cleaned = _SPECIAL_TOKENS_RE.sub("", cleaned)
    return cleaned.strip()


def _extract_json_block(raw: str) -> str:
    """Strip markdown code fences or surrounding prose around a JSON object."""
    cleaned = strip_reasoning_tokens(raw)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    if not cleaned.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            cleaned = match.group(0)
    return cleaned


def _parse_json_model[M: BaseModel](raw: str, model_cls: type[M]) -> M | None:
    cleaned = _extract_json_block(raw)
    try:
        return model_cls.model_validate_json(cleaned)
    except Exception:  # noqa: BLE001
        return None


def get_gpu_telemetry() -> dict[str, Any]:
    """Query local NVIDIA GPU VRAM safely via pynvml without crashing on CPU-only machines."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            if count < 1:
                return {"available": False, "name": None, "vram_total_mb": 0, "vram_free_mb": 0, "vram_used_mb": 0}
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name_raw = pynvml.nvmlDeviceGetName(handle)
            name = name_raw.decode("utf-8", errors="replace") if isinstance(name_raw, bytes) else str(name_raw)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "available": True,
                "name": name,
                "vram_total_mb": round(mem.total / (1024 * 1024)),
                "vram_used_mb": round(mem.used / (1024 * 1024)),
                "vram_free_mb": round(mem.free / (1024 * 1024)),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return {"available": False, "name": None, "vram_total_mb": 0, "vram_free_mb": 0, "vram_used_mb": 0}


class OllamaLLMProvider:
    """Async Ollama adapter with trust_env=False, explicit think=False for Qwen3/3.5, and same-model repair retry."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec if timeout_sec is not None else self._settings.llm_timeout_sec
        self._breaker = CircuitBreaker("llm:ollama")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._settings.ollama_url.rstrip("/"),
            timeout=self._timeout_sec,
            trust_env=False,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _role_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {
            self._settings.llm_fast_model: "fast",
            self._settings.llm_deep_model: "deep",
            self._settings.llm_alt_model: "alt",
        }
        if self._settings.llm_vision_model and self._settings.llm_vision_model not in mapping:
            mapping[self._settings.llm_vision_model] = "vision"
        return mapping

    async def list_models(self, *, timeout_sec: float = 10.0, max_attempts: int = 2) -> list[ModelInfo]:
        """Inspect host Ollama `/api/tags` strictly read-only (zero unsolicited pulls)."""

        async def _fetch() -> dict[str, Any]:
            resp = await self._client.get("/api/tags", timeout=timeout_sec)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

        if max_attempts <= 1:
            payload = await _fetch()
        else:
            payload = await run_with_resilience(
                _fetch,
                breaker=self._breaker,
                timeout_sec=timeout_sec,
                max_attempts=max_attempts,
            )
        role_map = self._role_map()
        models: list[ModelInfo] = []
        seen: set[str] = set()
        for entry in payload.get("models", []):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            if not name:
                continue
            seen.add(name)
            raw_size = entry.get("size")
            lower = name.lower()
            models.append(
                ModelInfo(
                    name=name,
                    role=role_map.get(name),
                    size_bytes=int(raw_size) if isinstance(raw_size, int) else None,
                    available=True,
                    supports_vision=any(h in lower for h in _VISION_MODEL_HINTS),
                )
            )
        for configured_name, role in role_map.items():
            if configured_name and configured_name not in seen:
                lower = configured_name.lower()
                models.append(
                    ModelInfo(
                        name=configured_name,
                        role=role,
                        size_bytes=None,
                        available=False,
                        supports_vision=any(h in lower for h in _VISION_MODEL_HINTS),
                    )
                )
        return models

    async def resolve_available_model(
        self,
        preferred: str,
        *,
        require_vision: bool = False,
        prefer_low_vram: bool = False,
    ) -> str | None:
        """Return preferred installed Ollama model or best VRAM-fitting fallback without pulling."""
        try:
            installed = [m for m in await self.list_models() if m.available]
        except Exception:  # noqa: BLE001
            return None
        if not installed:
            return None
        names = [m.name for m in installed]
        if require_vision:
            if preferred in names:
                return preferred
            for m in installed:
                if m.supports_vision:
                    return m.name
            return None
        # On 8 GB desktop GPUs (~6.5-7.0 GB free VRAM), avoid CPU layer spill on multi-pass batches
        if prefer_low_vram:
            gpu = get_gpu_telemetry()
            if gpu["available"] and 0 < int(gpu["vram_free_mb"]) < 7200:
                if self._settings.llm_fast_model in names:
                    return self._settings.llm_fast_model
        if preferred in names:
            return preferred
        for fallback in (
            self._settings.llm_fast_model,
            self._settings.llm_alt_model,
            self._settings.llm_deep_model,
        ):
            if fallback in names:
                return fallback
        return names[0]

    async def _raw_chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str,
        think: bool,
        schema: dict[str, Any] | None,
        num_predict: int,
        temperature: float,
    ) -> str:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.images:
                item["images"] = msg.images
            serialized.append(item)

        body: dict[str, Any] = {
            "model": model,
            "messages": serialized,
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if schema is not None:
            body["format"] = schema
        if "qwen" in model.lower():
            body["think"] = think

        async def _call() -> str:
            resp = await self._client.post("/api/chat", json=body)
            resp.raise_for_status()
            payload = resp.json()
            message = payload.get("message", {})
            return strip_reasoning_tokens(str(message.get("content", "")))

        return await run_with_resilience(_call, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=2)

    async def chat_text(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 550,
        temperature: float = 0.25,
    ) -> str:
        selected = model or self._settings.llm_fast_model
        return await self._raw_chat(
            messages,
            model=selected,
            think=think,
            schema=None,
            num_predict=num_predict,
            temperature=temperature,
        )

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 750,
        temperature: float = 0.25,
    ) -> TModel:
        """Send structured JSON prompt to Ollama with Pydantic schema validation and same-model 1-pass repair."""
        selected = model or self._settings.llm_deep_model
        schema = response_model.model_json_schema()
        raw = await self._raw_chat(
            messages,
            model=selected,
            think=think,
            schema=schema,
            num_predict=num_predict,
            temperature=temperature,
        )
        parsed = _parse_json_model(raw, response_model)
        if parsed is None:
            # Keep the SAME resident model warm to avoid 8 GB GPU VRAM swap thrashing
            repair_messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "Convert the text below into a single valid JSON object strictly matching this JSON Schema. "
                        f"Preserve all numbers accurately. Schema: {json.dumps(schema)}"
                    ),
                ),
                ChatMessage(role="user", content=raw[:4000]),
            ]
            repaired_raw = await self._raw_chat(
                repair_messages,
                model=selected,
                think=False,
                schema=schema,
                num_predict=max(num_predict, 850),
                temperature=0.1,
            )
            parsed = _parse_json_model(repaired_raw, response_model)
            if parsed is None:
                raise ValueError(f"Ollama returned invalid JSON for {response_model.__name__}")
        return parsed

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]] | None:
        """Compute local embeddings via Ollama `/api/embed` when an embed model is configured."""
        embed_model = (model or self._settings.llm_embed_model or "").strip()
        if not embed_model or not texts:
            return None
        try:
            resp = await self._client.post(
                "/api/embed",
                json={"model": embed_model, "input": texts},
                timeout=30.0,
            )
            if not resp.is_success:
                return None
            payload = resp.json()
            embeddings = payload.get("embeddings")
            if isinstance(embeddings, list) and len(embeddings) == len(texts):
                return [[float(x) for x in vec] for vec in embeddings]
        except Exception:  # noqa: BLE001
            return None
        return None
